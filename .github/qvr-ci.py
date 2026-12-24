"""Check the QVR workspace and publish a verified GitHub release."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from urllib.parse import urlencode

import tomlkit

from quivers.packages import atindex, release as package_release
from quivers.packages.git import GitCache
from quivers.packages.versions import Version

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".github" / "qvr-ci.toml"
NAME = re.compile(r"[a-z_][a-z0-9_]*")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SHA = re.compile(r"[a-f0-9]{40}")
SLUG = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
DID = re.compile(r"did:(?:plc:[a-z2-7]{24}|web:[A-Za-z0-9.-]+)")


def run(*args: str, cwd: Path = ROOT, env=None) -> None:
    subprocess.run(args, cwd=cwd, env=env, check=True)


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(("git", *args), cwd=cwd, text=True).strip()


def read(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def member_manifests(root: Path) -> dict:
    root = root.resolve()
    paths = read(root / "qvr-workspace.toml")["workspace"]["members"]
    members = {}
    for relative in paths:
        path = (root / relative).resolve()
        if (
            not path.is_relative_to(root / "packages")
            or path.parent != root / "packages"
        ):
            raise ValueError(f"Member {relative} must be a directory under packages/.")
        manifest = read(path / "qvr.toml")
        package = manifest["package"]
        name, version = package["name"], package["version"]
        if not NAME.fullmatch(name) or name != path.name or name in members:
            raise ValueError(f"Invalid or repeated workspace member {name}.")
        if not VERSION.fullmatch(version) or not package.get("modules"):
            raise ValueError(f"{name} needs a stable version and public modules.")
        source = path / package.get("source", ".")
        expected = {
            source / (module.replace(".", "/") + ".qvr.md")
            for module in package["modules"]
        }
        actual = {
            file
            for file in source.rglob("*.qvr.md")
            if ".qvr" not in file.relative_to(source).parts
        }
        private = source / name / "examples"
        if expected != {file for file in actual if not file.is_relative_to(private)}:
            raise ValueError(f"{name}'s public manifest and literate modules disagree.")
        if any(
            ".qvr" not in file.relative_to(source).parts
            for file in source.rglob("*.qvr")
        ):
            raise ValueError(f"{name} must use literate QVR modules.")
        for page in [path / "README.md", path / "CHANGELOG.md", *actual]:
            prose = re.sub(
                r"`[^`\n]*`",
                "",
                re.sub(r"(?ms)^```.*?^```\s*$", "", page.read_text(encoding="utf-8")),
            )
            for link in re.findall(
                r"\]\((?!https?://|mailto:|#)([^)#\s]+)(?:#[^)]*)?\)", prose
            ):
                resolved = (page.parent / link).resolve()
                if not resolved.is_relative_to(path) or not resolved.is_file():
                    raise ValueError(
                        f"{page.relative_to(root)} has an unresolved package link: {link}"
                    )
        members[name] = (relative, manifest)
    if not members:
        raise ValueError("The workspace must contain at least one member.")
    return members


def ordered_members(members: dict, publisher: str) -> list[dict]:
    pending = {}
    for name, (path, manifest) in members.items():
        deps = {}
        for dep, declaration in manifest.get("dependencies", {}).items():
            if not isinstance(declaration, dict) or set(declaration) != {
                "version",
                "package",
            }:
                raise ValueError(
                    f"{name}/{dep} must use a publisher-qualified package version."
                )
            ref = declaration["package"]
            if not ref.startswith("@did:") or ref.rsplit("/", 1)[-1] != dep:
                raise ValueError(f"{name}/{dep} needs a DID and matching package name.")
            if dep in members:
                if ref != f"@{publisher}/{dep}":
                    raise ValueError(
                        f"{name}/{dep} must resolve to the workspace publisher."
                    )
                minimum = Version.parse(declaration["version"])
                version = Version.parse(members[dep][1]["package"]["version"])
                if not minimum.compatible(version) or version.key() < minimum.key():
                    raise ValueError(
                        f"{name}/{dep} requires {minimum.render()}, which the workspace "
                        f"member version {version.render()} does not satisfy."
                    )
            deps[dep] = declaration
        pending[name] = {
            "name": name,
            "version": manifest["package"]["version"],
            "path": path,
            "dependencies": deps,
            "modules": sorted(manifest["package"]["modules"]),
        }
    result = []
    while pending:
        available = sorted(
            name
            for name, member in pending.items()
            if not (member["dependencies"].keys() & pending.keys())
        )
        if not available:
            raise ValueError("Workspace dependencies contain a cycle.")
        for name in available:
            result.append(pending.pop(name))
    return result


def source_root(directory: Path) -> Path:
    """Locate the directory that holds a package's modules.

    Parameters
    ----------
    directory : Path
        The package directory, which holds a ``qvr.toml``.

    Returns
    -------
    Path
        The package's ``source`` directory, or the package directory itself
        when the manifest names none.
    """
    manifest = read(directory / "qvr.toml")["package"]
    return directory / manifest.get("source", ".")


def stage_workspace(
    cfg: dict, stage: Path
) -> tuple[Path, tuple[Path, ...], dict[str, Path]]:
    """Copy the checkout, fetch the pinned workspaces and link every package.

    The copy leaves out the version-control, build and cache directories and
    ``work``. Each ``[bootstrap]`` pin is fetched at its commit. Every staged
    manifest then declares its path dependencies and workspace members on
    the staged packages, so each package resolves its siblings from source.

    Parameters
    ----------
    cfg : dict
        The parsed ``.github/qvr-ci.toml``.
    stage : Path
        An empty directory to stage in.

    Returns
    -------
    tuple[Path, tuple[Path, ...], dict[str, Path]]
        The staged repository root, the staged ``[source].packages``
        directories, and every staged or pinned package's directory by name.

    Raises
    ------
    ValueError
        If a pin is malformed or describes another package or workspace,
        two pins provide one package, or a dependency has no source pin or
        does not satisfy its requirement.
    """
    repo = stage / "source"
    shutil.copytree(
        ROOT,
        repo,
        ignore=shutil.ignore_patterns(
            ".git",
            ".qvr",
            "qvr.lock",
            ".venv",
            "__pycache__",
            ".ruff_cache",
            "work",
        ),
    )
    packages = {
        name: repo / relative
        for name, (relative, _) in member_manifests(repo).items()
    }
    sources = tuple(repo / path for path in cfg["source"]["packages"])
    for directory in sources:
        name = read(directory / "qvr.toml")["package"]["name"]
        packages[name] = directory
    bundles: dict[str, dict[str, Path]] = {}
    for name, pin in cfg["bootstrap"].items():
        directory = stage / name
        directory.mkdir()
        if not SLUG.fullmatch(pin["repository"]) or not SHA.fullmatch(
            pin["commit"]
        ):
            raise ValueError(f"Invalid source pin for {name}.")
        git("init", "-q", cwd=directory)
        git(
            "fetch",
            "-q",
            "--no-tags",
            "--depth=1",
            f"https://github.com/{pin['repository']}.git",
            pin["commit"],
            cwd=directory,
        )
        git("checkout", "-q", "--detach", pin["commit"], cwd=directory)
        if pin.get("workspace"):
            release = read(directory / ".github" / "qvr-ci.toml")["release"]
            if release["workspace"] != name:
                raise ValueError(
                    f"The source pin for {name} describes another workspace."
                )
            members = read(directory / "qvr-workspace.toml")["workspace"]["members"]
            bundle: dict[str, Path] = {}
            for member in members:
                path = (directory / member).resolve()
                if not path.is_relative_to(directory / "packages"):
                    raise ValueError(f"Invalid member path: {member}.")
                found = read(path / "qvr.toml")["package"]["name"]
                if found in bundle:
                    raise ValueError(f"Repeated workspace member {found}.")
                bundle[found] = path
            bundles[name] = bundle
        else:
            if read(directory / "qvr.toml")["package"]["name"] != name:
                raise ValueError(
                    f"The source pin for {name} describes another package."
                )
            bundle = {name: directory}
        for member, path in bundle.items():
            if member in packages:
                raise ValueError(f"Two source pins provide {member}.")
            packages[member] = path
    for directory in packages.values():
        path = directory / "qvr.toml"
        authored = read(path)
        doc = tomlkit.parse(path.read_text(encoding="utf-8"))
        if "dependencies" not in doc:
            doc["dependencies"] = tomlkit.table()
        for name, requirement in authored.get("workspaces", {}).items():
            if name not in bundles:
                raise ValueError(f"No reviewed workspace source pin for {name}.")
            release = read(stage / name / ".github" / "qvr-ci.toml")["release"]
            minimum = Version.parse(requirement["version"])
            actual = Version.parse(release["version"])
            if not minimum.compatible(actual) or actual.key() < minimum.key():
                raise ValueError(
                    f"The source pin for {name} must satisfy {minimum.render()}."
                )
            for member, member_path in bundles[name].items():
                if member not in doc["dependencies"]:
                    doc["dependencies"][member] = {
                        "path": os.path.relpath(member_path, directory)
                    }
        if "workspaces" in doc:
            del doc["workspaces"]
        for name, declaration in read(path).get("dependencies", {}).items():
            if name not in packages:
                raise ValueError(f"No reviewed source pin for {name}.")
            requested = (
                declaration
                if isinstance(declaration, str)
                else declaration.get("version")
            )
            if requested:
                minimum = Version.parse(requested)
                actual = Version.parse(
                    read(packages[name] / "qvr.toml")["package"]["version"]
                )
                if not minimum.compatible(actual) or actual.key() < minimum.key():
                    raise ValueError(
                        f"The source pin for {name} must satisfy {requested}."
                    )
            doc["dependencies"][name] = {
                "path": os.path.relpath(packages[name], directory)
            }
        path.write_text(tomlkit.dumps(doc), encoding="utf-8")
    return repo, sources, packages


def source(cfg: dict) -> None:
    member_manifests(ROOT)
    check_workspace_tool()
    with TemporaryDirectory(prefix="qvr-workspace-") as tmp:
        stage = Path(tmp).resolve()
        repo, sources, packages = stage_workspace(cfg, stage)
        run("qvr", "lock", "--workspace", cwd=repo)
        run("qvr", "build", "--workspace", "--offline", cwd=repo)
        for directory in sources:
            run("qvr", "lock", cwd=directory)
            run("qvr", "build", "--offline", cwd=directory)
        roots = [str(source_root(directory)) for directory in packages.values()]
        run_recording_checks(repo, roots)
        paths = [source_root(repo / path) for path, _ in member_manifests(repo).values()]
        paths.extend(source_root(directory) for directory in sources)
        literate = {
            file
            for file in (repo / "examples").rglob("*.qvr.md")
            if ".qvr" not in file.relative_to(repo).parts
        }
        untested = sorted(
            str(file.relative_to(repo))
            for file in literate
            if not any(file == path or file.is_relative_to(path) for path in paths)
        )
        if untested:
            raise ValueError(f"The source check does not run {', '.join(untested)}.")
        root_args = [arg for root in roots for arg in ("--root", root)]
        run("qvr", "test", "--no-cache", *root_args, *map(str, paths), cwd=repo)
        for directory in [repo / path for path, _ in member_manifests(repo).values()] + list(sources):
            for page in model_pages(directory):
                run("qvr", "check", "--no-cache", *root_args, str(page), cwd=repo)
        for directory in member_check_directories(repo):
            run(sys.executable, "-m", "pytest", "-q", "checks", cwd=directory)
        run_driver_checks(repo)


DRIVER_CHECKS = ("checks/test_example_drivers.py",)
"""The repository checks that run the example drivers, which load the
``examples`` client; every other file under ``checks/`` loads ``recordings``."""

def repository_checks(repo: Path) -> tuple[list[str], list[str]]:
    """Split the repository's check files between the two clients.

    Parameters
    ----------
    repo : Path
        The repository root.

    Returns
    -------
    tuple of list of str
        The check files that load the ``recordings`` client and those that load
        the ``examples`` client, relative to the root.

    Raises
    ------
    ValueError
        If a listed driver check is missing, so that a renamed file cannot
        drop out of both lists.
    """
    found = sorted(
        str(file.relative_to(repo)) for file in (repo / "checks").glob("test_*.py")
    )
    missing = [name for name in DRIVER_CHECKS if name not in found]
    if missing:
        raise ValueError(f"The driver checks {', '.join(missing)} do not exist.")
    recordings = [name for name in found if name not in DRIVER_CHECKS]
    return recordings, list(DRIVER_CHECKS)


def member_check_directories(repo: Path) -> list[Path]:
    """List the members whose own ``checks`` directory ``qvr ci source`` runs.

    Parameters
    ----------
    repo : Path
        The repository root.

    Returns
    -------
    list of Path
        The member directories that hold a ``checks`` directory.
    """
    return sorted(
        repo / path
        for path, _ in member_manifests(repo).values()
        if (repo / path / "checks").is_dir()
    )


def run_recording_checks(repo: Path, roots: list[str]) -> None:
    """Run every repository check that loads the ``recordings`` client.

    pytest collects test functions and ``unittest`` test cases alike, so a
    module-level test function runs as well as a test class. One run sets both
    the release root and the staged package roots, so the replay check reads
    the staged sources in the same run as every other check.

    Parameters
    ----------
    repo : Path
        The staged repository root.
    roots : list of str
        The source roots of every staged or pinned package.

    Raises
    ------
    subprocess.CalledProcessError
        If a check fails.
    """
    recordings, _ = repository_checks(repo)
    run(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        *recordings,
        cwd=repo,
        env={
            **os.environ,
            "PARSER_LINKING_RELEASE_ROOT": str(ROOT),
            "PARSER_LINKING_MG_REPLAY_ROOTS": json.dumps(roots),
        },
    )


def run_driver_checks(repo: Path) -> None:
    """Run the repository checks that run the two example drivers.

    Parameters
    ----------
    repo : Path
        The staged repository root.

    Raises
    ------
    subprocess.CalledProcessError
        If a check fails.
    """
    _, drivers = repository_checks(repo)
    run(sys.executable, "-m", "pytest", "-q", *drivers, cwd=repo)


def run_unit_tests(repo: Path, packages: dict[str, Path]) -> None:
    """Run the repository checks that load the ``recordings`` client.

    Parameters
    ----------
    repo : Path
        The staged repository root.
    packages : dict[str, Path]
        Every staged or pinned package's directory by name.

    Raises
    ------
    subprocess.CalledProcessError
        If a check fails.
    """
    roots = [str(source_root(directory)) for directory in packages.values()]
    run_recording_checks(repo, roots)


def run_example_drivers(repo: Path, packages: dict[str, Path]) -> None:
    """Run the repository checks that run the two example drivers.

    Parameters
    ----------
    repo : Path
        The staged repository root.
    packages : dict[str, Path]
        Every staged or pinned package's directory by name. The drivers load
        their client through its lockfile and do not read it.

    Raises
    ------
    subprocess.CalledProcessError
        If a check fails.
    """
    run_driver_checks(repo)


CHECKS_CLIENTS: dict[str, tuple[str, Callable[[Path, dict[str, Path]], None]]] = {
    "examples": ("examples/examples", run_example_drivers),
    "recordings": ("examples/recordings", run_unit_tests),
}
"""Each client the repository checks load, with its package path and the
checks that need it built: the client name maps to the ``[source].packages``
entry that is locked and built, and to the function that then runs against the
staged repository and every staged package."""


def checks(cfg: dict, client: str) -> None:
    """Run the repository-level checks that need one client built.

    The checks split by the client they load through its lockfile, as
    ``CHECKS_CLIENTS`` records. The part for a client locks and builds its
    package, then runs the checks that load it. Together the parts run what
    ``source`` runs after it has locked and built every package, with the
    same commands and environment, and each builds one client instead of two.

    Parameters
    ----------
    cfg : dict
        The parsed ``.github/qvr-ci.toml``.
    client : str
        A key of ``CHECKS_CLIENTS``.

    Raises
    ------
    ValueError
        If the client is unknown or its package is not a ``[source].packages``
        entry.
    subprocess.CalledProcessError
        If a command fails.
    """
    if client not in CHECKS_CLIENTS:
        raise ValueError(
            f"Unknown client {client!r}; choose one of {', '.join(CHECKS_CLIENTS)}."
        )
    path, runner = CHECKS_CLIENTS[client]
    if path not in cfg["source"]["packages"]:
        raise ValueError(f"The checks load {path}, which is not staged.")
    member_manifests(ROOT)
    check_workspace_tool()
    with TemporaryDirectory(prefix="qvr-workspace-") as tmp:
        stage = Path(tmp).resolve()
        repo, _, packages = stage_workspace(cfg, stage)
        run("qvr", "lock", cwd=repo / path)
        run("qvr", "build", "--offline", cwd=repo / path)
        runner(repo, packages)


MODEL_DECLARATION = re.compile(r"^model [A-Za-z_][A-Za-z0-9_]*", re.MULTILINE)
"""The start of a ``model`` declaration, which ``qvr test`` does not check."""


def model_pages(directory: Path) -> list[Path]:
    """List the literate pages of a package that declare a model.

    Parameters
    ----------
    directory : Path
        The package directory, which holds a ``qvr.toml``.

    Returns
    -------
    list of Path
        Every ``*.qvr.md`` page under the package's source directory with a
        line that starts a ``model`` declaration, in path order.
    """
    return sorted(
        page
        for page in source_root(directory).rglob("*.qvr.md")
        if MODEL_DECLARATION.search(page.read_text(encoding="utf-8"))
    )


def models(cfg: dict, member: str) -> None:
    """Check every page of a member or client that declares a model.

    ``qvr test`` runs tests, properties and laws but not the obligations of a
    ``model`` declaration, which ``qvr check`` discharges.

    Parameters
    ----------
    cfg : dict
        The parsed ``.github/qvr-ci.toml``.
    member : str
        The name of a workspace member or of a ``[source].packages`` entry.

    Raises
    ------
    ValueError
        If no member or source package has that name.
    subprocess.CalledProcessError
        If a model's check fails.
    """
    directories = {name: ROOT / path for name, (path, _) in member_manifests(ROOT).items()}
    directories.update(
        (read(ROOT / path / "qvr.toml")["package"]["name"], ROOT / path)
        for path in cfg["source"]["packages"]
    )
    if member not in directories:
        raise ValueError(f"No member or source package is named {member!r}.")
    directory = directories[member]
    for page in model_pages(directory):
        run(
            "qvr", "check", "--no-cache", "--root", str(source_root(directory)), str(page),
            cwd=directory,
        )


def github_api(path: str) -> dict:
    return json.loads(subprocess.check_output(("gh", "api", path), text=True))


def release_identity(cfg: dict) -> dict:
    row = cfg["release"]
    repo, branch, did, version, workspace = (
        row["repository"],
        row["branch"],
        row["publisher"],
        row["version"],
        row["workspace"],
    )
    if (
        not SLUG.fullmatch(repo)
        or not DID.fullmatch(did)
        or not VERSION.fullmatch(version)
        or not NAME.fullmatch(workspace)
        or not isinstance(row.get("exact_members", False), bool)
    ):
        raise ValueError("Invalid workspace release configuration.")
    if (
        os.environ.get("GITHUB_REPOSITORY") != repo
        or os.environ.get("GITHUB_EVENT_NAME") != "release"
    ):
        raise ValueError(
            "Publication requires a release event from the workspace repository."
        )
    release_event = json.loads(
        Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
    )
    release, tag = release_event["release"], f"v{version}"
    if (
        release_event["action"] != "published"
        or release["tag_name"] != tag
        or release["draft"]
        or release["prerelease"]
        or os.environ.get("GITHUB_REF") != f"refs/tags/{tag}"
    ):
        raise ValueError(
            "The stable GitHub release tag must match the workspace version."
        )
    event_sha = os.environ.get("GITHUB_SHA", "")
    if not SHA.fullmatch(event_sha):
        raise ValueError("The release event must identify a complete Git revision.")
    commit = git("rev-parse", f"{event_sha}^{{commit}}")
    if (
        git("rev-parse", "HEAD") != commit
        or git("rev-parse", f"refs/tags/{tag}^{{commit}}") != commit
    ):
        raise ValueError(
            "The checkout, tag, and release event must identify the same commit."
        )
    git("merge-base", "--is-ancestor", commit, f"refs/remotes/origin/{branch}")
    return {
        "tag": tag,
        "git": f"https://github.com/{repo}.git",
        "commit": commit,
        **row,
    }


SYSTEMS = ("ubuntu-latest", "macos-15")
LAYOUT_JOB = "Check the workspace layout"
LAYOUT_STEP = "Check the members and list them"
SOURCE_JOB = "Check {member} ({system})"
SOURCE_STEP = "Check the member against its path-linked siblings"
EXTRAS_JOB = "Check the {client} repository checks ({system})"
EXTRAS_STEP = "Run the repository checks that load the client"


def required_checks(cfg: dict) -> dict[str, str]:
    """Name every job of the main check and the step that must pass in it.

    Parameters
    ----------
    cfg : dict
        The parsed ``.github/qvr-ci.toml``.

    Returns
    -------
    dict[str, str]
        The step that must succeed, by the name of the job that holds it:
        the layout check, one source check per member and per
        ``[source].packages`` entry on each runner, and the repository
        checks of each client on each runner.
    """
    names = list(member_manifests(ROOT))
    names.extend(
        read(ROOT / path / "qvr.toml")["package"]["name"]
        for path in cfg["source"]["packages"]
    )
    required = {LAYOUT_JOB: LAYOUT_STEP}
    for system in SYSTEMS:
        for client in CHECKS_CLIENTS:
            required[EXTRAS_JOB.format(client=client, system=system)] = EXTRAS_STEP
        for name in names:
            required[SOURCE_JOB.format(member=name, system=system)] = SOURCE_STEP
    return required


def require_main_ci(identity: dict, cfg: dict) -> None:
    repo, branch, commit = (
        identity["repository"],
        identity["branch"],
        identity["commit"],
    )
    if github_api(f"repos/{repo}")["private"]:
        raise ValueError(
            "Make the repository public before publishing AT Protocol records."
        )
    query = urlencode(
        {"head_sha": commit, "branch": branch, "event": "push", "status": "success"}
    )
    actions = f"repos/{repo}/actions"
    required = required_checks(cfg)
    for workflow in github_api(f"{actions}/workflows/check.yml/runs?{query}")[
        "workflow_runs"
    ]:
        if (
            workflow["head_sha"] != commit
            or workflow["head_branch"] != branch
            or workflow["event"] != "push"
            or workflow["status"] != "completed"
            or workflow["conclusion"] != "success"
        ):
            continue
        jobs = github_api(f"{actions}/runs/{workflow['id']}/jobs")["jobs"]
        passed = {
            job["name"]
            for job in jobs
            if job["head_sha"] == commit
            and job["conclusion"] == "success"
            and any(
                step["name"] == required.get(job["name"])
                and step["conclusion"] == "success"
                for step in job["steps"]
            )
        }
        if required.keys() <= passed:
            return
    raise ValueError(
        "The layout check, every source check and the repository tests must pass "
        "on the tagged main commit."
    )


def check_existing(identity: dict, member: dict, publisher):
    version = Version.parse(member["version"])
    if version not in publisher.versions(member["name"]):
        return None
    record = publisher.version(member["name"], version)
    entry = record.entry
    if (
        version not in publisher.available(member["name"])
        or entry.url != identity["git"]
        or entry.subdir != member["path"]
        or sorted(module.path for module in entry.modules) != member["modules"]
    ):
        raise ValueError(f"{record.uri} is yanked or pins different source or modules.")
    expected = {
        name: (value["version"], value["package"][1:].rsplit("/", 1)[0])
        for name, value in member["dependencies"].items()
    }
    actual = {
        item.name: (item.minimum.render(), item.package.split("/")[2])
        for item in entry.dependencies
    }
    if expected != actual:
        raise ValueError(f"{record.uri} pins different dependencies.")
    if entry.commit != identity["commit"]:
        if identity.get("exact_members", False):
            raise ValueError(f"{record.uri} must pin this release commit.")
        path = member["path"]
        old_tree = git(
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{entry.commit}:{path}",
            cwd=ROOT,
        )
        new_tree = git(
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{identity['commit']}:{path}",
            cwd=ROOT,
        )
        if old_tree != new_tree:
            raise ValueError(
                f"{record.uri} differs from {path}; publish an updated member version."
            )
    return record


def plan(cfg: dict, output: Path) -> None:
    identity = release_identity(cfg)
    require_main_ci(identity, cfg)
    members = ordered_members(member_manifests(ROOT), identity["publisher"])
    names = {member["name"] for member in members}
    publisher = atindex.Publisher.open(identity["publisher"])
    for member in members:
        check_existing(identity, member, publisher)
        for name, ref in member["dependencies"].items():
            if name in names:
                continue
            actor = ref["package"][1:].rsplit("/", 1)[0]
            dependency = atindex.Publisher.open(actor)
            minimum = Version.parse(ref["version"])
            if not any(
                minimum.compatible(version) and version.key() >= minimum.key()
                for version in dependency.available(name)
            ):
                raise ValueError(
                    f"No available external dependency satisfies {ref['package']}@{ref['version']}."
                )
    data = json.dumps(
        {"identity": identity, "members": members}, sort_keys=True
    ).encode()
    output.write_bytes(data)
    if github_output := os.environ.get("GITHUB_OUTPUT"):
        with Path(github_output).open("a", encoding="utf-8") as stream:
            stream.write(f"sha256={sha256(data).hexdigest()}\n")
    print(
        f"Planned {identity['workspace']} {identity['version']} with {len(members)} packages at {identity['commit']}."
    )


def check_workspace_tool() -> None:
    help_text = subprocess.check_output(
        ("qvr", "publish-workspace", "--help"), text=True
    )
    if any(
        option not in help_text
        for option in ("--exact-members", "--dry-run", "--check")
    ):
        raise ValueError(
            "The runtime must support exact workspace publication and public read-back."
        )


def workspace_command(identity: dict, *options: str) -> None:
    if identity.get("exact_members", False):
        options = ("--exact-members", *options)
    run(
        "qvr",
        "publish-workspace",
        identity["workspace"],
        identity["version"],
        "--git",
        identity["git"],
        "--rev",
        identity["commit"],
        "--publisher",
        "at://" + identity["publisher"],
        "--display-name",
        identity["display_name"],
        "--description",
        identity["description"],
        "--docs",
        f"{identity['git'].removesuffix('.git')}/blob/{identity['commit']}/README.md",
        "--json",
        *options,
    )


def publish(cfg: dict, file: Path) -> None:
    identity = release_identity(cfg)
    require_main_ci(identity, cfg)
    if not os.environ.get("QVR_ATPROTO_IDENTIFIER") or not os.environ.get(
        "QVR_ATPROTO_APP_PASSWORD"
    ):
        raise ValueError(
            "Configure the publisher credential in the package-index environment."
        )
    data = file.read_bytes()
    members = ordered_members(member_manifests(ROOT), identity["publisher"])
    if sha256(data).hexdigest() != os.environ.get(
        "QVR_PUBLICATION_PLAN_SHA256"
    ) or json.loads(data) != {"identity": identity, "members": members}:
        raise ValueError("The approved plan must match this checkout and its digest.")

    # Fail before publishing any member if the runner lacks workspace support.
    check_workspace_tool()
    actor = "at://" + identity["publisher"]
    public = atindex.connect_repository(actor)
    owned = atindex.connect_owned_repository(actor)
    cache = GitCache(ROOT / ".qvr" / "publish")
    for member in members:
        existing = check_existing(identity, member, atindex.Publisher(public))
        if existing is not None:
            print(f"Reusing {existing.uri}.")
            continue
        # A first release resolves a sibling through the public PDS only after
        # that sibling has been written. This preflight runs before each write.
        entry, _ = package_release.publish_record(
            actor,
            identity["git"],
            identity["commit"],
            cache,
            repository=public,
            subdir=member["path"],
            dry_run=True,
        )
        atindex.Publisher(owned).publish(entry)
        if check_existing(identity, member, atindex.Publisher(public)) is None:
            raise ValueError(
                f"The published record for {member['name']} is not readable."
            )
    install_as_consumer(identity, members, atindex.Publisher(public))
    workspace_command(identity, "--dry-run")
    workspace_command(identity)


def install_as_consumer(identity: dict, members: list[dict], publisher) -> None:
    read_only = dict(os.environ)
    for key in ("QVR_ATPROTO_IDENTIFIER", "QVR_ATPROTO_APP_PASSWORD", "GH_TOKEN"):
        read_only.pop(key, None)
    with TemporaryDirectory(prefix="qvr-workspace-consumer-") as tmp:
        consumer = Path(tmp)
        manifest = {
            "package": {
                "name": "release_check",
                "version": "0.1.0",
                "modules": ["release_check"],
            },
            "dependencies": {},
        }
        records = {}
        for member in members:
            name = member["name"]
            record = check_existing(identity, member, publisher)
            if record is None:
                raise ValueError(f"Missing published version of {name}.")
            records[name] = record
            manifest["dependencies"][name] = {
                "version": member["version"],
                "package": f"@{identity['publisher']}/{name}",
            }
        (consumer / "qvr.toml").write_text(tomlkit.dumps(manifest), encoding="utf-8")
        (consumer / "release_check.qvr").write_text(
            "".join(f"import {member['modules'][0]}\n" for member in members),
            encoding="utf-8",
        )
        run("qvr", "lock", cwd=consumer, env=read_only)
        for package in read(consumer / "qvr.lock")["package"]:
            if (record := records.pop(package["name"], None)) is not None:
                if (package["commit"], package["record"], package["version"]) != (
                    record.entry.commit,
                    record.cid,
                    record.entry.version.render(),
                ):
                    raise ValueError("The consumer locked a different package release.")
        if records:
            raise ValueError("The consumer is missing one or more requested members.")
        run("qvr", "fetch", cwd=consumer, env=read_only)
        run(
            "qvr",
            "build",
            "--offline",
            cwd=consumer,
            env=dict(read_only, GIT_ALLOW_PROTOCOL=""),
        )


def verify(cfg: dict) -> None:
    identity = release_identity(cfg)
    publisher = atindex.Publisher.open(identity["publisher"])
    for member in ordered_members(member_manifests(ROOT), identity["publisher"]):
        if check_existing(identity, member, publisher) is None:
            raise ValueError(f"Missing published version of {member['name']}.")
    workspace_command(identity, "--check")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("source", "checks", "models", "plan", "publish", "verify"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--client", choices=tuple(CHECKS_CLIENTS))
    parser.add_argument("--member")
    args = parser.parse_args()
    cfg = read(CONFIG)
    if args.mode in {"plan", "publish"}:
        if args.plan is None:
            parser.error("--plan is required")
        {"plan": plan, "publish": publish}[args.mode](cfg, args.plan)
    else:
        if args.mode == "checks":
            if args.client is None:
                parser.error("--client is required")
            checks(cfg, args.client)
        elif args.mode == "models":
            if args.member is None:
                parser.error("--member is required")
            models(cfg, args.member)
        else:
            {"source": source, "verify": verify}[args.mode](cfg)


if __name__ == "__main__":
    main()
