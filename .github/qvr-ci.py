"""Check the QVR workspace and publish a verified GitHub release."""

from __future__ import annotations

import argparse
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


def source(cfg: dict) -> None:
    member_manifests(ROOT)
    check_workspace_tool()
    with TemporaryDirectory(prefix="qvr-workspace-") as tmp:
        stage = Path(tmp).resolve()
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
        run("qvr", "lock", "--workspace", cwd=repo)
        run("qvr", "build", "--workspace", "--offline", cwd=repo)
        for directory in sources:
            run("qvr", "lock", cwd=directory)
            run("qvr", "build", "--offline", cwd=directory)
        run(
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "checks",
            cwd=repo,
            env={**os.environ, "PARSER_LINKING_RELEASE_ROOT": str(ROOT)},
        )
        def source_root(directory: Path) -> Path:
            manifest = read(directory / "qvr.toml")["package"]
            return directory / manifest.get("source", ".")

        paths = [source_root(repo / path) for path, _ in member_manifests(repo).values()]
        paths.extend(source_root(directory) for directory in sources)
        roots = [str(source_root(directory)) for directory in packages.values()]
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
        run(
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "checks",
            "-p",
            "test_mg_replay_memory.py",
            cwd=repo,
            env={
                **os.environ,
                "PARSER_LINKING_MG_REPLAY_ROOTS": json.dumps(roots),
            },
        )
        for example in ("fit_parse_timecourse", "semiring_example"):
            run(sys.executable, "-m", f"examples.examples.benchmarks.{example}", cwd=repo)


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


def require_main_ci(identity: dict) -> None:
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
    checked = {
        "Check literate sources (ubuntu-latest)",
        "Check literate sources (macos-15)",
    }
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
                step["name"] == "Run python .github/qvr-ci.py source"
                and step["conclusion"] == "success"
                for step in job["steps"]
            )
        }
        if checked <= passed:
            return
    raise ValueError("Both source checks must pass on the tagged main commit.")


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
    require_main_ci(identity)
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
    require_main_ci(identity)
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
    parser.add_argument("mode", choices=("source", "plan", "publish", "verify"))
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    cfg = read(CONFIG)
    if args.mode in {"plan", "publish"}:
        if args.plan is None:
            parser.error("--plan is required")
        {"plan": plan, "publish": publish}[args.mode](cfg, args.plan)
    else:
        {"source": source, "verify": verify}[args.mode](cfg)


if __name__ == "__main__":
    main()
