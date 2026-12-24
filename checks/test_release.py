"""Exercise the release order and recovery without a publisher credential."""

from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from quivers.packages import atindex
from quivers.packages import release
from quivers.packages.versions import Version

# The source check resolves dependencies through temporary local manifests.
# Release fixtures exercise the authored, publisher-qualified declarations.
ROOT = Path(
    os.environ.get("QVR_CI_SOURCE_ROOT")
    or os.environ.get("PARSER_LINKING_RELEASE_ROOT")
    or Path(__file__).resolve().parents[1]
).resolve()
CI_SCRIPT = ROOT / ".github" / "qvr-ci.py"
spec = importlib.util.spec_from_file_location("qvr_ci", CI_SCRIPT)
if spec is None or spec.loader is None:
    raise ImportError(f"{CI_SCRIPT} cannot be loaded as a module.")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class MemoryPublisher:
    def __init__(self, records):
        self.records = records

    def versions(self, name):
        return tuple(version for package, version in self.records if package == name)

    available = versions

    def version(self, name, version):
        return self.records[name, version]

    def publish(self, entry):
        self.records[entry.name, entry.version] = SimpleNamespace(
            uri=f"at://test/{entry.name}/{entry.version.render()}", entry=entry
        )


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.config = ci.read(ci.CONFIG)
        self.identity = {
            **self.config["release"],
            "tag": f"v{self.config['release']['version']}",
            "git": "https://github.com/aaronstevenwhite/parser-linking.git",
            "commit": "a" * 40,
        }
        self.manifests = ci.member_manifests(ROOT)
        self.members = ci.ordered_members(self.manifests, self.identity["publisher"])
        self.records = {}
        self.actions = []

    def make_entry(self, member):
        return SimpleNamespace(
            url=self.identity["git"],
            commit=self.identity["commit"],
            subdir=member["path"],
            name=member["name"],
            version=Version.parse(member["version"]),
            modules=[SimpleNamespace(path=path) for path in member["modules"]],
            dependencies=[
                SimpleNamespace(
                    name=name,
                    package=f"at://{ref['package'][1:].rsplit('/', 1)[0]}/dev.quivers.package.package/{name}",
                    minimum=Version.parse(ref["version"]),
                )
                for name, ref in member["dependencies"].items()
            ],
        )

    def dry_run(self, actor, origin, commit, cache, *, repository, subdir, dry_run):
        """Stand in for ``release.publish_record`` and check how it is called."""
        member = next(member for member in self.members if member["path"] == subdir)
        self.assertTrue(dry_run)
        self.assertEqual(actor, "at://" + self.identity["publisher"])
        self.assertEqual(origin, self.identity["git"])
        self.assertEqual(commit, self.identity["commit"])
        self.assertIsInstance(cache, ci.GitCache)
        self.assertIs(repository, self.records)
        for name in member["dependencies"]:
            if name in self.manifests:
                self.assertTrue(any(package == name for package, _ in self.records))
        self.actions.append(member["name"])
        return self.make_entry(member), None

    def release(self, *, mismatch=False, missing_cli=False):
        plan = json.dumps({"identity": self.identity, "members": self.members}).encode()
        env = {
            "QVR_ATPROTO_IDENTIFIER": "fixture.example",
            "QVR_ATPROTO_APP_PASSWORD": "fixture",
            "QVR_PUBLICATION_PLAN_SHA256": sha256(plan).hexdigest()
            if not mismatch
            else "0" * 64,
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_bytes(plan)
            with (
                patch.object(ci, "release_identity", return_value=self.identity),
                patch.object(ci, "require_main_ci"),
                patch.object(
                    ci,
                    "check_workspace_tool",
                    side_effect=FileNotFoundError if missing_cli else None,
                ),
                patch.object(
                    ci,
                    "install_as_consumer",
                    side_effect=lambda *_: self.actions.append("install"),
                ),
                patch.object(
                    ci,
                    "workspace_command",
                    side_effect=lambda _, *args: self.actions.append(
                        ("workspace", args)
                    ),
                ),
                patch.object(atindex, "connect_repository", return_value=self.records),
                patch.object(
                    atindex, "connect_owned_repository", return_value=self.records
                ),
                patch.object(atindex, "Publisher", side_effect=MemoryPublisher),
                patch.object(release, "publish_record", side_effect=self.dry_run),
                patch.dict(os.environ, env),
            ):
                ci.publish(self.config, path)

    def test_partial_release_recovers_and_writes_workspace_last(self):
        first = self.members[0]
        entry = self.make_entry(first)
        self.records[entry.name, entry.version] = SimpleNamespace(
            uri="at://fixture/partial", entry=entry
        )
        self.release()
        expected_workspace = [
            "install",
            ("workspace", ("--dry-run",)),
            ("workspace", ()),
        ]
        self.assertEqual(
            self.actions,
            [member["name"] for member in self.members[1:]] + expected_workspace,
        )
        self.assertEqual(len(self.records), len(self.members))
        self.actions.clear()
        self.release()
        self.assertEqual(self.actions, expected_workspace)

    def test_mismatched_plan_and_missing_workspace_cli_never_write(self):
        with self.assertRaisesRegex(ValueError, "approved plan"):
            self.release(mismatch=True)
        with self.assertRaises(FileNotFoundError):
            self.release(missing_cli=True)
        self.assertEqual(self.records, {})
        self.assertEqual(self.actions, [])

    def test_conflicting_preexisting_record_is_refused(self):
        member = self.members[0]
        entry = self.make_entry(member)
        entry.subdir = "packages/different"
        self.records[entry.name, entry.version] = SimpleNamespace(
            uri="at://fixture/collision", entry=entry
        )
        with self.assertRaisesRegex(ValueError, "pins different"):
            ci.check_existing(self.identity, member, MemoryPublisher(self.records))

    def test_workspace_members_must_satisfy_internal_minimum_versions(self):
        upstream = self.manifests["state_measures"][1]["package"]
        minimum = self.manifests["parser_observers"][1]["dependencies"][
            "state_measures"
        ]["version"]
        version = Version.parse(upstream["version"])
        compatible = version.with_(patch=version.patch + 1).render()
        upstream["version"] = compatible
        ordered = ci.ordered_members(self.manifests, self.identity["publisher"])
        selected = {member["name"]: member for member in ordered}
        self.assertEqual(selected["state_measures"]["version"], compatible)
        self.assertEqual(
            selected["parser_observers"]["dependencies"]["state_measures"]["version"],
            minimum,
        )
        incompatible = Version(major=version.major + 1, minor=0, patch=0).render()
        upstream["version"] = incompatible
        with self.assertRaisesRegex(ValueError, "workspace member version"):
            ci.ordered_members(self.manifests, self.identity["publisher"])

    def test_only_unchanged_member_trees_can_reuse_existing_versions(self):
        member = self.members[0]
        entry = self.make_entry(member)
        record = SimpleNamespace(uri="at://fixture/older-member", entry=entry)
        publisher = MemoryPublisher({(entry.name, entry.version): record})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ci.git("init", "-q", cwd=root)
            directory = root / member["path"]
            directory.mkdir(parents=True)
            page = directory / "README.md"
            page.write_text("First member release.\n", encoding="utf-8")

            def commit(message):
                ci.git("add", ".", cwd=root)
                ci.git(
                    "-c",
                    "user.name=Release Test",
                    "-c",
                    "user.email=test@example.org",
                    "commit",
                    "-qm",
                    message,
                    cwd=root,
                )
                return ci.git("rev-parse", "HEAD", cwd=root)

            entry.commit = commit("Publish the member")
            (root / "README.md").write_text("Workspace release.\n", encoding="utf-8")
            self.identity["commit"] = commit("Update the workspace only")
            with patch.object(ci, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "must pin this release commit"):
                    ci.check_existing(self.identity, member, publisher)
                self.identity["exact_members"] = False
                self.assertIs(
                    ci.check_existing(self.identity, member, publisher), record
                )
                page.write_text("Edited member.\n", encoding="utf-8")
                self.identity["commit"] = commit("Change the member")
                with self.assertRaisesRegex(
                    ValueError, "publish an updated member version"
                ):
                    ci.check_existing(self.identity, member, publisher)

    def test_workspace_can_be_opened_through_a_system_directory_symlink(self):
        with TemporaryDirectory() as tmp:
            link = Path(tmp) / "source"
            link.symlink_to(ROOT, target_is_directory=True)
            self.assertEqual(ci.member_manifests(link), self.manifests)

    def test_cycle_and_local_dependency_are_rejected(self):
        state = self.manifests["state_measures"][1]
        state["dependencies"] = {
            "parser_observers": {
                "version": self.manifests["parser_observers"][1]["package"]["version"],
                "package": f"@{self.identity['publisher']}/parser_observers",
            }
        }
        with self.assertRaisesRegex(ValueError, "cycle"):
            ci.ordered_members(self.manifests, self.identity["publisher"])
        state["dependencies"] = {"parser_observers": {"path": "../parser_observers"}}
        with self.assertRaisesRegex(ValueError, "publisher-qualified"):
            ci.ordered_members(self.manifests, self.identity["publisher"])

    def test_package_links_are_checked_outside_code_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qvr-workspace.toml").write_text(
                '[workspace]\nmembers = ["packages/solo"]\n'
            )
            member = root / "packages" / "solo"
            member.mkdir(parents=True)
            (member / "qvr.toml").write_text(
                '[package]\nname = "solo"\nversion = "0.1.0"\nmodules = ["solo"]\n'
            )
            (member / "CHANGELOG.md").write_text("# Changelog\n")
            (member / "solo.qvr.md").write_text(
                "A type `Forward[Source, Channel](EEG)` is code, not a link.\n"
            )
            readme = member / "README.md"
            readme.write_text("See [`solo`](solo.qvr.md).\n")
            self.assertEqual(set(ci.member_manifests(root)), {"solo"})
            readme.write_text("See [`solo`](missing.qvr.md).\n")
            with self.assertRaisesRegex(ValueError, "unresolved package link"):
                ci.member_manifests(root)
            readme.write_text("See [the guide](../../README.md).\n")
            (root / "README.md").write_text("# Workspace\n")
            with self.assertRaisesRegex(ValueError, "unresolved package link"):
                ci.member_manifests(root)


class RepositoryChecksTest(unittest.TestCase):
    def test_every_check_file_runs_under_one_client(self):
        recordings, drivers = ci.repository_checks(ROOT)
        found = sorted(
            str(file.relative_to(ROOT)) for file in (ROOT / "checks").glob("test_*.py")
        )
        self.assertEqual(sorted(recordings + drivers), found)
        self.assertFalse(set(recordings) & set(drivers))

    def test_each_declared_model_is_checked(self):
        pages = ci.model_pages(ROOT / "packages" / "state_measures")
        attachment = ROOT / "packages/state_measures/src/state_measures/attachment.qvr.md"
        self.assertIn(attachment, pages)
        with TemporaryDirectory() as tmp:
            package = Path(tmp)
            (package / "src").mkdir()
            (package / "qvr.toml").write_text(
                '[package]\nname = "p"\nsource = "src"\n', encoding="utf-8"
            )
            declared = package / "src" / "declared.qvr.md"
            declared.write_text("```qvr\nmodel M of T\n```\n", encoding="utf-8")
            (package / "src" / "prose.qvr.md").write_text(
                "A model of the data.\n\n```qvr\ndefine f() : Int !{} =\n    1\n```\n",
                encoding="utf-8",
            )
            self.assertEqual(ci.model_pages(package), [declared])

    def test_the_models_step_checks_every_model_page(self):
        calls = []
        with patch.object(ci, "run", side_effect=lambda *args, **kwargs: calls.append(args)):
            ci.models({"source": {"packages": []}}, "state_measures")
        member = ROOT / "packages" / "state_measures"
        expected = [
            ("qvr", "check", "--no-cache", "--root", str(ci.source_root(member)), str(page))
            for page in ci.model_pages(member)
        ]
        self.assertTrue(expected)
        self.assertEqual(calls, expected)
        with self.assertRaisesRegex(ValueError, "No member or source package"):
            ci.models({"source": {"packages": []}}, "absent")

    def test_the_models_step_fails_on_a_model_that_breaks_a_law(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp)
            shutil.copy(ROOT / "qvr-workspace.toml", copy / "qvr-workspace.toml")
            shutil.copytree(ROOT / "packages", copy / "packages")
            attachment = copy / "packages/state_measures/src/state_measures/attachment.qvr.md"
            text = attachment.read_text(encoding="utf-8")
            # `rename_ref` must exchange the two sites; fixing the second
            # breaks the law that renaming twice is the identity.
            exchange = "            SiteB =>\n                return SiteA\n"
            self.assertEqual(text.count(exchange), 1)
            with patch.object(ci, "ROOT", copy):
                ci.models({"source": {"packages": []}}, "state_measures")
                attachment.write_text(
                    text.replace(exchange, "            SiteB =>\n                return SiteB\n"),
                    encoding="utf-8",
                )
                with self.assertRaises(subprocess.CalledProcessError):
                    ci.models({"source": {"packages": []}}, "state_measures")

    def test_a_missing_driver_check_is_refused(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "checks").mkdir()
            (repo / "checks" / "test_other.py").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not exist"):
                ci.repository_checks(repo)


if __name__ == "__main__":
    unittest.main()
