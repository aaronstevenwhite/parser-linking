"""Check that the source checks reach every Python check of the repository."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tomllib
import unittest

# The source check runs this file from a staged copy of the package, and the
# tracked files and the workspace configuration are in the original checkout.
ROOT = Path(
    os.environ.get("QVR_CI_SOURCE_ROOT") or Path(__file__).resolve().parents[3]
).resolve()


class RepositoryChecksTest(unittest.TestCase):
    """The layout of the repository's Python checks."""

    def test_every_check_file_belongs_to_a_checked_package(self) -> None:
        """``qvr ci source`` runs only the ``checks`` of a member or client."""
        workspace = tomllib.loads(
            (ROOT / "qvr-workspace.toml").read_text(encoding="utf-8")
        )
        config = tomllib.loads(
            (ROOT / ".github" / "qvr-ci.toml").read_text(encoding="utf-8")
        )
        packages = [
            *workspace["workspace"]["members"],
            *config["source"]["packages"],
        ]
        listed = subprocess.check_output(
            ("git", "ls-files", "test_*.py", "*/test_*.py"), cwd=ROOT, text=True
        ).splitlines()
        self.assertTrue(listed)
        homes = {f"{path}/checks" for path in packages}
        stray = [name for name in listed if str(Path(name).parent) not in homes]
        self.assertEqual(stray, [])


if __name__ == "__main__":
    unittest.main()
