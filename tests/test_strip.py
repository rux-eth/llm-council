"""Checks that the fork has been stripped to the files the plugin keeps.

Standard library only. Runs on Python 3.9 and later.
"""

import ast
import hashlib
import os
import sys
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import netguard  # noqa: F401  (blocks network access when this file runs alone)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths removed from the original repository.
REMOVED_PATHS = (
    "frontend",
    "backend/main.py",
    "uv.lock",
    "pyproject.toml",
    "header.jpg",
    "CLAUDE.md",
    "main.py",
    "start.sh",
    ".python-version",
)

# Dependency manifests that must not exist. The project uses the standard
# library only and has no install step.
DEPENDENCY_MANIFESTS = (
    "pyproject.toml",
    "uv.lock",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "Pipfile",
)

# Kept files and their git blob hashes at upstream commit 92e1fcc.
# These files must stay byte-identical to the original. A later change that
# rewrites one of these files removes that file from this list in the same
# commit.
KEPT_FILES_UNCHANGED_FROM_UPSTREAM = {
    ".gitignore": "4c2041a5424645fd351a19e5f6acdce8a4d9a369",
    "backend/__init__.py": "659fe163a7a3210ffc083e83f67d204686051eee",
    "backend/config.py": "a9cf7c473e78e33c44231bf6581005f2147f1210",
    "backend/council.py": "5069abec98aaf945079e446d8f0d7537c50db090",
    "backend/storage.py": "180111da4ce413573425133b291f3076f8b0d5a4",
}


def _path(relative):
    return os.path.join(REPO_ROOT, *relative.split("/"))


def _git_blob_hash(data):
    header = b"blob " + str(len(data)).encode() + b"\0"
    return hashlib.sha1(header + data).hexdigest()


class StripTest(unittest.TestCase):
    def test_removed_paths_are_absent(self):
        for relative in REMOVED_PATHS:
            with self.subTest(path=relative):
                self.assertFalse(
                    os.path.lexists(_path(relative)),
                    "%s should have been removed" % relative,
                )

    def test_no_dependency_manifest(self):
        for relative in DEPENDENCY_MANIFESTS:
            with self.subTest(path=relative):
                self.assertFalse(
                    os.path.lexists(_path(relative)),
                    "%s should not exist" % relative,
                )

    def test_backend_python_files_parse(self):
        backend = _path("backend")
        names = sorted(n for n in os.listdir(backend) if n.endswith(".py"))
        self.assertTrue(names, "no Python files found in backend/")
        for name in names:
            with self.subTest(path="backend/" + name):
                with open(os.path.join(backend, name), "rb") as handle:
                    source = handle.read()
                ast.parse(source, filename=name)

    def test_kept_files_unchanged_from_upstream(self):
        for relative, expected in sorted(KEPT_FILES_UNCHANGED_FROM_UPSTREAM.items()):
            with self.subTest(path=relative):
                with open(_path(relative), "rb") as handle:
                    data = handle.read()
                self.assertEqual(_git_blob_hash(data), expected)


def tearDownModule():
    # Fails the run if any test recorded a blocked network attempt.
    netguard.check_no_attempts()


if __name__ == "__main__":
    unittest.main()
