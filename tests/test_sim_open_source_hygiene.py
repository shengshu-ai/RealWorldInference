"""Simulation code must not reference machine-specific or private details.

The public check covers generic patterns only. Organisation-specific words are
never stored in the repository (not even hashed: short words are trivially
recovered by hashing a candidate list). To scan for them, point
``RWI_HYGIENE_DENYLIST`` at an untracked file with one word or regular
expression per line; the extra check is skipped when the variable is unset.
"""

import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", ".git"}

GENERIC_PATTERNS = {
    "absolute machine path": re.compile(r"(?<![\w.])/(mnt|home|Users|root)/[\w.-]"),
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*[a-zA-Z]"),
    "private IP address": re.compile(
        r"(?<![\d.])(10\.\d{1,3}|192\.168|172\.(1[6-9]|2\d|3[01])|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
        r"\.\d{1,3}\.\d{1,3}(?![\d.])"
    ),
}


def _scanned_files():
    for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "controllers", "simulation")):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            yield os.path.join(dirpath, name)
    tests_dir = os.path.join(ROOT, "tests")
    for name in sorted(os.listdir(tests_dir)):
        if name.startswith("test_sim_"):
            yield os.path.join(tests_dir, name)


def _load_denylist():
    path = os.environ.get("RWI_HYGIENE_DENYLIST")
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return [re.compile(line.strip(), re.IGNORECASE)
                for line in f if line.strip() and not line.startswith("#")]


def _scan(patterns):
    hits = []
    for path in _scanned_files():
        rel = os.path.relpath(path, ROOT)
        try:
            with open(path, encoding="utf-8") as f:
                lines = list(f)
        except UnicodeDecodeError:
            hits.append(f"{rel}: binary file")
            continue
        for lineno, line in enumerate(lines, 1):
            for label, pattern in patterns:
                if pattern.search(line):
                    hits.append(f"{rel}:{lineno}: {label}")
    return hits


class OpenSourceHygieneTest(unittest.TestCase):
    def test_no_machine_specific_details(self):
        hits = _scan(list(GENERIC_PATTERNS.items()))
        self.assertEqual(hits, [], "\n".join(hits))

    @unittest.skipUnless(os.environ.get("RWI_HYGIENE_DENYLIST"),
                         "set RWI_HYGIENE_DENYLIST to scan for private words")
    def test_no_private_words(self):
        # Report only the location; the matched word itself stays private.
        hits = _scan([("private word", p) for p in _load_denylist()])
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
