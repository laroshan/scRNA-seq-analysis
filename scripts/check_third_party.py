"""Check that scripts/third_party/moussa_lab.py matches the lab's code exactly.

It downloads code_updated_journal_version.py at the pinned commit, checks the file's SHA-256,
and compares the source text of every function and class we copied. Run:

    uv run python scripts/check_third_party.py
"""

import ast
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "e6d0f920076f045ec198c267202f5771688f9871"
URL = f"https://raw.githubusercontent.com/moussa-lab/BenchmarkingPCA-RP/{COMMIT}/code_updated_journal_version.py"
SHA256 = "5ae03bcdcea8454b1722d5113a7f203ecf2ba4d561bdd76d16f1cf84ca1aa6ad"
OURS = Path(__file__).resolve().parent / "third_party" / "moussa_lab.py"


def definitions(source):
    tree = ast.parse(source)
    return {node.name: ast.get_source_segment(source, node)
            for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def main():
    raw = urllib.request.urlopen(URL, timeout=60).read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        sys.exit(f"The lab's file changed: SHA-256 {digest}, expected {SHA256}")
    theirs = definitions(raw.decode("utf-8"))
    ours = definitions(OURS.read_text())
    ok = True
    for name, text in ours.items():
        same = theirs.get(name) == text
        ok &= same
        print(f"{'identical' if same else 'DIFFERENT':9s}  {name}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
