#!/usr/bin/env python3
"""Copy curated career/job-search-relevant notes from the Obsidian vault into the local corpus.

Hand-picked, not a whole-vault crawl: only vault notes that are actually
career/job-search relevant get copied. See data/corpus/vault/ for the result.
Re-run any time to pick up edits to the source notes.
"""

import shutil
from pathlib import Path

VAULT = Path(r"C:\Users\albat\OneDrive\Documents\Obsidian Vault")
DEST = Path(__file__).resolve().parent / "data" / "corpus" / "vault"

CAREER_NOTES = [
    "Projects/career-ops.md",
    "Projects/job-hunter.md",
]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for rel_path in CAREER_NOTES:
        src = VAULT / rel_path
        if not src.exists():
            print(f"SKIP (not found): {rel_path}")
            continue
        dst = DEST / Path(rel_path).name
        shutil.copy2(src, dst)
        print(f"Copied: {rel_path} -> data/corpus/vault/{dst.name}")


if __name__ == "__main__":
    main()
