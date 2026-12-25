"""Personal notes and job leads must never be committed: this repo is public."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = {"data/corpus/mcp-protocol.md", "data/corpus/superintendent-mcp.md"}


def test_only_the_general_notes_are_tracked():
    out = subprocess.run(["git", "ls-files", "data/corpus"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert set(out.stdout.split()) == SHARED


def test_a_new_personal_note_is_ignored():
    for name in ("data/corpus/my-resume.md", "data/corpus/job-hunter-leads.json", "data/corpus/vault/x.md"):
        assert subprocess.run(["git", "check-ignore", "-q", "--no-index", name], cwd=ROOT).returncode == 0, name
