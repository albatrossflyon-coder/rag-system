import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestNoFlyDevInReadme(unittest.TestCase):

    def test_readme_does_not_name_fly_dev(self):
        readme = (REPO_ROOT / "README.md").read_text()
        self.assertNotIn("fly.dev", readme,
                         "README.md must not reference fly.dev")

    def test_every_command_in_local_section_names_an_existing_file(self):
        readme = (REPO_ROOT / "README.md").read_text()

        # Extract the fenced block that starts with "pip install -r requirements.txt"
        m = re.search(
            r"Run it on your own computer.*?```bash\n(.*?)```",
            readme,
            re.DOTALL,
        )
        self.assertIsNotNone(m,
                             "Expected a 'Run it on your own computer' section "
                             "with a bash block in README.md")
        block = m.group(1).strip()
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        self.assertGreater(len(lines), 0, "Expected at least one command line")

        # Map each command line to the file it references
        # pip install -r requirements.txt  ->  requirements.txt
        # python api/main.py              ->  api/main.py
        # python query_local.py "..." --answer  ->  query_local.py
        file_map = {
            "requirements.txt": "requirements.txt",
            "api/main.py": "api/main.py",
            "query_local.py": "query_local.py",
        }

        for line in lines:
            found = False
            for key, path in file_map.items():
                if key in line:
                    found = True
                    p = REPO_ROOT / path
                    self.assertTrue(
                        p.is_file(),
                        f"README command '{line}' references '{path}' "
                        f"which does not exist at {p}",
                    )
                    break
            if not found:
                # pip line references requirements.txt; verify it
                self.assertIn("requirements.txt", line,
                              f"Unrecognised command line: {line!r}")


if __name__ == "__main__":
    unittest.main()
