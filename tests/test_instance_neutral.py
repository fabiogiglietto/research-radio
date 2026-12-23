"""
Identity tests — the code must not carry one show's identity.

What identifies this deployment belongs in instance.env (public) or in GitHub
secrets and variables, so that a copy of the repository cannot run as this show.

No network, no API keys, no ffmpeg.
"""

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "config.py", ROOT / ".env.example"] + sorted(
    p for d in ("src", "scripts", ".github") for p in (ROOT / d).rglob("*")
    if p.suffix in {".py", ".yml", ".sh"}
)
IDENTITY = re.compile(r"giglietto|FG's|Eff-Gee", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+\[\]-]+@[\w-]+(?:\.[\w-]+)+")
ALLOWED_EMAIL = re.compile(
    r"@(example\.(com|org)|users\.noreply\.github\.com|v?\d[\d.]*)$")
DRIVE_ID = re.compile(r"\b1[\w-]{32}\b")

SHOW = ("import config as c; print('|'.join(str(v) for v in (c.FEED_URL, c.SHOW_NAME,"
        " c.PODCAST_WEBSITE, c.SPOTIFY_SHOW_ID, c.ZETTELKASTEN_TARBALL_URL)))")


def settings_in(repository):
    """Last line printed by config.py when GitHub Actions runs `repository`."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("FEED_", "SHOW_", "PODCAST_", "SPOTIFY_",
                                "ZETTELKASTEN_"))}
    env["GITHUB_REPOSITORY"] = repository
    # Keep a developer's .env out of it.
    code = "import dotenv.main as m; m.find_dotenv = lambda *a, **k: ''; " + SHOW
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1].split("|")


class InstanceNeutral(unittest.TestCase):
    def test_code_names_no_show(self):
        for path in FILES:
            text = path.read_text(encoding="utf-8")
            emails = [e for e in EMAIL.findall(text) if not ALLOWED_EMAIL.search(e)]
            with self.subTest(path=str(path.relative_to(ROOT))):
                self.assertEqual(IDENTITY.findall(text), [])
                self.assertEqual(DRIVE_ID.findall(text), [])
                self.assertEqual(emails, [])

    def test_instance_file_holds_nothing_private(self):
        text = (ROOT / "instance.env").read_text(encoding="utf-8")
        self.assertEqual(EMAIL.findall(text), [])
        self.assertEqual(DRIVE_ID.findall(text), [])

    def test_the_named_repo_gets_its_settings(self):
        owner = re.search(r"^INSTANCE_REPO=(\S+)",
                          (ROOT / "instance.env").read_text(), re.M)[1]
        self.assertTrue(all(settings_in(owner)))

    def test_an_unedited_copy_gets_none_of_them(self):
        self.assertEqual(settings_in("someone/else"),
                         ["", "Research Radio", "", "", ""])


if __name__ == "__main__":
    unittest.main()
