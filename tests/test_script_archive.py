"""Script archive: what is saved, when, and that CI commits it. No network, no API keys."""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from gemini_audio import GeminiAudioGenerator, PodcastResult  # noqa: E402
from src import main as main_module  # noqa: E402
from src.script_archive import save_script  # noqa: E402

SCRIPT = "Host: Perché no?\nCohost: “Why not”, indeed."


class SaveScriptTests(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = os.path.join(tmp.name, "scripts")

    def read(self, name):
        with open(os.path.join(self.dir, name), encoding="utf-8") as fh:
            return fh.read()

    def test_named_like_the_audio_and_kept_verbatim(self):
        save_script("/x/audio/De_Leon2025-qn.mp3", SCRIPT, self.dir)
        self.assertEqual(self.read("De_Leon2025-qn.txt"), SCRIPT + "\n")

    def test_re_created_episode_overwrites_its_script(self):
        save_script("a.mp3", "Host: a much longer first version", self.dir)
        save_script("a.mp3", "Host: new", self.dir)
        self.assertEqual(self.read("a.txt"), "Host: new\n")

    def test_failed_write_does_not_raise(self):
        with open(self.dir, "w"):
            pass  # a file where the folder should be
        save_script("a.mp3", SCRIPT, self.dir)


class PipelineTests(unittest.TestCase):

    def test_result_carries_the_script_the_voices_read(self):
        gen = GeminiAudioGenerator.__new__(GeminiAudioGenerator)
        gen.script_generator = mock.Mock()
        gen.script_generator.generate_script.return_value = SCRIPT
        with mock.patch.object(gen, "generate_audio", return_value=True) as audio:
            result = gen.generate_podcast("text", "title", "a.mp3")
        self.assertEqual(result.script, audio.call_args.args[0])

    def run_paper(self, uploaded):
        with tempfile.NamedTemporaryFile(suffix=".mp3") as audio:
            gen = mock.Mock(VOICES={})
            gen.generate_podcast.return_value = PodcastResult(audio.name, "T", SCRIPT)
            gen.get_audio_duration.return_value = 600
            paper = SimpleNamespace(
                id="bibtex:New2026-ab", title="T", authors=[], content_text="",
                date_published="2026", external_url="", url="", is_own=False)
            with mock.patch.multiple(
                main_module, fetch_summary=mock.DEFAULT, add_episode=mock.DEFAULT,
                save_processed_id=mock.DEFAULT, next_publish_slot=mock.DEFAULT,
                create_episode_from_paper=mock.DEFAULT, save_script=mock.DEFAULT,
                upload_audio_to_release=mock.Mock(return_value=uploaded),
            ) as mocks:
                self.assertEqual(main_module.process_paper(paper, "text", gen), uploaded)
            return mocks["save_script"]

    def test_new_episode_saves_its_script(self):
        saved = self.run_paper(uploaded=True)
        path, script = saved.call_args.args
        self.assertEqual(os.path.basename(path), "New2026-ab.mp3")
        self.assertEqual(script, SCRIPT)

    def test_unpublished_episode_saves_nothing(self):
        self.run_paper(uploaded=False).assert_not_called()

    def test_both_workflows_commit_the_archive(self):
        for name in ("check_papers.yml", "regenerate_episode.yml"):
            with open(os.path.join(ROOT, ".github", "workflows", name)) as fh:
                adds = [line for line in fh if line.strip().startswith("git add ")]
            self.assertTrue(any("data/scripts" in line.split() for line in adds), name)


if __name__ == "__main__":
    unittest.main()
