"""Re-render queue, half-price tiers and duplicate check. No network, no API keys, no ffmpeg."""

import json
import os
import sys
import tempfile
import time
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from google.genai import types  # noqa: E402

import regenerate_episode as regen  # noqa: E402
from claude_script_generator import ClaudeScriptGenerator  # noqa: E402
from feed_parser import Paper, has_placeholder_key, same_work  # noqa: E402
from gemini_audio import GeminiAudioGenerator  # noqa: E402
from src import related_work  # noqa: E402


class QueueTests(unittest.TestCase):

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump({"queue": ["a", "b", "c"], "failed": []}, fh)
        self.addCleanup(os.remove, self.path)

    def test_replaced_episode_leaves_the_queue(self):
        regen.settle_queue("a", ok=True, path=self.path)
        self.assertEqual(regen.load_queue(self.path)["queue"], ["b", "c"])

    def test_failed_episode_is_retried_then_set_aside(self):
        for _ in range(regen.MAX_FAILURES - 1):
            regen.settle_queue("a", ok=False, path=self.path)
            self.assertEqual(regen.load_queue(self.path)["queue"], ["a", "b", "c"])
        regen.settle_queue("a", ok=False, path=self.path)
        self.assertEqual(regen.load_queue(self.path),
                         {"queue": ["b", "c"], "attempts": {}, "failed": ["a"]})

    def test_one_a_day_from_january(self):
        self.assertEqual(regen.episodes_per_run(date(2026, 12, 31)), regen.BOOST_PER_RUN)
        self.assertEqual(regen.episodes_per_run(date(2027, 1, 1)), 1)

    def test_missing_file_is_an_empty_queue(self):
        self.assertEqual(regen.load_queue(self.path + ".none")["queue"], [])

    def test_shipped_queue_names_known_episodes_once(self):
        with open(regen.EPISODES_FILE) as fh:
            known = {e["id"].replace("bibtex:", "") for e in json.load(fh)["episodes"]}
        data = regen.load_queue()
        ids = data["queue"] + data["failed"]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertLessEqual(set(ids), known)


class CoveredEpisodesTests(unittest.TestCase):

    def test_re_rendered_episode_sees_only_earlier_ones(self):
        def episode(key, month):
            return SimpleNamespace(
                id=f"bibtex:{key}", own=False, audio_mismatch=False,
                pub_date=datetime(2026, month, 1, tzinfo=timezone.utc))
        with mock.patch("src.feed_generator.load_episodes",
                        return_value=[episode("old", 3), episode("new", 9)]):
            covered = related_work._covered_episodes(
                datetime(2026, 7, 11, tzinfo=timezone.utc))
        self.assertEqual(set(covered), {"old"})


class SameWorkTests(unittest.TestCase):

    REFERENCE = ("Reference:\nIannucci, L. (2026). Statistical detectability of "
                 "coordination. http://arxiv.org/abs/2610.37970v1")

    @staticmethod
    def paper(title, url, key="Iannucci2026-my"):
        return Paper(id=f"bibtex:{key}", title=title, url=url, external_url=url,
                     content_text=None, content_html=None, date_published=None, authors=[])

    def test_same_arxiv_id_under_another_key(self):
        self.assertTrue(same_work(
            self.paper("Renamed", "https://arxiv.org/abs/2610.37970v3"), self.REFERENCE))

    def test_same_doi_in_another_case(self):
        self.assertTrue(same_work(self.paper("T", "https://doi.org/10.1080/1369118X.2026.1"),
                                  "https://doi.org/10.1080/1369118x.2026.1"))

    def test_published_version_with_the_same_title(self):
        published = "https://doi.org/10.1000/xyz"
        self.assertFalse(same_work(self.paper("Detectability of coordination", published),
                                   self.REFERENCE))
        self.assertTrue(same_work(
            self.paper("So Long Twitter, and Thanks", published),
            "Bastos (2025). So long twitter, and thanks. https://doi.org/10.2139/ssrn.1"))

    def test_other_paper(self):
        self.assertFalse(same_work(
            self.paper("Something else about coordination entirely",
                       "https://arxiv.org/abs/2610.37971"), self.REFERENCE))

    def test_placeholder_key(self):
        self.assertTrue(has_placeholder_key(self.paper("T", "", "noauthor_undated-yy")))
        self.assertFalse(has_placeholder_key(self.paper("T", "", "Schiffrin_undated-gi")))


class FlexTierTests(unittest.TestCase):

    def generator(self, side_effect):
        gen = GeminiAudioGenerator.__new__(GeminiAudioGenerator)
        gen.client = mock.Mock()
        gen.client.models.generate_content.side_effect = side_effect
        gen.use_flex = True
        return gen

    def call(self, gen, budget):
        return gen._generate_flex(deadline=time.monotonic() + budget, model="m",
                                  contents=[], config=types.GenerateContentConfig())

    def test_flex_request_carries_the_tier(self):
        gen = self.generator(["audio"])
        self.assertEqual(self.call(gen, 3000), "audio")
        config = gen.client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config.service_tier, types.ServiceTier.FLEX)

    def test_flex_is_dropped_after_repeated_refusals(self):
        gen = self.generator(RuntimeError("503 at capacity"))
        for _ in range(gen.FLEX_MAX_FAILURES + 2):
            self.assertIsNone(self.call(gen, 3000))
        self.assertEqual(gen.client.models.generate_content.call_count,
                         gen.FLEX_MAX_FAILURES)

    def test_flex_leaves_time_for_the_standard_tier(self):
        gen = self.generator(["audio"])
        self.assertIsNone(self.call(gen, 600))
        gen.client.models.generate_content.assert_not_called()


class BatchTests(unittest.TestCase):

    def generator(self, status, result_type="succeeded"):
        gen = ClaudeScriptGenerator("key", "script-model", title_model="title-model")
        gen.client = mock.Mock()
        gen.batch_wait_seconds = 1
        gen.BATCH_POLL_SECONDS = 0.6
        def reply(text):
            return mock.Mock(stop_reason="end_turn",
                             content=[SimpleNamespace(type="text", text=text)])
        batches = gen.client.messages.batches
        batches.create.return_value = batches.retrieve.return_value = SimpleNamespace(
            id="b", processing_status=status)
        batches.results.return_value = iter([SimpleNamespace(
            result=SimpleNamespace(type=result_type, message=reply("batched")))])
        gen.client.messages.create.return_value = reply("direct")
        return gen

    def test_batched_reply_is_used(self):
        gen = self.generator("ended")
        self.assertEqual(gen.complete(model="script-model"), "batched")
        gen.client.messages.create.assert_not_called()

    def test_slow_or_failed_batch_falls_back_to_a_direct_call(self):
        slow = self.generator("in_progress")
        self.assertEqual(slow.complete(model="script-model"), "direct")
        slow.client.messages.batches.cancel.assert_called_once_with("b")
        self.assertEqual(self.generator("ended", "errored").complete(model="script-model"),
                         "direct")

    def test_title_call_is_never_batched(self):
        gen = self.generator("ended")
        self.assertEqual(gen.complete(model="title-model"), "direct")


if __name__ == "__main__":
    unittest.main()
