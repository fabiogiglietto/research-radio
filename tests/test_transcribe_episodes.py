"""Transcription of old episodes: comparison, length check, tier fallback. No network, no API keys."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from google.genai import types  # noqa: E402

import transcribe_episodes as tr  # noqa: E402

SCRIPT = "Host: Welcome! Kivelä's well-known paper.\nCohost: It's about [laughs] networks."
EPISODE = {"description": "AI-generated.\n\nReference:\nKivelä, M. (2025). Networks."}


class CompareTests(unittest.TestCase):

    def test_case_punctuation_and_stage_directions_do_not_count(self):
        heard = "Host: welcome, Kivelä’s well known paper\n\nCohost: It’s about networks"
        result = tr.compare(SCRIPT, heard)
        self.assertEqual((result.words, result.wrong, result.wrong_speaker), (8, 0, 0))

    def test_misheard_missing_and_added_words(self):
        heard = "Host: Welcome! Kivela's well-known paper.\nCohost: It's networks, right."
        result = tr.compare(SCRIPT, heard)
        self.assertEqual(result.wrong, 3)
        self.assertEqual(result.differences,
                         [("Kivelä's", "Kivela's"), ("about", ""), ("", "right.")])

    def test_words_given_to_the_other_speaker(self):
        heard = "Host: Welcome! Kivelä's well-known paper. It's about networks."
        self.assertEqual(tr.compare(SCRIPT, heard).wrong_speaker, 3)


class PaceTests(unittest.TestCase):

    def test_length_must_match_the_audio(self):
        text = "Host: " + "word " * 165
        self.assertEqual(tr.pace_problem(text, 60), "")
        self.assertIn("165 words", tr.pace_problem(text, 600))
        self.assertIn("165 words", tr.pace_problem(text, 20))


class TranscribeTests(unittest.TestCase):

    def client(self, *replies):
        client = mock.Mock()
        client.models.generate_content.side_effect = replies
        return client

    @staticmethod
    def reply(reason=types.FinishReason.STOP):
        return SimpleNamespace(
            text="Host: Hi", candidates=[SimpleNamespace(finish_reason=reason)],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1, candidates_token_count=1, thoughts_token_count=None))

    def test_flex_first_then_standard(self):
        client = self.client(RuntimeError("503"), self.reply())
        self.assertEqual(tr.transcribe(client, b"mp3", EPISODE), "Host: Hi\n")
        calls = client.models.generate_content.call_args_list
        self.assertEqual([c.kwargs["config"].service_tier for c in calls],
                         [types.ServiceTier.FLEX, types.ServiceTier.STANDARD])
        self.assertIn("Kivelä, M. (2025)", calls[0].kwargs["contents"][1])

    def test_cut_off_transcript_is_refused(self):
        with self.assertRaises(RuntimeError):
            tr.transcribe(self.client(self.reply(types.FinishReason.MAX_TOKENS)), b"", EPISODE)


if __name__ == "__main__":
    unittest.main()
