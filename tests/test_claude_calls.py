"""
Claude call tests: a reply that stopped early must not become an episode.

No network, no API keys: the SDK client is a stub.
"""

import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from claude_script_generator import ClaudeScriptGenerator  # noqa: E402


def generator(stop_reason: str, text: str) -> ClaudeScriptGenerator:
    gen = ClaudeScriptGenerator("test-key", "script-model", title_model="title-model")
    gen.client = mock.Mock()
    gen.client.messages.create.return_value = mock.Mock(
        stop_reason=stop_reason,
        content=[mock.Mock(type="thinking"), mock.Mock(type="text", text=text)],
    )
    return gen


class StopReasonTests(unittest.TestCase):

    def test_finished_script_is_returned_without_the_thinking(self):
        gen = generator("end_turn", "Host: hi")
        self.assertEqual(gen.generate_script("paper", "Title"), "Host: hi")

    def test_cut_off_or_refused_script_is_no_script(self):
        for stop in ("max_tokens", "refusal"):
            with self.subTest(stop=stop):
                self.assertIsNone(
                    generator(stop, "Host: hi").generate_script("paper", "Title"))

    def test_title_call_leaves_room_for_thinking(self):
        gen = generator("end_turn", "A Perfectly Good Title")
        self.assertEqual(gen.generate_episode_title("Host: hi", "Title"),
                         "A Perfectly Good Title")
        sent = gen.client.messages.create.call_args.kwargs
        self.assertGreaterEqual(sent["max_tokens"], 1000)
        self.assertEqual(sent["output_config"], {"effort": "low"})


if __name__ == "__main__":
    unittest.main()
