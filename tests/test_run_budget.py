"""
Run-budget tests — the per-run wall-clock gate in src/main.py.

Run 47290292325 (2026-12-04) had 47 papers queued and was killed by the
workflow's `timeout 25m` five papers in. A kill there fails the step, so the
commit, the feed regeneration and the downstream dispatch are all skipped:
the three episodes the run had already finished were uploaded to the Release
but never recorded, so the next run would regenerate them and die in the same
place. These tests pin the arithmetic that makes that kill unreachable.

No network, no API keys, no ffmpeg.

Run with either:
    python -m unittest discover -s tests
    pytest tests
"""

import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Same effective sys.path as `python src/main.py`: repo root (config) + src/.
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from claude_script_generator import ClaudeScriptGenerator  # noqa: E402
from gemini_audio import GeminiAudioGenerator  # noqa: E402

from src import main as main_module  # noqa: E402


def half_price_generator() -> GeminiAudioGenerator:
    gen = GeminiAudioGenerator.__new__(GeminiAudioGenerator)
    gen.script_generator = ClaudeScriptGenerator("test-key", "model")
    main_module.use_half_price(gen)
    return gen


def worst_case_paper() -> int:
    """Longest one paper may take: every ceiling in it, reached one by one."""
    return (
        main_module.HALF_PRICE_TTS_BUDGET_SECONDS
        + 2 * main_module.BATCH_WAIT_SECONDS
        + main_module.PAPER_OVERHEAD_SECONDS
    )


class RunBudgetTest(unittest.TestCase):
    def test_cutoff_leaves_room_for_the_slowest_paper_and_teardown(self):
        """A paper started at the last permitted instant still finishes in budget.

        This is the property that keeps the workflow's `timeout` from ever firing: the
        cutoff is only as late as the budget minus a full worst-case paper
        minus the teardown that has to follow it.
        """
        cutoff = main_module.generation_cutoff(half_price_generator())
        latest_finish = (
            cutoff + worst_case_paper() + main_module.TEARDOWN_RESERVE_SECONDS
        )
        self.assertLessEqual(latest_finish, main_module.RUN_BUDGET_SECONDS)

    def test_cutoff_still_admits_a_paper(self):
        """The budget must not be so tight that no paper is ever started."""
        self.assertGreater(main_module.generation_cutoff(half_price_generator()), 0)

    def test_budget_leaves_room_to_start_on_the_flex_tier(self):
        self.assertGreater(
            main_module.HALF_PRICE_TTS_BUDGET_SECONDS,
            GeminiAudioGenerator.FLEX_TIMEOUT_MS / 1000
            + GeminiAudioGenerator.FLEX_RESERVE_SECONDS)

    def test_run_budget_stays_under_the_workflow_kill(self):
        """The default budget must sit under the time the workflow allows.

        .github/workflows/check_papers.yml runs
        `timeout --signal=SIGABRT --kill-after=1m 90m python -u src/main.py`.
        If this default ever drifts above that, the gate stops protecting
        anything and the 2026-12-04 failure returns.
        """
        with open(os.path.join(ROOT, ".github/workflows/check_papers.yml")) as fh:
            allowed = int(re.search(r"--kill-after=1m (\d+)m python -u src/main", fh.read())[1])
        self.assertLessEqual(main_module.RUN_BUDGET_SECONDS, allowed * 60)

    def test_gate_stops_the_loop_before_the_budget_is_blown(self):
        """Replay run 47290292325's measured per-paper timings through the gate.

        Those five papers took 4m13s, 4m26s, 4m33s, 8m10s and (killed) 3m28s.
        Under the gate the run stops starting papers well before its budget instead
        of being killed mid-paper, and every paper it did start is kept.
        """
        measured = [253, 266, 273, 490, 208] + [300] * 42  # 47-paper backlog
        cutoff = main_module.generation_cutoff(half_price_generator())

        elapsed = 0.0
        started = 0
        for duration in measured:
            if elapsed >= cutoff:
                continue
            started += 1
            elapsed += duration

        self.assertGreater(started, 0, "the run must still make progress")
        self.assertLessEqual(
            elapsed + main_module.TEARDOWN_RESERVE_SECONDS,
            main_module.RUN_BUDGET_SECONDS,
            "the run must finish inside the budget",
        )


if __name__ == "__main__":
    unittest.main()
