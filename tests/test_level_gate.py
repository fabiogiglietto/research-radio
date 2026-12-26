"""
Level gate tests — a synthetic episode whose second half is 30 dB quieter.

The fixture is pink noise with a 3 Hz amplitude wobble (a crude stand-in for
speech; a pure tone behaves unlike speech under dynaudnorm) that drops by
30 dB at the two-minute mark, rendered by ffmpeg in setUpClass. No network,
no Gemini: the TTS call is replaced by a stub that hands back the fixture's
bytes the way the endpoint would.

Run with either:
    python -m unittest discover -s tests
    pytest tests
Needs ffmpeg/ffprobe on PATH, as the pipeline does.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Same effective sys.path as `python src/main.py`: repo root (config) + src/.
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from google.genai import types  # noqa: E402

from audio_levels import analyze, probe_duration  # noqa: E402
from gemini_audio import GeminiAudioGenerator  # noqa: E402
from tts_segments import (  # noqa: E402
    Turn, join_segments, parse_turns, split_segments)

DURATION = 240      # seconds
DROP_AT = 120       # the quiet half starts here
DROP_DB = 30
SAMPLE_RATE = 24000  # what Gemini's PCM comes back as
PART_DURATION = 80        # seconds; 233 words at a normal read
QUICK_DURATION = 66       # 227 wpm: a few sentences missing
TRUNCATED_DURATION = 40   # half the part missing


def script_of(words: int) -> str:
    """A two-speaker script with exactly `words` spoken words."""
    lines, left, speaker = [], words, "Host"
    while left:
        n = min(50, left)
        lines.append(f"{speaker}: " + " ".join(["word"] * n))
        left -= n
        speaker = "Cohost" if speaker == "Host" else "Host"
    return "\n".join(lines)


# 700 words, which split into three parts.
FULL_SCRIPT = script_of(700)


def _ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
    )


def _source_filters(with_drop: bool) -> str:
    speechlike = "volume='0.55+0.45*sin(2*PI*3*t)':eval=frame"
    if not with_drop:
        return speechlike
    return f"{speechlike},volume=enable='gte(t,{DROP_AT})':volume=-{DROP_DB}dB"


def make_synthetic(path: str, with_drop: bool, pcm: bool = False,
                   duration: int = DURATION) -> None:
    """Write the fixture as MP3, or as headerless 16-bit PCM when pcm=True."""
    codec = (["-f", "s16le", "-acodec", "pcm_s16le"] if pcm
             else ["-codec:a", "libmp3lame", "-q:a", "2"])
    _ffmpeg(
        "-f", "lavfi",
        "-i", f"anoisesrc=color=pink:seed=42:sample_rate={SAMPLE_RATE}"
              f":duration={duration}:amplitude=0.5",
        "-af", _source_filters(with_drop),
        *codec, path,
    )


class _Inline:
    def __init__(self, data: bytes, mime_type: str):
        self.data = data
        self.mime_type = mime_type


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def fake_response(data: bytes, mime_type: str, finish_reason=None):
    """Shape of google.genai's GenerateContentResponse, as far as we read it."""
    part = _Obj(inline_data=_Inline(data, mime_type))
    return _Obj(candidates=[
        _Obj(content=_Obj(parts=[part]), finish_reason=finish_reason)])


def bare_generator() -> GeminiAudioGenerator:
    """A generator with no API clients; TTS is stubbed in every test."""
    return GeminiAudioGenerator.__new__(GeminiAudioGenerator)


class LevelGateTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise unittest.SkipTest("ffmpeg/ffprobe not on PATH")
        cls.fixtures = tempfile.mkdtemp(prefix="level-gate-fixtures-")
        cls.bad_mp3 = os.path.join(cls.fixtures, "bad.mp3")
        cls.good_mp3 = os.path.join(cls.fixtures, "good.mp3")
        cls.good_pcm = os.path.join(cls.fixtures, "good.pcm")
        make_synthetic(cls.bad_mp3, with_drop=True)
        make_synthetic(cls.good_mp3, with_drop=False)
        make_synthetic(cls.good_pcm, with_drop=False, pcm=True)
        # A render that stopped part-way: level throughout, just too short.
        cls.short_mp3 = os.path.join(cls.fixtures, "short.mp3")
        make_synthetic(cls.short_mp3, with_drop=False, duration=TRUNCATED_DURATION)
        cls.part_mp3 = os.path.join(cls.fixtures, "part.mp3")
        make_synthetic(cls.part_mp3, with_drop=False, duration=PART_DURATION)
        cls.quick_mp3 = os.path.join(cls.fixtures, "quick.mp3")
        make_synthetic(cls.quick_mp3, with_drop=False, duration=QUICK_DURATION)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.fixtures, ignore_errors=True)

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="level-gate-")
        self.out = os.path.join(self.work, "episode.mp3")

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    @staticmethod
    def _read(path: str) -> bytes:
        with open(path, "rb") as fh:
            return fh.read()

    def _leftovers(self):
        return sorted(os.listdir(self.work))

    # --- the check itself -------------------------------------------------

    def test_synthetic_drop_is_flagged(self):
        profile = analyze(self.bad_mp3)
        self.assertTrue(profile.flagged)
        drop = profile.worst
        # 20 s windows: the onset lands on the window containing DROP_AT.
        self.assertGreaterEqual(drop.onset, DROP_AT - 20)
        self.assertLessEqual(drop.onset, DROP_AT)
        self.assertAlmostEqual(drop.drop_db, DROP_DB, delta=5)
        self.assertGreaterEqual(drop.duration, DURATION - DROP_AT - 20)

    def test_level_half_is_not_flagged(self):
        self.assertFalse(analyze(self.good_mp3).flagged)

    # --- mastering ----------------------------------------------------------

    def test_mastering_lifts_the_quiet_half(self):
        gen = bare_generator()
        gen._master_audio(self.bad_mp3, self.out)
        profile = analyze(self.out)
        self.assertFalse(
            profile.flagged,
            f"still flagged after mastering: {profile.drops}",
        )
        self.assertAlmostEqual(probe_duration(self.out), DURATION, delta=1.0)

    # --- generate_audio: parts, their checks, joining -----------------------

    def _generate(self, script, responses, **patches):
        """Run generate_audio with one canned TTS response per call, in order."""
        gen = bare_generator()
        gen.TTS_PARALLEL_REQUESTS = 1  # keeps the canned responses in order
        for name, value in patches.items():
            setattr(gen, name, value)
        with mock.patch.object(
                gen, "_generate_with_retry", side_effect=responses) as tts:
            ok = gen.generate_audio(script, self.out)
        return ok, tts

    def test_bad_part_is_retried_once_then_fails_the_episode(self):
        bad = fake_response(self._read(self.bad_mp3), "audio/mp3")
        ok, tts = self._generate("Host: hi\nCohost: hello", [bad] * 2)
        self.assertFalse(ok)
        self.assertEqual(tts.call_count, 2, "exactly one retry")
        self.assertEqual(self._leftovers(), [], "no file left for the uploader")

    def test_clean_second_render_is_accepted(self):
        bad, good = (fake_response(self._read(p), "audio/mp3")
                     for p in (self.bad_mp3, self.good_mp3))
        ok, tts = self._generate("Host: hi\nCohost: hello", [bad, good])
        self.assertTrue(ok)
        self.assertEqual(tts.call_count, 2)
        self.assertEqual(self._leftovers(), ["episode.mp3"])

    def test_no_render_starts_without_budget_for_it(self):
        ok, tts = self._generate("Host: hi", [], TTS_TOTAL_BUDGET_SECONDS=0)
        self.assertFalse(ok)
        self.assertEqual(tts.call_count, 0)

    def test_long_script_is_rendered_in_parts_and_joined(self):
        """Every turn reaches the model once, in order, unlabelled."""
        part = fake_response(self._read(self.part_mp3), "audio/mp3")
        ok, tts = self._generate(FULL_SCRIPT, [part] * 3)
        self.assertTrue(ok)
        self.assertEqual(tts.call_count, 3)
        sent = [p for c in tts.call_args_list for p in c.kwargs["contents"][0].parts]
        self.assertEqual(sum(len(p.text.split()) for p in sent), 700)
        self.assertEqual([p.speech_metadata.speaker for p in sent[:3]],
                         ["Host", "Cohost", "Host"])
        self.assertFalse(any("ost:" in p.text for p in sent))
        self.assertAlmostEqual(probe_duration(self.out), 3 * PART_DURATION, delta=3)

    def test_truncated_part_is_retried_then_fails(self):
        good, short = (fake_response(self._read(p), "audio/mp3")
                       for p in (self.part_mp3, self.short_mp3))
        ok, tts = self._generate(FULL_SCRIPT, [short, short, good, good])
        self.assertFalse(ok)
        self.assertEqual(self._leftovers(), [])

    def test_part_out_of_step_with_the_episode_pace_is_rendered_again(self):
        """Under the hard limit, but a fifth quicker than its neighbours."""
        good, quick = (fake_response(self._read(p), "audio/mp3")
                       for p in (self.part_mp3, self.quick_mp3))
        ok, tts = self._generate(FULL_SCRIPT, [quick, good, good, good])
        self.assertTrue(ok)
        self.assertEqual(tts.call_count, 4)
        self.assertAlmostEqual(probe_duration(self.out), 3 * PART_DURATION, delta=3)

    def test_output_limit_is_an_error(self):
        cut = fake_response(self._read(self.good_mp3), "audio/mp3",
                            finish_reason=types.FinishReason.MAX_TOKENS)
        ok, _ = self._generate("Host: hi", [cut] * 2)
        self.assertFalse(ok)

    def test_wav_and_headerless_pcm_are_both_read(self):
        """gemini-3.8 answers with WAV; older models with headerless PCM."""
        pcm = self._read(self.good_pcm)
        wav_path = os.path.join(self.work, "in.wav")
        bare_generator()._save_wav(wav_path, pcm, rate=SAMPLE_RATE)
        wav = self._read(wav_path)
        os.remove(wav_path)
        for data, mime in ((pcm, f"audio/L16;codec=pcm;rate={SAMPLE_RATE}"),
                           (wav, "audio/wav")):
            with self.subTest(mime=mime):
                ok, _ = self._generate("Host: hi", [fake_response(data, mime)])
                self.assertTrue(ok)
                self.assertAlmostEqual(probe_duration(self.out), DURATION, delta=1)
                rate = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0",
                     "-show_entries", "stream=sample_rate",
                     "-of", "default=noprint_wrappers=1:nokey=1", self.out],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                self.assertEqual(rate, str(GeminiAudioGenerator.MASTER_SAMPLE_RATE))

    def test_parts_are_joined_at_one_loudness(self):
        quiet = os.path.join(self.work, "quiet.mp3")
        _ffmpeg("-i", self.part_mp3, "-af", "volume=-15dB", quiet)
        joined = os.path.join(self.work, "joined.wav")
        join_segments([self.part_mp3, quiet], joined)
        windows = analyze(joined).windows
        self.assertAlmostEqual(windows[1].mean_db, windows[-2].mean_db, delta=1.0)


class SegmentTests(unittest.TestCase):

    def test_turns_keep_text_and_drop_labels_and_stage_directions(self):
        turns = parse_turns(
            "# Episode\n**Host:** Hello [laughs] *there*: friend\n"
            "still me\n\nCohost: [pause] Hi.\nHost: [music]")
        self.assertEqual([(t.speaker, t.text) for t in turns],
                         [("Host", "Hello <laugh> there: friend still me"),
                          ("Cohost", "Hi.")])
        self.assertEqual(turns[0].words, 5)

    def test_segments_are_even_ordered_and_within_the_limit(self):
        turns = parse_turns(script_of(1730))
        segments = split_segments(turns)
        self.assertEqual([t for s in segments for t in s], turns)
        sizes = [sum(t.words for t in s) for s in segments]
        self.assertLessEqual(max(sizes), 280)
        self.assertGreater(min(sizes), 150, "no leftover part")

    def test_overlong_turn_stays_whole(self):
        turns = [Turn("Host", "word " * 400), Turn("Cohost", "word " * 50)]
        self.assertEqual(split_segments(turns), [[turns[0]], [turns[1]]])

    def test_nothing_to_say(self):
        self.assertEqual(split_segments(parse_turns("no labels here")), [])


class TransientErrorTests(unittest.TestCase):
    """_generate_with_retry: which failures earn another TTS attempt."""

    def _gen(self, side_effect):
        gen = bare_generator()
        gen.client = mock.Mock()
        gen.client.models.generate_content.side_effect = side_effect
        return gen

    def test_dropped_connection_is_retried(self):
        import httpx
        dropped = httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body "
            "(incomplete chunked read)")
        gen = self._gen([dropped, "audio"])
        with mock.patch("gemini_audio.time.sleep"):
            self.assertEqual(gen._generate_with_retry(model="m"), "audio")
        self.assertEqual(gen.client.models.generate_content.call_count, 2)

    def test_non_transient_error_is_not_retried(self):
        gen = self._gen([ValueError("400 INVALID_ARGUMENT")])
        with mock.patch("gemini_audio.time.sleep"):
            with self.assertRaises(ValueError):
                gen._generate_with_retry(model="m")
        self.assertEqual(gen.client.models.generate_content.call_count, 1)


if __name__ == "__main__":
    unittest.main()
