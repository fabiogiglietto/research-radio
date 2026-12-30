"""
Gemini Audio Generator - Generates podcast audio from a paper.

The dialogue script is written by Claude (see claude_script_generator);
Gemini is used only for multi-speaker TTS. Every render, whether Gemini
returns MP3, WAV or raw PCM, is joined from short parts (see tts_segments),
mastered through one ffmpeg filter chain and then measured by the level gate
before it can be published.
"""

import os
import re
import statistics
import subprocess
import tempfile
import httpx
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from dataclasses import dataclass
from google import genai
from google.genai import types

from config import (
    GEMINI_TTS_MODEL,
    ANTHROPIC_API_KEY,
    CLAUDE_SCRIPT_MODEL,
    CLAUDE_TITLE_MODEL,
)
from claude_script_generator import ClaudeScriptGenerator
from audio_levels import LevelProfile, analyze, format_time, probe_duration
from audio_master import (
    MASTER_FILTER,
    MASTER_SAMPLE_RATE,
    MASTER_TIMEOUT_SECONDS,
    master_audio,
)
from tts_segments import join_segments, parse_turns, split_segments


@dataclass
class PodcastResult:
    """Result of podcast generation."""
    audio_path: str
    episode_title: Optional[str] = None
    script: str = ""  # the dialogue exactly as it was sent to the voices


@dataclass
class RenderedPart:
    """One rendered stretch of the script, before joining."""
    path: str
    duration: float  # seconds
    words: int

    @property
    def rate(self) -> float:
        """Speaking rate in words per minute."""
        return self.words / (max(self.duration, 1.0) / 60)


class GeminiAudioGenerator:
    """Generates podcast episodes: Claude writes the script, Gemini TTS renders audio."""

    # Available voices for multi-speaker TTS
    VOICES = {
        'host': 'Kore',      # First host - warm, engaging
        'cohost': 'Charon',  # Second host - analytical, curious
    }

    # Model IDs (defaults, overridden by config)
    TTS_MODEL = GEMINI_TTS_MODEL

    # Retry settings
    MAX_RETRIES = 3
    RETRY_BASE_DELAY = 2  # seconds

    # google-genai leaves HttpOptions.timeout at None, which reaches httpx as
    # timeout=None — no timeout at all. When the TTS endpoint degraded on
    # 2026-08-18 the request simply never returned: three runs burned GitHub's
    # full 6h job ceiling, and one took 4h52m before the server hung up with
    # "Server disconnected without sending a response". Rendering 12 minutes of
    # dialogue took 4.5-5 min (measured 2026-08-21 on gemini-3.1-flash-tts), so
    # a two-minute part should take about 50 s; 3 min is generous headroom.
    # NOTE: HttpOptions.timeout is in MILLISECONDS (google-genai converts it to
    # seconds for httpx internally).
    TTS_TIMEOUT_MS = 3 * 60 * 1000

    # Ceiling on all attempts for one episode, so a wedged endpoint costs one
    # paper rather than starving every paper behind it in the time the workflow
    # allows the whole generator.
    #
    # A new attempt only starts if the budget can still absorb it in full
    # (delay + another TTS_TIMEOUT_MS), so the budget is a real ceiling. All
    # parts of an episode and every re-render share it.
    TTS_TOTAL_BUDGET_SECONDS = 15 * 60

    # Gemini's Flex tier: the same request at half price, answered when there
    # is spare capacity (Google's target is 1-15 min) or refused with a 503.
    # Off by default; src/main.py and scripts/regenerate_episode.py turn it on. A request that
    # Flex does not answer is made at the standard tier, and after
    # FLEX_MAX_FAILURES of them the rest of the run stays there.
    use_flex = False
    FLEX_TIMEOUT_MS = 10 * 60 * 1000
    FLEX_MAX_FAILURES = 3
    # Budget that must remain after a Flex attempt, for the standard one.
    FLEX_RESERVE_SECONDS = 8 * 60
    flex_renders = 0
    flex_failures = 0

    # Mastering applied to every render before it is published; the chain
    # itself, and why, live in audio_master so the repair script for already
    # published episodes uses exactly the same one.
    MASTER_FILTER = MASTER_FILTER
    MASTER_SAMPLE_RATE = MASTER_SAMPLE_RATE
    MASTER_TIMEOUT_SECONDS = MASTER_TIMEOUT_SECONDS

    # Requests in flight at once. A two-minute part takes under a minute, so
    # three keep an episode to a few minutes without crowding the rate limit.
    TTS_PARALLEL_REQUESTS = 3

    # Renders one part may consume: the first plus one retry. A second failure
    # fails the episode; main.py then skips it (nothing is uploaded or
    # registered) and the paper is retried on the next run.
    PART_RENDERS = 2

    # The level check of audio_levels, scaled from an episode to one part.
    PART_LEVEL_CHECK = dict(
        window=10.0, baseline_seconds=30.0, skip_seconds=30.0, min_duration=15.0)

    # Completeness gate. Gemini can also stop part-way through a script and
    # return a clean, level, shorter file: the 2026-10-11 regeneration of
    # Topinka2026-hb ended mid-sentence at 5:54, roughly half the script. So
    # each part's speaking rate must be plausible. The show's voices speak at
    # ~165 wpm (Whisper transcript of that render: 987 words in 5:54); far
    # above it words are missing, far below it the model stalled or looped.
    # Parts shorter than MIN_WORDS_FOR_RATE_CHECK are not judged; the rate of
    # a few lines is noise.
    MAX_SPEAKING_RATE_WPM = 230
    MIN_SPEAKING_RATE_WPM = 100
    MIN_WORDS_FOR_RATE_CHECK = 100
    # How far a part's pace may sit from the episode's median before it is
    # rendered once more.
    PACE_TOLERANCE = 0.2

    def __init__(self, api_key: str):
        """Initialize with the Gemini API key.

        The Claude script generator is built from config (ANTHROPIC_API_KEY,
        CLAUDE_SCRIPT_MODEL). ANTHROPIC_API_KEY is None under Workload Identity
        Federation, which ClaudeScriptGenerator handles by constructing the SDK
        client zero-arg so it federates instead.
        """
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=self.TTS_TIMEOUT_MS),
        )
        self.script_generator = ClaudeScriptGenerator(
            ANTHROPIC_API_KEY, CLAUDE_SCRIPT_MODEL, title_model=CLAUDE_TITLE_MODEL
        )

    def _generate_with_retry(self, *, deadline: Optional[float] = None, **kwargs):
        """Call generate_content with retry on transient errors.

        A request that exceeds TTS_TIMEOUT_MS raises httpx.TimeoutException
        rather than hanging. That counts as transient — the endpoint stalling
        for one attempt says nothing about the next — but every attempt shares
        TTS_TOTAL_BUDGET_SECONDS so a persistently wedged endpoint costs this
        episode a bounded amount of time instead of the whole run.

        `deadline` is a time.monotonic() value; the caller passes one when
        several calls (the parts of one episode) must share one budget.
        """
        if deadline is None:
            deadline = time.monotonic() + self.TTS_TOTAL_BUDGET_SECONDS
        for attempt in range(self.MAX_RETRIES):
            try:
                return self.client.models.generate_content(**kwargs)
            except Exception as e:
                # Timeouts carry no HTTP status, so match the type rather than
                # the string — str(httpx.ReadTimeout) is often just ''.
                # google-genai can also be backed by httpx2, a drop-in fork
                # whose exceptions are not httpx subclasses; match those by
                # module so the branch cannot be silently unreachable, without
                # catching every unrelated class that happens to say "Timeout".
                is_timeout = isinstance(e, (httpx.TimeoutException, TimeoutError)) or (
                    type(e).__module__.split(".")[0] == "httpx2"
                    and "Timeout" in type(e).__name__
                )
                # The server hanging up mid-response is the same class of
                # failure as a 502: the 2026-10-11 Topinka2026-hb regeneration
                # died after 4 min on "peer closed connection without sending
                # complete message body (incomplete chunked read)" with 11 min
                # of budget left and no retry. httpx raises RemoteProtocolError
                # for that (and for "Server disconnected without sending a
                # response"); match httpx2's twin by name, as for timeouts.
                is_dropped = isinstance(e, httpx.RemoteProtocolError) or (
                    type(e).__module__.split(".")[0] == "httpx2"
                    and type(e).__name__ == "RemoteProtocolError"
                )
                error_str = str(e)
                is_transient = is_timeout or is_dropped or any(
                    code in error_str
                    for code in ['429', '500', '502', '503', '504', 'RESOURCE_EXHAUSTED']
                )
                if is_timeout:
                    print(
                        f"  TTS request exceeded {self.TTS_TIMEOUT_MS // 1000}s "
                        f"(attempt {attempt + 1}/{self.MAX_RETRIES})"
                    )
                if not is_transient or attempt >= self.MAX_RETRIES - 1:
                    raise

                delay = self.RETRY_BASE_DELAY * (2 ** attempt)
                # Reserve room for the retry to run to its own full timeout,
                # otherwise the budget is only enforced after it has already
                # been overspent.
                next_attempt_worst_case = delay + self.TTS_TIMEOUT_MS / 1000
                if time.monotonic() + next_attempt_worst_case > deadline:
                    print(
                        f"  TTS retry budget ({self.TTS_TOTAL_BUDGET_SECONDS}s) "
                        f"cannot absorb another attempt; giving up on this episode."
                    )
                    raise
                print(f"  Retrying in {delay}s (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}")
                time.sleep(delay)

    def _generate_flex(self, *, deadline: float, config, **kwargs):
        """One Flex-tier attempt; None when the standard tier must take over."""
        worst_case = self.FLEX_TIMEOUT_MS / 1000 + self.FLEX_RESERVE_SECONDS
        if not self.use_flex or time.monotonic() + worst_case > deadline:
            return None
        try:
            response = self.client.models.generate_content(
                config=config.model_copy(update={
                    "service_tier": types.ServiceTier.FLEX,
                    "http_options": types.HttpOptions(timeout=self.FLEX_TIMEOUT_MS),
                }), **kwargs)
            self.flex_renders += 1
            return response
        except Exception as e:
            self.flex_failures += 1
            print(f"  Flex tier did not answer ({type(e).__name__}: {str(e)[:200]}); "
                  f"using the standard tier")
            if self.flex_failures >= self.FLEX_MAX_FAILURES:
                self.use_flex = False
            return None

    def generate_audio(
        self,
        script: str,
        output_path: str,
        host_voice: str = None,
        cohost_voice: str = None,
    ) -> bool:
        """
        Convert a multi-speaker script to audio using Gemini TTS.

        The script is rendered as several short requests, because the voices
        drift inside a long one (see tts_segments). Each part must pass
        _part_problem() and gets one re-render if it does not. The parts are
        then joined, mastered, and the whole file goes through the level gate.
        Everything shares one TTS_TOTAL_BUDGET_SECONDS. If any part still
        fails, the episode fails rather than being published with a hole.

        Args:
            script: Formatted dialogue (Host: ... / Cohost: ...)
            output_path: Path to save the mastered MP3
            host_voice: Voice name for host (default: Kore)
            cohost_voice: Voice name for cohost (default: Charon)

        Returns:
            True if successful, False otherwise. On False, output_path does
            not exist.
        """
        speech_config = self._speech_config(
            host_voice or self.VOICES['host'],
            cohost_voice or self.VOICES['cohost'],
        )
        segments = split_segments(parse_turns(script))
        if not segments:
            print("Error generating audio: no Host/Cohost dialogue in the script")
            return False

        deadline = time.monotonic() + self.TTS_TOTAL_BUDGET_SECONDS
        with tempfile.TemporaryDirectory(prefix="tts-") as work:
            try:
                parts = self._render_segments(segments, speech_config, work, deadline)
                joined = os.path.join(work, "joined.wav")
                join_segments([part.path for part in parts], joined)
                self._master_audio(joined, output_path)
                profile = self._check_levels(output_path)
            except Exception as e:
                print(f"Error generating audio: {e}")
                self._discard(output_path)
                return False

        if profile.flagged:
            drop = profile.worst
            print(
                f"Error generating audio: speech sits {drop.drop_db:.1f} dB below the "
                f"opening from {format_time(drop.onset)} for {format_time(drop.duration)} "
                f"after mastering; episode not published"
            )
            self._discard(output_path)
            return False
        return True

    def _render_segments(
        self, segments: list, speech_config, work: str, deadline: float
    ) -> list["RenderedPart"]:
        """Render every segment, a few at a time, and return them in order."""
        def render(i: int, tag: str = "") -> RenderedPart:
            return self._render_segment(
                segments[i], speech_config, os.path.join(work, f"{i:02d}{tag}"),
                f"part {i + 1}/{len(segments)}", deadline,
            )

        pool = ThreadPoolExecutor(max_workers=self.TTS_PARALLEL_REQUESTS)
        try:
            parts = list(pool.map(render, range(len(segments))))
            print("  Rendered parts: " + ", ".join(
                f"{format_time(p.duration)} at {p.rate:.0f} wpm" for p in parts))

            # A part that lost a sentence or two is still under
            # MAX_SPEAKING_RATE_WPM, but reads faster than its neighbours.
            # Text can also be naturally quick or slow, so this buys one more
            # render, and the one closer to the episode's pace is kept.
            pace = statistics.median(p.rate for p in parts)
            odd = [i for i, p in enumerate(parts)
                   if abs(p.rate / pace - 1) > self.PACE_TOLERANCE]
            retries = {i: pool.submit(render, i, "-again") for i in odd}
            for i, retry in retries.items():
                print(f"  Part {i + 1} read at {parts[i].rate:.0f} wpm against a "
                      f"median of {pace:.0f}; rendered once more")
                try:
                    parts[i] = min(parts[i], retry.result(),
                                   key=lambda p: abs(p.rate - pace))
                except RuntimeError as e:  # the first render is still usable
                    print(f"  Keeping the first render: {e}")
            return parts
        finally:
            pool.shutdown(cancel_futures=True)

    def _render_segment(
        self, turns: list, speech_config, base: str, label: str, deadline: float
    ) -> "RenderedPart":
        """Render one segment, re-rendering once if it is unusable.

        Raises RuntimeError when no attempt gives a usable part.
        """
        words = sum(turn.words for turn in turns)
        problem = "not attempted"
        for render in range(1, self.PART_RENDERS + 1):
            if time.monotonic() + self.TTS_TIMEOUT_MS / 1000 > deadline:
                raise RuntimeError(
                    f"{label}: TTS budget ({self.TTS_TOTAL_BUDGET_SECONDS}s) cannot "
                    f"absorb another render (last problem: {problem})")
            try:
                path = self._render_tts(turns, speech_config, f"{base}.{render}", deadline)
                part = RenderedPart(path, probe_duration(path), words)
                problem = self._part_problem(part)
            except Exception as e:
                problem = str(e) or type(e).__name__
            if problem is None:
                return part
            print(f"  {label}, render {render}/{self.PART_RENDERS}: {problem}")
        raise RuntimeError(f"{label} failed: {problem}")

    def _part_problem(self, part: "RenderedPart") -> Optional[str]:
        """Why a rendered part cannot be used, or None if it can."""
        profile = analyze(part.path, **self.PART_LEVEL_CHECK)
        if profile.flagged:
            drop = profile.worst
            return (f"speech drops {drop.drop_db:.1f} dB from "
                    f"{format_time(drop.onset)}")
        if part.words < self.MIN_WORDS_FOR_RATE_CHECK:
            return None
        if part.rate > self.MAX_SPEAKING_RATE_WPM:
            return (f"{part.words} words in only {format_time(part.duration)} "
                    f"({part.rate:.0f} wpm), so words are missing")
        if part.rate < self.MIN_SPEAKING_RATE_WPM:
            return (f"{part.words} words took {format_time(part.duration)} "
                    f"({part.rate:.0f} wpm), so it stalled or repeated itself")
        return None

    @staticmethod
    def _speech_config(host_voice: str, cohost_voice: str) -> types.SpeechConfig:
        return types.SpeechConfig(
            multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                speaker_voice_configs=[
                    types.SpeakerVoiceConfig(
                        speaker=speaker,
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice,
                            )
                        ),
                    )
                    for speaker, voice in (('Host', host_voice), ('Cohost', cohost_voice))
                ]
            )
        )

    def _render_tts(self, turns: list, speech_config, base: str, deadline: float) -> str:
        """Run one TTS request and write Gemini's audio untouched to a file.

        Each turn is its own part, with the speaker in speech_metadata: the
        model reads the text verbatim, so a "Host:" label or an instruction
        such as "read this naturally" would be spoken.

        Returns the file's path: `<base>.mp3` or `<base>.wav`.
        """
        request = dict(
            model=self.TTS_MODEL,
            contents=[types.Content(role="user", parts=[
                types.Part(
                    text=turn.text,
                    speech_metadata=types.SpeechMetadata(speaker=turn.speaker),
                )
                for turn in turns
            ])],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"], speech_config=speech_config,
            ),
        )
        response = (self._generate_flex(deadline=deadline, **request)
                    or self._generate_with_retry(deadline=deadline, **request))

        candidate = response.candidates[0] if response.candidates else None
        if (candidate is None or not candidate.content or not candidate.content.parts
                or not candidate.content.parts[0].inline_data):
            raise ValueError("Gemini returned no audio data in response")
        if candidate.finish_reason == types.FinishReason.MAX_TOKENS:
            raise ValueError("Gemini hit its output limit; the audio is cut off")
        inline = candidate.content.parts[0].inline_data
        mime_type = inline.mime_type or ''

        path = f"{base}.mp3" if 'mp3' in mime_type else f"{base}.wav"
        if 'mp3' in mime_type or inline.data[:4] == b'RIFF':
            with open(path, 'wb') as f:
                f.write(inline.data)
        else:
            # Headerless PCM (e.g. "audio/L16;codec=pcm;rate=24000"): wrap it
            # as WAV so ffmpeg knows the sample rate.
            rate_match = re.search(r'rate=(\d+)', mime_type)
            rate = int(rate_match.group(1)) if rate_match else 24000
            self._save_wav(path, inline.data, rate=rate)
        return path

    def _save_wav(self, path: str, pcm_data: bytes, rate: int = 24000):
        """Save raw PCM data as WAV file."""
        import wave
        with wave.open(path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(pcm_data)

    def _master_audio(self, raw_path: str, output_path: str) -> None:
        """Master a raw render (MP3 or WAV) into the published MP3.

        Single ffmpeg pass: MASTER_FILTER, resample to MASTER_SAMPLE_RATE,
        encode with libmp3lame at VBR quality 2. Both of Gemini's output
        formats go through here, so the published file never depends on
        which one the endpoint happened to return.

        Raises AudioToolError when ffmpeg is missing or fails.
        """
        master_audio(raw_path, output_path, timeout=self.MASTER_TIMEOUT_SECONDS)

    def _check_levels(self, path: str) -> LevelProfile:
        """The level gate: the same check scripts/audit_audio_levels.py runs.

        Mean volume in 20 s windows; flagged when any run of windows after the
        first minute sits >10 dB below the first-two-minute median for >30 s.
        """
        return analyze(path)

    @staticmethod
    def _discard(path: Optional[str]) -> None:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def generate_podcast(
        self,
        paper_text: str,
        paper_title: str,
        output_path: str,
        summary: Optional[dict] = None,
        related: Optional[list] = None,
    ) -> Optional[PodcastResult]:
        """
        Generate a complete podcast episode from paper text.

        This is the main entry point - generates script (Claude) and audio
        (Gemini TTS) in one call.

        Args:
            paper_text: Full text content of the paper
            paper_title: Title of the paper
            output_path: Where to save the MP3 file
            summary: Optional fg-zettelkasten structured summary, passed to the
                script generator as a scaffold
            related: Optional connections brief (papers the show already
                covered that speak to this one), woven into the dialogue

        Returns:
            PodcastResult with audio path, episode title and script, or None if failed
        """
        print(f"Generating podcast for: {paper_title}")

        # Step 1: Generate conversation script (Claude)
        print("  Generating script...")
        script = self.script_generator.generate_script(
            paper_text,
            paper_title,
            host_name=self.VOICES.get('host', 'Kore'),
            cohost_name=self.VOICES.get('cohost', 'Charon'),
            summary=summary,
            related=related,
        )
        if not script:
            print("  Failed to generate script")
            return None

        # Step 2: Generate episode title from script (Claude)
        print("  Generating episode title...")
        episode_title = self.script_generator.generate_episode_title(script, paper_title)
        if episode_title:
            print(f"  Episode title: {episode_title}")
        else:
            print("  Warning: Failed to generate episode title, will use paper title")

        # Step 3: Convert to audio (Gemini TTS), master, and gate on levels
        print("  Converting to audio...")
        if self.generate_audio(script, output_path):
            print(f"  Saved to: {output_path}")
            return PodcastResult(
                audio_path=output_path, episode_title=episode_title, script=script)

        return None

    def get_audio_duration(self, file_path: str) -> int:
        """Get duration of audio file in seconds."""
        try:
            result = subprocess.run(
                [
                    'ffprobe', '-v', 'error',
                    '-show_entries', 'format=duration',
                    '-of', 'default=noprint_wrappers=1:nokey=1',
                    file_path
                ],
                capture_output=True,
                text=True,
                timeout=30
            )
            return int(float(result.stdout.strip()))
        except Exception:
            # Estimate based on file size (~16KB per second for MP3)
            try:
                size = os.path.getsize(file_path)
                return size // 16000
            except Exception:
                return 600  # Default 10 minutes
