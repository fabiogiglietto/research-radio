"""
Script segmentation and joining for the multi-speaker TTS.

Gemini's TTS drifts inside one long request. On 12 episodes published between
2026-11-08 and 2026-12-26, each rendered in a single request, every one sped
up by 18-34% (about 4.9 syllables/s in the first two minutes, 6.2 after minute
five) while losing treble and level, and long scripts stopped dead at 655 s,
the model's 16,384-token output limit.

So a script is rendered as several short requests, cut only between speaker
turns, and the parts are brought to one loudness and joined before mastering.
"""

import math
import re
import subprocess
from dataclasses import dataclass

from audio_levels import AudioToolError

# Upper size of one request. About two minutes of speech, and below the ~500
# input tokens at which users report that gemini-3.8-flash-tts starts a new
# internal chunk, with an audible voice change, in the middle of a request:
# https://discuss.ai.google.dev/t/191419
MAX_SEGMENT_WORDS = 280

# Loudness every part is brought to before joining. The mastering chain sets
# the final loudness; this only has to be the same for all parts.
SEGMENT_LUFS = -20.0
# Silence between two parts, about the length of a pause between two turns.
JOIN_PAUSE_SECONDS = 0.35
JOIN_SAMPLE_RATE = 24000
JOIN_TIMEOUT_SECONDS = 120

_TURN_RE = re.compile(r"^\W*(Host|Cohost)\W*?:(.*)$")
_LOUDNESS_RE = re.compile(r"^\s*I:\s*(-?[\d.]+)\s*LUFS", re.MULTILINE)

# The model reads its input verbatim, so a "[laughs]" would be spoken. These
# are the vocal events it understands; any other stage direction is dropped.
_VOCAL_EVENTS = (("laugh", "<laugh>"), ("chuckl", "<laugh>"), ("sigh", "<sigh>"))


@dataclass
class Turn:
    speaker: str  # "Host" or "Cohost"
    text: str

    @property
    def words(self) -> int:
        """Spoken words; vocal-event tags are not words."""
        return len(re.sub(r"<[^>]*>", " ", self.text).split())


def _stage_direction(match: re.Match) -> str:
    direction = match.group(0).lower()
    return next((tag for key, tag in _VOCAL_EVENTS if key in direction), " ")


def parse_turns(script: str) -> list[Turn]:
    """Split a "Host: ... / Cohost: ..." script into turns.

    An unlabelled line continues the turn above it; anything before the first
    label (a heading, say) is not dialogue and is dropped.
    """
    turns: list[Turn] = []
    for line in script.splitlines():
        match = _TURN_RE.match(line)
        if match:
            turns.append(Turn(match.group(1), match.group(2)))
        elif turns:
            turns[-1].text += f" {line}"
    for turn in turns:
        text = re.sub(r"\[[^\]]*\]", _stage_direction, turn.text)
        turn.text = " ".join(text.replace("*", "").split())
    return [t for t in turns if t.words]


def split_segments(
    turns: list[Turn], max_words: int = MAX_SEGMENT_WORDS
) -> list[list[Turn]]:
    """Group turns into evenly sized segments of at most max_words.

    Evenly sized, so the last request is not a leftover line or two. A single
    turn longer than max_words stays whole: a cut inside a turn is audible.
    """
    total = sum(t.words for t in turns)
    if not total:
        return []
    for count in range(math.ceil(total / max_words), len(turns) + 1):
        segments: list[list[Turn]] = [[] for _ in range(count)]
        spoken = 0
        for turn in turns:
            middle = spoken + turn.words / 2
            segments[int(middle * count / total)].append(turn)
            spoken += turn.words
        segments = [s for s in segments if s]
        if all(sum(t.words for t in s) <= max_words for s in segments):
            return segments
    return [[t] for t in turns]


def _ffmpeg(args: list[str]) -> str:
    """Run ffmpeg and return its stderr; raise AudioToolError on failure."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", *args],
            capture_output=True, text=True, check=False,
            timeout=JOIN_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as e:
        raise AudioToolError("ffmpeg not found. Please install ffmpeg.") from e
    except subprocess.TimeoutExpired as e:
        raise AudioToolError("ffmpeg timed out joining the TTS parts") from e
    if proc.returncode != 0:
        raise AudioToolError(
            f"ffmpeg failed joining the TTS parts: {proc.stderr.strip()[-300:]}"
        )
    return proc.stderr


def measure_loudness(path: str) -> float:
    """Integrated loudness (LUFS) of one file, by ffmpeg's ebur128."""
    found = _LOUDNESS_RE.findall(
        _ffmpeg(["-i", path, "-af", "ebur128=framelog=quiet", "-f", "null", "-"])
    )
    if not found:
        raise AudioToolError(f"ffmpeg gave no loudness for {path}")
    return float(found[-1])


def join_segments(paths: list[str], output_path: str) -> None:
    """Join rendered parts into one WAV at matched loudness.

    One constant gain per part, silence trimmed from both ends, and the same
    short pause between parts whatever silence the model left there.
    """
    trim = "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05"
    inputs: list[str] = []
    chains: list[str] = []
    for i, path in enumerate(paths):
        gain = SEGMENT_LUFS - measure_loudness(path)
        pause = f",apad=pad_dur={JOIN_PAUSE_SECONDS}" if i < len(paths) - 1 else ""
        inputs += ["-i", path]
        chains.append(
            f"[{i}:a]aformat=sample_fmts=flt:sample_rates={JOIN_SAMPLE_RATE}"
            f":channel_layouts=mono,volume={gain:.2f}dB,"
            f"{trim},areverse,{trim},areverse{pause}[a{i}]"
        )
    labels = "".join(f"[a{i}]" for i in range(len(paths)))
    graph = ";".join(chains) + f";{labels}concat=n={len(paths)}:v=0:a=1[out]"
    _ffmpeg([*inputs, "-filter_complex", graph, "-map", "[out]",
             "-c:a", "pcm_s16le", output_path])
