#!/usr/bin/env python3
"""
Transcribe published episodes whose script was never kept.

Gemini listens to the released MP3 and writes the dialogue as Host:/Cohost:
lines. It is told the paper's reference, so it can spell the authors' names.
Where data/scripts/ holds the episode's real script, the transcript is also
compared with it: that is how the method is tested.

Transcripts are written to --out, never to data/scripts/, which holds only
what was really sent to the voices. Nothing is published or committed.

Usage:
    python scripts/transcribe_episodes.py Topinka2026-hb [--out transcripts]

Needs GEMINI_API_KEY; meant to run from .github/workflows/transcribe_episodes.yml.
Exit status 1 when any episode gave no usable transcript.
"""

import argparse
import difflib
import json
import os
import re
import sys
from typing import NamedTuple

import requests
from google import genai
from google.genai import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import (  # noqa: E402
    EPISODES_FILE,
    GEMINI_API_KEY,
    SCRIPTS_DIR,
    SHOW_NAME,
    TTS_COHOST_VOICE,
    TTS_HOST_VOICE,
)
from gemini_audio import GeminiAudioGenerator  # noqa: E402
from tts_segments import parse_turns  # noqa: E402

TRANSCRIBE_MODEL = os.getenv("GEMINI_TRANSCRIBE_MODEL", "gemini-3.8-flash")

# Flex is half price but may take minutes or be refused; then standard.
TIERS = ((types.ServiceTier.FLEX, 15 * 60), (types.ServiceTier.STANDARD, 5 * 60))

PROMPT = """Transcribe this episode of the podcast "{show}" word for word.

Two people speak. Label the one who opens the show Host and the other Cohost;
they usually introduce themselves as {host} and {cohost}. Tell them apart by
voice, not by what they say.

- Write one line per turn, exactly as "Host: ..." or "Cohost: ...".
- Write what is said from the first word to the last. Do not summarise, skip,
  correct or add anything, and add no notes or timestamps.
- The episode discusses the paper below. Use it only to spell names and terms
  that you hear; never add anything from it that is not said.

{reference}"""


class Comparison(NamedTuple):
    words: int            # in the real script
    wrong: int            # words changed, missing or added
    wrong_speaker: int    # matching words given to the other speaker
    differences: list     # (in the script, in the transcript)


def _labelled_words(text: str) -> list:
    """[(word as compared, speaker, word as written)] for a dialogue."""
    return [
        (re.sub(r"[^\w']", "", word.replace("’", "'")).lower(), turn.speaker, word)
        for turn in parse_turns(text)
        for word in re.sub(r"<[^>]*>|[-–—/]", " ", turn.text).split()
        if re.search(r"\w", word)
    ]


def compare(script: str, transcript: str) -> Comparison:
    """How far a transcript is from the real script, ignoring case and punctuation."""
    a, b = _labelled_words(script), _labelled_words(transcript)
    matcher = difflib.SequenceMatcher(
        None, [w[0] for w in a], [w[0] for w in b], autojunk=False)
    wrong = wrong_speaker = 0
    differences = []
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op == "equal":
            wrong_speaker += sum(x[1] != y[1] for x, y in zip(a[a1:a2], b[b1:b2]))
        else:
            wrong += max(a2 - a1, b2 - b1)
            differences.append((" ".join(w[2] for w in a[a1:a2]),
                                " ".join(w[2] for w in b[b1:b2])))
    return Comparison(len(a), wrong, wrong_speaker, differences)


def pace_problem(transcript: str, seconds: float) -> str:
    """Why the transcript cannot be complete, judged by its length, or ''."""
    words = sum(turn.words for turn in parse_turns(transcript))
    rate = words / (max(seconds, 1) / 60)
    low = GeminiAudioGenerator.MIN_SPEAKING_RATE_WPM
    high = GeminiAudioGenerator.MAX_SPEAKING_RATE_WPM
    if low <= rate <= high:
        return ""
    return f"{words} words for {seconds:.0f}s of audio ({rate:.0f} wpm)"


def transcribe(client, audio: bytes, episode: dict) -> str:
    """The dialogue heard in `audio`. Raises when no complete answer came back."""
    prompt = PROMPT.format(
        show=SHOW_NAME, host=TTS_HOST_VOICE, cohost=TTS_COHOST_VOICE,
        reference=episode["description"].split("Reference:")[-1].strip())
    for tier, timeout in TIERS:
        try:
            response = client.models.generate_content(
                model=TRANSCRIBE_MODEL,
                contents=[types.Part.from_bytes(data=audio, mime_type="audio/mpeg"), prompt],
                config=types.GenerateContentConfig(
                    max_output_tokens=20000,
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                    service_tier=tier,
                    http_options=types.HttpOptions(timeout=timeout * 1000),
                ),
            )
            break
        except Exception as e:
            if tier == TIERS[-1][0]:
                raise
            print(f"  Flex tier did not answer ({type(e).__name__}: {str(e)[:200]}); "
                  "using the standard tier")
    reason = response.candidates[0].finish_reason if response.candidates else None
    if reason != types.FinishReason.STOP or not response.text:
        raise RuntimeError(f"no complete transcript ({reason})")
    usage = response.usage_metadata
    print(f"  Tokens: {usage.prompt_token_count} in, {usage.candidates_token_count} out, "
          f"{usage.thoughts_token_count or 0} thinking ({tier.value})")
    return response.text.strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe published episodes.")
    ap.add_argument("ids", nargs="+", metavar="EPISODE_ID",
                    help="asset name without .mp3, e.g. Topinka2026-hb")
    ap.add_argument("--out", default="transcripts", help="folder for the transcripts")
    args = ap.parse_args()
    if not GEMINI_API_KEY:
        print("Error: GEMINI_API_KEY not set")
        return 2

    with open(EPISODES_FILE) as fh:
        episodes = {ep["id"].replace("bibtex:", ""): ep for ep in json.load(fh)["episodes"]}
    unknown = [i for i in args.ids if i not in episodes]
    if unknown:
        print(f"Error: no such episode: {unknown}")
        return 2

    os.makedirs(args.out, exist_ok=True)
    client = genai.Client(api_key=GEMINI_API_KEY)
    failed = 0
    for eid in args.ids:
        episode = episodes[eid]
        print(f"\n{eid}: {episode['title']}")
        try:
            audio = requests.get(episode["audio_url"], timeout=120)
            audio.raise_for_status()
            text = transcribe(client, audio.content, episode)
        except Exception as e:
            print(f"  Failed: {e}")
            failed += 1
            continue
        with open(os.path.join(args.out, f"{eid}.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        problem = pace_problem(text, episode["duration"])
        if problem:
            print(f"  Incomplete or invented: {problem}")
            failed += 1

        script_path = os.path.join(SCRIPTS_DIR, f"{eid}.txt")
        if os.path.exists(script_path):
            with open(script_path, encoding="utf-8") as fh:
                result = compare(fh.read(), text)
            print(f"  Against the real script: {result.wrong} of {result.words} words differ, "
                  f"{result.wrong_speaker} given to the wrong speaker")
            for ours, heard in result.differences:
                print(f"    script: {ours or '-'}  |  heard: {heard or '-'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
