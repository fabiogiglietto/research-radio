#!/usr/bin/env python3
"""
Regenerate the audio of already-published episodes, in place.

For an episode whose render is broken beyond what mastering can fix (a dead
gap of digital silence, the wrong paper, a truncated file), this re-runs the
production path — Claude script, Gemini TTS, mastering, level gate — and
replaces the release asset under the SAME filename, then updates only the
byte size and duration in docs/episodes.json and docs/feed.xml, and the script
in data/scripts/. The episode
keeps its guid, pubDate, title, description and platform links, so podcast
apps see a changed enclosure, not a new episode.

The paper stays in data/processed.json throughout: nothing here can make the
generator pick it up again as new.

Usage:
    python scripts/regenerate_episode.py Topinka2026-hb
    python scripts/regenerate_episode.py Topinka2026-hb --no-upload   # render only
    python scripts/regenerate_episode.py --next       # today's share of the queue

data/rerender_queue.json holds the episodes waiting to be replaced, in order.
Reorder or delete ids there to change the plan. A replaced episode leaves the
queue. One that fails keeps its place for the next run, and is moved to the
file's "failed" list the third time, so it cannot block the ones behind it.

Queue runs pay half price where they can: speech uses Gemini's Flex tier, and
the single episode of a normal day also sends its Claude calls as batches. Both
fall back to an ordinary call.

Needs the generator's credentials (GEMINI_API_KEY, Anthropic, Google Drive)
and, to publish, a GITHUB_TOKEN that may edit releases — i.e. it is meant to
run from .github/workflows/regenerate_episode.yml. Exit status 1 when any
episode could not be regenerated; a failed one keeps its old asset.
"""

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timezone
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from config import (  # noqa: E402
    AUDIO_DIR,
    CLAUDE_CONNECTIONS_MODEL,
    EPISODES_FILE,
    FEED_URL,
    GEMINI_API_KEY,
    GOOGLE_APPLICATION_CREDENTIALS,
    GOOGLE_DRIVE_FOLDER_ID,
    OWN_FEED_URL,
    RELATED_WORK_ENABLED,
    RELATED_WORK_MAX,
    TTS_COHOST_VOICE,
    TTS_HOST_VOICE,
    ZETTELKASTEN_SUMMARY_BASE,
    ZETTELKASTEN_TARBALL_URL,
    anthropic_credential_source,
)
from audio_levels import analyze, format_time  # noqa: E402
from feed_parser import fetch_feed, parse_own_papers, parse_papers  # noqa: E402
from repair_audio_levels import update_data_files  # noqa: E402


QUEUE_FILE = os.path.join(ROOT, "data", "rerender_queue.json")


# Episodes per queue run: BOOST_PER_RUN through BOOST_UNTIL, to replace the
# scheduled episodes before they air and before Gemini's TTS price doubles on
# 1 January 2027, then one a day. Six is about 45 TTS requests, which leaves
# room for the generator under Gemini's 100 a day on the lowest paid tier.
BOOST_UNTIL = date(2026, 12, 31)
BOOST_PER_RUN = 6

MAX_FAILURES = 3

# Queue runs are in no hurry (see GeminiAudioGenerator.use_flex).
QUEUE_TTS_BUDGET_SECONDS = 45 * 60
QUEUE_BATCH_WAIT_SECONDS = 45 * 60
# No episode is started later than this into a queue run; the workflow step
# allows 200 min, and one episode can take 50.
QUEUE_LAST_START_SECONDS = 120 * 60


def episodes_per_run(today: date) -> int:
    return BOOST_PER_RUN if today <= BOOST_UNTIL else 1


def load_queue(path: str = QUEUE_FILE) -> dict:
    """{"queue": [ids in order], "attempts": {id: failures}, "failed": [ids]}."""
    try:
        with open(path) as fh:
            data = json.load(fh)
    except FileNotFoundError:
        data = {}
    return {"queue": data.get("queue", []), "attempts": data.get("attempts", {}),
            "failed": data.get("failed", [])}


def settle_queue(eid: str, ok: bool, path: str = QUEUE_FILE) -> None:
    """Record the outcome for one id: done, to be retried, or given up on."""
    data = load_queue(path)
    failures = 0 if ok else data["attempts"].get(eid, 0) + 1
    data["attempts"].pop(eid, None)
    if 0 < failures < MAX_FAILURES:
        data["attempts"][eid] = failures
    else:
        data["queue"] = [i for i in data["queue"] if i != eid]
        if not ok:
            data["failed"].append(eid)
    with open(path, "w") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")


def _require(name: str, value) -> None:
    if not value:
        print(f"Error: {name} not set")
        sys.exit(2)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Re-render published episodes and replace their audio in place."
    )
    ap.add_argument("ids", nargs="*", metavar="EPISODE_ID",
                    help="episode ids (asset name without .mp3, e.g. Topinka2026-hb)")
    ap.add_argument("--no-upload", action="store_true",
                    help="render into audio/ only; leave the release and data files alone")
    ap.add_argument("--next", action="store_true",
                    help="regenerate the next episodes in data/rerender_queue.json")
    args = ap.parse_args()
    if args.next == bool(args.ids):
        ap.error("give either episode ids or --next")
    if args.next:
        args.ids = load_queue()["queue"][:episodes_per_run(datetime.now(timezone.utc).date())]
        if not args.ids:
            print("The re-render queue is empty; nothing to do.")
            return 0

    _require("GEMINI_API_KEY", GEMINI_API_KEY)
    _require("Anthropic credentials", anthropic_credential_source())
    _require("GOOGLE_APPLICATION_CREDENTIALS", GOOGLE_APPLICATION_CREDENTIALS)
    _require("FEED_URL", FEED_URL)
    _require("GOOGLE_DRIVE_FOLDER_ID", GOOGLE_DRIVE_FOLDER_ID)

    # Imports that need credentials or heavy SDKs stay below the checks so a
    # misconfigured run fails with a message, not a traceback.
    from drive_client import DriveClient
    from gemini_audio import GeminiAudioGenerator
    from github_uploader import upload_audio_to_release
    from kasten_client import fetch_vault_bundle
    from src.main import resolve_own_paper_text
    from related_work import select_related
    from script_archive import save_script
    from summary_client import fetch_summary

    with open(EPISODES_FILE) as fh:
        episodes = {
            ep["id"].replace("bibtex:", ""): ep
            for ep in json.load(fh).get("episodes", [])
        }
    unknown = [i for i in args.ids if i not in episodes]
    if unknown:
        print(f"Error: not in {os.path.relpath(EPISODES_FILE, ROOT)}: {unknown}")
        return 2

    print(f"Fetching toread feed from: {FEED_URL}")
    papers = {p.id: p for p in parse_papers(fetch_feed(FEED_URL))}
    if OWN_FEED_URL and any(episodes[i].get("own") for i in args.ids):
        papers.update((p.id, p) for p in parse_own_papers(fetch_feed(OWN_FEED_URL)))

    os.makedirs(AUDIO_DIR, exist_ok=True)
    drive_client = DriveClient(
        credentials_path=GOOGLE_APPLICATION_CREDENTIALS, folder_id=GOOGLE_DRIVE_FOLDER_ID
    )
    audio_generator = GeminiAudioGenerator(api_key=GEMINI_API_KEY)
    audio_generator.VOICES['host'] = TTS_HOST_VOICE
    audio_generator.VOICES['cohost'] = TTS_COHOST_VOICE

    if args.next:
        audio_generator.use_flex = True
        audio_generator.TTS_TOTAL_BUDGET_SECONDS = QUEUE_TTS_BUDGET_SECONDS
        if len(args.ids) == 1:  # two batches per episode; too slow for several
            audio_generator.script_generator.batch_wait_seconds = QUEUE_BATCH_WAIT_SECONDS

    vault_bundle = None
    if RELATED_WORK_ENABLED:
        try:
            vault_bundle = fetch_vault_bundle(ZETTELKASTEN_TARBALL_URL)
        except Exception as e:  # never worth failing a regeneration over
            print(f"  Vault unavailable ({e}); episodes will have no connections")

    rendered: list[str] = []
    published: list[str] = []
    failed: dict[str, str] = {}

    def regenerate(eid: str) -> Optional[str]:
        """Render and publish one episode; why it failed, or None."""
        ep = episodes[eid]
        paper = papers.get(ep["id"])
        print(f"\n{'=' * 60}\nRegenerating: {ep['title']}\nID: {ep['id']}\n{'=' * 60}")
        if paper is None:
            return "paper is no longer in its feed"

        paper_text = (resolve_own_paper_text(paper, drive_client) if ep.get("own")
                      else drive_client.get_pdf_text(paper))
        if not paper_text:
            return "no PDF text"
        print(f"  Extracted {len(paper_text)} characters of paper text")

        summary = fetch_summary(paper.id, ZETTELKASTEN_SUMMARY_BASE)
        related = []
        if vault_bundle:
            try:
                related = select_related(
                    paper.id, paper.title, vault_bundle,
                    audio_generator.script_generator, CLAUDE_CONNECTIONS_MODEL,
                    summary=summary, content_text=paper.content_text or "",
                    paper_text=paper_text, max_n=RELATED_WORK_MAX,
                    # An old episode must not cite one that came after it.
                    before=datetime.fromisoformat(ep["pub_date"]),
                )
            except Exception as e:
                print(f"  Related work unavailable ({e}); continuing without connections")

        audio_path = os.path.join(AUDIO_DIR, f"{eid}.mp3")
        result = audio_generator.generate_podcast(
            paper_text, paper.title, audio_path, summary=summary, related=related
        )
        if not result:
            return "generation failed (see log); old asset kept"
        if result.episode_title:
            # Deliberately not applied: the published title stays stable.
            print(f"  (new script's title, not applied: {result.episode_title})")

        profile = analyze(audio_path)
        size = os.path.getsize(audio_path)
        duration = audio_generator.get_audio_duration(audio_path)
        print(f"  Rendered {size} bytes, {format_time(duration)}, "
              f"level gate {'FLAGGED' if profile.flagged else 'ok'}, "
              f"opening {profile.baseline_db:.1f} dBFS")
        if profile.flagged:  # generate_audio already enforces this; belt and braces
            return "mastered audio failed the level gate"
        rendered.append(eid)
        if args.no_upload:
            return None

        # The old asset is deleted first, so a failed upload leaves a hole:
        # try twice.
        if not (upload_audio_to_release(audio_path) or upload_audio_to_release(audio_path)):
            return "upload failed; release asset may be missing — re-run"
        save_script(audio_path, result.script)
        update_data_files({eid: (size, duration)})
        published.append(eid)
        return None

    started = time.monotonic()
    failures_in_a_row = 0
    for eid in args.ids:
        if args.next and time.monotonic() - started > QUEUE_LAST_START_SECONDS:
            print("\nOut of time; the rest stay in the queue")
            break
        problem = regenerate(eid)
        if problem:
            failed[eid] = problem
            print(f"  {problem}")
        if audio_generator.script_generator.limit_reached:
            print("  The Anthropic usage limit is reached; stopping here")
            break
        if args.next and not args.no_upload:
            settle_queue(eid, ok=problem is None)
        failures_in_a_row = failures_in_a_row + 1 if problem else 0
        if args.next and failures_in_a_row == 2:
            print("  Two failures in a row, so probably not the papers; stopping here")
            break

    print("\n" + "=" * 60)
    print(f"Regenerated: {len(rendered)}   Published: {len(published)}   Failed: {len(failed)}")
    if args.next:
        print(f"Parts rendered at the Flex tier: {audio_generator.flex_renders}; "
              f"Flex requests that failed: {audio_generator.flex_failures}")
    for eid, why in failed.items():
        print(f"  {eid}: {why}")
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
