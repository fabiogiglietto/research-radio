#!/usr/bin/env python3
"""
Research Radio - Main Orchestrator

Converts academic papers into podcast episodes using:
- PaperPile PDFs from Google Drive
- Claude for podcast script generation
- Gemini for multi-speaker TTS
"""

import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    FEED_URL,
    OWN_FEED_URL,
    OWN_PAPERS_MIN_YEAR,
    PROCESSED_FILE,
    AUDIO_DIR,
    GEMINI_API_KEY,
    anthropic_credential_source,
    GOOGLE_APPLICATION_CREDENTIALS,
    GOOGLE_DRIVE_FOLDER_ID,
    TTS_HOST_VOICE,
    TTS_COHOST_VOICE,
    ZETTELKASTEN_SUMMARY_BASE,
    ZETTELKASTEN_TARBALL_URL,
    HALF_PRICE_ENABLED,
    RELATED_WORK_ENABLED,
    RELATED_WORK_MAX,
    CLAUDE_CONNECTIONS_MODEL,
)
from src.feed_parser import (
    has_placeholder_key,
    same_work,
    get_new_papers,
    save_processed_id,
    Paper,
    parse_papers,
    parse_own_papers,
    fetch_feed,
    load_processed_ids,
)
from src.feed_contract import validate_toread_feed
from src.drive_client import DriveClient
from src.gemini_audio import GeminiAudioGenerator
from src.pdf_extractor import get_paper_text, truncate_text
from src.kasten_client import fetch_vault_bundle
from src.related_work import select_related
from src.summary_client import fetch_summary
from src.feed_generator import (
    load_episodes,
    create_episode_from_paper,
    add_episode,
    generate_podcast_feed,
    next_publish_slot,
)
from src.platform_links import enrich_and_save
from src.script_archive import save_script

# Rate limiting: minimum hours between episode publications
MIN_HOURS_BETWEEN_EPISODES = 24

# Wall-clock ceiling for one run, mirroring the workflow step:
#   timeout --signal=SIGABRT --kill-after=1m 90m python -u src/main.py
# Override with RUN_BUDGET_SECONDS if that ever changes. It must stay larger
# than one paper's worst case plus TEARDOWN_RESERVE_SECONDS (see
# generation_cutoff), or no paper is ever started.
#
# Why a run needs a budget at all: gemini_audio bounds one *episode*
# (TTS_TOTAL_BUDGET_SECONDS), but nothing bounded a *run*, and main() generates
# a podcast for every queued paper. With a backlog larger than the budget, the
# run is killed mid-paper every time — and that is not merely a lost episode.
# The step fails, so every later step is skipped: the commit that records
# data/processed.json and docs/episodes.json, the feed regeneration, and the
# downstream dispatch. Episodes made before the kill stay uploaded to the
# Release but unrecorded, so the next run regenerates them and dies in the same
# place. Run 47290292325 (2026-12-04) burned 25 min on a 47-paper backlog,
# produced 3 episodes and committed none of them.
#
# Generating fewer papers per run costs nothing that listeners can see:
# next_publish_slot paces the feed at one episode per MIN_HOURS_BETWEEN_EPISODES,
# so anything generated beyond that rate only queues further into the future.
RUN_BUDGET_SECONDS = int(os.environ.get("RUN_BUDGET_SECONDS", 90 * 60))

# Teardown that must still run after the last paper: Spotify/Apple link
# enrichment and feed regeneration.
TEARDOWN_RESERVE_SECONDS = 120

# What one paper costs besides the TTS itself: the Drive PDF text, the Claude
# script and episode title, related-work selection, mastering and the Release
# upload. In run 47290292325 these totalled well under a minute per paper
# (script ~55s being the bulk); 2 min leaves room.
PAPER_OVERHEAD_SECONDS = 120

# Half-price generation (HALF_PRICE_ENABLED): voices on Gemini's Flex tier, and
# the connections and script calls as Claude batches awaited inside the run.
# Both usually take no longer than ordinary calls; these are the ceilings.
# TTS needs more than its usual 15 min, or no Flex request would be started
# (see GeminiAudioGenerator._generate_flex).
HALF_PRICE_TTS_BUDGET_SECONDS = 30 * 60
BATCH_WAIT_SECONDS = 15 * 60
BATCHES_PER_PAPER = 2

# Written when a run produces no episodes *and* hit real errors, so the
# workflow can fail the job from a step that runs after the commit and the
# downstream dispatch. Never committed — the commit step adds explicit paths.
TOTAL_FAILURE_MARKER = ".generator-total-failure"
from src.github_uploader import upload_audio_to_release


def sanitize_filename(paper_id: str) -> str:
    """Convert paper ID to a safe filename."""
    # Remove 'bibtex:' prefix and replace unsafe characters
    name = paper_id.replace('bibtex:', '').replace('/', '_').replace('\\', '_')
    return name[:100]  # Limit length


def use_half_price(audio_generator: GeminiAudioGenerator) -> None:
    """Switch a generator to half-price capacity, with room to wait for it."""
    audio_generator.use_flex = True
    audio_generator.TTS_TOTAL_BUDGET_SECONDS = HALF_PRICE_TTS_BUDGET_SECONDS
    audio_generator.script_generator.batch_wait_seconds = BATCH_WAIT_SECONDS


def generation_cutoff(audio_generator: GeminiAudioGenerator) -> float:
    """Elapsed seconds after which this run must not start another paper.

    A paper is only started while the run can still absorb the worst case the
    audio layer allows for it — GeminiAudioGenerator.TTS_TOTAL_BUDGET_SECONDS
    is the ceiling on every TTS attempt for one episode, the
    re-renders included, its batches may each wait their full time, and
    PAPER_OVERHEAD_SECONDS covers the rest — *and* the
    teardown that follows the loop. Papers past the mark are left for the next
    run, which is the entire point: being killed mid-paper skips the commit
    step and so discards every episode the run had already finished.
    """
    worst_case_paper = (
        audio_generator.TTS_TOTAL_BUDGET_SECONDS
        + BATCHES_PER_PAPER * audio_generator.script_generator.batch_wait_seconds
        + PAPER_OVERHEAD_SECONDS
    )
    return RUN_BUDGET_SECONDS - worst_case_paper - TEARDOWN_RESERVE_SECONDS


def process_paper(
    paper: Paper,
    paper_text: str,
    audio_generator: GeminiAudioGenerator,
    vault_bundle: Optional[dict] = None,
) -> bool:
    """
    Generate, upload and register a podcast episode for one paper.

    `paper_text` is the already-resolved source text — a PDF extract for
    toread papers, an open-access PDF or abstract for the author's own papers.
    The caller decides where it comes from.

    `vault_bundle` is the fg-zettelkasten vault, fetched once per run by the
    caller (it is ~12 MB; fetching it per paper would re-download it for every
    queued paper). None means no connections are drawn.

    Returns True if successful, False otherwise.
    """
    print(f"\n{'='*60}")
    print(f"Processing: {paper.title}")
    print(f"ID: {paper.id}")
    print(f"Authors: {', '.join(paper.authors) if paper.authors else 'Unknown'}")
    print('='*60)

    # Step 1: Generate podcast (Claude script + Gemini TTS)
    print("\n[1/2] Generating podcast (Claude script + Gemini TTS)...")
    audio_filename = f"{sanitize_filename(paper.id)}.mp3"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)

    # Set custom voices if configured
    audio_generator.VOICES['host'] = TTS_HOST_VOICE
    audio_generator.VOICES['cohost'] = TTS_COHOST_VOICE

    # Optional scaffold: the structured summary from the fg-zettelkasten vault.
    summary = fetch_summary(paper.id, ZETTELKASTEN_SUMMARY_BASE)
    if summary:
        print("  Using fg-zettelkasten summary as a scaffold")

    # Optional: papers the show already covered that speak to this one. Never
    # allowed to fail the episode — an error here yields no connections, and
    # the script is written exactly as it was before.
    related = []
    if vault_bundle:
        try:
            related = select_related(
                paper.id,
                paper.title,
                vault_bundle,
                audio_generator.script_generator,
                CLAUDE_CONNECTIONS_MODEL,
                summary=summary,
                content_text=paper.content_text or "",
                paper_text=paper_text,
                max_n=RELATED_WORK_MAX,
            )
        except Exception as e:
            print(f"  Related work unavailable ({e}); continuing without connections")

    podcast_result = audio_generator.generate_podcast(
        paper_text, paper.title, audio_path, summary=summary, related=related
    )
    if not podcast_result:
        print("  Failed to generate podcast. Skipping paper.")
        return False

    # Use generated episode title if available, otherwise fall back to paper title
    episode_title = podcast_result.episode_title or paper.title

    audio_size = os.path.getsize(podcast_result.audio_path)
    audio_duration = audio_generator.get_audio_duration(podcast_result.audio_path)
    print(f"  Audio: {audio_filename} ({audio_size / 1024 / 1024:.1f}MB, {audio_duration // 60}:{audio_duration % 60:02d})")

    # Step 2: Upload to GitHub Release
    print("\n[2/2] Uploading to GitHub Release...")
    upload_success = upload_audio_to_release(audio_path)
    if not upload_success:
        print("  Failed to upload audio. Skipping episode to prevent orphan entry.")
        return False
    save_script(audio_path, podcast_result.script)

    # Schedule the episode into the next free RSS slot. The audio is already
    # live on GitHub Releases (uploaded above); pub_date controls only when the
    # episode surfaces in the podcast feed, pacing listeners to one per slot.
    pub_date = next_publish_slot(MIN_HOURS_BETWEEN_EPISODES)
    print(f"  Scheduled for publication: {pub_date.strftime('%Y-%m-%d %H:%M UTC')}")

    # Extract year from date_published
    paper_year = None
    if paper.date_published:
        import re
        year_match = re.search(r'(\d{4})', paper.date_published)
        if year_match:
            paper_year = year_match.group(1)

    episode = create_episode_from_paper(
        paper_id=paper.id,
        paper_title=paper.title,
        paper_authors=paper.authors,
        audio_filename=audio_filename,
        audio_size=audio_size,
        duration=audio_duration,
        pub_date=pub_date,
        paper_url=paper.external_url or paper.url,
        paper_year=paper_year,
        episode_title=episode_title,
        is_own=paper.is_own
    )

    add_episode(episode)
    save_processed_id(PROCESSED_FILE, paper.id)

    print(f"\n  Successfully processed: {paper.title}")
    return True


def get_papers_from_drive(drive_client: DriveClient, processed_file: str, max_age_days: int = 30) -> list[Paper]:
    """
    Get papers from the feed that have matching PDFs in Drive.

    Returns only unprocessed papers that have a PDF in the Drive folder
    that was modified within the last max_age_days. A paper the show already
    covered under another key is left out, and one whose key is still a
    placeholder waits until its record is complete.
    """
    feed_data = fetch_feed(FEED_URL)
    validate_toread_feed(feed_data)
    all_papers = parse_papers(feed_data)
    processed_ids = load_processed_ids(processed_file)

    # Own-paper episodes are not in the show's feed, so they do not count.
    covered = [(ep.id, ep.description) for ep in load_episodes() if not ep.own]

    # Calculate cutoff date for recent PDFs
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    cutoff_str = cutoff_date.strftime('%Y-%m-%d')

    papers_with_pdfs = []
    for paper in all_papers:
        if paper.id in processed_ids:
            continue
        # Classics (toread `_classic`, Paperpile's Classics folder) are added
        # in bulk for the kasten only: no episode.
        if paper.is_classic:
            continue

        # Check if PDF exists in Drive
        pdf_info = drive_client.find_pdf(paper)
        if pdf_info:
            # Check if PDF was modified recently
            modified_time = pdf_info.get('modifiedTime', '')
            if modified_time >= cutoff_str:
                if has_placeholder_key(paper):
                    print(f"  Waiting for complete metadata: {paper.id} ({paper.title})")
                    continue
                earlier = next((eid for eid, ref in covered if same_work(paper, ref)), None)
                if earlier:
                    print(f"  Skipping {paper.id}: same paper as episode {earlier}")
                    continue
                papers_with_pdfs.append(paper)

    return papers_with_pdfs


def resolve_own_paper_text(paper: Paper, drive_client: DriveClient) -> Optional[str]:
    """Full-text source for one of the author's own publications — a PDF or nothing.

    Order: a manually-added Paperpile Drive PDF, then the open-access PDF from
    the feed (the green-OA copy the author deposits in ORA). There is no
    abstract fallback: an own paper with no PDF is skipped, since an
    abstract-only episode would be too thin to publish.

    Returns the extracted text, or None when no PDF is available.
    """
    # 1. Manual override: a PDF dropped into the Paperpile Drive folder.
    text = drive_client.get_pdf_text(paper)
    if text:
        print(f"  Source text: Drive PDF ({len(text)} chars)")
        return text

    # 2. Open-access PDF advertised by the feed (resolved from ORA green OA).
    if paper.open_access_pdf_url:
        text = get_paper_text(paper.open_access_pdf_url)
        if text:
            text = truncate_text(text, 80000)
            print(f"  Source text: open-access PDF ({len(text)} chars)")
            return text
        print("  Open-access PDF could not be downloaded or read")

    return None


def get_own_papers(processed_file: str, min_year: int) -> list[Paper]:
    """Fetch the author's own publications; return recent, unprocessed ones.

    Only papers published in `min_year` or later are returned — older own
    papers are intentionally left without a podcast. Unlike toread papers
    these need no Drive PDF; text is resolved later (see resolve_own_paper_text).
    """
    if not OWN_FEED_URL:
        return []

    try:
        feed_data = fetch_feed(OWN_FEED_URL)
    except Exception as e:
        print(f"  Could not fetch own-publications feed: {e}")
        return []

    processed_ids = load_processed_ids(processed_file)
    selected = []
    for paper in parse_own_papers(feed_data):
        if paper.id in processed_ids:
            continue
        if paper.year is None or paper.year < min_year:
            continue
        selected.append(paper)
    return selected


def main():
    """Main entry point."""
    print("="*60)
    print("Research Radio - Paper to Podcast Generator")
    print("="*60)

    # CI checks out fresh, but a local re-run would otherwise inherit the
    # previous run's marker and report a failure that did not happen.
    if os.path.exists(TOTAL_FAILURE_MARKER):
        os.remove(TOTAL_FAILURE_MARKER)

    # Validate configuration
    if not GEMINI_API_KEY:
        print("Error: GEMINI_API_KEY not set")
        sys.exit(1)

    # Not a bare ANTHROPIC_API_KEY check: under Workload Identity Federation
    # there is no API key, and the SDK federates from the OIDC token instead.
    if anthropic_credential_source() is None:
        print("Error: no Anthropic credentials. Set ANTHROPIC_API_KEY, or set "
              "ANTHROPIC_FEDERATION_RULE_ID / _ORGANIZATION_ID / "
              "_SERVICE_ACCOUNT_ID / _IDENTITY_TOKEN_FILE for federation.")
        sys.exit(1)

    if not GOOGLE_APPLICATION_CREDENTIALS:
        print("Error: GOOGLE_APPLICATION_CREDENTIALS not set")
        sys.exit(1)

    for name, value in (("FEED_URL", FEED_URL),
                        ("GOOGLE_DRIVE_FOLDER_ID", GOOGLE_DRIVE_FOLDER_ID)):
        if not value:
            print(f"Error: {name} not set (see instance.env and README)")
            sys.exit(1)

    # Ensure directories exist
    os.makedirs(AUDIO_DIR, exist_ok=True)

    # Initialize clients
    print("\nInitializing clients...")
    drive_client = DriveClient(
        credentials_path=GOOGLE_APPLICATION_CREDENTIALS,
        folder_id=GOOGLE_DRIVE_FOLDER_ID
    )
    audio_generator = GeminiAudioGenerator(api_key=GEMINI_API_KEY)
    if HALF_PRICE_ENABLED:
        use_half_price(audio_generator)

    # Source 1 — the toread reading list (needs a recent Paperpile Drive PDF).
    print(f"\nFetching toread feed from: {FEED_URL}")
    print(f"Checking Drive folder: {GOOGLE_DRIVE_FOLDER_ID}")
    print("Only processing PDFs modified in the last 30 days")
    toread_papers = get_papers_from_drive(drive_client, PROCESSED_FILE, max_age_days=30)

    # Source 2 — the author's own publications (year >= OWN_PAPERS_MIN_YEAR).
    print(f"\nFetching own-publications feed from: {OWN_FEED_URL}")
    print(f"Only processing own papers published in {OWN_PAPERS_MIN_YEAR} or later")
    own_papers = get_own_papers(PROCESSED_FILE, OWN_PAPERS_MIN_YEAR)

    if not toread_papers and not own_papers:
        print("\nNo new papers found.")
        # Still regenerate the feed: a previously-queued episode may have
        # reached its scheduled slot and now needs to surface.
        print("Refreshing Spotify/Apple episode links...")
        print(f"  {enrich_and_save()} episode(s) updated")
        print("Regenerating feed so any due episodes can surface...")
        generate_podcast_feed()
        return

    print(f"\nFound {len(toread_papers)} toread paper(s) and "
          f"{len(own_papers)} own paper(s) to process:")
    for i, paper in enumerate(toread_papers + own_papers, 1):
        tag = " [own]" if paper.is_own else ""
        print(f"  {i}. {paper.title}{tag}")

    # Generate a podcast for every queued paper now — generation is no longer
    # rate-limited. Publication is paced separately: each episode is scheduled
    # into the next free RSS slot (see next_publish_slot / generate_podcast_feed),
    # so Spotify/Apple listeners still receive about one per slot.
    print(f"\nPublication paced one per {MIN_HOURS_BETWEEN_EPISODES}h")

    # Fetched once for the whole run: every queued paper ranks against the same
    # vault, and the archive is ~12 MB.
    vault_bundle = None
    if RELATED_WORK_ENABLED:
        print("\nFetching the fg-zettelkasten vault for related work...")
        try:
            vault_bundle = fetch_vault_bundle(ZETTELKASTEN_TARBALL_URL)
        except Exception as e:
            # Belt and braces: fetch_vault_bundle already returns None for the
            # failures it anticipates, but nothing about related work is worth
            # losing a run of episodes over.
            print(f"  Vault unavailable ({e}); episodes will have no connections")

    successful = 0
    failed = 0
    # A paper with no PDF is an expected outcome, not a fault: own papers are
    # skipped by design when no open-access PDF exists, and some toread entries
    # have no Paperpile PDF yet (see MISSING_PDFS.md). Counting those as
    # failures is what made "Generated: 0, Failed: 5" indistinguishable from a
    # total outage, so they are tracked separately and never alert.
    skipped = 0
    # Papers the run had no time left to start. Not a fault and never alerted:
    # the next run picks them up, with their Drive PDF and feed entry unchanged.
    deferred = 0

    run_started = time.monotonic()
    cutoff = generation_cutoff(audio_generator)
    print(
        f"\nRun budget: {RUN_BUDGET_SECONDS // 60}m; no new paper is started "
        f"after {cutoff / 60:.0f}m elapsed"
    )

    # toread papers — text comes from the matched Paperpile Drive PDF.
    for paper in toread_papers:
        if time.monotonic() - run_started >= cutoff:
            deferred += 1
            continue
        try:
            paper_text = drive_client.get_pdf_text(paper)
            if not paper_text:
                print(f"\nNo PDF text for {paper.id}; skipping.")
                skipped += 1
                continue
            print(f"  Extracted {len(paper_text)} characters from Drive PDF")
            if process_paper(paper, paper_text, audio_generator, vault_bundle):
                successful += 1
            else:
                failed += 1
        except Exception as e:
            print(f"\nError processing paper {paper.id}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    # Own publications — full text from a PDF; papers with no PDF are skipped.
    for paper in own_papers:
        if time.monotonic() - run_started >= cutoff:
            deferred += 1
            continue
        try:
            print(f"\nResolving source text for own paper: {paper.title}")
            paper_text = resolve_own_paper_text(paper, drive_client)
            if not paper_text:
                print(f"No PDF for own paper {paper.id}; skipping.")
                skipped += 1
                continue
            if process_paper(paper, paper_text, audio_generator, vault_bundle):
                successful += 1
            else:
                failed += 1
        except Exception as e:
            print(f"\nError processing own paper {paper.id}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    if deferred:
        print(
            f"\nRun budget reached after {(time.monotonic() - run_started) / 60:.1f}m; "
            f"{deferred} paper(s) left for the next run."
        )

    # Refresh per-episode Spotify/Apple links before regenerating the feed.
    print("\nRefreshing Spotify/Apple episode links...")
    print(f"  {enrich_and_save()} episode(s) updated")

    # Generate updated feed
    print("\n" + "="*60)
    print("Generating podcast feed...")
    generate_podcast_feed()

    # Summary
    print("\n" + "="*60)
    print("Summary:")
    print(f"  Generated: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Skipped (no PDF): {skipped}")
    print(f"  Deferred (run budget): {deferred}")
    print(f"  Voice parts at half price: {audio_generator.flex_renders} "
          f"(refused: {audio_generator.flex_failures})")
    print("="*60)

    # The workflow's `if: failure()` alert can only see the job's status, and
    # exiting 0 unconditionally is why the 2026-08-20 run — every TTS call
    # dead, "Generated: 0, Failed: 5" — was still reported as a green build and
    # nobody was paged for three days.
    #
    # But this process must NOT exit non-zero to report that. A failed step
    # skips every later step, including the repository_dispatch that ticks
    # the website and fg-zettelkasten, and the commit that carries
    # the regenerated feed.xml — which is what publishes an episode generated
    # on an earlier run whose pub_date has now arrived. Failing here would turn
    # a one-stage outage into a stalled four-repo pipeline and withhold an
    # already-rendered episode.
    #
    # So leave a marker instead and let the workflow fail the job in a step
    # placed after the commit and dispatch steps. See TOTAL_FAILURE_MARKER.
    if failed:
        if successful == 0:
            print(
                f"::error::Generated no episodes; {failed} paper(s) failed with "
                f"real errors. See the log above for the failing stage."
            )
            with open(TOTAL_FAILURE_MARKER, "w") as fh:
                fh.write(f"{failed}\n")
        else:
            print(
                f"::warning::{failed} paper(s) failed, {successful} succeeded. "
                f"Committing the successful episodes."
            )


if __name__ == "__main__":
    main()
