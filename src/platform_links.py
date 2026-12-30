"""Resolve per-episode Spotify and Apple Podcasts URLs for published episodes.

Spotify and Apple mint their own episode ids when they ingest the RSS feed, so a
per-episode deep link can't be derived locally — it has to be looked up from each
platform's catalogue and matched back to our episodes:

- Apple: the free iTunes Lookup API returns every episode with its `episodeGuid`,
  which equals our `bibtex:` episode id — a deterministic, credential-free join.
- Spotify: the Web API lists the show's episodes without their guid, so they are
  matched on the title, which is the one in our feed. It needs a Spotify app
  (`SPOTIFY_CLIENT_ID`/`SPOTIFY_CLIENT_SECRET`) and, where Spotify refuses the
  app alone, a sign-in (`SPOTIFY_REFRESH_TOKEN`) that expires after 180 days —
  `scripts/spotify_sign_in.py` makes and renews it. Until an episode is found,
  and without credentials, its link is the show page.

Resolution is best-effort: a platform lookup that fails is logged and skipped so
it never blocks podcast generation. The resolved URLs are written into
docs/episodes.json, which fg-zettelkasten reads to render each paper note's
Podcast section.

Run standalone to backfill links into the existing feed:
    python -m src.platform_links
"""
from __future__ import annotations

import html
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

from config import (
    APPLE_PODCAST_ID,
    APPLE_PODCAST_COUNTRY,
    PROJECT_ROOT,
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_REFRESH_TOKEN,
    SPOTIFY_SHOW_ID,
)

_ITUNES_LOOKUP = "https://itunes.apple.com/lookup"
_ITUNES_LIMIT = 200  # the lookup API's maximum
_SPOTIFY_TOKEN = "https://accounts.spotify.com/api/token"
_SPOTIFY_API = "https://api.spotify.com/v1"
_SPOTIFY_PAGE = 50  # the episodes endpoint's maximum

# Left behind when Spotify refuses our credentials, for the workflow to alert on.
SPOTIFY_REFUSED_MARKER = Path(PROJECT_ROOT) / ".spotify-refused"


def _apple_urls_by_guid(timeout: int = 30) -> dict[str, str]:
    """Map episode guid ("bibtex:...") -> Apple Podcasts episode URL."""
    if not APPLE_PODCAST_ID:
        return {}
    resp = requests.get(
        _ITUNES_LOOKUP,
        params={
            "id": APPLE_PODCAST_ID,
            "country": APPLE_PODCAST_COUNTRY,
            "media": "podcast",
            "entity": "podcastEpisode",
            "limit": _ITUNES_LIMIT,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    out: dict[str, str] = {}
    for item in resp.json().get("results", []):
        if item.get("wrapperType") != "podcastEpisode":
            continue
        guid = item.get("episodeGuid")
        url = item.get("trackViewUrl")
        if guid and url:
            out[guid] = url.split("&uo=")[0]  # drop the analytics param
    if len(out) >= _ITUNES_LIMIT:
        print("  apple: hit the lookup cap; oldest episodes may be unresolved")
    return out


def _spotify_show_url() -> str:
    """The Spotify show page URL, or "" when no show id is configured."""
    return f"https://open.spotify.com/show/{SPOTIFY_SHOW_ID}" if SPOTIFY_SHOW_ID else ""


def spotify_access_token(client_id: str, client_secret: str,
                         refresh_token: str = "", timeout: int = 30) -> str:
    """A short-lived access token: the user's with a refresh token, else the app's."""
    grant = ({"grant_type": "refresh_token", "refresh_token": refresh_token}
             if refresh_token else {"grant_type": "client_credentials"})
    resp = requests.post(_SPOTIFY_TOKEN, data=grant,
                         auth=(client_id, client_secret), timeout=timeout)
    resp.raise_for_status()
    return resp.json()["access_token"]


def spotify_episode_page(token: str, offset: int = 0, limit: int = _SPOTIFY_PAGE,
                         timeout: int = 30) -> dict:
    """One page of the show's episodes, newest first."""
    resp = requests.get(
        f"{_SPOTIFY_API}/shows/{SPOTIFY_SHOW_ID}/episodes",
        params={"market": APPLE_PODCAST_COUNTRY.upper(), "limit": limit,
                "offset": offset},
        headers={"Authorization": f"Bearer {token}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def _title_key(title: str) -> str:
    """A title as compared across platforms: entities decoded, spacing and case flat."""
    return " ".join(html.unescape(title or "").split()).casefold()


def _spotify_urls_by_title(wanted: set[str]) -> dict[str, str]:
    """Map title key -> Spotify episode URL, paging until all `wanted` are found.

    A title that two Spotify episodes share is left out: a wrong episode is
    worse than the show page."""
    token = spotify_access_token(
        SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REFRESH_TOKEN)
    found: dict[str, set[str]] = {}
    offset = 0
    while not wanted <= found.keys():
        page = spotify_episode_page(token, offset)
        for item in page.get("items") or []:
            if item and item.get("id"):  # unavailable episodes come back as null
                found.setdefault(_title_key(item.get("name")), set()).add(item["id"])
        offset += _SPOTIFY_PAGE
        if not page.get("next"):
            break
    return {title: f"https://open.spotify.com/episode/{next(iter(ids))}"
            for title, ids in found.items() if len(ids) == 1}


def _resolve_spotify(episodes) -> dict[str, str]:
    """Episode id -> Spotify episode URL, for published episodes that lack one.

    Best-effort. A refusal of our credentials (as opposed to a network blip)
    also leaves `SPOTIFY_REFUSED_MARKER`: an expired sign-in never fails a run,
    so without it nobody would notice."""
    SPOTIFY_REFUSED_MARKER.unlink(missing_ok=True)
    if not (SPOTIFY_SHOW_ID and SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET):
        return {}
    now = datetime.now(timezone.utc)
    missing = {
        ep.id: _title_key(ep.title) for ep in episodes
        if not ep.own and not ep.audio_mismatch and "/episode/" not in ep.spotify_url
        and ep.pub_date <= now
    }
    if not missing:
        return {}
    titles = list(missing.values())
    try:
        by_title = _spotify_urls_by_title(set(titles))
    except requests.RequestException as exc:  # non-fatal
        status = exc.response.status_code if exc.response is not None else None
        print(f"::warning::Spotify episode lookup failed ({status or type(exc).__name__})")
        if status in (400, 401, 403):
            SPOTIFY_REFUSED_MARKER.touch()
        return {}
    out = {ep_id: by_title[t] for ep_id, t in missing.items()
           if t in by_title and titles.count(t) == 1}
    print(f"  spotify: {len(out)} of {len(missing)} missing episode link(s) found")
    return out


def enrich_episodes(episodes) -> int:
    """Fill apple_url / spotify_url on each Episode in place; return count changed.

    Own-publication episodes are excluded from the public feed and never reach
    Spotify/Apple, so they are left untouched. Both lookups are best-effort: on
    a failure the links already found stay."""
    try:
        apple = _apple_urls_by_guid()
    except requests.RequestException as exc:  # noqa: BLE001 - non-fatal
        print(f"  apple: lookup failed ({exc})")
        apple = {}
    spotify = _resolve_spotify(episodes)
    show_url = _spotify_show_url()

    changed = 0
    for ep in episodes:
        if ep.own:
            continue
        new_apple = apple.get(ep.id, ep.apple_url)
        kept = ep.spotify_url if "/episode/" in ep.spotify_url else show_url
        new_spotify = spotify.get(ep.id) or kept or ep.spotify_url
        if new_apple != ep.apple_url or new_spotify != ep.spotify_url:
            ep.apple_url = new_apple
            ep.spotify_url = new_spotify
            changed += 1
    return changed


def enrich_and_save() -> int:
    """Load episodes, resolve platform links, persist if anything changed."""
    from src.feed_generator import load_episodes, save_episodes

    episodes = load_episodes()
    changed = enrich_episodes(episodes)
    if changed:
        save_episodes(episodes)
    return changed


def main() -> int:
    changed = enrich_and_save()
    print(f"platform links: {changed} episode(s) updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
