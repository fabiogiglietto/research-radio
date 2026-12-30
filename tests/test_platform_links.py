"""Spotify episode links: matched on the title, best-effort, never downgraded."""

import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import platform_links as pl  # noqa: E402

SHOW = "https://open.spotify.com/show/SHOW"


def episode(ep_id, title, spotify=SHOW, **kw):
    return SimpleNamespace(**{
        "id": ep_id, "title": title, "spotify_url": spotify, "apple_url": "",
        "own": False, "audio_mismatch": False,
        "pub_date": datetime(2026, 1, 1, tzinfo=timezone.utc), **kw})


def response(status=200, body=None):
    resp = requests.Response()
    resp.status_code = status
    resp.json = lambda: body
    return resp


class SpotifyLinks(unittest.TestCase):
    def setUp(self):
        self.marker = Path(tempfile.mkdtemp()) / "refused"
        for name, value in {
            "SPOTIFY_SHOW_ID": "SHOW", "SPOTIFY_CLIENT_ID": "id",
            "SPOTIFY_CLIENT_SECRET": "secret", "SPOTIFY_REFRESH_TOKEN": "refresh",
            "SPOTIFY_REFUSED_MARKER": self.marker,
            "_apple_urls_by_guid": lambda: {},
        }.items():
            patch = mock.patch.object(pl, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def enrich(self, episodes, pages, token=None):
        """Run the lookup against canned Spotify pages; return the two mocks."""
        answers = [response(body={"items": items, "next": i < len(pages) - 1})
                   for i, items in enumerate(pages)]
        if token is None:
            token = response(body={"access_token": "t"})
        with mock.patch.object(pl.requests, "post", return_value=token) as post, \
                mock.patch.object(pl.requests, "get", side_effect=answers) as get:
            pl.enrich_episodes(episodes)
        return post, get

    def test_finds_episodes_by_title_across_pages(self):
        eps = [episode("a", "Show: King&#x27;s  court"), episode("b", "Show: B")]
        self.enrich(eps, [[None, {"id": "1", "name": "show: King's court"}],
                          [{"id": "2", "name": "Show: B"}]])
        self.assertEqual([e.spotify_url for e in eps],
                         ["https://open.spotify.com/episode/1",
                          "https://open.spotify.com/episode/2"])

    def test_unmatched_ambiguous_and_unpublished_keep_the_show_page(self):
        eps = [episode("a", "Twice"), episode("b", "Not there"),
               episode("c", "Later", pub_date=datetime(2999, 1, 1, tzinfo=timezone.utc)),
               episode("d", "Own", spotify="", own=True)]
        self.enrich(eps, [[{"id": "1", "name": "Twice"}, {"id": "2", "name": "Twice"},
                           {"id": "3", "name": "Later"}, {"id": "4", "name": "Own"}]])
        self.assertEqual([e.spotify_url for e in eps], [SHOW, SHOW, SHOW, ""])

    def test_a_found_link_is_kept_and_not_looked_up_again(self):
        found = "https://open.spotify.com/episode/1"
        eps = [episode("a", "A", spotify=found)]
        post, get = self.enrich(eps, [])
        self.assertEqual(eps[0].spotify_url, found)
        post.assert_not_called()
        get.assert_not_called()

    def test_expired_sign_in_leaves_the_marker_and_the_show_page(self):
        eps = [episode("a", "A", spotify="")]
        self.enrich(eps, [], token=response(400))
        self.assertEqual(eps[0].spotify_url, SHOW)
        self.assertTrue(self.marker.exists())
        self.enrich(eps, [[{"id": "1", "name": "A"}]])
        self.assertFalse(self.marker.exists())

    def test_spotify_outage_is_not_reported_as_a_refusal(self):
        self.enrich([episode("a", "A")], [], token=response(503))
        self.assertFalse(self.marker.exists())

    def test_without_credentials_nothing_is_called(self):
        eps = [episode("a", "A", spotify="")]
        with mock.patch.object(pl, "SPOTIFY_CLIENT_ID", ""):
            post, _ = self.enrich(eps, [])
        post.assert_not_called()
        self.assertEqual(eps[0].spotify_url, SHOW)


if __name__ == "__main__":
    unittest.main()
