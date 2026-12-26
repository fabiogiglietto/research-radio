"""
Feed-contract fallback tests — src/feed_contract.py without the network.

The published schema is fetched live; schema/feed.schema.json is what keeps
ingestion running when that fetch fails, or when FEED_SCHEMA_URL is unset. The
file must therefore be tracked, although .gitignore excludes *.json.

No network, no API keys, no ffmpeg.
"""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import feed_contract  # noqa: E402


def feed(**overrides) -> dict:
    """The smallest feed the contract accepts, with one item to override."""
    item = {
        "id": "bibtex:Doe2026-ab",
        "title": "A paper",
        "content_text": None,
        "date_published": None,
        "tags": [],
        "_discovery_date": "2026-01-01T00:00:00Z",
        "_academic": {},
        **overrides,
    }
    return {
        "version": "https://jsonfeed.org/version/1.1",
        "title": "Feed",
        "items": [item],
    }


class VendoredSchemaTest(unittest.TestCase):
    def assert_contract_enforced(self):
        feed_contract.validate_toread_feed(feed())
        with self.assertRaises(feed_contract.FeedContractError):
            feed_contract.validate_toread_feed(feed(id="Doe2026-ab"))

    def test_used_when_the_published_schema_is_unreachable(self):
        with (
            mock.patch.object(feed_contract, "SCHEMA_URL", "https://example.com/s.json"),
            mock.patch.object(feed_contract.requests, "get",
                              side_effect=requests.ConnectionError("down")) as get,
            self.assertLogs(feed_contract.logger, "WARNING"),
        ):
            self.assert_contract_enforced()
        self.assertEqual(get.call_count, 2)

    def test_used_when_no_schema_url_is_configured(self):
        with (
            mock.patch.object(feed_contract, "SCHEMA_URL", ""),
            mock.patch.object(feed_contract.requests, "get") as get,
        ):
            self.assert_contract_enforced()
        get.assert_not_called()

    def test_is_not_gitignored(self):
        path = feed_contract.VENDORED_SCHEMA.relative_to(ROOT)
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", str(path)], cwd=ROOT)
        self.assertEqual(ignored.returncode, 1)


if __name__ == "__main__":
    unittest.main()
