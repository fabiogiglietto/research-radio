"""Set up, or renew, the Spotify access that finds each episode's Spotify page.

Run on a computer with a browser:
    python scripts/spotify_sign_in.py

Needs an app from https://developer.spotify.com/dashboard with the redirect URI
http://127.0.0.1:8765/callback. Asks for its client ID and secret, checks
whether Spotify answers the app alone, and opens the browser to sign in only if
it does not. The secrets go to GitHub through the `gh` command; without it they
are printed for you to paste into the repository's settings.

A sign-in lasts 180 days, then run this again.
"""
import getpass
import secrets
import shutil
import subprocess
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import requests
from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PROJECT_ROOT, SPOTIFY_SHOW_ID  # noqa: E402
from src.platform_links import spotify_access_token, spotify_episode_page  # noqa: E402

INSTANCE_REPO = dotenv_values(Path(PROJECT_ROOT) / "instance.env")["INSTANCE_REPO"]
PORT = 8765
REDIRECT_URI = f"http://127.0.0.1:{PORT}/callback"


def works(token: str) -> bool:
    """Whether Spotify lists the show's episodes for this token."""
    try:
        return bool(spotify_episode_page(token, limit=1).get("items"))
    except requests.HTTPError as exc:
        print(f"  Spotify answered {exc.response.status_code}")
        return False


def authorization_code(client_id: str) -> str:
    """Open the browser to sign in; return the code Spotify sends back."""
    state = secrets.token_urlsafe(16)
    answer: dict[str, list[str]] = {}

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/callback":
                answer.update(parse_qs(url.query))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Done. You can close this page.")

        def log_message(self, *args):  # the request line holds the code
            pass

    server = HTTPServer(("127.0.0.1", PORT), Callback)
    url = "https://accounts.spotify.com/authorize?" + urlencode({
        "client_id": client_id, "response_type": "code",
        "redirect_uri": REDIRECT_URI, "state": state})
    print(f"Opening your browser. If nothing happens, open:\n  {url}")
    webbrowser.open(url)
    while not answer:
        server.handle_request()
    server.server_close()
    if answer.get("state") != [state] or "code" not in answer:
        sys.exit(f"Sign-in failed: {answer.get('error', ['unexpected answer'])[0]}")
    return answer["code"][0]


def refresh_token(client_id: str, client_secret: str) -> str:
    resp = requests.post(
        "https://accounts.spotify.com/api/token",
        data={"grant_type": "authorization_code", "redirect_uri": REDIRECT_URI,
              "code": authorization_code(client_id)},
        auth=(client_id, client_secret), timeout=30)
    resp.raise_for_status()
    return resp.json()["refresh_token"]


def store(values: dict[str, str]) -> None:
    for name, value in values.items():
        if shutil.which("gh") and subprocess.run(
                ["gh", "secret", "set", name, "--repo", INSTANCE_REPO],
                input=value, text=True).returncode == 0:
            print(f"  {name}: saved in {INSTANCE_REPO}")
        else:
            print(f"  add this secret to {INSTANCE_REPO} by hand: {name} = {value}")


def main() -> None:
    if not SPOTIFY_SHOW_ID:
        sys.exit("SPOTIFY_SHOW_ID is not set in instance.env")
    client_id = input("Client ID: ").strip()
    client_secret = getpass.getpass("Client secret (not shown): ").strip()
    values = {"SPOTIFY_CLIENT_ID": client_id, "SPOTIFY_CLIENT_SECRET": client_secret}

    print("Checking whether the app works without a sign-in...")
    if works(spotify_access_token(client_id, client_secret)):
        print("It does, so there is nothing to renew.")
    else:
        token = refresh_token(client_id, client_secret)
        if not works(spotify_access_token(client_id, client_secret, token)):
            sys.exit("Signed in, but Spotify still does not list the episodes.")
        values["SPOTIFY_REFRESH_TOKEN"] = token
        print("Signed in. This lasts 180 days.")
    store(values)


if __name__ == "__main__":
    main()
