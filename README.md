# Paper-to-Podcast Generator

An automated pipeline that converts academic papers into podcast episodes using AI. It fetches papers from a reading list, retrieves PDFs from Google Drive, generates conversational scripts with Anthropic Claude, and produces multi-speaker audio using Google Gemini text-to-speech.

## About This Project

This repository contains the **code** for generating AI-powered podcast discussions of academic papers.

**Note:** "FG's Research Radio" is a podcast produced using this code, focusing on computational social science, platform studies, and misinformation research. If you use this code to create your own podcast, please choose a different name and branding for your show.

## Listen to FG's Research Radio

- [RSS Feed](https://fabiogiglietto.github.io/research-radio/feed.xml)
- [Spotify](https://open.spotify.com/show/5V99ieB2ljNvcwPZ53EoPX)
- [Apple Podcasts](https://podcasts.apple.com/us/podcast/research-radio/id1866587707)

## Related Project: ToRead

This project is designed to work with [ToRead](https://github.com/fabiogiglietto/toread), which converts Paperpile BibTeX exports into JSON feeds enriched with academic metadata (DOIs, citation counts, open access status).

**The full pipeline:**
1. **Paperpile** - Curate papers in your "To Read" folder
2. **ToRead** - Automatically exports to a JSON feed with enriched metadata
3. **Research-Radio** - Converts papers from the feed into podcast episodes

You can use research-radio with any JSON feed of papers, but it's optimized for the feed format produced by ToRead.

## Features

- Fetches papers from a JSON feed (compatible with [ToRead](https://github.com/fabiogiglietto/toread))
- Retrieves PDFs from Google Drive (Paperpile integration)
- Generates natural two-host conversation scripts using Anthropic Claude
- Produces multi-speaker audio with configurable voices
- Publishes as an RSS podcast feed
- Automated via GitHub Actions (hourly checks for new papers)

## Requirements

- Python 3.11+
- Google Cloud service account with Drive API access
- Anthropic API key (dialogue script generation)
- Gemini API key (text-to-speech)
- ffmpeg (for audio conversion)
- GitHub account (for releases and Actions)

## Setup

This repository is both reusable code and the live "FG's Research Radio". What
belongs to the show is in `instance.env`, `data/` and `docs/`; the rest is code.

1. **Clone and install dependencies:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
   cd YOUR_REPO
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Set up Google Cloud:**
   - Create a service account with Drive API access
   - Download the JSON key to `credentials/service-account.json`
   - Share your Drive folder with the service account email

4. **Make the show yours:** replace every value in `instance.env`: `INSTANCE_REPO`,
   the paper feed, the show's name and topics, the podcast metadata and the
   Spotify/Apple ids. On GitHub Actions the file is ignored until
   `INSTANCE_REPO` names your repository, so a copy cannot run as this show.
   Also clear `data/processed.json`, `docs/` and the `.txt` files in `data/scripts/`,
   which hold this show's episodes.

5. **Configure GitHub Actions** (Settings → Secrets and variables → Actions):

   | Setting | Kind | Without it |
   |---------|------|------------|
   | `GCP_SA_KEY` | secret | no Drive access; the run fails |
   | `GOOGLE_DRIVE_FOLDER_ID` | secret | the run stops with an error |
   | `GEMINI_API_KEY` | secret | the run stops with an error |
   | `ANTHROPIC_FEDERATION_RULE_ID`, `ANTHROPIC_ORGANIZATION_ID`, `ANTHROPIC_SERVICE_ACCOUNT_ID` | variables | the run stops with an error |
   | `PODCAST_EMAIL` | secret | the feed shows a placeholder contact address |
   | `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`, `SPOTIFY_REFRESH_TOKEN` | secrets | Spotify links open the show page, not the episode |
   | `PIPELINE_DISPATCH_REPO` | variable | no downstream repo is notified |
   | `PIPELINE_DISPATCH_TOKEN` | secret | only needed with the variable above |

   `PODCAST_EMAIL` is published in `docs/feed.xml`: podcast directories use it to
   verify who owns the show. The secret keeps it out of the code, not out of the feed.

   For Spotify episode links, create an app at https://developer.spotify.com/dashboard
   (it needs a Premium account) with the redirect URI `http://127.0.0.1:8765/callback`
   and the Web API ticked, then run `python scripts/spotify_sign_in.py`. It stores the
   three secrets through the `gh` command. Spotify ends the sign-in after 180 days: run
   it again then. The daily run posts a reminder to the ops Slack channel.

## Usage

**Run locally:**
```bash
python src/main.py
```

**Automated (GitHub Actions):**
The workflow runs hourly, checking for new papers and generating episodes automatically.

**Audit published audio levels:**
```bash
python scripts/audit_audio_levels.py            # every MP3 in the "audio" release
python scripts/audit_audio_levels.py --dir out/ # local files
```
Flags episodes whose speech level drops part-way through and writes a CSV.
To repair flagged episodes in place (re-master, replace the release asset under the same name, fix enclosure sizes), run the **Repair Audio Levels** workflow from the Actions tab, or `python scripts/repair_audio_levels.py --execute` with a token that may edit releases.

The same workflow runs once a day on `data/rerender_queue.json`, which lists the episodes rendered with the drifting voice (July 2026 to January 2027): six a day until 31 December 2026, then one. Edit that file to reorder or drop some. These runs use half-price capacity (Gemini Flex, Claude batches) and fall back to ordinary calls.

To regenerate an episode whose audio is broken beyond mastering (a dead gap, the wrong paper), run the **Regenerate Episode** workflow with its id; the asset is replaced under the same name and guid/pubDate stay put. Tick **sample** to only render it: the MP3 is attached to the workflow run and nothing is published.

**Run the unit tests** (need ffmpeg; CI runs them on every code change and weekly via `.github/workflows/tests.yml`):
```bash
python -m unittest discover -s tests
```

## How It Works

1. **Feed Parser** - Fetches papers from a JSON feed
2. **Drive Client** - Finds and downloads matching PDFs from Google Drive
3. **Audio Generation** - Claude writes a two-host conversation script, then Gemini TTS converts it to audio. The script is rendered in parts of at most 280 words, cut between speaker turns, because the voices speed up and dull inside one long request; a part that goes quiet, is cut off or reads at an implausible pace is rendered once more. The parts are joined at matched loudness, mastered with one ffmpeg chain (`dynaudnorm` + `loudnorm`, -16 LUFS) and checked by a level gate: if speech still sits >10 dB below the opening for >30 s, the episode fails rather than publishing
4. **GitHub Uploader** - Uploads audio files to GitHub Releases
5. **Feed Generator** - Creates/updates the RSS podcast feed

## Available TTS Voices

- Puck, Charon, Kore, Fenrir, Aoede

## License

This code is released under the MIT License. See [LICENSE](LICENSE) for details.

You are free to use, modify, and distribute this code to create your own paper-to-podcast pipeline. However, please create your own podcast identity (name, branding, description) rather than using "FG's Research Radio."

## Acknowledgments

Built with:
- [Anthropic Claude](https://www.anthropic.com/) for dialogue script generation
- [Google Gemini](https://ai.google.dev/) for text-to-speech
- [Google Drive API](https://developers.google.com/drive) for PDF access
- [feedgen](https://github.com/lkiesow/python-feedgen) for RSS feed generation
