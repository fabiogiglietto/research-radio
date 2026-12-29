"""
Script Archive - Keeps the script of every published episode.

The dialogue Claude writes used to exist only until the voices had read it.
Each published episode now leaves it in data/scripts/, one text file named
like its MP3 (the paper's BibTeX key), and the workflows commit that folder
with the other data files.
"""

import os

from config import SCRIPTS_DIR


def save_script(audio_path: str, script: str, directory: str = SCRIPTS_DIR) -> None:
    """Write the script of the episode whose audio is `audio_path`.

    Call it once the audio is uploaded, so the archive holds what listeners
    hear. A failed write is reported, never raised: the episode is already
    live and still has to be registered.
    """
    name = os.path.splitext(os.path.basename(audio_path))[0]
    path = os.path.join(directory, f"{name}.txt")
    try:
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(script.rstrip() + "\n")
        print(f"  Script saved: {path}")
    except OSError as e:
        print(f"::warning::Could not save the script of {name}: {e}")
