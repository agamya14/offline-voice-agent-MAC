"""Generate spoken test commands with macOS's built-in voices (fully offline).

Rishi = Indian English voice, Lekha = Hindi voice.
Output: bench/clips/*.wav (16 kHz mono) + bench/clips/manifest.json
"""

import json
import subprocess
from pathlib import Path

CLIPS = Path(__file__).parent / "clips"

# (id, voice, text spoken, keywords the transcript must contain to count as correct)
COMMANDS = [
    ("en_play", "Rishi", "Play Kesariya by Arijit Singh", ["kesariya", "arijit"]),
    ("en_pause", "Rishi", "Pause the music", ["pause"]),
    ("en_next", "Rishi", "Next song please", ["next"]),
    ("en_volup", "Rishi", "Turn the volume up", ["volume", "up"]),
    ("en_open", "Rishi", "Open Visual Studio Code", ["visual studio", "code"]),
    ("en_play2", "Rishi", "Play Tum Hi Ho on Spotify", ["tum hi ho", "spotify"]),
    ("hing_stop", "Rishi", "Gaana band karo", ["gaana|gana", "band"]),
    ("hing_next", "Rishi", "Agla gaana chalao", ["agla", "gaana|gana"]),
    ("hing_vol", "Rishi", "Volume thoda kam karo", ["volume", "kam"]),
    ("hing_open", "Rishi", "Spotify kholo", ["spotify", "kholo"]),
    ("hi_play", "Lekha", "अरिजीत सिंह का केसरिया गाना बजाओ", ["arijit|अरिजीत", "kesariya|केसरिया"]),
    ("hi_volup", "Lekha", "आवाज़ बढ़ाओ", ["awaaz|awaz|आवाज", "badhao|बढ़ाओ|बढाओ"]),
    ("hi_next", "Lekha", "अगला गाना चलाओ", ["agla|अगला", "gaana|gana|गाना"]),
]


def main():
    CLIPS.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cid, voice, text, keywords in COMMANDS:
        aiff, wav = CLIPS / f"{cid}.aiff", CLIPS / f"{cid}.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True)
        aiff.unlink()
        manifest.append({"id": cid, "voice": voice, "text": text, "keywords": keywords})
    (CLIPS / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Wrote {len(manifest)} clips to {CLIPS}")


if __name__ == "__main__":
    main()
