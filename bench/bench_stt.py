"""Compare Whisper model sizes and language modes on the test clips.

    .venv/bin/python -m bench.bench_stt [model ...]
"""

import json
import re
import sys
import time
from pathlib import Path

from agent import stt

CLIPS = Path(__file__).parent / "clips"

MODELS = sys.argv[1:] or [
    "mlx-community/whisper-base-mlx",
    "mlx-community/whisper-small-mlx",
    "mlx-community/whisper-large-v3-turbo",
]

# language=None lets Whisper auto-detect. The prompt nudges it toward Roman-script Hinglish.
HINGLISH_PROMPT = "Gaana chalao, agla gaana, volume kam karo, Spotify kholo, Arijit Singh ka Kesariya bajao."
MODES = {
    "auto": dict(language=None),
    "en": dict(language="en"),
    "en+prompt": dict(language="en", prompt=HINGLISH_PROMPT),
}


def hit(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return all(any(alt in t for alt in kw.split("|")) for kw in keywords)


def main():
    manifest = json.loads((CLIPS / "manifest.json").read_text())
    audio = {c["id"]: stt.load_wav(CLIPS / f"{c['id']}.wav") for c in manifest}
    for model in MODELS:
        stt.transcribe(audio[manifest[0]["id"]], model=model)  # warm-up: download + load
        for mode, kw in MODES.items():
            correct, times = 0, []
            print(f"\n=== {model.split('/')[-1]} | {mode}")
            for c in manifest:
                t0 = time.perf_counter()
                text = stt.transcribe(audio[c["id"]], model=model, **kw)
                times.append(time.perf_counter() - t0)
                ok = hit(text, c["keywords"])
                correct += ok
                print(f"  {'✓' if ok else '✗'} {c['id']:10} {times[-1]*1000:5.0f}ms  {text}")
            print(f"  -> {correct}/{len(manifest)} correct, avg {sum(times)/len(times)*1000:.0f}ms")


if __name__ == "__main__":
    main()
