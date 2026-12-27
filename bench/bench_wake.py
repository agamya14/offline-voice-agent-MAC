"""Test the wake word offline: detector hits, and which of them Whisper confirms.

    .venv/bin/python -m bench.bench_wake

Clips are made with macOS voices in a temporary folder; no microphone involved.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from agent import stt
from agent.wakeword import FRAME, TAIL_FRAMES, Detector, is_wake_phrase

VOICES = ["Rishi", "Lekha", "Samantha", "Daniel", "Karen", "Moira"]
REAL = ["Hey Jarvis", "Hey Jarvis, play some music"]
NOT_WAKE = ["Hey, Travis, are you there? The service is nervous. Say Paris, Harris and Elvis.",
            "Hey Marvin, wait. Hey Davis, come here. The jars vary in size. Hey yaar, visit us."]


def clip(folder: str, voice: str, text: str) -> np.ndarray:
    aiff, wav = Path(folder, "c.aiff"), Path(folder, "c.wav")
    subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
    noise = np.random.default_rng(0).normal(0, 30, 32000)      # a quiet room, before and after
    audio = np.concatenate([noise, stt.load_wav(wav) * 32768, noise])
    return audio.clip(-32768, 32767).astype(np.int16)


def wakes(detector: Detector, audio: np.ndarray) -> tuple[int, int]:
    """(detector hits, hits confirmed by Whisper)"""
    detector.reset()
    frames = iter([audio[i:i + FRAME] for i in range(0, len(audio) - FRAME + 1, FRAME)])
    hits = confirmed = 0
    for frame in frames:
        if detector.process(frame):
            for _ in range(TAIL_FRAMES):
                if (tail := next(frames, None)) is not None:
                    detector.process(tail)
            hits += 1
            confirmed += is_wake_phrase(detector.audio())
            detector.reset()
    return hits, confirmed


def main():
    detector = Detector()
    with tempfile.TemporaryDirectory() as folder:
        for label, texts in (("should wake", REAL), ("should not wake", NOT_WAKE)):
            results = [wakes(detector, clip(folder, v, t)) for v in VOICES for t in texts]
            woke = sum(c > 0 for _, c in results)
            print(f"{label}: woke on {woke}/{len(results)} clips (detector alone: {sum(h > 0 for h, _ in results)})")


if __name__ == "__main__":
    main()
