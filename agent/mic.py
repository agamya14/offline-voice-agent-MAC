"""Microphone capture. Fixed-length for now; Stage 4 adds voice activity detection."""

import numpy as np
import sounddevice as sd

from .stt import SAMPLE_RATE


def record(seconds: float) -> np.ndarray:
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]
