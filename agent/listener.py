"""Stage 4: record exactly one spoken command, using Silero VAD to find where it starts and ends.

Trimming the silence matters: Whisper invents words ("Hello.", "Thank you.") when fed
silence, and a fixed-length recording makes you wait even after you've finished talking.
"""

import collections
import queue

import numpy as np
import sounddevice as sd
import torch
from silero_vad import load_silero_vad

from .stt import SAMPLE_RATE

CHUNK = 512                 # Silero's required chunk size at 16 kHz (32 ms)
SPEECH_PROB = 0.5           # chunk counts as speech above this
PRE_ROLL_S = 0.3            # keep this much audio from before speech was detected
END_SILENCE_S = 0.8         # stop after this much silence once speech started
MIN_SPEECH_S = 0.25         # less real speech than this is treated as noise
START_TIMEOUT_S = 5.0       # give up if nobody speaks
MAX_SECONDS = 8.0           # hard cap on one command

_model = None
last_peak = 0.0             # loudest sample of the last recording, for diagnosing mic access


def _chunks(seconds: float) -> int:
    return int(seconds * SAMPLE_RATE / CHUNK)


def load():
    global _model
    if _model is None:
        torch.set_num_threads(1)
        _model = load_silero_vad()
    return _model


def record_command(on_speech_start=None) -> np.ndarray | None:
    """Block until one command has been spoken. Returns the audio, or None if nobody spoke."""
    global last_peak
    last_peak = 0.0
    model = load()
    model.reset_states()
    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata[:, 0].copy())

    pre_roll = collections.deque(maxlen=_chunks(PRE_ROLL_S))
    captured: list[np.ndarray] = []
    silent = waited = speech = 0

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=CHUNK, callback=callback):
        while True:
            chunk = q.get()
            last_peak = max(last_peak, float(np.abs(chunk).max()))
            is_speech = model(torch.from_numpy(chunk), SAMPLE_RATE).item() > SPEECH_PROB

            if not captured:
                pre_roll.append(chunk)
                if is_speech:
                    captured.extend(pre_roll)
                    if on_speech_start:
                        on_speech_start()
                else:
                    waited += 1
                    if waited >= _chunks(START_TIMEOUT_S):
                        return None
                continue

            captured.append(chunk)
            speech += is_speech
            silent = 0 if is_speech else silent + 1
            if silent >= _chunks(END_SILENCE_S) or len(captured) >= _chunks(MAX_SECONDS):
                break

    if speech < _chunks(MIN_SPEECH_S):
        return None  # a click or a cough, not a command

    # Drop most of the trailing silence; keep a little so the last word isn't clipped.
    keep = len(captured) - max(0, silent - _chunks(0.2))
    return np.concatenate(captured[:keep])
