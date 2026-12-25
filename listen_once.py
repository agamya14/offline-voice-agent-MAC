"""Record from the mic and print what Whisper heard.

    .venv/bin/python listen_once.py          # 4 seconds
    .venv/bin/python listen_once.py 6        # 6 seconds
"""

import sys
import time

import numpy as np

from agent import mic, stt

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 4
stt.transcribe_command(np.zeros(stt.SAMPLE_RATE, dtype=np.float32))  # load model before recording

print(f"🎙  Speak now ({seconds:.0f}s)...", flush=True)
audio = mic.record(seconds)
t0 = time.perf_counter()
text = stt.transcribe_command(audio)
print(f"Heard: {text!r}  ({(time.perf_counter() - t0) * 1000:.0f} ms, peak level {np.abs(audio).max():.2f})")
