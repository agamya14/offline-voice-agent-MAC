"""One full turn of the pipeline: hear -> transcribe -> decide -> act.

    .venv/bin/python run_once.py                     # speak into the mic (4 s)
    .venv/bin/python run_once.py --file clip.wav     # use a 16 kHz mono WAV instead
    .venv/bin/python run_once.py --dry-run           # decide but don't act
"""

import argparse
import time

import numpy as np

from agent import mic, stt
from agent.actions import run_action
from agent.decide import decide, decide_all

p = argparse.ArgumentParser()
p.add_argument("--file")
p.add_argument("--seconds", type=float, default=4)
p.add_argument("--dry-run", action="store_true")
opts = p.parse_args()

# Load models up front so the timings below are what you'd feel in use.
stt.transcribe_command(np.zeros(stt.SAMPLE_RATE, dtype=np.float32))
decide("warm up the models please")

if opts.file:
    audio = stt.load_wav(opts.file)
else:
    print(f"🎙  Speak now ({opts.seconds:.0f}s)...", flush=True)
    audio = mic.record(opts.seconds)

t0 = time.perf_counter()
text = stt.transcribe_command(audio)
t1 = time.perf_counter()
decisions = decide_all(text)
t2 = time.perf_counter()

print(f"Heard:   {text!r}  ({(t1 - t0) * 1000:.0f} ms)")
for d in decisions:
    print(f"Decided: {d.action} {d.args}  via {d.source}  ({(t2 - t1) * 1000:.0f} ms)")
    if d.action is None:
        print("Result:  Sorry, I can't do that yet.")
    elif opts.dry_run:
        print("Result:  (dry run, nothing executed)")
    else:
        print(f"Result:  {run_action(d.action, *d.args)}  (total {(time.perf_counter() - t0) * 1000:.0f} ms)")
