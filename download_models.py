"""Download every model the agent uses (about 2 GB). Run once, with internet:

    .venv/bin/python download_models.py

After this it works offline. Safe to run again: finished downloads are skipped.
"""

import numpy as np
import openwakeword.utils

from agent import decide, stt

print("1/4 Wake word")
openwakeword.utils.download_models(["hey_jarvis"])

print("2/4 Whisper small")
stt.transcribe(np.zeros(stt.SAMPLE_RATE, dtype=np.float32), language="en")

print("3/4 Laya")
action, _ = decide.decide_laya("next song please")
assert action == "next_track", f"Laya loaded but answered {action!r}"

print("4/4 Qwen3")
assert decide.decide_llm("play shape of you by ed sheeran"), "Qwen3 loaded but gave no usable answer"

print("Done. Start the agent with: .venv/bin/python app.py")
