"""Stage 7: always-on, offline wake word ("Hey Jarvis") with openWakeWord.

Runs on its own thread. Paused while a command is being recorded so the two don't
fight over the microphone. Costs roughly 8% of one CPU core while listening (M2).
"""

import threading

import sounddevice as sd
from openwakeword.model import Model

from .stt import SAMPLE_RATE

WAKE_MODEL = "hey_jarvis"
FRAME = 1280            # 80 ms, what openWakeWord expects
THRESHOLD = 0.5         # higher = fewer false wakes, more misses


class WakeWord:
    def __init__(self, on_wake):
        self.on_wake = on_wake
        self.model = Model(wakeword_models=[WAKE_MODEL], inference_framework="onnx")
        self._enabled = False
        self._paused = False
        self._active = threading.Event()   # set when enabled and not paused
        threading.Thread(target=self._loop, daemon=True).start()

    def _update(self):
        if self._enabled and not self._paused:
            self._active.set()
        else:
            self._active.clear()

    def set_enabled(self, on: bool):
        self._enabled = on
        self._update()

    def pause(self):
        self._paused = True
        self._update()

    def resume(self):
        self._paused = False
        self._update()

    def _loop(self):
        while True:
            self._active.wait()
            self.model.reset()
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=FRAME) as stream:
                while self._active.is_set():
                    frame, _ = stream.read(FRAME)
                    if self.model.predict(frame[:, 0])[WAKE_MODEL] >= THRESHOLD:
                        self.pause()  # the command turn resumes us when it's done
                        self.on_wake()
                        break
