"""Stage 7: always-on, offline wake word ("Hey Jarvis") in two steps.

1. openWakeWord listens on its own thread, at a deliberately low threshold: at the usual 0.5 it
   missed Indian-accented voices and still woke up for lectures ("Hey, Travis").
2. Whisper then checks the last two seconds for the word itself (`is_wake_phrase`, called by the
   app on its model thread), and only then does the app react.

In a quiet room the detector isn't run at all, which is most of its CPU cost.
"""

import collections
import re
import threading

import numpy as np
import sounddevice as sd
from openwakeword.model import Model
from rapidfuzz import fuzz

from .stt import SAMPLE_RATE, transcribe

WAKE_MODEL = "hey_jarvis"
FRAME = 1280                # 80 ms, what openWakeWord expects
THRESHOLD = 0.3             # low on purpose: Whisper confirms every hit
VERIFY_FRAMES = 25          # 2 s of audio handed to Whisper
TAIL_FRAMES = 4             # the score peaks before "-vis" is over; wait for the whole word

MIN_RMS = 60                # int16 units; quieter than this is never speech
SPEECH_OVER_FLOOR = 2.5     # speech is at least this much louder than the room
HOLD_FRAMES = 20            # keep detecting for 1.6 s after the last loud frame
PRE_ROLL_FRAMES = 6         # fed to the detector when sound starts, so "Hey" isn't clipped


# Unprompted, Whisper writes "Javas" or "Javish". Naming the sound-alikes next to the real word
# teaches it the spelling without pushing it to hear Jarvis everywhere.
VERIFY_PROMPT = "Hey Jarvis, Hey Travis, service, harvest, Paris, garage."


def is_wake_phrase(audio: np.ndarray) -> bool:
    """Does Whisper hear "Jarvis" too?"""
    words = re.findall(r"[a-z]+", transcribe(audio, language="en", prompt=VERIFY_PROMPT).lower())
    return any(fuzz.ratio(w, "jarvis") >= 80 for w in words)


class Detector:
    """Frame-by-frame wake word detection, separate from the microphone so it can be tested."""

    def __init__(self):
        self.model = Model(wakeword_models=[WAKE_MODEL], inference_framework="onnx")
        self.reset()

    def reset(self):
        self.model.reset()
        self.recent = collections.deque(maxlen=VERIFY_FRAMES)
        self.levels = collections.deque(maxlen=125)     # 10 s, to estimate the room's noise floor
        self.hold = 0

    def process(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        self.levels.append(rms)
        self.recent.append(frame)
        if rms > max(MIN_RMS, SPEECH_OVER_FLOOR * min(self.levels)):
            if self.hold == 0:
                for old in list(self.recent)[-PRE_ROLL_FRAMES - 1:-1]:
                    self.model.predict(old)
            self.hold = HOLD_FRAMES
        elif self.hold:
            self.hold -= 1
        return self.hold > 0 and self.model.predict(frame)[WAKE_MODEL] >= THRESHOLD

    def audio(self) -> np.ndarray:
        return np.concatenate(self.recent).astype(np.float32) / 32768.0


class WakeWord:
    """Runs the detector on the microphone. `on_wake(audio)` gets the last two seconds of sound.

    Paused while a command is handled, so the two don't fight over the microphone.
    """

    def __init__(self, on_wake):
        self.on_wake = on_wake
        self.detector = Detector()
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
            self.detector.reset()
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=FRAME) as stream:
                countdown = None
                while self._active.is_set():
                    frame, _ = stream.read(FRAME)
                    hit = self.detector.process(frame[:, 0].copy())
                    if countdown is None:
                        countdown = TAIL_FRAMES if hit else None
                        continue
                    countdown -= 1
                    if countdown == 0:
                        self.pause()  # the command turn resumes us when it's done
                        self.on_wake(self.detector.audio())
                        break
