"""The voice agent as a menu bar app.

    .venv/bin/python app.py

Press ⌥ Space (Option+Space) anywhere, or say "Hey Jarvis" (if enabled in the menu),
speak a command, and it happens.
Also triggerable from the menu bar icon, or with `kill -USR1 <pid>` (handy for scripts).
"""

import queue
import signal
import subprocess
import threading
import time

import numpy as np
import rumps
from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
from PyObjCTools import AppHelper
from quickmachotkey import mask, quickHotKey
from quickmachotkey.constants import kVK_Space, optionKey

from agent import decide as decider
from agent import folders, listener, settings, song_index, stt
from agent.actions import current_track, duck, run_action, unduck
from agent.ui import Popup
from agent.wakeword import WakeWord


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class VoiceAgentApp(rumps.App):
    def __init__(self):
        super().__init__("Voice Agent", title="⏳", quit_button="Quit")
        self.settings = settings.load()
        self.listen_item = rumps.MenuItem("Listen  (⌥ Space)", callback=lambda _: self.trigger())
        self.wake_item = rumps.MenuItem("Wake word: “Hey Jarvis”", callback=self.toggle_wake)
        self.speak_item = rumps.MenuItem("Speak replies", callback=self.toggle_speak)
        self.wake_item.state = self.settings["wake_word"]
        self.speak_item.state = self.settings["speak_replies"]
        self.menu = [self.listen_item, self.wake_item, self.speak_item]
        self.wake = None
        self.popup = None
        self.ready = False
        self.busy = False
        self.signal_pending = False
        self.last_uri = None
        # All model work happens on this one thread: MLX state shouldn't hop between threads.
        self.jobs: queue.Queue[None] = queue.Queue()
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        self.warm_up()
        while True:
            self.jobs.get()
            self.turn()

    # ----- startup -----

    def warm_up(self):
        t0 = time.perf_counter()
        # Own thread: macOS may ask permission for Desktop/Documents/Downloads, which blocks the scan.
        threading.Thread(target=folders.all_folders, daemon=True).start()
        listener.load()
        stt.transcribe_command(np.zeros(stt.SAMPLE_RATE, dtype=np.float32))
        decider.decide_laya("warm up")
        decider._load_llm()
        self.wake = WakeWord(on_wake=self.on_wake)
        self.wake.set_enabled(bool(self.wake_item.state))
        self.ready = True
        AppHelper.callAfter(setattr, self, "title", "🎙")
        log(f"models ready in {time.perf_counter() - t0:.1f}s")

    # ----- UI helpers (safe to call from any thread) -----

    def show(self, title, detail="", hide_after=None):
        def _do():
            if self.popup is None:
                self.popup = Popup()
            self.popup.show(title, detail, hide_after)
        AppHelper.callAfter(_do)

    def toggle_speak(self, item):
        item.state = not item.state
        self.save_settings()

    def toggle_wake(self, item):
        item.state = not item.state
        if self.wake:
            self.wake.set_enabled(bool(item.state))
        self.save_settings()
        log(f"wake word {'on' if item.state else 'off'}")

    def save_settings(self):
        self.settings.update(wake_word=bool(self.wake_item.state), speak_replies=bool(self.speak_item.state))
        settings.save(self.settings)

    # ----- one listening turn -----

    def on_wake(self):
        log("wake word heard")
        if not self.trigger():
            self.wake.resume()

    def trigger(self) -> bool:
        if not self.ready:
            self.show("⏳ Still loading models…", "Try again in a few seconds", hide_after=2)
            return False
        if self.busy:
            return False
        self.busy = True
        self.jobs.put(None)
        return True

    def turn(self):
        if self.wake:
            self.wake.pause()  # one microphone user at a time
        try:
            log("listening")
            self.show("🎙 Listening…", "Speak your command")
            ducked = duck()
            try:
                audio = listener.record_command(on_speech_start=lambda: self.show("🎙 Listening…", "…"))
            finally:
                unduck(ducked)  # restore before acting, so "volume up" starts from the real level
            if audio is None:
                log(f"no speech (mic peak {listener.last_peak:.3f})")
                if listener.last_peak == 0.0:
                    # macOS hands a blocked app pure digital silence.
                    self.show("🎤 No microphone access",
                              "System Settings → Privacy & Security → Microphone", hide_after=5)
                else:
                    self.show("😶 Didn't hear anything", "", hide_after=2)
                return
            self.show("💭 Thinking…")
            t0 = time.perf_counter()
            text = stt.transcribe_command(audio)
            if not text:
                log("only noise")
                self.show("😶 Didn't catch that", "", hide_after=2)
                return
            d = decider.decide(text)
            log(f"heard {text!r} -> {d.action} {d.args} via {d.source} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
            if d.action is None:
                result = "Sorry, I can't do that yet."
            else:
                result = run_action(d.action, *d.args)
            log(f"result: {result}")
            self.show(f"“{text}”", result, hide_after=3)
            if self.speak_item.state:
                subprocess.Popen(["say", result])
        except Exception as e:  # keep the app alive whatever happens
            log(f"error: {e!r}")
            self.show("⚠️ Something went wrong", str(e), hide_after=4)
        finally:
            self.busy = False
            if self.wake:
                self.wake.resume()

    # ----- learn songs as you listen -----

    @rumps.timer(10)
    def learn_songs(self, _):
        if self.busy:
            return  # don't compete with a command for Spotify
        track = current_track(timeout=2)  # runs on the UI thread; never block it for long
        if track and track["state"] == "playing" and track["uri"] != self.last_uri:
            self.last_uri = track["uri"]
            if song_index.add(track["name"], track["artist"], track["uri"]):
                log(f"learned: {track['name']} by {track['artist']}")

    # ----- external trigger (SIGUSR1) -----

    @rumps.timer(0.25)
    def poll_signal(self, _):
        # Python only runs signal handlers when the interpreter gets control; this timer gives it that.
        if self.signal_pending:
            self.signal_pending = False
            self.trigger()


def main():
    NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)  # no Dock icon
    app = VoiceAgentApp()

    @quickHotKey(virtualKey=kVK_Space, modifierMask=mask(optionKey))
    def on_hotkey() -> None:
        app.trigger()

    def on_usr1(*_):
        app.signal_pending = True
    signal.signal(signal.SIGUSR1, on_usr1)

    log("starting; press ⌥ Space to talk")
    app.run()


if __name__ == "__main__":
    main()
