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

import mlx.core as mx
import numpy as np
import rumps
from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
from PyObjCTools import AppHelper
from quickmachotkey import mask, quickHotKey
from quickmachotkey.constants import kVK_Space, optionKey

from agent import decide as decider
from agent import folders, listener, settings, song_index, stt, timers
from agent.actions import current_track, duck, run_action, unduck
from agent.ui import Popup
from agent.wakeword import WakeWord, is_wake_phrase


# MLX otherwise keeps every buffer it ever freed, ~1 GB after a few commands.
MLX_CACHE_BYTES = 128 * 1024 * 1024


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
        self.jobs: queue.Queue[np.ndarray | None] = queue.Queue()  # wake word audio to verify, or None
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        self.warm_up()
        while True:
            try:
                wake_audio = self.jobs.get(timeout=30)
            except queue.Empty:
                if decider.unload_idle():
                    log("unloaded Laya and Qwen")
                continue
            self.turn(wake_audio)

    # ----- startup -----

    def warm_up(self):
        t0 = time.perf_counter()
        # Own thread: macOS may ask permission for Desktop/Documents/Downloads, which blocks the scan.
        threading.Thread(target=folders.all_folders, daemon=True).start()
        listener.load()
        mx.set_cache_limit(MLX_CACHE_BYTES)
        stt.transcribe_command(np.zeros(stt.SAMPLE_RATE, dtype=np.float32))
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

    def hide(self):
        AppHelper.callAfter(lambda: self.popup and self.popup.hide())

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

    def on_wake(self, audio):
        if not self.trigger(audio):
            self.wake.resume()

    def trigger(self, wake_audio=None) -> bool:
        if not self.ready:
            self.show("⏳ Still loading models…", "Try again in a few seconds", hide_after=2)
            return False
        if self.busy:
            return False
        self.busy = True
        self.jobs.put(wake_audio)
        return True

    def turn(self, wake_audio=None):
        if self.wake:
            self.wake.pause()  # one microphone user at a time
        try:
            if wake_audio is not None:
                if not is_wake_phrase(wake_audio):
                    log("ignored a false wake")
                    return
                log("wake word heard")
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
            results = []
            for d in decider.decide_all(text):
                if d.action == "screenshot":
                    self.hide()
                    time.sleep(0.4)  # keep our own popup out of the picture
                log(f"heard {text!r} -> {d.action} {d.args} via {d.source} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
                results.append(run_action(d.action, *d.args) if d.action else "Sorry, I can't do that yet.")
            result = ", then ".join(results)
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

    # ----- timers and reminders -----

    @rumps.timer(1)
    def ring_timers(self, _):
        for message in timers.due():
            log(f"timer: {message}")
            self.show("⏰ " + message, "", hide_after=15)
            # Announced aloud even with "Speak replies" off: you've probably looked away.
            subprocess.Popen(["sh", "-c", 'afplay "$1"; afplay "$1"; say "$2"', "sh",
                              "/System/Library/Sounds/Glass.aiff", message])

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
