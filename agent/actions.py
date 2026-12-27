"""Stage 1: the action layer.

Every action the voice agent can take lives here as a plain function. Later
stages (speech-to-text, Laya/Qwen decision model) only have to pick an action
name from ACTIONS and supply its arguments.
"""

import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote as urlquote

from rapidfuzz import fuzz, process, utils

from . import catalog, files, folders, osa, song_index, system, timers


# ---------- Spotify playback ----------

def _spotify(cmd: str) -> str:
    return osa.run(f'tell application "Spotify" to {cmd}')


def spotify_running() -> bool:
    # Checked first because any `tell application "Spotify"` would launch it.
    return subprocess.run(["pgrep", "-x", "Spotify"], capture_output=True).returncode == 0


def current_track(timeout: float = 10.0) -> dict | None:
    """What Spotify has loaded right now, or None if it's closed or empty."""
    if not spotify_running():
        return None
    try:
        info = osa.run(
            'tell application "Spotify" to return (player state as string) & "\n" & '
            '(name of current track) & "\n" & (artist of current track) & "\n" & (id of current track)',
            timeout=timeout,
        )
    except osa.AppleScriptError:
        return None
    state, name, artist, uri = info.split("\n")
    if not uri.startswith("spotify:track:"):
        return None  # ads, podcasts, local files
    return {"state": state, "name": name, "artist": artist, "uri": uri}


def remember_current_track() -> str:
    """Save whatever Spotify is currently playing into the local song index."""
    track = current_track()
    if not track:
        return "Nothing is loaded in Spotify right now."
    added = song_index.add(track["name"], track["artist"], track["uri"])
    return f"{'Saved' if added else 'Already knew'}: {track['name']} by {track['artist']}"


def _started() -> dict | None:
    """Did Spotify load a track? It loads nothing, without an error, if an ID no longer exists."""
    for _ in range(6):
        time.sleep(0.25)
        track = current_track(timeout=2)
        if track and track["state"] == "playing":
            return track
    return None


def play_song(query: str) -> str:
    """Play a song, or a random one by an artist: from your history, then the catalogue, else open search."""
    if re.search(r"\bliked songs?\b", query, re.I):
        # AppleScript can't start this playlist, only show it.
        subprocess.run(["open", "spotify:collection:tracks"], check=True)
        return "Opened your Liked Songs. Press play there to start."
    match = song_index.find(query)
    if not match or match[1] < 90:      # a song you've played wins only if it clearly matches
        known = catalog.find(query)
        if known:
            song, kind = known
            for uri in [song["uri"], *song.get("others", [])]:
                _spotify(f"play track {osa.quote(uri)}")
                track = _started()
                if track:
                    return f"Playing {track['name']} by {track['artist']}"
            query = f"{song['name']} {song['artist']}"      # retired ID; at least search for the right name
    if match:
        song, score, kind = match
        _spotify(f"play track {osa.quote(song['uri'])}")
        if kind == "artist":
            return f"Playing {song['artist']}: {song['name']}"
        return f"Playing {song['name']} by {song['artist']} (match {score:.0f}%)"
    # Fallback: show Spotify's search results; the user (or, later, UI automation) picks one.
    subprocess.run(["open", f"spotify:search:{urlquote(query)}"], check=True)
    return f"'{query}' can't be played directly, so I opened Spotify search for it."


def resume() -> str:
    _spotify("play")
    return "Resumed"


def pause() -> str:
    # Spotify sometimes ignores a pause sent right after a track change, so confirm it.
    for _ in range(3):
        _spotify("pause")
        time.sleep(0.3)
        if _spotify("get player state") != "playing":
            break
    return "Paused"


def next_track() -> str:
    _spotify("next track")
    return "Next track"


def previous_track() -> str:
    _spotify("previous track")
    return "Previous track"


def set_volume(level: int) -> str:
    level = max(0, min(100, int(level)))
    _spotify(f"set sound volume to {level}")
    return f"Volume {level}"


def volume_up(step: int = 15) -> str:
    current = int(_spotify("get sound volume"))
    return set_volume(current + step)


def volume_down(step: int = 15) -> str:
    current = int(_spotify("get sound volume"))
    return set_volume(current - step)


DUCK_VOLUME = 10


def duck() -> int | None:
    """Turn Spotify down while we listen, so its vocals don't get transcribed. Returns the old volume."""
    if not spotify_running():
        return None
    try:
        if _spotify("get player state") != "playing":
            return None
        old = int(_spotify("get sound volume"))
        _spotify(f"set sound volume to {min(old, DUCK_VOLUME)}")
        return old
    except osa.AppleScriptError:
        return None


def unduck(old: int | None) -> None:
    if old is not None:
        _spotify(f"set sound volume to {old}")


def now_playing() -> str:
    try:
        return _spotify('return (name of current track) & " by " & (artist of current track)')
    except osa.AppleScriptError:
        return "Nothing is playing."


# ---------- Apps ----------

APP_DIRS = [Path("/Applications"), Path("/System/Applications"), Path("/System/Applications/Utilities")]


def installed_apps() -> list[str]:
    names = set()
    for d in APP_DIRS:
        if d.exists():
            names.update(p.stem for p in d.glob("*.app"))
    return sorted(names)


# Spoken nicknames that fuzzy matching can't guess.
APP_ALIASES = {
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "code": "Visual Studio Code",
    "chrome": "Google Chrome",
    "settings": "System Settings",
}


def _match_app(name: str) -> str | None:
    name = APP_ALIASES.get(name.lower().strip(), name)
    best = process.extractOne(
        name, installed_apps(), scorer=fuzz.WRatio, processor=utils.default_process
    )
    return best[0] if best and best[1] >= 75 else None


def open_app(name: str) -> str:
    """Open an app. People rarely say "folder", so fall back to a folder of that name."""
    app = _match_app(name)
    folder = folders.find(name, min_score=90)
    said_app_name = app and name.lower().strip() in (app.lower(), *APP_ALIASES)
    # "open codi": an exactly named folder beats an app that only roughly matches.
    if folder and not said_app_name and (folder[1] == 100 or not app):
        return open_folder(name)
    if not app and files.find(name):
        return files.open_file(name)
    if not app:
        return f"Couldn't find an app, folder or document called '{name}'."
    subprocess.run(["open", "-a", app], check=True)
    return f"Opened {app}"


def quit_app(name: str) -> str:
    app = _match_app(name)
    if not app:
        return f"Couldn't find an app called '{name}'."
    osa.run(f"tell application {osa.quote(app)} to quit")
    return f"Quit {app}"


# ---------- Folders ----------

def open_folder(name: str, app: str | None = None) -> str:
    """Open a folder in Finder, or in the given app ("open codi in vs code")."""
    match = folders.find(name)
    if not match:
        return f"Couldn't find a folder called '{name}'."
    path, _ = match
    if not app:
        subprocess.run(["open", str(path)], check=True)
        return f"Opened {folders.describe(path)}"
    app_name = _match_app(app)
    if not app_name:
        return f"Couldn't find an app called '{app}'."
    subprocess.run(["open", "-a", app_name, str(path)], check=True)
    return f"Opened {folders.describe(path)} in {app_name}"


# ---------- Registry ----------
# name -> (function, description). The descriptions double as the label
# definitions we'll hand to the decision model in a later stage.

ACTIONS = {
    "play_song": (play_song, "play a specific song, artist or track by name"),
    "resume": (resume, "resume or start music playback"),
    "pause": (pause, "pause or stop the music"),
    "next_track": (next_track, "skip to the next song"),
    "previous_track": (previous_track, "go back to the previous song"),
    "set_volume": (set_volume, "set music volume to a specific number"),
    "volume_up": (volume_up, "make the music louder"),
    "volume_down": (volume_down, "make the music quieter"),
    "now_playing": (now_playing, "say which song is currently playing"),
    "remember_current_track": (remember_current_track, "save the current song for offline lookup"),
    "open_app": (open_app, "open or launch an application"),
    "quit_app": (quit_app, "close or quit an application"),
    "open_folder": (open_folder, "open a folder or directory of files"),
    "open_file": (files.open_file, "open a document such as a PDF, by name"),
    "find_file": (files.find_file, "find where a document is"),
    "set_timer": (timers.set_timer, "set a timer or reminder for a length of time"),
    "cancel_timer": (timers.cancel_timer, "cancel the timer"),
    "timer_status": (timers.timer_status, "say how much time is left on the timer"),
    "tell_time": (system.tell_time, "say the current time here"),
    "tell_date": (system.tell_date, "say today's date or day"),
    "battery": (system.battery, "say how much battery is left"),
    "screenshot": (system.screenshot, "take a screenshot"),
    "lock_screen": (system.lock_screen, "lock the screen"),
    "brightness": (system.brightness, "change the screen brightness"),
    "appearance": (system.appearance, "switch dark mode or light mode"),
}


def run_action(name: str, *args) -> str:
    if name not in ACTIONS:
        raise KeyError(f"Unknown action '{name}'. Known: {', '.join(ACTIONS)}")
    return ACTIONS[name][0](*args)
