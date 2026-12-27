"""Timers and reminders, kept in data/timers.json so they survive a restart.

The app calls due() once a second. Deadlines are wall-clock times, so a timer that ran out
while the Mac was asleep goes off as soon as it wakes.
"""

import json
import re
import threading
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "timers.json"
MAX_SECONDS = 24 * 3600
_lock = threading.Lock()

_NUMBERS = {w: n for n, ws in {
    1: "one a an ek", 2: "two do", 3: "three teen", 4: "four chaar char", 5: "five paanch panch", 6: "six chhe che",
    7: "seven saat", 8: "eight aath", 9: "nine nau", 10: "ten das dus", 12: "twelve", 15: "fifteen pandrah",
    20: "twenty bees", 25: "twentyfive pachees", 30: "thirty tees", 40: "forty", 45: "fortyfive", 50: "fifty",
    60: "sixty"}.items() for w in ws.split()}
_UNITS = {"h": 3600, "g": 3600, "m": 60, "s": 1}
_DURATION = re.compile(
    r"\b(\d+(?:\.\d+)?|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")\s+"
    r"(hours?|hrs?|ghante|ghanta|minutes?|mins?|minat|seconds?|secs?)( and a half)?\b")
_PHRASES = {r"\b(half an hour|half hour|aadha ghanta|aadhe ghante)\b": 1800, r"\b(dedh ghanta|dedh ghante)\b": 5400}


def parse_duration(text: str) -> tuple[int, str]:
    """(seconds, the text without the duration). 0 seconds if there is none."""
    t = text.lower().replace("-", " ")
    total = 0.0
    for pattern, seconds in _PHRASES.items():
        t, n = re.subn(pattern, " ", t)
        total += n * seconds
    for number, unit, half in _DURATION.findall(t):
        value = _NUMBERS[number] if number in _NUMBERS else float(number)
        total += (value + (0.5 if half else 0)) * _UNITS[unit[0]]
    return int(total), _DURATION.sub(" ", t)


def spoken(seconds: float) -> str:
    """90 -> '1 minute 30 seconds'"""
    seconds = max(0, round(seconds))
    parts = [(seconds // 3600, "hour"), (seconds % 3600 // 60, "minute"), (seconds % 60, "second")]
    return " ".join(f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in parts if n) or "0 seconds"


def _load() -> list[dict]:
    try:
        return json.loads(PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save(timers: list[dict]) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(timers, indent=2, ensure_ascii=False))


def set_timer(duration: str, label: str = "") -> str:
    seconds = int(duration) if str(duration).isdigit() else parse_duration(str(duration))[0]
    if not 1 <= seconds <= MAX_SECONDS:
        return "I can set timers from 1 second to 24 hours."
    with _lock:
        _save(_load() + [{"at": time.time() + seconds, "seconds": seconds, "label": label}])
    return f"I'll remind you in {spoken(seconds)}: {label}" if label else f"Timer set for {spoken(seconds)}"


def cancel_timer() -> str:
    with _lock:
        count = len(_load())
        _save([])
    return "No timer is running." if not count else "Timer cancelled" if count == 1 else f"Cancelled {count} timers"


def timer_status() -> str:
    timers = sorted(_load(), key=lambda t: t["at"])
    if not timers:
        return "No timer is running."
    return ", ".join(f"{spoken(t['at'] - time.time())} left" + (f" for {t['label']}" if t["label"] else "")
                     for t in timers)


def due() -> list[str]:
    """Remove finished timers and return what to announce for each."""
    if not PATH.exists():
        return []
    with _lock:
        timers, now = _load(), time.time()
        done = [t for t in timers if t["at"] <= now]
        if done:
            _save([t for t in timers if t["at"] > now])
    return [f"Reminder: {t['label']}" if t["label"] else f"Your timer for {spoken(t['seconds'])} is done" for t in done]
