"""Everyday Mac controls. Brightness, dark mode and locking use the same private macOS
libraries as the system itself, so they need no permission."""

import ctypes
import re
import subprocess
import time
from pathlib import Path

_PRIVATE = "/System/Library/PrivateFrameworks/{0}.framework/{0}"


def _core_graphics():
    return ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")


def tell_time() -> str:
    return "It's " + time.strftime("%I:%M %p").lstrip("0")


def tell_date() -> str:
    return "It's " + time.strftime("%A, %B ") + str(time.localtime().tm_mday)


def battery() -> str:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    percent = re.search(r"(\d+)%", out)
    if not percent:
        return "This Mac has no battery."
    charging = "discharging" not in out
    left = re.search(r"(\d+):(\d+) remaining", out)
    extra = ", plugged in" if charging else ""
    if left and not charging and left.group(0) != "0:00 remaining":
        extra = f", about {int(left.group(1))} h {int(left.group(2))} min left"
    return f"Battery is at {percent.group(1)}%{extra}"


def screenshot() -> str:
    cg = _core_graphics()
    if not cg.CGPreflightScreenCaptureAccess():
        cg.CGRequestScreenCaptureAccess()   # shows macOS's own prompt, once
        return "Allow Voice Agent under Privacy & Security → Screen Recording, then restart it."
    path = Path.home() / "Desktop" / time.strftime("Screenshot %Y-%m-%d at %H.%M.%S.png")
    subprocess.run(["screencapture", "-x", str(path)], check=True)
    return "Screenshot saved to Desktop" if path.exists() else "The screenshot didn't work."


def lock_screen() -> str:
    ctypes.CDLL(_PRIVATE.format("login")).SACLockScreenImmediate()
    return "Locked"


def brightness(level: str) -> str:
    """'up', 'down' or a number 0-100."""
    lib, display = ctypes.CDLL(_PRIVATE.format("DisplayServices")), _core_graphics().CGMainDisplayID()
    now = ctypes.c_float()
    if lib.DisplayServicesGetBrightness(display, ctypes.byref(now)) != 0:
        return "I can't change this display's brightness."
    step = {"up": now.value + 0.15, "down": now.value - 0.15}
    number = re.search(r"\d+", str(level))
    target = step.get(str(level).lower(), int(number.group()) / 100 if number else now.value)
    target = min(1.0, max(0.05, target))    # never fully black
    lib.DisplayServicesSetBrightness.argtypes = [ctypes.c_uint32, ctypes.c_float]
    lib.DisplayServicesSetBrightness(display, target)
    return f"Brightness {round(target * 100)}%"


def appearance(mode: str) -> str:
    dark = "dark" in mode.lower()
    ctypes.CDLL(_PRIVATE.format("SkyLight")).SLSSetAppearanceThemeLegacy(dark)
    return "Dark mode on" if dark else "Light mode on"
