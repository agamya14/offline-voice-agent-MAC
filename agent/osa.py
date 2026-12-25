"""Thin wrapper around macOS `osascript` (AppleScript)."""

import subprocess


class AppleScriptError(RuntimeError):
    pass


def run(script: str, timeout: float = 10.0) -> str:
    """Run an AppleScript snippet and return its stdout (stripped)."""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # Usually macOS waiting on an "allow Voice Agent to control …" prompt.
        raise AppleScriptError(f"timed out after {timeout:.0f}s (permission prompt waiting?)")
    if proc.returncode != 0:
        raise AppleScriptError(proc.stderr.strip())
    return proc.stdout.strip()


def quote(text: str) -> str:
    """Escape a Python string for use inside an AppleScript string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
