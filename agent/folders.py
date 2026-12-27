"""Find the user's folders by spoken name.

Only folder names are read, never file contents, and nothing is ever modified.
The list is built by scanning the home folder a few levels deep and kept in memory.
"""

import os
import time
from pathlib import Path

from rapidfuzz import fuzz, utils

HOME = Path.home()
MAX_DEPTH = 3               # ~/Desktop/project/subfolder
MAX_FOLDERS = 5000
REFRESH_S = 600             # rescan at most this often, unless a name isn't found

# Always known, even if macOS hasn't let us look inside them.
STANDARD = [HOME] + [HOME / n for n in ("Desktop", "Documents", "Downloads", "Movies", "Music", "Pictures")]
ALIASES = {"home": HOME, "download": HOME / "Downloads", "document": HOME / "Documents",
           "photos": HOME / "Pictures", "videos": HOME / "Movies"}

SKIP = {"Library", "Public", "Applications", "node_modules", "venv", "env", "__pycache__", "build", "dist",
        "site-packages"}
# Folders macOS shows as a single file, not as something to browse.
PACKAGES = (".app", ".photoslibrary", ".musiclibrary", ".tvlibrary", ".xcodeproj", ".bundle", ".framework")

_cache: list[Path] = []
_scanned_at = 0.0


def _scan() -> list[Path]:
    found = list(STANDARD)
    seen = set(found)
    level = [HOME]
    for _ in range(MAX_DEPTH):
        deeper = []
        for parent in level:
            try:
                entries = sorted(os.scandir(parent), key=lambda e: e.name.lower())
            except OSError:         # no permission, or it vanished
                continue
            for e in entries:
                if e.name.startswith(".") or e.name in SKIP or e.name.endswith(PACKAGES):
                    continue
                if not e.is_dir(follow_symlinks=False):
                    continue
                path = Path(e.path)
                deeper.append(path)
                if path not in seen:
                    seen.add(path)
                    found.append(path)
                if len(found) >= MAX_FOLDERS:
                    return found
        level = deeper
    return found


def all_folders(refresh: bool = False) -> list[Path]:
    global _cache, _scanned_at
    if refresh or not _cache or time.time() - _scanned_at > REFRESH_S:
        _cache, _scanned_at = _scan(), time.time()
    return _cache


def _score(query: str, name: str) -> float:
    """100 = same name, 90 = every spoken word is in the name, else spelling similarity (max 89)."""
    q, n = utils.default_process(query), utils.default_process(name)
    if not q or not n:
        return 0
    if q.replace(" ", "") == n.replace(" ", ""):
        return 100
    if set(q.split()) <= set(n.split()):
        return 90
    return min(89, fuzz.ratio(q, n))


def find(query: str, min_score: float = 75) -> tuple[Path, float] | None:
    """Best (folder, score) for a spoken name. Ties go to the folder closest to home."""
    alias = ALIASES.get(query.lower().strip())
    if alias:
        return alias, 100

    def best(paths):
        scored = [(_score(query, p.name), -len(p.parts), p) for p in paths]
        return max(scored, key=lambda s: s[:2], default=(0, 0, None))

    score, _, path = best(all_folders())
    if score < 90 and time.time() - _scanned_at > 5:
        score, _, path = best(all_folders(refresh=True))   # maybe it was just created
    return (path, score) if path and score >= min_score else None


def cached_names(n: int) -> list[str]:
    """Names closest to home, for Whisper's hint prompt. Never scans, so it can't block."""
    names = [p.name for p in sorted(_cache, key=lambda p: len(p.parts)) if p not in STANDARD]  # Whisper knows "Downloads"
    return list(dict.fromkeys(names))[:n]


def describe(path: Path) -> str:
    """'codi (in Desktop)' for a nested folder, plain name for a top-level one."""
    if path == HOME:
        return "your home folder"
    return path.name if path.parent == HOME else f"{path.name} (in {path.parent.name})"
