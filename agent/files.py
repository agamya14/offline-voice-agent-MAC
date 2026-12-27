"""Find and open documents by spoken name, using Spotlight's index on this Mac."""

import re
import subprocess
from pathlib import Path

HOME = Path.home()
# Only things you read or look at. Never apps, scripts or installers.
DOCUMENTS = {".pdf", ".doc", ".docx", ".pages", ".txt", ".md", ".rtf", ".xls", ".xlsx", ".csv", ".numbers", ".ppt",
             ".pptx", ".key", ".png", ".jpg", ".jpeg", ".heic", ".gif", ".mp4", ".mov", ".mp3", ".wav", ".m4a"}
SKIP = {"Library", "node_modules", ".venv", "venv", "site-packages"}
_TYPES = {"pdf": {".pdf"}, "ppt": {".ppt", ".pptx", ".key"}, "presentation": {".ppt", ".pptx", ".key"},
          "excel": {".xls", ".xlsx", ".csv", ".numbers"}, "photo": {".png", ".jpg", ".jpeg", ".heic"},
          "word": {".doc", ".docx", ".pages"}}


def find(query: str) -> list[Path]:
    """Documents whose name contains every spoken word, newest first."""
    words = re.findall(r"\w+", query.lower())
    types = set().union(*(_TYPES[w] for w in words if w in _TYPES)) or DOCUMENTS
    words = [w for w in words if w not in _TYPES] or words
    if not words:
        return []
    condition = " && ".join(f'kMDItemFSName == "*{w}*"cd' for w in words)
    out = subprocess.run(["mdfind", "-onlyin", str(HOME), condition], capture_output=True, text=True, timeout=10).stdout
    paths = []
    for p in map(Path, out.splitlines()):
        parts = p.relative_to(HOME).parts if p.is_relative_to(HOME) else ()
        if p.suffix.lower() in types and not any(x in SKIP or x.startswith(".") for x in parts) and p.is_file():
            paths.append(p)
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def _use(query: str, verb: str, *flags: str) -> str:
    paths = find(query)
    if not paths:
        return f"Couldn't find a document called '{query}'."
    subprocess.run(["open", *flags, str(paths[0])], check=True)
    more = f" (newest of {len(paths)})" if len(paths) > 1 else ""
    return f"{verb} {paths[0].name}{more}"


def open_file(name: str) -> str:
    return _use(name, "Opened")


def find_file(name: str) -> str:
    """Show the file in Finder without opening it."""
    return _use(name, "Found", "-R")
