"""Local, offline index of songs the agent knows how to play directly.

Spotify can reliably play a track by its URI (spotify:track:...) via AppleScript,
but it can no longer play from a free-text search. So we remember every track we
see (name, artist, URI, how often it played) and fuzzy-match spoken requests against
that list. The app adds tracks automatically as you listen.
"""

import json
import random
import re
import time
from pathlib import Path

from rapidfuzz import fuzz, utils

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "song_index.json"

# Below this score (0-100) a match is treated as "not found".
MIN_SCORE = 70
# An artist-only request ("play some arijit") needs a strong artist match and a weak title match.
ARTIST_SCORE = 85
# Whole-title spelling similarity needed for the misheard-title fallback.
CHAR_SCORE = 85

# Words people wrap around an artist/song request that aren't part of the name.
_FILLER = r"\b(kuch|koi|some|songs?|gaane|gaana|ke|ka|ki|by|from|music|tracks?)\b"


def load() -> list[dict]:
    if not INDEX_PATH.exists():
        return []
    return json.loads(INDEX_PATH.read_text())


def save(songs: list[dict]) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(songs, indent=2, ensure_ascii=False))


def add(name: str, artist: str, uri: str) -> bool:
    """Record one play of a track. Returns True if the track was new to the index."""
    songs = load()
    now = int(time.time())
    for s in songs:
        if s["uri"] == uri:
            s["plays"] = s.get("plays", 1) + 1
            s["last_played"] = now
            save(songs)
            return False
    songs.append({"name": name, "artist": artist, "uri": uri, "plays": 1, "last_played": now})
    save(songs)
    return True


def clean_name(name: str) -> str:
    """Drop version noise: 'Song - 2022 Remaster' -> 'Song', 'Song (feat. X)' -> 'Song'."""
    name = re.sub(r"\s*[\(\[].*?[\)\]]", "", name)
    return name.split(" - ")[0]


def _score(a: str, b: str) -> float:
    return fuzz.token_set_ratio(a, b, processor=utils.default_process)


def find(query: str) -> tuple[dict, float, str] | None:
    """Best match for a spoken request: (song, score, kind) where kind is "song" or "artist".

    For an artist-only request a random song by that artist is returned.
    """
    songs = load()
    if not songs:
        return None

    # Exact-ish title (optionally with artist): "kesariya", "kesariya by arijit".
    title_scores = [_score(query, clean_name(s["name"])) for s in songs]
    full_scores = [_score(query, f"{clean_name(s['name'])} {s['artist']}") for s in songs]

    # Artist-only: "arijit", "kuch arijit ke gaane".
    bare = re.sub(r"\s+", " ", re.sub(_FILLER, " ", query.lower())).strip()
    artists = {s["artist"] for s in songs}
    artist_scores = {a: _score(bare, a) for a in artists} if bare else {}
    best_artist = max(artist_scores, key=artist_scores.get, default=None)

    if best_artist and artist_scores[best_artist] >= ARTIST_SCORE and max(title_scores) < MIN_SCORE:
        pool = [s for s in songs if s["artist"] == best_artist]
        return random.choice(pool), artist_scores[best_artist], "artist"

    i = max(range(len(songs)), key=lambda k: full_scores[k])
    if full_scores[i] >= MIN_SCORE:
        return songs[i], full_scores[i], "song"

    # Character-level fallback for misheard words: "thumb hi ho" ~ "tum hi ho".
    char_scores = [fuzz.ratio(query, clean_name(s["name"]), processor=utils.default_process) for s in songs]
    j = max(range(len(songs)), key=lambda k: char_scores[k])
    if char_scores[j] >= CHAR_SCORE:
        return songs[j], char_scores[j], "song"
    return None


def most_played(n: int) -> list[dict]:
    """The n songs you listen to most (ties broken by recency), for the Whisper hint prompt."""
    songs = load()
    songs.sort(key=lambda s: (s.get("plays", 1), s.get("last_played", 0)), reverse=True)
    return songs[:n]
