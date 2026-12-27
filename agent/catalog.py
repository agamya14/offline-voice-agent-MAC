"""A small offline list of popular songs with their Spotify IDs (data/catalog.tsv.gz).

It lets the agent play songs you haven't played before, and recognise names Whisper
misspells: "goomer" is Ghoomar, "mallahari" is Malhari. Without the file, unknown songs
simply open Spotify's search page.
"""

import gzip
import random
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.tsv.gz"
MIN_SCORE = 80              # how alike two names must sound, 0-100
_FILLER = r"\b(kuch|koi|some|any|songs?|gaane|gaana|music|tracks?|ke|ka|ki|the song)\b"


def sound_key(text: str) -> str:
    """Spell names roughly by sound, so Hindi names match however Whisper writes them."""
    t = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-z0-9]", "", t)
    for a, b in (("ph", "f"), ("ck", "k"), ("q", "k"), ("w", "v"), ("z", "j"), ("oo", "u"), ("ee", "i"), ("y", "i"),
                 ("sh", "S"), ("ch", "C")):
        t = t.replace(a, b)
    t = re.sub(r"(?<!^)h", "", t)       # gh, kh, bh, dh: usually lost in English spelling
    return re.sub(r"(.)\1+", r"\1", t)


def _alike(a: str, b: str) -> float:
    """How alike two sound keys are. Consonants get extra weight: people and Whisper blur vowels."""
    bones = [re.sub(r"(?<!^)[aeiou]", "", k) for k in (a, b)]
    return 0.7 * fuzz.ratio(a, b) + 0.3 * fuzz.ratio(*bones)


@lru_cache(maxsize=1)
def _load() -> tuple[list[tuple], list[str], dict[str, list[int]]]:
    """(songs as (id, title, artists, popularity), title keys, artist key -> song numbers), most popular first."""
    if not PATH.exists():
        return [], [], {}
    songs, artists = [], {}
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            track, title, names, popularity = line.rstrip("\n").split("\t")
            songs.append((track, title, names, int(popularity)))
            for name in names.split("; "):
                artists.setdefault(sound_key(name), []).append(i)
                artists.setdefault("=" + name.lower(), []).append(i)
    return songs, [sound_key(s[1]) for s in songs], artists


def _artist(said: str, artists: dict, cutoff: int = 85) -> list[int]:
    key = sound_key(said)
    exact = artists.get("=" + said)     # spelled exactly like the name
    if exact:
        return exact
    if len(artists.get(key, [])) >= 5:  # only sounds like it: must be someone well known
        return artists[key]
    # "arijit" for Arijit Singh: needs a reasonably long name to avoid nonsense.
    partial = [k for k in artists if len(key) >= 5 and k.startswith(key)]
    if partial:
        return max((artists[k] for k in partial), key=len)
    if len(key) < 7:
        return []           # short words sound like too many artists
    hit = process.extractOne(key, artists.keys(), scorer=fuzz.ratio, score_cutoff=cutoff)
    return artists[hit[0]] if hit else []


def find(query: str) -> tuple[dict, str] | None:
    """(song, "song" or "artist") for a spoken request, or None if nothing sounds close enough."""
    songs, keys, artists = _load()
    # "arijit singh ka kesariya" is "kesariya by arijit singh"
    query = re.sub(r"^(.+?) k[aie] (.+)$", lambda m: f"{m[2]} by {m[1]}" if _artist(m[1], artists) else m[0], query.lower())
    said = re.sub(r"\s+", " ", re.sub(_FILLER, " ", query)).strip()
    if not songs or not said:
        return None

    def result(i: int, kind: str):
        track, title, names, _ = songs[i]
        song = {"uri": f"spotify:track:{track}", "name": title, "artist": names.split("; ")[0]}
        if kind == "song":      # other versions of the same title, in case this ID has been retired
            song["others"] = [f"spotify:track:{songs[j][0]}" for j, k in enumerate(keys) if k == keys[i] and j != i][:2]
        return song, kind

    # "<title> by <artist>": only look among that artist's songs.
    title, _, by = said.rpartition(" by ")
    if title and (theirs := _artist(by, artists)):
        hit = process.extractOne(sound_key(title), {i: keys[i] for i in theirs}, scorer=fuzz.WRatio, score_cutoff=70)
        if hit:
            return result(hit[2], "song")
    wanted = re.sub(r"^(a|the|by) ", "", title or said)     # "Play a Guma" was "Play Ghoomar"
    key = sound_key(wanted)

    theirs = _artist(wanted, artists, cutoff=90)
    if key in keys and not (len(theirs) >= 5 and "=" + wanted in artists and songs[keys.index(key)][1].lower() != wanted):         # most popular first; "Perfect" is a song even if an artist has that name
        i = keys.index(key)
        if len(theirs) < 3 or songs[i][3] >= songs[theirs[0]][3]:
            return result(i, "song")
    if theirs:
        # Their own songs rather than guest appearances, unless there are only a few.
        own = [i for i in theirs if sound_key(songs[i][2].split("; ")[0]).startswith(key)]
        return result(random.choice((own if len(own) >= 5 else theirs)[:10]), "artist")

    best, best_score = None, 0.0
    for _, _, i in process.extract(key, keys, scorer=fuzz.ratio, score_cutoff=65, limit=300):
        score = _alike(key, keys[i])
        # People mishear the middle of a name, rarely its first sound. Popularity settles near ties.
        score += songs[i][3] / 15 - (15 if keys[i][:1] != key[:1] else 0)
        if score > best_score:
            best, best_score = i, score
    return result(best, "song") if best is not None and best_score >= MIN_SCORE else None
