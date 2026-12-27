"""Fast rule layer: the fixed English/Hinglish command vocabulary, matched in ~0 ms.

Anything these rules don't confidently recognise is passed on to Laya, then the LLM.
"""

import re

from .timers import parse_duration

# Spelling variants Whisper produces for the same Hinglish word.
_VARIANTS = {
    r"\b(gana|ghana|gaanaa)\b": "gaana",
    r"\bkro\b": "karo",
    r"\b(kolo|kholo)\b": "kholo",
    r"\b(awaz|aawaz|aawaaz|avaaz)\b": "awaaz",
    r"\b(pichhla|pichla|pichle)\b": "pichla",
    r"\b(agle|agla)\b": "agla",
    r"\bghanachalio\b": "gaana chalao",
    r"\b(kholdo|khol dho|kol do)\b": "khol do",
    r"\bvala\b": "wala",
    r"\bban (kardo|kar do|karo)\b": "band kar do",
    r"\bband kardo\b": "band kar do",
    r"\bvali\b": "wali",
}

MUSIC_WORDS = r"(gaana|music|song|songs|it|this|everything)"
VOLUME_WORDS = r"\b(volume|awaaz|sound)\b"
OPEN_START = r"^(?:can you |please |hey )*(?:open|show|show me|launch|go to|start)(?: me)?(?: up)? (.+)$"
OPEN_END = r"^(.+?) (?:kholo|khol do|khol|dikhao|open karo|open kar do)$"


def normalise(text: str) -> str:
    t = re.sub(r"[^\w\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    for pattern, repl in _VARIANTS.items():
        t = re.sub(pattern, repl, t)
    return t


def _has(t: str, pattern: str) -> bool:
    return re.search(pattern, t) is not None


def _clean_query(q: str) -> str:
    q = re.sub(r"\b(any|a|some) (song|songs|track|music|gaana) (by|of|from)\b", " ", q)
    q = re.sub(r"\b(on spotify|please|some|the song|song|gaana|ka gaana|wala)\b", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def _match_folder(t: str) -> tuple[str, list[str]] | None:
    """"open downloads folder", "college wala folder kholo", "open codi in vs code"."""
    m = re.match(OPEN_START, t) or re.match(OPEN_END, t)
    if not m:
        return None
    rest = re.sub(r" please$", "", m.group(1))
    app = None
    # English puts the app after "in"; Hinglish puts "mein"/"me" after the app.
    in_app = re.match(r"^(.+?) (?:in|with|using) (vs ?code|visual studio code|code|terminal|finder)$", rest) \
        or re.match(r"^(.+?) (?:ko )?(vs ?code|visual studio code|code|terminal|finder) (?:mein|me|main|may|mai|men)$", rest)
    if in_app:
        rest, app = in_app.groups()
    if not app and not _has(rest, r"\b(folder|directory)\b"):
        return None
    name = re.sub(r"\b(folder|directory|wala|wali|ka|ko|the|my|mera|called|named)\b", " ", rest)
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        return None
    return "open_folder", [name, app] if app and app != "finder" else [name]


_EVERYDAY = (r"\b(timer|alarm|remind|reminder|yaad dila\w*|battery|charging|brightness|bright|dim|screen ?shot|lock|"
             r"dark mode|light mode|night mode|baje|date|tareekh|file|pdf|resume|cv|minutes?|ghante)\b")
_UP = r"\b(up|badhao|badha|zyada|increase|more|higher|brighter|raise)\b"
_DOWN = r"\b(down|kam|decrease|less|lower|dim|dimmer|reduce|ghatao)\b"
_OFF = r"\b(off|band|hatao|hata do|disable|cancel|stop|delete|remove)\b"
_DOC = r"\b(file|pdf|document|doc|resume|cv|ppt|presentation|excel|spreadsheet)\b"


def is_everyday_topic(text: str) -> bool:
    return _has(normalise(text), _EVERYDAY)


def _match_timer(t: str, raw: str) -> tuple[str, list[str]] | None:
    if not _has(t, r"\b(timer|alarm|remind|reminder|countdown|yaad dila\w*|wake me|(tell|ping) me (when|in|after))\b"):
        return None
    seconds, rest = parse_duration(raw)
    if seconds:
        rest = re.sub(r"[^\w\s]", " ", rest)
        # What's left after the scaffolding is what to be reminded of.
        rest = re.sub(r"\b(please|can you|hey|jarvis|set|start|put|lagao|laga do|laga|chalao|karo|kar do|timer|alarm|reminder|"
                      r"remind me|wake me up|wake me|countdown|yaad dila\w*|mujhe|baad|mein|me|ka|ki|ke|do|dena|after|and|i|need|want|liye|tell me when|ping me|are over|is over|up)\b", " ", rest)
        label = re.sub(r"\s+", " ", rest).strip()
        label = re.sub(r"^((in|for|to|a|an|the|of|that)\b\s*)+|(\s*\b(in|for|to|a|an|of))+$", "", label).strip()
        return "set_timer", [str(seconds), label] if label else [str(seconds)]
    if _has(t, _OFF):
        return "cancel_timer", []
    if _has(t, r"\b(how much|how long|left|kitna|kitni|bacha|baaki|status)\b"):
        return "timer_status", []
    return "unsupported", []        # "set an alarm for 7 am": no clock alarms yet


def _match_everyday(t: str, raw: str) -> tuple[str, list[str]] | None:
    """Timers, files and Mac controls. Timers go first: "timer band karo" isn't closing an app."""
    hit = _match_timer(t, raw)
    if hit:
        return hit
    if _has(t, r"^(play|put on)\b|\b(bajao|sunao)$") or _has(t, VOLUME_WORDS):
        return None                 # "play lock the door" is a song

    said = re.sub(r"\b(please|can you|hey|jarvis|abhi|right now|now|zara)\b", " ", t)
    said = re.sub(r"\s+", " ", said).strip()

    if _has(said, r"^(what time is it|what s the time|what is the time|tell me the time|current time|time batao|"
                  r"(time )?kitne baje( hain| hai| hua hai)?|time (kya|kitna) (hua|ho raha|ho gaya)( hai)?)$"):
        return "tell_time", []
    if _has(said, r"^(what s|what is|tell me) (the |today s )?(date|day)( today| is it)?$|^(what day is it|what day is today)( today)?$"
                  r"|^aaj (ka |ki |kya |kaunsa |kaunsi |kaun sa )*(date|tareekh|din)( kya| kaunsa)?( hai)?$"):
        return "tell_date", []
    if _has(said, r"\bbattery\b"):
        return "battery", []
    if _has(said, r"\bscreen ?shots?\b"):
        return "screenshot", []
    if _has(said, r"^lock( the| my)?( screen| mac| laptop| computer)?$|^(screen|mac|laptop|computer) (ko )?lock( karo| kar do)?$"):
        return "lock_screen", []

    if _has(said, r"\b(dark|night) mode\b"):
        return "appearance", ["light" if _has(said, _OFF) else "dark"]
    if _has(said, r"\blight mode\b"):
        return "appearance", ["dark" if _has(said, _OFF) else "light"]
    if _has(said, r"\bbrightness\b|\bscreen\b.*\b(dim|dimmer|bright|brighter|too dark)\b|\b(dim|brighten)\b.*\bscreen\b"):
        number = re.search(r"\b(\d{1,3})\b", said)
        if number:
            return "brightness", [number.group(1)]
        if _has(said, r"\b(full|max|maximum)\b"):
            return "brightness", ["100"]
        if _has(said, r"\btoo (dim|dark)\b"):
            return "brightness", ["up"]
        if _has(said, _DOWN + r"|\btoo bright\b"):
            return "brightness", ["down"]
        if _has(said, _UP + r"|\bbright(en)?\b"):
            return "brightness", ["up"]

    m = re.match(r"^(?:find|search for|search|locate|where is|where s|where did i (?:save|put|keep)|dhundo) (.+)$", said) \
        or re.match(r"^(.+?) (?:dhundo|dhoondo|dhundho|khojo|kahan hai|kaha hai|find karo|search karo)$", said)
    if m and not _has(said, r"\b(spotify|song|gaana)\b"):
        name = _document_name(m.group(1))
        return ("find_file", [name]) if name else None
    if _has(said, r"^(close|quit|exit)\b|\bband\b") and _has(said, _DOC):
        return "unsupported", []    # "close my resume" isn't "resume the music"
    m = re.match(OPEN_START, said) or re.match(OPEN_END, said)
    if m and _has(m.group(1), _DOC):
        name = _document_name(m.group(1))
        return ("open_file", [name]) if name else None
    return None


def _document_name(said: str) -> str:
    """Drop "my ... file", but keep "resume" and "pdf", which help find it."""
    name = re.sub(r"\b(my|the|mera|mira|meri|mere|file|document|doc|wala|wali|ka|ko|called|named|for me|me)\b", " ", said)
    return re.sub(r"\s+", " ", name).strip()


def match(text: str) -> tuple[str, list[str]] | None:
    t = normalise(text)
    if not t:
        return None

    # --- folders first: a folder's name may contain "next", "save", "music", a number... ---
    hit = _match_folder(t)
    if hit:
        return hit
    if _has(t, r"\b(folder|directory)\b") and _has(t, r"\b(close|quit|exit|band|delete|remove|hatao)\b"):
        return "unsupported", []   # never let this reach quit_app and close the wrong thing

    hit = _match_everyday(t, text)
    if hit:
        return hit

    # --- volume ---
    num = re.search(r"\b(\d{1,3})\b", t)
    if num and _has(t, VOLUME_WORDS):
        return "set_volume", [num.group(1)]
    if _has(t, VOLUME_WORDS) and _has(t, r"\b(full|max|maximum)\b"):
        return "set_volume", ["100"]
    if _has(t, r"\b(mute|chup)\b"):
        return "set_volume", ["0"]
    if _has(t, r"\blouder\b") or (_has(t, VOLUME_WORDS) and _has(t, r"\b(up|badhao|badha|tez|zyada|increase|high|higher)\b")):
        return "volume_up", []
    if _has(t, r"\bquieter\b") or (_has(t, VOLUME_WORDS) and _has(t, r"\b(down|kam|dheere|dheema|lower|decrease|low)\b")):
        return "volume_down", []
    # "thoda dheere bajao" = play it softer (but "dheere dheere" is a song title)
    if _has(t, r"\b(dheere|dheema)\b") and not _has(t, r"dheere dheere"):
        return "volume_down", []

    # --- explicit "play ..." first, so song titles containing stop/skip/next aren't hijacked ---
    m = re.match(r"^(?:can you |please )?(?:play|put on) (.+)$", t)
    if m:
        rest = m.group(1)
        if _has(rest, r"^(the )?(pichla|previous|last) (song|track|gaana)\b"):
            return "previous_track", []
        if _has(rest, r"^(the )?(agla|next) (song|track|gaana|one)\b"):
            return "next_track", []
        if rest in ("music", "the music", "some music", "something", "it", "gaana", "songs"):
            return "resume", []
        if _clean_query(rest):
            return "play_song", [_clean_query(rest)]

    # --- track navigation ---
    if _has(t, r"\b(pichla|previous|last song|go back)\b"):
        return "previous_track", []
    if _has(t, r"\b(agla|next|skip)\b"):
        return "next_track", []

    # --- info ---
    if _has(t, r"\b(kaunsa|kiska|which song|what song|who sings|what s playing|whats playing)\b"):
        return "now_playing", []
    if _has(t, r"\b(save|yaad)\b"):
        return "remember_current_track", []

    # --- pause / resume ---
    if _has(t, r"\b(pause|stop|rok|roko|rok do)\b"):
        return "pause", []
    if _has(t, rf"^{MUSIC_WORDS}( \w+)? band\b") or t in ("band karo", "band kar do"):
        return "pause", []
    if _has(t, r"\b(resume|unpause|continue|phir se|wapas)\b") or _has(t, r"\bchalu\b"):
        return "resume", []

    # --- apps ---
    m = re.match(r"^(open|launch|start) (.+)$", t)
    if m:
        return "open_app", [m.group(2)]
    m = re.match(r"^(.+?) (kholo|khol do|khol)$", t)
    if m:
        return "open_app", [m.group(1)]
    m = re.match(r"^(close|quit|exit) (.+)$", t)
    if m:
        return "quit_app", [m.group(2)]
    m = re.match(r"^(.+?) band (karo|kar do|kardo)$", t)
    if m:
        return "quit_app", [m.group(1)]

    # --- "<song> bajao" ---
    m = re.match(r"^(.+?) (bajao|chalao|laga do|lagao|sunao)$", t)
    if m and _clean_query(m.group(1)):
        return "play_song", [_clean_query(m.group(1))]

    return None


_COMMAND_START = r"^(?:hey |ok |please |can you |jarvis )*(play|put on|open|launch|start|close|quit|set|pause|stop|show|turn|remind|find|take|lock)\b"


def starts_like_command(text: str) -> bool:
    return _has(normalise(text), _COMMAND_START)


def says_close(text: str) -> bool:
    return _has(normalise(text), r"\b(close|quit|exit|band|shut)\b")


def split_steps(text: str) -> list[str] | None:
    """Split "open spotify and play kesariya" / "spotify kholo aur kesariya bajao" into steps.

    Only after an open/close step, and only if every part is a command by itself, so song
    titles with "and" in them stay whole.
    """
    parts = [p for p in re.split(r"\s*,?\s*\b(?:and then|and|then|aur phir|aur|phir)\b\s*", text.strip(), flags=re.I) if p]
    if len(parts) < 2:
        return None
    hits = [match(p) for p in parts]
    if any(h is None or h[0] == "unsupported" for h in hits):
        return None
    return parts if hits[0][0] in ("open_app", "quit_app", "open_folder") else None


def extract_args(action: str, text: str) -> list[str]:
    """Best-effort arguments for an action chosen by a model rather than by the rules."""
    t = normalise(text)
    if action == "set_volume":
        num = re.search(r"\b(\d{1,3})\b", t)
        return [num.group(1)] if num else []
    if action in ("open_app", "quit_app"):
        t = re.sub(r"\b(open|launch|start|close|quit|exit|kholo|khol do|band karo|band kar do|the|app|please)\b", " ", t)
        return [t.strip()] if t.strip() else []
    if action == "open_folder":
        t = re.sub(r"\b(open|show|me|go to|launch|kholo|khol do|dikhao|folder|directory|wala|the|my|mera|please)\b", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return [t] if t else []
    if action == "play_song":
        t = re.sub(r"\b(play|put on|can you|bajao|chalao|laga do|lagao|sunao)\b", " ", t)
        q = _clean_query(t)
        return [q] if q else []
    return []
