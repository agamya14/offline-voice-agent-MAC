"""Generate synthetic English + Hinglish training commands for fine-tuning Laya.

    .venv/bin/python -m training.make_data

Songs, artists and apps here are deliberately different from the ones in the test sets
(bench/intents*.json), and any generated sentence that matches a test sentence is dropped.
"""

import json
import random
import re
from pathlib import Path

from agent.decide import LAYA_CRITERIA
from agent.rules import normalise

OUT = Path(__file__).parent / "data" / "train.jsonl"
BENCH = Path(__file__).resolve().parent.parent / "bench"
PER_ACTION = 50

SONGS = ["Channa Mereya", "Shape of You", "Perfect", "Believer", "Kun Faya Kun", "Ilahi", "Agar Tum Saath Ho",
         "Senorita", "Levitating", "Heeriye", "Pasoori", "Chaleya", "Malang", "Zaalima", "Bohemian Rhapsody",
         "Hotel California", "Shayad", "Satranga", "Photograph", "Kabira", "Gerua", "Hawayein", "Bekhayali"]
ARTISTS = ["Atif Aslam", "Shreya Ghoshal", "Ed Sheeran", "Taylor Swift", "AP Dhillon", "Diljit Dosanjh",
           "Imagine Dragons", "Pritam", "KK", "Badshah", "Sonu Nigam", "Dua Lipa", "Jubin Nautiyal"]
APPS = ["Mail", "Calendar", "Slack", "Zoom", "Finder", "Photos", "Messages", "Terminal", "Xcode",
        "Discord", "Telegram", "Notion", "Music", "Preview", "Pages", "Excel"]

TEMPLATES = {
    "play_song": ["play {song}", "play {song} by {artist}", "{song} bajao", "{song} chalao", "{song} laga do",
                  "{artist} ka {song} bajao", "{artist} ke gaane bajao", "put on {song}", "i want to listen to {song}",
                  "can you play {song}", "{song} sunao", "mujhe {song} sunna hai", "play some {artist}",
                  "kuch {artist} bajao", "{artist} ka gaana lagao", "play the song {song}"],
    "resume": ["resume", "resume playback", "continue the music", "gaana wapas chalao", "music phir se shuru karo",
               "play again", "unpause the song", "gaana chalu karo", "start the music again", "keep playing",
               "music resume karo", "wapas bajao"],
    "pause": ["pause", "pause the song", "stop the music", "gaana roko", "music band karo", "gaana band kar do",
              "rok do", "hold the music", "stop playing", "gaane ko roko", "pause karo", "music ruko"],
    "next_track": ["next", "next song", "skip this song", "agla gaana", "agla wala chalao", "aage wala gaana",
                   "skip karo", "change the song", "play the next one", "next track please", "ye gaana skip karo",
                   "dusra gaana lagao"],
    "previous_track": ["previous song", "go back one song", "pichla gaana", "pichla wala chalao", "last song again",
                       "back to the previous track", "peeche wala gaana", "previous track please",
                       "pehle wala gaana chalao", "wo pichla gaana wapas lagao"],
    "set_volume": ["set volume to {n}", "volume {n}", "volume {n} kar do", "awaaz {n} pe karo",
                   "make the volume {n} percent", "volume ko {n} par set karo", "volume at {n}"],
    "volume_up": ["volume up", "louder", "increase the volume", "awaaz badhao", "volume badha do", "thoda tez karo",
                  "awaaz zyada karo", "turn it up", "louder please", "volume high karo", "awaaz thodi aur"],
    "volume_down": ["volume down", "quieter please", "lower the volume", "awaaz kam karo", "volume ghatao",
                    "thoda dheere karo", "turn it down", "volume thoda kam", "awaaz dheemi karo",
                    "too loud reduce it", "volume low karo"],
    "now_playing": ["what song is this", "which song is playing", "ye kaunsa gaana hai", "gaane ka naam kya hai",
                    "who is the singer", "what is playing now", "is gaane ka naam batao", "kaun ga raha hai",
                    "song ka naam", "tell me the song name"],
    "remember_current_track": ["save this song", "remember this song", "ye gaana save karo", "add this to my list",
                               "is gaane ko yaad rakho", "bookmark this track", "save karo ye gaana",
                               "ye gaana yaad rakhna"],
    "open_app": ["open {app}", "launch {app}", "{app} kholo", "{app} khol do", "start {app}", "{app} open karo",
                 "{app} chalu karo", "please open {app}", "{app} ko kholo"],
    "quit_app": ["close {app}", "quit {app}", "{app} band karo", "{app} band kar do", "exit {app}",
                 "{app} ko band karo", "shut down {app}", "{app} close karo"],
}

# Spellings Whisper produces for the same Hinglish words.
NOISE = [("gaana", "gana"), ("karo", "kro"), ("kholo", "kolo"), ("awaaz", "awaz"), ("chalao", "chalaao"),
         ("bajao", "bajaao"), ("pichla", "pichhla")]
FILLERS = ["", "", "", "please ", "yaar ", "bhai ", "hey "]


def render(template: str, rng: random.Random) -> str:
    text = template.format(song=rng.choice(SONGS), artist=rng.choice(ARTISTS), app=rng.choice(APPS),
                           n=rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90]))
    for a, b in NOISE:
        if rng.random() < 0.25:
            text = re.sub(rf"\b{a}\b", b, text)
    text = rng.choice(FILLERS) + text
    if rng.random() < 0.5:
        text = text.capitalize() + rng.choice(["", ".", "?"])
    return text


def main():
    rng = random.Random(7)
    test_texts = {normalise(c["text"]) for f in ("intents.json", "intents_holdout.json")
                  for c in json.loads((BENCH / f).read_text())}
    question = {"action": {"type": "choice",
                           "instructions": "Which action does the user want the computer to do?",
                           "criteria": LAYA_CRITERIA}}
    rows, seen, dropped = [], set(), 0
    for action, templates in TEMPLATES.items():
        made = 0
        for _ in range(PER_ACTION * 20):
            if made >= PER_ACTION:
                break
            text = render(rng.choice(templates), rng)
            key = normalise(text)
            if key in test_texts:
                dropped += 1
                continue
            if key in seen:
                continue
            seen.add(key)
            rows.append({"state": text, "questions": question, "expected": {"action": action}})
            made += 1
    rng.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {OUT} (dropped {dropped} that matched test sentences)")


if __name__ == "__main__":
    main()
