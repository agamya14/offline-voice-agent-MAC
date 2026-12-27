"""Stage 2: speech-to-text with Whisper running locally on Apple Silicon (MLX).

whisper-small won the benchmark (bench/bench_stt.py): ~300 ms per command on an M2,
as accurate as large-v3-turbo at a quarter of the latency. Hinglish works by forcing
language="en" (so output stays in Roman script) and giving Whisper a hint prompt of
command words and the song/app names it's likely to hear.
"""

import re
import wave

import mlx_whisper
import numpy as np
from mlx_whisper.tokenizer import get_tokenizer

from . import folders, song_index

SAMPLE_RATE = 16_000
DEFAULT_MODEL = "mlx-community/whisper-small-mlx"

COMMAND_WORDS = (
    "Play, pause, next song, volume up. Gaana chalao, gaana band karo, agla gaana, "
    "pichla gaana, awaaz badhao, volume kam karo, Spotify kholo, bajao. Open work in VS Code, Desktop folder kholo. "
    "5 minute ka timer lagao, kitne baje hain, brightness kam karo, mera resume kholo."
)
# Whisper keeps only the last 223 prompt tokens and silently drops the start, so the hint is
# built to fit, least important first: what overflows is rarely played songs, never commands.
MAX_PROMPT_TOKENS = 215
MAX_PROMPT_SONGS = 20
MAX_PROMPT_ARTISTS = 5
MAX_PROMPT_FOLDERS = 10


def _tokens(text: str) -> int:
    return len(get_tokenizer(multilingual=True).encode(text))


def build_prompt() -> str:
    folder_names = folders.cached_names(MAX_PROMPT_FOLDERS)
    plays: dict[str, int] = {}
    for s in song_index.load():
        plays[s["artist"]] = plays.get(s["artist"], 0) + s.get("plays", 1)
    artists = sorted(plays, key=plays.get, reverse=True)[:MAX_PROMPT_ARTISTS]

    tail = COMMAND_WORDS
    if artists:  # so "kuch <artist> bajao" is heard right
        tail = f"Artists: {', '.join(artists)}. {tail}"
    if folder_names:
        tail = f"Folders: {', '.join(folder_names)}. {tail}"

    names: list[str] = []
    for s in song_index.most_played(MAX_PROMPT_SONGS):
        candidate = names + [song_index.clean_name(s["name"])]
        if _tokens(f"Songs: {', '.join(candidate)}. {tail}") > MAX_PROMPT_TOKENS:
            break
        names = candidate
    return f"Songs: {', '.join(names)}. {tail}" if names else tail


def load_wav(path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV into float32 samples (no ffmpeg needed)."""
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1, "need 16 kHz mono"
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


# Phrases Whisper is known to produce from noise or silence; never real commands.
HALLUCINATIONS = {
    "hi", "hello", "you", "bye", "okay", "thank you", "thanks", "thank you very much",
    "thanks for watching", "thank you for watching", "please subscribe",
}


def transcribe_command(audio: np.ndarray) -> str:
    """Transcribe a spoken command (English or Hinglish) into Roman-script text ("" if nothing real)."""
    text = transcribe(audio, language="en", prompt=build_prompt())
    if re.sub(r"[^\w\s]", "", text.lower()).strip() in HALLUCINATIONS:
        return ""
    return text


def transcribe(audio: np.ndarray, model: str = DEFAULT_MODEL, language: str | None = None,
               prompt: str | None = None) -> str:
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model,
        language=language,
        initial_prompt=prompt,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return result["text"].strip()
