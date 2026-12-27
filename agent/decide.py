"""Stage 3: the decision model. Text in, (action, args) out.

Three tiers, cheapest first (see README for the benchmark that led here):
  1. rules  - fixed English/Hinglish command vocabulary, ~0 ms
  2. Laya   - multilingual checkpoint on MLX, ~50 ms, for other phrasings
  3. Qwen3  - small LLM on MLX, ~1 s, only when Laya isn't confident
"""

import json
import re
import time
from dataclasses import dataclass, field

from . import rules
from .actions import ACTIONS

LAYA_CHECKPOINT = "multilingual"
LAYA_MIN_CONFIDENCE = 0.6
MAX_COMMAND_WORDS = 12      # longer speech is a lecture or a conversation, unless it starts like a command
UNLOAD_AFTER_S = 120        # Laya and Qwen are rarely needed and take ~1.7 GB, so they don't stay loaded

_models_used_at = 0.0


@dataclass
class Decision:
    action: str | None
    args: list[str] = field(default_factory=list)
    source: str = ""          # "rules" | "laya" | "llm" | "none"
    confidence: float = 1.0


def decide(text: str, use_llm: bool = True) -> Decision:
    words = rules.normalise(text).split()
    if len(words) > MAX_COMMAND_WORDS and not rules.starts_like_command(text):
        return Decision(None, [], "ignored")
    hit = rules.match(text)
    if hit and hit[0] == "unsupported":
        return Decision(None, [], "rules")
    if hit:
        return Decision(hit[0], hit[1], "rules")
    if len(words) < 2:
        return Decision(None, [], "none")   # one unknown word: a mishearing, not worth loading models for

    # Laya gets worse with many options, so it only knows music, apps and folders.
    action, conf = (None, 0.0) if rules.is_everyday_topic(text) else decide_laya(text)
    if action == "quit_app" and not rules.says_close(text):
        conf = 0.0                          # never close an app on a guess
    if conf >= LAYA_MIN_CONFIDENCE:
        args = rules.extract_args(action, text)
        # Laya can't extract arguments; if the action needs one and we found none, escalate.
        if action not in ARG_SPEC or args:
            return Decision(action, args, "laya", conf)

    if use_llm:
        res = decide_llm(text)
        if res and not (res[0] == "quit_app" and not rules.says_close(text)):
            return Decision(res[0], res[1], "llm")
    return Decision(None, [], "none", conf)


def decide_all(text: str) -> list[Decision]:
    """Like decide(), but "open spotify and play kesariya" gives two decisions."""
    parts = rules.split_steps(text)
    return [decide(p) for p in parts] if parts else [decide(text)]


def unload_idle() -> bool:
    """Free Laya and Qwen if they haven't been used for a while. Call from the model thread."""
    global _laya, _llm
    if (_laya is None and _llm is None) or time.time() - _models_used_at < UNLOAD_AFTER_S:
        return False
    import gc

    import mlx.core as mx
    _laya = _llm = None
    gc.collect()
    mx.clear_cache()
    return True

# Label descriptions handed to Laya. Each includes common Hinglish phrasings,
# because the checkpoints only saw English/native-script text in training.
LAYA_CRITERIA = {
    "play_song": "play a specific song or artist by name (bajao, ___ chalao, play ___)",
    "resume": "resume or continue the paused music (phir se chalu karo, continue)",
    "pause": "pause or stop the music (gaana band karo, rok do, stop)",
    "next_track": "skip to the next song (agla gaana, next, skip)",
    "previous_track": "go back to the previous song (pichla gaana, previous)",
    "set_volume": "set the volume to a specific number (volume 50 kar do)",
    "volume_up": "make the sound louder (awaaz badhao, volume up)",
    "volume_down": "make the sound quieter (awaaz kam karo, volume kam karo)",
    "now_playing": "tell which song is playing (kaunsa gaana hai, what song is this)",
    "remember_current_track": "save or remember the current song (gaana save karo)",
    "open_app": "open or launch an application (___ kholo, open ___)",
    "quit_app": "close or quit an application (___ band karo, close ___)",
    "open_folder": "open a folder of files (___ folder kholo, open ___ folder)",
}

_laya = None


def decide_laya(text: str) -> tuple[str, float]:
    global _laya, _models_used_at
    _models_used_at = time.time()
    if _laya is None:
        import laya_mlx
        _laya = laya_mlx.load(LAYA_CHECKPOINT)
    q = {"action": {"type": "choice",
                    "instructions": "Which action does the user want the computer to do?",
                    "criteria": LAYA_CRITERIA}}
    ans = _laya.predict(text, q)["answers"]["action"]
    return ans["choice"], ans["answer_confidence"]


# ---------- Small LLM (Qwen3 via MLX) ----------

LLM_MODEL = "mlx-community/Qwen3-1.7B-4bit"

# Arguments each action takes, shown to the LLM.
ARG_SPEC = {
    "play_song": "query: song and/or artist name exactly as spoken",
    "set_volume": "level: number 0-100",
    "open_app": "name: app name",
    "quit_app": "name: app name",
    "open_folder": "name: folder name",
    "open_file": "name: document name",
    "find_file": "name: document name",
    "set_timer": "duration: as spoken, like 10 minutes",
    "brightness": "level: up, down or a number 0-100",
    "appearance": "mode: dark or light",
}

# Few-shot examples deliberately use different songs/apps than bench/intents.json.
LLM_SYSTEM = """You control a Mac's music player, apps, files, timers and screen. The user speaks English or Hinglish (Hindi in Roman letters); the text may contain speech-recognition errors.
Reply with ONLY a JSON object: {"action": "<action>", "args": [...]}

Actions:
""" + "\n".join(
    f"- {name}: {desc}" + (f" | args: [{ARG_SPEC[name]}]" if name in ARG_SPEC else " | args: []")
    for name, (_, desc) in ACTIONS.items()
) + """
- none: the request is not something the actions above can do (weather, jokes, questions, chit-chat) | args: []

Examples:
"what time is it in london" -> {"action": "none", "args": []}
"play shape of you by ed sheeran" -> {"action": "play_song", "args": ["shape of you by ed sheeran"]}
"channa mereya bajao" -> {"action": "play_song", "args": ["channa mereya"]}
"music rok do" -> {"action": "pause", "args": []}
"next wala gaana" -> {"action": "next_track", "args": []}
"awaaz kam kar do" -> {"action": "volume_down", "args": []}
"safari kholo" -> {"action": "open_app", "args": ["safari"]}
"slack band kar do" -> {"action": "quit_app", "args": ["slack"]}
"mujhe invoices wala folder dikhao" -> {"action": "open_folder", "args": ["invoices"]}
"ping me after 20 minutes" -> {"action": "set_timer", "args": ["20 minutes"]}
"meri aankhon ko screen chubh rahi hai" -> {"action": "brightness", "args": ["down"]}"""

_llm = None


def _load_llm():
    global _llm
    if _llm is None:
        from mlx_lm import load
        _llm = load(LLM_MODEL)
    return _llm


def decide_llm(text: str) -> tuple[str, list[str]] | None:
    """Ask the LLM for (action, args). Returns None if it produced nothing usable."""
    from mlx_lm import generate

    model, tokenizer = _load_llm()
    messages = [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    out = generate(model, tokenizer, prompt=prompt, max_tokens=60)
    match = re.search(r"\{.*\}", out, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    action = data.get("action")
    if action not in ACTIONS:  # includes "none": nothing for us to do
        return None
    args = [str(a) for a in data.get("args", [])]
    if action in ARG_SPEC and not args:
        return None
    return action, args
