"""Score the LLM decider on the intent test set (action and arguments).

    .venv/bin/python -m bench.bench_llm [mlx-community/Qwen3-1.7B-4bit ...]
"""

import json
import sys
import time
from pathlib import Path

from rapidfuzz import fuzz, utils

from agent import decide

CASES = json.loads((Path(__file__).parent / "intents.json").read_text())


def args_ok(got: list[str], want: list[str]) -> bool:
    if len(want) == 0:
        return True  # extra args on no-arg actions are ignored anyway
    if len(got) != len(want):
        return False
    return all(fuzz.token_set_ratio(g, w, processor=utils.default_process) >= 85 for g, w in zip(got, want))


def main():
    for model in sys.argv[1:] or [decide.LLM_MODEL]:
        decide.LLM_MODEL, decide._llm = model, None
        decide.decide_llm("warm up")
        act_ok = full_ok = 0
        times, wrong = [], []
        for c in CASES:
            t0 = time.perf_counter()
            res = decide.decide_llm(c["text"])
            times.append(time.perf_counter() - t0)
            action, args = res if res else (None, [])
            a = action == c["action"]
            f = a and args_ok(args, c["args"])
            act_ok += a
            full_ok += f
            if not f:
                wrong.append(f"{c['text']!r} -> {action} {args}, want {c['action']} {c['args']}")
        print(f"\n=== {model.split('/')[-1]}: action {act_ok}/{len(CASES)}, action+args {full_ok}/{len(CASES)}, "
              f"avg {sum(times)/len(times)*1000:.0f}ms")
        for w in wrong:
            print("   ✗", w)


if __name__ == "__main__":
    main()
