"""Score the full rules -> Laya -> LLM decider on both intent test sets.

    .venv/bin/python -m bench.bench_decide
"""

import json
import time
from collections import Counter
from pathlib import Path

from agent.decide import decide
from bench.bench_llm import args_ok

HERE = Path(__file__).parent


def main():
    decide("warm up the models please")  # loads Laya (and maybe Qwen) before timing
    for name in ["intents.json", "intents_holdout.json", "intents_folders.json", "intents_everyday.json"]:
        cases = json.loads((HERE / name).read_text())
        act_ok = full_ok = 0
        sources, times, wrong = Counter(), [], []
        for c in cases:
            t0 = time.perf_counter()
            d = decide(c["text"])
            times.append(time.perf_counter() - t0)
            sources[d.source] += 1
            a = d.action == c["action"]
            f = a and args_ok(d.args, c["args"])
            act_ok += a
            full_ok += f
            if not f:
                wrong.append(f"{c['text']!r} -> {d.action} {d.args} [{d.source}], want {c['action']} {c['args']}")
        print(f"\n=== {name}: action {act_ok}/{len(cases)}, action+args {full_ok}/{len(cases)}, "
              f"avg {sum(times)/len(times)*1000:.0f}ms, max {max(times)*1000:.0f}ms | handled by {dict(sources)}")
        for w in wrong:
            print("   ✗", w)


if __name__ == "__main__":
    main()
