"""Compare Laya checkpoints and label wordings on the intent test sets (Laya alone, no rules).

    .venv/bin/python -m bench.bench_intent                              # english + multilingual
    .venv/bin/python -m bench.bench_intent multilingual training/laya-hinglish
"""

import json
import sys
import time
from pathlib import Path

import laya_mlx

from agent.actions import ACTIONS
from agent.decide import LAYA_CRITERIA

HERE = Path(__file__).parent
TEST_SETS = {name: json.loads((HERE / name).read_text()) for name in ("intents.json", "intents_holdout.json")}

WORDINGS = {
    "plain": {k: d for k, (_, d) in ACTIONS.items()},
    "hinglish-hints": LAYA_CRITERIA,
}


def question(criteria):
    return {"action": {"type": "choice",
                       "instructions": "Which action does the user want the computer to do?",
                       "criteria": criteria}}


def main():
    for ckpt in sys.argv[1:] or ["english", "multilingual"]:
        agent = laya_mlx.load(ckpt)
        agent.predict("warm up", question(WORDINGS["plain"]))
        # A fine-tuned checkpoint was trained on the hinted wording only.
        wordings = WORDINGS if ckpt in ("english", "multilingual") else {"hinglish-hints": LAYA_CRITERIA}
        for wname, criteria in wordings.items():
            q = question(criteria)
            for set_name, cases in TEST_SETS.items():
                correct, times, confident_wrong, wrong = 0, [], 0, []
                for c in cases:
                    t0 = time.perf_counter()
                    ans = agent.predict(c["text"], q)["answers"]["action"]
                    times.append(time.perf_counter() - t0)
                    ok = ans["choice"] == c["action"]
                    correct += ok
                    if not ok:
                        confident_wrong += ans["answer_confidence"] >= 0.6
                        wrong.append(f"{c['text']!r} -> {ans['choice']} ({ans['answer_confidence']:.2f}), want {c['action']}")
                print(f"\n=== {ckpt} | {wname} | {set_name}: {correct}/{len(cases)} correct, "
                      f"{confident_wrong} confidently wrong, avg {sum(times)/len(times)*1000:.0f}ms")
                for w in wrong:
                    print("   ✗", w)


if __name__ == "__main__":
    main()
