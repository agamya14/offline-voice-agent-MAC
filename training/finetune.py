"""Fine-tune Laya's multilingual checkpoint on our commands.

    .venv/bin/python -m training.finetune [--full]

Default trains only Laya's decision head on top of the frozen encoder (cheap, but on our data it
didn't improve accuracy). --full also trains the encoder's transformer layers; its 197M-parameter
multilingual vocabulary table stays frozen so the optimizer state fits in 8 GB.
Output: training/laya-hinglish/ , loadable by laya_mlx.load(<that path>).
"""

import argparse
import json
import time
from pathlib import Path

import laya.train as laya_train
from laya.train import TrainConfig, finetune

HERE = Path(__file__).parent
OUT = HERE / "laya-hinglish"

p = argparse.ArgumentParser()
p.add_argument("--full", action="store_true")
p.add_argument("--epochs", type=int, default=6)
# PyTorch 2.15's MPS backend calls an API missing on macOS 14 and crashes, so default to CPU.
p.add_argument("--device", default="cpu")
opts = p.parse_args()

if opts.full:
    _load = laya_train.load_checkpoint

    def load_with_frozen_embeddings(model_dir):
        model, tok, cfg = _load(model_dir)
        for name, param in model.named_parameters():
            if name.startswith("encoder.embeddings"):
                param.requires_grad_(False)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"trainable parameters: {trainable / 1e6:.0f}M of "
              f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M", flush=True)
        return model, tok, cfg

    laya_train.load_checkpoint = load_with_frozen_embeddings  # finetune() looks it up at call time

config = TrainConfig(
    epochs=opts.epochs,
    micro_batch=8,
    grad_accum=2,
    loss="soft-ce",              # upstream found no gain from the RL term on typed decisions
    freeze_encoder=not opts.full,
    head_lr=3e-4,
    gradient_checkpointing=opts.full,
    shuffle_options=("choice",),  # don't let it learn "the answer is usually option 3"
    log_every=20,
)
t0 = time.perf_counter()
summary = finetune(str(HERE / "data" / "train.jsonl"), "multilingual", str(OUT), config=config,
                   device=opts.device)
print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (list, dict)) or k == "history"},
                 indent=2, default=str))
print(f"done in {time.perf_counter() - t0:.0f}s -> {OUT}")
