#!/usr/bin/env python3
"""Run the DPO sweep from configs/dpo.yaml (Colab T4). Runs whose adapter already exists are skipped.

  python scripts/train_dpo.py --init-adapter /content/drive/MyDrive/rk1_houseplant/s2_sft_v2 \
      --data-dir /content/drive/MyDrive/rk1_houseplant/rk2_dpo/data \
      --out-root /content/drive/MyDrive/rk1_houseplant/rk2_dpo/runs [--run dpo_b0.1_lr5e-6]
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train.dpo_qlora import run_dpo
from src.train.sft_qlora import load_yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-adapter", required=True, help="SFT adapter: initial policy and frozen reference")
    p.add_argument("--data-dir", required=True, help="dir with preference_train/eval.jsonl")
    p.add_argument("--out-root", required=True, help="one subdir per run")
    p.add_argument("--run", action="append", help="run name(s); default: all runs in the config")
    p.add_argument("--max-steps", type=int, default=None, help="pilot / smoke")
    p.add_argument("--model-config", default=str(ROOT / "configs/model.yaml"))
    p.add_argument("--dpo-config", default=str(ROOT / "configs/dpo.yaml"))
    args = p.parse_args()

    cfg = load_yaml(args.dpo_config)
    model_cfg = load_yaml(args.model_config)
    data = Path(args.data_dir)
    eval_file = data / cfg["files"]["pairs_eval"]
    runs = [r for r in cfg["dpo"]["runs"] if not args.run or r["name"] in args.run]
    bad = [r["name"] for r in runs if "." in r["name"]]
    if bad:
        raise SystemExit(f"run names are used as PEFT adapter names and cannot contain '.': {bad}")
    for run in runs:
        out = Path(args.out_root) / run["name"]
        if (out / "adapter_model.safetensors").exists():
            print(f"skip {run['name']}: adapter exists at {out}")
            continue
        print(f"== DPO {run['name']} beta={run['beta']} lr={run['learning_rate']}", flush=True)
        run_dpo(
            model_cfg=model_cfg,
            dpo_cfg=cfg["dpo"],
            run=run,
            init_adapter=args.init_adapter,
            train_file=str(data / cfg["files"]["pairs_train"]),
            eval_file=str(eval_file) if eval_file.exists() and eval_file.stat().st_size else None,
            out_dir=str(out),
            max_steps=args.max_steps,
        )
        print(f"Saved adapter to {out}", flush=True)
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
