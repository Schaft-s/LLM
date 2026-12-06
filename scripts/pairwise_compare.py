#!/usr/bin/env python3
"""Pairwise comparison of two variants' plant + garden answers (both orders), from existing generations.

  python scripts/pairwise_compare.py --eval-dir results/eval_s2 --x base --y sft_final --split dev \
      --judge gpt4omini --out-dir results/rk2_calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_jsonl import read_jsonl
from src.eval.pairwise_judge import make_pairwise_judge, order_stats, pairwise_compare, win_stats
from src.train.sft_qlora import load_yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--x", required=True)
    p.add_argument("--y", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--judge", default="gpt4omini", help="name from configs/dpo.yaml eval.pairwise_judges")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    ecfg = load_yaml(ROOT / "configs/dpo.yaml")["eval"]
    spec = next(j for j in ecfg["pairwise_judges"] if j["name"] == args.judge)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    judge = make_pairwise_judge(spec, load_yaml(ROOT / "configs/judge.yaml"), out / "judge_cache")

    ev = Path(args.eval_dir)
    rows_x, rows_y = [], []
    for suite in ("plant", "garden"):
        rows_x += read_jsonl(ev / f"{suite}_{args.split}__{args.x}.jsonl")
        rows_y += read_jsonl(ev / f"{suite}_{args.split}__{args.y}.jsonl")
    path = out / f"pairwise_{args.judge}_{args.split}__{args.x}_vs_{args.y}.jsonl"
    rows = pairwise_compare(judge, rows_x, rows_y, path, (args.x, args.y), ecfg["pairwise_workers"])
    stats = {**win_stats([r["outcome"] for r in rows], ecfg["bootstrap"]), **order_stats(rows)}
    print(f"{args.x} vs {args.y} ({args.judge}, {args.split}):")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
