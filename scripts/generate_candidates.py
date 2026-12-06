#!/usr/bin/env python3
"""Sample k answers per DPO prompt from the SFT policy (Colab T4). Resumable: one JSONL row per prompt.

  python scripts/generate_candidates.py --adapter /content/drive/MyDrive/rk1_houseplant/s2_sft_v2 \
      --data-dir /content/drive/MyDrive/rk1_houseplant/rk2_dpo/data
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_eval_pipeline import Runner, append_jsonl, log, read_done
from src.data.io_jsonl import read_jsonl
from src.train.sft_qlora import load_yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="SFT adapter dir (policy)")
    p.add_argument("--data-dir", required=True, help="output dir for candidates.jsonl")
    p.add_argument("--prompts", default=None, help="default: data/dpo/prompts.jsonl")
    p.add_argument("--model-config", default=str(ROOT / "configs/model.yaml"))
    p.add_argument("--dpo-config", default=str(ROOT / "configs/dpo.yaml"))
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.dpo_config)
    cc = cfg["candidates"]
    prompts = read_jsonl(args.prompts or ROOT / "data/dpo" / cfg["files"]["prompts"])[: args.limit]
    out = Path(args.data_dir) / cfg["files"]["candidates"]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_done(out)}
    todo = [r for r in prompts if r["id"] not in done]
    log(f"candidates: {len(todo)} prompts to sample ({len(done)} done), k={cc['k']}")
    if not todo:
        return

    model_cfg = load_yaml(args.model_config)
    runner = Runner(model_cfg, {"sft": Path(args.adapter)}, cc["batch_prompts"], int(cfg["pairs"]["seed"]))
    k, max_new = cc["k"], int(cc["max_new_tokens"])
    bs = cc["batch_prompts"]
    for i in range(0, len(todo), bs):
        chunk = todo[i : i + bs]
        t0 = time.time()
        texts = runner.generate(
            "sft",
            [r["prompt"] for r in chunk],
            batch_idx=len(done) + i,
            n=k,
            temperature=cc["temperature"],
            top_p=cc["top_p"],
            max_new_tokens=max_new,
        )
        rows = []
        for j, r in enumerate(chunk):
            samples = []
            for t in texts[j * k : (j + 1) * k]:
                n_tok = len(runner.tok(t)["input_ids"])
                samples.append({"text": t, "n_tokens": n_tok, "truncated": n_tok >= max_new - 2})
            rows.append({"id": r["id"], "prompt": r["prompt"], "reference": r["reference"],
                         "domain": r["metadata"]["domain"], "samples": samples})
        append_jsonl(out, rows)
        log(f"  {len(done) + i + len(chunk)}/{len(prompts)} ({time.time() - t0:.0f}s/batch)")


if __name__ == "__main__":
    main()
