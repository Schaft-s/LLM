#!/usr/bin/env python3
"""Build DPO preference pairs from judged candidates, confirm each pair pairwise in both orders, split.

  python scripts/build_preference_pairs.py --data-dir data/dpo
Output (datasets.load_dataset("json", ...) compatible, TRL conversational preference format):
  preference_train.jsonl / preference_eval.jsonl: id, prompt [system, user], chosen [assistant], rejected [assistant], metadata
  preference_report.json: funnel, drop reasons, score/length statistics, pairwise agreement
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_jsonl import read_jsonl, write_jsonl
from src.data.preference import select_pair
from src.eval.pairwise_judge import make_pairwise_judge
from src.eval.parallel import run_parallel
from src.train.sft_qlora import load_yaml


def stats(xs: list[float]) -> dict[str, float]:
    return {"mean": round(statistics.mean(xs), 2), "median": statistics.median(xs)} if xs else {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dpo-config", default=str(ROOT / "configs/dpo.yaml"))
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    cfg = load_yaml(args.dpo_config)
    pc, files = cfg["pairs"], cfg["files"]
    data = Path(args.data_dir)
    system = load_yaml(ROOT / "configs/model.yaml")["system_prompt"].strip()
    rows = read_jsonl(data / files["candidates_judged"])

    rng = random.Random(pc["seed"])
    reasons: Counter = Counter()
    picked = []
    for r in rows:
        sel = select_pair(r["samples"], pc["min_gap"], pc["min_chosen_total"], rng)
        if isinstance(sel, str):
            reasons[sel] += 1
        else:
            picked.append((r, *sel))
    print(f"pointwise selection: {len(picked)}/{len(rows)} prompts, dropped {dict(reasons)}")

    confirm = {}
    if pc["confirm_pairwise"] and picked:
        jcfg = dict(cfg["preference_judge"])
        judge = make_pairwise_judge({}, jcfg, data / "judge_cache")
        jobs = []
        for r, ci, ri in picked:
            c, rej = r["samples"][ci]["text"], r["samples"][ri]["text"]
            jobs += [(r["prompt"], c, rej, r["reference"]), (r["prompt"], rej, c, r["reference"])]
        res = run_parallel(lambda j: judge.compare(*j), jobs, jcfg["workers"])
        for k, (r, _, _) in enumerate(picked):
            a, b = res[2 * k], res[2 * k + 1]
            confirm[r["id"]] = None if a is None or b is None else (a["winner"], b["winner"])

    pairs = []
    for r, ci, ri in picked:
        v = confirm.get(r["id"])
        if pc["confirm_pairwise"]:
            if v is None:
                reasons["pairwise_failed"] += 1
                continue
            if v != ("A", "B"):
                reasons["pairwise_disagrees"] += 1
                continue
        c, rej = r["samples"][ci], r["samples"][ri]
        pairs.append(
            {
                "id": r["id"],
                "prompt": [{"role": "system", "content": system}, {"role": "user", "content": r["prompt"]}],
                "chosen": [{"role": "assistant", "content": c["text"]}],
                "rejected": [{"role": "assistant", "content": rej["text"]}],
                "metadata": {
                    "domain": r["domain"],
                    "chosen_idx": ci,
                    "rejected_idx": ri,
                    "chosen_total": c["judge"]["total"],
                    "rejected_total": rej["judge"]["total"],
                    "rejected_critical": rej["judge"]["scores"]["critical_error"],
                    "rejected_truncated": rej["truncated"],
                    "rejected_loop": not rej["checks"]["no_loop"],
                    "rejected_invented_experience": not rej["checks"]["no_invented_experience"],
                    "chosen_tokens": c["n_tokens"],
                    "rejected_tokens": rej["n_tokens"],
                    "chosen_rationale": c["judge"]["scores"]["rationale"],
                    "rejected_rationale": rej["judge"]["scores"]["rationale"],
                    "pairwise": list(v) if v else [],
                    "source_url": f"https://gardening.stackexchange.com/questions/{r['id'].split('-q')[1]}",
                },
            }
        )

    rng.shuffle(pairs)
    n_eval = round(len(pairs) * pc["eval_fraction"])
    train, ev = sorted(pairs[n_eval:], key=lambda x: x["id"]), sorted(pairs[:n_eval], key=lambda x: x["id"])
    write_jsonl(data / files["pairs_train"], train)
    write_jsonl(data / files["pairs_eval"], ev)

    samples = [s for r in rows for s in r["samples"] if s.get("judge")]
    md = [x["metadata"] for x in pairs]
    n_conf = sum(v is not None for v in confirm.values())
    report = {
        "prompts": len(rows),
        "samples_judged": len(samples),
        "pointwise_selected": len(picked),
        "pairs": len(pairs),
        "train": len(train),
        "eval": len(ev),
        "drop_reasons": dict(reasons),
        "pairwise_confirmation_rate": round(len(pairs) / max(1, n_conf), 3) if pc["confirm_pairwise"] else None,
        "all_samples": {
            "judge_total": stats([s["judge"]["total"] for s in samples]),
            "critical_rate": round(statistics.mean(s["judge"]["scores"]["critical_error"] for s in samples), 3),
            "truncated_rate": round(statistics.mean(s["truncated"] for s in samples), 3),
            "loop_rate": round(1 - statistics.mean(s["checks"]["no_loop"] for s in samples), 3),
            "invented_experience_rate": round(
                1 - statistics.mean(s["checks"]["no_invented_experience"] for s in samples), 3
            ),
            "tokens": stats([s["n_tokens"] for s in samples]),
        },
        "pairs_stats": {
            "domains": dict(Counter(m["domain"] for m in md)),
            "chosen_total": stats([m["chosen_total"] for m in md]),
            "rejected_total": stats([m["rejected_total"] for m in md]),
            "rejected_critical": sum(m["rejected_critical"] for m in md),
            "rejected_truncated": sum(m["rejected_truncated"] for m in md),
            "rejected_loop": sum(m["rejected_loop"] for m in md),
            "rejected_invented_experience": sum(m["rejected_invented_experience"] for m in md),
            "chosen_tokens": stats([m["chosen_tokens"] for m in md]),
            "rejected_tokens": stats([m["rejected_tokens"] for m in md]),
            "chosen_longer_share": round(statistics.mean(m["chosen_tokens"] > m["rejected_tokens"] for m in md), 3)
            if md
            else None,
        },
    }
    (data / files["pairs_report"]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
