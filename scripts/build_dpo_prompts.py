#!/usr/bin/env python3
"""Select fresh prompts for DPO preference data from the judged SFT v2 pool.

Needs data/sft_v2/pool.jsonl (gitignored, scripts/build_sft_pool.py) and the Qwen tokenizer:

  .venv-colab/bin/python scripts/build_dpo_prompts.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_jsonl import read_jsonl, write_jsonl
from src.train.sft_qlora import load_yaml


def ref_key(item: tuple[dict, dict, int]) -> tuple:
    r, s, total = item
    good = s["factual_correctness"] == 2 and not s["critical_error"] and s["answer_self_contained"]
    return (good, total, r["metadata"]["answer_score"])


def main() -> None:
    cfg = load_yaml(ROOT / "configs/dpo.yaml")
    pc = cfg["prompts"]
    sft_paths = load_yaml(ROOT / "configs/sft_v2.yaml")["paths"]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", cache_dir=str(ROOT / ".cache/hf"))

    pool = {r["id"]: r for r in read_jsonl(ROOT / sft_paths["pool"])}
    excluded = {r["group_id"] for r in read_jsonl(ROOT / sft_paths["train"])}
    for f in ("plant_dev", "plant_test", "garden_dev", "garden_test"):
        excluded |= {r["group_id"] for r in read_jsonl(ROOT / f"data/processed/{f}.jsonl")}

    by_q: dict[str, list[tuple[dict, dict, int]]] = {}
    for j in read_jsonl(ROOT / sft_paths["judgments"]):
        r = pool[j["id"]]
        by_q.setdefault(r["group_id"], []).append((r, j["scores"], j["total"]))

    funnel = Counter(judged_questions=len(by_q))
    eligible = {"indoor": [], "outdoor": []}
    for g, items in by_q.items():
        r0 = items[0][0]
        verdicts = [s for _, s, _ in items]
        domain = Counter(s["domain"] for s in verdicts).most_common(1)[0][0]
        if g in excluded:
            continue
        funnel["fresh"] += 1
        if r0["metadata"]["question_has_image"]:
            continue
        funnel["no_image"] += 1
        if 2 * sum(s["question_text_sufficient"] for s in verdicts) <= len(verdicts):
            continue
        funnel["text_sufficient"] += 1
        if domain == "off_topic":
            continue
        funnel["on_topic"] += 1
        prompt = r0["messages"][0]["content"].strip()
        n_tok = len(tok(prompt)["input_ids"])
        if n_tok > pc["max_prompt_tokens"]:
            continue
        funnel["fits_tokens"] += 1
        ref, ref_s, ref_total = max(items, key=ref_key)
        good = ref_key((ref, ref_s, ref_total))[0]
        md = ref["metadata"]
        eligible["indoor" if domain == "indoor_container" else "outdoor"].append(
            {
                "id": g,
                "group_id": g,
                "prompt": prompt,
                "reference": ref["messages"][1]["content"],
                "metadata": {
                    "question_id": md["question_id"],
                    "domain": domain,
                    "tags": md["tags"],
                    "question_score": md["question_score"],
                    "ref_answer_id": md["answer_id"],
                    "ref_answer_score": md["answer_score"],
                    "ref_judge_total": ref_total,
                    "ref_factual": ref_s["factual_correctness"],
                    "good_reference": good,
                    "prompt_tokens": n_tok,
                    "source_urls": md["source_urls"],
                    "licenses": md["licenses"],
                },
            }
        )

    rng = random.Random(pc["seed"])
    chosen = []
    for side, n in (("indoor", pc["n_indoor"]), ("outdoor", pc["n_outdoor"])):
        rows = sorted(eligible[side], key=lambda r: r["id"])
        rng.shuffle(rows)
        # questions with a factually correct reference first, the rest fills the quota
        rows.sort(key=lambda r: not r["metadata"]["good_reference"])
        funnel[f"eligible_{side}"] = len(rows)
        funnel[f"eligible_{side}_good_ref"] = sum(r["metadata"]["good_reference"] for r in rows)
        chosen.extend(rows[:n])
    chosen.sort(key=lambda r: r["metadata"]["question_id"])

    out = ROOT / "data/dpo" / cfg["files"]["prompts"]
    write_jsonl(out, chosen)
    md = [r["metadata"] for r in chosen]
    report = {
        "funnel": dict(funnel),
        "n": len(chosen),
        "domains": dict(Counter(m["domain"] for m in md)),
        "good_reference": sum(m["good_reference"] for m in md),
        "ref_judge_total_mean": round(statistics.mean(m["ref_judge_total"] for m in md), 2),
        "prompt_tokens_median": statistics.median(m["prompt_tokens"] for m in md),
    }
    (ROOT / "data/dpo/prompts_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
