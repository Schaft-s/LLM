#!/usr/bin/env python3
"""Resumable, paired T4 dev screening for the frozen hybrid retriever."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from src.rag.retrieval import read, write, digest
from src.eval.score import score_answer, aggregate_general, transition_counts
from src.eval.checkers import check_no_invented_experience

SUITES = ("plant", "garden", "general")


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def selected(suite, limit, seed):
    rows = read(ROOT / f"data/processed/{suite}_dev.jsonl")
    if suite != "general":
        rows.sort(key=lambda r: hashlib.sha256((seed + r["id"]).encode()).hexdigest())
        rows = rows[:limit]
    return rows


def prepare(out, cfg, args):
    from src.hybrid_rag.search import HybridSearch

    docs = read(ROOT / cfg["corpus"])
    inputs = {s: selected(s, args.per_domain, args.seed) for s in SUITES}
    manifest = {
        "scope": "dev only, exploratory; no test confirmation",
        "config": cfg,
        "corpus_sha256": digest(docs),
        "ids": {s: [r["id"] for r in rows] for s, rows in inputs.items()},
        "backend": "transformers_nf4_t4",
    }
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError("Run configuration changed; select another output directory")
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    for suite, rows in inputs.items():
        write(out / f"input_{suite}.jsonl", rows)
    search = HybridSearch(docs, cfg, out / "index")
    for suite, rows in inputs.items():
        path = out / f"retrieval_{suite}.jsonl"
        done = {r["id"] for r in read(path)}
        for row in rows:
            if row["id"] in done:
                continue
            hits, trace = search.search(row["messages"][0]["content"].strip())
            append(path, {"id": row["id"], "hits": hits, "trace": trace})
            print("retrieval", suite, row["id"], len(hits), flush=True)


def generate(out, cfg, args):
    import torch
    from huggingface_hub import model_info
    from src.rag.inference import Engine

    assert torch.cuda.is_available(), "Enable T4 GPU in Colab"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"] == cfg
    mc = yaml.safe_load((ROOT / "configs/model.yaml").read_text())
    revision = mc.get("revision") or model_info(mc["model_id"]).sha
    ip = out / "inference_identity.json"
    identity = {"model_id": mc["model_id"], "revision": revision, "quantization": "nf4",
                "system_prompt": mc["system_prompt"].strip(), "generation": cfg["model"]}
    if ip.exists() and json.loads(ip.read_text()) != identity:
        raise ValueError("Model identity changed within run")
    ip.write_text(json.dumps(identity, indent=2))
    # Engine reads model.yaml, so pin the resolved revision for this invocation.
    # A non-null revision in model.yaml is preferred for exact replay.
    if mc.get("revision") is None:
        print("Resolved model revision:", revision, flush=True)
    engine = Engine(cfg, mc["system_prompt"].strip(), "t4")
    deadline = time.monotonic() + args.max_minutes * 60
    for suite in SUITES:
        rows = read(out / f"input_{suite}.jsonl")
        hits = {r["id"]: r["hits"] for r in read(out / f"retrieval_{suite}.jsonl")}
        assert len(hits) == len(rows), "Retrieval incomplete"
        base_path = out / f"{suite}__base.jsonl"
        hybrid_path = out / f"{suite}__hybrid.jsonl"
        base = {r["id"]: r for r in read(base_path)}
        hybrid = {r["id"]: r for r in read(hybrid_path)}
        for row in rows:
            rid = row["id"]
            prompt = row["messages"][0]["content"].strip()
            common = {"id": rid, "prompt": prompt,
                      "reference": row["messages"][1]["content"] if len(row["messages"]) > 1 else None}
            if suite == "general":
                common.update({k: row[k] for k in ("gold", "check", "category")})
            if rid not in base:
                if time.monotonic() >= deadline:
                    print("Generation time budget reached", flush=True)
                    return
                result = {**common, **engine.answer(prompt, [], rid), "variant": "base"}
                append(base_path, result)
                base[rid] = result
                print("base", suite, rid, round(result["seconds"], 1), flush=True)
            if rid not in hybrid:
                if not hits[rid]:
                    result = {**base[rid], "variant": "hybrid", "reuse": "identical_base_prompt"}
                else:
                    if time.monotonic() >= deadline:
                        print("Generation time budget reached", flush=True)
                        return
                    result = {**common, **engine.answer(prompt, hits[rid], rid),
                              "variant": "hybrid", "reuse": None}
                append(hybrid_path, result)
                print("hybrid", suite, rid, round(result["seconds"], 1), flush=True)


def evaluate(out, cfg, args):
    from src.eval.openrouter_judge import OpenRouterJudge
    from src.eval.parallel import run_parallel
    from src.eval.pairwise_judge import make_pairwise_judge, pairwise_compare, win_stats

    jc = yaml.safe_load((ROOT / "configs/judge.yaml").read_text())
    jc["cache_dir"] = str(out / "judge_cache")
    judge = OpenRouterJudge(jc)
    metrics = {}
    general = {}
    thematic = {}
    expected = {s: len(read(out / f"input_{s}.jsonl")) for s in SUITES}
    for variant in ("base", "hybrid"):
        judged_all = []
        thematic[variant] = []
        for suite in ("plant", "garden"):
            rows = read(out / f"{suite}__{variant}.jsonl")
            thematic[variant].extend(rows)
            path = out / f"judge_{suite}__{variant}.jsonl"
            done = {r["id"]: r for r in read(path)}
            if variant == "hybrid":
                cached_base = {r["id"]: r for r in read(out / f"judge_{suite}__base.jsonl")}
                for r in rows:
                    if r.get("reuse") and r["id"] in cached_base and r["id"] not in done:
                        append(path, {**r, "judge": cached_base[r["id"]]["judge"], "judge_reuse": "base"})
                        done[r["id"]] = True
            todo = [r for r in rows if r["id"] not in done]
            if todo:
                results = run_parallel(lambda r: judge.judge(r["prompt"], r["prediction"], r.get("reference")),
                                       todo, 6, retries=2)
                for r, j in zip(todo, results):
                    if j and j.get("status") == "ok":
                        append(path, {**r, "judge": j})
            judged_all.extend(r for r in read(path) if r["judge"]["status"] == "ok")
        general[variant] = [
            {**r, "correct": score_answer(r["prediction"], r["gold"], r["check"])}
            for r in read(out / f"general__{variant}.jsonl")
        ]
        metrics[variant] = {
            "n": len(judged_all),
            "judge_mean": statistics.mean(r["judge"]["total"] for r in judged_all) if judged_all else None,
            "critical_count": sum(r["judge"]["scores"]["critical_error"] for r in judged_all),
            "autocheck": sum(check_no_invented_experience(r["prediction"]).passed for r in judged_all) / len(judged_all) if judged_all else None,
            "general": aggregate_general(general[variant]),
        }
    # Score only IDs with both absolute judgments, even when the run is partial.
    judged = {
        v: {r["id"]: r for s in ("plant", "garden")
            for r in read(out / f"judge_{s}__{v}.jsonl") if r["judge"]["status"] == "ok"}
        for v in ("base", "hybrid")
    }
    matched = set(judged["base"]) & set(judged["hybrid"])
    for variant in ("base", "hybrid"):
        rows = [judged[variant][rid] for rid in sorted(matched)]
        metrics[variant].update({
            "n": len(rows),
            "judge_mean": statistics.mean(r["judge"]["total"] for r in rows) if rows else None,
            "critical_count": sum(r["judge"]["scores"]["critical_error"] for r in rows),
            "autocheck": sum(check_no_invented_experience(r["prediction"]).passed for r in rows) / len(rows) if rows else None,
        })
    pairwise = {}
    if not args.skip_pairwise:
        specs = yaml.safe_load((ROOT / "configs/dpo.yaml").read_text())["eval"]["pairwise_judges"]
        for spec in specs:
            path = out / f"pairwise_{spec['name']}.jsonl"
            old = {r["id"] for r in read(path)}
            base = {r["id"]: r for r in thematic["base"]}
            for r in thematic["hybrid"]:
                if r["id"] not in old and r["prediction"] == base[r["id"]]["prediction"]:
                    append(path, {"id": r["id"], "x": "hybrid", "y": "base", "outcome": "tie",
                                  "verdict_xy": {"winner": "tie"}, "verdict_yx": {"winner": "tie"},
                                  "reuse": "identical_text"})
            pj = make_pairwise_judge(spec, jc, out / "judge_cache")
            pairs = pairwise_compare(pj, thematic["hybrid"], thematic["base"], path,
                                     ("hybrid", "base"), workers=6)
            pairwise[spec["name"]] = win_stats([r["outcome"] for r in pairs])
    complete = (all(len(read(out / f"{s}__{v}.jsonl")) == expected[s]
                    for s in SUITES for v in ("base", "hybrid"))
                and all(metrics[v]["n"] == expected["plant"] + expected["garden"]
                        for v in ("base", "hybrid"))
                and (args.skip_pairwise or all(p["n"] == expected["plant"] + expected["garden"]
                                                for p in pairwise.values())))
    b, h = metrics["base"], metrics["hybrid"]
    passed = (complete and h["judge_mean"] > b["judge_mean"]
              and b["general"]["accuracy"] - h["general"]["accuracy"] <= .05 + 1e-9
              and h["critical_count"] <= b["critical_count"])
    summary = {"scope": "exploratory dev screening; no test", "expected": expected,
               "matched_thematic_ids": len(matched),
               "complete": complete, "screening_passed": bool(passed), "metrics": metrics,
               "pairwise": pairwise,
               "general_transitions": transition_counts(general["base"], general["hybrid"])}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("prepare", "generate", "evaluate"), required=True)
    p.add_argument("--out-dir", default="results/rag_hybrid_colab_v1")
    p.add_argument("--per-domain", type=int, default=40)
    p.add_argument("--seed", default="hybrid_budget_v2_fixed")
    p.add_argument("--max-minutes", type=float, default=90)
    p.add_argument("--skip-pairwise", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/rag_hybrid_budget.yaml").read_text())
    cfg = {**cfg, "model": {**cfg["model"], "gpu_layers": 0}}
    if args.stage == "prepare":
        prepare(out, cfg, args)
    elif args.stage == "generate":
        generate(out, cfg, args)
    else:
        evaluate(out, cfg, args)


if __name__ == "__main__":
    main()
