#!/usr/bin/env python3
"""Strict completeness checks, same rubric, two-order/two-family pairwise evaluation."""

import argparse
import fcntl
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
import jsonschema
from dotenv import load_dotenv
from src.rag.retrieval import read, write
from src.eval.openrouter_judge import OpenRouterJudge, JUDGE_SCHEMA
from src.eval.parallel import run_parallel
from src.eval.pairwise_judge import (
    make_pairwise_judge,
    pairwise_compare,
    win_stats,
    order_stats,
)
from src.eval.score import score_answer, aggregate_general, transition_counts
from src.eval.checkers import check_no_invented_experience


def validate_rows(rows, expected):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs")
    expected = {r["id"]: r for r in expected}
    if not set(ids) <= set(expected):
        raise ValueError("Unexpected evaluation IDs")
    for r in rows:
        if r["prompt"] != expected[r["id"]]["messages"][0]["content"].strip():
            raise ValueError("Question changed")
    return set(ids) == set(expected)


def decision(metrics, complete, cfg):
    if not complete:
        return {
            "complete": False,
            "selected": None,
            "reason": "Incomplete generation or judge coverage",
        }
    b, r = metrics["base"], metrics["rag"]
    guard = (b["general"]["accuracy"] - r["general"]["accuracy"]) * 100 <= cfg[
        "max_general_drop_pp"
    ] + 1e-9
    gain = r["judge_mean"] > b["judge_mean"]
    critical = r["critical_rate"] <= b["critical_rate"]
    return dict(
        complete=True,
        selected="rag" if guard and gain and critical else "base",
        general_guard=guard,
        judge_gain=gain,
        no_critical_increase=critical,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/rag_cpu_v1")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--judge", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env")
    out = Path(args.out_dir)
    split = args.split
    lock = (out / ".evaluation.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another evaluator is already writing to this directory")
    cfg = yaml.safe_load(Path("configs/rag.yaml").read_text())
    ev = yaml.safe_load(Path("configs/eval.yaml").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["config"] != cfg:
        raise SystemExit("Run manifest and current RAG configuration differ")
    jc = yaml.safe_load(Path("configs/judge.yaml").read_text())
    jc["cache_dir"] = str(out / "judge_cache")
    dpo = yaml.safe_load(Path("configs/dpo.yaml").read_text())["eval"]
    protocol = {
        "judge": jc,
        "pairwise": dpo["pairwise_judges"],
        "bootstrap": dpo["bootstrap"],
        "version": "rag_eval_v1",
    }
    pp = out / "evaluation_protocol.json"
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise SystemExit("Judge protocol changed")
    pp.write_text(json.dumps(protocol, indent=2))
    judge = OpenRouterJudge(jc) if args.judge else None
    metrics = {}
    thematic = {}
    generals = {}
    complete = True
    for variant in ("base", "rag"):
        rows_all = []
        judged_all = []
        general = []
        coverage = {}
        for suite in ("plant", "garden", "general"):
            expected = read(ev["paths"][f"{suite}_{split}"])
            rows = read(out / f"{suite}_{split}__{variant}.jsonl")
            full = validate_rows(rows, expected)
            complete &= full
            coverage[suite] = {"expected": len(expected), "generated": len(rows)}
            if suite == "general":
                general = [
                    {
                        **r,
                        "correct": score_answer(r["prediction"], r["gold"], r["check"]),
                    }
                    for r in rows
                ]
                continue
            rows_all += rows
            jp = out / f"judge_{suite}_{split}__{variant}.jsonl"
            prev = {r["id"]: r for r in read(jp)}
            for r in rows:
                if r["id"] in prev and prev[r["id"]]["prediction"] != r["prediction"]:
                    raise ValueError("Stale judge output")
            if judge:
                todo = [r for r in rows if r["id"] not in prev]

                def work(r):
                    result = judge.judge(
                        r["prompt"], r["prediction"], r.get("reference")
                    )
                    if result.get("status") == "ok":
                        try:
                            jsonschema.validate(result["scores"], JUDGE_SCHEMA)
                        except jsonschema.ValidationError:
                            return {"status": "invalid_schema"}
                    return result

                results = run_parallel(work, todo, 4) if todo else []
                for r, j in zip(todo, results):
                    if j:
                        prev[r["id"]] = {**r, "judge": j}
                write(jp, list(prev.values()))
            judged = [
                prev[r["id"]]
                for r in rows
                if r["id"] in prev and prev[r["id"]]["judge"]["status"] == "ok"
            ]
            complete &= len(judged) == len(expected)
            coverage[suite]["judged"] = len(judged)
            judged_all += judged
        thematic[variant] = rows_all
        generals[variant] = general
        avg = lambda xs: statistics.mean(xs) if xs else None
        metrics[variant] = dict(
            coverage=coverage,
            general=aggregate_general(general),
            judge_mean=avg([r["judge"]["total"] for r in judged_all]),
            critical_rate=avg(
                [int(r["judge"]["scores"]["critical_error"]) for r in judged_all]
            ),
            autocheck=avg(
                [
                    int(check_no_invented_experience(r["prediction"]).passed)
                    for r in rows_all
                ]
            ),
            words_median=statistics.median(
                [len(r["prediction"].split()) for r in rows_all]
            )
            if rows_all
            else None,
            latency_median=statistics.median([r["seconds"] for r in rows_all])
            if rows_all
            else None,
            retrieval_rate=avg([int(bool(r["retrieval"])) for r in rows_all]),
            citation_valid_rate=avg(
                [
                    int(1 <= int(c) <= len(r["retrieval"]))
                    for r in rows_all
                    for c in re.findall(r"\[(\d+)\]", r["prediction"])
                ]
            ),
            citation_answer_rate=avg(
                [int(bool(re.search(r"\[\d+\]", r["prediction"]))) for r in rows_all]
            ),
            truncation_rate=avg(
                [int(r["finish_reason"] == "length") for r in rows_all]
            ),
        )
    metrics["rag"]["general_transitions"] = transition_counts(
        generals["base"], generals["rag"]
    )
    pairs = {}
    for spec in dpo["pairwise_judges"]:
        path = out / f"pairwise_{spec['name']}_{split}__rag_vs_base.jsonl"
        if args.judge:
            j = make_pairwise_judge(spec, jc, out / "judge_cache")
            rows = pairwise_compare(
                j, thematic["rag"], thematic["base"], path, ("rag", "base"), 4
            )
        else:
            rows = read(path)
        expected_ids = {
            r["id"]
            for suite in ("plant", "garden")
            for r in read(ev["paths"][f"{suite}_{split}"])
        }
        ids = [r["id"] for r in rows]
        full = len(ids) == len(set(ids)) and set(ids) == expected_ids
        pairs[spec["name"]] = {
            "complete": full,
            **(
                dict(**win_stats([r["outcome"] for r in rows]), **order_stats(rows))
                if rows
                else {}
            ),
        }
        # Length-confound diagnostic: fraction decisive wins favoring the longer answer.
        a = {r["id"]: r for r in thematic["rag"]}
        b = {r["id"]: r for r in thematic["base"]}
        decisive = [
            r
            for r in rows
            if r["outcome"] != "tie"
            and r["id"] in a
            and r["id"] in b
            and len(a[r["id"]]["prediction"].split())
            != len(b[r["id"]]["prediction"].split())
        ]
        pairs[spec["name"]]["longer_wins_rate"] = (
            sum(
                (
                    len(a[r["id"]]["prediction"].split())
                    > len(b[r["id"]]["prediction"].split())
                )
                == (r["outcome"] == "X")
                for r in decisive
            )
            / len(decisive)
            if decisive
            else None
        )
        complete &= full
    dec = decision(metrics, complete, cfg["selection"])
    if split == "test":
        dev = json.loads((out / "decision_dev.json").read_text())
        dec["selected_on_dev"] = dev.get("selected")
        dec["hypothesis_confirmed"] = bool(
            complete
            and pairs["gpt4omini"]["ci95"][0] > 0.5
            and pairs["gemini"]["win_rate"] > 0.5
        )
        dec["project_model"] = (
            "rag"
            if complete
            and dev.get("selected") == "rag"
            and dec["hypothesis_confirmed"]
            and dec.get("selected") == "rag"
            else "base"
        )
    summary = dict(
        split=split,
        metrics=metrics,
        pairwise=pairs,
        decision=dec,
        historical_comparison="results/eval_dpo/summary.md; historical NF4 results are not a controlled CPU RAG effect",
    )
    (out / f"summary_{split}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    (out / f"decision_{split}.json").write_text(json.dumps(dec, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
