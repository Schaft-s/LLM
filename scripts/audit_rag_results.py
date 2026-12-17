#!/usr/bin/env python3
"""Read-only verification of final RAG artifacts; writes an audit sidecar, no API calls."""

import json
import re
import hashlib
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rag.retrieval import read, digest
from src.eval.score import score_answer
from src.eval.checkers import check_no_invented_experience
from src.eval.pairwise_judge import win_stats


def main():
    run = ROOT / "results/rag_cpu_v1"
    manifest = json.loads((run / "manifest.json").read_text())
    checks = {}
    for path, expected in {
        **manifest["suite_hashes"],
        **manifest["code_hashes"],
    }.items():
        # suite_hashes keys are suite names; code_hashes keys are paths.
        target = ROOT / (f"data/processed/{path}.jsonl" if "/" not in path else path)
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected, target
    assert (
        hashlib.sha256((ROOT / "scripts/run_rag.py").read_bytes()).hexdigest()
        == manifest["runner_hash"]
    )
    assert digest(read(ROOT / manifest["config"]["corpus"])) == manifest["corpus_hash"]
    totals = dict(
        generations=0, absolute_judgments=0, paired_questions=0, pairwise_verdicts=0
    )
    for split in ["dev", "test"]:
        summary = json.loads((run / f"summary_{split}.json").read_text())
        checks[split] = {}
        for variant in ["base", "rag"]:
            thematic, judged, general = [], [], []
            for suite in ["plant", "garden", "general"]:
                expected = {
                    r["id"]: r
                    for r in read(ROOT / f"data/processed/{suite}_{split}.jsonl")
                }
                rows = read(run / f"{suite}_{split}__{variant}.jsonl")
                assert len(rows) == len(expected) == len({r["id"] for r in rows})
                assert {r["id"] for r in rows} == expected.keys()
                for r in rows:
                    assert (
                        r["prompt"]
                        == expected[r["id"]]["messages"][0]["content"].strip()
                    )
                totals["generations"] += len(rows)
                if suite == "general":
                    general = rows
                else:
                    j = read(run / f"judge_{suite}_{split}__{variant}.jsonl")
                    assert len(j) == len(rows) == len({r["id"] for r in j})
                    assert {r["id"] for r in j} == expected.keys()
                    generation = {r["id"]: r for r in rows}
                    for r in j:
                        assert r["prediction"] == generation[r["id"]]["prediction"]
                        assert r["judge"]["status"] == "ok"
                    thematic += rows
                    judged += j
                    totals["absolute_judgments"] += len(j)
            m = summary["metrics"][variant]
            accuracy = sum(
                score_answer(r["prediction"], r["gold"], r["check"]) for r in general
            ) / len(general)
            assert accuracy == m["general"]["accuracy"]
            assert (
                statistics.mean(r["judge"]["total"] for r in judged) == m["judge_mean"]
            )
            assert (
                statistics.mean(
                    int(r["judge"]["scores"]["critical_error"]) for r in judged
                )
                == m["critical_rate"]
            )
            assert (
                statistics.mean(
                    int(check_no_invented_experience(r["prediction"]).passed)
                    for r in thematic
                )
                == m["autocheck"]
            )
            checks[split][variant] = {
                "general_correct": round(accuracy * len(general)),
                "critical_count": sum(
                    r["judge"]["scores"]["critical_error"] for r in judged
                ),
                "citations_answers": sum(
                    bool(re.search(r"\[\d+\]", r["prediction"])) for r in thematic
                ),
                "general_retrieval_count": sum(bool(r["retrieval"]) for r in general),
                "dimensions": {
                    k: statistics.mean(r["judge"]["scores"][k] for r in judged)
                    for k in [
                        "factual_correctness",
                        "context_fit",
                        "practicality",
                        "calibrated_uncertainty",
                    ]
                },
                "suite_means": {
                    s: statistics.mean(
                        r["judge"]["total"]
                        for r in read(run / f"judge_{s}_{split}__{variant}.jsonl")
                    )
                    for s in ["plant", "garden"]
                },
            }
        for judge in ["gpt4omini", "gemini"]:
            rows = read(run / f"pairwise_{judge}_{split}__rag_vs_base.jsonl")
            expected = {
                r["id"]
                for s in ["plant", "garden"]
                for r in read(ROOT / f"data/processed/{s}_{split}.jsonl")
            }
            assert (
                len(rows) == len(expected) == len({r["id"] for r in rows})
                and {r["id"] for r in rows} == expected
            )
            stats = win_stats([r["outcome"] for r in rows])
            for k, v in stats.items():
                assert v == summary["pairwise"][judge][k], (split, judge, k)
            totals["paired_questions"] += len(rows)
            totals["pairwise_verdicts"] += 2 * len(rows)
        assert (
            summary["decision"]["complete"]
            and summary["decision"]["selected"] == "base"
        )
    dev_q = {
        r["messages"][0]["content"]
        for r in read(ROOT / "data/processed/general_dev.jsonl")
    }
    overlap = [
        r["id"]
        for r in read(ROOT / "data/processed/general_test.jsonl")
        if r["messages"][0]["content"] in dev_q
    ]
    result = {
        "status": "passed",
        "checks": "Exact IDs, prompts, judged predictions, means, general accuracy, critical rates, autocheck, pairwise statistics, frozen code/data hashes",
        "totals": totals,
        "details": checks,
        "general_exact_prompt_overlap_test_ids": overlap,
    }
    (run / "audit_final.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
