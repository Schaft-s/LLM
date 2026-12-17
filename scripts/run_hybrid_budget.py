#!/usr/bin/env python3
"""Deadline-bounded hybrid dev screening. Reuse verified controls; never reads test answers."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from dotenv import load_dotenv
from src.rag.retrieval import read, write, digest
from src.rag.inference import Engine, file_hash

OUT = ROOT / "results/rag_hybrid_budget_v2"
CFG = ROOT / "configs/rag_hybrid_budget.yaml"
SUITES = ("plant", "garden", "general")


def save(name, data):
    p = OUT / name
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    t.replace(p)


def stamp(**kwargs):
    p = OUT / "status.json"
    s = json.loads(p.read_text()) if p.exists() else {}
    s.update(kwargs, updated_at=datetime.now(timezone.utc).isoformat())
    save("status.json", s)


def selected_rows(cfg, suite):
    rows = read(ROOT / f"data/processed/{suite}_dev.jsonl")
    if suite != "general":
        rows = sorted(
            rows,
            key=lambda r: hashlib.sha256(
                (cfg["sample_seed"] + r["id"]).encode()
            ).hexdigest(),
        )[: cfg["sample_per_domain"]]
    return rows


def prepare(cfg):
    from src.hybrid_rag.search import HybridSearch

    base = ROOT / cfg["base_run"]
    old = json.loads((base / "manifest.json").read_text())
    mc = yaml.safe_load((ROOT / "configs/model.yaml").read_text())
    assert cfg["model"] == old["config"]["model"], (
        "Generation settings changed; cannot reuse control"
    )
    assert mc["system_prompt"].strip() == old["system_prompt"]
    for name in ["llama-cpp-python", "numpy"]:
        assert importlib.metadata.version(name) == old["packages"][name], name
    for p, h in old["code_hashes"].items():
        assert file_hash(ROOT / p) == h, p
    docs = read(ROOT / cfg["corpus"])
    assert digest(docs) == old["corpus_hash"]
    provenance = {}
    plan = {}
    for suite in SUITES:
        chosen = selected_rows(cfg, suite)
        plan[suite] = [r["id"] for r in chosen]
        write(OUT / f"input_{suite}.jsonl", chosen)
        for variant in ["base", "rag"]:
            source = base / f"{suite}_dev__{variant}.jsonl"
            byid = {r["id"]: r for r in read(source)}
            for row in chosen:
                assert (
                    byid[row["id"]]["prompt"] == row["messages"][0]["content"].strip()
                )
            name = "base" if variant == "base" else "bm25"
            write(OUT / f"{suite}__{name}.jsonl", [byid[r["id"]] for r in chosen])
            provenance[str(source.relative_to(ROOT))] = file_hash(source)
            if suite != "general":
                jp = base / f"judge_{suite}_dev__{variant}.jsonl"
                js = {r["id"]: r for r in read(jp)}
                for row in chosen:
                    assert (
                        js[row["id"]]["prediction"] == byid[row["id"]]["prediction"]
                        and js[row["id"]]["judge"]["status"] == "ok"
                    )
                write(
                    OUT / f"judge_{suite}__{name}.jsonl", [js[r["id"]] for r in chosen]
                )
                provenance[str(jp.relative_to(ROOT))] = file_hash(jp)
    manifest = {
        "config": cfg,
        "selection": plan,
        "source_control_manifest": old,
        "reused_files_sha256": provenance,
        "new_code_sha256": {
            str(p.relative_to(ROOT)): file_hash(p)
            for p in [ROOT / "src/hybrid_rag/search.py", Path(__file__)]
        },
        "retrieval_model_files": {
            str(p.relative_to(ROOT)): file_hash(p)
            for p in (ROOT / "artifacts/weights/hybrid").rglob("*")
            if p.is_file() and ".cache" not in p.parts
        },
        "packages": {
            p: importlib.metadata.version(p)
            for p in [
                "fastembed",
                "onnxruntime",
                "tokenizers",
                "llama-cpp-python",
                "numpy",
            ]
        },
    }
    if (OUT / "manifest.json").exists():
        assert json.loads((OUT / "manifest.json").read_text()) == manifest, (
            "Run frozen: use a new run for changes"
        )
    save("manifest.json", manifest)
    print("Frozen sample:", {s: len(v) for s, v in plan.items()}, flush=True)
    search = HybridSearch(docs, cfg, OUT / "index")
    for suite in SUITES:
        rp = OUT / f"retrieval_{suite}.jsonl"
        done = {r["id"]: r for r in read(rp)}
        for row in read(OUT / f"input_{suite}.jsonl"):
            if row["id"] in done:
                continue
            start = time.time()
            hits, trace = search.search(row["messages"][0]["content"].strip())
            rec = {
                "id": row["id"],
                "hits": hits,
                "trace": trace,
                "seconds": time.time() - start,
            }
            with rp.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                "retrieval",
                suite,
                row["id"],
                len(hits),
                round(rec["seconds"], 2),
                flush=True,
            )
    save(
        "retrieval_summary.json",
        {
            s: {
                "n": len(read(OUT / f"retrieval_{s}.jsonl")),
                "with_context": sum(
                    bool(r["hits"]) for r in read(OUT / f"retrieval_{s}.jsonl")
                ),
            }
            for s in SUITES
        },
    )


def generate(cfg):
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert cfg == manifest["config"]
    for p, h in manifest["new_code_sha256"].items():
        assert file_hash(ROOT / p) == h, p
    mc = yaml.safe_load((ROOT / "configs/model.yaml").read_text())
    engine = Engine(cfg, mc["system_prompt"].strip(), "cpu")
    assert engine.identity == manifest["source_control_manifest"]["model"], (
        "Model/runtime differs from cached base"
    )
    stop = (
        datetime.fromisoformat(cfg["deadline_utc"]).timestamp() - cfg["reserve_seconds"]
    )

    def alarm(signum, frame):
        raise TimeoutError("Per-answer budget exceeded; no partial answer accepted")

    signal.signal(signal.SIGALRM, alarm)
    jobs = []
    # All cheap no-context cases are reused first, then interleave plant/garden to limit domain skew if interrupted.
    for suite in SUITES:
        byid = {r["id"]: r for r in read(OUT / f"{suite}__base.jsonl")}
        traces = {r["id"]: r for r in read(OUT / f"retrieval_{suite}.jsonl")}
        done = {r["id"] for r in read(OUT / f"{suite}__hybrid.jsonl")}
        for index, row in enumerate(read(OUT / f"input_{suite}.jsonl")):
            if row["id"] in done:
                continue
            t = traces[row["id"]]
            r = byid[row["id"]]
            if not t["hits"]:
                result = {
                    **r,
                    "variant": "hybrid",
                    "reuse": "identical_base_prompt",
                    "source_run": cfg["base_run"],
                    "seconds": 0.0,
                    "retrieval": [],
                }
                with (OUT / f"{suite}__hybrid.jsonl").open("a") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
            else:
                jobs.append((index, suite, r, t))
    jobs.sort(key=lambda x: (x[0], x[1]))
    failures = []
    for index, suite, r, t in jobs:
        remaining = stop - time.time()
        if remaining < 30:
            break
        stamp(stage="generation", current_id=r["id"], queued=len(jobs))
        signal.alarm(max(1, int(min(cfg["per_answer_timeout_seconds"], remaining))))
        try:
            answer = engine.answer(r["prompt"], t["hits"], r["id"])
            result = {**r, **answer, "variant": "hybrid", "reuse": None}
            with (OUT / f"{suite}__hybrid.jsonl").open("a") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
            print(
                "generated",
                suite,
                r["id"],
                round(answer["seconds"], 1),
                "seconds",
                flush=True,
            )
        except TimeoutError as e:
            failures.append({"id": r["id"], "suite": suite, "error": str(e)})
            save("generation_timeouts.json", failures)
            print("TIMEOUT", suite, r["id"], flush=True)
        finally:
            signal.alarm(0)
    save(
        "generation_coverage.json",
        {
            s: {
                "expected": len(read(OUT / f"input_{s}.jsonl")),
                "done": len(read(OUT / f"{s}__hybrid.jsonl")),
            }
            for s in SUITES
        },
    )


def evaluate(cfg):
    import jsonschema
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

    jc = yaml.safe_load((ROOT / "configs/judge.yaml").read_text())
    jc["cache_dir"] = str(OUT / "judge_cache")
    specs = yaml.safe_load((ROOT / "configs/dpo.yaml").read_text())["eval"][
        "pairwise_judges"
    ]
    protocol = {"absolute": jc, "pairwise": specs}
    if (OUT / "judge_protocol.json").exists():
        assert json.loads((OUT / "judge_protocol.json").read_text()) == protocol
    save("judge_protocol.json", protocol)
    judge = OpenRouterJudge(jc)
    for suite in ["plant", "garden"]:
        rows = read(OUT / f"{suite}__hybrid.jsonl")
        base = {r["id"]: r for r in read(OUT / f"judge_{suite}__base.jsonl")}
        path = OUT / f"judge_{suite}__hybrid.jsonl"
        done = {r["id"]: r for r in read(path)}
        for r in rows:
            if r.get("reuse") == "identical_base_prompt":
                done[r["id"]] = {
                    **r,
                    "judge": base[r["id"]]["judge"],
                    "judge_reuse": cfg["base_run"],
                }
        todo = [r for r in rows if r["id"] not in done]

        def work(r):
            j = judge.judge(r["prompt"], r["prediction"], r.get("reference"))
            if j.get("status") == "ok":
                try:
                    jsonschema.validate(j["scores"], JUDGE_SCHEMA)
                except jsonschema.ValidationError:
                    return {"status": "invalid_schema"}
            return j

        results = run_parallel(work, todo, 4, retries=2) if todo else []
        for r, j in zip(todo, results):
            if j:
                done[r["id"]] = {**r, "judge": j}
        write(path, list(done.values()))
    # Common matched IDs only. Missing cases remain explicitly incomplete, never scored as zeros.
    ids = set.intersection(
        *[
            {
                r["id"]
                for s in ["plant", "garden"]
                for r in read(OUT / f"judge_{s}__{v}.jsonl")
            }
            for v in ["base", "bm25", "hybrid"]
        ]
    )
    expected = sum(len(read(OUT / f"input_{s}.jsonl")) for s in ["plant", "garden"])
    metrics = {}
    generals = {}
    for variant in ["base", "bm25", "hybrid"]:
        rows = [
            r
            for s in ["plant", "garden"]
            for r in read(OUT / f"judge_{s}__{variant}.jsonl")
            if r["id"] in ids
        ]
        g = read(OUT / f"general__{variant}.jsonl")
        hids = {r["id"] for r in read(OUT / "general__hybrid.jsonl")}
        g = [r for r in g if r["id"] in hids]
        generals[variant] = [
            {**r, "correct": score_answer(r["prediction"], r["gold"], r["check"])}
            for r in g
        ]
        metrics[variant] = {
            "n": len(rows),
            "judge_mean": statistics.mean(r["judge"]["total"] for r in rows)
            if rows
            else None,
            "critical_count": sum(r["judge"]["scores"]["critical_error"] for r in rows),
            "autocheck": sum(
                check_no_invented_experience(r["prediction"]).passed for r in rows
            )
            / len(rows)
            if rows
            else None,
            "words_median": statistics.median(
                len(r["prediction"].split()) for r in rows
            )
            if rows
            else None,
            "general": aggregate_general(generals[variant]),
        }
    pairs = {}
    for spec in specs:
        j = make_pairwise_judge(spec, jc, OUT / "judge_cache")
        x = [
            r
            for s in ["plant", "garden"]
            for r in read(OUT / f"{s}__hybrid.jsonl")
            if r["id"] in ids
        ]
        y = [
            r
            for s in ["plant", "garden"]
            for r in read(OUT / f"{s}__base.jsonl")
            if r["id"] in ids
        ]
        path = OUT / f"pairwise_{spec['name']}.jsonl"
        # Identical strings are literal ties; no paid judge call can add information.
        old = {r["id"]: r for r in read(path)}
        ym = {r["id"]: r for r in y}
        for r in x:
            if r["prediction"] == ym[r["id"]]["prediction"] and r["id"] not in old:
                old[r["id"]] = {
                    "id": r["id"],
                    "x": "hybrid",
                    "y": "base",
                    "outcome": "tie",
                    "verdict_xy": {"winner": "tie", "rationale": "Identical text"},
                    "verdict_yx": {"winner": "tie", "rationale": "Identical text"},
                    "reuse": "identical_text",
                }
        write(path, list(old.values()))
        rows = pairwise_compare(j, x, y, path, ("hybrid", "base"), 4)
        pairs[spec["name"]] = {
            "n": len(rows),
            **(win_stats([r["outcome"] for r in rows]) if rows else {}),
            **order_stats(rows),
        }
        save("pairwise_summary.json", pairs)
    complete = (
        len(ids) == expected
        and len(generals["hybrid"]) == 80
        and all(v["n"] == expected for v in pairs.values())
    )
    passed = bool(
        complete
        and metrics["hybrid"]["judge_mean"] > metrics["base"]["judge_mean"]
        and metrics["base"]["general"]["accuracy"]
        - metrics["hybrid"]["general"]["accuracy"]
        <= 0.05 + 1e-9
        and metrics["hybrid"]["critical_count"] <= metrics["base"]["critical_count"]
    )
    result = {
        "scope": "fixed stratified DEV screening; no test or confirmatory claim",
        "expected_thematic": expected,
        "matched_ids": sorted(ids),
        "complete": complete,
        "metrics": metrics,
        "pairwise": pairs,
        "general_transitions": transition_counts(generals["base"], generals["hybrid"]),
        "screening_passed": passed,
        "project_model": "base_pending_independent_confirmation",
        "generation_coverage": json.loads(
            (OUT / "generation_coverage.json").read_text()
        ),
    }
    save("summary.json", result)


def report(cfg):
    summary = (
        json.loads((OUT / "summary.json").read_text())
        if (OUT / "summary.json").exists()
        else None
    )
    text = "# Гибридный RAG: срочная проверка на dev\n\n"
    text += "BM25 + BGE-small embeddings → RRF → MiniLM cross-encoder → relevance gate → до двух источников. Веса и декодирование Qwen сохранены.\n\n"
    text += "Фиксированная выборка: 12 plant + 12 garden; 80 general. Выбор по хешу ID и seed, без использования оценок. Test не запускался. Исходные base и BM25 ответы переиспользованы с проверкой происхождения. При пустом контексте переиспользуется идентичный ответ базы.\n\n"
    if summary:
        text += f"Полнота сокращённой проверки: **{summary['complete']}**. Dev screening пройден: **{summary['screening_passed']}**. Это не подтверждение выигрыша на test.\n\n"
        text += "| Вариант | N тематика | Судья /8 | Critical | General |\n|---|---:|---:|---:|---:|\n"
        for v, m in summary["metrics"].items():
            text += f"| {v} | {m['n']} | {m['judge_mean']} | {m['critical_count']} | {m['general']['accuracy']:.3f} ({m['general']['n']}) |\n"
        text += (
            "\n" + json.dumps(summary["pairwise"], ensure_ascii=False, indent=2) + "\n"
        )
    else:
        text += "Оценка не завершена. Результат не объявляется; сохранённые ответы доступны для продолжения.\n"
    text += "\nМодель проекта пока остаётся базой. Ограничения: малая выборка, ранее анализированный dev, изменены одновременно поиск/фильтр/инструкция; новая независимая проверка требуется. Пропуски по лимиту времени могут смещать результат, при неполном покрытии вывод не делается.\n"
    (OUT / "report.md").write_text(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["all", "prepare", "generate", "evaluate", "report"],
        default="all",
    )
    args = p.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True)
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(CFG.read_text())
    if args.stage != "all":
        globals()[args.stage](cfg)
        return
    lock = (OUT / ".pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = datetime.fromisoformat(cfg["deadline_utc"]).timestamp()
    stamp(
        state="running",
        stage="starting",
        pid=os.getpid(),
        deadline_utc=cfg["deadline_utc"],
    )
    try:
        for stage in ["prepare", "generate", "evaluate"]:
            stamp(stage=stage)
            reserve = cfg["reserve_seconds"] if stage != "evaluate" else 120
            timeout = max(1, deadline - time.time() - reserve)
            try:
                subprocess.run(
                    [sys.executable, __file__, "--stage", stage],
                    check=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                stamp(stage_timeout=stage)
                if stage == "prepare":
                    raise
                if stage == "generate":
                    save(
                        "generation_coverage.json",
                        {
                            s: {
                                "expected": len(read(OUT / f"input_{s}.jsonl")),
                                "done": len(read(OUT / f"{s}__hybrid.jsonl")),
                            }
                            for s in SUITES
                        },
                    )
        report(cfg)
        complete = (OUT / "summary.json").exists() and json.loads(
            (OUT / "summary.json").read_text()
        )["complete"]
        stamp(state="finished" if complete else "partial", stage="complete")
    except Exception as exc:
        stamp(state="failed", error=str(exc))
        report(cfg)
        raise


if __name__ == "__main__":
    main()
