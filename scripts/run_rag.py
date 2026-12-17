#!/usr/bin/env python3
"""Resumable paired base/RAG generation; test requires a complete dev decision."""

import argparse
import fcntl
import importlib.metadata
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from src.rag.retrieval import read, digest, Retriever
from src.rag.inference import Engine, file_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/rag_cpu_v1")
    p.add_argument("--backend", choices=["cpu", "t4"], default="cpu")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--question", help="Single English demo question, no eval labels used"
    )
    args = p.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(Path("configs/rag.yaml").read_text())
    mc = yaml.safe_load(Path("configs/model.yaml").read_text())
    ev = yaml.safe_load(Path("configs/eval.yaml").read_text())
    docs = read(cfg["corpus"])
    if not docs:
        raise SystemExit("Run scripts/prepare_rag.py first")
    retriever = Retriever(docs, cfg["retrieval"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".generation.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another generator is already writing to this run directory")
    if args.split == "test" and not args.question:
        decision = out / "decision_dev.json"
        if not decision.exists() or not json.loads(decision.read_text()).get(
            "complete"
        ):
            raise SystemExit(
                "Run full dev generation and evaluation first; test is locked."
            )
    engine = Engine(cfg, mc["system_prompt"].strip(), args.backend)
    manifest = dict(
        config=cfg,
        system_prompt=mc["system_prompt"].strip(),
        model=engine.identity,
        corpus_hash=digest(docs),
        suite_hashes={
            k: file_hash(v) for k, v in ev["paths"].items() if k != "outputs_dir"
        },
        code_hashes={
            str(f): file_hash(f) for f in sorted(Path("src/rag").glob("*.py"))
        },
        runner_hash=file_hash(__file__),
        packages={
            n: importlib.metadata.version(n)
            for n in (
                ["llama-cpp-python", "numpy"]
                if args.backend == "cpu"
                else ["transformers", "torch", "bitsandbytes", "peft"]
            )
        },
    )
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise SystemExit("Configuration/code/data/runtime changed; use a NEW --out-dir")
    mp.write_text(json.dumps(manifest, indent=2))
    suites = ["demo"] if args.question else ["plant", "garden", "general"]
    for suite in suites:
        rows = (
            [
                {
                    "id": "demo-" + digest(args.question)[:12],
                    "messages": [{"content": args.question}],
                }
            ]
            if args.question
            else read(ev["paths"][f"{suite}_{args.split}"])
        )
        if args.limit is not None:
            rows = rows[: args.limit]
        for variant in ["base", "rag"]:
            path = out / f"{suite}_{args.split}__{variant}.jsonl"
            previous = read(path)
            done = {r["id"] for r in previous}
            if len(previous) != len(done):
                raise ValueError("Duplicate output IDs")
            with path.open("a") as f:
                for r in rows:
                    if r["id"] in done:
                        continue
                    q = r["messages"][0]["content"].strip()
                    hits = retriever.search(q) if variant == "rag" else []
                    result = engine.answer(q, hits, r["id"])
                    row = dict(id=r["id"], prompt=q, variant=variant, **result)
                    if suite in ("plant", "garden"):
                        row["reference"] = r["messages"][1]["content"]
                    if suite == "general":
                        row.update({k: r[k] for k in ("gold", "check", "category")})
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(
                        f"{suite}/{variant} {r['id']}: {result['output_tokens']} tokens, {result['seconds']:.1f}s, {len(result['retrieval'])} sources",
                        flush=True,
                    )
                    if args.question:
                        print(result["prediction"], flush=True)
                        for i, hit in enumerate(result["retrieval"], 1):
                            print(f"[{i}] {hit['source_urls'][-1]}", flush=True)
    print("Generation saved:", out)


if __name__ == "__main__":
    main()
