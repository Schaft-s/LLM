#!/usr/bin/env python3
"""Run the frozen final experiment through dev, test and material generation."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/rag_cpu_v1")
    p.add_argument("--backend", choices=["cpu", "t4"], default="cpu")
    p.add_argument("--pdf", action="store_true")
    a = p.parse_args()
    os.chdir(ROOT)
    from dotenv import load_dotenv

    load_dotenv(".env")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY in .env or the environment first")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".pipeline.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This experiment is already running")
    status = {"pid": os.getpid(), "backend": a.backend, "state": "running"}

    def update(**fields):
        status.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
        temporary = out / "status.json.tmp"
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(out / "status.json")

    def run(*args):
        update(command=list(args))
        subprocess.run([sys.executable, *args], check=True)

    try:
        run("scripts/prepare_rag.py")
        for split in ("dev", "test"):
            update(stage=f"{split}_generation")
            run(
                "scripts/run_rag.py",
                "--out-dir",
                a.out_dir,
                "--backend",
                a.backend,
                "--split",
                split,
            )
            update(stage=f"{split}_evaluation")
            run(
                "scripts/evaluate_rag.py",
                "--out-dir",
                a.out_dir,
                "--split",
                split,
                "--judge",
            )
            dec = json.loads((out / f"decision_{split}.json").read_text())
            if not dec["complete"]:
                raise RuntimeError(
                    f"Incomplete {split}; fix failed calls then rerun. No final conclusion."
                )
        update(stage="materials")
        run(
            "scripts/build_final_materials.py",
            "--run-dir",
            a.out_dir,
            *(["--pdf"] if a.pdf else []),
        )
        update(state="finished", stage="complete")
    except Exception as exc:
        update(state="failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
