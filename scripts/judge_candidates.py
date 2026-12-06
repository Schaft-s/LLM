#!/usr/bin/env python3
"""Score every sampled candidate with the preference judge (pointwise, with the forum answer as orientation).

  python scripts/judge_candidates.py --data-dir data/dpo
Resumable through the judge cache; rewrites candidates_judged.jsonl each run.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_jsonl import read_jsonl, write_jsonl
from src.data.preference import PreferenceJudge, sample_checks
from src.eval.parallel import run_parallel
from src.train.sft_qlora import load_yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dpo-config", default=str(ROOT / "configs/dpo.yaml"))
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    cfg = load_yaml(args.dpo_config)
    jcfg = dict(cfg["preference_judge"])
    data = Path(args.data_dir)
    jcfg["cache_dir"] = str(data / "judge_cache")
    judge = PreferenceJudge(jcfg)

    rows = read_jsonl(data / cfg["files"]["candidates"])
    jobs = [(ri, si) for ri, r in enumerate(rows) for si in range(len(r["samples"]))]
    print(f"judging {len(jobs)} samples of {len(rows)} prompts with {jcfg['model']}")

    def one(job):
        ri, si = job
        r = rows[ri]
        return judge.judge(r["prompt"], r["samples"][si]["text"], r["reference"])

    results = run_parallel(one, jobs, jcfg["workers"])
    cost = 0.0
    for (ri, si), res in zip(jobs, results):
        s = rows[ri]["samples"][si]
        s["checks"] = sample_checks(s["text"])
        s["judge"] = None if res is None else {"scores": res["scores"], "total": res["total"], "model": res.get("model")}
        cost += float(((res or {}).get("usage") or {}).get("cost") or 0.0)
    write_jsonl(data / cfg["files"]["candidates_judged"], rows)

    ok = [s for r in rows for s in r["samples"] if s["judge"]]
    print(
        f"ok {len(ok)}/{len(jobs)}  mean total {statistics.mean(s['judge']['total'] for s in ok):.2f}  "
        f"critical {statistics.mean(s['judge']['scores']['critical_error'] for s in ok):.2f}  "
        f"truncated {statistics.mean(s['truncated'] for s in ok):.2f}  "
        f"looping {1 - statistics.mean(s['checks']['no_loop'] for s in ok):.2f}  cost ${cost:.2f} (all verdicts, incl. cached)"
    )


if __name__ == "__main__":
    main()
