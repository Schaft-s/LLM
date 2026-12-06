#!/usr/bin/env python3
"""RK2 evaluation: base vs SFT (S2) vs DPO runs on plant + garden + general, selection, test, pairwise win rates.

Base and SFT rows are copied from configs/dpo.yaml eval.reuse_dir (same model object, prompt, decoding,
seeds) and not regenerated. Resumable like scripts/run_eval_pipeline.py: point --out-dir at Google Drive.

  python scripts/run_dpo_eval.py --out-dir .../rk2_dpo/eval --sft-adapter .../s2_sft_v2 --dpo-root .../rk2_dpo/runs

Phases: baseline samples -> dev (base, sft, every DPO run) -> selection -> test (base, sft, selected)
-> pairwise (DPO vs SFT / base, both orders, two judges) -> summary.json / summary.md / plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_eval_pipeline import (
    JUDGE_DIMS,
    PLANT_SUITES,
    Runner,
    build_suite,
    evaluate_split,
    log,
    make_plots,
    passes_rule,
    read_done,
    run_generation,
)
from src.data.io_jsonl import read_jsonl, write_jsonl
from src.eval.pairwise_judge import make_pairwise_judge, order_stats, pairwise_compare, win_stats
from src.eval.style import style_metrics
from src.train.sft_qlora import load_yaml


def check_reuse_configs(reuse_dir: Path, current: dict[str, dict]) -> list[str]:
    return [name for name, cfg in current.items() if load_yaml(reuse_dir / "configs" / name) != cfg]


def copy_reused(reuse_dir: Path, out: Path, mapping: dict[str, str]) -> None:
    for src, dst in mapping.items():
        for f in sorted(reuse_dir.glob(f"*__{src}.jsonl")):
            target = out / f.name.replace(f"__{src}.jsonl", f"__{dst}.jsonl")
            if not target.exists():
                write_jsonl(target, [{**r, "variant": dst} for r in read_jsonl(f)])
                log(f"  reused {f.name} → {target.name}")


def answers(out: Path, split: str, variant: str) -> list[dict]:
    return [r for s in PLANT_SUITES for r in read_done(out / f"{s}_{split}__{variant}.jsonl")]


def write_summary(out: Path, s: dict) -> None:
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    nan = float("nan")
    L = ["# RK2 eval summary: SFT vs DPO\n", f"Selected DPO run: **{s.get('selected', 'pending')}**\n"]
    if s.get("hypothesis"):
        L.append(f"Hypothesis (test, DPO beats SFT pairwise): **{s['hypothesis']['verdict']}**\n")
    if s.get("decisions"):
        L += ["\n## DPO runs (dev)\n", "| run | beta | lr | general acc | drop vs base, pp | judge all | critical "
              "| win rate vs SFT | guard | RK1 rule vs base |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for d in s["decisions"]:
            L.append(f"| {d['variant']} | {d['beta']} | {d['learning_rate']} | {d['general_acc']:.3f} | "
                     f"{d['general_drop_pp']:.2f} | {d['judge_mean']:.2f} | {d['critical']:.2f} | "
                     f"{d.get('win_rate_vs_sft', nan):.2f} | {d['guard_ok']} | {d['rk1_rule_pass']} |")
    for split in ("dev", "test"):
        block = s["results"].get(split)
        if not block:
            continue
        L += [f"\n## {split}\n", "| variant | general acc | no invented exp | judge plant | judge garden | judge all "
              "| critical | " + " | ".join(JUDGE_DIMS) + " | words | loop | list | question |",
              "|---|" + "---:|" * (11 + len(JUDGE_DIMS))]
        for v, r in block.items():
            j, st = r.get("judge", {}), r.get("style", {})
            pd = j.get("per_dim", {})
            L.append(
                f"| {v} | {r['general']['accuracy']:.3f} | {r['autocheck']['pass_rate']:.2f} | "
                f"{r.get('judge_plant', {}).get('mean_total', nan):.2f} | "
                f"{r.get('judge_garden', {}).get('mean_total', nan):.2f} | {j.get('mean_total', nan):.2f} | "
                f"{j.get('critical_error_rate', nan):.2f} | " + " | ".join(f"{pd.get(d, nan):.2f}" for d in JUDGE_DIMS)
                + f" | {st.get('words_median', nan):.0f} | {st.get('loop_rate', nan):.2f} | {st.get('list_rate', nan):.2f}"
                f" | {st.get('question_rate', nan):.2f} |"
            )
    if s.get("pairwise"):
        L += ["\n## Pairwise (plant + garden, both orders)\n", "| comparison | judge | W / T / L | win rate | 95% CI "
              "| sign p | first-pos rate | order consistency |", "|---|---|---|---:|---|---:|---:|---:|"]
        for comp, by_j in s["pairwise"].items():
            for jn, w in by_j.items():
                L.append(f"| {comp} | {jn} | {w['wins']} / {w['ties']} / {w['losses']} | {w['win_rate']:.3f} | "
                         f"[{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}] | {w['sign_test_p']:.2g} | "
                         f"{w['first_position_rate']:.2f} | {w['order_consistency']:.2f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_win_rates(out: Path, s: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = [(f"{c} [{j}]", w) for c, by_j in s.get("pairwise", {}).items() for j, w in by_j.items()]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(items) + 1))
    for i, (label, w) in enumerate(items):
        lo, hi = w["ci95"]
        ax.barh(i, w["win_rate"], color="tab:green" if lo > 0.5 else "tab:red" if hi < 0.5 else "tab:gray")
        ax.plot([lo, hi], [i, i], color="black")
    ax.axvline(0.5, color="black", ls="--", lw=1)
    ax.set_yticks(range(len(items)), [l for l, _ in items], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("win rate of the first model (ties = 0.5), 95% bootstrap CI")
    fig.tight_layout()
    (out / "plots").mkdir(exist_ok=True)
    fig.savefig(out / "plots" / "pairwise_win_rates.png", dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sft-adapter", required=True)
    p.add_argument("--dpo-root", required=True, help="dir with one adapter subdir per DPO run")
    p.add_argument("--model-config", default=str(ROOT / "configs/model.yaml"))
    p.add_argument("--dpo-config", default=str(ROOT / "configs/dpo.yaml"))
    p.add_argument("--limit", type=int, default=None, help="rows per suite (smoke only)")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--no-pairwise", action="store_true")
    p.add_argument("--allow-config-mismatch", action="store_true", help="smoke only: reuse rows from another model")
    args = p.parse_args()

    from dotenv import load_dotenv

    from src.eval.openrouter_judge import OpenRouterJudge

    load_dotenv(ROOT / ".env")
    cfg = load_yaml(args.dpo_config)
    ecfg = cfg["eval"]
    eval_cfg = load_yaml(ROOT / "configs/eval.yaml")
    model_cfg = load_yaml(args.model_config)
    jcfg = load_yaml(ROOT / "configs/judge.yaml")
    reuse_dir = ROOT / ecfg["reuse_dir"]
    mismatch = check_reuse_configs(reuse_dir, {"model.yaml": model_cfg, "eval.yaml": eval_cfg, "judge.yaml": jcfg})
    if mismatch and not args.allow_config_mismatch:
        raise SystemExit(f"{reuse_dir}/configs differs from current configs: {mismatch}; reused rows not comparable")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    copy_reused(reuse_dir, out, ecfg["reuse_variants"])

    judge = OpenRouterJudge({**jcfg, "cache_dir": str(out / "judge_cache")})

    run_cfg = {r["name"]: r for r in cfg["dpo"]["runs"]}
    runs = [n for n in run_cfg if (Path(args.dpo_root) / n / "adapter_model.safetensors").exists()]
    if not runs:
        raise SystemExit(f"no DPO adapters under {args.dpo_root}")
    adapters = {"sft": Path(args.sft_adapter), **{n: Path(args.dpo_root) / n for n in runs}}
    log(f"DPO runs: {runs}")
    runner = Runner(model_cfg, adapters, ecfg["batch_size"], int(eval_cfg.get("seed", 42)))
    s: dict[str, Any] = {
        "model_id": model_cfg["model_id"],
        "generation": model_cfg.get("generation"),
        "judge_model": jcfg["model"],
        "sft_adapter": args.sft_adapter,
        "dpo_runs": {n: run_cfg[n] for n in runs},
        "limit": args.limit,
        "results": {},
        "decisions": [],
        "pairwise": {},
    }

    def evaluate(variant: str, split: str) -> dict:
        r = evaluate_split(runner, judge, variant, split, eval_cfg, out, args.limit, s["results"])
        r["style"] = style_metrics([a["prediction"] for a in answers(out, split, variant)])
        write_summary(out, s)
        return r

    log("== baseline samples")
    bl = build_suite("baseline", "", eval_cfg)
    for v in ["base", "sft", *runs]:
        run_generation(runner, v, bl, out / f"baseline_samples__{v}.jsonl", None)

    base_dev = evaluate("base", "dev")
    evaluate("sft", "dev")
    max_drop = float(ecfg["max_general_dev_drop_pp"])
    for n in runs:
        r = evaluate(n, "dev")
        rk1_ok, detail = passes_rule(base_dev, r, max_drop)
        s["decisions"].append({
            "variant": n, "beta": run_cfg[n]["beta"], "learning_rate": run_cfg[n]["learning_rate"],
            "general_acc": r["general"]["accuracy"], "general_drop_pp": detail["general_drop_pp"],
            "judge_mean": r["judge"]["mean_total"], "critical": r["judge"]["critical_error_rate"],
            "guard_ok": detail["general_ok"], "rk1_rule_pass": rk1_ok,
        })
    eligible = [(i, d) for i, d in enumerate(s["decisions"]) if d["guard_ok"]]
    s["selected"] = max(eligible, key=lambda x: (x[1]["judge_mean"], -x[0]))[1]["variant"] if eligible else None
    write_summary(out, s)
    log(f"selected DPO run: {s['selected']}")
    sel = s["selected"]

    if sel and not args.skip_test:
        for v in ["base", "sft", sel]:
            evaluate(v, "test")

    if not args.no_pairwise:
        pj = {spec["name"]: make_pairwise_judge(spec, jcfg, out / "judge_cache") for spec in ecfg["pairwise_judges"]}
        main_j = ecfg["pairwise_judges"][0]["name"]
        (out / "pairwise").mkdir(exist_ok=True)
        comps = [("dev", n, "sft", [main_j]) for n in runs if n != sel]
        if sel:
            for split in ["dev"] + ([] if args.skip_test else ["test"]):
                comps += [(split, sel, "sft", list(pj)), (split, sel, "base", list(pj))]
        for split, x, y, judges in comps:
            for jn in judges:
                log(f"== pairwise {split}: {x} vs {y} [{jn}]")
                rows = pairwise_compare(pj[jn], answers(out, split, x), answers(out, split, y),
                                        out / "pairwise" / f"{jn}_{split}__{x}_vs_{y}.jsonl", (x, y),
                                        ecfg["pairwise_workers"])
                s["pairwise"].setdefault(f"{split}: {x} vs {y}", {})[jn] = {
                    **win_stats([r["outcome"] for r in rows], ecfg["bootstrap"]), **order_stats(rows)}
                write_summary(out, s)
        for d in s["decisions"]:
            w = s["pairwise"].get(f"dev: {d['variant']} vs sft", {}).get(main_j)
            if w:
                d["win_rate_vs_sft"] = w["win_rate"]
        test_main = s["pairwise"].get(f"test: {sel} vs sft", {})
        if len(test_main) == len(pj):
            w1, others = test_main[main_j], [w for jn, w in test_main.items() if jn != main_j]
            ok = w1["ci95"][0] > 0.5 and all(w["win_rate"] > 0.5 for w in others)
            s["hypothesis"] = {"verdict": "confirmed" if ok else "not confirmed", "main_judge": main_j}

    make_plots(out, s, out)
    plot_win_rates(out, s)
    write_summary(out, s)
    log(f"DONE selected={sel} → {out}/summary.md")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
