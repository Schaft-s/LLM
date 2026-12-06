#!/usr/bin/env python3
"""DPO training curves for all sweep runs: loss, reward margins/accuracies, chosen vs rejected rewards and logps.

  python scripts/plot_dpo_curves.py --runs-root .../rk2_dpo/runs --out-dir .../rk2_dpo/eval/plots
Also writes dpo_curves_summary.json (last train window, every eval point, runtime) next to the plot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train.sft_qlora import load_yaml

KEYS = ("loss", "rewards/chosen", "rewards/rejected", "rewards/margins", "rewards/accuracies", "logps/chosen",
        "logps/rejected")


def series(hist: list[dict], key: str) -> tuple[list[int], list[float]]:
    pts = [(h["step"], h[key]) for h in hist if key in h]
    return ([s for s, _ in pts], [v for _, v in pts]) if pts else ([], [])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dpo-config", default=str(ROOT / "configs/dpo.yaml"))
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r["name"] for r in load_yaml(args.dpo_config)["dpo"]["runs"]]
    hists, summary = {}, {}
    for name in runs:
        f = Path(args.runs_root) / name / "trainer_state.json"
        if not f.exists():
            continue
        hist = json.loads(f.read_text())["log_history"]
        hists[name] = hist
        train = [h for h in hist if "loss" in h and "eval_loss" not in h]
        info_f = f.parent / "dpo_run_info.json"
        summary[name] = {
            "last_train_window": {k: sum(h[k] for h in train[-3:]) / len(train[-3:]) for k in KEYS if train and k in train[-1]},
            "eval": [{k: h[k] for k in h if k.startswith("eval_") or k == "step"} for h in hist if "eval_loss" in h],
            "info": json.loads(info_f.read_text()) if info_f.exists() else None,
        }
    if not hists:
        print("no trainer_state.json found")
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    panels = [
        (axes[0, 0], "loss", "DPO loss (eval: markers)"),
        (axes[0, 1], "rewards/margins", "reward margin chosen - rejected"),
        (axes[0, 2], "rewards/accuracies", "reward accuracy (chosen > rejected)"),
    ]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (name, hist) in enumerate(hists.items()):
        c = colors[i % len(colors)]
        for ax, key, title in panels:
            ax.plot(*series(hist, key), color=c, alpha=0.6, label=f"{name} train")
            ax.plot(*series(hist, f"eval_{key}"), "s--", color=c, label=f"{name} eval")
            ax.set_title(title)
        ax = axes[1, 0]
        ax.plot(*series(hist, "rewards/chosen"), color=c, label=f"{name} chosen")
        ax.plot(*series(hist, "rewards/rejected"), ":", color=c, label=f"{name} rejected")
        ax.set_title("implicit reward, train (beta * log-ratio)")
        ax = axes[1, 1]
        ax.plot(*series(hist, "logps/chosen"), color=c, label=f"{name} chosen")
        ax.plot(*series(hist, "logps/rejected"), ":", color=c, label=f"{name} rejected")
        ax.set_title("policy log-prob of completions, train")
        ax = axes[1, 2]
        ax.plot(*series(hist, "eval_rewards/chosen"), "s-", color=c, label=f"{name} chosen")
        ax.plot(*series(hist, "eval_rewards/rejected"), "o:", color=c, label=f"{name} rejected")
        ax.set_title("implicit reward, eval pairs")
    for ax in axes.flat:
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    fig.tight_layout()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "dpo_curves.png", dpi=120)
    (out / "dpo_curves_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"plots → {out / 'dpo_curves.png'}")


if __name__ == "__main__":
    main()
