#!/usr/bin/env python3
"""Per-item comparison of two eval variants (default: selected DPO run vs SFT) for the qualitative part of RK2.

Reads the files written by scripts/run_dpo_eval.py and writes analysis.json + analysis.md to the eval dir:
judge-score transitions, fixed / introduced critical errors, loops and invented experience, general-suite
transitions, length vs pairwise outcome, and example answers (baseline prompts, largest gains, largest losses,
critical errors). With --pairs-dir it also samples preference pairs for the report.

  python scripts/analyze_dpo.py --eval-dir results/eval_dpo --pairs-dir data/dpo
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_eval_pipeline import JUDGE_DIMS, PLANT_SUITES, read_done
from src.data.io_jsonl import read_jsonl
from src.eval.score import score_answer, transition_counts
from src.eval.style import answer_style


def load_judged(d: Path, split: str, v: str) -> dict[str, dict]:
    rows = {}
    for s in PLANT_SUITES:
        for r in read_done(d / f"judge_{s}_{split}__{v}.jsonl"):
            if r.get("judge", {}).get("status") == "ok":
                rows[r["id"]] = {**r, "suite": s, "style": answer_style(r["prediction"])}
    return rows


def flag_moves(pairs: list[tuple[dict, dict]], get) -> dict[str, int]:
    old = [bool(get(b)) for b, _ in pairs]
    new = [bool(get(a)) for _, a in pairs]
    return {
        "b_rate": round(sum(old) / max(1, len(old)), 3),
        "a_rate": round(sum(new) / max(1, len(new)), 3),
        "fixed": sum(o and not n for o, n in zip(old, new)),
        "introduced": sum(n and not o for o, n in zip(old, new)),
    }


def critical(r: dict) -> bool:
    return bool(r["judge"]["scores"]["critical_error"])


def plant_analysis(a: dict[str, dict], b: dict[str, dict]) -> tuple[dict, list[tuple[dict, dict]]]:
    pairs = [(b[i], a[i]) for i in sorted(set(a) & set(b))]
    deltas = [x["judge"]["total"] - y["judge"]["total"] for y, x in pairs]
    by_suite = {}
    for s in PLANT_SUITES:
        ds = [x["judge"]["total"] - y["judge"]["total"] for y, x in pairs if y["suite"] == s]
        if ds:
            by_suite[s] = {"n": len(ds), "mean_delta": round(sum(ds) / len(ds), 3)}
    res = {
        "n": len(pairs),
        "better": sum(d > 0 for d in deltas),
        "same": sum(d == 0 for d in deltas),
        "worse": sum(d < 0 for d in deltas),
        "mean_delta": round(sum(deltas) / max(1, len(deltas)), 3),
        "by_suite": by_suite,
        "dim_delta": {
            d: round(sum(x["judge"]["scores"][d] - y["judge"]["scores"][d] for y, x in pairs) / max(1, len(pairs)), 3)
            for d in JUDGE_DIMS
        },
        "critical": flag_moves(pairs, critical),
        "loop": flag_moves(pairs, lambda r: r["style"]["loop"]),
        "invented_experience": flag_moves(pairs, lambda r: r["style"]["invented_experience"]),
        "words_median": {
            "b": statistics.median(y["style"]["words"] for y, _ in pairs) if pairs else None,
            "a": statistics.median(x["style"]["words"] for _, x in pairs) if pairs else None,
        },
    }
    return res, pairs


def length_vs_outcome(rows: list[dict], a: dict[str, dict], b: dict[str, dict]) -> dict:
    decisive = [r for r in rows if r["outcome"] in ("X", "Y") and r["id"] in a and r["id"] in b]
    winner_longer = 0
    for r in decisive:
        wa, wb = a[r["id"]]["style"]["words"], b[r["id"]]["style"]["words"]
        winner_longer += (wa > wb) if r["outcome"] == "X" else (wb > wa)
    return {"n_decisive": len(decisive), "winner_longer_share": round(winner_longer / max(1, len(decisive)), 3)}


def general_analysis(d: Path, split: str, a: str, b: str) -> dict:
    def scored(v):
        return [{**r, "correct": score_answer(r["prediction"], r["gold"], r["check"])}
                for r in read_done(d / f"general_{split}__{v}.jsonl")]

    ra, rb = scored(a), scored(b)
    if not ra or not rb:
        return {}
    cats = sorted({r["category"] for r in rb})
    acc = lambda rows, c: round(sum(r["correct"] for r in rows if r["category"] == c)  # noqa: E731
                                / max(1, sum(r["category"] == c for r in rows)), 3)
    return {
        "transitions_b_to_a": transition_counts(rb, ra),
        "per_category": {c: {"b": acc(rb, c), "a": acc(ra, c)} for c in cats},
    }


def clip(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + " […]"


def quote(text: str) -> str:
    return "\n".join("> " + line if line else ">" for line in text.splitlines())


def example_md(title: str, y: dict, x: dict, names: tuple[str, str], max_chars: int) -> list[str]:
    a, b = names
    L = [f"#### {title}: `{x['id']}` ({x['suite']})\n", "**Question**\n", quote(clip(x["prompt"], max_chars)) + "\n"]
    for name, r in ((b, y), (a, x)):
        j = r["judge"]["scores"]
        L += [f"**{name}** — judge {r['judge']['total']}/8, critical={j['critical_error']}, "
              f"{r['style']['words']} words\n", quote(clip(r["prediction"], max_chars)) + "\n",
              f"*Judge:* {j['rationale']}\n"]
    return L


def pair_md(p: dict, max_chars: int) -> list[str]:
    m = p["metadata"]
    flags = [k.removeprefix("rejected_") for k in ("rejected_critical", "rejected_truncated", "rejected_loop",
                                                   "rejected_invented_experience") if m.get(k)]
    return [
        f"#### `{p['id']}` ({m['domain']}), chosen {m['chosen_total']}/8 vs rejected {m['rejected_total']}/8"
        + (f", rejected flags: {', '.join(flags)}" if flags else "") + "\n",
        "**Prompt**\n", quote(clip(p["prompt"][-1]["content"], max_chars)) + "\n",
        "**Chosen**\n", quote(clip(p["chosen"][0]["content"], max_chars)) + "\n", f"*Judge:* {m['chosen_rationale']}\n",
        "**Rejected**\n", quote(clip(p["rejected"][0]["content"], max_chars)) + "\n",
        f"*Judge:* {m['rejected_rationale']}\n",
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--a", default=None, help="new variant (default: summary.json selected)")
    p.add_argument("--b", default="sft", help="reference variant")
    p.add_argument("--splits", nargs="+", default=["dev", "test"])
    p.add_argument("--example-split", default="test")
    p.add_argument("--judge", default=None, help="pairwise judge name for length analysis (default: first found)")
    p.add_argument("--pairs-dir", default=None, help="dir with preference_train.jsonl")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-chars", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    d = Path(args.eval_dir)
    a = args.a or json.loads((d / "summary.json").read_text())["selected"]
    if not a:
        raise SystemExit("no selected variant in summary.json; pass --a")
    b = args.b
    out: dict = {"a": a, "b": b, "splits": {}}
    md = [f"# Per-item analysis: {a} vs {b}\n",
          "Transitions are counted per question; `b` is the reference variant, `a` the new one.\n"]

    example_pairs = []
    for split in args.splits:
        ja, jb = load_judged(d, split, a), load_judged(d, split, b)
        if not ja or not jb:
            continue
        res, pairs = plant_analysis(ja, jb)
        pw_files = sorted((d / "pairwise").glob(f"{args.judge or '*'}_{split}__{a}_vs_{b}.jsonl"))
        if pw_files:
            res["length_vs_pairwise"] = {f.name.split("_")[0]: length_vs_outcome(read_jsonl(f), ja, jb)
                                         for f in pw_files}
        res["general"] = general_analysis(d, split, a, b)
        out["splits"][split] = res
        if split == args.example_split:
            example_pairs = pairs
        md += [f"\n## {split}\n", "```json", json.dumps(res, indent=1), "```\n"]

    k, mc = args.k, args.max_chars
    if example_pairs:
        md.append(f"\n## Examples ({args.example_split})\n")
        bl_a = {r["id"]: r for r in read_done(d / f"baseline_samples__{a}.jsonl")}
        bl_b = {r["id"]: r for r in read_done(d / f"baseline_samples__{b}.jsonl")}
        if bl_a and bl_b:
            md.append("### Fixed baseline prompts\n")
            for i in sorted(set(bl_a) & set(bl_b)):
                md += [f"#### `{i}`\n", quote(bl_a[i]["prompt"]) + "\n",
                       f"**{b}**\n", quote(clip(bl_b[i]["prediction"], mc)) + "\n",
                       f"**{a}**\n", quote(clip(bl_a[i]["prediction"], mc)) + "\n"]
        delta = lambda yx: yx[1]["judge"]["total"] - yx[0]["judge"]["total"]  # noqa: E731
        ranked = sorted(example_pairs, key=lambda yx: (delta(yx), yx[1]["id"]))
        md.append(f"### Largest judge gains ({a} − {b})\n")
        for y, x in [yx for yx in ranked[::-1] if delta(yx) > 0][:k]:
            md += example_md(f"{delta((y, x)):+d}", y, x, (a, b), mc)
        md.append(f"### Largest judge losses ({a} − {b})\n")
        for y, x in [yx for yx in ranked if delta(yx) < 0][:k]:
            md += example_md(f"{delta((y, x)):+d}", y, x, (a, b), mc)
        crit = [(y, x) for y, x in example_pairs if critical(y) or critical(x)]
        md.append(f"### Critical errors ({len(crit)} questions where either answer is flagged)\n")
        for y, x in crit[:k]:
            tag = "fixed" if critical(y) and not critical(x) else "introduced" if critical(x) and not critical(y) else "both"
            md += example_md(f"critical {tag}", y, x, (a, b), mc)

    if args.pairs_dir:
        pairs = read_jsonl(Path(args.pairs_dir) / "preference_train.jsonl")
        rng = random.Random(args.seed)
        picks = {
            "random": rng.sample(pairs, min(k, len(pairs))),
            "rejected has critical error": [q for q in pairs if q["metadata"]["rejected_critical"]][:k],
            "rejected loops": [q for q in pairs if q["metadata"]["rejected_loop"]][:k],
        }
        md.append("\n## Preference pair examples (train)\n")
        for title, qs in picks.items():
            if not qs:
                continue
            md.append(f"### {title}\n")
            for q in qs:
                md += pair_md(q, mc)

    (d / "analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(f"→ {d / 'analysis.md'}")


if __name__ == "__main__":
    main()
