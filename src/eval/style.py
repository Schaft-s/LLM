"""Surface statistics of free-form answers (length, lists, loops, questions, hedging)."""

from __future__ import annotations

import re
import statistics

from src.eval.checkers import check_no_invented_experience, check_no_loop

LIST_LINE_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+\S")
HEDGE_RE = re.compile(
    r"\b(?:hard to say|difficult to (?:say|tell|know)|without (?:more|further|additional) (?:information|details)|"
    r"(?:could|can|may|might) (?:also )?be (?:due to|caused by|a sign)|it depends|depends on|not sure|uncertain|"
    r"if you (?:can|could) (?:share|provide|tell)|could you (?:share|tell|provide|clarify)|can you (?:share|tell|confirm))\b",
    re.I,
)


def answer_style(text: str) -> dict[str, float | bool]:
    t = text or ""
    return {
        "words": len(t.split()),
        "list": len(LIST_LINE_RE.findall(t)) >= 2,
        "loop": not check_no_loop(t).passed,
        "question": "?" in t,
        "hedge": bool(HEDGE_RE.search(t)),
        "invented_experience": not check_no_invented_experience(t).passed,
    }


def style_metrics(texts: list[str]) -> dict[str, float]:
    s = [answer_style(t) for t in texts]
    if not s:
        return {}
    rate = lambda k: round(sum(bool(x[k]) for x in s) / len(s), 3)  # noqa: E731
    return {
        "n": len(s),
        "words_median": statistics.median(x["words"] for x in s),
        "list_rate": rate("list"),
        "loop_rate": rate("loop"),
        "question_rate": rate("question"),
        "hedge_rate": rate("hedge"),
        "invented_experience_rate": rate("invented_experience"),
    }
