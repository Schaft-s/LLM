"""Deterministic BM25; no embedding downloads or evaluation-label routing."""

from __future__ import annotations
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

STOP = set(
    "a an the is are was were be been being i my me we our you your it its this that these those to of for in on at by with from and or but if as do does did can could would should what how why when where which have has had not no so than then about into will".split()
)


def tokens(text):
    return [
        t for t in re.findall(r"[a-z]+", text.lower()) if len(t) > 2 and t not in STOP
    ]


def normalized(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read(path):
    p = Path(path)
    return (
        [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        if p.exists()
        else []
    )


def write(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def build_corpus(train, metadata, heldout, cfg):
    excluded = {r["group_id"] for r in heldout}
    questions = {normalized(r["messages"][0]["content"]) for r in heldout}
    answers = {
        normalized(r["messages"][1]["content"])
        for r in heldout
        if len(r["messages"]) > 1
    }
    hold_tokens = [set(tokens(r["messages"][0]["content"])) for r in heldout]
    meta = {r["id"]: r["metadata"] for r in metadata}
    docs, removed = [], []
    for r in train:
        q, a = [m["content"] for m in r["messages"]]
        qt = set(tokens(q))
        # Near duplicates are excluded without looking at model scores.
        near = any(len(qt & ht) / max(1, len(qt | ht)) >= 0.85 for ht in hold_tokens)
        if (
            r["group_id"] in excluded
            or normalized(q) in questions
            or normalized(a) in answers
            or near
        ):
            removed.append(r["id"])
            continue
        m = meta[r["id"]]
        words = a.split()
        stride = cfg["chunk_words"] - cfg["overlap_words"]
        if stride <= 0:
            raise ValueError("chunk_words must exceed overlap_words")
        for start in range(0, len(words), stride):
            docs.append(
                dict(
                    id=f"{r['id']}-c{start // stride}",
                    parent_id=r["id"],
                    group_id=r["group_id"],
                    question=q,
                    text=" ".join(words[start : start + cfg["chunk_words"]]),
                    source_urls=m["source_urls"],
                    licenses=m["licenses"],
                    tags=m.get("tags", []),
                )
            )
            if start + cfg["chunk_words"] >= len(words):
                break
    if not docs:
        raise ValueError("Empty retrieval corpus")
    return docs, dict(
        train_pairs=len(train),
        excluded_pairs=removed,
        chunks=len(docs),
        questions=len({d["group_id"] for d in docs}),
        corpus_sha256=digest(docs),
    )


class Retriever:
    def __init__(self, docs, cfg):
        self.docs, self.cfg = docs, cfg
        self.tf = [
            Counter(tokens(d["question"] + " " + " ".join(d["tags"]) + " " + d["text"]))
            for d in docs
        ]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.lengths) / max(1, len(docs))
        df = Counter(t for c in self.tf for t in c)
        self.idf = {
            t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def search(self, query):
        q = set(tokens(query))
        if not q.intersection(self.cfg["topic_terms"]):
            return []
        ranked = []
        for d, tf, length in zip(self.docs, self.tf, self.lengths):
            shared = q.intersection(tf)
            if len(shared) < self.cfg["min_shared_terms"]:
                continue
            k, b = self.cfg["k1"], self.cfg["b"]
            score = sum(
                self.idf[t]
                * tf[t]
                * (k + 1)
                / (tf[t] + k * (1 - b + b * length / self.avg))
                for t in shared
            )
            if score >= self.cfg["min_score"]:
                ranked.append({**d, "score": score})
        ranked.sort(key=lambda d: (-d["score"], d["id"]))
        out, groups = [], set()
        for d in ranked:
            if d["group_id"] in groups:
                continue
            out.append(d)
            groups.add(d["group_id"])
            if len(out) == self.cfg["top_k"]:
                break
        return out


def augmented_prompt(query, hits, instruction):
    if not hits:
        return query
    blocks = [
        f"[{i}] Source: {d['source_urls'][-1]}\nRelated question: {d['question']}\nExcerpt: {d['text']}"
        for i, d in enumerate(hits, 1)
    ]
    return (
        instruction
        + "\n\nRETRIEVED EXCERPTS:\n"
        + "\n\n".join(blocks)
        + "\n\nQUESTION:\n"
        + query
    )
