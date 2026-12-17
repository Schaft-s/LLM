import importlib.util
from pathlib import Path
import pytest
import yaml
from src.rag.retrieval import build_corpus, Retriever, augmented_prompt, read

CFG = yaml.safe_load(Path("configs/rag.yaml").read_text())["retrieval"]


def row(i, q, a="Advice for this plant."):
    return dict(id=i, group_id=i, messages=[{"content": q}, {"content": a}])


def meta(r):
    return dict(
        id=r["id"],
        metadata=dict(
            source_urls=["https://example.org/a"],
            licenses=["CC BY-SA 3.0"],
            tags=["plant"],
        ),
    )


def test_group_and_text_leakage():
    held = [row("held", "How to water my orchid?", "Water sparingly.")]
    train = [
        held[0],
        row("duplicate", "HOW to water my orchid!!!"),
        row("answer", "Different question", "Water sparingly."),
        row("safe", "Prune a fruit tree", "Cut damaged branches."),
    ]
    docs, audit = build_corpus(train, [meta(r) for r in train], held, CFG)
    assert {d["group_id"] for d in docs} == {"safe"}
    assert len(audit["excluded_pairs"]) == 3


def test_router_and_unique_questions():
    docs = read("data/rag/corpus.jsonl")
    r = Retriever(docs, CFG)
    assert not r.search("Compute 91 + 24. Reply with only the integer.")
    hits = r.search("How often should I water my orchid in a pot?")
    assert hits and len(hits) <= 3
    assert len({d["group_id"] for d in hits}) == len(hits)
    assert augmented_prompt("q", [], "instruction") == "q"
    assert "QUESTION:\nq" in augmented_prompt("q", hits, "instruction")


def test_real_corpus_has_no_heldout_groups():
    docs = read("data/rag/corpus.jsonl")
    held = [
        r
        for s in ("plant", "garden")
        for split in ("dev", "test")
        for r in read(f"data/processed/{s}_{split}.jsonl")
    ]
    assert not {r["group_id"] for r in held} & {d["group_id"] for d in docs}


def test_incomplete_evaluation_never_selects():
    spec = importlib.util.spec_from_file_location("evaluate", "scripts/evaluate_rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.decision({}, False, {})["selected"] is None
    b = dict(general={"accuracy": 0.8}, judge_mean=6.7, critical_rate=0.01)
    r = dict(general={"accuracy": 0.74}, judge_mean=7.0, critical_rate=0.01)
    cfg = {"max_general_drop_pp": 5}
    assert module.decision({"base": b, "rag": r}, True, cfg)["selected"] == "base"
    r["general"]["accuracy"] = 0.8
    assert module.decision({"base": b, "rag": r}, True, cfg)["selected"] == "rag"
    with pytest.raises(ValueError):
        module.validate_rows([{"id": "bad"}], [])
