#!/usr/bin/env python3
"""Fetch only pinned ONNX retrieval models; does not change experiment configuration."""

from pathlib import Path
import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs/rag_hybrid_budget.yaml").read_text())
for name, m in cfg["models"].items():
    snapshot_download(
        m["repo"],
        revision=m["revision"],
        local_dir=ROOT / "artifacts/weights/hybrid" / name,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "model_optimized.onnx" if name == "embedding" else "onnx/model.onnx",
        ],
        max_workers=4,
    )
