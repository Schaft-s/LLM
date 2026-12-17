#!/usr/bin/env python3
"""Build a train-only retrieval corpus, or download pinned official Qwen GGUF."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from src.rag.retrieval import read, write, build_corpus, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/rag.yaml").read_text())
    if args.download:
        from huggingface_hub import hf_hub_download

        m = cfg["model"]
        path = hf_hub_download(
            m["gguf_repo"],
            m["gguf_filename"],
            revision=m["gguf_revision"],
            local_dir=ROOT / Path(m["gguf_path"]).parent,
        )
        print(path)
        return
    ev = yaml.safe_load((ROOT / "configs/eval.yaml").read_text())
    held = []
    for suite in ("plant", "garden"):
        for split in ("dev", "test"):
            path = ROOT / ev["paths"][f"{suite}_{split}"]
            if not path.exists():
                raise FileNotFoundError(path)
            held += read(path)
    train = read(ROOT / cfg["train"])
    meta = read(ROOT / cfg["metadata"])
    docs, audit = build_corpus(train, meta, held, cfg["retrieval"])
    audit.update(
        heldout_questions=len(held),
        config_sha256=digest(cfg),
        source_sha256=digest(train),
    )
    write(ROOT / cfg["corpus"], docs)
    (ROOT / "data/rag/audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
