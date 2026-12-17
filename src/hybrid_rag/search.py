"""BM25 + dense retrieval, RRF fusion, cross-encoder reranking and relevance gate."""

import json
import re
import time
from pathlib import Path
import numpy as np
from src.rag.retrieval import Retriever, digest, tokens


def fuse_rankings(rankings, k=60):
    scores = {}
    for ranked in rankings:
        for rank, identifier in enumerate(ranked, 1):
            scores[identifier] = scores.get(identifier, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i)), scores


def route(query, topic_terms):
    # Disambiguation is query-only and shared by every suite.
    clean = re.sub(r"\b(?:square|cube|nth)\s+roots?\b", "", query.lower())
    return bool(set(tokens(clean)) & set(topic_terms))


class HybridSearch:
    def __init__(self, docs, cfg, index_dir):
        from fastembed import TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.docs, self.cfg = docs, cfg
        self.by_id = {d["id"]: d for d in docs}
        self.position = {d["id"]: i for i, d in enumerate(docs)}
        self.texts = [d["question"] + "\n" + d["text"] for d in docs]
        self.lexical = Retriever(docs, {**cfg["lexical"], "top_k": cfg["candidate_k"]})
        self.embed = TextEmbedding(
            "BAAI/bge-small-en-v1.5",
            threads=2,
            specific_model_path="artifacts/weights/hybrid/embedding",
        )
        self.reranker = TextCrossEncoder(
            "Xenova/ms-marco-MiniLM-L-6-v2",
            threads=2,
            specific_model_path="artifacts/weights/hybrid/reranker",
        )
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        identity = digest({"docs": docs, "embedding": cfg["models"]["embedding"]})
        ip, mp = index_dir / "vectors.npy", index_dir / "identity.json"
        if ip.exists() and mp.exists() and json.loads(mp.read_text()) == identity:
            self.vectors = np.load(ip)
        else:
            start = time.time()
            self.vectors = np.asarray(
                list(self.embed.embed(self.texts, batch_size=16)), dtype=np.float32
            )
            self.vectors /= np.maximum(
                np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12
            )
            np.save(ip, self.vectors)
            mp.write_text(json.dumps(identity))
            print(
                f"Embedded {len(docs)} chunks in {time.time() - start:.1f}s", flush=True
            )
        assert self.vectors.shape[0] == len(docs)

    def search(self, query):
        if not route(query, self.cfg["lexical"]["topic_terms"]):
            return [], {"route": "base", "reason": "query_router", "candidates": []}
        vector = np.asarray(next(iter(self.embed.query_embed(query))), dtype=np.float32)
        vector /= max(np.linalg.norm(vector), 1e-12)
        cosine = self.vectors @ vector
        dense = [
            self.docs[i]["id"]
            for i in np.argsort(-cosine, kind="stable")[: self.cfg["candidate_k"]]
        ]
        sparse = [d["id"] for d in self.lexical.search(query)]
        ranked, rrf = fuse_rankings([dense, sparse], self.cfg["rrf_k"])
        pool = ranked[: self.cfg["rerank_k"]]
        scores = list(
            self.reranker.rerank(
                query, [self.texts[self.position[i]] for i in pool], batch_size=8
            )
        )
        candidates = sorted(
            [
                dict(
                    id=i,
                    cosine=float(cosine[self.position[i]]),
                    rrf=rrf[i],
                    rerank=float(s),
                )
                for i, s in zip(pool, scores)
            ],
            key=lambda x: (-x["rerank"], x["id"]),
        )
        hits, seen = [], set()
        for c in candidates:
            if (
                c["rerank"] < self.cfg["min_rerank_logit"]
                or c["cosine"] < self.cfg["min_cosine"]
            ):
                continue
            d = self.by_id[c["id"]]
            if d["group_id"] in seen:
                continue
            seen.add(d["group_id"])
            hits.append({**d, **c, "question": " ".join(d["question"].split()[:60])})
            if len(hits) == self.cfg["top_k"]:
                break
        return hits, {
            "route": "hybrid" if hits else "base",
            "reason": "accepted" if hits else "relevance_gate",
            "candidates": candidates,
        }
