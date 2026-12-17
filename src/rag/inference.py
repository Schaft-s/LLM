"""Same base weights and decoding for the paired control and RAG arms."""

import hashlib
import time
from pathlib import Path
from src.rag.retrieval import augmented_prompt


class Engine:
    def __init__(self, cfg, system, backend="cpu"):
        self.cfg, self.system, self.backend = cfg, system, backend
        m = cfg["model"]
        if backend == "cpu":
            from llama_cpp import Llama
            import llama_cpp

            self.model = Llama(
                model_path=m["gguf_path"],
                n_ctx=m["context_size"],
                n_threads=m["threads"],
                n_threads_batch=m["threads"],
                n_gpu_layers=m["gpu_layers"],
                verbose=False,
            )
            self.identity = {
                "backend": "llama.cpp",
                "path": m["gguf_path"],
                "sha256": file_hash(m["gguf_path"]),
                "runtime_libraries": {
                    p.name: file_hash(p)
                    for p in sorted(
                        (Path(llama_cpp.__file__).parent / "lib").glob("*.so")
                    )
                },
            }
        else:
            from src.train.sft_qlora import load_model_and_tokenizer
            from huggingface_hub import model_info
            import yaml

            mc = yaml.safe_load(Path("configs/model.yaml").read_text())
            mc["revision"] = mc.get("revision") or model_info(mc["model_id"]).sha
            self.model, self.tok = load_model_and_tokenizer(mc)
            self.model.eval()
            self.model.config.use_cache = True
            self.identity = {"backend": "transformers_nf4", "model": mc}

    def render(self, prompt):
        if self.backend == "cpu":
            return f"<|im_start|>system\n{self.system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        return self.tok.apply_chat_template(
            [
                {"role": "system", "content": self.system},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def count(self, text):
        return (
            len(self.model.tokenize(text.encode(), add_bos=False, special=True))
            if self.backend == "cpu"
            else len(self.tok.encode(text))
        )

    def answer(self, query, hits, row_id):
        m = self.cfg["model"]
        hits = list(hits)
        while True:
            prompt = augmented_prompt(query, hits, self.cfg["rag_instruction"])
            rendered = self.render(prompt)
            n = self.count(rendered)
            if n + m["max_new_tokens"] <= m["context_size"]:
                break
            if not hits:
                raise ValueError(
                    f"Question {row_id} exceeds context; refusing silent truncation"
                )
            hits.pop()
        seed = (
            m["seed"] + int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16)
        ) % (2**31)
        start = time.perf_counter()
        if self.backend == "cpu":
            self.model.reset()
            res = self.model.create_completion(
                rendered,
                max_tokens=m["max_new_tokens"],
                temperature=m["temperature"],
                top_p=m["top_p"],
                top_k=m["top_k"],
                repeat_penalty=1.0,
                min_p=0.0,
                seed=seed,
                stop=["<|im_end|>", "<|endoftext|>"],
            )
            answer = res["choices"][0]["text"].strip()
            count = res["usage"]["completion_tokens"]
            finish = res["choices"][0]["finish_reason"]
        else:
            import torch

            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            ins = self.tok(rendered, return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(
                    **ins,
                    max_new_tokens=m["max_new_tokens"],
                    do_sample=True,
                    temperature=m["temperature"],
                    top_p=m["top_p"],
                    top_k=m["top_k"],
                    repetition_penalty=1.0,
                    pad_token_id=self.tok.eos_token_id,
                )
            ids = out[0][ins["input_ids"].shape[-1] :]
            count = len(ids)
            answer = self.tok.decode(ids, skip_special_tokens=True).strip()
            finish = "length" if count == m["max_new_tokens"] else "stop"
        return dict(
            prediction=answer,
            retrieval=hits,
            input_tokens=n,
            output_tokens=count,
            finish_reason=finish,
            seconds=time.perf_counter() - start,
            seed=seed,
        )


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
