"""QLoRA DPO on top of an SFT LoRA adapter (Colab T4, transformers 4.57 + TRL 0.24 + PEFT 0.17)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.train.sft_qlora import _normalize_warmup_args, load_model_and_tokenizer

PAIR_COLUMNS = ["prompt", "chosen", "rejected"]


def run_dpo(
    *,
    model_cfg: dict[str, Any],
    dpo_cfg: dict[str, Any],
    run: dict[str, Any],
    init_adapter: str,
    train_file: str,
    eval_file: str | None,
    out_dir: str,
    max_steps: int | None = None,
) -> str:
    """Train one DPO run and save the policy adapter (root of out_dir) + trainer_state.json."""
    import torch
    from datasets import load_dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from trl import DPOConfig, DPOTrainer

    t = _normalize_warmup_args(dict(dpo_cfg["trainer"]))
    if max_steps:
        t["max_steps"] = max_steps
    model, tok = load_model_and_tokenizer(model_cfg)
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t.get("gradient_checkpointing", True))
    # Policy and reference both start as the SFT adapter. Passing a PeftModel together with a
    # peft_config would make TRL merge the adapter into the 4-bit base, and ref_model=None alone would
    # use the base without any adapter as the reference.
    model = PeftModel.from_pretrained(model, init_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(init_adapter, adapter_name="reference")
    model.set_adapter("default")
    model.print_trainable_parameters()

    train_ds = load_dataset("json", data_files=train_file, split="train").select_columns(PAIR_COLUMNS)
    eval_ds = (
        load_dataset("json", data_files=eval_file, split="train").select_columns(PAIR_COLUMNS) if eval_file else None
    )
    if eval_ds is None:
        t["eval_strategy"] = "no"

    args = DPOConfig(
        output_dir=out_dir,
        **t,
        beta=run["beta"],
        learning_rate=run["learning_rate"],
        loss_type=dpo_cfg["loss_type"],
        max_prompt_length=dpo_cfg["max_prompt_length"],
        max_completion_length=dpo_cfg["max_completion_length"],
        max_length=dpo_cfg["max_length"],
        model_adapter_name="default",
        ref_adapter_name="reference",
        seed=dpo_cfg.get("seed", 42),
    )
    trainer = DPOTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tok)
    t0 = time.time()
    trainer.train()
    runtime = time.time() - t0

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, selected_adapters=["default"])
    tok.save_pretrained(out_dir)
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    info = {
        "run": run,
        "init_adapter": init_adapter,
        "n_train": len(train_ds),
        "n_eval": len(eval_ds) if eval_ds is not None else 0,
        "global_steps": trainer.state.global_step,
        "train_runtime_s": round(runtime, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "trainer": t,
        "dpo": {k: v for k, v in dpo_cfg.items() if k not in ("trainer", "runs")},
    }
    (out / "dpo_run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return out_dir
