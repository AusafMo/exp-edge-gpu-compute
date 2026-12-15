#!/usr/bin/env python3
"""
remote_train_qwen35.py — CUDA BF16 Loss-Masked Orchestrator LoRA Trainer for Runpod GPU Pod.

Trains `Qwen/Qwen3.5-0.8B` on verified `Inkling-2-Mini` trajectories with 100% prompt + 2G-packet
loss masking (`labels = -100` up to `<|im_start|>assistant\n<think>\n`), emitting structured
`METRIC_JSON:` lines on every step for live local SwanLab / W&B / Mission Control streaming,
and saving the `~28 MB` PEFT LoRA adapter to `/workspace/outputs/adapter`.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


def split_think_and_content(raw_assistant: str) -> tuple[str, str]:
    m = re.match(r"^\s*<think>([\s\S]*?)</think>\s*([\s\S]*)$", raw_assistant)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", raw_assistant.strip()


class LiveJsonLoggerCallback(TrainerCallback):
    def __init__(self) -> None:
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        payload = {
            "step": int(state.global_step),
            "epoch": round(float(state.epoch or 0.0), 2),
            "elapsed_s": round(time.time() - self.t0, 1),
            "vram_peak_mb": mem_mb,
        }
        for k in ("loss", "eval_loss", "learning_rate", "grad_norm"):
            if k in logs and logs[k] is not None:
                payload[k] = float(logs[k])
        print("METRIC_JSON: " + json.dumps(payload), flush=True)
        if "loss" in payload:
            print(f"Iter {payload['step']}: Train loss {payload['loss']:.4f}", flush=True)
        if "eval_loss" in payload:
            print(f"Iter {payload['step']}: Val loss {payload['eval_loss']:.4f}", flush=True)


def main() -> None:
    os.environ.setdefault("HF_HOME", "/workspace/hf-cache")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    model_id = os.environ.get("STUDENT_MODEL", "Qwen/Qwen3.5-0.8B")
    data_path = Path(os.environ.get("DATA_PATH", "/workspace/wave0_verified.jsonl"))
    out_adapter = Path(os.environ.get("OUT_ADAPTER", "/workspace/outputs/adapter"))

    print(f"[Runpod-CUDA] GPU: {torch.cuda.get_device_name(0)} | BF16={torch.cuda.is_bf16_supported()}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(ln) for ln in data_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[Runpod-CUDA] Loaded {len(raw_rows)} deterministically verified trajectories.", flush=True)

    encoded = []
    for r in raw_rows:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        prefix_msgs = msgs[:-1]
        think_str, body_str = split_think_and_content(msgs[-1]["content"])
        structured_msgs = prefix_msgs + [
            {"role": "assistant", "reasoning_content": think_str, "content": body_str}
        ]
        prefix_str = tok.apply_chat_template(
            prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        full_str = tok.apply_chat_template(
            structured_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
        )
        assert full_str.startswith(prefix_str), "Template prefix mismatch!"
        p_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
        f_ids = tok(full_str, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
        mask_len = min(len(p_ids), len(f_ids))
        labels = [-100] * mask_len + f_ids[mask_len:]
        if any(x != -100 for x in labels):
            encoded.append({
                "input_ids": f_ids,
                "attention_mask": [1] * len(f_ids),
                "labels": labels,
            })

    # Split 29 train / 3 val
    val_ds = encoded[:3]
    train_ds = encoded[3:]
    print(f"[Runpod-CUDA] Encoded loss-masked splits: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    def collate(batch: list[dict]) -> dict:
        max_l = max(len(x["input_ids"]) for x in batch)
        pad_id = tok.pad_token_id
        in_ids, attn, lbls = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            in_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn.append(x["attention_mask"] + [0] * pad_n)
            lbls.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
        }

    # Load Qwen3_5ForConditionalGeneration or AutoModelForCausalLM cleanly (use_kernels=False avoids triton gluon mismatch)
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            use_kernels=False,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            use_kernels=False,
            trust_remote_code=True,
        )

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.02,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="/workspace/outputs/ckpts",
        num_train_epochs=5.0,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=2.0e-4,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=15,
        save_strategy="no",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
        callbacks=[LiveJsonLoggerCallback()],
    )
    trainer.train()

    out_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_adapter))
    tok.save_pretrained(str(out_adapter))
    print("TRAIN_COMPLETE_SAVED_ADAPTER", flush=True)


if __name__ == "__main__":
    main()
