#!/usr/bin/env python3
"""
remote_wave1_train.py — Regularized Multi-Model (`Qwen3.5-2B` & `Qwen3.5-0.8B`) CUDA BF16 Loss-Masked
                        LoRA Trainer for Wave-1 Common-Sense & Multi-Hop Orchestrator Distillation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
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
    def __init__(self, tag: str, step_offset: int = 0) -> None:
        self.tag = tag
        self.step_offset = step_offset
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        g_step = self.step_offset + int(state.global_step)
        payload = {
            "model_tag": self.tag,
            "step": g_step,
            "local_step": int(state.global_step),
            "epoch": round(float(state.epoch or 0.0), 2),
            "elapsed_s": round(time.time() - self.t0, 1),
            "vram_peak_mb": mem_mb,
        }
        for k in ("loss", "eval_loss", "learning_rate", "grad_norm"):
            if k in logs and logs[k] is not None:
                payload[k] = float(logs[k])
        print("METRIC_JSON: " + json.dumps(payload), flush=True)
        if "loss" in payload:
            print(f"Iter {g_step}: Train loss {payload['loss']:.4f} ({self.tag})", flush=True)
        if "eval_loss" in payload:
            print(f"Iter {g_step}: Val loss {payload['eval_loss']:.4f} ({self.tag})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-adapter", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--step-offset", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/workspace/hf-cache")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    print(f"\n[Wave1-Train:{args.tag}] Student={args.student} | GPU={torch.cuda.get_device_name(0)}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(ln) for ln in args.data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(42)
    rng.shuffle(raw_rows)
    print(f"[Wave1-Train:{args.tag}] Loaded {len(raw_rows)} verified 7-pillar trajectories.", flush=True)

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
        if not full_str.startswith(prefix_str):
            continue
        p_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
        f_ids = tok(full_str, add_special_tokens=False, truncation=True, max_length=1408)["input_ids"]
        mask_len = min(len(p_ids), len(f_ids))
        labels = [-100] * mask_len + f_ids[mask_len:]
        if sum(1 for x in labels if x != -100) >= 4:
            encoded.append({
                "input_ids": f_ids,
                "attention_mask": [1] * len(f_ids),
                "labels": labels,
            })

    n_val = max(8, min(32, int(round(len(encoded) * 0.08))))
    val_ds = encoded[:n_val]
    train_ds = encoded[n_val:]
    print(f"[Wave1-Train:{args.tag}] Loss-masked splits: train={len(train_ds)}, val={len(val_ds)}", flush=True)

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

    torch.cuda.empty_cache()
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            args.student,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            use_kernels=False,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.student,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            use_kernels=False,
            trust_remote_code=True,
        )

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.04,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    t_args = TrainingArguments(
        output_dir=f"/workspace/outputs/ckpts_{args.tag}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.02,
        lr_scheduler_type="cosine",
        warmup_steps=12,
        bf16=True,
        logging_steps=2,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="no",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
        callbacks=[LiveJsonLoggerCallback(tag=args.tag, step_offset=args.step_offset)],
    )
    trainer.train()

    args.out_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_adapter))
    tok.save_pretrained(str(args.out_adapter))
    print(f"SAVED_ADAPTER_{args.tag}", flush=True)


if __name__ == "__main__":
    main()
