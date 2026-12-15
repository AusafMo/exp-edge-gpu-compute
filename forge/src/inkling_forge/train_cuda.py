"""
train_cuda.py — Containerized CUDA / RunPod Loss-Masked Orchestrator Distillation (`trl` + `peft`),
                Hugging Face Hub Push, and Fail-Safe RunPod Self-Termination.

Guarantees:
  1. Strict assistant-only completion loss masking (`completion_only_loss=True` / explicit `-100` prompt labels)
     so retrieved 2G `<tool_response>` packets never pollute student weights.
  2. Automatic LoRA merge (`merge_and_unload()`) into clean BF16 Safetensors.
  3. `finally:` RunPod GraphQL `podTerminate` + `runpodctl remove pod` hook when `--auto-stop-runpod`
     is enabled so zero GPU billing occurs after job completion or unhandled exceptions.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path


def terminate_current_runpod_pod() -> bool:
    """Terminates the active RunPod pod via GraphQL API or `runpodctl` so $0 is wasted idle."""
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not pod_id:
        print("[RunPod-Guard] RUNPOD_POD_ID not set; skipping pod termination.", flush=True)
        return False

    print(f"[RunPod-Guard] Auto-terminating RunPod pod {pod_id}...", flush=True)
    if api_key:
        query = {
            "query": f'mutation {{ podTerminate(input: {{podId: "{pod_id}"}}) }}'
        }
        req = urllib.request.Request(
            f"https://api.runpod.io/graphql?api_key={api_key}",
            data=json.dumps(query).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                _ = resp.read()
            print(f"[RunPod-Guard] GraphQL podTerminate succeeded for {pod_id}.", flush=True)
            return True
        except Exception as exc:
            print(f"[RunPod-Guard] GraphQL podTerminate warning: {exc}", flush=True)

    try:
        subprocess.run(["runpodctl", "remove", "pod", pod_id], check=True, timeout=20.0)
        return True
    except Exception as exc:
        print(f"[RunPod-Guard] runpodctl fallback warning: {exc}", flush=True)
        return False


def run_cuda_distillation(
    verified_jsonl: Path,
    out_dir: Path,
    student_model: str = "Qwen/Qwen3.5-0.8B",
    epochs: float = 2.0,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 1.5e-4,
    lora_rank: int = 32,
    max_seq_length: int = 2048,
    hf_push_repo: str = "",
    auto_stop_runpod: bool = False,
) -> dict:
    try:
        import torch
        from datasets import Dataset
        from huggingface_hub import HfApi
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

        tok = AutoTokenizer.from_pretrained(student_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        raw_rows = []
        with open(verified_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))

        from .train_mlx import split_think_and_content

        def encode_masked(row: dict) -> dict:
            msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
            prefix_msgs = msgs[:-1]
            think_str, body_str = split_think_and_content(msgs[-1]["content"])
            structured_msgs = prefix_msgs + [
                {"role": "assistant", "reasoning_content": think_str, "content": body_str}
            ]
            try:
                prefix_str = tok.apply_chat_template(
                    prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                full_str = tok.apply_chat_template(
                    structured_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
                )
            except TypeError:
                prefix_str = tok.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True)
                full_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
            f_ids = tok(full_str, add_special_tokens=False, truncation=True, max_length=max_seq_length)["input_ids"]
            mask_len = min(len(p_ids), len(f_ids))
            labels = [-100] * mask_len + f_ids[mask_len:]
            return {
                "input_ids": f_ids,
                "attention_mask": [1] * len(f_ids),
                "labels": labels,
            }

        encoded = [encode_masked(r) for r in raw_rows]
        ds = Dataset.from_list(encoded).train_test_split(test_size=0.08, seed=42)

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

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            student_model,
            dtype=dtype,
            device_map="auto",
            use_kernels=False,
            trust_remote_code=True,
        )
        peft_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=0.03,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, peft_cfg)

        ckpt_dir = out_dir / "checkpoints"
        fused_dir = out_dir / "fused_hf"
        args = TrainingArguments(
            output_dir=str(ckpt_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            bf16=(dtype == torch.bfloat16),
            fp16=(dtype == torch.float16),
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="epoch",
            remove_unused_columns=False,
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds["train"],
            eval_dataset=ds["test"],
            data_collator=collate,
        )
        trainer.train()

        merged = model.merge_and_unload()
        fused_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(fused_dir), safe_serialization=True)
        tok.save_pretrained(str(fused_dir))

        if hf_push_repo:
            hf_token = os.environ.get("HF_TOKEN", "").strip()
            api = HfApi(token=hf_token or None)
            api.create_repo(repo_id=hf_push_repo, exist_ok=True)
            api.upload_folder(folder_path=str(fused_dir), repo_id=hf_push_repo)

        return {
            "student_model": student_model,
            "train_rows": len(ds["train"]),
            "val_rows": len(ds["test"]),
            "fused_dir": str(fused_dir),
            "hf_push_repo": hf_push_repo,
        }
    finally:
        if auto_stop_runpod:
            terminate_current_runpod_pod()
