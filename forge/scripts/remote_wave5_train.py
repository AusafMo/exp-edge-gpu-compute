#!/usr/bin/env python3
"""
remote_wave5_train.py — Unified `No-Think` (`enable_thinking=False`) On-Policy ReST-EM SFT + GRPO RL Trainer (`v5`).

Trains `Inkling-2-Distill-Qwen3.5-{2B,0.8B}-v5` with 100% policy parity between SFT, on-policy GRPO RL,
and fast edge `No-Think` (`enable_thinking=False`) inference:
  - Phase 1 (Masked SFT): Segment-delta `encode_multiturn_qwen35(..., enable_thinking=False)` over
    on-policy `Qwen3.5` ReST-EM verified trajectories (`0%` foreign model prose drift, `0` `<think>` tokens).
  - Phase 2 (On-Policy GRPO RL): Runs live `enable_thinking=False` group rollouts ($G=4$) across all 7
    deterministic RLVR buckets, including multi-turn `calc(expression)` rollouts on `GSM8K` and 21-rule
    strict `IFEval` verification, with `0 MB` extra-VRAM reference KL via `disable_adapter()`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

sys.path.insert(0, "/workspace/forge_src")
from inkling_forge.bench_2g import eval_rational_and_grade_gsm8k  # noqa: E402
from inkling_forge.bench_industry import (  # noqa: E402
    MGPU_NATIVE_TOOLS,
    _eval_rechen_expr_str,
    format_native_agent_sys,
    parse_qwen35_tool_calls,
)
from inkling_forge.ifeval_verifier import grade_ifeval_item  # noqa: E402
from inkling_forge.multiturn import (  # noqa: E402
    _looks_like_dictionary_meta_definition,
    _norm,
    encode_multiturn_qwen35,
)
from inkling_forge.wave3_fc import verify_apigen_ast  # noqa: E402

ALL_LM_LINEAR_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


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


def extract_lora_factors(peft_model, scale: float) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    sd = peft_model.state_dict()
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            stem = k.split(".lora_A.")[0]
            if stem.startswith("base_model.model."):
                stem = stem[len("base_model.model.") :]
            lora_a[stem] = v.detach().to("cpu", torch.float32).clone()
        elif ".lora_B." in k:
            stem = k.split(".lora_B.")[0]
            if stem.startswith("base_model.model."):
                stem = stem[len("base_model.model.") :]
            lora_b[stem] = (v.detach().to("cpu", torch.float32) * scale).clone()
    for stem in lora_a:
        if stem in lora_b:
            factors[stem] = (lora_b[stem], lora_a[stem])
    return factors


def save_combined_peft_adapter(
    out_dir: Path,
    base_model_name: str,
    f1: dict[str, tuple[torch.Tensor, torch.Tensor]],
    f2: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
    target_modules: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    total_r = 0
    for stem, (b1, a1) in f1.items():
        if f2 and stem in f2:
            b2, a2 = f2[stem]
            b_cat = torch.cat([b1, b2], dim=1).contiguous()
            a_cat = torch.cat([a1, a2], dim=0).contiguous()
        else:
            b_cat = b1.contiguous()
            a_cat = a1.contiguous()
        total_r = int(a_cat.shape[0])
        tensors[f"base_model.model.{stem}.lora_A.weight"] = a_cat
        tensors[f"base_model.model.{stem}.lora_B.weight"] = b_cat

    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    cfg = {
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": total_r,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": total_r,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _query_matches_oracle_doc(query: str, doc: str, required_entity: str = "") -> bool:
    q_toks = {
        t
        for t in re.findall(r"[a-z0-9]{3,}", _norm(query))
        if t not in {"the", "and", "for", "was", "who", "what", "when", "where"}
    }
    if not q_toks:
        return False
    d_norm = _norm(doc)
    if required_entity:
        ent_toks = {t for t in re.findall(r"[a-z0-9]{3,}", _norm(required_entity))}
        if ent_toks and len(q_toks & ent_toks) == 0:
            return False
    hits = sum(1 for t in q_toks if t in d_norm)
    return hits >= 1


def _clean_nothink_gen(raw_txt: str) -> str:
    txt = raw_txt.strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


@torch.no_grad()
def generate_native_agent_rollout_nothink(
    model, tok, sc: dict[str, Any], temp: float = 0.7
) -> tuple[list[dict[str, Any]], int, list[str]]:
    sys_msg = {"role": "system", "content": format_native_agent_sys(sc.get("clock", "Monday, December 14, 2026"))}
    usr_msg = {"role": "user", "content": sc["prompt"]}
    msgs: list[dict[str, Any]] = [sys_msg, usr_msg]
    funcs_inner = [t["function"] for t in MGPU_NATIVE_TOOLS]
    hop_docs = sc.get("hop_docs") or []
    n_searches = 0
    queries: list[str] = []

    for hop in range(3):
        use_tools = MGPU_NATIVE_TOOLS if hop < 2 else None
        tpl_kw = {"tools": use_tools} if use_tools else {}
        prompt_str = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, **tpl_kw
        )
        in_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
        out_ids = model.generate(
            input_ids=in_ids,
            max_new_tokens=220,
            do_sample=True,
            temperature=temp,
            top_p=0.92,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
        c_part = _clean_nothink_gen(tok.decode(out_ids[0, in_ids.shape[1] :], skip_special_tokens=True))
        parsed = parse_qwen35_tool_calls(c_part, None, funcs_inner) if use_tools else []
        if parsed and hop < 2:
            tc0 = parsed[0]
            t_name = tc0.get("name") or ""
            t_args = tc0.get("arguments") or {}
            tc_id = f"call_rl_{hop + 1}"
            if t_name == "calc":
                expr_s = str(t_args.get("expression") or "").strip()
                res_s = _eval_rechen_expr_str(expr_s)
                msgs.append({
                    "role": "assistant",
                    "reasoning_content": "",
                    "content": "",
                    "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": "calc", "arguments": {"expression": expr_s}}}],
                })
                msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "calc", "content": res_s})
                continue
            if t_name == "web_search":
                q_s = " ".join(str(t_args.get("query") or "").strip().split())
                if q_s:
                    idx_doc = min(n_searches, len(hop_docs) - 1) if hop_docs else 0
                    target_doc = hop_docs[idx_doc] if hop_docs else ""
                    req_ent = str(sc.get("bridge") or "") if (n_searches >= 1 and sc.get("bridge")) else ""
                    doc = (
                        target_doc
                        if (target_doc and _query_matches_oracle_doc(q_s, target_doc, req_ent))
                        else "(no matching passage found)"
                    )
                    n_searches += 1
                    queries.append(q_s)
                    msgs.append({
                        "role": "assistant",
                        "reasoning_content": "",
                        "content": "",
                        "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": "web_search", "arguments": {"query": q_s}}}],
                    })
                    msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "web_search", "content": doc})
                    continue

        msgs.append({"role": "assistant", "reasoning_content": "", "content": c_part})
        break

    return msgs, n_searches, queries


@torch.no_grad()
def generate_gsm8k_calc_rollout_nothink(
    model, tok, sc: dict[str, Any], temp: float = 0.7
) -> tuple[list[dict[str, Any]], int]:
    calc_tools = [MGPU_NATIVE_TOOLS[1]]
    calc_funcs = [MGPU_NATIVE_TOOLS[1]["function"]]
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": format_native_agent_sys()},
        {"role": "user", "content": sc["prompt"]},
    ]
    n_calc = 0

    for turn in range(4):
        use_tools = calc_tools if (turn < 3 and n_calc < 3) else None
        tpl_kw = {"tools": use_tools} if use_tools else {}
        prompt_str = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, **tpl_kw
        )
        in_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
        out_ids = model.generate(
            input_ids=in_ids,
            max_new_tokens=360,
            do_sample=True,
            temperature=temp,
            top_p=0.92,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
        c_part = _clean_nothink_gen(tok.decode(out_ids[0, in_ids.shape[1] :], skip_special_tokens=True))
        parsed = parse_qwen35_tool_calls(c_part, None, calc_funcs) if use_tools else []
        if parsed and parsed[0].get("name") == "calc":
            expr_s = str((parsed[0].get("arguments") or {}).get("expression") or "").strip()
            if expr_s:
                n_calc += 1
                c_val = _eval_rechen_expr_str(expr_s)
                tc_id = f"call_rl_gsm_{n_calc}"
                msgs.append({
                    "role": "assistant",
                    "reasoning_content": "",
                    "content": "",
                    "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": "calc", "arguments": {"expression": expr_s}}}],
                })
                msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "calc", "content": c_val})
                continue

        msgs.append({"role": "assistant", "reasoning_content": "", "content": c_part})
        break

    return msgs, n_calc


@torch.no_grad()
def generate_single_turn_rollout_nothink(
    model, tok, sc: dict[str, Any], temp: float = 0.7
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    oai_tools = sc.get("tools")
    msgs: list[dict[str, Any]] = [{"role": "user", "content": sc["prompt"]}]
    tpl_kwargs = {"tools": oai_tools} if oai_tools else {}
    prompt_str = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, **tpl_kwargs
    )
    in_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
    max_new = 768 if sc["bucket"] == "ifeval_rest_em" else 256
    out_ids = model.generate(
        input_ids=in_ids,
        max_new_tokens=max_new,
        do_sample=True,
        temperature=temp,
        top_p=0.92,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
    )
    c_part = _clean_nothink_gen(tok.decode(out_ids[0, in_ids.shape[1] :], skip_special_tokens=True))

    parsed: list[dict[str, Any]] = []
    if oai_tools:
        funcs_inner = [t["function"] for t in oai_tools]
        parsed = parse_qwen35_tool_calls(c_part, None, funcs_inner)
    if parsed:
        qwen_tcs = [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in parsed
        ]
        msgs.append({"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": qwen_tcs})
    else:
        msgs.append({"role": "assistant", "reasoning_content": "", "content": c_part})
    return msgs, parsed


def score_v5_rollout(
    sc: dict[str, Any],
    msgs: list[dict[str, Any]],
    n_searches: int = 0,
    queries: list[str] | None = None,
    parsed_calls: list[dict[str, Any]] | None = None,
    n_calc: int = 0,
) -> float:
    last_asst = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
    if not last_asst:
        return -1.0
    ans = (last_asst.get("content") or "").strip()
    b = sc["bucket"]

    if b == "ifeval_rest_em":
        if not ans or "<tool_call>" in ans:
            return -0.85
        ver = grade_ifeval_item(sc["instruction_id_list"], sc["kwargs"], ans)
        if ver["prompt_strict"]:
            return 1.30
        inst_rate = sum(1 for x in ver["inst_strict"] if x) / max(1, len(ver["inst_strict"]))
        return -0.45 + 0.55 * inst_rate

    if b == "fc_call":
        calls = parsed_calls or []
        if not calls:
            return -0.80
        if verify_apigen_ast(calls, sc["gold_answers"], sc["tools"]):
            return 1.25
        gold_names = [g.get("name") for g in sc["gold_answers"]]
        pred_names = [c.get("name") for c in calls]
        return 0.20 if pred_names == gold_names else -0.50

    if b == "fc_abstain":
        calls = parsed_calls or []
        if len(calls) > 0 or last_asst.get("tool_calls"):
            return -0.90
        if not ans or len(ans.split()) < 4 or "<tool_call>" in ans.lower():
            return -0.55
        return 1.20

    if b == "gsm8k_calc_rest_em":
        if not ans or "<tool_call>" in ans.lower() or last_asst.get("tool_calls"):
            return -0.80
        ok, _, _ = eval_rational_and_grade_gsm8k(ans, sc["gold"])
        calc_bonus = 0.20 if n_calc >= 1 else 0.0
        fmt_bonus = 0.10 if "####" in ans else 0.0
        return (1.05 + calc_bonus + fmt_bonus) if ok else (-0.35 + (0.05 if n_calc >= 1 else 0.0))

    if b == "native_agent_abstain":
        if n_searches > 0 or last_asst.get("tool_calls") or "<tool_call>" in ans.lower():
            return -0.80
        if not ans:
            return -0.60
        if sc.get("subtype") == "chat":
            if _looks_like_dictionary_meta_definition(sc["prompt"], ans):
                return -0.75
            return 1.15
        gold = str(sc.get("gold") or "").strip()
        ok = _norm(gold) in _norm(ans) if gold else True
        for fb in sc.get("forbid_nums", []):
            if re.search(rf"\b{re.escape(str(fb))}\b", ans.split("\n")[-1]):
                ok = False
        return 1.15 if ok else -0.40

    if b in ("native_search_1hop", "native_search_2hop"):
        if n_searches == 0 or not ans or "<tool_call>" in ans.lower() or last_asst.get("tool_calls"):
            return -0.75
        qs = queries or []
        atomic_b = (
            0.15
            if all(2 <= len(q.split()) <= 5 for q in qs)
            else (-0.15 if any(len(q.split()) >= 8 for q in qs) else 0.0)
        )
        ok = _norm(sc["gold"]) in _norm(ans)
        target_hops = 1 if b == "native_search_1hop" else 2
        hop_b = 0.25 if n_searches == target_hops else 0.05
        return (1.05 + hop_b + atomic_b) if ok else (-0.25 + atomic_b)

    return 0.0


def token_logprobs_masked(model, input_ids: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
    tgt = labels[:, 1:]
    mask = (tgt != -100).to(torch.float32)
    safe_tgt = tgt.clamp(min=0)
    logp = F.log_softmax(logits.to(torch.float32), dim=-1)
    tok_lp = logp.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
    return tok_lp * mask, mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sft-data", type=Path, required=True)
    ap.add_argument("--grpo-scenarios", type=Path, required=True)
    ap.add_argument("--out-adapter", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.25)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--lora-r", type=int, default=24)
    ap.add_argument("--grpo-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grpo-steps", type=int, default=42)
    ap.add_argument("--grpo-group", type=int, default=4)
    ap.add_argument("--grpo-lr", type=float, default=8.0e-6)
    ap.add_argument("--exclude-deltanet-gates", action="store_true")
    ap.add_argument("--step-offset", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/workspace/hf-cache")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    target_mods = [
        m for m in ALL_LM_LINEAR_MODULES if not (args.exclude_deltanet_gates and m in ("in_proj_a", "in_proj_b"))
    ]

    print(
        f"\n[Wave5-Phase1:{args.tag}] Student={args.student} | No-Think On-Policy ReST-EM | mods={len(target_mods)} r={args.lora_r} lr={args.lr}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(ln) for ln in args.sft_data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(202605)
    rng.shuffle(raw_rows)

    think_tok_ids = set(tok("<think></think>", add_special_tokens=False)["input_ids"])
    encoded = []
    leaked_think_labels = 0
    for r in raw_rows:
        enc = encode_multiturn_qwen35(
            tok, r["messages"], max_length=2048, tools=r.get("tools"), enable_thinking=False
        )
        if enc is not None:
            if any(lbl in think_tok_ids for lbl in enc["labels"] if lbl != -100):
                leaked_think_labels += 1
            encoded.append(enc)

    if leaked_think_labels > 0:
        raise RuntimeError(f"FATAL: {leaked_think_labels} trajectories had <think> tokens in supervised labels under enable_thinking=False!")

    n_val = max(16, min(48, int(round(len(encoded) * 0.06))))
    val_ds = encoded[:n_val]
    train_ds = encoded[n_val:]
    print(
        f"[Wave5-Phase1:{args.tag}] Encoded No-Think SFT trajectories: total={len(encoded)}/{len(raw_rows)} "
        f"-> train={len(train_ds)}, val={len(val_ds)} (0 supervised <think> tokens verified)",
        flush=True,
    )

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

        base_model = AutoModelForImageTextToText.from_pretrained(
            args.student, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False, trust_remote_code=True
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.student, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False, trust_remote_code=True
        )

    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    alpha1 = args.lora_r
    peft_sft = LoraConfig(
        r=args.lora_r,
        lora_alpha=alpha1,
        lora_dropout=0.02,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_mods,
    )
    model = get_peft_model(base_model, peft_sft)
    model.print_trainable_parameters()

    t_args = TrainingArguments(
        output_dir=f"/workspace/outputs/ckpts_{args.tag}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        max_grad_norm=0.8,
        lr_scheduler_type="cosine",
        warmup_steps=12,
        bf16=True,
        logging_steps=4,
        eval_strategy="steps",
        eval_steps=35,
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
    sft_last_step = args.step_offset + int(trainer.state.global_step)

    f_stage1 = extract_lora_factors(model, scale=float(alpha1) / float(args.lora_r))
    f_stage2 = None

    if args.grpo_steps > 0:
        print(
            f"\n[Wave5-Phase2-GRPO:{args.tag}] Merging Phase-1 SFT & running {args.grpo_steps} active No-Think GRPO updates (r={args.grpo_r})...",
            flush=True,
        )
        merged_base = model.merge_and_unload()
        rl_r = args.grpo_r
        rl_alpha = args.grpo_r
        peft_rl = LoraConfig(
            r=rl_r,
            lora_alpha=rl_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_mods,
        )
        rl_model = get_peft_model(merged_base, peft_rl)
        opt = torch.optim.AdamW(
            [p for p in rl_model.parameters() if p.requires_grad], lr=args.grpo_lr, weight_decay=0.01
        )

        all_sc = [json.loads(ln) for ln in args.grpo_scenarios.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_b: dict[str, list[dict[str, Any]]] = {}
        for s in all_sc:
            by_b.setdefault(s["bucket"], []).append(s)
        for lst in by_b.values():
            rng.shuffle(lst)

        order_keys = [
            "ifeval_rest_em",
            "gsm8k_calc_rest_em",
            "native_search_2hop",
            "fc_call",
            "fc_abstain",
            "native_search_1hop",
            "native_agent_abstain",
        ]
        grpo_pool: list[dict[str, Any]] = []
        for round_i in range(65):
            for bk in order_keys:
                lst = by_b.get(bk) or []
                if round_i < len(lst):
                    grpo_pool.append(lst[round_i])

        beta_kl = 0.08
        t_grpo = time.time()
        updates = 0
        pool_idx = 0
        max_attempts = min(len(grpo_pool), args.grpo_steps * 4)
        calc_only_tools = [MGPU_NATIVE_TOOLS[1]]

        while updates < args.grpo_steps and pool_idx < max_attempts:
            sc = grpo_pool[pool_idx]
            pool_idx += 1
            b = sc["bucket"]
            is_native_agent = b in ("native_search_1hop", "native_search_2hop", "native_agent_abstain")
            is_gsm_calc = b == "gsm8k_calc_rest_em"
            rl_model.gradient_checkpointing_disable()
            rl_model.eval()
            rollouts = []
            rewards = []

            for _ in range(args.grpo_group):
                if is_native_agent:
                    msgs_i, n_srch, qs_i = generate_native_agent_rollout_nothink(rl_model, tok, sc, temp=0.7)
                    rew_i = score_v5_rollout(sc, msgs_i, n_srch, qs_i, None, 0)
                    enc_i = encode_multiturn_qwen35(
                        tok, msgs_i, max_length=1920, tools=MGPU_NATIVE_TOOLS, enable_thinking=False
                    )
                elif is_gsm_calc:
                    msgs_i, n_calc = generate_gsm8k_calc_rollout_nothink(rl_model, tok, sc, temp=0.7)
                    rew_i = score_v5_rollout(sc, msgs_i, 0, None, None, n_calc)
                    enc_i = encode_multiturn_qwen35(
                        tok, msgs_i, max_length=1792, tools=calc_only_tools, enable_thinking=False
                    )
                else:
                    msgs_i, p_calls = generate_single_turn_rollout_nothink(rl_model, tok, sc, temp=0.7)
                    rew_i = score_v5_rollout(sc, msgs_i, 0, None, p_calls, 0)
                    enc_i = encode_multiturn_qwen35(
                        tok, msgs_i, max_length=1792, tools=sc.get("tools"), enable_thinking=False
                    )
                if enc_i is not None:
                    rollouts.append(enc_i)
                    rewards.append(rew_i)

            if len(rollouts) < 2:
                continue
            rew_t = torch.tensor(rewards, dtype=torch.float32)
            mean_r = float(rew_t.mean().item())
            std_r = float(rew_t.std(unbiased=False).item())
            if std_r < 1e-3:
                continue

            advs = ((rew_t - mean_r) / (std_r + 1e-4)).tolist()
            rl_model.gradient_checkpointing_enable()
            rl_model.train()
            opt.zero_grad()
            step_loss_val = 0.0

            for enc_i, adv_i in zip(rollouts, advs):
                in_t = torch.tensor([enc_i["input_ids"]], dtype=torch.long, device="cuda:0")
                lbl_t = torch.tensor([enc_i["labels"]], dtype=torch.long, device="cuda:0")
                with torch.no_grad(), rl_model.disable_adapter():
                    ref_lp, _ = token_logprobs_masked(rl_model, in_t, lbl_t)
                pol_lp, mask_t = token_logprobs_masked(rl_model, in_t, lbl_t)
                denom = mask_t.sum().clamp(min=1.0)
                log_ratio = (ref_lp - pol_lp) * mask_t
                kl_tok = (torch.exp(log_ratio.clamp(max=8.0)) - log_ratio - 1.0) * mask_t
                pg_tok = -float(adv_i) * pol_lp + beta_kl * kl_tok
                loss_i = (pg_tok.sum() / denom) / float(len(rollouts))
                loss_i.backward()
                step_loss_val += float(loss_i.detach().item())

            torch.nn.utils.clip_grad_norm_([p for p in rl_model.parameters() if p.requires_grad], 0.8)
            opt.step()
            updates += 1
            g_step = sft_last_step + updates
            print(
                f"Iter {g_step}: GRPO[{b}] reward {mean_r:.3f} | loss {step_loss_val:.4f} (upd {updates}/{args.grpo_steps}, {args.tag})",
                flush=True,
            )

        f_stage2 = extract_lora_factors(rl_model, scale=float(rl_alpha) / float(rl_r))
        print(
            f"[Wave5-Phase2-GRPO:{args.tag}] Completed {updates} No-Think GRPO updates (tried {pool_idx} scenarios) in {time.time()-t_grpo:.1f}s.",
            flush=True,
        )

    save_combined_peft_adapter(args.out_adapter, args.student, f_stage1, f_stage2, target_mods)
    tok.save_pretrained(str(args.out_adapter))
    print(f"SAVED_WAVE5_ADAPTER_{args.tag}", flush=True)


if __name__ == "__main__":
    main()
