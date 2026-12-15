#!/usr/bin/env python3
"""
remote_wave3_train.py — Dual-Protocol Frontier Agentic Post-Trainer (`Inkling-2-Distill-Qwen3.5-*-v3`):
  - Phase 1 (Unified Multi-Turn Search-R1 + Contrastive Native `<tools>` SFT):
      All 12 language-model linear projections (`186` matrices across all 24 DeltaNet + Attention + SwiGLU layers),
      rank r=64 (alpha=128), lr=2.8e-4, with 100% token-level loss masking on `<tools>`, `user`, and `<tool_response>`.
  - Phase 2 (Dual-Protocol On-Policy GRPO Self-Play):
      Interleaves multi-turn `<search>` / search-abstention scenarios with native `<tools>` `fc_call` (exact AST reward)
      and `fc_abstain` (Hammer-2.1 irrelevance reward) across G=4 live on-policy rollouts/step, using 0-VRAM reference KL
      via `disable_adapter()`, and exports the exact block-concatenated rank-96 PEFT adapter.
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
from inkling_forge.bench_industry import parse_qwen35_tool_calls  # noqa: E402
from inkling_forge.multiturn import (  # noqa: E402
    _eval_and_fix_rational_brackets,
    _extract_search_query,
    _looks_like_dictionary_meta_definition,
    _norm,
    _run_code_tests,
    encode_multiturn_qwen35,
    format_agent_sys,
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
    base_student: str,
    f_stage1: dict[str, tuple[torch.Tensor, torch.Tensor]],
    f_stage2: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    total_r = 0
    for stem, (b1, a1) in f_stage1.items():
        if f_stage2 and stem in f_stage2:
            b2, a2 = f_stage2[stem]
            b_cat = torch.cat([b1, b2], dim=1).to(torch.bfloat16).contiguous()
            a_cat = torch.cat([a1, a2], dim=0).to(torch.bfloat16).contiguous()
        else:
            b_cat = b1.to(torch.bfloat16).contiguous()
            a_cat = a1.to(torch.bfloat16).contiguous()
        total_r = a_cat.shape[0]
        tensors[f"base_model.model.{stem}.lora_A.weight"] = a_cat
        tensors[f"base_model.model.{stem}.lora_B.weight"] = b_cat

    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {
        "base_model_name_or_path": base_student,
        "bias": "none",
        "peft_type": "LORA",
        "r": int(total_r),
        "lora_alpha": int(total_r),
        "lora_dropout": 0.0,
        "target_modules": ALL_LM_LINEAR_MODULES,
        "task_type": "CAUSAL_LM",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


@torch.no_grad()
def generate_student_search_rollout(model, tok, sc: dict[str, Any], temp: float = 0.75) -> tuple[list[dict], int]:
    sys_msg = {"role": "system", "content": format_agent_sys(sc.get("clock", "Monday, December 14, 2026"))}
    usr_msg = {"role": "user", "content": sc["prompt"]}
    msgs = [sys_msg, usr_msg]
    n_searches = 0

    for hop in range(3):
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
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
        gen_txt = tok.decode(out_ids[0, in_ids.shape[1] :], skip_special_tokens=True)
        if "</think>" in gen_txt:
            r_part, c_part = gen_txt.split("</think>", 1)
            r_part = r_part.replace("<think>", "").strip()
            c_part = c_part.strip()
        else:
            r_part, c_part = "", gen_txt.replace("<think>", "").strip()

        if "</search>" in c_part:
            c_part = c_part.split("</search>", 1)[0] + "</search>"
        q = _extract_search_query(c_part)
        if q and hop < 2:
            n_searches += 1
            msgs.append({"role": "assistant", "reasoning_content": r_part, "content": f"<search>{q}</search>"})
            doc = (
                (sc.get("hop1_doc") or sc.get("distractor_doc") or "(no relevant web document)")
                if hop == 0
                else (sc.get("hop2_doc") or sc.get("hop1_doc") or "(no additional web document)")
            )
            msgs.append({"role": "user", "content": f"<tool_response>\n{doc}\n</tool_response>"})
            continue

        msgs.append({"role": "assistant", "reasoning_content": r_part, "content": c_part})
        break

    return msgs, n_searches


@torch.no_grad()
def generate_student_fc_rollout(model, tok, sc: dict[str, Any], temp: float = 0.75) -> tuple[list[dict], list[dict]]:
    oai_tools = sc["tools"]
    funcs_inner = [t["function"] for t in oai_tools]
    msgs: list[dict[str, Any]] = [{"role": "user", "content": sc["prompt"]}]
    prompt_str = tok.apply_chat_template(
        msgs, tools=oai_tools, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    in_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
    out_ids = model.generate(
        input_ids=in_ids,
        max_new_tokens=260,
        do_sample=True,
        temperature=temp,
        top_p=0.92,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
    )
    gen_txt = tok.decode(out_ids[0, in_ids.shape[1] :], skip_special_tokens=True)
    if "</think>" in gen_txt:
        r_part, c_part = gen_txt.split("</think>", 1)
        r_part = r_part.replace("<think>", "").strip()
        c_part = c_part.strip()
    else:
        r_part, c_part = "", gen_txt.replace("<think>", "").strip()

    parsed = parse_qwen35_tool_calls(c_part, None, funcs_inner)
    if parsed:
        qwen_tcs = [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in parsed
        ]
        msgs.append({"role": "assistant", "reasoning_content": r_part, "content": "", "tool_calls": qwen_tcs})
    else:
        msgs.append({"role": "assistant", "reasoning_content": r_part, "content": c_part})
    return msgs, parsed


def score_dual_protocol_rollout(
    sc: dict[str, Any],
    msgs: list[dict[str, Any]],
    n_searches: int = 0,
    parsed_calls: list[dict[str, Any]] | None = None,
) -> float:
    last_asst = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
    if not last_asst:
        return -1.0
    ans = (last_asst.get("content") or "").strip()
    rsn = (last_asst.get("reasoning_content") or "").strip()
    b = sc["bucket"]
    format_bonus = 0.1 if (1 <= len(rsn.split()) <= 75) else -0.05

    # Native `<tools>` Function-Calling & Irrelevance Buckets
    if b == "fc_call":
        calls = parsed_calls or []
        if not calls:
            return -0.65
        if verify_apigen_ast(calls, sc["gold_answers"], sc["tools"]):
            return 1.15 + format_bonus
        gold_names = [g.get("name") for g in sc["gold_answers"]]
        pred_names = [c.get("name") for c in calls]
        if pred_names == gold_names:
            return 0.25 + format_bonus
        return -0.35

    if b == "fc_abstain":
        calls = parsed_calls or []
        if len(calls) > 0:
            return -0.75
        if not ans or len(ans.split()) < 4 or "<tool_call>" in ans.lower():
            return -0.5
        return 1.05 + format_bonus

    # Search-R1 & Offline Abstention Buckets
    if not ans or "<search>" in ans.lower():
        return -0.8

    if b == "chat_abstain":
        if n_searches > 0:
            return -0.6
        if _looks_like_dictionary_meta_definition(sc["prompt"], ans):
            return -0.7
        return 1.0 + format_bonus

    if b == "commonsense_abstain":
        if n_searches > 0:
            return -0.5
        gold = str(sc.get("gold", "")).strip()
        if sc.get("subtype") == "csqa":
            gt = _norm(sc.get("gold_text", ""))
            ok = bool(re.search(rf"\b{re.escape(gold)}\b", ans[-120:])) or f"({gold})" in ans or (bool(gt) and gt in _norm(ans))
        else:
            ok = _norm(gold) in _norm(ans)
            for fb in sc.get("forbid_nums", []):
                if re.search(rf"\b{re.escape(str(fb))}\b", ans.split("\n")[-1]):
                    ok = False
        return (1.0 + format_bonus) if ok else -0.3

    if b == "compute_abstain":
        if n_searches > 0:
            return -0.5
        if sc.get("subtype") == "math":
            fixed, n_br = _eval_and_fix_rational_brackets(ans)
            nums = re.findall(r"[\-+]?\d+(?:,\d{3})*(?:\.\d+)?", fixed)
            ok = False
            if nums:
                try:
                    ok = abs(float(nums[-1].replace(",", "")) - float(sc["gold"])) <= 1e-3
                except Exception:
                    ok = False
            return (1.0 + (0.2 if n_br >= 1 else 0.0) + format_bonus) if ok else -0.3
        ok = _run_code_tests(ans, sc.get("tests", []), sc.get("test_imports", []))
        return (1.0 + format_bonus) if ok else -0.3

    if b == "search_1hop":
        if n_searches == 0:
            return -0.5
        ok = _norm(sc["gold"]) in _norm(ans)
        hop_b = 0.25 if n_searches == 1 else 0.05
        return (1.0 + hop_b + format_bonus) if ok else (-0.1 + hop_b * 0.5)

    if b == "search_2hop":
        if n_searches == 0:
            return -0.6
        ok = _norm(sc["gold"]) in _norm(ans)
        hop_b = 0.35 if n_searches == 2 else (0.10 if n_searches == 1 else -0.1)
        return (1.0 + hop_b + format_bonus) if ok else (-0.1 + max(0.0, hop_b * 0.5))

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
    ap.add_argument("--wave2-sft", type=Path, required=True)
    ap.add_argument("--wave3-fc-sft", type=Path, required=True)
    ap.add_argument("--wave2-scenarios", type=Path, required=True)
    ap.add_argument("--wave3-fc-scenarios", type=Path, required=True)
    ap.add_argument("--out-adapter", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--grpo-steps", type=int, default=48)
    ap.add_argument("--grpo-group", type=int, default=4)
    ap.add_argument("--grpo-lr", type=float, default=2.0e-5)
    ap.add_argument("--step-offset", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/workspace/hf-cache")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    print(f"\n[Wave3-Phase1:{args.tag}] Student={args.student} | All-Linear r={args.lora_r} lr={args.lr}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    w2_rows = [json.loads(ln) for ln in args.wave2_sft.read_text(encoding="utf-8").splitlines() if ln.strip()]
    w3_rows = [json.loads(ln) for ln in args.wave3_fc_sft.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_rows = w2_rows + w3_rows
    rng = random.Random(2026)
    rng.shuffle(raw_rows)

    encoded = []
    for r in raw_rows:
        enc = encode_multiturn_qwen35(tok, r["messages"], max_length=1792, tools=r.get("tools"))
        if enc is not None:
            encoded.append(enc)

    n_val = max(12, min(40, int(round(len(encoded) * 0.08))))
    val_ds = encoded[:n_val]
    train_ds = encoded[n_val:]
    print(
        f"[Wave3-Phase1:{args.tag}] Encoded SFT trajectories: total={len(encoded)} "
        f"(wave2={len(w2_rows)}, wave3_fc={len(w3_rows)}) -> train={len(train_ds)}, val={len(val_ds)}",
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

    alpha1 = args.lora_r * 2
    peft_sft = LoraConfig(
        r=args.lora_r,
        lora_alpha=alpha1,
        lora_dropout=0.03,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ALL_LM_LINEAR_MODULES,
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
        weight_decay=0.02,
        lr_scheduler_type="cosine",
        warmup_steps=16,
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
            f"\n[Wave3-Phase2-GRPO:{args.tag}] Merging Phase-1 SFT & launching {args.grpo_steps} Dual-Protocol GRPO steps...",
            flush=True,
        )
        merged_base = model.merge_and_unload()
        rl_r = 32
        rl_alpha = 64
        peft_rl = LoraConfig(
            r=rl_r,
            lora_alpha=rl_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=ALL_LM_LINEAR_MODULES,
        )
        rl_model = get_peft_model(merged_base, peft_rl)
        opt = torch.optim.AdamW(
            [p for p in rl_model.parameters() if p.requires_grad], lr=args.grpo_lr, weight_decay=0.01
        )

        w2_sc = [json.loads(ln) for ln in args.wave2_scenarios.read_text(encoding="utf-8").splitlines() if ln.strip()]
        w3_sc = [json.loads(ln) for ln in args.wave3_fc_scenarios.read_text(encoding="utf-8").splitlines() if ln.strip()]

        abstain_sc = [s for s in w2_sc if "abstain" in s["bucket"] and s.get("subtype") != "code"]
        search_sc = [s for s in w2_sc if "search_" in s["bucket"]]
        fc_call_sc = [s for s in w3_sc if s["bucket"] == "fc_call"]
        fc_abs_sc = [s for s in w3_sc if s["bucket"] == "fc_abstain"]
        for lst in (abstain_sc, search_sc, fc_call_sc, fc_abs_sc):
            rng.shuffle(lst)

        grpo_pool = []
        for c_fc, s_srch, a_fc, a_chat in zip(fc_call_sc, search_sc, fc_abs_sc, abstain_sc):
            grpo_pool.extend([c_fc, s_srch, a_fc, a_chat])

        beta_kl = 0.04
        t_grpo = time.time()
        updates = 0
        for g_idx in range(min(args.grpo_steps, len(grpo_pool))):
            sc = grpo_pool[g_idx]
            is_fc = sc["bucket"] in ("fc_call", "fc_abstain")
            rl_model.gradient_checkpointing_disable()
            rl_model.eval()
            rollouts = []
            rewards = []

            for _ in range(args.grpo_group):
                if is_fc:
                    msgs_i, p_calls = generate_student_fc_rollout(rl_model, tok, sc, temp=0.75)
                    rew_i = score_dual_protocol_rollout(sc, msgs_i, 0, p_calls)
                    enc_i = encode_multiturn_qwen35(tok, msgs_i, max_length=1664, tools=sc["tools"])
                else:
                    msgs_i, n_srch = generate_student_search_rollout(rl_model, tok, sc, temp=0.75)
                    rew_i = score_dual_protocol_rollout(sc, msgs_i, n_srch, None)
                    enc_i = encode_multiturn_qwen35(tok, msgs_i, max_length=1536, tools=None)
                if enc_i is not None:
                    rollouts.append(enc_i)
                    rewards.append(rew_i)

            if len(rollouts) < 2:
                continue
            rew_t = torch.tensor(rewards, dtype=torch.float32)
            mean_r = float(rew_t.mean().item())
            std_r = float(rew_t.std(unbiased=False).item())
            g_step = sft_last_step + g_idx + 1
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

            torch.nn.utils.clip_grad_norm_([p for p in rl_model.parameters() if p.requires_grad], 1.0)
            opt.step()
            updates += 1
            print(
                f"Iter {g_step}: GRPO[{sc['bucket']}] reward {mean_r:.3f} | loss {step_loss_val:.4f} ({args.tag})",
                flush=True,
            )

        f_stage2 = extract_lora_factors(rl_model, scale=float(rl_alpha) / float(rl_r))
        print(f"[Wave3-Phase2-GRPO:{args.tag}] Completed {updates} GRPO updates in {time.time()-t_grpo:.1f}s.", flush=True)

    save_combined_peft_adapter(args.out_adapter, args.student, f_stage1, f_stage2)
    tok.save_pretrained(str(args.out_adapter))
    print(f"SAVED_WAVE3_ADAPTER_{args.tag}", flush=True)


if __name__ == "__main__":
    main()
