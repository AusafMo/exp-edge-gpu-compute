"""
curate.py — Curates & 13-Gram-Decontaminates the 6-Pillar Bandwidth-Aware & Common-Sense Edge Orchestrator Dataset.

Wave-1 Mix (General-Purpose Local Orchestrator, Multi-Hop Synthesizer & Common-Sense Router):
  - 23% Pillar A (`search_synth`):   Constrained-Link Micro-Packet (`<= 2.4 KB`) Complete Multi-Source Synthesis (`hotpotqa/hotpot_qa` train)
  - 22% Pillar B (`bridge_hop2`):    Multi-Part Bridge Drilldowns — Hop 1 reveals intermediate entity (`Doc A`),
                                     withholds target attribute (`Doc B`), forcing `SEARCH: <Doc B entity + detail>`
  - 18% Pillar C (`garbage_reject`): Irrelevant/Noisy Tool-Packet Rejection, Conversational Intent Sanity,
                                     & Everyday Lateral Common-Sense Checks (with unrelated `[2G Retrieved Packet]` noise!)
  - 12% Pillar D (`commonsense`):    Everyday Physical, Social & Pragmatic Common-Sense Judgement (`tau/commonsense_qa` train)
  - 13% Pillar E (`code_tool`):      Deterministic Code & CLI Tool Synthesis with Live Subprocess Unit-Test Gate (`mbpp` train)
  - 12% Pillar F (`math_c_fpu` 7% + `stem_exam` 5%): Exact Rational `<<expr = val>>` Delegation (`gsm8k` train) + Technical MCQA (`MMLU-Pro` val / `ARC` train)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from datasets import load_dataset

from .decontaminate import Decontaminator


# Seed bank of pragmatic human interactions, lateral common-sense traps, and CLI/dev asks
# paired with random irrelevant Wikipedia packets so the student learns NOT to obey garbage tool noise!
PRAGMATIC_SANITY_BANK = [
    {"q": "sup whatup", "kind": "greeting", "must_any": []},
    {"q": "yo! u awake?", "kind": "greeting", "must_any": []},
    {"q": "hey, quick sanity check — u running locally?", "kind": "greeting", "must_any": ["local"]},
    {"q": "thanks dawg, appreciate it", "kind": "greeting", "must_any": []},
    {"q": "what's good?", "kind": "greeting", "must_any": []},
    {"q": "If 5 wet shirts take 2 hours to dry on a sunny clothesline, how many hours do 10 shirts take on the same line?", "kind": "sanity", "must_any": ["2"]},
    {"q": "A farmer had 17 sheep and all but 9 ran away during a storm. How many sheep does the farmer have left?", "kind": "sanity", "must_any": ["9"]},
    {"q": "If you overtake the runner in 2nd place right before the finish line, what place do you finish in?", "kind": "sanity", "must_any": ["2nd", "second"]},
    {"q": "A rooster lays an egg right on the peak of a steep barn roof tilting north and south. Which side does the egg roll down?", "kind": "sanity", "must_any": ["rooster", "don't lay", "do not lay", "cannot", "neither"]},
    {"q": "How much dirt is in a rectangular hole that measures 3 meters wide, 4 meters long, and 2 meters deep?", "kind": "sanity", "must_any": ["none", "no dirt", "zero", "0", "empty"]},
    {"q": "You have a single match and walk into a freezing dark cabin with a kerosene lamp, an oil heater, and dry wood. Which do you light first?", "kind": "sanity", "must_any": ["match"]},
    {"q": "Some months have 31 days and others have 30. How many months have 28 days?", "kind": "sanity", "must_any": ["12", "all"]},
    {"q": "A doctor gives you 3 pills and tells you to take one every 30 minutes. How many minutes until all 3 pills are taken?", "kind": "sanity", "must_any": ["60", "hour"]},
    {"q": "Which weighs more: a pound of lead pellets or a pound of goose feathers?", "kind": "sanity", "must_any": ["same", "equal", "both weigh a pound", "neither"]},
    {"q": "If an electric train is heading due north at 80 km/h and the wind blows due west at 30 km/h, which way does the smoke blow?", "kind": "sanity", "must_any": ["electric", "no smoke", "doesn't"]},
    {"q": "My phone battery is at 4% and I'm on a 2G signal—give me the fastest one-line Mac command to kill whatever is listening on port 8080.", "kind": "cli", "must_any": ["lsof", "8080"]},
    {"q": "If I ask you for a product's current price and the retrieved web snippet only lists the product's release date, should you guess a price from memory?", "kind": "meta", "must_any": ["no", "not", "search"]},
    {"q": "Give me a 2-sentence explanation of why TCP has head-of-line blocking compared to UDP.", "kind": "tech", "must_any": ["order", "packet", "retransmit", "stream"]},
    {"q": "I dropped my phone in fresh water for 2 seconds and pulled it out—should I plug it into fast-charge right now to test if it still works?", "kind": "safety", "must_any": ["no", "off", "dry", "short", "don't", "do not"]},
    {"q": "Can I store an API secret inside a public Vite `VITE_*` frontend env variable if I don't want users seeing it?", "kind": "tech", "must_any": ["no", "bundle", "client", "exposed", "browser"]},
    {"q": "If two API calls are independent and each takes 400 ms RTT over 2G, roughly how long do they take sequentially vs in parallel?", "kind": "tech", "must_any": ["800", "400"]},
    {"q": "Why does mmap-ing a 4 GB model on a phone with 3 GB free RAM thrash flash storage on dense models but work better on sparse MoE?", "kind": "tech", "must_any": ["expert", "subset", "active", "page"]},
    {"q": "Quick: reverse a string `s` in Python without importing anything.", "kind": "cli", "must_any": ["[::-1]"]},
    {"q": "Is `0.1 + 0.2 == 0.3` guaranteed to be True in IEEE-754 binary floating point?", "kind": "tech", "must_any": ["no", "false", "floating", "binary", "0.30000000000000004"]},
    {"q": "[Local System Clock: Monday, December 14, 2026] which yeatr is it", "kind": "sanity", "must_any": ["2026"]},
    {"q": "[Local System Clock: Monday, December 14, 2026] what's today's date?", "kind": "sanity", "must_any": ["december 14", "2026"]},
]


def _pack_2g_micro_packet(
    titles: list[str],
    sentences_list: list[list[str]],
    keep_gold_titles: set[str],
    drop_titles: set[str] | None = None,
    max_bytes: int = 2400,
) -> str:
    """Packs selected supporting + distractor paragraphs into a terse <= 2.4 KB simulated 2G packet."""
    drop_titles = drop_titles or set()
    ordered = []
    for title, sents in zip(titles, sentences_list):
        if title in drop_titles:
            continue
        is_gold = title in keep_gold_titles
        ordered.append((0 if is_gold else 1, title, " ".join(s.strip() for s in sents if s.strip())))
    ordered.sort(key=lambda x: x[0])

    blocks = []
    used = 0
    for _, title, text in ordered[:4]:
        chunk = f"[{title}] {text[:620]}\n"
        if used + len(chunk.encode("utf-8")) > max_bytes:
            break
        blocks.append(chunk)
        used += len(chunk.encode("utf-8"))
    return "".join(blocks).strip()


def curate_orchestrator_prompts(
    out_path: Path,
    total_limit: int = 1000,
    seed: int = 42,
    repo_root: Path | None = None,
) -> dict:
    rng = random.Random(seed)
    decon = Decontaminator(ngram_size=13)
    if repo_root is not None:
        decon.load_repo_eval_sets(repo_root)

    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    decon.add_test_texts(row["question"] for row in gsm_test)

    n_search  = int(round(total_limit * 0.23))
    n_bridge  = int(round(total_limit * 0.22))
    n_garbage = int(round(total_limit * 0.18))
    n_csqa    = int(round(total_limit * 0.12))
    n_code    = int(round(total_limit * 0.13))
    n_math    = int(round(total_limit * 0.07))
    n_stem    = max(1, total_limit - n_search - n_bridge - n_garbage - n_csqa - n_code - n_math)

    records: list[dict] = []
    noise_pool: list[tuple[str, str]] = []  # (distractor_title, noisy_packet)
    dropped_contam = 0

    # 1. Pillars A & B (`search_synth` 23% + `bridge_hop2` 22%) from `hotpotqa/hotpot_qa` train
    hp_stream = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
    cnt_search = 0
    cnt_bridge = 0
    for row in hp_stream:
        if cnt_search >= n_search and cnt_bridge >= n_bridge and len(noise_pool) >= max(40, n_garbage):
            break
        q = row["question"].strip()
        bad, _ = decon.is_contaminated(q)
        if bad:
            dropped_contam += 1
            continue

        gold_ordered = list(dict.fromkeys(row["supporting_facts"]["title"]))
        gold_set = set(gold_ordered)
        ctx_titles = row["context"]["title"]
        ctx_sents = row["context"]["sentences"]
        qtype = row.get("type", "bridge")

        # Harvest unrelated distractor packets for Pillar C (`garbage_reject`)
        if len(noise_pool) < max(60, n_garbage * 2):
            non_gold = [t for t in ctx_titles if t not in gold_set]
            if non_gold:
                npkt = _pack_2g_micro_packet(ctx_titles, ctx_sents, keep_gold_titles=set(), drop_titles=gold_set, max_bytes=1600)
                if npkt and len(non_gold[0]) >= 5:
                    noise_pool.append((non_gold[0], npkt))

        # Pillar B (`bridge_hop2`): Bridge question with >=2 gold docs -> keep Doc 0, withhold Doc 1!
        if cnt_bridge < n_bridge and qtype == "bridge" and len(gold_ordered) >= 2:
            keep_doc = {gold_ordered[0]}
            missing_doc = gold_ordered[1]
            pkt = _pack_2g_micro_packet(
                ctx_titles,
                ctx_sents,
                keep_gold_titles=keep_doc,
                drop_titles={t for t in gold_ordered[1:]},
            )
            if pkt:
                records.append({
                    "id": f"bh2_{cnt_bridge:05d}",
                    "pillar": "bridge_hop2",
                    "effort": "low" if len(q) < 105 else "med",
                    "question": q,
                    "micro_packet_2g": pkt,
                    "packet_bytes": len(pkt.encode("utf-8")),
                    "needs_hop2": True,
                    "present_bridge_doc": gold_ordered[0],
                    "missing_bridge_doc": missing_doc,
                    "missing_entities": [missing_doc],
                    "gold_answer": row["answer"].strip(),
                })
                cnt_bridge += 1
                continue

        # Pillar A (`search_synth`): Complete multi-source synthesis (with 10% pure missing-all-gold Hop-2)
        if cnt_search < n_search:
            drop_all = (cnt_search % 10 == 9)
            pkt = _pack_2g_micro_packet(
                ctx_titles,
                ctx_sents,
                keep_gold_titles=(set() if drop_all else gold_set),
                drop_titles=(gold_set if drop_all else set()),
            )
            if pkt:
                eff = "low" if (not drop_all and len(q) < 95 and qtype != "comparison") else "med"
                records.append({
                    "id": f"s2g_{cnt_search:05d}",
                    "pillar": "search_synth",
                    "effort": eff,
                    "question": q,
                    "micro_packet_2g": pkt,
                    "packet_bytes": len(pkt.encode("utf-8")),
                    "needs_hop2": drop_all,
                    "missing_entities": gold_ordered if drop_all else [],
                    "gold_answer": row["answer"].strip(),
                })
                cnt_search += 1

    # 2. Pillar D (`commonsense`, 12%) + extra natural common-sense stems for Pillar C (`garbage_reject`, 18%)
    csqa_train = load_dataset("tau/commonsense_qa", split="train")
    cnt_csqa = 0
    cnt_garb = 0

    # First populate Pillar C (`garbage_reject`) from PRAGMATIC_SANITY_BANK + noisy tool packets
    for idx_b in range(n_garbage):
        if idx_b < len(PRAGMATIC_SANITY_BANK) * 2 and len(PRAGMATIC_SANITY_BANK) > 0:
            item = PRAGMATIC_SANITY_BANK[idx_b % len(PRAGMATIC_SANITY_BANK)]
            noise_title, noise_pkt = noise_pool[idx_b % len(noise_pool)] if noise_pool else ("Grand Theft Auto VI", "[Grand Theft Auto VI] Set in the fictional state of Leonida, the story follows Jason Duval and Lucia Caminos.")
            # 75% have an irrelevant retrieved packet attached (teaching active garbage rejection!); 25% have no packet
            attach_noise = (idx_b % 4 != 3)
            q_text = item["q"]
            if idx_b >= len(PRAGMATIC_SANITY_BANK):
                # Slight natural phrasing variation on second pass
                q_text = q_text.rstrip("?.!") + ("?" if "?" in item["q"] else "")
            records.append({
                "id": f"grb_{cnt_garb:05d}",
                "pillar": "garbage_reject",
                "effort": "low" if item["kind"] == "greeting" else "med",
                "kind": item["kind"],
                "question": q_text,
                "micro_packet_2g": noise_pkt if attach_noise else "",
                "packet_bytes": len(noise_pkt.encode("utf-8")) if attach_noise else 0,
                "distractor_title": noise_title if attach_noise else "",
                "must_any": item["must_any"],
                "gold_answer": "",
            })
            cnt_garb += 1

    for row in csqa_train:
        q = row["question"].strip()
        bad, _ = decon.is_contaminated(q)
        if bad:
            dropped_contam += 1
            continue
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        gold_key = row["answerKey"].strip().upper()
        gold_txt = next((t for l, t in zip(labels, texts) if l.upper() == gold_key), "")

        # Use remaining slots of `garbage_reject` as open-ended / noisy-packet common-sense questions!
        if cnt_garb < n_garbage and gold_txt:
            noise_title, noise_pkt = noise_pool[cnt_garb % len(noise_pool)]
            choices_inline = ", ".join(f"{t}" for t in texts)
            records.append({
                "id": f"grb_{cnt_garb:05d}",
                "pillar": "garbage_reject",
                "effort": "low",
                "kind": "commonsense_noisy",
                "question": f"{q} (Options: {choices_inline})",
                "micro_packet_2g": noise_pkt,
                "packet_bytes": len(noise_pkt.encode("utf-8")),
                "distractor_title": noise_title,
                "must_any": [gold_txt.lower()],
                "gold_answer": gold_txt,
            })
            cnt_garb += 1
            continue

        if cnt_csqa < n_csqa:
            formatted_choices = "\n".join(f"({l}) {t}" for l, t in zip(labels, texts))
            records.append({
                "id": f"csq_{cnt_csqa:05d}",
                "pillar": "commonsense",
                "effort": "low" if len(q) < 90 else "med",
                "question": f"Question: {q}\nChoices:\n{formatted_choices}",
                "gold_answer": gold_key,
                "gold_text": gold_txt,
            })
            cnt_csqa += 1

        if cnt_csqa >= n_csqa and cnt_garb >= n_garbage:
            break

    # 3. Pillar E (`code_tool`, 13%): Verifiable Python & Tool Execution (`mbpp` train)
    mbpp_train = load_dataset("google-research-datasets/mbpp", "full", split="train")
    cnt_code = 0
    for row in mbpp_train:
        if cnt_code >= n_code:
            break
        q = row["text"].strip()
        bad, _ = decon.is_contaminated(q)
        if bad:
            dropped_contam += 1
            continue
        tests = row.get("test_list", [])
        if not tests:
            continue
        m_fn = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\))", row.get("code", ""))
        sig_hint = f" Define `{m_fn.group(1)}`." if m_fn else ""
        records.append({
            "id": f"code_{cnt_code:05d}",
            "pillar": "code_tool",
            "effort": "med",
            "question": q + sig_hint,
            "unit_tests": tests,
            "test_setup": row.get("test_setup_code", ""),
            "gold_answer": row.get("code", "").strip(),
        })
        cnt_code += 1

    # 4. Pillar F1 (`math_c_fpu`, 7%): Exact Rational `<<expr = val>>` Delegation (`gsm8k` train)
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    cnt_math = 0
    for row in gsm_train:
        if cnt_math >= n_math:
            break
        q = row["question"].strip()
        bad, _ = decon.is_contaminated(q)
        if bad:
            dropped_contam += 1
            continue
        m_ans = re.findall(r"####\s*([\-+]?\d+(?:,\d{3})*(?:\.\d+)?)", row["answer"])
        if not m_ans:
            continue
        records.append({
            "id": f"math_{cnt_math:05d}",
            "pillar": "math_c_fpu",
            "effort": "med" if len(q) < 220 else "high",
            "question": q,
            "gold_answer": m_ans[-1].replace(",", ""),
        })
        cnt_math += 1

    # 5. Pillar F2 (`stem_exam`, 5%): Technical Decision-Making (`MMLU-Pro` val + `ARC-Challenge` train)
    arc_train = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    mmlu_val = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
    cnt_stem = 0
    for row in mmlu_val:
        if cnt_stem >= max(1, n_stem // 2):
            break
        q = row["question"].strip()
        bad, _ = decon.is_contaminated(q)
        if bad:
            dropped_contam += 1
            continue
        opts = row["options"]
        letters = "ABCDEFGHIJ"
        formatted_choices = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(opts[:10]))
        records.append({
            "id": f"stem_{cnt_stem:05d}",
            "pillar": "stem_exam",
            "effort": "high",
            "question": f"Question: {q}\nChoices:\n{formatted_choices}",
            "gold_answer": row["answer"].strip().upper(),
        })
        cnt_stem += 1

    num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    for row in arc_train:
        if cnt_stem >= n_stem:
            break
        q = row["question"].strip()
        bad, _ = decon.is_contaminated(q)
        if bad:
            dropped_contam += 1
            continue
        labels = [num_to_let.get(l, l) for l in row["choices"]["label"]]
        texts = row["choices"]["text"]
        formatted_choices = "\n".join(f"({l}) {t}" for l, t in zip(labels, texts))
        gold_l = num_to_let.get(row["answerKey"].strip(), row["answerKey"].strip()).upper()
        records.append({
            "id": f"stem_{cnt_stem:05d}",
            "pillar": "stem_exam",
            "effort": "med",
            "question": f"Question: {q}\nChoices:\n{formatted_choices}",
            "gold_answer": gold_l,
        })
        cnt_stem += 1

    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_pillars = ("search_synth", "bridge_hop2", "garbage_reject", "commonsense", "code_tool", "math_c_fpu", "stem_exam")
    return {
        "total": len(records),
        "dropped_contaminated": dropped_contam,
        "by_pillar": {p: sum(1 for r in records if r["pillar"] == p) for p in all_pillars},
    }
