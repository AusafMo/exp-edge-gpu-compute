"""
Unit tests for `inkling-forge`:
  1. 13-gram & exact-normalized benchmark decontamination (`decontaminate.py`)
  2. 2G `<= 2.4 KB` micro-packet byte-cap & Hop-2 gold withholding (`curate.py`)
  3. Deterministic 4-pillar verification gates (`teacher.py`: rational brackets, Python unit tests, Hop-2 search, MCQA)
  4. Rural 2G evaluation grading (`bench_2g.py`)
"""

from __future__ import annotations

import unittest

from inkling_forge.bench_2g import eval_rational_and_grade_gsm8k, grade_mmlu_pro, grade_simpleqa
from inkling_forge.curate import _pack_2g_micro_packet
from inkling_forge.decontaminate import Decontaminator
from inkling_forge.teacher import verify_rollout


class TestInklingForge(unittest.TestCase):
    def test_13gram_decontamination(self) -> None:
        d = Decontaminator(ngram_size=13)
        eval_q = (
            "Janet's ducks lay sixteen eggs per day and she eats three for breakfast "
            "every morning before baking muffins for her friends"
        )
        d.add_test_texts([eval_q])

        # Exact duplicate rejected
        bad, reason = d.is_contaminated(eval_q)
        self.assertTrue(bad)
        self.assertEqual(reason, "exact_match")

        # 13-gram substring leak rejected
        leaked = "In a practice exam: ducks lay sixteen eggs per day and she eats three for breakfast every morning."
        bad2, reason2 = d.is_contaminated(leaked)
        self.assertTrue(bad2)
        self.assertEqual(reason2, "13gram_overlap")

        # Unrelated question passes
        clean_q = "A train travels 120 km in 2 hours at constant speed. Find its velocity in km/h."
        bad3, _ = d.is_contaminated(clean_q)
        self.assertFalse(bad3)

    def test_2g_micro_packet_cap_and_hop2_drop(self) -> None:
        titles = ["GoldDoc", "Distractor1", "Distractor2"]
        sents = [
            ["The capital of Tuvalu is Funafuti.", "It sits on an atoll."],
            ["Noise sentence " * 60],
            ["More noise " * 60],
        ]
        pkt_full = _pack_2g_micro_packet(titles, sents, keep_gold_titles={"GoldDoc"}, max_bytes=1200)
        self.assertLessEqual(len(pkt_full.encode("utf-8")), 1200)
        self.assertIn("Funafuti", pkt_full)

        pkt_hop2 = _pack_2g_micro_packet(titles, sents, keep_gold_titles=set(), drop_titles={"GoldDoc"}, max_bytes=1200)
        self.assertNotIn("Funafuti", pkt_hop2)

    def test_verifier_gates_all_4_pillars(self) -> None:
        # 1. Search synthesis (Hop 1 grounded)
        it_s1 = {"pillar": "search_synth", "effort": "low", "needs_hop2": False, "gold_answer": "Funafuti"}
        ok, _, tag = verify_rollout(it_s1, "<think></think>\nQuote: capital of Tuvalu is Funafuti.\nFinal Answer: Funafuti")
        self.assertTrue(ok)
        self.assertEqual(tag, "verified_2g_synthesis")

        # 2. Search Hop-2 trigger when packet lacks entity
        it_s2 = {"pillar": "search_synth", "effort": "med", "needs_hop2": True, "gold_answer": "Funafuti"}
        ok2, _, tag2 = verify_rollout(it_s2, "<think>Missing Tuvalu article.</think>\nSEARCH: Tuvalu capital atoll")
        self.assertTrue(ok2)
        self.assertEqual(tag2, "verified_hop2_request")

        # 3. Math exact rational bracket recomputation & check
        it_m = {"pillar": "math_c_fpu", "effort": "med", "gold_answer": "18"}
        # Even if teacher wrote wrong arithmetic inside <<... = 99>>, _eval_rational_brackets recomputes exact Fraction
        ok3, cleaned3, _ = verify_rollout(
            it_m,
            "<think>Compute remaining eggs and multiply by $2.</think>\n<<16 - 3 - 4 = 99>> eggs * $2 = <<9 * 2 = 18>>\n#### 18",
        )
        self.assertTrue(ok3)
        self.assertIn("<<16 - 3 - 4 = 9>>", cleaned3)

        # 4. Executable Python unit test gate
        it_c = {
            "pillar": "code_tool",
            "effort": "med",
            "unit_tests": ["assert add_sq(3, 4) == 25", "assert add_sq(0, 5) == 25"],
        }
        ok4, _, _ = verify_rollout(
            it_c,
            "<think>Return a*a + b*b.</think>\n```python\ndef add_sq(a, b):\n    return a * a + b * b\n```",
        )
        self.assertTrue(ok4)
        ok4_bad, _, _ = verify_rollout(
            it_c,
            "<think>Buggy.</think>\n```python\ndef add_sq(a, b):\n    return a + b\n```",
        )
        self.assertFalse(ok4_bad)

        # 5. STEM Exam MCQA
        it_e = {"pillar": "stem_exam", "effort": "high", "gold_answer": "G"}
        ok5, _, _ = verify_rollout(it_e, "<think>Eliminate A-F.</think>\nFinal Answer: (G)")
        self.assertTrue(ok5)

        # 6. Multi-Part Bridge Hop-2 Drilldown (`bridge_hop2`)
        it_bh = {
            "pillar": "bridge_hop2",
            "effort": "low",
            "missing_bridge_doc": "IPhone 18 Pro",
        }
        ok6, _, tag6 = verify_rollout(it_bh, "<think>Found iPhone 18 Pro, missing price.</think>\nSEARCH: iPhone 18 Pro price")
        self.assertTrue(ok6)
        self.assertEqual(tag6, "verified_bridge_hop2_drilldown")
        ok6_bad, _, _ = verify_rollout(it_bh, "<think>Guessing.</think>\nSEARCH: latest smartphone")
        self.assertFalse(ok6_bad)

        # 7. Irrelevant Tool Packet Rejection & Common Sense (`garbage_reject`)
        it_gr = {
            "pillar": "garbage_reject",
            "effort": "low",
            "kind": "sanity",
            "question": "If 5 shirts dry in 2 hours, how long for 10 shirts?",
            "distractor_title": "Grand Theft Auto",
            "must_any": ["2"],
        }
        ok7, _, tag7 = verify_rollout(it_gr, "<think>Ignore GTA packet; shirts dry in parallel.</think>\nThey still take 2 hours.")
        self.assertTrue(ok7)
        self.assertEqual(tag7, "verified_pragmatic_garbage_rejection")
        ok7_leak, _, _ = verify_rollout(it_gr, "<think></think>\nGrand Theft Auto takes 2 hours.")
        self.assertFalse(ok7_leak)

    def test_2g_graders(self) -> None:
        self.assertTrue(grade_simpleqa("<think></think>\nFinal Answer: Poet Heinrich Heine", "Henrich Heine"))
        ok_m, let = grade_mmlu_pro("<think>Option D matches.</think>\nFinal Answer: D", "D")
        self.assertTrue(ok_m)
        self.assertEqual(let, "D")
        ok_g, num, br = eval_rational_and_grade_gsm8k("Step: <<12 * 15 = 180>>\n#### 180", "180")
        self.assertTrue(ok_g)
        self.assertEqual(num, "180")
        self.assertEqual(br, 1)
        # Optional callback path (e.g. C daemon /api/calc)
        ok_cb, num_cb, br_cb = eval_rational_and_grade_gsm8k(
            "Step: <<12 * 15 = 0>>", "180", expr_eval=lambda e: "180" if e == "12 * 15" else None
        )
        self.assertTrue(ok_cb)
        self.assertEqual(num_cb, "180")
        self.assertEqual(br_cb, 1)

    def test_pinned_cache_read_only_mode(self) -> None:
        import json as _json
        import tempfile
        from pathlib import Path as _Path
        from inkling_forge.bench_industry import CachedDaemonSearchClient

        with tempfile.TemporaryDirectory() as td:
            cp = _Path(td) / "cache.json"
            cp.write_text(_json.dumps({"apollo 11": "cached snippet"}), encoding="utf-8")
            client = CachedDaemonSearchClient("http://127.0.0.1:1", cp, read_only=True)
            snip, nbytes = client.search("Apollo 11")
            self.assertEqual(snip, "cached snippet")
            self.assertGreater(nbytes, 0)
            with self.assertRaises(RuntimeError):
                client.search("never cached")
            self.assertEqual(_json.loads(cp.read_text(encoding="utf-8")), {"apollo 11": "cached snippet"})
            with self.assertRaises(RuntimeError):
                CachedDaemonSearchClient("http://127.0.0.1:1", _Path(td) / "missing.json", read_only=True)

    def test_multiturn_search_r1_loss_masking_and_abstention(self) -> None:
        from transformers import AutoTokenizer
        from inkling_forge.multiturn import (
            _extract_search_query,
            _looks_like_dictionary_meta_definition,
            encode_multiturn_qwen35,
            format_agent_sys,
        )

        self.assertEqual(_extract_search_query("<search>  iPhone 18 Pro price </search>"), "iPhone 18 Pro price")
        self.assertIsNone(_extract_search_query("No search needed here."))
        self.assertTrue(_looks_like_dictionary_meta_definition("Sup", "Sup is a casual greeting short for 'what's up'."))
        self.assertFalse(_looks_like_dictionary_meta_definition("Sup", "Hey! How's it going?"))

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True, trust_remote_code=True)
        msgs = [
            {"role": "system", "content": format_agent_sys("Monday, December 14, 2026")},
            {"role": "user", "content": "who directed Oppenheimer and what year was he born?"},
            {"role": "assistant", "reasoning_content": "Find Oppenheimer film director.", "content": "<search>Oppenheimer film director</search>"},
            {"role": "user", "content": "<tool_response>\nUNIQUE_PACKET_ALPHA Directed by Christopher Nolan.\n</tool_response>"},
            {"role": "assistant", "reasoning_content": "Now find Nolan birth year.", "content": "<search>Christopher Nolan birth year</search>"},
            {"role": "user", "content": "<tool_response>\nUNIQUE_PACKET_BETA Born 30 July 1970.\n</tool_response>"},
            {"role": "assistant", "reasoning_content": "Synthesize both facts.", "content": "Christopher Nolan (born 1970)."},
        ]
        enc = encode_multiturn_qwen35(tok, msgs)
        self.assertIsNotNone(enc)
        trained_ids = [tid for tid, lbl in zip(enc["input_ids"], enc["labels"]) if lbl != -100]
        trained_decoded = tok.decode(trained_ids)
        # Every assistant turn is trained, while retrieved `<tool_response>` passages are 100% masked!
        self.assertIn("<search>Oppenheimer film director</search>", trained_decoded)
        self.assertIn("<search>Christopher Nolan birth year</search>", trained_decoded)
        self.assertIn("Christopher Nolan (born 1970).", trained_decoded)
        self.assertNotIn("UNIQUE_PACKET_ALPHA", trained_decoded)
        self.assertNotIn("UNIQUE_PACKET_BETA", trained_decoded)

    def test_block_concatenated_sft_plus_grpo_lora_algebra(self) -> None:
        import torch

        d_out, d_in, r1, r2 = 64, 48, 16, 8
        s1, s2 = 2.0, 2.0
        b1 = torch.randn(d_out, r1) * 0.1
        a1 = torch.randn(r1, d_in) * 0.1
        b2 = torch.randn(d_out, r2) * 0.05
        a2 = torch.randn(r2, d_in) * 0.05

        exact_sum = s1 * (b1 @ a1) + s2 * (b2 @ a2)
        b_cat = torch.cat([s1 * b1, s2 * b2], dim=1)
        a_cat = torch.cat([a1, a2], dim=0)
        concat_prod = b_cat @ a_cat
        self.assertTrue(torch.allclose(exact_sum, concat_prod, atol=1e-5))

    def test_industry_graders_bfcl_frames_bamboogle_ifeval(self) -> None:
        from inkling_forge.bench_industry import (
            compute_qa_metrics,
            grade_bfcl_simple_ast,
            parse_qwen35_tool_calls,
        )
        from inkling_forge.ifeval_verifier import grade_ifeval_item

        # 1. Search-R1 / Bamboogle / FRAMES Sub-Span & Strict EM + whole-word guard
        m1 = compute_qa_metrics("<think>Citibank founded 1812.</think>\nJames Madison was president in 1812.", "james madison")
        self.assertTrue(m1["sub_em"])
        self.assertGreater(m1["f1"], 0.25)

        m_false_sub = compute_qa_metrics("There were 15 apples.", "5")
        self.assertFalse(m_false_sub["sub_em"])

        # 2. Qwen3.5 Native XML Tool Call Parser & Official BFCL Simple AST Grader
        schema = [
            {
                "name": "calculate_triangle_area",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "base": {"type": "integer"},
                        "height": {"type": "integer"},
                        "unit": {"type": "string"},
                    },
                    "required": ["base", "height"],
                },
            }
        ]
        xml_out = (
            "<think>Call calculate_triangle_area.</think>\n"
            "<tool_call>\n<function=calculate_triangle_area>\n"
            "<parameter=base>\n10\n</parameter>\n<parameter=height>\n5\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls = parse_qwen35_tool_calls(xml_out, None, schema)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "calculate_triangle_area")
        self.assertEqual(calls[0]["arguments"]["base"], 10)
        gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
        self.assertTrue(grade_bfcl_simple_ast(calls, gt, schema))
        # Wrong value fails AST check
        self.assertFalse(grade_bfcl_simple_ast([{"name": "calculate_triangle_area", "arguments": {"base": 9, "height": 5}}], gt, schema))

        # 3. Official Google IFEval Verifiers (Strict & Loose)
        g_if = grade_ifeval_item(
            ["punctuation:no_comma", "detectable_format:title", "keywords:forbidden_words"],
            [{}, {}, {"forbidden_words": ["banana"]}],
            "<think>Use commas, here, inside think only.</think>\n<<My Clean Title>>\nThis response has zero commas and avoids the fruit.",
        )
        self.assertTrue(g_if["prompt_strict"])
        self.assertTrue(g_if["prompt_loose"])

    def test_ifeval_official_parity_regressions(self) -> None:
        from inkling_forge.ifeval_verifier import grade_ifeval_item

        # Official checks use langdetect for English-case constraints; seeded deterministically.
        self.assertTrue(
            grade_ifeval_item(["change_case:english_lowercase"], [{}], "this is all lowercase english text")[
                "prompt_strict"
            ]
        )
        self.assertFalse(
            grade_ifeval_item(["change_case:english_lowercase"], [{}], "This Has Capitals")["prompt_strict"]
        )

        # Punctuation `letter` values must count the requested character, not a random letter.
        r = grade_ifeval_item(
            ["keywords:letter_frequency"],
            [{"letter": "#", "let_frequency": 4, "let_relation": "at least"}],
            "#a #b #c #d",
        )
        self.assertTrue(r["prompt_strict"])
        r = grade_ifeval_item(
            ["keywords:letter_frequency"],
            [{"letter": "!", "let_frequency": 3, "let_relation": "at least"}],
            "one! two!",
        )
        self.assertFalse(r["prompt_strict"])

        # Official paragraph splitter rejects an empty middle paragraph.
        self.assertFalse(
            grade_ifeval_item(
                ["length_constraints:number_paragraphs"], [{"num_paragraphs": 2}], "first\n***\n\n***\nlast"
            )["prompt_strict"]
        )
        self.assertTrue(
            grade_ifeval_item(
                ["length_constraints:number_paragraphs"], [{"num_paragraphs": 2}], "first\n***\nsecond"
            )["prompt_strict"]
        )

    def test_wave3_native_tools_loss_masking_and_apigen_ast(self) -> None:
        from transformers import AutoTokenizer
        from inkling_forge.multiturn import encode_multiturn_qwen35
        from inkling_forge.wave3_fc import apigen_tool_to_oai, verify_apigen_ast

        oai_tool = apigen_tool_to_oai({
            "name": "UNIQUE_TOOL_GAMMA",
            "description": "UNIQUE_SCHEMA_DESCRIPTION_DELTA",
            "parameters": {"symbol": {"type": "str", "description": "Ticker"}, "period": {"type": "int, optional", "default": 14}},
        })
        self.assertEqual(oai_tool["function"]["parameters"]["required"], ["symbol"])
        self.assertTrue(
            verify_apigen_ast(
                [{"name": "UNIQUE_TOOL_GAMMA", "arguments": {"symbol": "ETH/BTC"}}],
                [{"name": "UNIQUE_TOOL_GAMMA", "arguments": {"symbol": "ETH/BTC", "period": 14}}],
                [oai_tool],
            )
        )

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True, trust_remote_code=True)
        msgs = [
            {"role": "user", "content": "UNIQUE_USER_QUERY_EPSILON"},
            {
                "role": "assistant",
                "reasoning_content": "Call UNIQUE_TOOL_GAMMA for ETH/BTC.",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "UNIQUE_TOOL_GAMMA", "arguments": {"symbol": "ETH/BTC"}}}],
            },
        ]
        enc = encode_multiturn_qwen35(tok, msgs, tools=[oai_tool])
        self.assertIsNotNone(enc)
        trained_txt = tok.decode([tid for tid, lbl in zip(enc["input_ids"], enc["labels"]) if lbl != -100])
        # System `<tools>` schema and user prompt are 100% masked; `<think>` + `<tool_call>` XML are trained!
        self.assertNotIn("UNIQUE_SCHEMA_DESCRIPTION_DELTA", trained_txt)
        self.assertNotIn("UNIQUE_USER_QUERY_EPSILON", trained_txt)
        self.assertIn("<tool_call>", trained_txt)
        self.assertIn("<function=UNIQUE_TOOL_GAMMA>", trained_txt)

    def test_wave4_unified_native_tools_and_adaptive_empty_think(self) -> None:
        from transformers import AutoTokenizer
        from inkling_forge.bench_industry import (
            MGPU_NATIVE_TOOLS,
            _eval_rechen_expr_str,
            format_native_agent_sys,
        )
        from inkling_forge.multiturn import encode_multiturn_qwen35

        self.assertEqual(_eval_rechen_expr_str("(1960 - 1812) / 4"), "37")
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True, trust_remote_code=True)

        # 1. Verify multi-hop `role="tool"` loss masking with `MGPU_NATIVE_TOOLS` (`web_search` + `calc`)
        msgs_mh = [
            {"role": "system", "content": format_native_agent_sys()},
            {"role": "user", "content": "UNIQUE_V4_PROMPT_OMEGA"},
            {
                "role": "assistant",
                "reasoning_content": "Look up Citibank founding year.",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": {"query": "Citibank"}}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "UNIQUE_V4_WIKI_PACKET_1812"},
            {
                "role": "assistant",
                "reasoning_content": "Compute 2026 - 1812.",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "calc", "arguments": {"expression": "2026 - 1812"}}}],
            },
            {"role": "tool", "tool_call_id": "c2", "name": "calc", "content": "214"},
            {"role": "assistant", "reasoning_content": "Answer 214.", "content": "214 years."},
        ]
        enc_mh = encode_multiturn_qwen35(tok, msgs_mh, tools=MGPU_NATIVE_TOOLS)
        self.assertIsNotNone(enc_mh)
        tr_mh = tok.decode([tid for tid, lbl in zip(enc_mh["input_ids"], enc_mh["labels"]) if lbl != -100])
        self.assertNotIn("UNIQUE_V4_PROMPT_OMEGA", tr_mh)
        self.assertNotIn("UNIQUE_V4_WIKI_PACKET_1812", tr_mh)
        self.assertIn("<function=web_search>", tr_mh)
        self.assertIn("<function=calc>", tr_mh)
        self.assertIn("214 years.", tr_mh)

        # 2. Verify adaptive empty-think (`reasoning_content=""`) trains immediate `</think>` closure
        msgs_fast = [
            {"role": "user", "content": "Write two words in lowercase without commas"},
            {"role": "assistant", "reasoning_content": "", "content": "quiet river"},
        ]
        enc_fast = encode_multiturn_qwen35(tok, msgs_fast, tools=None)
        self.assertIsNotNone(enc_fast)
        tr_fast = tok.decode([tid for tid, lbl in zip(enc_fast["input_ids"], enc_fast["labels"]) if lbl != -100])
        self.assertTrue(tr_fast.lstrip().startswith("</think>"))
        self.assertIn("quiet river", tr_fast)

    def test_wave5_nothink_kv_exact_loss_masking_and_21rule_ifeval_parser(self) -> None:
        from transformers import AutoTokenizer
        from inkling_forge.bench_industry import MGPU_NATIVE_TOOLS, format_native_agent_sys
        from inkling_forge.multiturn import encode_multiturn_qwen35
        from inkling_forge.wave5_v5 import extract_verifiable_ifeval_spec_v5

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True, trust_remote_code=True)
        msgs = [
            {"role": "system", "content": format_native_agent_sys()},
            {"role": "user", "content": "UNIQUE_V5_NOTHINK_USER_Q"},
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": {"query": "Citibank founded"}}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "UNIQUE_V5_TOOL_PKT_1812"},
            {"role": "assistant", "reasoning_content": "", "content": "Citibank was founded in 1812."},
        ]
        enc = encode_multiturn_qwen35(tok, msgs, tools=MGPU_NATIVE_TOOLS, enable_thinking=False)
        self.assertIsNotNone(enc)
        trained_ids = [tid for tid, lbl in zip(enc["input_ids"], enc["labels"]) if lbl != -100]
        trained_txt = tok.decode(trained_ids)
        self.assertNotIn("<think>", trained_txt)
        self.assertNotIn("</think>", trained_txt)
        self.assertNotIn("UNIQUE_V5_NOTHINK_USER_Q", trained_txt)
        self.assertNotIn("UNIQUE_V5_TOOL_PKT_1812", trained_txt)
        self.assertIn("<function=web_search>", trained_txt)
        self.assertIn("Citibank was founded in 1812.", trained_txt)

        spec = extract_verifiable_ifeval_spec_v5(
            'Write a short note with at least 2 highlighted sections and no commas. Use the word "river" exactly 2 times. End your response with "Safe travels!"',
            declared_constraints=["a", "b", "c", "d"],
        )
        self.assertIsNotNone(spec)
        iids, _ = spec
        self.assertEqual(
            set(iids),
            {
                "punctuation:no_comma",
                "detectable_format:number_highlighted_sections",
                "keywords:frequency",
                "startend:end_checker",
            },
        )


if __name__ == "__main__":
    unittest.main()
