# IFEval grader validation (official vs in-repo)

Date: 2026-12-18

## What was compared

We compared the in-repo IFEval score path against Google Research's official
[`instruction_following_eval`](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
implementation on all committed IFEval response files in this repository:

| Response file | n |
| :--- | ---: |
| `bench/industry/submissions/inkling_2b_v3/ifeval_input_response_data.jsonl` | 541 |
| `bench/industry/submissions/inkling_0_8b_v3/ifeval_input_response_data.jsonl` | 541 |
| `bench/industry/submissions/qwen35_2b_base_nothink/ifeval_input_response_data.jsonl` | 541 |
| `bench/industry/submissions/qwen35_0_8b_base_nothink/ifeval_input_response_data.jsonl` | 541 |

Total: `2,164` responses, `3,336` instruction checks per strict/loose pass.
The committed response files cover four of the evaluated runs; response files for
`v2`, the default-thinking base controls, and the `v4` runs are not committed, so
those rows could not be re-scored here.

Method: both graders receive the same response text after `</think>` stripping
(the repo harness strips thinking before grading; the official CLI does not), and
both use the HF `google/IFEval` input rows (`instruction_id_list` + `kwargs`) that
`bench_industry.py` uses. Runnable script: `forge/scripts/validate_ifeval_official.py`.
Full machine-readable output: `bench/industry/grader_validation_ifeval.json`.

## Differences found and fixes

The earlier homegrown verifier disagreed with the official checker in several
small, systematic ways (all fixed by running the official instruction classes):

- sentence counting used regex instead of NLTK Punkt;
- `change_case:english_capital/lowercase` skipped the `langdetect == "en"` check;
- paragraph splitting/filtering differed from the official splitter;
- placeholder and highlight regexes differed (`[]`, `***bold***`);
- `keywords:letter_frequency` did not use the official counter semantics;
- `combination:two_responses` empty-edge handling differed.

Two upstream reproducibility issues were handled explicitly:

1. **Unseeded `langdetect`**: upstream calls `langdetect.detect` without setting
   `DetectorFactory.seed`, so borderline language/case checks can swing scores by
   ~0.2–0.4 pts between runs. The in-repo wrapper pins `DetectorFactory.seed = 0`.
2. **`keywords:letter_frequency` punctuation bug**: the IFEval dataset includes
   `letter: "!"` and `letter: "#"`, but upstream `LetterFrequencyChecker` rejects
   non-alpha characters and samples a random ASCII letter (`random.choice`), making
   those items nondeterministic. The vendored copy uses the requested single
   character; this is the only remaining intentional behavioral difference from
   unmodified upstream.

Against unmodified upstream (with `DetectorFactory.seed = 0` and `random.seed(0)`
for reproducibility), after the vendored fix:

- prompt strict: `3 / 2,164` mismatches; prompt loose: `2 / 2,164` mismatches —
  all on `keywords:letter_frequency` punctuation items;
- instruction strict: `7 / 3,336` mismatches; instruction loose: `4 / 3,336` —
  all on `keywords:letter_frequency`;
- **all other instruction checks agree 100%** (0 mismatches).

## Old homegrown verifier vs official re-score

The committed JSON summaries were produced by the earlier homegrown verifier.
Re-scoring the same committed responses with the vendored official checker gives:

| Model response file | Old prompt strict / inst loose | Official prompt strict / inst loose | Delta (strict) |
| :--- | :---: | :---: | ---: |
| `inkling_0_8b_v3` | 16.82 / 30.34 | 16.82 / 30.46 | 0.00 |
| `inkling_2b_v3` | 40.85 / 53.24 | 39.93 / 52.76 | -0.92 |
| `qwen35_0_8b_base_nothink` | 51.94 / 65.95 | 51.39 / 65.83 | -0.55 |
| `qwen35_2b_base_nothink` | 64.70 / 77.70 | 63.77 / 77.22 | -0.93 |

Full per-metric numbers (prompt strict/loose, inst strict/loose) and mismatch
examples are in `grader_validation_ifeval.json`.

Because of this difference, existing committed IFEval JSON values should be read
as **old-verifier** numbers; future runs use the vendored official implementation
in `forge/src/inkling_forge/ifeval_verifier.py` / `official_ifeval/`.

## Dataset note

The HF `google/IFEval` dataset prompt for `key=2785` says "at least one
placeholder", while the google-research repository's `data/input_data.jsonl` says
"at least 3 placeholders". Both carry `num_placeholders: 3` in `kwargs`. The
benchmark uses the HF dataset, so validation uses the HF dataset rows to match the
evaluated prompts.

## Reproduce

```bash
# Fetch official code (not vendored for validation; separate copy from repo source)
mkdir -p third_party/instruction_following_eval
for f in evaluation_lib.py instructions.py instructions_registry.py instructions_util.py; do
  curl -fsSL "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/$f" \
    -o "third_party/instruction_following_eval/$f"
done
# deps: absl-py langdetect nltk immutabledict; nltk punkt + punkt_tab data
# HF google/IFEval input rows (also obtainable via datasets.load_dataset("google/IFEval", split="train"))
curl -fsSL https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl \
  -o third_party/instruction_following_eval/hf_input_data.jsonl
PYTHONPATH=forge/src python3 forge/scripts/validate_ifeval_official.py \
  --official-ifeval-root third_party \
  --input-data third_party/instruction_following_eval/hf_input_data.jsonl \
  --out-json bench/industry/grader_validation_ifeval.json
```
