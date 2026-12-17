# Benchmark statistics: confidence intervals and paired differences

All scores come from a **single greedy run** (`temperature = 0.0`) per model; no multi-seed repeats exist. This report adds uncertainty bounds from the committed per-item logs.

## 1. Per-split 95% Wilson CI (±1 binomial SE)

Cells: `score% [95% CI]` (`±SE`). Wilson intervals use the committed `n` and score; F1/continuous metrics are not binomial and are covered only in paired bootstrap comparisons below.

| Model | Bamboogle SubEM | FRAMES acc | BFCL Live Simple | BFCL Irrelevance | IFEval prompt-strict | GSM8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2B Base (Default `<think>`) | 20.00% [13.9–27.9] (±3.6) | 10.67% [6.7–16.6] (±2.5) | 68.22% [62.3–73.6] (±2.9) | 80.00% [74.5–84.6] (±2.6) | 1.29% [0.6–2.6] (±0.5) | 13.00% [9.0–18.4] (±2.4) |
| 2B Base (No-Think) | 24.00% [17.4–32.2] (±3.8) | 13.33% [8.8–19.7] (±2.8) | 59.69% [53.6–65.5] (±3.0) | 90.83% [86.5–93.9] (±1.9) | 64.88% [60.8–68.8] (±2.0) | 66.00% [59.2–72.2] (±3.4) |
| 2B-v3 | 23.20% [16.7–31.3] (±3.8) | 8.00% [4.6–13.5] (±2.2) | 68.99% [63.1–74.3] (±2.9) | 74.17% [68.3–79.3] (±2.8) | 39.93% [35.9–44.1] (±2.1) | 53.50% [46.6–60.3] (±3.5) |
| 2B-v4 (`<think>`) | 19.20% [13.3–27.0] (±3.5) | 14.00% [9.3–20.5] (±2.8) | 69.38% [63.5–74.7] (±2.9) | 74.58% [68.7–79.7] (±2.8) | 55.08% [50.9–59.2] (±2.1) | 66.00% [59.2–72.2] (±3.4) |
| 2B-v4 (`No-Think`) | 20.00% [13.9–27.9] (±3.6) | 10.00% [6.2–15.8] (±2.5) | 55.43% [49.3–61.4] (±3.1) | 91.25% [87.0–94.2] (±1.8) | 58.78% [54.6–62.9] (±2.1) | 67.50% [60.7–73.6] (±3.3) |
| 0.8B Base (Default `<think>`) | 0.00% [0.0–3.0] (±0.0) | 0.00% [0.0–2.5] (±0.0) | 56.59% [50.5–62.5] (±3.1) | 71.67% [65.7–77.0] (±2.9) | 1.11% [0.5–2.4] (±0.5) | 0.00% [0.0–1.9] (±0.0) |
| 0.8B Base (No-Think) | 12.80% [8.0–19.8] (±3.0) | 9.33% [5.6–15.1] (±2.4) | 35.66% [30.1–41.7] (±3.0) | 94.17% [90.5–96.5] (±1.5) | 52.68% [48.5–56.9] (±2.1) | 36.50% [30.1–43.4] (±3.4) |
| 0.8B-v3 | 10.40% [6.2–17.0] (±2.7) | 6.00% [3.2–11.0] (±1.9) | 51.94% [45.9–58.0] (±3.1) | 63.75% [57.5–69.6] (±3.1) | 16.82% [13.9–20.2] (±1.6) | 23.50% [18.2–29.8] (±3.0) |
| 0.8B-v4 (`<think>`) | 19.20% [13.3–27.0] (±3.5) | 9.33% [5.6–15.1] (±2.4) | 60.08% [54.0–65.9] (±3.0) | 63.33% [57.1–69.2] (±3.1) | 39.74% [35.7–43.9] (±2.1) | 47.50% [40.7–54.4] (±3.5) |
| 0.8B-v4 (`No-Think`) | 7.20% [3.8–13.1] (±2.3) | 8.67% [5.1–14.3] (±2.3) | 52.33% [46.2–58.4] (±3.1) | 85.83% [80.8–89.7] (±2.2) | 47.32% [43.1–51.5] (±2.1) | 29.00% [23.1–35.6] (±3.2) |

Interpretation: on ~125–258-item splits, a 95% interval is roughly ±4–8 points; single-item differences are ~0.4–0.8 pts.

## 2. Paired v4 vs Base No-Think comparisons (same items)

Exact two-sided McNemar test on discordant pairs + 95% paired bootstrap CI (10,000 resamples, seed=42). `p<0.05` rows are statistically clear; non-significant rows are within item-level uncertainty.

| Comparison | Metric | N | Base | v4 | Diff (pts) | 95% bootstrap CI | McNemar p | discordant (b/c) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| 2B-v4 (<think>) vs 2B Base No-Think | Bamboogle SubEM | 125 | 24.00% | 19.20% | -4.80 | [-12.80, +3.20] | 0.3269 | 10/16 |
| 2B-v4 (<think>) vs 2B Base No-Think | bamboogle F1 | 125 | 8.22% | 12.61% | +4.38 | [-0.62, +9.12] | — | — |
| 2B-v4 (<think>) vs 2B Base No-Think | FRAMES acc | 150 | 13.33% | 14.00% | +0.67 | [-4.67, +6.67] | 1 | 10/9 |
| 2B-v4 (<think>) vs 2B Base No-Think | frames F1 | 150 | 10.13% | 9.07% | -1.07 | [-4.60, +2.16] | — | — |
| 2B-v4 (<think>) vs 2B Base No-Think | BFCL Live Simple | 258 | 59.69% | 69.38% | +9.69 | [+3.88, +15.50] | 0.002228 | 44/19 |
| 2B-v4 (<think>) vs 2B Base No-Think | BFCL Irrelevance | 240 | 90.83% | 74.58% | -16.25 | [-21.67, -10.83] | 7.597e-09 | 5/44 |
| 2B-v4 (<think>) vs 2B Base No-Think | IFEval prompt-strict | 541 | 64.88% | 55.08% | -9.80 | [-13.86, -5.73] | 2.872e-06 | 37/90 |
| 2B-v4 (No-Think) vs 2B Base No-Think | Bamboogle SubEM | 125 | 24.00% | 20.00% | -4.00 | [-10.40, +2.40] | 0.3323 | 6/11 |
| 2B-v4 (No-Think) vs 2B Base No-Think | bamboogle F1 | 125 | 8.22% | 9.77% | +1.54 | [-2.50, +5.35] | — | — |
| 2B-v4 (No-Think) vs 2B Base No-Think | FRAMES acc | 150 | 13.33% | 10.00% | -3.33 | [-9.33, +2.67] | 0.3833 | 8/13 |
| 2B-v4 (No-Think) vs 2B Base No-Think | frames F1 | 150 | 10.13% | 6.42% | -3.71 | [-7.28, -0.57] | — | — |
| 2B-v4 (No-Think) vs 2B Base No-Think | BFCL Live Simple | 258 | 59.69% | 55.43% | -4.26 | [-9.30, +0.78] | 0.1263 | 16/27 |
| 2B-v4 (No-Think) vs 2B Base No-Think | BFCL Irrelevance | 240 | 90.83% | 91.25% | +0.42 | [-2.50, +3.33] | 1 | 7/6 |
| 2B-v4 (No-Think) vs 2B Base No-Think | IFEval prompt-strict | 541 | 64.88% | 58.78% | -6.10 | [-9.61, -2.77] | 0.0009246 | 31/64 |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | Bamboogle SubEM | 125 | 12.80% | 19.20% | +6.40 | [-1.60, +14.40] | 0.1849 | 18/10 |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | bamboogle F1 | 125 | 5.31% | 12.50% | +7.19 | [+2.42, +12.09] | — | — |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | FRAMES acc | 150 | 9.33% | 9.33% | +0.00 | [-5.33, +5.33] | 1 | 9/9 |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | frames F1 | 150 | 7.91% | 9.63% | +1.71 | [-1.36, +5.08] | — | — |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | BFCL Live Simple | 258 | 35.66% | 60.08% | +24.42 | [+18.22, +31.01] | 2.714e-12 | 75/12 |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | BFCL Irrelevance | 240 | 94.17% | 63.33% | -30.83 | [-36.67, -25.00] | 2.038e-21 | 1/75 |
| 0.8B-v4 (<think>) vs 0.8B Base No-Think | IFEval prompt-strict | 541 | 52.68% | 39.74% | -12.94 | [-17.01, -8.87] | 3.387e-09 | 36/106 |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | Bamboogle SubEM | 125 | 12.80% | 7.20% | -5.60 | [-11.20, +0.00] | 0.09229 | 3/10 |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | bamboogle F1 | 125 | 5.31% | 6.50% | +1.19 | [-2.30, +4.88] | — | — |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | FRAMES acc | 150 | 9.33% | 8.67% | -0.67 | [-6.00, +4.67] | 1 | 7/8 |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | frames F1 | 150 | 7.91% | 9.00% | +1.08 | [-1.80, +4.06] | — | — |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | BFCL Live Simple | 258 | 35.66% | 52.33% | +16.67 | [+11.24, +22.09] | 9.052e-09 | 51/8 |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | BFCL Irrelevance | 240 | 94.17% | 85.83% | -8.33 | [-12.08, -5.00] | 1.907e-06 | 0/20 |
| 0.8B-v4 (No-Think) vs 0.8B Base No-Think | IFEval prompt-strict | 541 | 52.68% | 47.32% | -5.36 | [-9.24, -1.66] | 0.006518 | 39/68 |

## 3. Baseline run-to-run spread (2B Base No-Think)

| Run | Macro avg | Note |
| :--- | ---: | :--- |
| `qwen35_2b_base_nothink` | 49.76% | top-level JSON; official-grader rescore where response logs exist |
| `qwen35_2b_base_nothink_v4harness` | 51.87% | re-scored from HF v4harness logs with vendored official graders |
| `qwen35_2b_base_nothink_v4` | 53.12% | final baseline row; IFEval/BFCL from v4harness logs, Bamboogle/FRAMES from v4fixed logs |

Spread across the three committed base runs: **3.36 macro points** (49.76, 53.12, 51.87). The runs differ in harness/cache conditions, so this is not a clean multi-seed variance estimate — but it shows baseline sensitivity at the ~1–3 pt scale, larger than several per-row deltas reported in the README.

## 4. Caveats

- Single greedy run per model (`temperature = 0.0`); no independent seeds were run, so seed variance is not measured.
- Per-item logs exist for Bamboogle, FRAMES, BFCL, and IFEval; GSM8K has only aggregate JSON scores (CI from n=200 and score, no paired test).
- `v2` 2B/0.8B and default-thinking base 2B/0.8B have no committed IFEval response logs, so their IFEval rows keep old-verifier scores and have no paired IFEval test.
- Raw JSON: `bench/industry/benchmark_statistics.json`; generator: `forge/scripts/report_benchmark_statistics.py`.
