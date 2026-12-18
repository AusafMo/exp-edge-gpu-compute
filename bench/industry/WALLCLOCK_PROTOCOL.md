# Matched-cache wall-clock protocol

The committed tables intentionally omit wall-clock times because the 2026-12-15 runs
mixed cold and warm states of the gitignored `wiki_search_cache.json` (e.g. the
1,514-item baseline pair differed 4–4.6×: 696.1s vs 173.2s on 2B, 550.8s vs 119.8s
on 0.8B). This is the protocol to produce a clean timing table when GPU time is
available.

## Protocol

1. **Warm-up (not timed):** run the benchmark once for the model/config with a
   dedicated cache file (e.g. `bench/wiki_wallclock_cache.json`) so all queries the
   model produces are populated.
2. Freeze the cache: compute its SHA-256 and save a copy of it in the output dir.
3. **Timed runs:** run the exact same config `--repeats` times (default 3) with
   `--cache-read-only --cache-sha256 <hash>`:
   - any cache miss aborts the run (no network fetch during timing);
   - the cache is never written; the hash is re-checked after each run;
   - report median / min / max wall-clock and completion-token totals.
4. Run all compared models back-to-back on the same GPU session, using the same
   frozen cache when possible (or a per-model frozen cache if the full union is
   impractical; document which).

## Command

```bash
# One model (warm-up + 3 read-only timed runs)
python forge/scripts/run_pinned_wallclock.py \
  --label "Inkling-2-Distill-Qwen3.5-2B-v4" --slug inkling_2b_v4 \
  --engine-url http://127.0.0.1:18081 --daemon-url http://127.0.0.1:18080 \
  --cache-path bench/wiki_wallclock_cache.json \
  --out-dir bench/wallclock_out --repeats 3 -- --frames-n 150
```

The script writes `wallclock_summary.json` with per-run `wall_s`,
`total_elapsed_s`, split-time sums, macro average, completion-token totals, the
frozen cache SHA-256, and median/min/max. Repeat for base/v4 (`--no-think` where
applicable); no wall-clock numbers are committed yet because the GPU is not
currently available.

Implementation hooks in `bench_industry.py` / `cli.py`:
`--cache-read-only` (pinned read-only search cache; fail on miss),
`--cache-sha256` (verify cache hash before and after the run).
