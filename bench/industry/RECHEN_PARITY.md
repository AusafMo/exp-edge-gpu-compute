# Rechen C-versus-Python parity audit

Date: 2026-12-18

Tool: `forge/scripts/audit_rechen_parity.py` against a live `mgpu-daemon` `/api/calc`.

Corpus:
- **45** unique `calc` expressions from the committed training data (`forge/data/*.jsonl`)
- **400** deterministic synthetic expressions (seed=42; `+ - * / // **`, parentheses, decimals, integers)

Result:
- checked: **445**
- mismatches: **0**
- daemon errors: **0**
- exact string match between `_eval_rechen_expr_str(expr)` (Python `Fraction` fallback) and C `mgpu_rechen_eval_expr_str()` via `/api/calc`.

Reproduce:
```bash
make daemon
MGPU_DATA_DIR=/tmp MGPU_WEBUI_DIR="$PWD/app/webui" MGPU_SERVER_BIN=/bin/false \
  ./build/mgpu-daemon-mac 18099 &
PYTHONPATH=forge/src python3 forge/scripts/audit_rechen_parity.py \
  --daemon-url http://127.0.0.1:18099
```
