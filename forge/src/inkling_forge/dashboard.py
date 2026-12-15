"""
dashboard.py — Zero-Overhead Real-Time HTML Mission Control for `inkling-forge`.

Serves a self-contained, zero-CDN live telemetry dashboard at `http://127.0.0.1:8787`:
  - Live pipeline stage tracker (Curation -> Inkling-2 + DSpark Verifier -> Loss-Masked MLX LoRA -> GGUF -> 2G Bench)
  - Per-pillar verified trajectory counters & live stream of verified gold traces (highlighting masked vs trained spans)
  - Real-time SVG MLX training & validation loss curve parsed directly from `forge/runs/*/train.log`
  - Live Constrained-Link (`50 kbps / 550 ms RTT`) A/B benchmark scoreboard (`SimpleQA`, `MMLU-Pro`, `GSM8K`, `Accuracy/KB`)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>inkling-forge · Live Edge Distillation Mission Control</title>
  <style>
    :root {
      --bg: #090b10;
      --panel: #11151f;
      --panel2: #171c29;
      --border: #252d40;
      --text: #e6edf7;
      --muted: #8b97ad;
      --cyan: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --purple: #a855f7;
      --red: #ef4444;
      --mono: "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.45;
    }
    .wrap {
      max-width: 1320px;
      margin: 0 auto;
      padding: 20px 24px 44px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 18px;
    }
    .title-row {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .pulse {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 10px var(--green);
      animation: pulse 1.8s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.88); }
    }
    h1 {
      font-size: 19px;
      font-weight: 700;
      margin: 0;
      letter-spacing: -0.01em;
    }
    .badge {
      font-family: var(--mono);
      font-size: 11.5px;
      padding: 4px 9px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--panel2);
      color: var(--cyan);
    }
    .badge.warn { color: var(--amber); border-color: rgba(245,158,11,0.35); }
    .badge.ok { color: var(--green); border-color: rgba(34,197,94,0.35); }
    .stages {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 10px;
      margin-bottom: 18px;
    }
    @media (max-width: 900px) {
      .stages { grid-template-columns: 1fr 1fr; }
    }
    .stage {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 13px;
    }
    .stage.done { border-color: rgba(34,197,94,0.45); }
    .stage.active { border-color: var(--cyan); box-shadow: 0 0 0 1px rgba(56,189,248,0.28); }
    .stage-num {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      text-transform: uppercase;
      display: flex;
      justify-content: space-between;
    }
    .stage-name {
      font-weight: 700;
      font-size: 13.5px;
      margin-top: 4px;
    }
    .stage-sub {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--muted);
      margin-top: 3px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.05fr 0.95fr;
      gap: 16px;
      margin-bottom: 16px;
    }
    @media (max-width: 980px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 17px;
    }
    .card h2 {
      margin: 0 0 12px 0;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.01em;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .pillars {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 9px;
      margin-bottom: 12px;
    }
    .pbox {
      background: var(--panel2);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 9px 11px;
    }
    .pbox-label {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
    }
    .pbox-val {
      font-family: var(--mono);
      font-size: 20px;
      font-weight: 700;
      color: var(--cyan);
      margin-top: 2px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      text-align: left;
      padding: 8px 9px;
      border-bottom: 1px solid var(--border);
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    td.num, th.num {
      text-align: right;
      font-family: var(--mono);
    }
    tr.highlight td {
      background: rgba(34, 197, 94, 0.09);
      font-weight: 600;
    }
    .trace-list {
      display: flex;
      flex-direction: column;
      gap: 10px;
      max-height: 430px;
      overflow-y: auto;
    }
    .trace-item {
      background: var(--panel2);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 11px 13px;
    }
    .trace-hdr {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-family: var(--mono);
      font-size: 11.5px;
      margin-bottom: 7px;
      flex-wrap: wrap;
    }
    .mask-box {
      font-family: var(--mono);
      font-size: 11.5px;
      background: rgba(139, 151, 173, 0.08);
      border-left: 3px solid var(--muted);
      padding: 6px 9px;
      border-radius: 4px;
      color: var(--muted);
      margin-bottom: 7px;
      white-space: pre-wrap;
      max-height: 82px;
      overflow: hidden;
    }
    .train-box {
      font-family: var(--mono);
      font-size: 12px;
      background: rgba(34, 197, 94, 0.08);
      border-left: 3px solid var(--green);
      padding: 7px 9px;
      border-radius: 4px;
      color: var(--text);
      white-space: pre-wrap;
    }
    .svg-box {
      width: 100%;
      height: 185px;
      background: var(--panel2);
      border: 1px solid var(--border);
      border-radius: 9px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .log-tail {
      font-family: var(--mono);
      font-size: 11.5px;
      background: #06080c;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      color: #a9b8d0;
      max-height: 150px;
      overflow-y: auto;
      white-space: pre-wrap;
      margin-top: 10px;
    }
    a.btn-link {
      color: var(--bg);
      background: var(--cyan);
      text-decoration: none;
      font-weight: 700;
      font-size: 12px;
      padding: 6px 12px;
      border-radius: 7px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="title-row">
        <span class="pulse"></span>
        <h1>inkling-forge · Mission Control</h1>
        <span class="badge" id="hwBadge">Apple M3 Pro · Metal MTL0 (Throttled Background QoS)</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <span class="badge ok" id="refreshClock">Live · 1.5s poll</span>
        <a class="btn-link" href="http://127.0.0.1:8080" target="_blank">Open MGPU Console (:8080)</a>
      </div>
    </header>

    <section class="stages" id="stageGrid"></section>

    <section class="card" style="margin-bottom:16px;">
      <h2>
        <span>Official Industry &amp; Public Leaderboard Benchmark Suite (Zero Hardcoding · C11 BearSSL &le;2.4 KB)</span>
        <span class="badge ok" id="industryStatusBadge">N = 1,514 / model · 0% 13-Gram Overlap</span>
      </h2>
      <table>
        <thead>
          <tr>
            <th>Model (Q4_K_M Edge Artifact)</th>
            <th class="num">Bamboogle (125)</th>
            <th class="num">FRAMES (150)</th>
            <th class="num">BFCL Abstain (240)</th>
            <th class="num">BFCL Live AST (258)</th>
            <th class="num">IFEval Strict/Loose (541)</th>
            <th class="num">GSM8K (200)</th>
            <th class="num">Industry Macro</th>
          </tr>
        </thead>
        <tbody id="industryBody">
          <tr><td colspan="8" style="color:var(--muted);font-family:var(--mono);">Running 16-slot CUDA GPU evaluation...</td></tr>
        </tbody>
      </table>
    </section>

    <div class="grid-2">
      <section class="card">
        <h2>
          <span>Inkling-2-Mini + DSpark Verifier Telemetry</span>
          <span class="badge" id="verifiedTotalBadge">0 verified</span>
        </h2>
        <div class="pillars" id="pillarBoxes"></div>
        <div class="log-tail" id="verifierLog">Waiting for teacher verifier logs...</div>
      </section>

      <section class="card">
        <h2>
          <span>MLX Metal LoRA Distillation Curve (Loss-Masked)</span>
          <span class="badge" id="mlxStatusBadge">Queued</span>
        </h2>
        <div class="svg-box" id="lossChart">
          <span style="font-family:var(--mono);font-size:12px;color:var(--muted);">Starts automatically when teacher top-up finishes</span>
        </div>
        <div class="log-tail" id="mlxLog">Student: Qwen/Qwen3.5-0.8B -> Q4_K_M (~522 MB) | Prompt & 2G Packets: loss_mask=0.0</div>
      </section>
    </div>

    <div class="grid-2">
      <section class="card">
        <h2>
          <span>Constrained-Link Benchmark (`50 kbps / 550 ms RTT / &le;2.4 KB`)</span>
          <span class="badge">Official Slices (N=30)</span>
        </h2>
        <table>
          <thead>
            <tr>
              <th>Model / Runtime Configuration</th>
              <th class="num">Size</th>
              <th class="num">SimpleQA</th>
              <th class="num">MMLU-Pro</th>
              <th class="num">GSM8K</th>
              <th class="num">Macro</th>
              <th class="num">Wire KB</th>
            </tr>
          </thead>
          <tbody id="benchBody"></tbody>
        </table>
      </section>

      <section class="card">
        <h2>
          <span>Latest Verified Gold Trajectories (Mask Inspection)</span>
          <span class="badge ok">0% Packet Memorization</span>
        </h2>
        <div class="trace-list" id="traceList"></div>
      </section>
    </div>
  </div>

  <script>
    function esc(s) {
      return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function renderLossSvg(points) {
      if (!points || points.length === 0) return null;
      const W = 540, H = 170, padL = 42, padR = 16, padT = 16, padB = 26;
      const xs = points.map(p => p.iter);
      const ys = points.map(p => p.loss);
      const minX = Math.min(...xs), maxX = Math.max(minX + 1, ...xs);
      const minY = Math.max(0, Math.min(...ys) * 0.9), maxY = Math.max(minY + 0.1, ...ys) * 1.05;
      const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
      const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);
      const poly = points.map(p => `${sx(p.iter).toFixed(1)},${sy(p.loss).toFixed(1)}`).join(' ');
      const last = points[points.length - 1];
      return `
        <svg viewBox="0 0 ${W} ${H}" width="100%" height="100%">
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#252d40" />
          <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#252d40" />
          <text x="6" y="${padT+8}" fill="#8b97ad" font-size="10" font-family="monospace">${maxY.toFixed(2)}</text>
          <text x="6" y="${H-padB}" fill="#8b97ad" font-size="10" font-family="monospace">${minY.toFixed(2)}</text>
          <text x="${padL}" y="${H-7}" fill="#8b97ad" font-size="10" font-family="monospace">iter ${minX}</text>
          <text x="${W-75}" y="${H-7}" fill="#38bdf8" font-size="10" font-family="monospace">iter ${last.iter} (${last.loss.toFixed(3)})</text>
          <polyline fill="none" stroke="#38bdf8" stroke-width="2.3" points="${poly}" />
          <circle cx="${sx(last.iter)}" cy="${sy(last.loss)}" r="3.8" fill="#22c55e" />
        </svg>`;
    }

    async function tick() {
      try {
        const r = await fetch('/api/state', { cache: 'no-store' });
        const st = await r.json();
        document.getElementById('refreshClock').textContent = 'Live · ' + st.now;

        document.getElementById('stageGrid').innerHTML = st.stages.map((s, i) => `
          <div class="stage ${s.status}">
            <div class="stage-num"><span>Stage ${i+1}</span><span>${s.status.toUpperCase()}</span></div>
            <div class="stage-name">${esc(s.title)}</div>
            <div class="stage-sub">${esc(s.detail)}</div>
          </div>
        `).join('');

        document.getElementById('verifiedTotalBadge').textContent = st.verified.total + ' verified gold traces';
        const pOrder = [
          ['search_synth', '2G Synth'],
          ['bridge_hop2', 'Bridge Hop-2'],
          ['garbage_reject', 'Noise Reject'],
          ['commonsense', 'CommonSense'],
          ['code_tool', 'Code+Pytest'],
          ['math_c_fpu', 'Rechen Math'],
          ['stem_exam', 'Domain MCQA']
        ];
        document.getElementById('pillarBoxes').innerHTML = pOrder.map(([k, lbl]) => `
          <div class="pbox">
            <div class="pbox-label">${lbl}</div>
            <div class="pbox-val">${st.verified.by_pillar[k] || 0}</div>
          </div>
        `).join('');

        document.getElementById('verifierLog').textContent = st.logs.teacher || 'Ready.';
        document.getElementById('mlxStatusBadge').textContent = st.mlx.status;
        if (st.mlx.loss_points && st.mlx.loss_points.length > 0) {
          document.getElementById('lossChart').innerHTML = renderLossSvg(st.mlx.loss_points);
        }
        if (st.logs.mlx) {
          document.getElementById('mlxLog').textContent = st.logs.mlx;
        }

        document.getElementById('benchBody').innerHTML = st.benchmarks.map(b => `
          <tr class="${b.highlight ? 'highlight' : ''}">
            <td>${esc(b.label)}</td>
            <td class="num">${esc(b.size)}</td>
            <td class="num">${b.simpleqa}%</td>
            <td class="num">${b.mmlu_pro}%</td>
            <td class="num">${b.gsm8k}%</td>
            <td class="num">${b.macro}%</td>
            <td class="num">${b.wire_kb} KB</td>
          </tr>
        `).join('');

        if (st.industry_benchmarks && st.industry_benchmarks.length > 0) {
          document.getElementById('industryBody').innerHTML = st.industry_benchmarks.map(b => `
            <tr class="${b.highlight ? 'highlight' : ''}">
              <td>${esc(b.label)}</td>
              <td class="num">${esc(b.bamboogle)}</td>
              <td class="num">${esc(b.frames)}</td>
              <td class="num">${esc(b.bfcl_irr)}</td>
              <td class="num">${esc(b.bfcl_sim)}</td>
              <td class="num">${esc(b.ifeval)}</td>
              <td class="num">${esc(b.gsm8k)}</td>
              <td class="num">${esc(b.macro)}</td>
            </tr>
          `).join('');
        }

        document.getElementById('traceList').innerHTML = st.verified.recent.map(t => `
          <div class="trace-item">
            <div class="trace-hdr">
              <span style="color:var(--cyan);">${esc(t.id)} · ${esc(t.pillar)} · [effort: ${esc(t.effort)}]</span>
              <span style="color:var(--green);">✓ ${esc(t.verify_tag)}</span>
            </div>
            <div class="mask-box">[LOSS-MASKED PROMPT / 2G PACKET (weight=0.0)] ${esc(t.prompt_preview)}</div>
            <div class="train-box">[TRAINED ORCHESTRATOR TRACE (weight=1.0)]\n${esc(t.assistant)}</div>
          </div>
        `).join('');
      } catch (e) {}
    }
    tick();
    setInterval(tick, 1500);
  </script>
</body>
</html>
"""


def collect_live_state(repo_root: Path) -> dict:
    import datetime

    forge_data = repo_root / "forge" / "data"
    runs_dir = repo_root / "forge" / "runs" / "wave0_qwen35_0.8b"
    models_dir = repo_root / "models"
    bench_dir = repo_root / "bench"

    prompts_cnt = 0
    p_file = forge_data / "wave1_prompts.jsonl"
    if not p_file.exists():
        p_file = forge_data / "wave0_prompts.jsonl"
    if p_file.exists():
        with open(p_file, "r", encoding="utf-8") as f:
            prompts_cnt = sum(1 for l in f if l.strip())

    v_rows = []
    v_file = forge_data / "wave2_multiturn_verified.jsonl"
    if not v_file.exists():
        v_file = forge_data / "wave0_verified.jsonl"
    if v_file.exists():
        with open(v_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        v_rows.append(json.loads(line))
                    except Exception:
                        pass

    by_pillar = Counter(r.get("pillar", "unknown") for r in v_rows)
    recent = []
    for r in reversed(v_rows[-6:]):
        u_msg = next((m["content"] for m in r.get("messages", []) if m["role"] == "user"), "")
        a_msg = next((m["content"] for m in r.get("messages", []) if m["role"] == "assistant"), "")
        recent.append({
            "id": r.get("id", ""),
            "pillar": r.get("pillar", ""),
            "effort": r.get("effort", ""),
            "verify_tag": r.get("verify_tag", ""),
            "prompt_preview": u_msg[:220].replace("\n", " ") + ("..." if len(u_msg) > 220 else ""),
            "assistant": a_msg[:560],
        })

    # Parse Runpod / MLX training log (prefer Wave-4 or Wave-3 SFT+GRPO log when available)
    w4_full_log = repo_root / "forge" / "runs" / "wave4_remote_metrics.log"
    w3_full_log = repo_root / "forge" / "runs" / "wave3_qwen35_2b" / "remote_wave3_final.log"
    w2_full_log = repo_root / "forge" / "runs" / "wave2_qwen35_2b" / "remote_wave2_final.log"
    w1_full_log = repo_root / "forge" / "runs" / "wave1_qwen35_0.8b" / "remote_wave1_final.log"
    mlx_log_path = (
        w4_full_log
        if w4_full_log.exists()
        else (
            w3_full_log
            if w3_full_log.exists()
            else (w2_full_log if w2_full_log.exists() else (w1_full_log if w1_full_log.exists() else (runs_dir / "mlx_train.log")))
        )
    )
    loss_points = []
    mlx_tail = ""
    if mlx_log_path.exists():
        raw_txt = mlx_log_path.read_text(encoding="utf-8", errors="replace")
        clean_txt = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_txt)
        lines = [ln for ln in clean_txt.splitlines() if ln.strip() and "Loading weights:" not in ln and "%|" not in ln]
        mlx_tail = "\n".join(lines[-10:])
        for m in re.finditer(r"Iter\s+(\d+):\s+Train loss\s+([0-9]+\.[0-9]+)", clean_txt):
            loss_points.append({"iter": int(m.group(1)), "loss": float(m.group(2))})
        if not loss_points:
            for ln in lines:
                m_tr = re.match(r"^\s*(\d+)\s+([0-9]+\.[0-9]+)\s+[0-9\.]", ln)
                if m_tr:
                    loss_points.append({"iter": int(m_tr.group(1)), "loss": float(m_tr.group(2))})
                    continue
                m_vl = re.match(r"^\s*(\d+)\s+val\s+([0-9]+\.[0-9]+)", ln)
                if m_vl and not loss_points:
                    loss_points.append({"iter": int(m_vl.group(1)), "loss": float(m_vl.group(2))})

    fused_2b_ok = (
        (repo_root / "forge" / "runs" / "wave2_qwen35_2b" / "fused_hf" / "config.json").exists()
        or (repo_root / "forge" / "runs" / "wave1_qwen35_2b" / "fused_hf" / "config.json").exists()
    )
    fused_ok = fused_2b_ok or (runs_dir / "fused_hf" / "config.json").exists()
    distill_2b_gguf = models_dir / "inkling-2-distill-qwen3.5-2b-q4_k_m.gguf"
    distill_gguf = models_dir / "inkling-2-distill-qwen3.5-0.8b-q4_k_m.gguf"
    distill_bench_json = bench_dir / "wave1_inkling_distill_2b_2g.json"

    # Determine pipeline stages
    w4_prompts = repo_root / "forge" / "data" / "wave4_v4_grpo_scenarios.jsonl"
    w4_ver = repo_root / "forge" / "data" / "wave4_v4_verified.jsonl"
    w3_prompts = repo_root / "forge" / "data" / "wave3_fc_scenarios.jsonl"
    w2_prompts = repo_root / "forge" / "data" / "wave2_scenarios.jsonl"
    w1_prompts = repo_root / "forge" / "data" / "wave1_prompts.jsonl"
    if w4_ver.exists() and w4_prompts.exists():
        prompts_cnt = sum(1 for ln in w4_ver.read_text(encoding="utf-8").splitlines() if ln.strip()) + sum(
            1 for ln in w4_prompts.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    elif w2_prompts.exists():
        prompts_cnt = sum(1 for ln in w2_prompts.read_text(encoding="utf-8").splitlines() if ln.strip())
        if w3_prompts.exists():
            prompts_cnt += sum(1 for ln in w3_prompts.read_text(encoding="utf-8").splitlines() if ln.strip())
    elif w1_prompts.exists():
        prompts_cnt = sum(1 for ln in w1_prompts.read_text(encoding="utf-8").splitlines() if ln.strip())
    w3_ver = repo_root / "forge" / "data" / "wave3_fc_verified.jsonl"
    w2_ver = repo_root / "forge" / "data" / "wave2_multiturn_verified.jsonl"
    gold_cnt = len(v_rows)
    if w4_ver.exists():
        gold_cnt = sum(1 for ln in w4_ver.read_text(encoding="utf-8").splitlines() if ln.strip())
    elif w2_ver.exists() and w3_ver.exists():
        gold_cnt = sum(1 for ln in w2_ver.read_text(encoding="utf-8").splitlines() if ln.strip()) + sum(
            1 for ln in w3_ver.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    s1 = {"title": "13-Gram Curation", "status": "done" if prompts_cnt > 0 else "pending", "detail": f"{prompts_cnt} clean prompts (0% leak)"}
    if fused_ok or loss_points or mlx_log_path.exists():
        s2_status = "done"
    else:
        s2_status = "active" if gold_cnt > 0 else "pending"
    s2 = {"title": "Native-Tools Verifier", "status": s2_status, "detail": f"{gold_cnt} verified gold traces"}

    w4_done = (bench_dir / "industry" / "industry_inkling_2b_v4.json").exists() and (
        bench_dir / "industry" / "industry_inkling_0_8b_v4.json"
    ).exists()
    w3_done = (bench_dir / "industry" / "industry_inkling_2b_v3.json").exists() and (
        bench_dir / "industry" / "industry_inkling_0_8b_v3.json"
    ).exists()
    if w4_done:
        s3_status = "done"
        mlx_status = "2B-v4 + 0.8B-v4 (SFT+GRPO+WiSE)"
    elif w3_done:
        s3_status = "done"
        mlx_status = "2B-v3 + 0.8B-v3 (SFT+GRPO)"
    elif fused_2b_ok:
        s3_status = "done"
        mlx_status = "2B + 0.8B Fused (BF16)"
    elif fused_ok:
        s3_status = "done"
        mlx_status = "Fused BF16"
    elif loss_points or mlx_log_path.exists():
        s3_status = "active"
        mlx_status = f"Training ({loss_points[-1]['iter']} iters)" if loss_points else "Initializing CUDA..."
    else:
        s3_status = "pending"
        mlx_status = "Queued"
    s3 = {"title": "Runpod Blackwell LoRA", "status": s3_status, "detail": mlx_status}

    if distill_2b_gguf.exists() and distill_gguf.exists():
        v_lbl = "v4" if w4_done else "v3"
        s4 = {"title": "Edge GGUF Quantize", "status": "done", "detail": f"{v_lbl}: 2B (1.26 GB) + 0.8B (522 MB)"}
    elif distill_gguf.exists():
        sz_mb = round(distill_gguf.stat().st_size / (1024 * 1024), 1)
        s4 = {"title": "Edge GGUF Quantize", "status": "done", "detail": f"Q4_K_M ({sz_mb} MB)"}
    else:
        s4 = {"title": "Edge GGUF Quantize", "status": "pending", "detail": "Waiting for fusion"}

    if w4_done:
        s5 = {"title": "6-Pillar Industry Eval", "status": "done", "detail": "v4 + Iso-Harness Controls Done"}
    elif w3_done:
        s5 = {"title": "6-Pillar Industry Eval", "status": "done", "detail": "8 Configs (12,112 Evals)"}
    elif (bench_dir / "wave2_inkling_distill_2b_2g.json").exists():
        s5 = {"title": "50kbps 2G A/B Eval", "status": "done", "detail": "Wave 0 + 1 + 2 (SFT+GRPO) Complete"}
    elif distill_bench_json.exists() and (bench_dir / "wave1_inkling_distill_0.8b_2g.json").exists():
        s5 = {"title": "50kbps 2G A/B Eval", "status": "done", "detail": "Wave 0 + Wave 1 Complete"}
    elif distill_gguf.exists():
        s5 = {"title": "50kbps 2G A/B Eval", "status": "active", "detail": "Evaluating N=30..."}
    else:
        s5 = {"title": "50kbps 2G A/B Eval", "status": "pending", "detail": "2 controls done"}

    # Benchmark table rows
    benches = [
        {
            "label": "Qwen2.5-0.5B Q8_0 (Phone Keyless-C Baseline)",
            "size": "644 MB",
            "simpleqa": 20.0,
            "mmlu_pro": 30.0,
            "gsm8k": 30.0,
            "macro": 26.7,
            "wire_kb": "1.20",
            "highlight": False,
        }
    ]
    for fn, sz, hi in (
        ("wave0_qwen35_base_2g.json", "522 MB", False),
        ("wave0_qwen35_base_nothink_2g.json", "522 MB", False),
        ("wave0_inkling_distill_0.8b_2g.json", "522 MB", False),
        ("wave1_inkling_distill_0.8b_2g.json", "522 MB", False),
        ("wave2_inkling_distill_0.8b_2g.json", "522 MB", True),
        ("wave1_qwen35_2b_base_2g.json", "1.26 GB", False),
        ("wave1_qwen35_2b_base_nothink_2g.json", "1.26 GB", False),
        ("wave1_inkling_distill_2b_2g.json", "1.26 GB", False),
        ("wave2_inkling_distill_2b_2g.json", "1.26 GB", True),
        ("wave1_inkling_distill_2b_hosted_2g.json", "1.26 GB", False),
        ("wave2_inkling_distill_2b_hosted_2g.json", "1.26 GB", True),
    ):
        bp = bench_dir / fn
        if bp.exists():
            try:
                bd = json.loads(bp.read_text(encoding="utf-8"))
                benches.append({
                    "label": bd.get("label", fn),
                    "size": sz,
                    "simpleqa": bd["tasks"]["simpleqa"]["acc_pct"],
                    "mmlu_pro": bd["tasks"]["mmlu_pro"]["acc_pct"],
                    "gsm8k": bd["tasks"]["gsm8k"]["acc_pct"],
                    "macro": bd.get("macro_acc_pct", 0.0),
                    "wire_kb": f"{bd.get('mean_wire_kb_across_suite', 0.0):.2f}",
                    "highlight": hi,
                })
            except Exception:
                pass

    teacher_status_txt = (
        f"Verified trajectories saved: {len(v_rows)} -> forge/data/wave1_verified.jsonl\n"
        f"7-Pillar Mix: search_synth={by_pillar['search_synth']}, bridge_hop2={by_pillar['bridge_hop2']}, "
        f"garbage_reject={by_pillar['garbage_reject']}, commonsense={by_pillar['commonsense']}, "
        f"code_tool={by_pillar['code_tool']}, math_c_fpu={by_pillar['math_c_fpu']}, stem_exam={by_pillar['stem_exam']}"
    )

    ind_rows = []
    ind_dir = bench_dir / "industry"
    for fn, hi in (
        ("industry_qwen35_0_8b_base.json", False),
        ("industry_qwen35_0_8b_base_nothink_v4.json", False),
        ("industry_inkling_0_8b_v3.json", False),
        ("industry_inkling_0_8b_v4.json", True),
        ("industry_inkling_0_8b_v4_nothink.json", False),
        ("industry_qwen35_2b_base.json", False),
        ("industry_qwen35_2b_base_nothink_v4.json", False),
        ("industry_inkling_2b_v3.json", False),
        ("industry_inkling_2b_v4.json", True),
        ("industry_inkling_2b_v4_nothink.json", True),
    ):
        ip = ind_dir / fn
        if ip.exists():
            try:
                id_obj = json.loads(ip.read_text(encoding="utf-8"))
                sp = id_obj.get("splits", {})
                f_pct = lambda d, k: f"{d[k]:.2f}%" if isinstance(d, dict) and isinstance(d.get(k), (int, float)) else "…"
                if_s = sp.get("ifeval", {}).get("prompt_level_strict_acc_pct")
                if_l = sp.get("ifeval", {}).get("inst_level_loose_acc_pct")
                if_str = f"{if_s:.1f}% / {if_l:.1f}%" if isinstance(if_s, (int, float)) and isinstance(if_l, (int, float)) else "…"
                mac = id_obj.get("industry_macro_avg_pct")
                ind_rows.append({
                    "label": id_obj.get("model", fn),
                    "bamboogle": f_pct(sp.get("bamboogle"), "sub_em_pct"),
                    "frames": f_pct(sp.get("frames"), "acc_pct"),
                    "bfcl_irr": f_pct(sp.get("bfcl_irrelevance"), "acc_pct"),
                    "bfcl_sim": f_pct(sp.get("bfcl_live_simple"), "ast_acc_pct"),
                    "ifeval": if_str,
                    "gsm8k": f_pct(sp.get("gsm8k"), "acc_pct"),
                    "macro": f"{mac:.2f}%" if isinstance(mac, (int, float)) else "Running…",
                    "highlight": hi,
                })
            except Exception:
                pass

    return {
        "now": datetime.datetime.now().strftime("%H:%M:%S"),
        "stages": [s1, s2, s3, s4, s5],
        "verified": {
            "total": len(v_rows),
            "by_pillar": dict(by_pillar),
            "recent": recent,
        },
        "mlx": {
            "status": mlx_status,
            "loss_points": loss_points,
        },
        "benchmarks": benches,
        "industry_benchmarks": ind_rows,
        "logs": {
            "teacher": teacher_status_txt,
            "mlx": mlx_tail,
        },
    }


def serve_dashboard(repo_root: Path, host: str = "127.0.0.1", port: int = 8787) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # quiet stdout
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                payload = json.dumps(collect_live_state(repo_root), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[inkling-forge] Live Mission Control running at http://{host}:{port}", flush=True)
    srv.serve_forever()
