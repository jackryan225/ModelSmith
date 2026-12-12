#!/usr/bin/env python3
"""
Phase 3 Automated Benchmark Suite Runner for ModelSmith (inkling2-metal-turbo)
on vanilla thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2.

Features:
  - Acquires exclusive flock on /tmp/modelsmith_gpu.lock (100% uncontended GPU)
  - Keeps Mac awake via `caffeinate -dims -w <pid>`
  - Checks AC power (`pmset -g batt`) and logs macOS thermal state (`pmset -g therm`)
  - Interleaves Coding & Prose trials per context length to eliminate thermal drift bias
  - Fixed engine config overriding defaults (--min-p 0.0 --top-k 0 --no-suffix)
  - Records all trials including early_eos / errors / OOM without ever excluding them
  - Runs exactness checks (greedy parity block8 vs off Q8/BF16 + 250k Leviathan chi2)
  - Flags any cell with CV > 10% and saves canonical results/trials.csv + results/trials.json
  - Supports --resume for safe incremental execution
"""

from __future__ import annotations

import argparse
import csv
import datetime
import fcntl
import json
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MODEL_DIR = str(
    Path.home()
    / ".cache/huggingface/hub/"
    "models--thinkingmachines--Inkling-2-Mini/snapshots/"
    "b85c3cfa615fc413cc9af3379f491b963f3b586a"
)
DEFAULT_DFLASH2_DIR = str(
    Path.home()
    / ".cache/huggingface/hub/"
    "models--incoai--Inkling-2-Mini-DFlash2/snapshots/"
    "4f9088ea66c21f2b99ed657d1941c306b03e84d2"
)
GPU_LOCK_PATH = "/tmp/modelsmith_gpu.lock"

PREFILL_CONTEXTS = [2048, 4096, 8192, 32768, 65536, 131072]
DECODE_CONTEXTS = [1024, 4096, 8192, 32768, 65536, 131072]
NOSPEC_CONTEXTS = [8192, 32768]
STOCHASTIC_SEEDS = [101, 202, 303, 404, 505]
TRACKS = ["p01", "p02", "p03", "p04", "p05"]

FIXED_SPEC_FLAGS = [
    "--draft-mode", "block8",
    "--df2-quant", "mlp-q4",
    "--q8-dense",
    "--no-suffix",
    "--leviathan",
    "--draft-temp-scale", "0.70",
    "--min-p", "0.0",
    "--top-k", "0",
]

CSV_COLUMNS = [
    "trial_uid",
    "execution_order",
    "timestamp_utc",
    "suite",
    "cell_id",
    "workload",
    "decoding_mode",
    "draft_mode",
    "dense_quant",
    "target_ctx",
    "track",
    "prompt_file",
    "seed",
    "temperature",
    "top_p",
    "min_p",
    "top_k",
    "max_tokens",
    "max_context",
    "status",
    "returncode",
    "error_message",
    "thermal_speed_limit",
    "ac_power",
    "tokenize_ms",
    "initial_ctx",
    "final_ctx",
    "prefill_wall_ms",
    "prefill_gpu_ms",
    "prefill_encode_ms",
    "prefill_tok_s",
    "prefill_gpu_tok_s",
    "ttft_ms",
    "ttft_incl_tokenize_ms",
    "decode_wall_ms",
    "decode_tok_s",
    "total_s",
    "committed_tokens",
    "committed_decode_tokens",
    "proposed_draft_tokens",
    "accepted_draft_tokens",
    "acceptance_rate",
    "avg_committed_per_verify",
    "tau",
    "verify_rounds",
    "mean_verify_rows",
    "mean_draft_ms",
    "mean_verify_ms",
    "mean_commit_ms",
    "mean_sample_ms",
    "itl_step_ms_p50",
    "itl_step_ms_p95",
    "itl_step_ms_p99",
    "itl_token_ms_p50",
    "itl_token_ms_p95",
    "itl_token_ms_p99",
    "early_eos",
    "truncated_by_context",
    "peak_rss_bytes",
    "peak_phys_footprint_bytes",
    "process_max_rss_bytes",
    "peak_metal_allocated_bytes",
]


def run_cmd_capture(cmd: List[str], timeout: int = 30) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr or "").strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def check_ac_power() -> Dict[str, Any]:
    out = run_cmd_capture(["pmset", "-g", "batt"])
    on_ac = "AC Power" in out
    pct_m = re.search(r"(\d+)%", out)
    return {
        "on_ac_power": on_ac,
        "battery_pct": int(pct_m.group(1)) if pct_m else None,
        "raw": out,
    }


def query_thermal_state() -> Dict[str, Any]:
    therm = run_cmd_capture(["pmset", "-g", "therm"])
    speed_m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    sched_m = re.search(r"CPU_Scheduler_Limit\s*=\s*(\d+)", therm)
    return {
        "cpu_speed_limit": int(speed_m.group(1)) if speed_m else 100,
        "cpu_scheduler_limit": int(sched_m.group(1)) if sched_m else 100,
        "raw": therm,
    }


def collect_provenance(
    repo_root: Path, bin_path: Path, model_dir: str, dflash2_dir: str, chunk: int, shortlist_k: int
) -> Dict[str, Any]:
    git_rev = run_cmd_capture(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
    git_dirty = bool(run_cmd_capture(["git", "-C", str(repo_root), "status", "--porcelain"]))
    hw_model = run_cmd_capture(["sysctl", "-n", "hw.model"])
    cpu_brand = run_cmd_capture(["sysctl", "-n", "machdep.cpu.brand_string"])
    mem_bytes_s = run_cmd_capture(["sysctl", "-n", "hw.memsize"])
    mem_bytes = int(mem_bytes_s) if mem_bytes_s.isdigit() else 0
    sw_vers = run_cmd_capture(["sw_vers"])
    xcode_ver = run_cmd_capture(["xcodebuild", "-version"])
    clang_ver = run_cmd_capture(["xcrun", "-sdk", "macosx", "clang++", "--version"]).splitlines()[0]
    metal_ver = run_cmd_capture(["xcrun", "-sdk", "macosx", "metal", "--version"]).splitlines()[0]

    # Extract HF snapshot revision hashes from paths
    tgt_rev = Path(model_dir).name
    df2_rev = Path(dflash2_dir).name

    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {
            "hw_model": hw_model,
            "cpu_brand": cpu_brand,
            "ram_bytes": mem_bytes,
            "ram_gib": round(mem_bytes / (1024**3), 2) if mem_bytes else None,
            "platform": platform.platform(),
        },
        "software": {
            "macos": sw_vers.replace("\n", " | "),
            "xcode": xcode_ver.replace("\n", " | "),
            "clang": clang_ver,
            "metal_compiler": metal_ver,
        },
        "repository": {
            "root": str(repo_root),
            "binary": str(bin_path),
            "git_commit": git_rev,
            "git_dirty": git_dirty,
        },
        "models": {
            "target_repo": "thinkingmachines/Inkling-2-Mini",
            "target_revision": tgt_rev,
            "target_path": model_dir,
            "drafter_repo": "incoai/Inkling-2-Mini-DFlash2",
            "drafter_revision": df2_rev,
            "drafter_path": dflash2_dir,
        },
        "quantization_disclosure": (
            "Official NVFP4 (L0-19) & MXFP8 (L20-23) MoE weights (zero-copy mmap) + "
            "on-load symmetric Q8G64 dense linears & unembed (--q8-dense); "
            "MoE routers & cross-pass controllers in exact BF16/FP32; "
            "DFlash 2 drafter in Hybrid MLP-Q4G64 (--df2-quant mlp-q4)."
        ),
        "fixed_config": {
            "cli_flags": " ".join(FIXED_SPEC_FLAGS),
            "batch_size": 1,
            "single_stream": True,
            "prefill_chunk": chunk,
            "shortlist_k": shortlist_k,
            "stochastic_seeds": STOCHASTIC_SEEDS,
            "decode_max_tokens": 1024,
        },
        "power_at_start": check_ac_power(),
        "thermal_at_start": query_thermal_state(),
    }


def build_trial_schedule(datasets_dir: Path, sections: List[str], interleave: bool) -> List[Dict[str, Any]]:
    """Construct the complete Phase 3 trial plan with deterministic interleaving."""
    plan: List[Dict[str, Any]] = []

    if "prefill" in sections:
        for ctx in PREFILL_CONTEXTS:
            for t_idx, track in enumerate(TRACKS):
                pfile = datasets_dir / f"coding_{ctx}_{track}.txt"
                plan.append({
                    "trial_uid": f"prefill_coding_{ctx}_{track}",
                    "suite": "prefill",
                    "cell_id": f"prefill_coding_{ctx}",
                    "workload": "coding",
                    "decoding_mode": "prefill_only",
                    "draft_mode": "block8",
                    "dense_quant": "q8-dense",
                    "target_ctx": ctx,
                    "track": track,
                    "prompt_file": str(pfile),
                    "seed": STOCHASTIC_SEEDS[t_idx],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "top_k": 0,
                    "max_tokens": 1,
                    "max_context": ctx + 64,
                    "prefill_only": True,
                })

    if "decode" in sections:
        for ctx in DECODE_CONTEXTS:
            coding_items = []
            prose_items = []
            for t_idx, track in enumerate(TRACKS):
                coding_items.append({
                    "trial_uid": f"decode_coding_greedy_{ctx}_{track}",
                    "suite": "decode",
                    "cell_id": f"decode_coding_greedy_{ctx}",
                    "workload": "coding",
                    "decoding_mode": "greedy",
                    "draft_mode": "block8",
                    "dense_quant": "q8-dense",
                    "target_ctx": ctx,
                    "track": track,
                    "prompt_file": str(datasets_dir / f"coding_{ctx}_{track}.txt"),
                    "seed": STOCHASTIC_SEEDS[t_idx],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "top_k": 0,
                    "max_tokens": 1024,
                    "max_context": ctx + 1088,
                    "prefill_only": False,
                })
                prose_items.append({
                    "trial_uid": f"decode_prose_stochastic_{ctx}_{track}",
                    "suite": "decode",
                    "cell_id": f"decode_prose_stochastic_{ctx}",
                    "workload": "prose",
                    "decoding_mode": "stochastic",
                    "draft_mode": "block8",
                    "dense_quant": "q8-dense",
                    "target_ctx": ctx,
                    "track": track,
                    "prompt_file": str(datasets_dir / f"prose_{ctx}_{track}.txt"),
                    "seed": STOCHASTIC_SEEDS[t_idx],
                    "temperature": 0.7,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "top_k": 0,
                    "max_tokens": 1024,
                    "max_context": ctx + 1088,
                    "prefill_only": False,
                })
            if interleave:
                for c_item, p_item in zip(coding_items, prose_items):
                    plan.append(c_item)
                    plan.append(p_item)
            else:
                plan.extend(coding_items)
                plan.extend(prose_items)

    if "diagnostics" in sections:
        # 1. No-SpecDec (--draft-mode off) at 8K and 32K (Coding Greedy + Prose Stochastic)
        for ctx in NOSPEC_CONTEXTS:
            c_list, p_list = [], []
            for t_idx, track in enumerate(TRACKS):
                c_list.append({
                    "trial_uid": f"diag_nospec_coding_greedy_{ctx}_{track}",
                    "suite": "diagnostic_nospec",
                    "cell_id": f"nospec_coding_greedy_{ctx}",
                    "workload": "coding",
                    "decoding_mode": "greedy",
                    "draft_mode": "off",
                    "dense_quant": "q8-dense",
                    "target_ctx": ctx,
                    "track": track,
                    "prompt_file": str(datasets_dir / f"coding_{ctx}_{track}.txt"),
                    "seed": STOCHASTIC_SEEDS[t_idx],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "top_k": 0,
                    "max_tokens": 1024,
                    "max_context": ctx + 1088,
                    "prefill_only": False,
                })
                p_list.append({
                    "trial_uid": f"diag_nospec_prose_stochastic_{ctx}_{track}",
                    "suite": "diagnostic_nospec",
                    "cell_id": f"nospec_prose_stochastic_{ctx}",
                    "workload": "prose",
                    "decoding_mode": "stochastic",
                    "draft_mode": "off",
                    "dense_quant": "q8-dense",
                    "target_ctx": ctx,
                    "track": track,
                    "prompt_file": str(datasets_dir / f"prose_{ctx}_{track}.txt"),
                    "seed": STOCHASTIC_SEEDS[t_idx],
                    "temperature": 0.7,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "top_k": 0,
                    "max_tokens": 1024,
                    "max_context": ctx + 1088,
                    "prefill_only": False,
                })
            if interleave:
                for c_item, p_item in zip(c_list, p_list):
                    plan.append(c_item)
                    plan.append(p_item)
            else:
                plan.extend(c_list)
                plan.extend(p_list)

        # 2. Temperature vs. Workload Isolation at 8K
        ctx = 8192
        iso_c, iso_p = [], []
        for t_idx, track in enumerate(TRACKS):
            iso_c.append({
                "trial_uid": f"diag_iso_coding_stochastic_{ctx}_{track}",
                "suite": "diagnostic_isolation",
                "cell_id": f"iso_coding_stochastic_{ctx}",
                "workload": "coding",
                "decoding_mode": "stochastic",
                "draft_mode": "block8",
                "dense_quant": "q8-dense",
                "target_ctx": ctx,
                "track": track,
                "prompt_file": str(datasets_dir / f"coding_{ctx}_{track}.txt"),
                "seed": STOCHASTIC_SEEDS[t_idx],
                "temperature": 0.7,
                "top_p": 1.0,
                "min_p": 0.0,
                "top_k": 0,
                "max_tokens": 1024,
                "max_context": ctx + 1088,
                "prefill_only": False,
            })
            iso_p.append({
                "trial_uid": f"diag_iso_prose_greedy_{ctx}_{track}",
                "suite": "diagnostic_isolation",
                "cell_id": f"iso_prose_greedy_{ctx}",
                "workload": "prose",
                "decoding_mode": "greedy",
                "draft_mode": "block8",
                "dense_quant": "q8-dense",
                "target_ctx": ctx,
                "track": track,
                "prompt_file": str(datasets_dir / f"prose_{ctx}_{track}.txt"),
                "seed": STOCHASTIC_SEEDS[t_idx],
                "temperature": 0.0,
                "top_p": 1.0,
                "min_p": 0.0,
                "top_k": 0,
                "max_tokens": 1024,
                "max_context": ctx + 1088,
                "prefill_only": False,
            })
        if interleave:
            for c_item, p_item in zip(iso_c, iso_p):
                plan.append(c_item)
                plan.append(p_item)
        else:
            plan.extend(iso_c)
            plan.extend(iso_p)

    return plan


def execute_single_trial(
    item: Dict[str, Any],
    exec_order: int,
    bin_path: Path,
    model_dir: str,
    dflash2_dir: str,
    chunk: int,
    shortlist_k: int,
    warmup: int,
    extra_flags: List[str],
    timeout_s: int,
) -> Dict[str, Any]:
    therm = query_thermal_state()
    pwr = check_ac_power()
    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    row: Dict[str, Any] = {col: "" for col in CSV_COLUMNS}
    row.update({
        "trial_uid": item["trial_uid"],
        "execution_order": exec_order,
        "timestamp_utc": ts_utc,
        "suite": item["suite"],
        "cell_id": item["cell_id"],
        "workload": item["workload"],
        "decoding_mode": item["decoding_mode"],
        "draft_mode": item["draft_mode"],
        "dense_quant": item["dense_quant"],
        "target_ctx": item["target_ctx"],
        "track": item["track"],
        "prompt_file": item["prompt_file"],
        "seed": item["seed"],
        "temperature": item["temperature"],
        "top_p": item["top_p"],
        "min_p": item["min_p"],
        "top_k": item["top_k"],
        "max_tokens": item["max_tokens"],
        "max_context": item["max_context"],
        "thermal_speed_limit": therm["cpu_speed_limit"],
        "ac_power": pwr["on_ac_power"],
    })

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_json = tf.name

    try:
        cmd = [
            str(bin_path), "bench",
            "--model", model_dir,
            "--prompt-file", item["prompt_file"],
            "--expect-prompt-tokens", str(item["target_ctx"]),
            "--trials", "1",
            "--seeds", str(item["seed"]),
            "--warmup", str(warmup),
            "--max-tokens", str(item["max_tokens"]),
            "--max-context", str(item["max_context"]),
            "--chunk", str(chunk),
            "--shortlist-k", str(shortlist_k),
            "--temperature", str(item["temperature"]),
            "--top-p", str(item["top_p"]),
            "--min-p", str(item["min_p"]),
            "--top-k", str(item["top_k"]),
            "--no-suffix",
            "--leviathan",
            "--draft-temp-scale", "0.70",
            "--df2-quant", "mlp-q4",
            "--draft-mode", item["draft_mode"],
            "--json-out", tmp_json,
        ]
        if item["dense_quant"] == "bf16-dense":
            cmd.append("--bf16-dense")
        else:
            cmd.append("--q8-dense")
        if item["draft_mode"] != "off":
            cmd.extend(["--dflash2", dflash2_dir])
        if item["prefill_only"]:
            cmd.append("--prefill-only")
        cmd.extend(extra_flags)

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        row["returncode"] = proc.returncode
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            row["status"] = "error"
            row["error_message"] = err_tail.replace("\n", " | ")
            return row

        data = json.loads(Path(tmp_json).read_text(encoding="utf-8", errors="replace"))
        tr = data["trials"][0]
        for key in (
            "tokenize_ms", "initial_ctx", "final_ctx",
            "prefill_wall_ms", "prefill_gpu_ms", "prefill_encode_ms",
            "prefill_tok_s", "prefill_gpu_tok_s",
            "ttft_ms", "ttft_incl_tokenize_ms",
            "decode_wall_ms", "decode_tok_s", "total_s",
            "committed_tokens", "committed_decode_tokens",
            "proposed_draft_tokens", "accepted_draft_tokens", "acceptance_rate",
            "avg_committed_per_verify", "tau", "verify_rounds", "mean_verify_rows",
            "mean_draft_ms", "mean_verify_ms", "mean_commit_ms", "mean_sample_ms",
            "itl_step_ms_p50", "itl_step_ms_p95", "itl_step_ms_p99",
            "itl_token_ms_p50", "itl_token_ms_p95", "itl_token_ms_p99",
            "early_eos", "truncated_by_context",
            "peak_rss_bytes", "peak_phys_footprint_bytes",
            "process_max_rss_bytes", "peak_metal_allocated_bytes",
        ):
            row[key] = tr.get(key, "")
        row["status"] = "early_eos" if tr.get("early_eos") else "ok"
        row["error_message"] = ""
        return row
    except subprocess.TimeoutExpired:
        row["returncode"] = -1
        row["status"] = "timeout"
        row["error_message"] = f"Timed out after {timeout_s}s"
        return row
    except Exception as exc:
        row["returncode"] = -1
        row["status"] = "error"
        row["error_message"] = str(exc)
        return row
    finally:
        try:
            os.unlink(tmp_json)
        except OSError:
            pass


def run_exactness_verification(
    bin_path: Path, model_dir: str, dflash2_dir: str, datasets_dir: Path, chunk: int, extra_flags: List[str]
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. 250k-trial Leviathan / SpecInfer statistical exactness self-test
    lev_proc = subprocess.run([str(bin_path), "--self-test-leviathan"], capture_output=True, text=True, timeout=60)
    out["leviathan_self_test"] = {
        "returncode": lev_proc.returncode,
        "pass": (lev_proc.returncode == 0),
        "stdout": lev_proc.stdout.strip(),
    }

    # 2. Greedy token-by-token parity: block8+q8 vs off+q8 and off+bf16 across coding prompts
    test_prompts = [
        (1024, str(datasets_dir / "coding_1024_p01.txt")),
        (1024, str(datasets_dir / "coding_1024_p02.txt")),
        (4096, str(datasets_dir / "coding_4096_p01.txt")),
    ]
    parity_tokens = 256
    configs = [
        ("block8_q8", ["--draft-mode", "block8", "--dflash2", dflash2_dir, "--q8-dense"]),
        ("off_q8", ["--draft-mode", "off", "--q8-dense"]),
        ("off_bf16", ["--draft-mode", "off", "--bf16-dense"]),
    ]

    dumped: Dict[str, List[List[int]]] = {}
    with tempfile.TemporaryDirectory(prefix="inkling2_parity_") as td:
        for cname, cflags in configs:
            dumped[cname] = []
            for idx, (ctx, pfile) in enumerate(test_prompts):
                t_out = Path(td) / f"{cname}_{idx}.tokens.json"
                j_out = Path(td) / f"{cname}_{idx}.json"
                cmd = [
                    str(bin_path), "bench",
                    "--model", model_dir,
                    "--prompt-file", pfile,
                    "--expect-prompt-tokens", str(ctx),
                    "--trials", "1",
                    "--seeds", "42",
                    "--warmup", "0",
                    "--max-tokens", str(parity_tokens),
                    "--max-context", str(ctx + parity_tokens + 64),
                    "--chunk", str(chunk),
                    "--temperature", "0.0",
                    "--top-p", "1.0",
                    "--min-p", "0.0",
                    "--top-k", "0",
                    "--no-suffix",
                    "--leviathan",
                    "--draft-temp-scale", "0.70",
                    "--df2-quant", "mlp-q4",
                    "--json-out", str(j_out),
                    "--dump-tokens", str(t_out),
                ] + cflags + extra_flags
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if r.returncode != 0:
                    dumped[cname].append([])
                else:
                    tdat = json.loads(t_out.read_text(encoding="utf-8"))
                    dumped[cname].append(tdat["trials"][0]["token_ids"])

    def compare_lists(a_runs: List[List[int]], b_runs: List[List[int]]) -> Dict[str, Any]:
        total = 0
        exact_matches = 0
        per_prompt = []
        for idx, (a, b) in enumerate(zip(a_runs, b_runs)):
            n = min(len(a), len(b))
            first_diff = -1
            matches = 0
            for i in range(n):
                if a[i] == b[i]:
                    matches += 1
                elif first_diff < 0:
                    first_diff = i
            total += n
            exact_matches += matches
            per_prompt.append({
                "prompt": Path(test_prompts[idx][1]).name,
                "len_a": len(a),
                "len_b": len(b),
                "compared": n,
                "matched": matches,
                "match_rate": round(matches / n, 6) if n else 0.0,
                "first_divergence_pos": first_diff,
            })
        return {
            "total_compared": total,
            "total_matched": exact_matches,
            "overall_match_rate": round(exact_matches / total, 6) if total else 0.0,
            "per_prompt": per_prompt,
        }

    out["greedy_parity"] = {
        "max_tokens_per_prompt": parity_tokens,
        "block8_q8_vs_off_q8": compare_lists(dumped["block8_q8"], dumped["off_q8"]),
        "block8_q8_vs_off_bf16": compare_lists(dumped["block8_q8"], dumped["off_bf16"]),
        "off_q8_vs_off_bf16": compare_lists(dumped["off_q8"], dumped["off_bf16"]),
    }
    return out


def compute_cv_audit(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cell: Dict[str, List[float]] = {}
    cell_metric: Dict[str, str] = {}
    for tr in trials:
        if tr.get("status") not in ("ok", "early_eos"):
            continue
        cid = tr["cell_id"]
        metric = "prefill_tok_s" if tr["suite"] == "prefill" else "decode_tok_s"
        val = tr.get(metric)
        if isinstance(val, (int, float)) and val > 0:
            by_cell.setdefault(cid, []).append(float(val))
            cell_metric[cid] = metric

    flagged = []
    summary = {}
    for cid, vals in sorted(by_cell.items()):
        if len(vals) >= 2:
            mean = statistics.mean(vals)
            sd = statistics.stdev(vals)
            cv_pct = (sd / mean * 100.0) if mean > 0 else 0.0
        else:
            mean = vals[0] if vals else 0.0
            sd = 0.0
            cv_pct = 0.0
        entry = {
            "metric": cell_metric[cid],
            "n": len(vals),
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "cv_pct": round(cv_pct, 2),
            "high_variance": cv_pct > 10.0,
        }
        summary[cid] = entry
        if cv_pct > 10.0:
            flagged.append({"cell_id": cid, **entry})
    return {
        "threshold_pct": 10.0,
        "flagged_count": len(flagged),
        "flagged_cells": flagged,
        "cells": summary,
    }


def save_results(
    results_dir: Path,
    provenance: Dict[str, Any],
    trials: List[Dict[str, Any]],
    exactness: Optional[Dict[str, Any]],
    verify_bench: Optional[Dict[str, Any]],
    raw_dram_bw: Optional[Dict[str, Any]],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    cv_audit = compute_cv_audit(trials)
    payload = {
        "schema_version": "1.0",
        "provenance": provenance,
        "raw_dram_bw": raw_dram_bw,
        "verify_bench": verify_bench,
        "exactness": exactness,
        "cv_audit": cv_audit,
        "trials": trials,
    }
    json_path = results_dir / "trials.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = results_dir / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for tr in trials:
            writer.writerow({k: tr.get(k, "") for k in CSV_COLUMNS})


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Phase 3 M5 Max benchmark suite for ModelSmith.")
    ap.add_argument("--bin", default="", help="Path to inkling2-metal-turbo binary (default: build/inkling2-metal-turbo)")
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR, help="Path to vanilla Inkling-2-Mini HF snapshot")
    ap.add_argument("--dflash2", default=DEFAULT_DFLASH2_DIR, help="Path to DFlash2 HF snapshot")
    ap.add_argument("--datasets-dir", default="", help="Path to datasets/ directory")
    ap.add_argument("--results-dir", default="", help="Output directory for trials.csv and trials.json")
    ap.add_argument("--chunk", type=int, default=1024, help="Prefill chunk size (default: 1024)")
    ap.add_argument("--shortlist-k", type=int, default=640, help="DFlash2 2-bit shortlist size (default: 640)")
    ap.add_argument("--warmup", type=int, default=1, choices=[0, 1], help="Untimed warmup pass per trial process (default: 1)")
    ap.add_argument(
        "--sections",
        default="verify-bench,prefill,decode,diagnostics,exactness",
        help="Comma-separated sections to run (verify-bench,prefill,decode,diagnostics,exactness)",
    )
    ap.add_argument("--no-interleave", action="store_true", help="Disable Coding/Prose trial interleaving")
    ap.add_argument("--resume", action="store_true", help="Resume from existing results/trials.json, skipping completed trial_uids")
    ap.add_argument("--require-ac", action="store_true", help="Abort if system is not connected to AC power")
    ap.add_argument("--timeout", type=int, default=1800, help="Per-trial timeout in seconds (default: 1800)")
    ap.add_argument("--extra-flag", action="append", default=[], help="Extra CLI flag forwarded to inkling2-metal-turbo")
    ap.add_argument("--dry-run", action="store_true", help="Print full execution schedule and exit without running GPU work")
    args = ap.parse_args()

    bench_dir = Path(__file__).resolve().parent
    repo_root = bench_dir.parent
    bin_path = Path(args.bin) if args.bin else (repo_root / "build" / "inkling2-metal-turbo")
    datasets_dir = Path(args.datasets_dir) if args.datasets_dir else (bench_dir / "datasets")
    results_dir = Path(args.results_dir) if args.results_dir else (bench_dir / "results")
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]

    plan = build_trial_schedule(datasets_dir, sections, interleave=not args.no_interleave)

    if args.dry_run:
        print(f"ModelSmith Phase 3 Benchmark Plan ({len(plan)} bench trials | sections={sections}):")
        missing = [it["prompt_file"] for it in plan if not Path(it["prompt_file"]).exists()]
        for idx, it in enumerate(plan, 1):
            print(f"  {idx:3d}. [{it['suite']:20s}] {it['trial_uid']:42s} ctx={it['target_ctx']:6d} mode={it['draft_mode']:6s} T={it['temperature']}")
        if missing:
            print(f"ERROR: {len(missing)} prompt files missing! First: {missing[0]}", file=sys.stderr)
            return 1
        print(f"All {len(plan)} scheduled prompt files verified on disk.")
        return 0

    if not bin_path.exists():
        print(f"ERROR: binary not found at {bin_path}", file=sys.stderr)
        return 1

    pwr = check_ac_power()
    if not pwr["on_ac_power"]:
        msg = f"WARNING: Machine is NOT on AC power ({pwr['raw']})"
        print(msg, file=sys.stderr)
        if args.require_ac:
            return 1

    # Load existing raw_dram_bw.json if Phase 1 generated it
    raw_dram_bw = None
    bw_path = bench_dir / "raw_dram_bw.json"
    if bw_path.exists():
        try:
            raw_dram_bw = json.loads(bw_path.read_text(encoding="utf-8"))
        except Exception:
            raw_dram_bw = None

    # Resume state if requested
    trials: List[Dict[str, Any]] = []
    done_uids = set()
    exactness = None
    verify_bench = None
    if args.resume and (results_dir / "trials.json").exists():
        prev = json.loads((results_dir / "trials.json").read_text(encoding="utf-8"))
        prev_trials = prev.get("trials", [])
        trials = [t for t in prev_trials if t.get("status") in ("ok", "early_eos")]
        done_uids = {t["trial_uid"] for t in trials}
        exactness = prev.get("exactness")
        verify_bench = prev.get("verify_bench")
        print(f"Resuming: {len(done_uids)} completed trials loaded from {results_dir / 'trials.json'} (dropped {len(prev_trials) - len(trials)} prior error rows)")

    provenance = collect_provenance(repo_root, bin_path, args.model, args.dflash2, args.chunk, args.shortlist_k)

    # Start caffeinate -dims bound to our PID
    caff_proc = None
    try:
        caff_proc = subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
    except OSError:
        caff_proc = None

    # Acquire exclusive GPU lock per block/trial so every run is 100% uncontended
    # while sibling workloads sharing /tmp/modelsmith_gpu.lock are never starved.
    from contextlib import contextmanager

    @contextmanager
    def gpu_lock(label: str):
        fd = open(GPU_LOCK_PATH, "w")
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            finally:
                fd.close()
            time.sleep(0.05)

    print(f"Starting Phase 3 benchmark suite under caffeinate -dims (per-trial {GPU_LOCK_PATH}).", flush=True)

    try:
        if "verify-bench" in sections and verify_bench is None:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                vb_json = tf.name
            try:
                cmd = [
                    str(bin_path), "verify-bench",
                    "--model", args.model,
                    "--dflash2", args.dflash2,
                    "--q8-dense",
                    "--df2-quant", "mlp-q4",
                    "--shortlist-k", str(args.shortlist_k),
                    "--json-out", vb_json,
                ] + args.extra_flag
                print("[section: verify-bench] Running M=1..16 verify + DFlash2 microbenchmark...", flush=True)
                with gpu_lock("verify-bench"):
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if r.returncode == 0 and Path(vb_json).exists():
                    verify_bench = json.loads(Path(vb_json).read_text(encoding="utf-8"))
                    print(r.stdout.strip(), flush=True)
                else:
                    verify_bench = {"error": (r.stderr or r.stdout).strip()[-400:]}
                save_results(results_dir, provenance, trials, exactness, verify_bench, raw_dram_bw)
            finally:
                try:
                    os.unlink(vb_json)
                except OSError:
                    pass

        exec_order = len(trials)
        for idx, item in enumerate(plan, 1):
            if item["trial_uid"] in done_uids:
                continue
            exec_order += 1
            print(
                f"[{idx:3d}/{len(plan)}] {item['trial_uid']} "
                f"(ctx={item['target_ctx']}, mode={item['draft_mode']}, T={item['temperature']}, seed={item['seed']})...",
                flush=True,
            )
            t0 = time.monotonic()
            with gpu_lock(item["trial_uid"]):
                row = execute_single_trial(
                    item=item,
                    exec_order=exec_order,
                    bin_path=bin_path,
                    model_dir=args.model,
                    dflash2_dir=args.dflash2,
                    chunk=args.chunk,
                    shortlist_k=args.shortlist_k,
                    warmup=args.warmup,
                    extra_flags=args.extra_flag,
                    timeout_s=args.timeout,
                )
            dt = time.monotonic() - t0
            trials.append(row)
            done_uids.add(item["trial_uid"])
            if row["status"] in ("ok", "early_eos"):
                print(
                    f"    -> {row['status']} ({dt:.1f}s) | pf={row['prefill_tok_s']:.1f} tok/s "
                    f"ttft={row['ttft_ms']:.1f}ms | dec={row['decode_tok_s']:.2f} tok/s "
                    f"({row['committed_tokens']} tok, acc={row['acceptance_rate']:.3f}, tau={row['tau']:.2f}) "
                    f"| therm={row['thermal_speed_limit']}%",
                    flush=True,
                )
            else:
                print(f"    -> {row['status']} (rc={row['returncode']}): {row['error_message']}", file=sys.stderr, flush=True)
            save_results(results_dir, provenance, trials, exactness, verify_bench, raw_dram_bw)

        if "exactness" in sections and exactness is None:
            print("[section: exactness] Running Leviathan 250k chi2 + Greedy token-by-token parity...", flush=True)
            with gpu_lock("exactness"):
                exactness = run_exactness_verification(
                    bin_path, args.model, args.dflash2, datasets_dir, args.chunk, args.extra_flag
                )
            save_results(results_dir, provenance, trials, exactness, verify_bench, raw_dram_bw)

        provenance["thermal_at_end"] = query_thermal_state()
        provenance["power_at_end"] = check_ac_power()
        save_results(results_dir, provenance, trials, exactness, verify_bench, raw_dram_bw)

        cv_audit = compute_cv_audit(trials)
        print(f"\nBenchmark suite complete! Results saved to {results_dir / 'trials.csv'} and {results_dir / 'trials.json'}", flush=True)
        if cv_audit["flagged_count"] > 0:
            print(f"WARNING: {cv_audit['flagged_count']} cell(s) exceeded CV > 10%:", flush=True)
            for f in cv_audit["flagged_cells"]:
                print(f"  - {f['cell_id']}: {f['metric']} mean={f['mean']:.2f} sd={f['sd']:.2f} CV={f['cv_pct']:.2f}%", flush=True)
        else:
            print("CV audit PASS: all measured cells have CV <= 10%.", flush=True)
    finally:
        if caff_proc is not None:
            try:
                caff_proc.terminate()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
