#!/usr/bin/env python3
"""
Measure Metal 3.2 (--force-metal3) end-to-end performance on Apple M5 Max
for direct Metal 3 vs Metal 4 efficiency ratio measurement and M3 Max / M4 Max projections.

Outputs: benchmarks/results/metal3_comparison.json
Acquires /tmp/modelsmith_gpu.lock per trial to stay 100% uncontended without starving sibling workloads.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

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
TRACKS = ["p01", "p02", "p03", "p04", "p05"]
SEEDS = [101, 202, 303, 404, 505]


@contextmanager
def gpu_lock():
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Run --force-metal3 end-to-end comparison on M5 Max.")
    ap.add_argument("--bin", default="")
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--dflash2", default=DEFAULT_DFLASH2_DIR)
    ap.add_argument("--n-trials", type=int, default=5, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    bench_dir = Path(__file__).resolve().parent
    repo_root = bench_dir.parent
    bin_path = Path(args.bin) if args.bin else (repo_root / "build" / "inkling2-metal-turbo")
    datasets_dir = bench_dir / "datasets"
    out_path = Path(args.out) if args.out else (bench_dir / "results" / "metal3_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    caff = None
    try:
        caff = subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
    except OSError:
        pass

    result: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "backend": "metal3-sg",
        "flags": "--force-metal3 --draft-mode block8 --df2-quant mlp-q4 --q8-dense --no-suffix --leviathan --draft-temp-scale 0.70 --min-p 0.0 --top-k 0",
        "target_ctx": args.ctx,
        "max_tokens": args.max_tokens,
        "n_trials_per_workload": args.n_trials,
        "verify_bench": None,
        "trials": [],
    }

    done_uids = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        result["verify_bench"] = prev.get("verify_bench")
        result["trials"] = [t for t in prev.get("trials", []) if t.get("status") in ("ok", "early_eos")]
        done_uids = {t["trial_uid"] for t in result["trials"]}
        print(f"[metal3] Resuming: {len(done_uids)} completed trials loaded from {out_path}", flush=True)

    try:
        # 1. verify-bench --force-metal3
        if result["verify_bench"] is None or result["verify_bench"].get("error"):
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                vb_json = tf.name
            try:
                cmd = [
                    str(bin_path), "verify-bench",
                    "--force-metal3",
                    "--model", args.model,
                    "--dflash2", args.dflash2,
                    "--q8-dense",
                    "--df2-quant", "mlp-q4",
                    "--shortlist-k", "640",
                    "--json-out", vb_json,
                ]
                print("[metal3] Running verify-bench --force-metal3...", flush=True)
                with gpu_lock():
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if r.returncode == 0 and Path(vb_json).exists():
                    result["verify_bench"] = json.loads(Path(vb_json).read_text(encoding="utf-8", errors="replace"))
                    print(r.stdout.strip(), flush=True)
                else:
                    result["verify_bench"] = {"error": (r.stderr or r.stdout).strip()[-400:]}
                    print(f"[metal3] verify-bench error: {result['verify_bench']}", file=sys.stderr, flush=True)
                out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            finally:
                try:
                    os.unlink(vb_json)
                except OSError:
                    pass

        # 2. Interleaved 8K Coding Greedy & Prose Stochastic (--force-metal3)
        schedule = []
        for i in range(args.n_trials):
            track = TRACKS[i]
            seed = SEEDS[i]
            schedule.append({
                "trial_uid": f"m3_coding_greedy_{args.ctx}_{track}",
                "workload": "coding",
                "decoding_mode": "greedy",
                "track": track,
                "seed": seed,
                "temperature": 0.0,
                "prompt_file": str(datasets_dir / f"coding_{args.ctx}_{track}.txt"),
            })
            schedule.append({
                "trial_uid": f"m3_prose_stochastic_{args.ctx}_{track}",
                "workload": "prose",
                "decoding_mode": "stochastic",
                "track": track,
                "seed": seed,
                "temperature": 0.7,
                "prompt_file": str(datasets_dir / f"prose_{args.ctx}_{track}.txt"),
            })

        for idx, it in enumerate(schedule, 1):
            if it["trial_uid"] in done_uids:
                continue
            print(f"[metal3 {idx:2d}/{len(schedule)}] {it['trial_uid']}...", flush=True)
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp_json = tf.name
            try:
                cmd = [
                    str(bin_path), "bench",
                    "--force-metal3",
                    "--model", args.model,
                    "--dflash2", args.dflash2,
                    "--prompt-file", it["prompt_file"],
                    "--expect-prompt-tokens", str(args.ctx),
                    "--trials", "1",
                    "--seeds", str(it["seed"]),
                    "--warmup", "1",
                    "--max-tokens", str(args.max_tokens),
                    "--max-context", str(args.ctx + args.max_tokens + 64),
                    "--chunk", "1024",
                    "--shortlist-k", "640",
                    "--temperature", str(it["temperature"]),
                    "--top-p", "1.0",
                    "--min-p", "0.0",
                    "--top-k", "0",
                    "--no-suffix",
                    "--leviathan",
                    "--draft-temp-scale", "0.70",
                    "--df2-quant", "mlp-q4",
                    "--draft-mode", "block8",
                    "--q8-dense",
                    "--json-out", tmp_json,
                ]
                t0 = time.monotonic()
                with gpu_lock():
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                dt = time.monotonic() - t0
                entry: Dict[str, Any] = dict(it)
                entry["returncode"] = r.returncode
                if r.returncode == 0 and Path(tmp_json).exists():
                    tr = json.loads(Path(tmp_json).read_text(encoding="utf-8", errors="replace"))["trials"][0]
                    entry.update(tr)
                    entry["status"] = "early_eos" if tr.get("early_eos") else "ok"
                    print(
                        f"    -> {entry['status']} ({dt:.1f}s) | pf={entry['prefill_tok_s']:.1f} tok/s "
                        f"| dec={entry['decode_tok_s']:.2f} tok/s ({entry['committed_tokens']} tok, "
                        f"acc={entry['acceptance_rate']:.3f}, tau={entry['tau']:.2f})",
                        flush=True,
                    )
                else:
                    entry["status"] = "error"
                    entry["error_message"] = (r.stderr or r.stdout).strip()[-400:]
                    print(f"    -> ERROR (rc={r.returncode}): {entry['error_message']}", file=sys.stderr, flush=True)
                result["trials"].append(entry)
                out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            finally:
                try:
                    os.unlink(tmp_json)
                except OSError:
                    pass

        # Summary
        for wl in ("coding", "prose"):
            vals = [float(t["decode_tok_s"]) for t in result["trials"] if t["workload"] == wl and t.get("status") in ("ok", "early_eos")]
            pfs = [float(t["prefill_tok_s"]) for t in result["trials"] if t["workload"] == wl and t.get("status") in ("ok", "early_eos")]
            if vals:
                print(
                    f"[metal3 summary] {wl:6s}: n={len(vals)} decode_mean={statistics.mean(vals):.2f} tok/s "
                    f"(sd={statistics.stdev(vals) if len(vals) > 1 else 0.0:.2f}) | prefill_mean={statistics.mean(pfs):.1f} tok/s",
                    flush=True,
                )
        print(f"Saved Metal 3 comparison results to {out_path}", flush=True)
    finally:
        if caff is not None:
            try:
                caff.terminate()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
