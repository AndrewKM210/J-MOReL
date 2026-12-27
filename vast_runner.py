#!/usr/bin/env python3
"""Multi-GPU parallel runner for J-MOReL sweeps on Vast.ai / multi-GPU workstations.

Auto-detects available CUDA GPUs, schedules up to `--jobs_per_gpu` concurrent
`train_morel.py` processes per GPU (with OMP/MKL single-threaded per worker),
checkpoints every 25 iterations with `--resume`, prints a live status table,
and exports a D4RL-normalized summary CSV on completion.

Usage:
    python vast_runner.py --manifest jobs.json --jobs_per_gpu 6 --output_root ./results
"""

import argparse
import json
import os
import subprocess
import sys
import time
import pandas as pd
import torch

D4RL_REF = {
    "walker": (1.629008, 4592.3),
    "hopper": (-20.272305, 3234.3),
    "halfcheetah": (-280.178953, 12135.0),
}


def d4rl_norm(raw, env_key):
    lo, hi = D4RL_REF[env_key]
    return 100.0 * (raw - lo) / (hi - lo)


def read_progress(out_dir, log_path):
    csv_path = os.path.join(out_dir, "logs", "log.csv")
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df = pd.read_csv(csv_path)
            if len(df) > 0:
                step = len(df) - 1
                tr = df["train_score"].dropna().iloc[-1] if "train_score" in df and df["train_score"].notna().any() else float("nan")
                ev = df["eval_score"].dropna().iloc[-1] if "eval_score" in df and df["eval_score"].notna().any() else float("nan")
                avg = df["avg_eval_score"].dropna().iloc[-1] if "avg_eval_score" in df and df["avg_eval_score"].notna().any() else float("nan")
                return f"step {step:4d} | train={tr:7.1f} | eval={ev:7.1f} | avg100={avg:7.1f}"
        except Exception:
            pass
    if os.path.exists(log_path):
        try:
            with open(log_path, "rb") as f:
                f.seek(max(0, os.path.getsize(log_path) - 500))
                lines = f.read().decode("utf-8", errors="replace").strip().splitlines()
                for line in reversed(lines):
                    if line.strip():
                        return line.strip()[:72]
        except Exception:
            pass
    return "starting..."


def summarize_results(output_root):
    rows = []
    for name in sorted(os.listdir(output_root)):
        csv_path = os.path.join(output_root, name, "logs", "log.csv")
        if not os.path.exists(csv_path):
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if "avg_eval_score" not in df or df["avg_eval_score"].dropna().empty:
            continue
        env_key = "walker" if "walker" in name else ("hopper" if "hopper" in name else "halfcheetah")
        avg100 = float(df["avg_eval_score"].dropna().iloc[-1])
        last_eval = float(df["eval_score"].dropna().iloc[-1])
        group = name.rsplit("_s", 1)[0] if "_s" in name else name
        rows.append({
            "run": name,
            "group": group,
            "steps": len(df),
            "raw_avg100": avg100,
            "d4rl_norm": d4rl_norm(avg100, env_key),
            "last_eval": last_eval,
        })
    if not rows:
        print("No completed logs found in", output_root)
        return
    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(output_root, "summary_runs.csv"), index=False)
    grp = res_df.groupby("group").agg(
        n=("d4rl_norm", "count"),
        mean_raw=("raw_avg100", "mean"),
        std_raw=("raw_avg100", "std"),
        mean_d4rl=("d4rl_norm", "mean"),
        std_d4rl=("d4rl_norm", "std"),
    )
    grp.to_csv(os.path.join(output_root, "summary_grouped.csv"))
    print("\n=== Grouped Summary (D4RL Normalized) ===")
    print(grp.to_string(float_format=lambda x: f"{x:.1f}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU parallel runner for J-MOReL.")
    parser.add_argument("--manifest", help="Path to JSON list of job dicts")
    parser.add_argument("--status", nargs="+", default=None, help="Print live D4RL summary for one or more output_root dirs and exit")
    parser.add_argument("--jobs_per_gpu", type=int, default=6, help="Concurrent jobs per GPU (6 for Walker/HC, 8 for Hopper)")
    parser.add_argument("--output_root", default="./results", help="Root directory for outputs & checkpoints")
    parser.add_argument("--log_dir", default="./runner_logs", help="Directory for per-job stdout logs")
    parser.add_argument("--jmorel_dir", default=os.path.dirname(os.path.abspath(__file__)), help="Path to J-MOReL repo")
    parser.add_argument("--dynamics_dir", default=None, help="Optional path to dynamics-ensembles-rl repo")
    parser.add_argument("--poll_seconds", type=int, default=60, help="Status refresh interval in seconds")
    parser.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU IDs (default: all detected)")
    args = parser.parse_args()

    args.output_root = os.path.abspath(args.output_root)
    args.log_dir = os.path.abspath(args.log_dir)
    args.jmorel_dir = os.path.abspath(args.jmorel_dir)
    if args.dynamics_dir:
        args.dynamics_dir = os.path.abspath(args.dynamics_dir)

    if args.status:
        for root in args.status:
            if os.path.isdir(root):
                print(f"\n>>> {root}")
                summarize_results(root)
        return
    if not args.manifest:
        parser.error("--manifest is required unless --status is passed")

    with open(args.manifest) as f:
        jobs = json.load(f)

    if args.gpus is not None:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    else:
        n_gpus = torch.cuda.device_count()
        gpu_ids = list(range(n_gpus)) if n_gpus > 0 else [-1]

    os.makedirs(args.output_root, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    valid_jobs = []
    skipped_done = 0
    for job in jobs:
        for key in ("config", "data_path", "ensemble_path", "backup_dir"):
            if job.get(key):
                job[key] = os.path.abspath(job[key])
        missing = [p for p in (job["data_path"], job["ensemble_path"]) if not os.path.exists(p)]
        if missing:
            print(f"[SKIP] {job['name']}: missing {missing}")
            continue
        if os.path.exists(os.path.join(args.output_root, job["name"], "final_policy.pickle")):
            skipped_done += 1
            continue
        valid_jobs.append(job)

    if skipped_done:
        print(f"Skipping {skipped_done} already-completed job(s) in {args.output_root}.")
    if not valid_jobs:
        print("All jobs already completed (or none valid).")
        summarize_results(args.output_root)
        return

    max_total = len(gpu_ids) * args.jobs_per_gpu
    print(f"Launching {len(valid_jobs)} job(s) across GPUs {gpu_ids} ({args.jobs_per_gpu}/GPU = {max_total} max parallel)")

    queue = list(valid_jobs)
    running = {}  # name -> dict
    gpu_load = {g: 0 for g in gpu_ids}
    finished = []

    py_paths = [args.jmorel_dir]
    if args.dynamics_dir:
        py_paths.append(args.dynamics_dir)
    if os.environ.get("PYTHONPATH"):
        py_paths.append(os.environ["PYTHONPATH"])

    def launch(job, gpu_id):
        name = job["name"]
        out_dir = os.path.join(args.output_root, name)
        log_path = os.path.join(args.log_dir, f"{name}.log")
        env = os.environ.copy()
        env["PYTHONPATH"] = ":".join(py_paths)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if gpu_id >= 0:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        cmd = [
            sys.executable, "-u", os.path.join(args.jmorel_dir, "train_morel.py"),
            "--config", job["config"],
            "--data_path", job["data_path"],
            "--ensemble_path", job["ensemble_path"],
            "--output", out_dir,
            "--disc_scale", job.get("disc_scale", "jacobian"),
            "--obs_scale", job.get("obs_scale", "znorm"),
            "--pessimism_coef", str(job["pessimism_coef"]),
            "--seed", str(job["seed"]),
            "--checkpoint_every", str(job.get("checkpoint_every", 25)),
            "--resume",
        ]
        if job.get("backup_dir"):
            cmd += ["--backup_dir", job["backup_dir"]]
        if job.get("extra_params"):
            cmd += ["--params"] + list(job["extra_params"])

        lf = open(log_path, "w")
        proc = subprocess.Popen(cmd, cwd=args.jmorel_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
        gpu_load[gpu_id] += 1
        running[name] = dict(proc=proc, lf=lf, out_dir=out_dir, log_path=log_path, gpu_id=gpu_id, t0=time.time())
        print(f"  [START] {name} (gpu={gpu_id}, pid={proc.pid})", flush=True)

    t_all = time.time()
    try:
        while queue or running:
            while queue and len(running) < max_total:
                best_gpu = min(gpu_ids, key=lambda g: gpu_load[g])
                if gpu_load[best_gpu] >= args.jobs_per_gpu:
                    break
                launch(queue.pop(0), best_gpu)

            time.sleep(min(args.poll_seconds, 10) if (time.time() - t_all) < 20 else args.poll_seconds)

            done_names = []
            for name, info in running.items():
                rc = info["proc"].poll()
                if rc is not None:
                    info["lf"].close()
                    gpu_load[info["gpu_id"]] -= 1
                    elapsed = time.time() - info["t0"]
                    finished.append((name, rc, elapsed))
                    done_names.append(name)
                    status = "DONE" if rc == 0 else f"FAILED (rc={rc})"
                    print(
                        f"\n  [{status}] {name} in {elapsed/60:.1f}m | {read_progress(info['out_dir'], info['log_path'])}",
                        flush=True,
                    )
                    if rc != 0:
                        with open(info["log_path"]) as f:
                            print("".join(f.readlines()[-20:]), flush=True)
            for name in done_names:
                del running[name]
            if done_names:
                summarize_results(args.output_root)

            if running:
                mins = (time.time() - t_all) / 60.0
                print(
                    f"\n[{mins:6.1f}m | active={len(running)} | queued={len(queue)} | done={len(finished)}/{len(valid_jobs)}]",
                    flush=True,
                )
                for name, info in running.items():
                    prog = read_progress(info["out_dir"], info["log_path"])
                    print(f"  [g{info['gpu_id']}] {name:42s} | {(time.time()-info['t0'])/60:5.1f}m | {prog}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted! Stopping active children (checkpoints saved)...", flush=True)
        for info in running.values():
            info["proc"].terminate()
            info["lf"].close()
        raise

    summarize_results(args.output_root)


if __name__ == "__main__":
    main()
