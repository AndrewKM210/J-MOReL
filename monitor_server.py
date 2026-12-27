#!/usr/bin/env python3
"""Zero-dependency live web dashboard for monitoring J-MOReL runs on Vast.ai.

Usage on a remote GPU server:
    python monitor_server.py --dirs results_all --port 8899

Then forward the port from your laptop (8899 avoids conflicts with cloud Jupyter on 8080):
    ssh -N -L 8899:localhost:8899 -p <PORT> root@<HOST>
and open http://localhost:8899 in your browser (auto-refreshes every 15s).
"""

import argparse
import html
import http.server
import os
import subprocess
import time
import pandas as pd

D4RL_REF = {
    "walker": (1.629008, 4592.3, 1000),
    "hopper": (-20.272305, 3234.3, 500),
    "halfcheetah": (-280.178953, 12135.0, 2500),
}


def d4rl_norm(raw, env_key):
    lo, hi, _ = D4RL_REF[env_key]
    return 100.0 * (raw - lo) / (hi - lo)


def get_gpu_info():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        rows = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 6:
                rows.append(
                    f"GPU {parts[0]} ({parts[1]}): {parts[2]}% util | "
                    f"{int(parts[3])/1024:.1f} / {int(parts[4])/1024:.1f} GB VRAM | {parts[5]}°C"
                )
        return rows
    except Exception:
        return ["nvidia-smi unavailable"]


def scan_runs(dirs):
    runs = []
    for root in dirs:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            rdir = os.path.join(root, name)
            csv_path = os.path.join(rdir, "logs", "log.csv")
            if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
                continue
            try:
                df = pd.read_csv(csv_path)
                if len(df) == 0:
                    continue
                env_key = "walker" if "walker" in name else ("hopper" if "hopper" in name else "halfcheetah")
                target_steps = D4RL_REF[env_key][2]
                steps = len(df)
                tr = float(df["train_score"].dropna().iloc[-1]) if "train_score" in df and df["train_score"].notna().any() else float("nan")
                ev = float(df["eval_score"].dropna().iloc[-1]) if "eval_score" in df and df["eval_score"].notna().any() else float("nan")
                avg = float(df["avg_eval_score"].dropna().iloc[-1]) if "avg_eval_score" in df and df["avg_eval_score"].notna().any() else float("nan")
                mtime = os.path.getmtime(csv_path)
                done = os.path.exists(os.path.join(rdir, "final_policy.pickle")) or steps >= target_steps
                active = (not done) and (time.time() - mtime < 300)
                status = "DONE" if done else ("RUNNING" if active else "PAUSED")
                group = name.rsplit("_s", 1)[0] if "_s" in name else name
                runs.append(dict(
                    root=root, name=name, group=group, env_key=env_key, status=status,
                    steps=steps, target=target_steps, pct=min(100.0, 100.0 * steps / target_steps),
                    train=tr, eval=ev, avg100=avg, d4rl=d4rl_norm(avg, env_key) if pd.notna(avg) else float("nan"),
                    age_s=int(time.time() - mtime),
                ))
            except Exception:
                continue
    return runs


def render_html(dirs):
    gpus = get_gpu_info()
    runs = scan_runs(dirs)
    n_done = sum(1 for r in runs if r["status"] == "DONE")
    n_run = sum(1 for r in runs if r["status"] == "RUNNING")

    grp_html = ""
    if runs:
        df = pd.DataFrame(runs)
        done_df = df[df["status"] == "DONE"]
        show_df = done_df if len(done_df) > 0 else df
        grp = show_df.groupby("group").agg(
            n=("d4rl", "count"),
            done=("status", lambda s: int((s == "DONE").sum())),
            mean_raw=("avg100", "mean"),
            std_raw=("avg100", "std"),
            mean_d4rl=("d4rl", "mean"),
            std_d4rl=("d4rl", "std"),
        )
        rows_g = []
        for gname, row in grp.iterrows():
            sd_raw = f"{row['std_raw']:.1f}" if pd.notna(row["std_raw"]) else "-"
            sd_d4 = f"{row['std_d4rl']:.1f}" if pd.notna(row["std_d4rl"]) else "-"
            rows_g.append(
                f"<tr><td><b>{html.escape(str(gname))}</b></td><td>{int(row['done'])}/{int(row['n'])}</td>"
                f"<td>{row['mean_raw']:.1f} ± {sd_raw}</td><td><b>{row['mean_d4rl']:.1f} ± {sd_d4}</b></td></tr>"
            )
        grp_html = "\n".join(rows_g)

    run_rows = []
    for r in sorted(runs, key=lambda x: (0 if x["status"] == "RUNNING" else (1 if x["status"] == "PAUSED" else 2), x["name"])):
        badge = {"DONE": "#0f766e", "RUNNING": "#2563eb", "PAUSED": "#d97706"}[r["status"]]
        run_rows.append(
            f"<tr><td>{html.escape(r['name'])}</td>"
            f"<td><span style='background:{badge};color:#fff;padding:2px 7px;border-radius:4px;font-size:11px'>{r['status']}</span></td>"
            f"<td><div style='width:120px;background:#e2e8f0;border-radius:4px;overflow:hidden'>"
            f"<div style='width:{r['pct']:.0f}%;background:{badge};height:10px'></div></div>"
            f"<small>{r['steps']}/{r['target']} ({r['pct']:.0f}%)</small></td>"
            f"<td>{r['train']:.1f}</td><td>{r['eval']:.1f}</td><td>{r['avg100']:.1f}</td>"
            f"<td><b>{r['d4rl']:.1f}</b></td><td>{r['age_s']}s ago</td></tr>"
        )

    gpu_lis = "".join(f"<li><code>{html.escape(g)}</code></li>" for g in gpus)
    return f"""<!doctype html>
<html><head><meta charset='utf-8'><meta http-equiv='refresh' content='15'>
<title>J-MOReL Vast.ai Monitor</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#0f172a;background:#f8fafc}}
h1,h2{{margin:14px 0 8px}} table{{border-collapse:collapse;width:100%;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.08);margin-bottom:20px}}
th,td{{padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:left;font-size:13px}} th{{background:#f1f5f9;font-weight:600}}
.card{{background:#fff;padding:12px 16px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.08);margin-bottom:16px}}
</style></head><body>
<h1>J-MOReL Live Monitor <small style='color:#64748b;font-size:14px'>(auto-refreshes every 15s | running={n_run}, done={n_done}, total={len(runs)})</small></h1>
<div class='card'><b>GPUs:</b><ul style='margin:6px 0 0 18px'>{gpu_lis}</ul></div>
<h2>Grouped D4RL Summary (Completed / Active)</h2>
<table><tr><th>Group</th><th>Done/N</th><th>Raw avg100</th><th>D4RL Normalized</th></tr>{grp_html or '<tr><td colspan=4>No logs yet</td></tr>'}</table>
<h2>All Runs</h2>
<table><tr><th>Run</th><th>Status</th><th>Progress</th><th>Train</th><th>Eval</th><th>Avg100</th><th>D4RL</th><th>Updated</th></tr>{''.join(run_rows) or '<tr><td colspan=8>Waiting for runs to start...</td></tr>'}</table>
</body></html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", default=["results_all"])
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = render_html(args.dirs).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *a):
            pass

    print(f"Serving J-MOReL live monitor on http://0.0.0.0:{args.port} watching {args.dirs}", flush=True)
    http.server.HTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
