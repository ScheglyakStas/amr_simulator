#!/usr/bin/env python3
"""Benchmark of the three coordination algorithms (CBS, TPTS, CBBA) on the kinematic mock sim.

    source /opt/ros/lyrical/setup.bash && source ~/amr_simulator/install/setup.bash
    python3 experiments/benchmark.py run            # all runs (skips the ones that already finished)
    python3 experiments/benchmark.py plot           # results/*.csv and results/*.png from the finished runs
    python3 experiments/benchmark.py run --robots 4 --seeds 1 2 --algos cbs    # a subset

Each run is the full ROS stack (``demo.launch.py``: mock sim, warehouse manager, one robot_agent per robot and the
CBS fleet_planner) on its own ROS domain, so several runs go in parallel. The mock runs ``--rate`` times faster than
real time; everything uses sim time. Runs land in out/runs/<tag>/<algo>_n<robots>_s<seed>/ (summary.json, orders.csv,
timeline.csv) with logs in logs/<tag>/.

Workload: a saturated order stream (an order every ``--order-interval`` s while fewer than ``--open-per-robot`` x N
orders wait), so every robot can always find work and the throughput measures what the fleet can do, not the arrival
rate. Metrics are taken over the window [``--warmup``, ``--duration``] s of sim time (timeline.csv), which leaves out
the start, when every robot leaves home at once with a full battery:

* throughput        orders delivered per hour;
* travel / delivery cell moves + 90-degree turns per delivered order (each costs 0.5 % battery: energy per order);
* CPU / delivery    CPU time spent in coordination code per delivered order, summed over all nodes (robot agents'
                    strategy callbacks, the CBS fleet_planner), per-thread CPU clock.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
ALGOS = ["cbs", "tpts", "cbba"]
LABELS = {"cbs": "CBS (centralized)", "tpts": "TPTS (token passing)", "cbba": "CBBA + ADPP (auction)"}
METRICS = {
    # key: (y label, file stem, title)
    "throughput": ("Throughput [orders / h]", "throughput", "Throughput"),
    "travel_per_delivery": ("Moves + turns per delivered order", "travel_per_delivery", "Travel cost per order"),
    "cpu_ms_per_delivery": ("Coordination CPU per delivered order [ms]", "cpu_per_delivery",
                            "Coordination compute per order"),
}


def run_name(algo: str, n: int, seed: int) -> str:
    return f"{algo}_n{n}_s{seed}"


def finished(out: Path, duration: float) -> bool:
    tl = out / "timeline.csv"
    if not tl.exists():
        return False
    rows = list(csv.DictReader(tl.open()))
    return bool(rows) and float(rows[-1]["t"]) >= duration


def run_one(job: tuple, args, domain: int) -> str:
    algo, n, seed = job
    name = run_name(algo, n, seed)
    out = WS / "out" / "runs" / args.tag / name
    if finished(out, args.duration):
        return f"{name}: done before, skipped"
    log_dir = WS / "logs" / args.tag
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    cmd = ["ros2", "launch", "amr_swarm", "demo.launch.py", f"robots:={n}", f"algo:={algo}", "mock:=true",
           f"rate:={args.rate}", "gui:=false", f"duration:={args.duration}", f"order_interval:={args.order_interval}",
           f"max_open:={args.open_per_robot * n}", f"seed:={seed}", f"run_name:={args.tag}/{name}"]
    t_start = time.monotonic()
    timeout = args.duration / args.rate * 3 + 180  # wall seconds
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        status = "timeout"
        while time.monotonic() - t_start < timeout:
            if proc.poll() is not None:
                status = f"launch exited ({proc.returncode})"
                break
            # the manager writes a timeline row every 10 s of sim time; one past the duration ends the run
            if finished(out, args.duration + 10):
                status = "ok"
                break
            time.sleep(2.0)
        stop(proc)
    wall = time.monotonic() - t_start
    if status == "ok" and not finished(out, args.duration):
        status = "no timeline"
    return f"{name}: {status} after {wall:.0f} s wall (domain {domain})"


def stop(proc: subprocess.Popen) -> None:
    """Ctrl+C to the launch group (the nodes write their summaries), then TERM / KILL."""
    for sig, wait in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass


def cmd_run(args) -> None:
    if "AMENT_PREFIX_PATH" not in os.environ or "amr_swarm" not in os.environ.get("AMENT_PREFIX_PATH", ""):
        sys.exit("source /opt/ros/lyrical/setup.bash and install/setup.bash first")
    jobs = sorted(itertools.product(args.algos, args.robots, args.seeds), key=lambda j: (-j[1], j[2], j[0]))
    # parallel runs within a CPU budget counted in robots (a 16-robot run uses ~2.6 cores at 2x)
    print(f"{len(jobs)} runs, {args.duration:.0f} s sim time each at {args.rate}x, up to {args.max_robots} robots "
          f"at once, output out/runs/{args.tag}/", flush=True)
    free_domains = list(range(args.domain, args.domain + 64))
    budget = {"robots": 0}
    import threading
    cv = threading.Condition()

    def worker(job):
        n = job[1]
        with cv:
            cv.wait_for(lambda: budget["robots"] == 0 or budget["robots"] + n + 1 <= args.max_robots)
            budget["robots"] += n + 1
            domain = free_domains.pop(0)
        try:
            msg = run_one(job, args, domain)
        finally:
            with cv:
                budget["robots"] -= n + 1
                free_domains.append(domain)
                cv.notify_all()
        print(time.strftime("%H:%M:%S ") + msg, flush=True)

    with ThreadPoolExecutor(max_workers=args.max_robots) as pool:
        for job in jobs:
            pool.submit(worker, job)
            time.sleep(0.5)  # in order: bigger runs claim the budget first


def window(out: Path, t0: float, t1: float) -> dict | None:
    """Counter differences over [t0, t1] s of sim time from timeline.csv (rows every 10 s)."""
    tl = out / "timeline.csv"
    if not tl.exists():
        return None
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(tl.open())]
    a = min(rows, key=lambda r: abs(r["t"] - t0))
    b = min(rows, key=lambda r: abs(r["t"] - t1))
    if b["t"] < t1 - 15 or abs(a["t"] - t0) > 15:
        return None
    return {k: b[k] - a[k] for k in rows[0]} | {"last": b}


def cmd_plot(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = Path(args.results)
    res.mkdir(exist_ok=True)
    raw = []
    for algo, n, seed in itertools.product(args.algos, args.robots, args.seeds):
        out = WS / "out" / "runs" / args.tag / run_name(algo, n, seed)
        w = window(out, args.warmup, args.duration)
        if w is None:
            print(f"missing or incomplete: {out.name}")
            continue
        summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        hours = w["t"] / 3600.0
        d = w["delivered"]
        raw.append({
            "algo": algo, "robots": n, "seed": seed, "window_s": round(w["t"], 1), "delivered": int(d),
            "throughput": round(d / hours, 3),
            "travel_per_delivery": round((w["moves"] + w["turns"]) / d, 3) if d else None,
            "cpu_ms_per_delivery": round(1000.0 * w["coord_cpu_s"] / d, 3) if d else None,
            "moves": int(w["moves"]), "turns": int(w["turns"]), "coord_cpu_s": round(w["coord_cpu_s"], 3),
            "charges": int(w["charges"]), "blocked_robot_steps": round(w["blocked_steps"], 2),
            "contacts_total": int(w["last"]["contacts"]), "plan_conflicts_total": int(w["last"]["plan_conflicts"]),
            "max_lag_steps": w["last"]["max_lag_steps"], "spawn_failures": summ.get("spawn_failures"),
            "cbs_prioritized_rounds": summ.get("planner_stats", {}).get("prioritized"),
            "cbs_late_rounds": summ.get("planner_stats", {}).get("late"),
        })
    if not raw:
        sys.exit("no finished runs")
    with (res / "runs.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(raw[0]))
        wr.writeheader()
        wr.writerows(raw)

    colors = {"cbs": "#2a6fdb", "tpts": "#e07b00", "cbba": "#1a9e5c"}
    markers = {"cbs": "o", "tpts": "s", "cbba": "^"}
    for key, (ylabel, stem, title) in METRICS.items():
        agg = []
        for algo in args.algos:
            for n in args.robots:
                xs = [r[key] for r in raw if r["algo"] == algo and r["robots"] == n and r[key] is not None]
                if xs:
                    agg.append({"algo": algo, "robots": n, "runs": len(xs), "mean": round(statistics.mean(xs), 3),
                                "std": round(statistics.stdev(xs), 3) if len(xs) > 1 else 0.0,
                                "min": min(xs), "max": max(xs)})
        with (res / f"{stem}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["algo", "robots", "runs", "mean", "std", "min", "max"])
            wr.writeheader()
            wr.writerows(agg)
        fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
        for i, algo in enumerate(args.algos):
            pts = [a for a in agg if a["algo"] == algo]
            if not pts:
                continue
            x = [p["robots"] + (i - 1) * 0.12 for p in pts]  # small offset so the bars do not overlap
            m = [p["mean"] for p in pts]
            s = [p["std"] for p in pts]
            ax.fill_between(x, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)],
                            color=colors[algo], alpha=0.12, linewidth=0)
            ax.errorbar(x, m, yerr=s, color=colors[algo], marker=markers[algo], markersize=5, linewidth=1.8,
                        capsize=4, label=LABELS[algo])
        ax.set_xticks(args.robots)
        ax.set_xlabel("Robots")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} (mean ± std over {len(args.seeds)} seeds)", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(res / f"{stem}.png")
        plt.close(fig)
        print(f"wrote {res / stem}.png and .csv")
    print(f"wrote {res / 'runs.csv'} (one row per run)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "plot"])
    p.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS)
    p.add_argument("--robots", nargs="+", type=int, default=[4, 8, 12, 16])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    p.add_argument("--duration", type=float, default=1200.0, help="sim time per run [s]")
    p.add_argument("--warmup", type=float, default=300.0, help="start of the measurement window [s sim time]")
    p.add_argument("--rate", type=float, default=2.0, help="mock real-time factor (4x let robots lag a step "
                   "behind the clock and produced contacts; 2x keeps the lag at ~0.2 steps)")
    p.add_argument("--order-interval", type=float, default=1.0, help="mean time between orders [s sim time]")
    p.add_argument("--open-per-robot", type=int, default=2, help="cap on waiting orders per robot")
    p.add_argument("--max-robots", type=int, default=85, help="CPU budget of the parallel runs: robots plus one per "
                   "run (85 at 2x keeps a 16-core machine about half busy)")
    p.add_argument("--domain", type=int, default=30, help="first ROS domain id of the parallel runs")
    p.add_argument("--tag", default="bench", help="output folder under out/runs and logs")
    p.add_argument("--results", default=str(WS / "results"), help="plot: folder for the graphs and CSV files")
    args = p.parse_args()
    cmd_run(args) if args.command == "run" else cmd_plot(args)


if __name__ == "__main__":
    main()
