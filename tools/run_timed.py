"""
Time-boxed, sysmon-watched headless simulation run (GOAL_LOOP.md guardrails).

  python tools/run_timed.py --seconds 20 --tag m0_baseline -- --record-every 30
  python tools/run_timed.py --seconds 30 --tag real -- --driver organoid --data data/x.csv

What it does, in order:
  1. Refuses to start if a neural_physarum.py process is already running
     (pass --stop-leftovers to stop them first). One simulation at a time.
  2. Runs `tools/sysmon.py --check`; refuses to start if it fails.
  3. Launches `neural_physarum.py --headless --seconds N --record out/<tag>/frames`
     plus any extra sim arguments given after `--`.
  4. Launches `tools/sysmon.py --watch --pid <sim>` logging to out/<tag>/sysmon.csv.
  5. Waits for the sim (wall-clock cap: N + --grace seconds), then always stops
     both processes, even on Ctrl+C or errors.

Outputs in out/<tag>/: sim.log, sysmon.csv, sysmon.summary.json, frames/*.png.
Exit code: 0 ok | 1 failed / killed by sysmon / pre-flight refused | 2 soft limit hit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from sysmon import kill_tree  # noqa: E402

SIM = os.path.join(ROOT, "neural_physarum.py")
SYSMON = os.path.join(ROOT, "tools", "sysmon.py")
MAX_DEV_SECONDS = 120  # GOAL_LOOP.md: max 120 s per run while developing


def find_running_sims() -> list[psutil.Process]:
    me = os.getpid()
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info["name"] or "").lower()
            args = p.info["cmdline"] or []
        except psutil.Error:
            continue
        # Only Python processes whose script argument is the sim. Matching the
        # whole command line also caught shells whose command text merely
        # mentioned the file name, and refused runs for no reason.
        if (p.info["pid"] != me and name.startswith("python")
                and any(os.path.basename(a) == "neural_physarum.py" for a in args[1:])):
            found.append(p)
    return found


def pump(stream, log_file):
    """Copy the sim's output to the console and its log file."""
    for line in iter(stream.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
        log_file.write(line)
        log_file.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--tag", default="run", help="output folder name under out/")
    ap.add_argument("--no-record", action="store_true", help="do not save frames")
    ap.add_argument("--grace", type=float, default=60.0,
                    help="extra wall-clock seconds allowed for startup/compile")
    ap.add_argument("--stop-leftovers", action="store_true",
                    help="stop already-running neural_physarum.py processes first")
    ap.add_argument("--allow-long", action="store_true",
                    help=f"allow --seconds above {MAX_DEV_SECONDS} (final renders only)")
    # sysmon limit overrides, passed straight through (e.g. low values to test the kill)
    for flag in ("--max-gpu-temp", "--max-vram-pct", "--max-ram-pct"):
        ap.add_argument(flag, type=float)
    ap.add_argument("sim_args", nargs=argparse.REMAINDER,
                    help="extra arguments for neural_physarum.py, after --")
    args = ap.parse_args()
    sim_args = [a for a in args.sim_args if a != "--"]

    if args.seconds > MAX_DEV_SECONDS and not args.allow_long:
        print(f"[run] --seconds {args.seconds:g} exceeds the {MAX_DEV_SECONDS} s dev cap "
              f"(use --allow-long for final renders)")
        return 1

    # 1. One simulation at a time
    leftovers = find_running_sims()
    if leftovers:
        pids = [p.pid for p in leftovers]
        if not args.stop_leftovers:
            print(f"[run] Simulation already running (PIDs {pids}); refusing. "
                  f"Use --stop-leftovers to stop them.")
            return 1
        print(f"[run] Stopping leftover simulation PIDs {pids}")
        for p in leftovers:
            kill_tree(p.pid)

    # 2. Pre-flight system check
    if subprocess.run([sys.executable, SYSMON, "--check"]).returncode != 0:
        print("[run] sysmon --check failed; not starting the run.")
        return 1

    out_dir = os.path.join(ROOT, "out", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    sim_cmd = [sys.executable, "-u", SIM, "--headless", "--seconds", str(args.seconds)]
    if not args.no_record:
        sim_cmd += ["--record", os.path.join(out_dir, "frames")]
    sim_cmd += sim_args

    mon_cmd_extra = []
    for name in ("max_gpu_temp", "max_vram_pct", "max_ram_pct"):
        v = getattr(args, name)
        if v is not None:
            mon_cmd_extra += ["--" + name.replace("_", "-"), str(v)]

    sim = mon = None
    pump_thread = None
    sim_rc = mon_rc = None
    timed_out = False
    started = time.time()
    log_file = open(os.path.join(out_dir, "sim.log"), "w", encoding="utf-8")
    try:
        # 3. Simulation
        print(f"[run] {' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in sim_cmd[1:])}")
        sim = subprocess.Popen(sim_cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
        pump_thread = threading.Thread(target=pump, args=(sim.stdout, log_file), daemon=True)
        pump_thread.start()

        # 4. Watcher
        mon = subprocess.Popen([sys.executable, SYSMON, "--watch", "--pid", str(sim.pid),
                                "--log", os.path.join(out_dir, "sysmon.csv")] + mon_cmd_extra,
                               cwd=ROOT)

        # 5. Wait with a wall-clock cap
        try:
            sim_rc = sim.wait(timeout=args.seconds + args.grace)
        except subprocess.TimeoutExpired:
            timed_out = True
            print(f"[run] Wall-clock cap reached; stopping the simulation.")
            kill_tree(sim.pid)
            sim_rc = sim.wait(timeout=10)
        try:
            mon_rc = mon.wait(timeout=15)
        except subprocess.TimeoutExpired:
            kill_tree(mon.pid)
            mon_rc = mon.wait(timeout=10)
    except KeyboardInterrupt:
        print("[run] Interrupted; cleaning up.")
    finally:
        for proc in (sim, mon):
            if proc is not None and proc.poll() is None:
                kill_tree(proc.pid)
        if pump_thread is not None:
            pump_thread.join(timeout=5)
        log_file.close()

    # Report
    summary_path = os.path.join(out_dir, "sysmon.summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    frames_dir = os.path.join(out_dir, "frames")
    n_frames = len(os.listdir(frames_dir)) if os.path.isdir(frames_dir) else 0
    killed = summary.get("killed", False)
    print(f"[run] wall {time.time() - started:.1f} s | sim exit {sim_rc} | sysmon exit {mon_rc}"
          f"{' | KILLED by sysmon' if killed else ''}{' | wall-clock cap' if timed_out else ''}"
          f" | {n_frames} frames in {os.path.relpath(frames_dir, ROOT)}")

    if killed or timed_out or sim_rc not in (0, None) or mon_rc not in (0, 2, None):
        return 1
    if mon_rc == 2:
        print("[run] Soft limit hit: stop and report before the next run.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
