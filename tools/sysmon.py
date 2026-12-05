"""
System-load guardrails for simulation runs (see GOAL_LOOP.md, "Guardrails").

  python tools/sysmon.py --check
      One sample. Exit 1 if any hard or soft limit is exceeded (prints why).

  python tools/sysmon.py --watch --pid PID --log out/sysmon.csv
      Sample every 2 s until PID exits. If a HARD limit holds for 3 consecutive
      samples, terminate PID and all its children, then exit 1.
      SOFT limits are logged; exit code 2 means "run finished but a soft limit
      was hit: stop and report before the next run". Otherwise exit 0.
      A summary with peak values is written next to the log (.summary.json).

Limits (override with flags, e.g. a deliberately low --max-ram-pct to test the kill):
  hard: GPU temp > 83 C, VRAM > 90 %, system RAM > 85 %
  soft: GPU temp > 78 C, system CPU > 90 % for 30 s

GPU fields come from nvidia-smi and are skipped (left blank) on Macs or machines
without it. Requires psutil.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import psutil

NVIDIA_QUERY = [
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
    "--format=csv,noheader,nounits",
]
HAS_NVIDIA = shutil.which("nvidia-smi") is not None


@dataclass
class Limits:
    hard_gpu_temp: float = 83.0
    hard_vram_pct: float = 90.0
    hard_ram_pct: float = 85.0
    soft_gpu_temp: float = 78.0
    soft_cpu_pct: float = 90.0
    soft_cpu_secs: float = 30.0
    consecutive: int = 3


def read_gpu() -> dict:
    """First GPU's utilisation / VRAM / temperature, or {} if unavailable."""
    if not HAS_NVIDIA:
        return {}
    try:
        out = subprocess.run(NVIDIA_QUERY, capture_output=True, text=True, timeout=5).stdout
        util, used, total, temp = [float(x) for x in out.strip().splitlines()[0].split(",")]
    except Exception:
        return {}
    return {
        "gpu_util": util,
        "vram_used_mb": used,
        "vram_pct": 100.0 * used / total if total else 0.0,
        "gpu_temp": temp,
    }


def sample(cpu_interval: float | None = None) -> dict:
    """One system sample. cpu_interval=None uses the time since the last call."""
    s = {
        "time": time.strftime("%H:%M:%S"),
        "cpu_pct": psutil.cpu_percent(interval=cpu_interval),
        "ram_pct": psutil.virtual_memory().percent,
    }
    s.update(read_gpu())
    return s


def hard_violations(s: dict, lim: Limits) -> list[str]:
    v = []
    if s.get("gpu_temp") is not None and s["gpu_temp"] > lim.hard_gpu_temp:
        v.append(f"GPU temp {s['gpu_temp']:.0f} C > {lim.hard_gpu_temp:.0f} C")
    if s.get("vram_pct") is not None and s["vram_pct"] > lim.hard_vram_pct:
        v.append(f"VRAM {s['vram_pct']:.1f}% > {lim.hard_vram_pct:.0f}%")
    if s["ram_pct"] > lim.hard_ram_pct:
        v.append(f"RAM {s['ram_pct']:.1f}% > {lim.hard_ram_pct:.0f}%")
    return v


def soft_gpu_violation(s: dict, lim: Limits) -> str | None:
    if s.get("gpu_temp") is not None and s["gpu_temp"] > lim.soft_gpu_temp:
        return f"GPU temp {s['gpu_temp']:.0f} C > soft {lim.soft_gpu_temp:.0f} C"
    return None


def kill_tree(pid: int) -> None:
    """Terminate a process and all its children (a Windows venv python.exe is
    only a launcher; the real interpreter is its child)."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=5)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def tree_rss_mb(pid: int) -> float | None:
    try:
        parent = psutil.Process(pid)
        procs = [parent] + parent.children(recursive=True)
        return sum(p.memory_info().rss for p in procs) / 2**20
    except psutil.Error:
        return None


def check(lim: Limits) -> int:
    s = sample(cpu_interval=1.0)
    gpu = (f"GPU {s['gpu_util']:.0f}% | VRAM {s['vram_pct']:.1f}% | {s['gpu_temp']:.0f} C"
           if "gpu_temp" in s else "GPU n/a")
    print(f"[sysmon] CPU {s['cpu_pct']:.0f}% | RAM {s['ram_pct']:.1f}% | {gpu}")
    problems = hard_violations(s, lim)
    soft = soft_gpu_violation(s, lim)
    if soft:
        problems.append(soft)
    if s["cpu_pct"] > lim.soft_cpu_pct:
        problems.append(f"CPU {s['cpu_pct']:.0f}% > soft {lim.soft_cpu_pct:.0f}%")
    if problems:
        print("[sysmon] CHECK FAILED: " + "; ".join(problems))
        return 1
    print("[sysmon] check ok")
    return 0


FIELDS = ["time", "cpu_pct", "ram_pct", "gpu_util", "vram_used_mb", "vram_pct",
          "gpu_temp", "proc_rss_mb", "hard_streak", "event"]


def watch(pid: int, log_path: str, interval: float, lim: Limits) -> int:
    if not psutil.pid_exists(pid):
        print(f"[sysmon] PID {pid} not running")
        return 1
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    psutil.cpu_percent(interval=None)  # prime the CPU counter

    peaks = {"cpu_pct": 0.0, "ram_pct": 0.0, "gpu_util": 0.0, "vram_used_mb": 0.0,
             "vram_pct": 0.0, "gpu_temp": 0.0, "proc_rss_mb": 0.0}
    soft_events: list[str] = []
    hard_streak = 0
    cpu_high_since = None
    exit_code = 0
    n = 0

    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        print(f"[sysmon] watching PID {pid}, logging to {log_path}")

        while psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
            time.sleep(interval)
            if not psutil.pid_exists(pid):
                break
            s = sample()
            s["proc_rss_mb"] = tree_rss_mb(pid)
            n += 1
            for k in peaks:
                if s.get(k) is not None:
                    peaks[k] = max(peaks[k], s[k])

            events = []
            hard = hard_violations(s, lim)
            hard_streak = hard_streak + 1 if hard else 0
            if hard:
                events.append("HARD " + "; ".join(hard))

            soft = soft_gpu_violation(s, lim)
            if soft:
                events.append("SOFT " + soft)
            if s["cpu_pct"] > lim.soft_cpu_pct:
                cpu_high_since = cpu_high_since or time.time()
                if time.time() - cpu_high_since >= lim.soft_cpu_secs:
                    events.append(f"SOFT CPU > {lim.soft_cpu_pct:.0f}% for {lim.soft_cpu_secs:.0f}s")
            else:
                cpu_high_since = None
            soft_events += [e for e in events if e.startswith("SOFT")]

            s["hard_streak"] = hard_streak
            s["event"] = " | ".join(events)
            w.writerow(s)
            f.flush()

            if hard_streak >= lim.consecutive:
                print(f"[sysmon] HARD LIMIT for {hard_streak} samples ({'; '.join(hard)}): "
                      f"terminating PID {pid}")
                kill_tree(pid)
                exit_code = 1
                break

    if exit_code == 0 and soft_events:
        exit_code = 2
        print(f"[sysmon] soft limit hit: {soft_events[0]} (stop and report before next run)")

    summary = {
        "pid": pid, "samples": n, "exit_code": exit_code,
        "killed": exit_code == 1, "soft_events": sorted(set(soft_events)),
        "peaks": {k: round(v, 1) for k, v in peaks.items()},
        "limits": lim.__dict__,
    }
    with open(os.path.splitext(log_path)[0] + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    p = summary["peaks"]
    print(f"[sysmon] done: {n} samples | peak CPU {p['cpu_pct']}% | RAM {p['ram_pct']}% | "
          f"GPU {p['gpu_util']}% | VRAM {p['vram_used_mb']} MB ({p['vram_pct']}%) | "
          f"GPU temp {p['gpu_temp']} C | sim RSS {p['proc_rss_mb']} MB")
    return exit_code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="one sample; exit 1 if over a limit")
    mode.add_argument("--watch", action="store_true", help="watch --pid until it exits")
    ap.add_argument("--pid", type=int)
    ap.add_argument("--log", default="out/sysmon.csv")
    ap.add_argument("--interval", type=float, default=2.0)
    d = Limits()
    ap.add_argument("--max-gpu-temp", type=float, default=d.hard_gpu_temp)
    ap.add_argument("--max-vram-pct", type=float, default=d.hard_vram_pct)
    ap.add_argument("--max-ram-pct", type=float, default=d.hard_ram_pct)
    ap.add_argument("--soft-gpu-temp", type=float, default=d.soft_gpu_temp)
    ap.add_argument("--soft-cpu-pct", type=float, default=d.soft_cpu_pct)
    args = ap.parse_args()

    lim = Limits(hard_gpu_temp=args.max_gpu_temp, hard_vram_pct=args.max_vram_pct,
                 hard_ram_pct=args.max_ram_pct, soft_gpu_temp=args.soft_gpu_temp,
                 soft_cpu_pct=args.soft_cpu_pct)
    if args.check:
        return check(lim)
    if args.pid is None:
        ap.error("--watch needs --pid")
    return watch(args.pid, args.log, args.interval, lim)


if __name__ == "__main__":
    sys.exit(main())
