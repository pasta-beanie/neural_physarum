"""
OSC test listener for osc_bridge.py (GOAL_LOOP M3).

  python tools/osc_listener.py --seconds 40 [--port 7000] [--log out/m3/osc_listener.log]

Start it first, then start the simulation with --osc. It prints:
  - the first message seen on every address,
  - every /spikes/burst_start and /spikes/burst_end event,
  - one summary line per second (messages, spikes),
  - a DROPPED warning whenever /spikes/counts sequence numbers skip,
  - a final table and checks.

Exit code: 0 if spike messages arrived with no dropped or malformed messages,
1 otherwise (including "nothing received").
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import defaultdict

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7000)
    ap.add_argument("--log", default=None, help="also write output to this file")
    args = ap.parse_args()

    log_f = None
    if args.log:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        log_f = open(args.log, "w", encoding="utf-8")

    lock = threading.Lock()

    def out(msg: str) -> None:
        with lock:
            print(msg, flush=True)
            if log_f:
                log_f.write(msg + "\n")
                log_f.flush()

    counts = defaultdict(int)
    first_seen: set[str] = set()
    state = {"last_seq": None, "dropped": 0, "malformed": 0, "spikes": 0, "n_units": None,
             "sec_msgs": 0, "sec_spikes": 0, "bursts_start": 0, "bursts_end": 0}
    t0 = time.time()

    def on_message(address, *a):
        with lock:
            counts[address] += 1
            state["sec_msgs"] += 1
        if address not in first_seen:
            first_seen.add(address)
            shown = list(a[:6]) + (["..."] if len(a) > 6 else [])
            out(f"[{time.time() - t0:6.2f}s] first {address} {shown} ({len(a)} args)")
        if address == "/spikes/counts":
            seq, total, unit_counts = a[0], a[1], a[2:]
            with lock:
                if state["n_units"] is None:
                    state["n_units"] = len(unit_counts)
                if sum(unit_counts) != total or len(unit_counts) != state["n_units"]:
                    state["malformed"] += 1
                last = state["last_seq"]
                if last is not None and seq != last + 1:
                    state["dropped"] += max(seq - last - 1, 1)
                    gap = (last, seq)
                else:
                    gap = None
                state["last_seq"] = seq
                state["spikes"] += total
                state["sec_spikes"] += total
            if gap:
                out(f"[{time.time() - t0:6.2f}s] DROPPED /spikes/counts between seq {gap[0]} and {gap[1]}")
        elif address == "/spikes/burst_start":
            state["bursts_start"] += 1
            out(f"[{time.time() - t0:6.2f}s] burst_start id={a[0]} t={a[1]:.2f}s sync={a[2]:.2f}")
        elif address == "/spikes/burst_end":
            state["bursts_end"] += 1
            out(f"[{time.time() - t0:6.2f}s] burst_end   id={a[0]} t={a[1]:.2f}s duration={a[2]:.2f}s")

    d = Dispatcher()
    d.set_default_handler(on_message)
    server = ThreadingOSCUDPServer((args.host, args.port), d)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out(f"[osc_listener] listening on {args.host}:{args.port} for {args.seconds:g} s")

    try:
        end = t0 + args.seconds
        while time.time() < end:
            time.sleep(1.0)
            with lock:
                m, s = state["sec_msgs"], state["sec_spikes"]
                state["sec_msgs"] = state["sec_spikes"] = 0
            if m:
                out(f"[{time.time() - t0:6.2f}s] {m} msgs/s, {s} spikes")
    finally:
        server.shutdown()

    out("\naddress                   messages")
    for a in sorted(counts):
        out(f"  {a:24} {counts[a]:7d}")
    ok = counts.get("/spikes/counts", 0) > 0 and state["dropped"] == 0 and state["malformed"] == 0
    out(f"\n/spikes/counts: {counts.get('/spikes/counts', 0)} messages, last seq {state['last_seq']}, "
        f"{state['spikes']:,} spikes, {state['n_units']} units per message")
    out(f"bursts: {state['bursts_start']} started, {state['bursts_end']} ended")
    out(f"dropped: {state['dropped']} | malformed: {state['malformed']} | "
        f"{'OK' if ok else 'FAILED'}")
    if log_f:
        log_f.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
