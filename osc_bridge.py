"""
Optional OSC bridge: sends neural, spike and trail values to TouchDesigner,
sonic-bin or any OSC receiver.

Enable with:   python neural_physarum.py --osc [--osc-host 127.0.0.1] [--osc-port 7000]
Test with:     python tools/osc_listener.py --seconds 40      (then start the sim)

Requires `pip install python-osc`. If the package is missing, the bridge
prints one warning and turns itself into a no-op, so the simulation still
runs with a single command.

Addresses
---------
Continuous values (one float/int each, rate-limited to `--osc-hz`, default 60):

    /neural/rate            driver population rate (0..2, ~0.5 at rest)
    /neural/deposit         deposit strength sent to the agents
    /neural/sense_dist      sensor distance (cells)
    /neural/move_angle      turn angle (radians)
    /neural/burst           burst envelope (0 when quiet, up to ~2)
    /neural/synchrony       fraction of units/channels active in the current 50 ms bin
                            (organoid driver; 0 for the synthetic driver)
    /stats/trail_density    mean trail value per cell (raw units)
    /stats/occupancy        fraction of cells with visible trail (0..1)
    /stats/agent_count      number of agents (int)
    /loop/enabled           1 if closed-loop feedback is on, else 0
    /loop/error             relative density error (+ = denser than setpoint)
    /loop/burst_scale       burst gain from the closed-loop controller

Spike-level (organoid driver with per-unit data; nothing is sent otherwise):

    /spikes/counts  seq total c0 c1 ... c{N-1}
        One message per rate-limited send. `seq` counts these messages from 0
        (a gap means a message was lost), `total` is the number of spikes in it,
        and c_i are spikes of unit i since the previous message. Counts are
        accumulated between sends, so the rate limit never drops spikes. N is the
        number of units (131 for DANDI 001603 HO1), constant during a run.
    /spikes/burst_start  id t sync
        Sent immediately (not rate-limited) when the burst envelope rises above
        0.05. id counts bursts from 0, t is simulated time in seconds, sync the
        synchrony at onset.
    /spikes/burst_end    id t duration
        Sent immediately when the envelope falls back below 0.05.

Timing: messages are sent as the simulation runs. In the window, or headless
with `--realtime`, simulated time tracks the wall clock. A plain headless run
is much faster than real time, so its messages arrive compressed in time.

TouchDesigner setup
-------------------
1. Add an **OSC In CHOP**. Set *Network Port* to the same port (default 7000)
   and *Local Address* blank (listen on all interfaces).
2. Each single-value address arrives as a channel named after the address
   with the leading slash removed (e.g. `neural/rate`).
3. For `/spikes/counts` and the burst events use an **OSC In DAT** (keeps every
   message with all its arguments) and parse it in a DAT Execute callback, or
   feed a Script CHOP that builds one channel per unit.
4. Optional: a **Select CHOP** (e.g. `neural/*`) and a **Lag** or **Filter CHOP**
   to smooth before driving parameters.
If TouchDesigner runs on another machine, pass `--osc-host <that IP>` and
allow UDP on the port through its firewall.
"""

from __future__ import annotations

import time

import numpy as np

try:
    from pythonosc.udp_client import SimpleUDPClient
except ImportError:  # optional dependency
    SimpleUDPClient = None

BURST_ON = 0.05   # burst envelope threshold for /spikes/burst_start / _end


class OSCBridge:
    """Rate-limited OSC sender. Safe to call every frame."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7000, max_hz: float = 60.0):
        self.host = host
        self.port = port
        self.min_interval = 1.0 / max_hz if max_hz > 0 else 0.0
        self._last_send = 0.0
        self.client = None

        # Spike-level state
        self._pending: np.ndarray | None = None   # per-unit counts not yet sent
        self.counts_seq = 0                        # /spikes/counts messages sent
        self.spikes_sent = 0
        self.spikes_seen = 0
        self._in_burst = False
        self._burst_t0 = 0.0
        self.burst_id = 0                          # bursts started
        self.send_errors = 0

        if SimpleUDPClient is None:
            print("[osc] python-osc not installed; OSC output disabled. "
                  "Install with: pip install python-osc")
            return
        self.client = SimpleUDPClient(host, port)
        print(f"[osc] Sending to {host}:{port}")

    @property
    def active(self) -> bool:
        return self.client is not None

    def _send_now(self, address: str, value) -> bool:
        try:
            self.client.send_message(address, value)
            return True
        except OSError as e:
            self.send_errors += 1
            if self.send_errors <= 3:
                print(f"[osc] send failed ({address}): {e}")
            return False

    def send(self, values: dict[str, float | int]) -> bool:
        """Send a dict of {address: value}, rate-limited. Returns True if sent.

        Network errors are reported (first three) and never interrupt the
        simulation.
        """
        if self.client is None:
            return False
        now = time.perf_counter()
        # 10% slack: frames arrive with jitter around the interval, and a
        # strict check would drop ~40% of sends when fps == max_hz.
        if now - self._last_send < self.min_interval * 0.9:
            return False
        self._last_send = now
        ok = True
        for address, value in values.items():
            ok = self._send_now(address, value) and ok
        return ok

    def _flush_counts(self) -> None:
        if self._pending is None:
            return
        counts = self._pending.astype(np.int64)
        total = int(counts.sum())
        if self._send_now("/spikes/counts", [self.counts_seq, total] + counts.tolist()):
            self.counts_seq += 1
            self.spikes_sent += total
            self._pending[:] = 0

    def _burst_events(self, burst: float, synchrony: float, sim_time: float) -> None:
        """Burst onset/offset events, sent immediately (never rate-limited)."""
        if not self._in_burst and burst > BURST_ON:
            self._in_burst = True
            self._burst_t0 = sim_time
            self._send_now("/spikes/burst_start", [self.burst_id, float(sim_time), float(synchrony)])
        elif self._in_burst and burst <= BURST_ON:
            self._in_burst = False
            self._send_now("/spikes/burst_end",
                           [self.burst_id, float(sim_time), float(sim_time - self._burst_t0)])
            self.burst_id += 1

    def send_frame(self, mod: dict, stats, feedback, loop_enabled: bool, agent_count: int,
                   sim_time: float = 0.0) -> bool:
        """Pack and send the simulation's per-frame state."""
        if self.client is None:
            return False

        counts = mod.get("unit_counts")
        if counts is not None:
            if self._pending is None:
                self._pending = np.zeros(len(counts), dtype=np.float64)
            self._pending += counts
            self.spikes_seen += int(counts.sum())
            self._burst_events(float(mod.get("burst", 0.0)), float(mod.get("synchrony", 0.0)), sim_time)

        sent = self.send({
            "/neural/rate": float(mod["rate"]),
            "/neural/deposit": float(mod["deposit"]),
            "/neural/sense_dist": float(mod["sense_dist"]),
            "/neural/move_angle": float(mod["move_angle"]),
            "/neural/burst": float(mod.get("burst", 0.0)),
            "/neural/synchrony": float(mod.get("synchrony", 0.0)),
            "/stats/trail_density": float(stats.mean_density),
            "/stats/occupancy": float(stats.occupancy),
            "/stats/agent_count": int(agent_count),
            "/loop/enabled": int(loop_enabled),
            "/loop/error": float(feedback.error),
            "/loop/burst_scale": float(feedback.burst_prob_scale),
        })
        if sent:
            self._flush_counts()
        return sent

    def close(self) -> None:
        """Send any spikes still pending, then print what was sent."""
        if self.client is None:
            return
        self._flush_counts()
        print(f"[osc] sent {self.counts_seq} /spikes/counts messages carrying "
              f"{self.spikes_sent:,} of {self.spikes_seen:,} spikes | "
              f"{self.burst_id} bursts ended{' (one still open)' if self._in_burst else ''} | "
              f"{self.send_errors} send errors")
