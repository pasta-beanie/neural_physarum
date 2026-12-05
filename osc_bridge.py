"""
Optional OSC bridge: sends neural and trail values to TouchDesigner.

Enable with:   python neural_physarum.py --osc [--osc-host 127.0.0.1] [--osc-port 7000]

Requires `pip install python-osc`. If the package is missing, the bridge
prints one warning and turns itself into a no-op, so the simulation still
runs with a single command.

Addresses sent (one float/int each, rate-limited to `max_hz`):

    /neural/rate            driver population rate (0..2)
    /neural/deposit         deposit strength sent to the agents
    /neural/sense_dist      sensor distance (cells)
    /neural/move_angle      turn angle (radians)
    /neural/burst           current burst envelope (0 when quiet)
    /neural/synchrony       fraction of channels active (organoid driver; 0 otherwise)
    /stats/trail_density    mean trail value per cell (raw units)
    /stats/occupancy        fraction of cells with visible trail (0..1)
    /stats/agent_count      number of agents (int)
    /loop/enabled           1 if closed-loop feedback is on, else 0
    /loop/error             relative density error (+ = denser than setpoint)
    /loop/burst_scale       burst probability multiplier from the controller

TouchDesigner setup
-------------------
1. Add an **OSC In CHOP**. Set *Network Port* to the same port (default 7000)
   and *Local Address* blank (listen on all interfaces).
2. Each address arrives as a channel, named after the address with the
   leading slash removed (e.g. `neural/rate`).
3. Optional: add a **Select CHOP** (e.g. `neural/*`) and a **Lag** or
   **Filter CHOP** to smooth before driving parameters.
4. Reference channels in parameters with an expression, for example
   `op('oscin1')['neural/rate']`, or drag the channel onto a parameter and
   choose *CHOP Reference*.
If TouchDesigner runs on another machine, pass `--osc-host <that IP>` and
allow UDP on the port through its firewall.
"""

from __future__ import annotations

import time

try:
    from pythonosc.udp_client import SimpleUDPClient
except ImportError:  # optional dependency
    SimpleUDPClient = None


class OSCBridge:
    """Rate-limited OSC sender. Safe to call every frame."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7000, max_hz: float = 60.0):
        self.host = host
        self.port = port
        self.min_interval = 1.0 / max_hz if max_hz > 0 else 0.0
        self._last_send = 0.0
        self.client = None

        if SimpleUDPClient is None:
            print("[osc] python-osc not installed; OSC output disabled. "
                  "Install with: pip install python-osc")
            return
        self.client = SimpleUDPClient(host, port)
        print(f"[osc] Sending to {host}:{port}")

    @property
    def active(self) -> bool:
        return self.client is not None

    def send(self, values: dict[str, float | int]) -> bool:
        """Send a dict of {address: value}. Returns True if a packet went out.

        Network errors (e.g. host unreachable) are reported once per burst and
        never interrupt the simulation.
        """
        if self.client is None:
            return False
        now = time.perf_counter()
        # 10% slack: frames arrive with jitter around the interval, and a
        # strict check would drop ~40% of sends when fps == max_hz.
        if now - self._last_send < self.min_interval * 0.9:
            return False
        self._last_send = now
        try:
            for address, value in values.items():
                self.client.send_message(address, value)
        except OSError as e:
            print(f"[osc] send failed: {e}")
            return False
        return True

    def send_frame(self, mod: dict, stats, feedback, loop_enabled: bool, agent_count: int) -> bool:
        """Convenience wrapper that packs the simulation's per-frame state."""
        return self.send({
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
