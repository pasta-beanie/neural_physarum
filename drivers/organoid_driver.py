"""
Organoid / MEA spike-data driver (stub).

Replays a recorded spike train as a neural driver with the same interface as
SyntheticNeuralDriver: `update(dt) -> dict` and `set_feedback(...)`.

Supported inputs
----------------
  .csv / .txt   Spike times in seconds, one per row. Optional second column is
                the channel/electrode id. A header row is skipped automatically.
                    time_s,channel
                    0.01234,17
                    0.01301,4
  .npz          Arrays `spike_times` (seconds) and optional `channels`.
  .nwb          Spike-sorted units (NWB units table, read with h5py). Tested on
                DANDI 001603, e.g. sub-HO1 (Sharf et al. 2022, 131 units, 180 s).
  .h5           MaxWell MaxOne/MaxTwo HDF5 (`*.raw.h5`). Sketched below and
                needs `pip install h5py`. TODO: verify against a real file.

Public datasets to try (download yourself, then convert or load directly):
  - Dryad / Zenodo MaxOne high-density CMOS organoid recordings (2022).
    These are MaxWell .raw.h5 files containing detected spike times.
  - Other MEA organoid sets: export spike times (s) + channel to CSV.

Make a test file without any download:
    python -m drivers.organoid_driver --make-example data/example_spikes.csv
    python neural_physarum.py --driver organoid --data data/example_spikes.csv

Features (computed once at load, on fixed time bins)
----------------------------------------------------
  rate       Population firing rate per active channel, smoothed, normalised
             so the recording's median maps to 0.5 (the synthetic driver's
             resting level) and clipped to 0..2. Drives deposit/sense/turn
             through modulation.rate_to_params, same as the synthetic driver.
  burst      Network-burst envelope: how far the smoothed rate is above a
             robust threshold (median + k * MAD). 0 between bursts.
  synchrony  Fraction of active channels that fired in the bin (0..1).
             Classic organoid network bursts recruit most electrodes at once.

If no file is given, or loading fails, the driver prints why and falls back to
the synthetic driver so the simulation always runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from modulation import rate_to_params
from .synthetic_driver import SyntheticNeuralDriver


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@dataclass
class SpikeData:
    times: np.ndarray      # spike times in seconds, sorted, starting near 0
    channels: np.ndarray   # channel id per spike (all 0 if unknown)

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    @property
    def n_channels(self) -> int:
        return int(len(np.unique(self.channels))) if len(self.channels) else 0


def load_spikes(path: str) -> SpikeData:
    """Load spike times from CSV/TXT, NPZ or MaxWell HDF5."""
    lower = path.lower()
    if lower.endswith((".csv", ".txt")):
        times, channels = _load_csv(path)
    elif lower.endswith(".npz"):
        with np.load(path) as z:
            times = np.asarray(z["spike_times"], dtype=np.float64)
            channels = np.asarray(z["channels"]) if "channels" in z else np.zeros(len(times), int)
    elif lower.endswith(".nwb"):
        times, channels = _load_nwb_units(path)
    elif lower.endswith((".h5", ".hdf5")):
        times, channels = _load_maxwell_h5(path)
    else:
        raise ValueError(f"Unsupported spike file type: {path}")

    if len(times) == 0:
        raise ValueError(f"No spikes found in {path}")

    order = np.argsort(times, kind="stable")
    times = times[order] - times[order][0]  # start the replay at the first spike
    channels = channels[order].astype(np.int64)
    return SpikeData(times, channels)


def _load_csv(path: str):
    # Skip a header row if the first field is not a number.
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip().split(",")[0].strip()
    try:
        float(first)
        skip = 0
    except ValueError:
        skip = 1
    data = np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2)
    times = data[:, 0].astype(np.float64)
    channels = data[:, 1].astype(np.int64) if data.shape[1] > 1 else np.zeros(len(times), np.int64)
    return times, channels


def _load_nwb_units(path: str):
    """Spike-sorted units from an NWB file's `units` table, read with h5py only.

    NWB stores spike times as one flat array plus a ragged index: unit i owns
    spike_times[index[i-1]:index[i]]. Each unit becomes one "channel", so the
    driver's synchrony and (later) per-unit identity work on sorted neurons
    rather than electrodes. No pynwb needed. Verified on DANDI 001603
    (curated Kilosort2 units from Sharf et al. 2022).
    """
    try:
        import h5py
    except ImportError as e:
        raise ImportError("Reading NWB files needs h5py: pip install h5py") from e
    with h5py.File(path, "r") as f:
        if "units/spike_times" not in f:
            raise ValueError("NWB file has no units/spike_times table")
        flat = f["units/spike_times"][()].astype(np.float64)
        ends = f["units/spike_times_index"][()].astype(np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    channels = np.repeat(np.arange(len(ends)), ends - starts)
    return flat, channels


def _load_maxwell_h5(path: str):
    """Sketch of a MaxWell (MaxOne/MaxTwo) spike loader.

    TODO: verify the dataset paths against your file first:
        python -c "import h5py; h5py.File('rec.raw.h5').visit(print)"
    MaxWell stores *detected* spikes (thresholded on-chip), not raw-sorted
    units, which is exactly what a population-rate driver needs.
    """
    try:
        import h5py  # optional; only needed for .h5 recordings
    except ImportError as e:
        raise ImportError("Reading MaxWell .h5 files needs h5py: pip install h5py") from e

    fs = 20_000.0  # MaxOne default sampling rate (Hz). TODO: read from file settings.
    with h5py.File(path, "r") as f:
        if "proc0/spikeTimes" in f:
            # Legacy MaxOne format: structured array (frameno, channel, amplitude)
            st = f["proc0/spikeTimes"][()]
        elif "recordings/rec0000/well000/spikes" in f:
            # Newer MaxLab format (one group per recording and well).
            # TODO: choose rec/well, and read sampling rate from .../settings.
            st = f["recordings/rec0000/well000/spikes"][()]
        else:
            raise ValueError("No spike table found; inspect the file with h5py .visit(print)")
    frames = st["frameno"].astype(np.int64)
    channels = st["channel"].astype(np.int64)
    times = (frames - frames.min()) / fs
    return times, channels


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Centered moving average over n bins (n<=1 returns x unchanged)."""
    if n <= 1:
        return x
    kernel = np.ones(n) / n
    return np.convolve(x, kernel, mode="same")


def compute_features(spikes: SpikeData, bin_s: float = 0.05, smooth_s: float = 0.25,
                     burst_k: float = 4.0) -> dict:
    """Bin the spike train and compute per-bin rate, burst and synchrony."""
    n_bins = max(1, int(np.ceil((spikes.duration + 1e-9) / bin_s)))
    bin_idx = np.minimum((spikes.times / bin_s).astype(np.int64), n_bins - 1)

    counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
    n_active = max(spikes.n_channels, 1)

    # Population rate in Hz per active channel, lightly smoothed
    rate_hz = _smooth(counts / bin_s / n_active, int(round(smooth_s / bin_s)))

    # Normalise so a typical moment sits at the synthetic driver's resting 0.5
    ref = np.median(rate_hz[rate_hz > 0]) if np.any(rate_hz > 0) else 1.0
    rate = np.clip(0.5 * rate_hz / ref, 0.0, 2.0)

    # Robust burst threshold: median + k * MAD (insensitive to the bursts themselves)
    med = np.median(rate_hz)
    mad = np.median(np.abs(rate_hz - med)) * 1.4826 + 1e-9
    thresh = med + burst_k * mad
    burst = np.clip((rate_hz - thresh) / max(thresh, 1e-9), 0.0, 2.0)

    # Synchrony: distinct channels firing in each bin / active channels
    _, ch_idx = np.unique(spikes.channels, return_inverse=True)
    pairs = np.unique(bin_idx * n_active + ch_idx)
    synchrony = np.bincount(pairs // n_active, minlength=n_bins) / n_active

    return {
        "bin_s": bin_s,
        "rate": rate.astype(np.float32),
        "burst": burst.astype(np.float32),
        "synchrony": synchrony.astype(np.float32),
        "rate_hz": rate_hz.astype(np.float32),
        "burst_threshold_hz": float(thresh),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
class OrganoidDriver:
    """Replays recorded spike features in a loop; synthetic fallback if no data.

    Args:
        path: spike file (.csv/.txt/.npz/.h5). None or missing -> synthetic.
        speed: playback speed (1.0 = real time). Organoid dynamics are slow
            (bursts every few to tens of seconds), so 1-4x often looks best.
        bin_s, smooth_s, burst_k: feature extraction settings, see compute_features.
    """

    def __init__(self, path: str | None = None, speed: float = 1.0,
                 bin_s: float = 0.05, smooth_s: float = 0.25, burst_k: float = 4.0):
        self.speed = speed
        self.t = 0.0
        self.baseline_offset = 0.0
        self.burst_gain = 1.0
        self.fallback: SyntheticNeuralDriver | None = None
        self.source = "synthetic"

        if not path:
            print("[organoid] No data file given; using synthetic driver.")
            self.fallback = SyntheticNeuralDriver()
            return
        if not os.path.exists(path):
            print(f"[organoid] {path} not found; using synthetic driver.")
            self.fallback = SyntheticNeuralDriver()
            return
        try:
            spikes = load_spikes(path)
            self.features = compute_features(spikes, bin_s, smooth_s, burst_k)
        except Exception as e:  # keep the sim running on any bad file
            print(f"[organoid] Could not load {path}: {e}; using synthetic driver.")
            self.fallback = SyntheticNeuralDriver()
            return

        self.source = os.path.basename(path)
        self.n_bins = len(self.features["rate"])
        self.loop_s = self.n_bins * self.features["bin_s"]
        print(f"[organoid] {self.source}: {len(spikes.times):,} spikes, "
              f"{spikes.n_channels} channels, {spikes.duration:.1f}s "
              f"(looping, speed x{speed})")

    def set_feedback(self, burst_prob_scale: float = 1.0, baseline_offset: float = 0.0):
        """Closed-loop hook.

        A recording cannot be made to burst more often, so for real data the
        feedback scales how strongly recorded bursts reach the agents and
        shifts the baseline. (A live closed-loop rig would turn this into
        stimulation instead.)
        """
        if self.fallback is not None:
            self.fallback.set_feedback(burst_prob_scale, baseline_offset)
            return
        self.burst_gain = burst_prob_scale
        self.baseline_offset = baseline_offset

    def _sample(self, key: str) -> float:
        """Linear interpolation of a feature at the current playback time."""
        x = (self.t / self.features["bin_s"]) % self.n_bins
        i0 = int(x)
        i1 = (i0 + 1) % self.n_bins
        frac = x - i0
        arr = self.features[key]
        return float(arr[i0] * (1 - frac) + arr[i1] * frac)

    def update(self, dt: float) -> dict:
        if self.fallback is not None:
            out = self.fallback.update(dt)
            out.setdefault("synchrony", 0.0)
            out["source"] = self.source
            return out

        self.t = (self.t + dt * self.speed) % self.loop_s
        rate = self._sample("rate")
        burst = self._sample("burst")
        synchrony = self._sample("synchrony")

        # Feedback: shift baseline, amplify/attenuate the burst component only.
        rate += self.baseline_offset + (self.burst_gain - 1.0) * 0.5 * burst
        rate = float(np.clip(rate, 0.0, 2.0))

        return {
            "rate": rate,
            **rate_to_params(rate),
            "burst": burst,
            "synchrony": synchrony,
            "source": self.source,
            "playback_s": self.t,
        }


# ---------------------------------------------------------------------------
# Example data + CLI
# ---------------------------------------------------------------------------
def make_example_spikes(path: str, duration: float = 120.0, n_channels: int = 64,
                        seed: int = 0) -> None:
    """Write a fake organoid-like spike CSV: sparse background + network bursts.

    Background: each channel fires as a ~1 Hz Poisson process.
    Network bursts every 4-15 s recruit 50-90% of channels at ~25 Hz for
    0.2-1 s, which is the signature pattern of cortical organoid recordings.
    """
    rng = np.random.default_rng(seed)
    times, chans = [], []

    for ch in range(n_channels):
        n = rng.poisson(1.0 * duration)
        times.append(rng.uniform(0, duration, n))
        chans.append(np.full(n, ch))

    t = rng.uniform(1, 4)
    while t < duration:
        length = rng.uniform(0.2, 1.0)
        recruited = rng.choice(n_channels, int(n_channels * rng.uniform(0.5, 0.9)), replace=False)
        for ch in recruited:
            n = rng.poisson(25.0 * length)
            times.append(t + rng.uniform(0, length, n))
            chans.append(np.full(n, ch))
        t += rng.uniform(4, 15)

    times = np.concatenate(times)
    chans = np.concatenate(chans)
    keep = times < duration
    order = np.argsort(times[keep])
    out = np.column_stack([times[keep][order], chans[keep][order]])

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savetxt(path, out, delimiter=",", fmt=["%.5f", "%d"], header="time_s,channel", comments="")
    print(f"Wrote {len(out):,} spikes ({n_channels} channels, {duration:.0f}s) to {path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Organoid driver utilities")
    ap.add_argument("data", nargs="?", help="spike file to summarise")
    ap.add_argument("--make-example", metavar="CSV", help="write a synthetic spike CSV")
    args = ap.parse_args()

    if args.make_example:
        make_example_spikes(args.make_example)
    if args.data:
        s = load_spikes(args.data)
        f = compute_features(s)
        print(f"{len(s.times):,} spikes | {s.n_channels} channels | {s.duration:.1f}s")
        print(f"median rate {np.median(f['rate_hz']):.2f} Hz/ch | "
              f"burst threshold {f['burst_threshold_hz']:.2f} Hz/ch | "
              f"in-burst {np.mean(f['burst'] > 0) * 100:.1f}% of time | "
              f"peak synchrony {f['synchrony'].max():.2f}")
    if not (args.make_example or args.data):
        ap.print_help()
