"""
Sonify a run's agent activity (numpy + stdlib only).

  python neural_physarum.py ... --log-frames out/run/activity.npz
  python tools/sonify.py out/run/activity.npz out/run/activity.wav [--video-step 2]

Input is the per-step log written by --log-frames. Two layers:

Unit layer (one voice per recorded unit = per agent group)
    The envelope is recomputed exactly as the sim does it for that unit's agents:
        a[k] = a[k-1] * UNIT_ACT_DECAY + drive[k],   activity = tanh(a)
    where drive = the unit's spikes this step x the closed-loop drive scale. The
    same activity boosts the group's deposit and lights its glow, so what you
    hear is what lights up on screen.
      pitch  <- unit's vertical position on the recording array (low at the
                bottom), quantised to a pentatonic scale over 3 octaves from 110 Hz
                (aesthetic choice, not from the data)
      pan    <- unit's horizontal position (left/right as on screen)
      level  <- activity; a little 2nd harmonic is added as activity rises
Field layer (the whole trail the agents have laid down)
      level  <- mean trail density relative to its median over the run
      tone   <- occupancy: crossfade from dark to brighter filtered noise

Timing: one simulated second = one second of audio (fixed dt 1/60). The preview
video shows every `--video-step`-th step, and frame j shows the state after step
(j+1)*video_step, so audio is shifted by that one-frame offset to stay in sync. On top of that,
--delay (default 0.05 s) delays the audio slightly: the lit (glow) area on
screen peaks ~2 video frames after a unit's activity does, because the glow
spreads as the group's agents move (measured by correlating audio loudness with
warm-pixel area: best lag -2 frames without delay, M4 in PROGRESS.md).

Output: 48 kHz 16-bit stereo WAV, soft-clipped (tanh) and peak-normalised to -1 dBFS.
"""

from __future__ import annotations

import argparse
import wave

import numpy as np

SR = 48_000
BASE_HZ = 110.0
PENTATONIC = np.array([0, 2, 4, 7, 9])  # semitones within an octave
OCTAVES = 3


def unit_activity(drive: np.ndarray, decay: float) -> np.ndarray:
    """(steps, units) drive -> tanh activity envelope, as in the sim's step()."""
    a = np.zeros(drive.shape[1], dtype=np.float64)
    out = np.empty(drive.shape, dtype=np.float32)
    for k in range(drive.shape[0]):
        a = a * decay + drive[k]
        out[k] = np.tanh(a)
    return out


def unit_freqs(pos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vertical array position -> pentatonic pitch, with a few cents of detune
    per unit so units sharing a degree beat gently instead of summing flat."""
    n_deg = len(PENTATONIC) * OCTAVES
    deg = np.clip((pos[:, 1] * n_deg).astype(int), 0, n_deg - 1)
    semis = PENTATONIC[deg % len(PENTATONIC)] + 12 * (deg // len(PENTATONIC))
    cents = rng.uniform(-6, 6, size=len(pos))
    return BASE_HZ * 2.0 ** ((semis + cents / 100.0) / 12.0)


def lowpassed_noise(n: int, cutoff_hz: float, rng: np.random.Generator) -> np.ndarray:
    """White noise with a smooth spectral low-pass (FFT), unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec *= 1.0 / (1.0 + (f / cutoff_hz) ** 4)
    x = np.fft.irfft(spec, n)
    return (x / (x.std() + 1e-12)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="activity .npz from --log-frames")
    ap.add_argument("wav", help="output WAV")
    ap.add_argument("--video-step", type=int, default=2,
                    help="sim steps per video frame (the score records every 2nd step)")
    ap.add_argument("--delay", type=float, default=0.05,
                    help="extra audio delay in seconds to match the visible glow (see above)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--field-level", type=float, default=0.18, help="field layer level vs units")
    args = ap.parse_args()

    d = np.load(args.log)
    dt = float(d["dt"])
    drive = d["unit_drive"]                           # (steps, units)
    steps, n_units = drive.shape
    pos = d["unit_pos"]
    if len(pos) != n_units:                           # no positions: spread units evenly
        pos = np.stack([np.linspace(0.1, 0.9, n_units), np.linspace(0.1, 0.9, n_units)], 1)
    rng = np.random.default_rng(args.seed)

    act = unit_activity(drive, float(d["unit_act_decay"]))
    freqs = unit_freqs(pos, rng)
    pan = np.clip(pos[:, 0], 0.0, 1.0)
    gain_l = np.cos(pan * np.pi / 2).astype(np.float32)   # equal-power pan
    gain_r = np.sin(pan * np.pi / 2).astype(np.float32)
    phase0 = rng.uniform(0, 2 * np.pi, n_units)

    # Step k's state is on screen from audio time (k+1)*dt - video_step*dt
    step_t = (np.arange(steps) + 1) * dt - args.video_step * dt + args.delay
    n = int(round(steps * dt * SR))
    t_all = np.arange(n) / SR

    # Field layer controls, per step
    dens = d["density"].astype(np.float64)
    dens_level = np.clip(dens / (np.median(dens) + 1e-9), 0, 4) / 4      # 0..1
    occ = d["occupancy"].astype(np.float64)
    occ_mix = np.clip((occ - occ.min()) / (np.ptp(occ) + 1e-9), 0, 1)
    dark = lowpassed_noise(n, 180.0, rng)
    bright = lowpassed_noise(n, 1400.0, rng)

    out = np.zeros((n, 2), dtype=np.float32)
    unit_scale = 1.0 / np.sqrt(n_units)
    chunk = SR  # one second at a time keeps memory small
    for s in range(0, n, chunk):
        t = t_all[s:s + chunk]
        # Envelopes at audio rate (linear between steps)
        env = np.empty((len(t), n_units), dtype=np.float32)
        for u in range(n_units):
            env[:, u] = np.interp(t, step_t, act[:, u])
        ph = (2 * np.pi * t[:, None] * freqs[None, :] + phase0[None, :])
        voice = np.sin(ph) + 0.25 * env * np.sin(2 * ph)          # brighter when strong
        v = (voice * env).astype(np.float32) * unit_scale
        out[s:s + chunk, 0] = v @ gain_l
        out[s:s + chunk, 1] = v @ gain_r
        # Field layer (mono, centred)
        lvl = np.interp(t, step_t, dens_level).astype(np.float32)
        mix = np.interp(t, step_t, occ_mix).astype(np.float32)
        field = ((1 - mix) * dark[s:s + chunk] + mix * bright[s:s + chunk]) * lvl * args.field_level
        out[s:s + chunk] += field[:, None] * np.float32(np.sqrt(0.5))

    # Soft clip, fade in/out 20 ms, normalise to -1 dBFS
    out = np.tanh(out * 1.5)
    fade = int(0.02 * SR)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    out *= 10 ** (-1 / 20) / (np.abs(out).max() + 1e-9)

    with wave.open(args.wav, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((out * 32767).astype("<i2").tobytes())

    loud = np.sqrt((out ** 2).mean(1))
    sec = loud[: n // SR * SR].reshape(-1, SR).mean(1)
    print(f"[sonify] {steps} steps, {n_units} unit voices -> {args.wav} "
          f"({n / SR:.1f} s, {SR} Hz stereo)")
    print(f"[sonify] RMS per second: min {sec.min():.3f}, median {np.median(sec):.3f}, max {sec.max():.3f}")


if __name__ == "__main__":
    main()
