# Neural-Modulated Physarum
Starter pack for a *Simulacra Naturae*-inspired generative system.

Self-organizing Physarum agents whose behavior is modulated in real time by neural signals (synthetic now, public organoid data later). Built with Taichi for high-performance GPU execution on both NVIDIA (RTX 4070) and Apple Silicon.

## Quick Start

```bash
pip install -r requirements.txt
python neural_physarum.py
```

Controls inside the window:
- Click — add food attractant
- Space — pause/resume
- R — reset
- F — toggle closed-loop feedback
- Esc — quit

Options:
- `--osc` (with `--osc-host`, `--osc-port`, default 127.0.0.1:7000) — stream values to TouchDesigner; needs `pip install python-osc`. Address list and TD setup are in `osc_bridge.py`.
- `--driver organoid --data FILE [--speed N]` — replay recorded spike times (CSV/NPZ, MaxWell .h5 sketched) instead of the synthetic driver; falls back to synthetic if the file is missing. Try it without downloading anything:
  ```bash
  python -m drivers.organoid_driver --make-example data/example_spikes.csv
  python neural_physarum.py --driver organoid --data data/example_spikes.csv --speed 2
  ```
- `--open-loop` — start with feedback off
- `--gain G` — feedback strength (negative = runaway positive feedback)
- `--look piece` — log tone map, cool trail, warm glow where units fire (default `classic`)
- `--agents N`, `--seed S` — agent count (default 500,000) and random seed. Runs with the same seed are bit-identical.
- `--realtime` — pace headless runs to the wall clock (live OSC)
- `--headless --seconds N [--record DIR --record-every K] [--log-frames FILE.npz]` — unattended runs; normally started via `tools/run_timed.py`, which also watches GPU temperature, VRAM and RAM

## The organoid piece

Uses DANDI 001603 (CC-BY-4.0). See `MAPPINGS.md` for credit, mappings and measurements. Put the NWB file at `data/dandi_001603/sub-HO1_ses-20250924T002125.nwb` (`pip install h5py`), then:

```bash
python neural_physarum.py --score scores/organoid_piece.json        # watch it in the window
# render: 150 s, every 2nd step -> 4,500 PNGs, plus an activity log for the sound
python tools/run_timed.py --seconds 150 --allow-long --grace 300 --tag piece -- --score scores/organoid_piece.json --log-frames out/piece/activity.npz
python tools/sonify.py out/piece/activity.npz out/piece/activity.wav
cat out/piece/frames/*.png | ffmpeg -f image2pipe -framerate 30 -i - -i out/piece/activity.wav -vf scale=1080:1080 -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -shortest out/piece/piece.mp4
```

The score is 75 s with the closed loop off, then the same recording segment again with it on.

## Project Files

| File                  | Purpose                                      |
|-----------------------|----------------------------------------------|
| `CLAUDE.md`           | Instructions for Claude Code                 |
| `prompt.md`           | Ready-to-use prompts                         |
| `neural_physarum.py`  | Main simulation + synthetic driver           |
| `closed_loop.py`      | Trail density → driver homeostatic feedback  |
| `osc_bridge.py`       | Optional OSC sender for TouchDesigner        |
| `modulation.py`       | Neural features → agent parameters (shared)  |
| `drivers/`            | Synthetic and organoid spike-replay drivers  |
| `frame_writer.py`     | Fast threaded PNG writer for recordings      |
| `scores/`             | Scripted runs (seed, length, timed events)   |
| `MAPPINGS.md`         | Data → image/sound mappings, dataset credit  |
| `tools/`              | sysmon, run_timed, osc_listener, sonify      |
| `requirements.txt`    | Dependencies                                 |
| `README.md`           | This file                                    |

## Architecture (current)

- Taichi kernels handle agent movement, sensing, deposition, and trail diffusion/evaporation.
- `SyntheticNeuralDriver` produces a slowly oscillating baseline + occasional bursts.
- Neural rate is mapped to deposit strength, sensor distance, and turn angle.
- Designed so the driver can later be swapped for real public organoid spike data without touching the simulation kernels.

## Next Directions

- Verify the MaxWell .h5 loader against a real Dryad/Zenodo recording
- Multi-species agents (boids / stigmergic termites sharing the trail field)
- Richer modulation presets

See `CLAUDE.md` and `prompt.md` for detailed guidance when working with Claude Code.

## Hardware Notes

- RTX 4070: comfortably handles 1–2M agents.
- Mac: pass `--agents 250000` (or lower) if needed for interactive rates.
- `ti.init(arch=ti.gpu)` auto-selects CUDA or Metal.
