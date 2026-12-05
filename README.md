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
| `requirements.txt`    | Dependencies                                 |
| `README.md`           | This file                                    |

## Architecture (current)

- Taichi kernels handle agent movement, sensing, deposition, and trail diffusion/evaporation.
- `SyntheticNeuralDriver` produces a slowly oscillating baseline + occasional bursts.
- Neural rate is mapped to deposit strength, sensor distance, and turn angle.
- Designed so the driver can later be swapped for real public organoid spike data without touching the simulation kernels.

## Next Directions

- Closed-loop feedback (trail statistics → driver)
- OSC bridge to TouchDesigner
- Verify the MaxWell .h5 loader against a real Dryad/Zenodo recording
- Multi-species agents (boids / stigmergic termites sharing the trail field)
- Richer modulation presets

See `CLAUDE.md` and `prompt.md` for detailed guidance when working with Claude Code.

## Hardware Notes

- RTX 4070: comfortably handles 1–2M agents.
- Mac: reduce `PARTICLE_N` if needed for interactive rates.
- `ti.init(arch=ti.gpu)` auto-selects CUDA or Metal.
