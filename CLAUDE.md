# CLAUDE.md — Neural-Modulated Physarum (Simulacra Naturae Inspired)

## Project Overview
This is a real-time generative system inspired by *Simulacra Naturae*. It uses self-organizing Physarum (slime-mold) agents whose behavior is modulated by neural signals (synthetic drivers now, public organoid/MEA data later).

Core goals:
- High-performance GPU simulation with Taichi (CUDA on RTX 4070, Metal on Mac).
- Real-time visual output.
- Support for closed-loop ideas (software only).
- Easy integration path with TouchDesigner via OSC.
- Clean architecture so synthetic drivers can be swapped for real public datasets.

## Architecture
- `neural_physarum.py` — Main simulation (agents + trail field + synthetic neural driver).
- Future modules (you may create these):
  - `drivers/` — Neural drivers (synthetic, organoid spike loader, EEG, etc.).
  - `modulation.py` — Mapping functions from neural features → agent parameters.
  - `osc_bridge.py` — OSC sender/receiver for TouchDesigner.
  - `closed_loop.py` — Feedback from trail statistics back into the driver.

## Hardware & Environment
- Primary: RTX 4070 (CUDA) + Mac (Metal).
- Taichi automatically selects the best backend with `ti.init(arch=ti.gpu)`.
- Target: 500k–2M agents at interactive frame rates.
- No physical hardware outputs for now.

## Data Strategy
1. Start with the included `SyntheticNeuralDriver` (oscillations + bursts).
2. Later load public organoid datasets:
   - Dryad/Zenodo MaxOne high-density CMOS recordings (2022).
   - Other MEA organoid sets.
   - Compute windowed population rate, bursting index, or simple synchrony.
3. Keep the driver interface identical so the simulation code does not change.

## Coding Guidelines
- Prefer Taichi kernels for anything that runs per-agent or per-grid-cell.
- Keep the CPU side thin (parameter updates, OSC, file I/O).
- Use clear, commented code. Favor readability over micro-optimizations unless frame rate demands it.
- Preserve the ability to run on both CUDA and Metal.
- When adding features, maintain the existing controls (click food, space pause, R reset).

## TouchDesigner Integration
- Send key values via OSC (`/neural/rate`, `/neural/deposit`, trail statistics, etc.).
- Receive optional control messages from TouchDesigner (parameter overrides, food placement, pause).
- The simulation can also dump frames or share the trail texture if needed, but OSC is the preferred lightweight link.

## Closed-Loop Ideas to Explore
- Compute trail density / edge density / occupancy and feed it back to bias burst probability or baseline rate.
- Let user interaction in TouchDesigner influence the synthetic driver.
- Multi-species later: add boids that are attracted to the Physarum trail field.

## Current Status
- Working Taichi Physarum + synthetic driver prototype exists.
- Ready for iteration on modulation curves, closed-loop feedback, OSC, and real-data loaders.

## What to Avoid
- Do not introduce heavy dependencies unless justified.
- Do not break the single-file runnable prototype without providing a clear migration path.
- Keep the project pure Python/Taichi + optional TouchDesigner; no Unity or other engines unless explicitly requested.

When making changes, prefer incremental, well-commented commits to the core simulation and new modular files for extensions.
