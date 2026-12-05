# GOAL_LOOP.md — Goal-based loop prompt for Claude Code

Paste the prompt below into Claude Code from the project root, or say:
"Read GOAL_LOOP.md and start the loop."

---

## The goal

Make a 2–3 minute audiovisual piece for @bnsh_av where a real public brain organoid
recording grows a Physarum field, and the field answers back through the existing
homeostatic loop. The piece shows open loop, then closed loop, so the viewer sees
what changes when the environment responds.

Everything stays in software. The closed loop acts on a replayed recording or a
model, never on living tissue.

## How to work: the loop

Work in iterations. Each iteration:

1. **Orient.** Read `PROGRESS.md` (create it on the first run), `CLAUDE.md` and the
   files you are about to touch. Pick the next unfinished milestone below.
2. **Plan.** Write 3–6 bullet steps for this iteration in `PROGRESS.md` under the
   milestone. Keep an iteration small enough to finish and verify in one sitting.
3. **Check system load** with `python tools/sysmon.py --check` (see Guardrails).
   Do not start a simulation run if it fails.
4. **Implement.** Smallest change that moves the milestone forward. Modular files
   over rewrites of the core, as `CLAUDE.md` says.
5. **Verify** against the milestone's "Done when" using a time-boxed headless run.
   Save evidence (frames, logs, short stats) to `out/` (gitignored).
6. **Record.** Update `PROGRESS.md`: what changed, what was verified, measured fps,
   peak GPU temp / VRAM / RAM from sysmon, open questions.
7. **Commit** on the branch `goal/organoid-piece` with a clear message.
8. **Decide.** If the milestone is done: STOP and report to Ben (see Checkpoints).
   If not: start the next iteration.

## Milestones

### M0 — Guardrail tooling (do this first)
- `tools/sysmon.py`: samples CPU %, RAM %, and for NVIDIA GPUs utilisation, VRAM and
  temperature via `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits`.
  Uses `psutil` (add to requirements.txt). On Mac or without `nvidia-smi`, skip GPU
  fields gracefully.
  - `--check`: one sample, exit code 1 if any limit is exceeded, print why.
  - `--watch --pid PID --log out/sysmon.csv`: sample every 2 s; if a hard limit is
    exceeded for 3 consecutive samples, terminate PID and exit 1.
- `neural_physarum.py`: add `--headless` (no window; Taichi GUI with `show_gui=False`),
  `--seconds N` (exit cleanly after N seconds of simulated run time), and
  `--record DIR` (save every k-th frame as PNG, `--record-every k`). Keep all
  existing controls and the single-command default run.
- `tools/run_timed.py` (or a short documented pattern): launches a headless run with
  sysmon watching its PID, and always cleans up both processes.
- **Done when:** a 20 s headless run at 500k agents completes, writes frames and
  `out/sysmon.csv`, and a deliberately low test limit makes sysmon kill the run.

### M1 — Real data
- Search for public, spike-sorted human brain organoid recordings (for example the
  Dryad/Zenodo MaxOne 2022 sets named in `CLAUDE.md`). For each candidate, log in
  `PROGRESS.md`: source URL, licence, file size, format, number of units, duration.
- **Ask Ben before downloading anything.** Do not download files over 2 GB.
- Load the chosen recording (fix and verify the .h5 loader or convert to CSV/NPZ
  with a small script in `tools/`). Data stays in `data/`, never committed.
- **Done when:** a 30 s headless run driven by real spikes saves frames, and the
  printed rate/burst/synchrony values differ visibly from the synthetic driver.

### M2 — Give neurons identity
- Stop collapsing everything into `rate`. Options, pick one and justify it in
  `PROGRESS.md`:
  - each channel owns a group of agents (or a region / colour), and its spikes boost
    that group's deposit, in the spirit of Simulacra Naturae's one-agent-per-neuron
    mapping;
  - `burst` and `synchrony` also drive agent parameters through `modulation.py`.
- Per-channel work runs in Taichi kernels; the CPU only uploads a per-frame
  spike-count array.
- Add playback time stretch (`--speed` below 1) so a short recording can fill the piece.
- **Done when:** in saved frames you can see a network burst spread across the field,
  and fps at 500k agents is no more than 20% below the M0 baseline.

### M3 — Sound
- Extend `osc_bridge.py` with spike-level messages (for example a batched
  `/spikes/counts` list per frame, plus `/spikes/burst_start` and `/spikes/burst_end`
  events) so sonic-bin or TouchDesigner can sonify them. Rate-limit as now.
- Document every address in the `osc_bridge.py` docstring.
- **Done when:** a test listener script in `tools/` receives and prints the messages
  during a 30 s run with no dropped-frame warnings.

### M4 — The piece
- Add a scripted run mode (`--score FILE` or a simple preset): N seconds open loop,
  then closed loop, with a fixed random seed so it is reproducible.
- Record frames for the whole piece at the final resolution. If `ffmpeg` is
  installed, assemble a preview MP4 in `out/` (H.264, `-preset veryfast`); if not,
  print the command for Ben.
- Write `MAPPINGS.md`: which data feature drives which visual and sound parameter,
  the dataset credit and licence, and a short plain statement that the loop is
  software only.
- **Done when:** Ben has a preview video and `MAPPINGS.md` to review.

### Parked (do not start)
Multi-species agents, echo state network / reservoir driver, physical outputs,
scaling beyond 2M agents, Unity or any other engine.

## Guardrails

### System load
- Run `tools/sysmon.py --check` before every simulation run.
- Every simulation run is headless, time-boxed with `--seconds` (max 120 s while
  developing) and watched by sysmon. Never leave a run going in the background
  after you have finished checking it.
- One simulation process at a time. Before starting, check for leftover Python
  processes you started and stop them.
- Hard limits (sysmon kills the run if one holds for 3 samples in a row):
  GPU temperature above 83 °C, VRAM above 90%, system RAM above 85%.
- Soft limits (finish the current run, then stop and report before the next one):
  GPU temperature above 78 °C, CPU above 90% for 30 s.
- Agent count: develop at 500k. Only go up to 2M for a final check, and only after
  a 500k run stays within the soft limits.
- If sysmon trips twice in one iteration, stop the loop and report.

### Scope and safety
- Stay on the current milestone. New ideas go in a `## Ideas` section of
  `PROGRESS.md`, not into code.
- No new heavy dependencies. Allowed: `psutil`, `h5py` (only if the chosen dataset
  needs it), `python-osc`. Anything else: ask first.
- Ask Ben before any download, any install outside `requirements.txt`, and any
  deletion of files you did not create in this loop.
- Git: work only on `goal/organoid-piece`. Small commits. No force-push, no
  rewriting history, no pushing to a remote unless Ben asks.
- Never commit `data/` or `out/`.
- Keep the default `python neural_physarum.py` working, with click food, Space,
  R, F and Esc, on both CUDA and Metal.

### Failure handling
- If the same check fails 3 times in a row, stop. Write what you tried and what you
  think is wrong in `PROGRESS.md`, then report.
- Do not loosen a "Done when" check to make it pass. If a check seems wrong, say so
  and ask.
- If a dataset's licence is unclear or forbids reuse in artwork, do not use it.

### Framing and honesty
- Do not describe the organoids as thinking, feeling, choosing or composing. The data
  drives parameters; say exactly that.
- Credit the dataset and its authors in `MAPPINGS.md` and in the final report.
- When you report, separate what you measured from what you expect or assume.

## Checkpoints with Ben

Stop and report at the end of every milestone, and whenever a guardrail says to.
Each report is short:

- **Done:** what now works, in one or two lines.
- **Evidence:** paths in `out/` (frames, logs), fps, peak GPU temp / VRAM / RAM.
- **Decisions needed:** at most 2, each with your recommendation.
- **Next:** the first step of the next milestone, so Ben can say "go".

Do not start the next milestone until Ben says to.
