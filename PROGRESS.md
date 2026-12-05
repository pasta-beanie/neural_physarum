# PROGRESS.md: organoid piece loop log

Goal and rules: see `GOAL_LOOP.md`. Branch: `goal/organoid-piece`.

## M0: Guardrail tooling

### Iteration 1 (2026-12-05) plan
- `tools/sysmon.py` with `--check` and `--watch --pid --log` (psutil + nvidia-smi;
  GPU fields skipped when nvidia-smi is missing). Hard limits kill the process tree
  after 3 consecutive samples; soft limits are logged and reported.
- `neural_physarum.py`: `--headless`, `--seconds N` (simulated run time),
  `--record DIR`, `--record-every k`. Default windowed run unchanged.
- `tools/run_timed.py`: pre-flight `--check`, refuse if a sim is already running,
  launch the headless sim + sysmon watcher, always clean up both.
- Verify: 20 s headless run at 500k writes frames + `out/sysmon.csv`; a deliberately
  low limit makes sysmon kill a run.

### Iteration 1 result: M0 done
**Changed**
- `tools/sysmon.py`: `--check` (exit 1 on any hard or soft limit) and
  `--watch --pid --log` (2 s samples; 3 consecutive hard breaches → kill the PID's
  whole process tree, exit 1; soft breach → exit 2). Writes `<log>.summary.json`
  with peaks. Kills the tree because on Windows a venv `python.exe` is a launcher
  whose child is the real interpreter. Limit flags for testing.
- `neural_physarum.py`: `--headless` (requires `--seconds`), `--seconds N` (unpaused
  run time), `--record DIR`, `--record-every K`, end-of-run summary line. Windowed
  default unchanged in code; see open questions.
  Deviation from GOAL_LOOP: headless creates no Taichi GUI at all rather than
  `show_gui=False`. Same result (no window), and it avoids a per-frame image copy
  that would skew the fps baseline. Frames render only when recorded.
- `tools/run_timed.py`: refuses if a sim is already running, runs `sysmon --check`,
  launches sim + watcher, caps wall time at N + 60 s, always kills both in `finally`.
  Enforces the 120 s dev cap (`--allow-long` for final renders).
- `psutil>=5.9` added to requirements.txt; `out/` gitignored.

**Verified (measured)**
| Run (500k agents, headless) | Result | fps | peak GPU / VRAM / temp | peak RAM / CPU |
|---|---|---|---|---|
| `out/m0_baseline` 20 s, record every 60 | exit 0, 100 PNGs, sysmon.csv (10 samples) | mean 298 | 39% / 1303 MB (10.6%) / 34 C | 37.8% / 11.6% |
| `out/m0_killtest` 60 s, `--max-ram-pct 5` | killed by sysmon after 3 samples at 6.3 s, run_timed exit 1, no leftover processes | n/a | 18% / 1308 MB / 34 C | 37.8% / 11.6% |
| `out/m0_fps_norecord` 20 s, no recording | exit 0 | **mean 1588 (range 1394–1866)** | 39% / 1268 MB (10.3%) / 35 C | 37.7% / 17.5% |

**fps baseline for M2:** 1588 fps headless, no recording (the 20% budget applies to
this number). Recording costs a lot: saving a 1024² PNG every 60 frames drops it to ~300.

**Open questions**
1. *Frame-time mismatch (needs a decision).* Agents move `MOVE_STEP` per frame, but
   the driver, closed loop and `--seconds` use wall-clock `dt`. Headless runs ~26×
   more steps per second than the 60 fps window (31,759 steps in "20 s"), so the
   trail collapses into saturated blobs (occupancy 0.03 vs ~0.3 windowed;
   `out/m0_baseline/frames/frame_006000.png`). Headless output does not show what
   the live piece looks like. Proposed fix: `--fixed-dt` (default 1/60 when headless
   or recording) so one step = one frame of the piece = 1/60 s for the driver.
2. *Windowed default not re-run.* The guardrails require every run to be headless,
   so the window path (controls Space/R/F/click/Esc) was checked by reading the
   code only. It needs a short manual check by Ben, or permission to open a window.
3. Display saturates: mean trail ≈ 13–24, tone map is `x*0.8` clamped at 1, so most
   trail renders pure white. Matters for M2/M4 visuals.

### Iteration 2 (2026-12-05): fixed time step (Ben approved, open question 1)
**Changed**
- `--fixed-dt SECONDS`: default 1/60 when `--headless` or `--record`, wall clock in
  the window (`--fixed-dt 0` forces wall clock). One step = one 60 fps video frame
  = 1/60 s for the driver and closed loop. The status line now prints every 2
  *simulated* seconds (unchanged in the window, where the two are equal).

**Verified (measured)**
- `out/m0_fixed_dt`: 20 s headless → exactly 1200 steps, 20 frames; final frame shows
  ring/cell structure instead of collapsed blobs.
- `out/m0_fixed_dt_status`: occupancy 0.97 → 0.75 → 0.62 → 0.54 at 2 s intervals,
  vs 1.00 → 0.86 → 0.62 → 0.50 in the earlier 60 fps windowed run. Headless runs
  now track the live piece.
- fps baseline unchanged (the cost per step is the same): **1588 fps** stands for M2.
- Note: runs shorter than ~2 s of wall time get few or no sysmon samples.

Open question 1 is resolved. Questions 2 (windowed check by Ben) and 3 (saturation)
remain.

## M1: Real data

### Iteration 1 (2026-12-05) plan
- Search for public, spike-sorted human brain organoid recordings (MaxOne/MaxWell
  HD-MEA first, then other MEA sets).
- For each candidate log: source URL, licence, file size, format, units, duration.
- Recommend one; ask Ben before downloading anything (nothing over 2 GB).

## Ideas
- Log-scale or percentile tone mapping so dense trail keeps structure (open question 3).
- Record frames asynchronously or as raw arrays to cut the recording fps cost.
