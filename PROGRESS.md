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

### Iteration 1: candidates (checked against each archive's own API metadata, nothing downloaded)

| # | Dataset | Licence | Format | Units / channels | Duration | Size |
|---|---|---|---|---|---|---|
| A | **DANDI 001603** "Preconfigured neuronal firing sequences in human brain organoids" (van der Molen et al. 2025, Nat. Neurosci.). HO1–4 are sourced from Sharf et al. 2022 (MaxOne HD-MEA), HO5–8 from Alam El Din et al. 2025. <https://dandiarchive.org/dandiset/001603> | CC-BY-4.0 | NWB (HDF5), curated spike-sorted `Units` | not in metadata; known after opening | not in metadata | `sub-HO1/sub-HO1_ses-20250924T002125.nwb` **24.0 MB** (Homo sapiens, 7 months, "Curated spikes"); HO4 22.5 MB; HO5 185.7 MB. Raw `_ecephys` files are 2.1–2.4 GB (over the 2 GB cap; not needed) |
| B | **Sharf et al. 2022** "Extracellular Recordings from Human Brain Organoids Using High-density CMOS Arrays", Dryad doi:10.25349/D9031Z, mirrored at <https://zenodo.org/records/6578989> | CC0 | `kilosort2.zip`: MATLAB files, cell array `units` with `spike_train` + sampling rate + unit locations (per README) | per paper, e.g. 131 units in one raster (secondhand, unverified) | unknown | `kilosort2.zip` **929.5 MB** (all MaxOne recordings). Raw `.raw.h5` files 1.7–2.2 GB, several over 2 GB |
| C | **FinalSpark forebrain organoids** "Spontaneous activity spike data and RNA-seq…" <https://zenodo.org/records/20286251> (v2, 2026) | CC-BY-4.0 (RNA-seq PDF is FinalSpark property) | threshold-detected spikes (6× RMS, manually verified), **not spike-sorted** | 8 electrodes per organoid | 600 s (1800 s for 58%) | `Indiv_organoids.zip` 7.6 MB; `population_results.zip` 208.4 MB |
| D | **Trujillo et al. 2019** (Muotri lab, Cell Stem Cell) <https://zenodo.org/records/4751759> | CC-BY-4.0 | `.mat` per date: LFP + multi-unit threshold spike times (12 wells × 64 channels, 12.5 kHz), **not spike-sorted** | 64 channels × 12 wells | unknown | 1.1–2.5 GB per file |
| – | DANDI 001336 shell-MEA neuromodulation (Johnson & Acha) | CC-BY-4.0 | NWB | 3 subjects | – | 34.5 GB total; stimulation study, less suited |

**Recommendation: A, `sub-HO1` (24 MB).** It is spike-sorted and curated, human, from the
MaxOne dataset named in CLAUDE.md, small, CC-BY-4.0, and has per-unit identity for M2.
It needs `h5py` (on GOAL_LOOP's allowed list "only if the chosen dataset needs it"):
NWB is HDF5, so the `Units` table can be read with h5py alone, without pynwb. Credit:
van der Molen et al. 2025 (DANDI 001603) and Sharf et al. 2022 (original recordings),
pending confirmation of which Sharf organoid HO1 is.
Fallback: B (CC0, original Kilosort2 output) if A's units look wrong. 929.5 MB, and
the `.mat` version is unknown: v7.3 opens with h5py, older versions need scipy (ask).
C and D are threshold-detected multi-unit activity, not spike-sorted.

**Waiting on Ben:** approval to download A/sub-HO1 (24 MB) and install h5py.

### Iteration 2 (2026-12-05): load the real recording (Ben approved download + h5py)
**Changed**
- Downloaded `data/dandi_001603/sub-HO1_ses-20250924T002125.nwb` (24,044,512 bytes;
  size and SHA-256 match DANDI's metadata). Installed h5py 3.16.0 (listed in
  requirements.txt as optional, like python-osc).
- `drivers/organoid_driver.py`: `.nwb` loader for the NWB `units` table using h5py
  only (flat `spike_times` + ragged `spike_times_index`). Each sorted unit becomes one
  "channel".
- Status line now also prints `burst` and `sync`.

**What the file is (read from the file itself)**
- Session "Curated spikes", identifier `HO1_sorted.mat`, experimenter Tal Sharf,
  UC Santa Barbara, related publication doi:10.1038/s41467-022-32115-4
  (Sharf et al. 2022, Nat. Commun.). Subject: human brain organoid, 7 months.
- Kilosort2, band-pass 300–6000 Hz; units removed for ISI violations > 0.3,
  firing rate < 0.05 Hz and/or SNR < 5.
- **131 units, 31,756 spikes, 179.2 s** (1 ms raster in the file: 180,000 bins,
  31,752 spikes; the 4-spike gap fits same-unit spikes sharing a 1 ms bin).
  Per-unit rate: median 0.52 Hz (0.006–8.1). Unit x/y positions included (M2).
- Driver features over the full recording: driver rate median 0.35, p95 and max at
  the 2.00 clip; burst > 0 in 19.1% of 50 ms bins; 77 burst onsets (mean interval
  2.3 s); synchrony median 0.008, p99 0.41, max 0.58.

**Verified (measured), 30 s headless, 500k agents, fixed dt, record every 60**
| | `out/m1_synthetic` | `out/m1_real_ho1` |
|---|---|---|
| rate (14 status lines) | 0.31–1.47, slow wave | 0.00–2.00, jumps between extremes |
| burst > 0 | 2 of 14 lines | 3 of 14 lines, all at the 2.00 ceiling |
| synchrony | always 0.00 | 0.00–0.22 |
| deposit | 0.77–2.57 | 0.30–3.38 |
| final frame | jagged star-shaped clusters, lit 41.1% | smooth separate rings, lit 35.4% |
| fps (with recording) | 327.5 mean | 341.1 mean |
| peak GPU / VRAM / temp, RAM | 11% / 1311 MB / 34 C, 38.0% | 10% / 1298 MB / 33 C, 38.0% |
Side by side: `out/m1_compare_synthetic_vs_real_30s.png`.

**M1 done.** Real spikes drive a 30 s headless run that saves frames, and the
printed rate/burst/synchrony values differ clearly from the synthetic driver.

**Open questions (for M2)**
4. *Saturation in the mapping.* With this recording the rate sits at the 2.0 clip in
   ≥5% of bins and burst hits its 2.0 cap at each event, so deposit reaches 3.38
   (above `DEPOSIT_RANGE` max 2.5). Bursts are flattened into on/off. The
   normalisation (median of non-zero bins → 0.5) and the clip need revisiting when
   burst and synchrony get their own mappings.
5. *Burst detector likely fragments events.* 77 onsets in 179 s (every 2.3 s). Some
   may be one network burst split into several. Not checked against the paper's
   burst statistics yet.
6. *Credit.* MAPPINGS.md should credit Sharf et al. 2022 (recording, Kilosort2
   curation) and van der Molen et al. 2025 / DANDI 001603 (NWB packaging,
   CC-BY-4.0). The DANDI 001603 citation lists more authors than I have read; copy it
   in full from the dandiset page.

## M2: Give neurons identity

### Iteration 1 (2026-12-05): Ben said to run all remaining milestones, then commit and push
**Plan**
- Check whether the burst detector fragments events (M1 open question 5).
- Pick per-unit identity vs burst/synchrony mapping, implement it in Taichi kernels.
- Soften the rate/burst saturation (M1 open question 4); add `--speed` < 1.
- Verify burst spread in frames and fps vs the M0 baseline.

**Burst detector check (measured on HO1)**: not fragmenting. Merging events < 0.5 s
apart changes 77 → 74; a synchrony detector (≥ 15% of units per 50 ms bin) finds 79.
HO1 has a network burst every ~2.4 s, median 600 ms long. In the strongest burst
104/131 units fire within 750 ms, recruited over ~250 ms (latency p10 66 ms,
median 277 ms), with a weak spatial gradient (corr(latency, chip y) = +0.23).

**Choice: each unit owns a group of agents** (in the spirit of Simulacra Naturae's
one-agent-per-neuron mapping). Rejected alternative: burst/synchrony as global
parameters. That changes the whole field at once, so a burst could never be
seen *spreading*; per-unit groups placed at each unit's array position can.

**Changed**
- `drivers/organoid_driver.py`: NWB loader also returns unit x/y positions; driver
  returns per-frame `unit_counts` (spikes per unit in the frame's playback window,
  exact across the loop seam) and `unit_drive_scale` (closed-loop gain); unit
  positions normalised into the grid keeping aspect. Rate: `2*tanh(0.35*log1p(x))`
  and burst: `2*tanh(0.25*x)` instead of hard clips (HO1: rate p95 1.56, max 1.68,
  0% of bins at 2.0, was ≥ 5%).
- `neural_physarum.py`:
  - agents dealt round-robin to units (131 groups of ~3,816), spawned around the
    unit's site; per-step tether chance 0.0015 (~11 s mean life) to respawn there.
  - GPU per-unit activity envelope (decay 0.90/step, ~160 ms) boosts the group's
    deposit `dep * (1 + 3 * tanh(act))` and paints a fast-decaying glow layer.
  - `--look piece`: log tone map (fixes open question 3 for the piece), cool trail,
    warm glow blended over it with a render-only halo. `--look classic` (default)
    is unchanged; without unit data the glow is always 0, so the default synthetic
    run renders exactly as before.
  - `--tether`, `--unit-gain`; `--speed` help documents < 1 as time stretch.
  - CPU per frame: one upload of unit counts, *only on frames with spikes* (32% at
    half speed); the kernel clears them after use.
  - Modulation values are now `step()` kernel arguments instead of three 0-D field
    writes (each was a separate ~70 µs launch on Windows/CUDA).
- Tried and reverted: one 2-element stats field read with `to_numpy()` (slower
  than two scalar reads), and accumulating into a 1-D field element (lost Taichi's
  reduction optimisation, GPU 84%, ~370 fps). Comments in the code say why.

**Verified (measured)**
- Driver: per-unit counts over a full loop + 10 s past the seam equal the file's
  spikes exactly, at speed 1.0 and 0.5.
- Burst spread: `out/m2_final` (16 s, speed 0.5, piece look, every 4th frame).
  Sheet `out/m2_burst_spread.png` (frames 700, 708, 712, 716 top; 720, 728, 740, 756
  bottom): the lower-left cluster lights first, then the right crescent and top
  rings, then the middle ring; the whole network is lit at 720–728 and cools by
  756. Glow-lit area 1.4% → 4.5% of the field in ~0.3 s.
- fps, 500k agents, 30 s, wall-clock dt, no recording (steady state, first line
  excluded), `out/m2_fps_*_final`:
  | run | mean fps (range) |
  |---|---|
  | M0 baseline, synthetic | 1588 (1394–1866) |
  | synthetic after M2 | 2159 (1975–2477) |
  | HO1 units, speed 0.5 | **1845** (1566–2223): +16% vs M0 baseline, −15% vs synthetic on the same code |
  Before the launch optimisations units measured 957 and 1249 (fails), so the pass
  depends on them.
- Peaks across M2 runs: GPU ≤ 41% (84% in the reverted 1-D atomic attempt), VRAM
  ≤ 1321 MB (10.8%), GPU temp ≤ 43 C, RAM ≤ 37.9%, CPU ≤ 25%. No sysmon trips.

**M2 done.**

**Notes / open questions**
- Two fps runs did not start, and I could not see why: my output filter hid
  run_timed's own lines. A pre-flight `sysmon --check` refusal is the likely cause
  (it would print "CHECK FAILED"); a repeat with the lines visible passed.
- PNG writing (`ti.tools.imwrite`) costs ~0.2 s per 1024² frame. M4 needs ~4,500+
  frames, so it needs a faster writer.
- The windowed default run is still unchecked by hand (M0 open question 2).

## M3: Sound

### Iteration 1 (2026-12-05)
**Plan**: spike-level OSC (`/spikes/counts`, burst start/end), every address documented,
a test listener in `tools/`, a 30 s run with no dropped-frame warnings.

**Changed**
- `osc_bridge.py`:
  - `/spikes/counts seq total c0..cN-1`: per-unit counts *accumulated* between
    rate-limited sends, so the rate limit never drops spikes; `seq` exposes lost
    messages.
  - `/spikes/burst_start id t sync` and `/spikes/burst_end id t duration`: sent
    immediately when the burst envelope crosses 0.05.
  - `close()` flushes pending spikes and prints what was sent. Docstring documents
    every address, the timing caveat and a TouchDesigner OSC In DAT setup.
- `tools/osc_listener.py`: prints first message per address, burst events,
  per-second rates; warns `DROPPED` on sequence gaps; checks totals; exit 1 on
  drops, malformed messages or nothing received.
- `neural_physarum.py --realtime`: paces headless runs to the wall clock and warns
  `[realtime] WARNING dropped frames` when more than 100 ms behind. The first try
  warned once (223 ms) because the clock included the first frame's JIT compile,
  before anything was sent; the clock now starts after the first frame.

**Verified (measured)**: `out/m3_osc/listener.log`, `out/m3_osc_sim/` (30 s, HO1, speed
0.5, `--osc --realtime`, 60 fps)
- Sim: no dropped-frame warnings; bridge sent 1,574 `/spikes/counts` messages
  carrying 2,558 of 2,558 spikes, 4 bursts, 0 send errors.
- Listener: all 15 addresses received; `/spikes/counts` seq 0–1573 with 0 dropped,
  0 malformed, 2,558 spikes, 131 units per message; 4 burst_start + 4 burst_end;
  wall-clock start→end gaps (~1.25 s) match the simulated burst durations.
- Peaks: GPU 14%, VRAM 1290 MB, 37 C, RAM 37.9%, CPU 7.8%.

**M3 done.**

**Notes**
- Continuous addresses arrive at ~52 sends/s, not 60: at exactly 60 fps some frames
  land inside the rate-limit window. Spike counts are unaffected (accumulated).
- Burst onsets report low synchrony (0.01–0.03) because they fire at the start of
  the rise, before units are recruited.

## M4: The piece

### Iteration 1 (2026-12-05)
Plan: `--score` JSON (seed, length, options, timed events), `--seed`/`--agents`
read before `ti.init`, a faster frame writer, full 150 s render, preview MP4,
MAPPINGS.md. Mid-iteration Ben asked to sonify the agent activity and put it in
the MP4: added `--log-frames` and `tools/sonify.py`.

**Changes**
- `scores/organoid_piece.json`: seed 7, 500k agents, 150 s, HO1 at speed 0.5, piece
  look, every 2nd step recorded (30 fps video). Events: t=0 loop open; t=75 s loop
  closed and seek the recording to 0, so both halves replay recording 0–37.5 s.
  Score args are argparse defaults; the command line wins.
- `--seed` and `--agents` are pre-parsed before `ti.init` (field sizes are fixed at
  import). `PARTICLE_N` now comes from `--agents` (default 500,000).
- **Determinism.** The first seeded test was *not* reproducible: frames diverged
  (3.5% of pixels differed by >8/255 after 10 s, growing). Cause: float atomic
  adds of deposits land in a varying order, and the trail amplifies the last-bit
  differences. Fixes:
  - Deposits and glow accumulate as fixed-point `i32` (1/1024), folded into the
    trail once per step. Integer adds are order-independent.
  - Trail stats are reduced per column, then serially, in a fixed order, so the
    closed loop sees identical values.
  - Result: two runs per test, frames **bit-identical**. That held for the open
    loop (`out/m4_seed_a`/`b`, 6 frames over 10 s) and for the closed loop plus
    seek (`out/m4_seed_c`/`d`, events at 4 s).
- `frame_writer.py`: stdlib zlib level 1 PNGs on 3 threads. 34 ms vs 192 ms for
  `ti.tools.imwrite`; round trip identical to the old writer's output.
- `tools/run_timed.py`: the "sim already running" check matched any process whose
  command line *mentioned* `neural_physarum.py`, including my own shells. It now
  matches only Python processes whose script argument is the sim. This is the most
  likely cause of the two M2 runs that never started.
- `--log-frames FILE.npz`: per-step unit drive (spikes × loop scale), density,
  occupancy, rate, burst, loop state.
- `tools/sonify.py`: one voice per unit/agent group (activity envelope recomputed
  exactly as in `step()`; pitch from array y, pentatonic; pan from x), plus a noise
  layer following density and occupancy. 48 kHz stereo WAV, numpy + stdlib.
- `MAPPINGS.md`, README updated.

**Verified (measured)**
- fps cost of determinism (30 s, wall-clock dt, no recording):
  | run | M2 | M4 |
  |---|---|---|
  | synthetic | 2159 | 2026 (−6%) |
  | HO1 units | 1845 | 1700 (−8%) |
  Both still above the M0 baseline (1588).
- Full render `out/m4_piece/` (`--allow-long`): 9,000 steps, 4,500 frames, wall
  117.5 s. Peaks: GPU 61%, VRAM 1294 MB (10.5%), 40 C, RAM 40.9%, CPU 27%. No trips.
- Preview: `out/m4_piece/organoid_piece_preview.mp4` (H.264, 1080×1080, 30 fps, 150 s,
  CRF 18, veryfast, 42.7 MB) and `organoid_piece_preview_sound.mp4` (+ AAC 192k).
  1080×1080 is my assumption for "final resolution" (sim is 1024², scaled up).
- The activity log run (`out/m4_piece_log`, no recording) printed status lines
  identical to the video render's, so the sound matches the picture step for step.
- Sync: audio loudness vs warm-pixel area per frame, r = 0.89. Without a delay the
  best lag was −2 frames (glow spreads as agents move), so sonify delays audio
  0.05 s; best lag is now 0 to −1 frame.
- Open vs closed half (same recording segment): density sd 16.8 → 12.1, max
  68.4 → 54.5; occupancy 0.306 → 0.341; drive reaching agents −21%; glow area
  1.35% → 1.60%; burst steps 18.4% in both. Table in MAPPINGS.md.
- 2M agents, 20 s, wall-clock dt (after the 500k render stayed within soft limits):
  1215 fps steady. Peaks: GPU 69%, VRAM 1332 MB (10.8%), 45 C, RAM 36.9%. No trips.

**M4 done** pending Ben's review of the preview and MAPPINGS.md.

**Open questions for Ben**
- The windowed default run (`python neural_physarum.py`, mouse/keys) and Metal have not
  been checked by hand in this loop. Every change kept the code paths, but this
  needs a person at the window and a Mac.
- Sound design choices (pentatonic, 110 Hz base, noise layer) are placeholders.
  Change them freely; the mapping of unit activity to voice is the fixed part.

## Ideas
- Log-scale or percentile tone mapping so dense trail keeps structure (open question 3).
- ~~Record frames asynchronously~~ (done in M4: frame_writer.py).
- Live sonification: run sonify's voice model inside a TouchDesigner/SuperCollider patch from `/spikes/counts`.
