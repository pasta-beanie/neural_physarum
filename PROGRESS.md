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

## Ideas
- Log-scale or percentile tone mapping so dense trail keeps structure (open question 3).
- Record frames asynchronously or as raw arrays to cut the recording fps cost.
