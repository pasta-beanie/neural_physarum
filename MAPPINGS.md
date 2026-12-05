# MAPPINGS: from recorded spikes to image and sound

What this piece does with the data, written so each claim can be checked in the
code. "Measured" = taken from the recording or from a logged run. "Assumed" = a
design choice made here, not something the data says.

Source run: `python neural_physarum.py --score scores/organoid_piece.json`
(seed 7, 500,000 agents, 150 s; preview `out/m4_piece/organoid_piece_preview_sound.mp4`).

## Plain statement about the loop

The recording is fixed. Nothing in this software changes it, stimulates
anything, or sends anything back to tissue. The "closed loop" is software only:
the simulation measures its own trail density and, from that, scales how
strongly the *replayed* spikes reach the agents and shifts the baseline of the
mapped rate. The same recorded spikes play in both halves of the piece; only
that software gain differs.

The organoids are not thinking, choosing or composing anything here. Their
recorded electrical activity is used as a time series that sets simulation
parameters.

## 1. Data features (measured from the recording)

Computed in `drivers/organoid_driver.py` (`compute_features`, `OrganoidDriver`)
from the curated spike times of 131 units (31,756 spikes, 179.2 s).

| Feature | How it is computed | Where it goes |
|---|---|---|
| Population rate | spikes per 50 ms bin per unit, 250 ms smoothing, divided by its median, then `2·tanh(0.35·log1p(x))` → 0..2, ~0.5 at a typical moment | agent parameters (2) |
| Burst envelope | rate above median + 4·MAD, `2·tanh(0.25·excess/threshold)` → 0..2 | closed-loop gain, OSC |
| Synchrony | fraction of units that fire at least once in each 50 ms bin | OSC only |
| Per-unit spikes | each unit's spike count in each frame's playback window | agent groups (3), sound (5), OSC |
| Unit position | each unit's x/y on the recording array (µm), fitted into the frame with a 10% margin, aspect kept | where its agent group lives (3), pitch and pan (5) |

Playback: `speed 0.5` (one recorded second over two seconds of piece time). The
score plays recording 0–37.5 s twice (see 4).

The normalisations (median reference, log1p/tanh compression, 4·MAD
threshold) are **assumed**: chosen so quiet periods and bursts both stay
visible. The recording sets the timing and relative size of events.

## 2. Population rate → agent behaviour (whole field)

`modulation.py`, applied every step to all agents:

| Parameter | Mapping (rate r in 0..2) | Range |
|---|---|---|
| Deposit per step | `0.3 + r · 2.2 · 0.7` | 0.3 – 3.4 |
| Sensor distance (cells) | `2 + (1 − 0.4r) · 10 · 0.5` | 7 → 3 as rate rises |
| Turn angle | `0.05π + r · 0.3 · 0.35π` | 9° – 47° |

A higher rate means agents lay more trail, sense closer and turn harder, so the
network thickens and tightens. **Assumed**: the shape and ranges of these curves.

## 3. Per-unit spikes → agent groups and glow

`neural_physarum.py`, kernel `step()`:

- Each unit owns ~3,800 agents (500k / 131), dealt round-robin. They spawn
  near the unit's array position (Gaussian, σ = 3.5% of the frame) and
  respawn there with probability 0.0015 per step (~11 s mean). So the image
  keeps the array's layout while still forming connecting trails.
- Unit activity: `a ← 0.90·a + spikes × drive_scale` per step (~160 ms
  decay), shown as `tanh(a)`.
- The group's deposit is multiplied by `1 + 3·tanh(a)`: up to 4× while its unit fires.
- The same activity is added to a fast-decaying glow layer (0.80 per step)
  wherever the group's agents are. In the "piece" look it is blended in as warm
  orange over the cool blue-grey trail (log tone map, 150 = full brightness).

**Measured**: which units fire, when, and where on the array. **Assumed**:
round-robin group sizes, the tether, the gains and decays, and the colours.

## 4. The score (open loop, then closed loop)

`scores/organoid_piece.json`, seed 7:

| Time | Loop | Recording |
|---|---|---|
| 0–75 s | open: drive scale 1, no baseline shift | 0 → 37.5 s |
| 75–150 s | closed | jumps back to 0 and plays 0 → 37.5 s again |

Closed loop (`closed_loop.py`, gain 1.5): error = (fast density average −
20 s average) / 20 s average. Drive `= −1.5·error`. Then:
- drive scale = `exp(drive)`, clipped to 0.2–4. This multiplies the per-unit spikes in (3) and adds `(scale − 1)·0.5·burst` to the rate.
- baseline shift = `0.25·tanh(drive)`, added to the rate.

A denser trail turns the data's influence down, and a sparser one turns it up.

**Measured differences between the halves** (same recording segment, from
`out/m4_piece/activity.npz` and the frames):

| | open half | closed half |
|---|---|---|
| mean trail density | 23.9 | 22.4 |
| density swing (sd / max) | 16.8 / 68.4 | **12.1 / 54.5** (−28% sd) |
| occupancy (cells with trail > 1) | 0.306 | 0.341 |
| per-unit drive reaching agents (sum/s) | 86 | 68 (−21%) |
| glow area (warm pixels), mean / during bursts | 1.35% / 2.97% | 1.60% / 3.45% |
| steps inside a burst | 18.4% | 18.4% (same recording) |

So in the closed half the network swings less between flooded and sparse,
covers more of the frame, and bursts light a slightly larger area. The
recording's burst timing is unchanged.

The open-loop half and the closed-loop half are each reproducible bit for bit
with the same seed. Two runs gave identical frames (PROGRESS.md, M4).

## 5. Sound

### 5a. Preview soundtrack (`tools/sonify.py`, rendered offline from the run log)

One voice per unit, i.e. per agent group, plus a field layer:

| Sound | Driven by | Mapping |
|---|---|---|
| Voice level | the unit's activity `tanh(a)` from (3), recomputed exactly as the sim does | linear |
| Voice brightness | same activity | 2nd harmonic up to 25% |
| Voice pitch | unit's vertical array position | pentatonic over 3 octaves from 110 Hz (low = bottom of frame) |
| Voice pan | unit's horizontal array position | equal-power, left = left of frame |
| Field level | mean trail density / its median over the run | 0..4× → 0..1 |
| Field tone | occupancy | crossfade dark (180 Hz) → brighter (1.4 kHz) low-passed noise |

The closed loop is audible through the drive scale: same spikes, different levels.

**Assumed**: the scale, the base pitch, the timbres, the layer balance and the
master soft-clip. The mapping from units to voices is direct.

Sync: audio is delayed by 0.05 s. Without the delay, audio loudness
correlated best with the on-screen glow area at −2 video frames, because the glow
spreads as the agents move. With the delay, the best match is at 0 to −1 frames
(r = 0.89).

### 5b. Live sound via OSC (`osc_bridge.py`)

For TouchDesigner or another sound engine; full address list and setup are in
the `osc_bridge.py` docstring.

| Address | Data |
|---|---|
| `/neural/rate`, `/neural/deposit`, `/neural/sense_dist`, `/neural/move_angle` | (1), (2) |
| `/neural/burst`, `/neural/synchrony` | (1) |
| `/spikes/counts seq total c0..c130` | per-unit spikes, nothing dropped (accumulated between sends) |
| `/spikes/burst_start id t sync`, `/spikes/burst_end id t duration` | burst envelope crossing 0.05, sent immediately |
| `/stats/trail_density`, `/stats/occupancy`, `/stats/agent_count` | the agent field |
| `/loop/enabled`, `/loop/error`, `/loop/burst_scale` | (4) |

## Dataset credit

Recording: human brain organoid, sub-HO1, session 2025-09-24, curated Kilosort2
units with array positions (MaxOne high-density CMOS MEA).

- **DANDI 001603**, licence **CC-BY-4.0**:
  van der Molen, Tjitse; Spaeth, Alex; Chini, Mattia; Hernandez, Sebastian;
  Kaurala, Gregory; Schweiger, Hunter; Duncan, Cole; McKenna, Sawyer; Geng,
  Jinghui; Lim, Max; Bartram, Julian; Dendukuri, Aditya; Zhang, Zongren;
  Gonzalez-Ferrer, Jesus; Bhaskaran-Nair, Kiran; Morson, Aidan; Harder, Cole;
  Petzold, Linda; Alam El Din, Dowlette; Laird, Jason; Schenke, Maren; Smirnova,
  Lena; Colquitt, Bradley; Mostajo-Radji, Mohammed; Hansma, Paul; Teodorescu,
  Mircea; Hierlemann, Andreas; Hengen, Keith; Hanganu-Opatz, Ileana; Kosik,
  Kenneth; Sharf, Tal (2026). *Preconfigured neuronal firing sequences in human
  brain organoids* (Version draft) [Data set]. DANDI Archive.
  https://dandiarchive.org/dandiset/001603/draft
- Described in: van der Molen et al. (2025), *Nature Neuroscience*,
  doi:10.1038/s41593-025-02111-0.
- Original recording: Sharf, T. et al. (2022), *Functional neuronal circuitry
  and oscillatory dynamics in human brain organoids*, *Nature Communications*,
  doi:10.1038/s41467-022-32115-4. Recording by Tal Sharf, UC Santa Barbara.
  The original dataset is on Dryad, doi:10.25349/D9031Z (CC0).

Changes made: spike times and unit positions were read from the NWB file
unmodified. All features above are derived; the data file is not redistributed
with this project.
