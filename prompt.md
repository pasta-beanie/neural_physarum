# prompt.md — Example Prompts for Claude Code

Use these (or variations) when working on the project.

---

## Initial Orientation
Read CLAUDE.md and neural_physarum.py. Summarize the current architecture, how the synthetic neural driver modulates the Physarum agents, and the three highest-value next improvements you would make.

## Add Closed-Loop Feedback
Add a simple closed-loop mechanism: compute a running measure of trail density (or mean trail value) from the grid and use it to bias the SyntheticNeuralDriver (e.g., high density reduces burst probability or baseline rate). Keep the change modular and well-commented. Preserve real-time performance.

## OSC Bridge for TouchDesigner
Create an optional OSC sender (using python-osc) that broadcasts:
- /neural/rate
- /neural/deposit
- /stats/trail_density
- /stats/agent_count

Make it easy to enable/disable. Also sketch the corresponding TouchDesigner OSC In setup in a short comment or markdown note.

## Real Data Loader Stub
Create a `drivers/organoid_driver.py` stub that:
- Has the same interface as SyntheticNeuralDriver (`update(dt) -> dict`)
- Contains clear TODOs and comments showing how to load spike times from a public dataset (e.g. Dryad MaxOne or a simple CSV of spike times)
- Falls back to synthetic behavior if no data file is present

## Performance & Scaling
Profile or estimate the current bottlenecks. Suggest and implement one concrete improvement that allows comfortably running 1M+ agents on an RTX 4070 while remaining usable on a Mac. Update the config section accordingly.

## Multi-Species Extension
Add a lightweight second agent type (simple boids or termite-like stigmergic agents) that can read the Physarum trail field as an attractant or pheromone. Keep them in the same Taichi program so they share the GPU context.

## Modulation Experimentation
Make the mapping from neural rate → (deposit, sense_dist, move_angle) more flexible. Add a small set of named presets (e.g. “calm”, “burst-sensitive”, “exploratory”) that can be switched at runtime.

---

When responding, always:
- Respect the constraints in CLAUDE.md
- Prefer modular additions over rewriting the core
- Include brief comments explaining neuroscience or generative intent where relevant
- Keep the prototype runnable with a single command
