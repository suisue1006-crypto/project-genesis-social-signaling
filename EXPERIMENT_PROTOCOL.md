# Phase 5 Formal Experiment Protocol — `phase5_v1_locked`

**Locked BEFORE running any formal seed (`6101–6110`).**

## Config Integrity Hashes (`configs/experiment.json`)
- **file bytes SHA-256:** `924e14bbdcf1b3e39069125c0745be4c545dfedbf869120e28899e147f4aa479`
- **normalized JSON SHA-256:** `1903c25972a290522aea1c9398b7b85a25c8891b57c6a3c8d13b902382330a44`
- **Claim scope:** `open_external_current_atp_proxy_social_signaling_phase5`

## Disjoint Seed Sets
- Pilot A (collinear shortcut diagnosed): `[5101, 5102, 5103]`
- Pilot B (diagonal off-axis validated): `[5201, 5202, 5203]`
- **Formal locked (`n = 10`):** `[6101, 6102, 6103, 6104, 6105, 6106, 6107, 6108, 6109, 6110]`

## Architecture & Metabolic Coupling
Each virtual creature (Agent A and Agent B) **directly couples a photosynthetic cell to 11 conductance-based spiking neurons** (`social/energy_neuron.py`, byte-identical to Phase 4.1 RC1, SHA-256 `97a3b4e679bfb083baed56300082c7cca4ac9b905ed0adabb6fe89ca15a149a8`):
- Photosynthetic cell (`CO₂ + light → sugar reserve`, `×2.5` synergy multiplier when `dist(A,B) <= 3.0`) → metabolic sugar transfer → `O₂` respiration → ATP powering every Na/K pump cycle, eye/ear transduction, synaptic spike release, motor step, and vocal call.
- 11 neurons / 28 synapses (`14` mirror-symmetric gene pairs): inputs `0/1` (`eye_L/R`), `2/3` (`ear_L/R`), hidden `4–7`, outputs `8/9` (`motor_L/R`), `10` (`vocal`).
- Signed weights allowed only on `ear → vocal` and `hidden → vocal` (`[-600, 950] pA`); all other synapses excitatory (`[0, 950] pA`).

## Zero-Leakage & Pure Endogenous Evolution
- **Zero coordinate leakage:** Eyes and ears sample only local intensity at body-local left/right offsets. No `sun_position`, peer position, or global map enters sensing, steering, or vocal decoding.
- **Strictly endogenous fitness:** `0.5 * (pair_net_energy_proxy_AJ / 1e6) + 0.5 * pair_alive_fraction` averaged over 4 balanced diagonal off-axis training episodes (`240` steps each). Never rewards calling, distance, or light directly.
- **ES configuration:** `(μ + λ)` with `pop_size = 18`, `n_parents = 5`, `n_immigrants = 2`, `generations = 30`, `init_sigma = 260.0`, `sigma_decay = 0.95`, `min_sigma = 35.0`, `vocal_cost_AJ = 2500.0`.
- **Conservation closure:** Shared opening-stock proportional CO₂/O₂/env_sugar settlement across both agents; all 9 closure residuals must remain `<= 1e-6` across every training and evaluation branch.

## Pre-Registered Groups (7) & Held-Out Scenarios (4) = `280` Evaluation Runs
- **Groups:**
  1. `evolved` — full acoustic channel in evolution and evaluation
  2. `muted_channel` — same evolved weights, acoustic channel disabled during eval
  3. `ear_reversed` — same evolved weights, left/right ear inputs swapped during eval
  4. `decoy_call` — same evolved weights, calls replayed from a dark decoy cell far from sun
  5. `evolved_no_sound` — independently evolved from generation 0 with acoustic channel disabled
  6. `random_untrained` — initial mirror-symmetric untrained weights
  7. `handcrafted_social` — non-learning rule upper bound
- **Held-out scenarios (`400` steps each):** `unseen_dark_left`, `unseen_dark_right`, `unseen_north_south`, `unseen_moving_sun`.

## Primary Endpoints & Statistical Tests
- **Co-primary 1:** Held-out `seeker_mean_light`
- **Co-primary 2:** Held-out `synergy_fraction` (`dist(A,B) <= 3.0`)
- **Co-primary 3:** Held-out `pair_net_energy_proxy_AJ` and `pair_alive_fraction`
- **Mechanistic proof:** `sender_info_coupling` (`P(call|bright) − P(call|dark)`), `phonotaxis_asym_pA`, `phototaxis_asym_pA`, `eye_to_vocal_pA`
- Paired contrasts report `control − evolved` with exact Student-t 95% CI (`df = 9`, `t = 2.262157`) and unadjusted exact two-sided binomial sign-test `p`-values.
