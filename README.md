# Project Genesis — Phase 5: Dual-Godzilla Spiking Social Signaling

> **Each virtual creature directly couples a photosynthetic cell to 11 conductance-based spiking neurons through a strictly conserved CO₂ / O₂ / sugar / ATP metabolic pipeline — powering every spike, photoreceptor, ear sensor, motor step, and acoustic vocal wave.**

> *中文简介*：这是一个零外部依赖、可审计的人工生命实验。**每只小哥斯拉都是将光合作用细胞与 11 个脉冲神经元（28 条突触）直接耦合的虚拟生物**（光合产糖 → 代谢传输 → 呼吸产 ATP → 驱动感光、听觉、运动与发声）。在**无任何作弊坐标、无显式奖励“叫唤”或“靠近”**、仅凭**纯内生能量与存活适应度**的演化下，**10/10（100%）个全新独立种子**自发演化出了**见光发声 + 听声辨位 + 协同光合会合**，并在全部 4 个未见场景上以 **`p = 0.001953`（10/10）** 显著击败静音、反耳、诱饵扬声器、无声演化与随机未训练对照组。

![Project Genesis Phase 5 English GUI](evidence/gui_screenshots/gui_social_50_en.png)

*Live offline Tk observer showing evolved formal seed `6108` on held-out `unseen_north_south` (step `291`, both Godzillas reunited in the bright patch with pulsing cyan/gold vocal wave rings, `SYNERGY ×2.5`, `11/11` neurons alive on both agents, `Closure True/True/True`, worst error `2.19e-08`). Chinese UI screenshot: [gui_social_50_zh.png](evidence/gui_screenshots/gui_social_50_zh.png).*

---

## Key Results (`n = 10` fresh pre-registered seeds `6101–6110`, `280/280` certified)

Evaluated on **4 unseen held-out scenarios** (`unseen_dark_left`, `unseen_dark_right`, `unseen_north_south`, `unseen_moving_sun`), `400` steps each. All p-values are unadjusted exact two-sided binomial sign tests (`control − evolved`, `df = 9`, `t = 2.262157`).

| Group | Seeker Light | Synergy (`d≤3`) | Net Energy (aJ) | Alive | Info Coupling | Phono Asym (pA) | Photo Asym (pA) | Eye→Vocal (pA) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`evolved`** | **`0.2333`** | **`0.2712`** | **`7,590,802`** | `1.0000` | **`+0.816`** | **`+597.5`** (`10/10`) | **`+414.5`** (`8/10`) | **`+754.8`** (`10/10`) |
| `muted_channel` | `0.0230` | `0.0000` | `4,468,439` | `1.0000` | `+0.994` | `+597.5` | `+414.5` | `+754.8` |
| `ear_reversed` | `0.0200` | `0.0000` | `4,515,888` | `1.0000` | `+0.979` | `+597.5` | `+414.5` | `+754.8` |
| `decoy_call` | `0.0218` | `0.0075` | `4,669,544` | `1.0000` | `+0.933` | `+597.5` | `+414.5` | `+754.8` |
| `evolved_no_sound` | `0.0230` | `0.0000` | `5,369,318` | `1.0000` | `+0.945` | `-109.6` | `+112.8` | `+741.8` |
| `random_untrained` | `0.0230` | `0.0000` | `3,796,854` | `1.0000` | `+0.044` | `0.0` | `0.0` | `+180.0` |
| `handcrafted_social` *(rule upper bound)* | `0.5862` | `0.7125` | `17,871,860` | `1.0000` | `+0.590` | `0.0` | `0.0` | `+180.0` |

### Paired Causal Contrasts vs `evolved` (`control − evolved`)
- **`muted_channel`:** seeker light **`10/10`** (`-0.2103`, **`p = 0.001953`**), synergy **`10/10`** (`-0.2712`, **`p = 0.001953`**), energy **`10/10`** (`p = 0.001953`)
- **`ear_reversed`:** seeker light **`10/10`** (`-0.2133`, **`p = 0.001953`**), synergy **`10/10`** (`-0.2712`, **`p = 0.001953`**), energy **`10/10`** (`p = 0.001953`)
- **`decoy_call`:** seeker light **`10/10`** (`-0.2116`, **`p = 0.001953`**), synergy **`9/10`** (`-0.2638`, **`p = 0.02148`**), energy **`10/10`** (`p = 0.001953`)
- **`evolved_no_sound`:** seeker light **`10/10`** (`-0.2103`, **`p = 0.001953`**), synergy **`10/10`** (`-0.2712`, **`p = 0.001953`**), energy **`9/10`** (`p = 0.02148`)
- **`random_untrained`:** seeker light **`10/10`** (`-0.2103`, **`p = 0.001953`**), synergy **`10/10`** (`-0.2712`, **`p = 0.001953`**), energy **`10/10`** (`p = 0.001953`)

### Per-Scenario Synergy (`evolved` vs controls)
- `unseen_dark_left`: **`0.243`** (controls `0.000`–`0.020`)
- `unseen_dark_right`: **`0.072`** (controls `0.000`)
- `unseen_north_south`: **`0.415`** (controls `0.000`)
- `unseen_moving_sun`: **`0.355`** (controls `0.000`–`0.010`)

Additionally, **`8/10` evolved seeds spontaneously evolved negative `ear → vocal` weights** (up to `-600.0 pA`), suppressing redundant calling once reunited next to their partner!

---

## Architecture: Photosynthetic Cell ↔ Spiking Neurons
- **Cell-to-Brain Coupling:** Each creature contains a photosynthetic sugar store (`CO₂ + light → glucose`), boosted **`×2.5`** when both creatures stay within `dist <= 3.0`, transferring glucose to 11 `EnergyNeuron` cells (`social/energy_neuron.py`, byte-identical to Phase 4.1 RC1) where `O₂` respiration generates ATP.
- **11N / 28S Mirror-Symmetric Core:** `eye_L/R` (`0/1`), `ear_L/R` (`2/3`), hidden (`4–7`), `motor_L/R` (`8/9`), `vocal` (`10`) — parameterized by 14 mirror-symmetric gene pairs (`28` synapses).
- **Acoustic Physics & Zero Leakage:** Smooth inverse-square wave attenuation `1 / (1 + d² / 4.5²)`. Agents never read `sun_position`, peer coordinates, or global maps; only body-local `eye_L/R` and `ear_L/R` cell intensities.
- **Strictly Endogenous Fitness:** `0.5 * (pair_net_energy_proxy_AJ / 1e6) + 0.5 * pair_alive_fraction`. Calling, distance, and light are never rewarded directly.
- **Conservation:** Shared opening-stock CO₂/O₂/sugar settlement across both agents; worst eval closure error **`3.278e-07 <= 1e-6`**, worst evolution closure error **`1.225e-07 <= 1e-6`**.

---

## Quickstart (Windows, Python 3.10+ stdlib only)

```powershell
# Launch the evolved dual-Godzilla demo (Chinese UI, seed 6108)
.\start_social_godzillas.bat

# Launch in English
.\start_social_en.bat

# Run unit, GUI, closure & protocol-lock tests
.\run_tests.bat

# Reproduce the full formal experiment (20 evolutions + 280 eval runs)
python -m social.experiments --config configs/experiment.json --out results --workers 10
python -m social.analysis --results results --out results
```

**Interactive GUI controls:** Toggle **Mute sound / 静音实验**, **Reverse ears / 反转左右耳**, **Keep weights / 保留权重**, and **State narrator / 状态旁白** (strictly read-only telemetry banner — **not brain speech**) in real time!

---

## Honest Limitations & Non-Claims
- **Uncalibrated software simulation** with an open external light/current boundary (`open_external_current_atp_proxy_social_signaling_phase5`). Not biological realism, consciousness, human language, or AGI.
- **Residual drift in `evolved_no_sound`:** `evolved_no_sound` also drifted to `eye_to_vocal = +741.8 pA` (`info_coupling = +0.945`) because `vocal_cost_AJ = 2500` (~`60k aJ`/episode) is still modest relative to `~5M aJ` total energy. Crucially, `evolved_no_sound` failed to evolve positive phonotaxis (`-109.6 pA`) and achieved **`0.0000` synergy across all 40 held-out evaluations**.
- `evolved` (`0.2333` light, `0.2712` synergy) remains below the non-learning `handcrafted_social` upper bound (`0.5862`, `0.7125`), and `unseen_dark_right` synergy (`0.072`) is weaker than `unseen_north_south` (`0.415`) and `unseen_moving_sun` (`0.355`).
- All sign-test p-values are unadjusted across multiple comparisons.
- **License:** MIT License ([LICENSE](LICENSE)).
