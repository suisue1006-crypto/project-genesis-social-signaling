# Phase 5 Social Signaling Analysis — `phase5_formal`

- **Certified:** `True` (280/280 ok, worst eval closure err `3.278e-07`, worst evo closure err `1.225e-07`)
- **Seeds (`n=10`):** `[6101, 6102, 6103, 6104, 6105, 6106, 6107, 6108, 6109, 6110]`
- **Held-out scenarios:** `['unseen_dark_left', 'unseen_dark_right', 'unseen_north_south', 'unseen_moving_sun']`

## Group Means (Held-Out Scenarios)

| Group | Seeker Light | Synergy | Net Energy (aJ) | Alive | Info Coupling | Phono Asym (pA) | Photo Asym (pA) | Eye→Vocal (pA) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `evolved` | 0.2333 | 0.2712 | 7590802 | 1.0000 | +0.816 | +597.5 | +414.5 | +754.8 |
| `muted_channel` | 0.0230 | 0.0000 | 4468439 | 1.0000 | +0.994 | +597.5 | +414.5 | +754.8 |
| `ear_reversed` | 0.0200 | 0.0000 | 4515888 | 1.0000 | +0.979 | +597.5 | +414.5 | +754.8 |
| `decoy_call` | 0.0218 | 0.0075 | 4669544 | 1.0000 | +0.933 | +597.5 | +414.5 | +754.8 |
| `evolved_no_sound` | 0.0230 | 0.0000 | 5369318 | 1.0000 | +0.945 | -109.6 | +112.8 | +741.8 |
| `random_untrained` | 0.0230 | 0.0000 | 3796854 | 1.0000 | +0.044 | +0.0 | +0.0 | +180.0 |
| `handcrafted_social` | 0.5862 | 0.7125 | 17871860 | 1.0000 | +0.590 | +0.0 | +0.0 | +180.0 |

## Per-Scenario Breakdown (Seeker Light / Synergy)

| Group | `unseen_dark_left` | `unseen_dark_right` | `unseen_north_south` | `unseen_moving_sun` |
|---|---:|---:|---:|---:|
| `evolved` | 0.223 / 0.243 | 0.107 / 0.072 | 0.366 / 0.415 | 0.237 / 0.355 |
| `muted_channel` | 0.020 / 0.000 | 0.020 / 0.000 | 0.020 / 0.000 | 0.032 / 0.000 |
| `ear_reversed` | 0.020 / 0.000 | 0.020 / 0.000 | 0.020 / 0.000 | 0.020 / 0.000 |
| `decoy_call` | 0.026 / 0.020 | 0.020 / 0.000 | 0.020 / 0.000 | 0.021 / 0.010 |
| `evolved_no_sound` | 0.020 / 0.000 | 0.020 / 0.000 | 0.020 / 0.000 | 0.032 / 0.000 |
| `random_untrained` | 0.020 / 0.000 | 0.020 / 0.000 | 0.020 / 0.000 | 0.032 / 0.000 |
| `handcrafted_social` | 0.525 / 0.650 | 0.510 / 0.625 | 0.681 / 0.850 | 0.629 / 0.725 |

## Paired Contrasts vs `evolved` (`control − evolved`, unadjusted exact two-sided sign test)

| Control | Metric | `c − evolved` [95% CI] | `evolved > c` | `p` |
|---|---|---:|---:|---:|
| `muted_channel` | `seeker_mean_light` | -0.2103 [-0.2721, -0.1485] | 10/10 | `0.001953` |
| `muted_channel` | `synergy_fraction` | -0.2712 [-0.3451, -0.1974] | 10/10 | `0.001953` |
| `muted_channel` | `pair_net_energy_proxy_AJ` | -3122362.8864 [-4258416.1747, -1986309.5982] | 10/10 | `0.001953` |
| `muted_channel` | `pair_alive_fraction` | +0.0000 [+0.0000, +0.0000] | 0/10 | `1` |
| `ear_reversed` | `seeker_mean_light` | -0.2133 [-0.2751, -0.1515] | 10/10 | `0.001953` |
| `ear_reversed` | `synergy_fraction` | -0.2712 [-0.3451, -0.1974] | 10/10 | `0.001953` |
| `ear_reversed` | `pair_net_energy_proxy_AJ` | -3074913.9290 [-4226854.4467, -1922973.4113] | 10/10 | `0.001953` |
| `ear_reversed` | `pair_alive_fraction` | +0.0000 [+0.0000, +0.0000] | 0/10 | `1` |
| `decoy_call` | `seeker_mean_light` | -0.2116 [-0.2756, -0.1475] | 10/10 | `0.001953` |
| `decoy_call` | `synergy_fraction` | -0.2638 [-0.3453, -0.1822] | 9/10 | `0.02148` |
| `decoy_call` | `pair_net_energy_proxy_AJ` | -2921257.5483 [-3940936.9323, -1901578.1643] | 10/10 | `0.001953` |
| `decoy_call` | `pair_alive_fraction` | +0.0000 [+0.0000, +0.0000] | 0/10 | `1` |
| `evolved_no_sound` | `seeker_mean_light` | -0.2103 [-0.2721, -0.1485] | 10/10 | `0.001953` |
| `evolved_no_sound` | `synergy_fraction` | -0.2712 [-0.3451, -0.1974] | 10/10 | `0.001953` |
| `evolved_no_sound` | `pair_net_energy_proxy_AJ` | -2221483.4765 [-3498285.5939, -944681.3590] | 9/10 | `0.02148` |
| `evolved_no_sound` | `pair_alive_fraction` | +0.0000 [+0.0000, +0.0000] | 0/10 | `1` |
| `random_untrained` | `seeker_mean_light` | -0.2103 [-0.2721, -0.1485] | 10/10 | `0.001953` |
| `random_untrained` | `synergy_fraction` | -0.2712 [-0.3451, -0.1974] | 10/10 | `0.001953` |
| `random_untrained` | `pair_net_energy_proxy_AJ` | -3793947.8867 [-5113854.8175, -2474040.9559] | 10/10 | `0.001953` |
| `random_untrained` | `pair_alive_fraction` | +0.0000 [+0.0000, +0.0000] | 0/10 | `1` |
| `handcrafted_social` | `seeker_mean_light` | +0.3528 [+0.2910, +0.4146] | 0/10 | `0.001953` |
| `handcrafted_social` | `synergy_fraction` | +0.4413 [+0.3674, +0.5151] | 0/10 | `0.001953` |
| `handcrafted_social` | `pair_net_energy_proxy_AJ` | +10281057.7697 [+8961150.8389, +11600964.7005] | 0/10 | `0.001953` |
| `handcrafted_social` | `pair_alive_fraction` | +0.0000 [+0.0000, +0.0000] | 0/10 | `1` |
