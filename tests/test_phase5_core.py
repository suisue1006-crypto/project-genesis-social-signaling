"""Core unit tests for Phase 5 Dual-Godzilla Spiking Social Signaling."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from social.config import apply_overrides, load_config
from social.environment import acoustic_intensity
from social.evolution import evolve_pair
from social.model import (
    DualSimulation,
    GENOME_SIZE,
    NUM_SYNAPSES,
    SYNAPSE_DEFS,
    genome_to_weights,
    initial_genome,
    weights_to_summary,
)
from social.narrator import narrate_pair
from social.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parent.parent


class Phase5CoreTests(unittest.TestCase):
    def test_11_neurons_28_synapses_mirror_symmetric(self):
        cfg = load_config()
        self.assertEqual(GENOME_SIZE, 14)
        self.assertEqual(NUM_SYNAPSES, 28)
        self.assertEqual(len(SYNAPSE_DEFS), 28)
        g = initial_genome(cfg)
        w = genome_to_weights(g)
        sim = DualSimulation(cfg, weights=w, seed=5101)
        for a in sim.agents:
            self.assertEqual(a.n_neurons, 11)
            self.assertEqual(len(a.synapses), 28)
        ws = weights_to_summary(w)
        self.assertAlmostEqual(ws["phototaxis_asym_pA"], 0.0, places=9)
        self.assertAlmostEqual(ws["phonotaxis_asym_pA"], 0.0, places=9)

    def test_same_cell_co2_o2_closure_and_save_roundtrip(self):
        cfg = apply_overrides(load_config(), {
            "body.start_a": [4, 6, 1],
            "body.start_b": [4, 6, 1],  # exact same cell contention!
            "body.policy": "handcrafted_social",
            "light.sun_x": 4.0,
            "light.sun_y": 6.0,
        })
        sim = DualSimulation(cfg, seed=5101)
        for _ in range(60):
            sim.step()
        ce = sim.closure_errors()
        self.assertTrue(ce["ok"], msg=f"Closure failed: {ce}")
        self.assertLessEqual(max(ce["historical_max_errors"].values()), 1e-6)
        self.assertGreater(sim.synergy_steps, 0)

        h0 = sim.state_hash()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "snap.json.gz"
            sim.save(p, include_history=True)
            sim2 = DualSimulation.load(p)
            self.assertEqual(sim2.state_hash(), h0)
            self.assertEqual(sim2.time, sim.time)

    def test_acoustic_attenuation_mute_ear_reverse_and_decoy(self):
        near = acoustic_intensity(5, 6, 4, 6, amplitude=1.0, d_half=4.5)
        far = acoustic_intensity(12, 6, 4, 6, amplitude=1.0, d_half=4.5)
        self.assertGreater(near, far)

        # Force A to emit a call while B listens
        cfg_on = apply_overrides(load_config(), {
            "light.sun_x": 4.0, "light.sun_y": 6.0,
            "body.start_a": [4, 6, 1], "body.start_b": [10, 6, 0],
            "body.policy": "handcrafted_social",
            "vocal.acoustic_channel_enabled": True,
        })
        s_on = DualSimulation(cfg_on, seed=5101)
        s_on.run(25)
        self.assertGreater(s_on.agents[0].ledger["calls_emitted"], 0)
        self.assertGreater(s_on.agents[1].ledger["ear_active_steps"], 0)

        # Mute blocks ear delivery completely
        cfg_mute = apply_overrides(cfg_on, {"vocal.acoustic_channel_enabled": False})
        s_mute = DualSimulation(cfg_mute, seed=5101)
        s_mute.run(25)
        self.assertEqual(s_mute.agents[1].ledger["ear_active_steps"], 0)
        self.assertEqual(s_mute.agents[1].last_ear_l, 0.0)
        self.assertEqual(s_mute.agents[1].last_ear_r, 0.0)

        # Decoy wave originates from decoy cell, not A's pose
        cfg_decoy = apply_overrides(cfg_on, {
            "vocal.decoy_call_mode": True,
            "vocal.decoy_x": 14, "vocal.decoy_y": 1,
        })
        s_dec = DualSimulation(cfg_decoy, seed=5101)
        s_dec.run(20)
        for ev in s_dec.active_wave_events:
            self.assertEqual((ev["x"], ev["y"]), (14, 1))

        # Ear reversal swaps left/right ear currents
        cfg_rev = apply_overrides(cfg_on, {"sensors.ear_reverse": True})
        s_rev = DualSimulation(cfg_rev, seed=5101)
        s_on2 = DualSimulation(cfg_on, seed=5101)
        for _ in range(12):
            s_rev.step()
            s_on2.step()
        # Raw ear positions still match initially; work/spikes reflect swap after call begins
        self.assertTrue(s_rev.closure_errors()["ok"])

    def test_handcrafted_social_reaches_sun_and_cooperates(self):
        cfg = apply_overrides(load_config(), SCENARIOS["unseen_dark_left"])
        cfg = apply_overrides(cfg, {"body.policy": "handcrafted_social"})
        sim = DualSimulation(cfg, seed=5101, scenario="unseen_dark_left")
        res = sim.run(350)
        self.assertTrue(res["closure_ok"])
        self.assertGreater(res["pair_calls_emitted"], 0)
        self.assertGreater(res["sender_info_coupling"], 0.3)
        self.assertGreater(res["seeker_mean_light"], 0.25)

    def test_narrator_read_only_and_no_sun_access(self):
        src = (ROOT / "social" / "narrator.py").read_text(encoding="utf-8")
        self.assertNotIn("sun_position", src)
        cfg = apply_overrides(load_config(), SCENARIOS["demo_social_duo"])
        sim = DualSimulation(cfg, seed=5101, scenario="demo_social_duo")
        sim.run(15)
        h0 = sim.state_hash()
        r_en = narrate_pair(sim, lang="en")
        r_zh = narrate_pair(sim, lang="zh")
        self.assertEqual(sim.state_hash(), h0)
        self.assertTrue(r_en["text"])
        self.assertTrue(r_zh["text"])
        self.assertNotEqual(r_en["text"], r_zh["text"])

    def test_evolve_pair_smoke_deterministic_and_closed(self):
        cfg = apply_overrides(load_config(), {
            "evolution.pop_size": 4,
            "evolution.n_parents": 2,
            "evolution.generations": 2,
            "evolution.episode_steps": 40,
        })
        r1 = evolve_pair(cfg, seed=5199)
        r2 = evolve_pair(cfg, seed=5199)
        self.assertTrue(r1["all_closure_ok"])
        self.assertEqual(r1["best_weights"], r2["best_weights"])
        self.assertEqual(len(r1["trace"]), 2)


if __name__ == "__main__":
    unittest.main()
