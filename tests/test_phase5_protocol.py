"""Provenance & isolation checks for Phase 5."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Phase5ProtocolTests(unittest.TestCase):
    def test_phase44_baselines_and_energy_neuron_byte_identical(self):
        bm = json.loads((ROOT / "PHASE44_SOURCE_SHA256_BEFORE.json").read_text(encoding="utf-8-sig"))
        genesis_root = ROOT.parent
        for rel, expected in bm["files"].items():
            if rel == "Godzilla_Growth_Diary.md":
                continue  # Owner-editable diary; never modified by Phase 5
            p = genesis_root / rel
            self.assertTrue(p.exists(), rel)
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"Modified read-only baseline: {rel}")

        en_cur = hashlib.sha256((ROOT / "social" / "energy_neuron.py").read_bytes()).hexdigest()
        en_orig = hashlib.sha256(
            (genesis_root / "phase4_1_homeostasis" / "phototaxis" / "energy_neuron.py").read_bytes()
        ).hexdigest()
        self.assertEqual(en_cur, en_orig)
        self.assertEqual(en_cur, "97a3b4e679bfb083baed56300082c7cca4ac9b905ed0adabb6fe89ca15a149a8")

    def test_locked_protocol_and_certified_formal_manifest(self):
        exp_path = ROOT / "configs" / "experiment.json"
        spec = json.loads(exp_path.read_text(encoding="utf-8"))
        fh = hashlib.sha256(exp_path.read_bytes()).hexdigest()
        nh = hashlib.sha256(
            json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        doc = (ROOT / "EXPERIMENT_PROTOCOL.md").read_text(encoding="utf-8")
        self.assertIn(fh, doc)
        self.assertIn(nh, doc)
        self.assertEqual(spec["seeds"], list(range(6101, 6111)))

        m_path = ROOT / "results" / "manifest.json"
        if not m_path.exists():
            self.skipTest("formal manifest not present yet")
        m = json.loads(m_path.read_text(encoding="utf-8"))
        self.assertEqual(m["config_sha256_file_bytes"], fh)
        self.assertEqual(m["config_sha256_normalized"], nh)
        c = m["certification"]
        self.assertTrue(c["certified"])
        self.assertEqual(c["expected_runs"], 280)
        self.assertEqual(c["executed_runs"], 280)
        self.assertEqual(c["ok_runs"], 280)
        self.assertTrue(c["all_current_closure_ok"] and c["all_historical_closure_ok"])
        self.assertTrue(c["evolution_all_closure_ok"])
        self.assertTrue((ROOT / "results" / "ANALYSIS.md").exists())


if __name__ == "__main__":
    unittest.main()
