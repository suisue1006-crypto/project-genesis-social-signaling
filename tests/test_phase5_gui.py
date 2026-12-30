"""GUI tests for Phase 5 Dual-Godzilla bilingual observer and read-only State Narrator."""
from __future__ import annotations

import tkinter as tk
import unittest

from social.config import load_config
from social.gui import SocialApp


class Phase5GuiTests(unittest.TestCase):
    def test_gui_bilingual_disclaimer_toggles_and_read_only(self):
        root = tk.Tk(); root.withdraw()
        try:
            app = SocialApp(root, cfg=load_config(), seed=5101, scenario="demo_social_duo", lang="en")
            self.assertIn("not brain speech", app.narrator_badge_lbl.cget("text"))
            self.assertIn("photosynthetic cell", app.note_lbl.cget("text"))
            app.step_once()
            h0 = app.sim.state_hash()
            app.refresh()
            self.assertEqual(app.sim.state_hash(), h0)

            app.toggle_language()
            self.assertIn("非大脑语言", app.narrator_badge_lbl.cget("text"))
            self.assertIn("光合作用细胞", app.note_lbl.cget("text"))
            self.assertEqual(app.sim.state_hash(), h0)

            app.toggle_narrator()
            self.assertFalse(app.narrator_var.get())
            app.toggle_narrator()
            self.assertTrue(app.narrator_var.get())
            self.assertEqual(app.sim.state_hash(), h0)

            app.mute_var.set(True); app._on_mute()
            self.assertFalse(app.sim.acoustic_enabled)
            app.rev_ears_var.set(True); app._on_rev_ears()
            self.assertTrue(app.sim.ear_reverse)
            app.close()
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
