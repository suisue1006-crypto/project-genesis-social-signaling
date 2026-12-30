"""Phase 5 Dual-Godzilla Spiking Social Signaling — offline EN-first Tk GUI (optional ZH).

Presentation only: renders both vector Godzillas (each coupling a photosynthetic cell to 11
spiking neurons), live acoustic wave rings, cooperative synergy glow, and a toggleable
read-only State Narrator (NOT brain speech).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from social.config import apply_overrides, clone_config, load_config, validate_config  # noqa: E402
from social.model import DIRS, DualSimulation, weights_to_summary  # noqa: E402
from social.narrator import TONE_COLORS, narrate_pair  # noqa: E402
from social.scenarios import SCENARIO_DESCRIPTIONS, SCENARIOS  # noqa: E402

CELL = 50
MAP_W = 16 * CELL  # 800
MAP_H = 12 * CELL  # 600
TICK_MS = 50
SPEEDS = ["0.5x", "1x", "2x", "4x", "8x"]
UI_FONT = ("Microsoft YaHei UI", 9)
UI_FONT_B = ("Microsoft YaHei UI", 9, "bold")
MONO_FONT = ("Consolas", 8)

T = {
    "en": {
        "title": "Project Genesis Phase 5.0 — Dual-Godzilla Social Signaling (Photosynthetic Cell ↔ Spiking Neurons)",
        "pause": "Pause", "resume": "Resume", "step": "Step", "restart": "Restart",
        "save": "Save", "load": "Load", "lang_btn": "中文", "seed": "Seed", "speed": "Speed",
        "scenario": "Scenario", "keep_weights": "Keep weights", "mute": "Mute sound",
        "rev_ears": "Reverse ears", "narrator_chk": "State narrator",
        "note": "Software-only uncalibrated model · Each Godzilla couples a photosynthetic cell to 11 spiking neurons (no sun/peer coordinate leakage)",
        "narrator_badge": "State Narrator (read-only telemetry · not brain speech):",
        "hint": "Original vector duo: A (emerald) & B (teal). Gold link = cooperative photosynthesis (dist<=3). Cyan/gold rings = real vocal spike wave. Space=run/pause, Right=step.",
        "sun_label": "☀ Sun (observer only)", "synergy_badge": "SYNERGY ×2.5",
        "decoy_label": "DECOY SPEAKER", "status_ready": "Ready — press Resume or Space to observe acoustic signaling & cooperation.",
        "trace_title": "Real history: A light (green) · B light (cyan) · dist/15 (pink) · synergy ticks (gold) · calls (yellow)",
        "neural_title": "Shared 11N/28S brain (eyes 0/1 · ears 2/3 · hid 4-7 · motor 8/9 · vocal 10)",
    },
    "zh": {
        "title": "Project Genesis 第五阶段 5.0 — 双哥斯拉发声与听觉演化（光合作用细胞 ↔ 脉冲神经元）",
        "pause": "暂停", "resume": "继续", "step": "单步", "restart": "重开",
        "save": "保存", "load": "读取", "lang_btn": "EN", "seed": "种子", "speed": "倍速",
        "scenario": "场景", "keep_weights": "保留权重", "mute": "静音实验",
        "rev_ears": "反转左右耳", "narrator_chk": "状态旁白",
        "note": "纯软件未校准模型 · 每只哥斯拉将光合作用细胞与 11 个脉冲神经元直接耦合（零太阳/同伴坐标泄漏）",
        "narrator_badge": "状态旁白（仅翻译真实读数，非大脑语言）：",
        "hint": "原创矢量双人组：A（翠绿）与 B（青绿）。金线=协同光合（距离<=3），光环=真实发声神经脉冲声波。空格=运行/暂停，→=单步。",
        "sun_label": "☀ 太阳(仅绘图)", "synergy_badge": "协同光合 ×2.5",
        "decoy_label": "诱饵扬声器", "status_ready": "就绪 — 点“继续”或按空格键观察声波呼唤与协同觅光。",
        "trace_title": "真实历史：A光照(绿) · B光照(青) · 间距/15(粉) · 协同刻度(金) · 发声刻度(黄)",
        "neural_title": "11N/28S 神经核心（眼0/1 · 耳2/3 · 隐4-7 · 运动8/9 · 发声10）",
    },
}


def _hex_mix(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    return "#%02x%02x%02x" % tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


class SocialApp:
    def __init__(self, root, cfg=None, seed=None, sim=None, weights=None, scenario="demo_social_duo",
                 lang="en", sim_dir=None):
        self.root = root
        self.lang = lang if lang in T else "en"
        self.sim_dir = Path(sim_dir) if sim_dir else (ROOT / "runs")
        self._closed = False
        self._tick_id = None
        self.root.geometry("1600x940")
        self.root.minsize(1420, 860)

        if sim is not None:
            self.sim = sim
            self.base_cfg = clone_config(sim.meta.get("base_config", sim.cfg))
            self.scenario = sim.scenario if sim.scenario in SCENARIOS else "demo_social_duo"
        else:
            base = clone_config(cfg) if cfg is not None else load_config()
            sc = scenario if scenario in SCENARIOS else "demo_social_duo"
            applied = apply_overrides(base, SCENARIOS[sc])
            validate_config(applied)
            self.base_cfg = base
            self.scenario = sc
            self.sim = DualSimulation(applied, weights=weights,
                                      seed=(int(applied["seed"]) if seed is None else int(seed)),
                                      record_history=True, scenario=sc)
        self.running = False
        self.speed = 1.0
        self.acc = 0.0
        self._build_ui()
        self._apply_language()
        self.seed_var.set(str(self.sim.seed))
        self.scenario_var.set(self.scenario)
        self.mute_var.set(not self.sim.acoustic_enabled)
        self.rev_ears_var.set(self.sim.ear_reverse)
        self.refresh()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<space>", lambda e: self.toggle_running())
        self.root.bind("<Right>", lambda e: self.step_once())
        self._tick_id = self.root.after(TICK_MS, self._tick)

    def _t(self, k: str) -> str:
        return T[self.lang].get(k, T["en"].get(k, k))

    def _build_ui(self):
        top = tk.Frame(self.root, padx=5, pady=4)
        top.pack(side=tk.TOP, fill=tk.X)
        self.pause_btn = tk.Button(top, text="", width=7, command=self.toggle_running, font=UI_FONT)
        self.pause_btn.pack(side=tk.LEFT, padx=2)
        self.step_btn = tk.Button(top, text="", width=5, command=self.step_once, font=UI_FONT)
        self.step_btn.pack(side=tk.LEFT, padx=2)
        self.restart_btn = tk.Button(top, text="", width=7, command=self.restart, font=UI_FONT)
        self.restart_btn.pack(side=tk.LEFT, padx=2)
        self.save_btn = tk.Button(top, text="", width=5, command=self.save_dialog, font=UI_FONT)
        self.save_btn.pack(side=tk.LEFT, padx=2)
        self.load_btn = tk.Button(top, text="", width=5, command=self.load_dialog, font=UI_FONT)
        self.load_btn.pack(side=tk.LEFT, padx=2)
        self.lang_btn = tk.Button(top, text="", width=5, command=self.toggle_language, font=UI_FONT)
        self.lang_btn.pack(side=tk.LEFT, padx=2)
        self.seed_lbl = tk.Label(top, text="", font=UI_FONT); self.seed_lbl.pack(side=tk.LEFT, padx=(8, 2))
        self.seed_var = tk.StringVar(value="6101")
        tk.Entry(top, textvariable=self.seed_var, width=6, font=MONO_FONT).pack(side=tk.LEFT)
        self.speed_lbl = tk.Label(top, text="", font=UI_FONT); self.speed_lbl.pack(side=tk.LEFT, padx=(8, 2))
        self.speed_var = tk.StringVar(value="1x")
        ttk.Combobox(top, textvariable=self.speed_var, values=SPEEDS, width=4, state="readonly",
                     font=UI_FONT).pack(side=tk.LEFT)
        self.speed_var.trace_add("write", lambda *a: self._on_speed())
        self.scen_lbl = tk.Label(top, text="", font=UI_FONT); self.scen_lbl.pack(side=tk.LEFT, padx=(8, 2))
        self.scenario_var = tk.StringVar(value=self.scenario)
        self.scen_box = ttk.Combobox(top, textvariable=self.scenario_var, values=list(SCENARIOS.keys()),
                                     width=18, state="readonly", font=UI_FONT)
        self.scen_box.pack(side=tk.LEFT)
        self.scen_box.bind("<<ComboboxSelected>>", lambda e: self._on_scenario())
        self.keep_var = tk.BooleanVar(value=True)
        self.keep_chk = tk.Checkbutton(top, text="", variable=self.keep_var, font=UI_FONT)
        self.keep_chk.pack(side=tk.LEFT, padx=(4, 0))
        self.mute_var = tk.BooleanVar(value=False)
        self.mute_chk = tk.Checkbutton(top, text="", variable=self.mute_var, command=self._on_mute, font=UI_FONT)
        self.mute_chk.pack(side=tk.LEFT, padx=(4, 0))
        self.rev_ears_var = tk.BooleanVar(value=False)
        self.rev_ears_chk = tk.Checkbutton(top, text="", variable=self.rev_ears_var,
                                           command=self._on_rev_ears, font=UI_FONT)
        self.rev_ears_chk.pack(side=tk.LEFT, padx=(4, 0))
        self.narrator_var = tk.BooleanVar(value=True)
        self.narrator_chk = tk.Checkbutton(top, text="", variable=self.narrator_var,
                                           command=self._on_narrator_toggle, font=UI_FONT)
        self.narrator_chk.pack(side=tk.LEFT, padx=(4, 0))

        # Full-width honest disclaimer strip below toolbar (never truncates)
        self.note_lbl = tk.Label(self.root, text="", font=UI_FONT, fg="#3f5a42", anchor="w", padx=8)
        self.note_lbl.pack(side=tk.TOP, fill=tk.X, pady=(0, 2))

        main = tk.Frame(self.root); main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        left = tk.Frame(main); left.pack(side=tk.LEFT, padx=6, pady=2, anchor="n")
        self.map_canvas = tk.Canvas(left, width=MAP_W, height=MAP_H, bg="#0b1020",
                                    highlightthickness=1, highlightbackground="#34405a")
        self.map_canvas.pack(side=tk.TOP)

        self.narrator_frame = tk.Frame(left, width=MAP_W, bg="#121b30",
                                       highlightthickness=1, highlightbackground="#34405a", padx=8, pady=5)
        self.narrator_frame.pack(side=tk.TOP, fill=tk.X, pady=(5, 0))
        self.narrator_badge_lbl = tk.Label(self.narrator_frame, text="", font=UI_FONT,
                                           bg="#121b30", fg="#8fa8d6", anchor="w")
        self.narrator_badge_lbl.pack(side=tk.TOP, anchor="w")
        self.narrator_text_var = tk.StringVar(value="")
        self.narrator_text_lbl = tk.Label(self.narrator_frame, textvariable=self.narrator_text_var,
                                          font=UI_FONT_B, bg="#121b30", fg="#e6f0ff",
                                          anchor="w", justify="left", wraplength=MAP_W - 24)
        self.narrator_text_lbl.pack(side=tk.TOP, fill=tk.X, anchor="w")

        self.trace_canvas = tk.Canvas(left, width=MAP_W, height=120, bg="#0d1425",
                                      highlightthickness=1, highlightbackground="#34405a")
        self.trace_canvas.pack(side=tk.TOP, pady=(5, 0))
        self.hint_lbl = tk.Label(left, text="", font=UI_FONT, fg="#44506a", anchor="w",
                                 justify="left", wraplength=MAP_W - 8)
        self.hint_lbl.pack(side=tk.TOP, fill=tk.X)

        right = tk.Frame(main); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=2)
        self.stats_text = tk.Text(right, height=12, font=MONO_FONT, bg="#f4f6ef", relief=tk.GROOVE)
        self.stats_text.pack(fill=tk.X, pady=2)
        self.neural_canvas = tk.Canvas(right, width=740, height=230, bg="#0d1425",
                                       highlightthickness=1, highlightbackground="#34405a")
        self.neural_canvas.pack(fill=tk.X, pady=3)
        self.agent_text = tk.Text(right, height=12, font=MONO_FONT, bg="#eef7ff", relief=tk.GROOVE)
        self.agent_text.pack(fill=tk.X, pady=2)
        self.ledger_text = tk.Text(right, height=10, font=MONO_FONT, bg="#fff8e8", relief=tk.GROOVE)
        self.ledger_text.pack(fill=tk.BOTH, expand=True, pady=2)

        self.status_var = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor="w",
                 font=UI_FONT).pack(side=tk.BOTTOM, fill=tk.X)

    def _apply_language(self):
        self.root.title(self._t("title"))
        self.pause_btn.configure(text=self._t("pause") if self.running else self._t("resume"))
        self.step_btn.configure(text=self._t("step"))
        self.restart_btn.configure(text=self._t("restart"))
        self.save_btn.configure(text=self._t("save"))
        self.load_btn.configure(text=self._t("load"))
        self.lang_btn.configure(text=self._t("lang_btn"))
        self.seed_lbl.configure(text=self._t("seed"))
        self.speed_lbl.configure(text=self._t("speed"))
        self.scen_lbl.configure(text=self._t("scenario"))
        self.keep_chk.configure(text=self._t("keep_weights"))
        self.mute_chk.configure(text=self._t("mute"))
        self.rev_ears_chk.configure(text=self._t("rev_ears"))
        self.narrator_chk.configure(text=self._t("narrator_chk"))
        self.note_lbl.configure(text=self._t("note"))
        self.narrator_badge_lbl.configure(text=self._t("narrator_badge"))
        self.hint_lbl.configure(text=self._t("hint"))
        self.status_var.set(self._t("status_ready"))

    def _set_text(self, w, s: str):
        w.configure(state="normal"); w.delete("1.0", tk.END); w.insert("1.0", s); w.configure(state="disabled")

    def toggle_running(self):
        self.running = not self.running
        self.pause_btn.configure(text=self._t("pause") if self.running else self._t("resume"))

    def toggle_language(self):
        self.lang = "zh" if self.lang == "en" else "en"
        self._apply_language()
        self.refresh()

    def _on_speed(self):
        try:
            self.speed = float(str(self.speed_var.get()).replace("x", ""))
        except Exception:
            self.speed = 1.0

    def _on_mute(self):
        self.sim.acoustic_enabled = not bool(self.mute_var.get())
        self.refresh()

    def _on_rev_ears(self):
        self.sim.ear_reverse = bool(self.rev_ears_var.get())
        self.refresh()

    def _on_narrator_toggle(self):
        if self.narrator_var.get():
            self.narrator_frame.pack(before=self.trace_canvas, side=tk.TOP, fill=tk.X, pady=(5, 0))
            self._update_narrator()
        else:
            self.narrator_frame.pack_forget()

    def toggle_narrator(self):
        self.narrator_var.set(not self.narrator_var.get())
        self._on_narrator_toggle()

    def step_once(self):
        self.running = False
        self.pause_btn.configure(text=self._t("resume"))
        self.sim.step()
        self.refresh()

    def restart(self):
        self.set_scenario(self.scenario, keep_weights=bool(self.keep_var.get()))

    def _on_scenario(self):
        self.set_scenario(self.scenario_var.get(), keep_weights=bool(self.keep_var.get()))

    def set_scenario(self, scenario: str, keep_weights: bool = True):
        if scenario not in SCENARIOS:
            return
        prev_w = self.sim.weights() if keep_weights else None
        self.scenario = scenario
        applied = apply_overrides(self.base_cfg, SCENARIOS[scenario])
        applied["vocal"]["acoustic_channel_enabled"] = not bool(self.mute_var.get())
        applied["sensors"]["ear_reverse"] = bool(self.rev_ears_var.get())
        validate_config(applied)
        try:
            seed = int(self.seed_var.get())
        except Exception:
            seed = self.sim.seed
        self.sim = DualSimulation(applied, weights=prev_w, seed=seed, record_history=True, scenario=scenario)
        self.acc = 0.0
        self.refresh()
        self.status_var.set(f"{scenario}: {SCENARIO_DESCRIPTIONS.get(scenario, '')}")

    def save_dialog(self):
        self.running = False; self.pause_btn.configure(text=self._t("resume"))
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            initialdir=str(self.sim_dir),
            initialfile=f"phase5_{self.scenario}_seed{self.sim.seed}_step{self.sim.time:04d}.json.gz",
            defaultextension=".json.gz",
            filetypes=[("gzip JSON", "*.json.gz"), ("JSON", "*.json")],
        )
        if path:
            self.sim.save(path, include_history=True)
            self.status_var.set(f"Saved: {path}")

    def load_dialog(self):
        self.running = False; self.pause_btn.configure(text=self._t("resume"))
        path = filedialog.askopenfilename(initialdir=str(self.sim_dir),
                                          filetypes=[("gzip JSON", "*.json.gz"), ("JSON", "*.json")])
        if path:
            self.sim = DualSimulation.load(path)
            self.scenario = self.sim.scenario if self.sim.scenario in SCENARIOS else "demo_social_duo"
            self.scenario_var.set(self.scenario)
            self.seed_var.set(str(self.sim.seed))
            self.mute_var.set(not self.sim.acoustic_enabled)
            self.rev_ears_var.set(self.sim.ear_reverse)
            self.refresh()
            self.status_var.set(f"Loaded: {path} (step {self.sim.time})")

    def _tick(self):
        if self._closed:
            return
        try:
            if self.running:
                self.acc += self.speed * 20.0 * (TICK_MS / 1000.0)
                n = 0
                cap = max(1, int(round(self.speed)))
                while self.acc >= 1.0 and n < cap:
                    self.sim.step(); self.acc -= 1.0; n += 1
                if n > 0:
                    self.refresh()
            self._tick_id = self.root.after(TICK_MS, self._tick)
        except tk.TclError:
            pass

    def _rot(self, px, py, angle):
        c, s = math.cos(angle), math.sin(angle)
        return px * c - py * s, px * s + py * c

    def _poly(self, c, pts, cx, cy, angle, **kw):
        coords = []
        for px, py in pts:
            rx, ry = self._rot(px, py, angle)
            coords.extend([cx + rx, cy + ry])
        c.create_polygon(coords, **kw)

    def _draw_godzilla(self, c, a, primary_col, dark_col, belly_col, fin_col):
        cx, cy = (a.x + 0.5) * CELL, (a.y + 0.5) * CELL
        angle = a.heading * math.pi / 2.0
        col = "#4a7a78" if a.dormant else primary_col
        # Tail
        self._poly(c, [(-5, 13), (5, 13), (10, 26), (16, 36), (9, 36), (2, 24)],
                   cx, cy, angle, fill=col, outline=dark_col, width=2)
        # Body
        c.create_oval(cx - 15, cy - 15, cx + 15, cy + 15, fill=col, outline=dark_col, width=2)
        c.create_oval(cx - 8, cy - 8, cx + 8, cy + 8, fill=belly_col, outline="")
        # Dorsal fins
        for i, fy in enumerate((-4, 4, 11)):
            side = -1 if i % 2 == 0 else 1
            self._poly(c, [(0, fy - 4), (side * 10, fy), (0, fy + 4)],
                       cx, cy, angle, fill=fin_col, outline=dark_col, width=1)
        # Head facing forward
        hx, hy = self._rot(0, -18, angle)
        c.create_oval(cx + hx - 10, cy + hy - 10, cx + hx + 10, cy + hy + 10,
                      fill=col, outline=dark_col, width=2)
        # Eyes
        for sx in (-4.5, 4.5):
            ex, ey = self._rot(sx, -20, angle)
            c.create_oval(cx + ex - 2.5, cy + ey - 2.5, cx + ex + 2.5, cy + ey + 2.5,
                          fill="#102030" if a.dormant else "white", outline=dark_col)
        # Heading arrow
        dx, dy = DIRS[a.heading]
        c.create_line(cx, cy, cx + dx * 28, cy + dy * 28, fill="#00e5ff", width=2, arrow=tk.LAST)
        # Badge
        tag = f"{a.label}" + (" ♫" if a.calling_active else "") + (" Zzz" if a.dormant else "")
        c.create_text(cx, max(12, cy - 30), text=tag, fill="#ffffff", font=("Consolas", 9, "bold"))

    def _draw_map(self):
        c = self.map_canvas; c.delete("all")
        sim = self.sim
        light_arr, sun = sim.light_field(sim.time)
        for y in range(sim.H):
            for x in range(sim.W):
                v = light_arr[sim.idx(x, y)]
                x0, y0 = x * CELL, y * CELL
                c.create_rectangle(x0, y0, x0 + CELL, y0 + CELL,
                                   fill=_hex_mix((0x10, 0x1a, 0x32), (0xff, 0xe4, 0x8a), v),
                                   outline="#222d44")
        if sun is not None:
            sx, sy = (sun[0] + 0.5) * CELL, (sun[1] + 0.5) * CELL
            for r, col in [(CELL * 2.1, "#ffe9a8"), (CELL * 1.4, "#ffd24d")]:
                c.create_oval(sx - r, sy - r, sx + r, sy + r, outline=col, width=2, dash=(4, 4))
            c.create_oval(sx - 18, sy - 18, sx + 18, sy + 18, fill="#ffd21f", outline="#b8860b", width=2)
            c.create_text(sx, sy + 28, text=self._t("sun_label"), fill="#ffe68a", font=UI_FONT)

        # Acoustic wave rings from active callers (or decoy speaker)
        for ev in sim.active_wave_events:
            wx, wy = (ev["x"] + 0.5) * CELL, (ev["y"] + 0.5) * CELL
            base_r = ((sim.time % 10) + 1) * 14
            for k in range(3):
                r = base_r + k * 42
                col = "#ffe066" if ev["from"] == 0 else "#6fe3ff"
                c.create_oval(wx - r, wy - r, wx + r, wy + r, outline=col, width=2, dash=(6, 4))
        if sim.decoy_call_mode:
            dx, dy = (sim.decoy_x + 0.5) * CELL, (sim.decoy_y + 0.5) * CELL
            c.create_rectangle(dx - 12, dy - 12, dx + 12, dy + 12, outline="#ff7070", width=2)
            c.create_text(dx, dy + 20, text=self._t("decoy_label"), fill="#ff9e9e", font=("Consolas", 8, "bold"))

        # Synergy link between A and B
        a, b = sim.agents[0], sim.agents[1]
        ax, ay = (a.x + 0.5) * CELL, (a.y + 0.5) * CELL
        bx, by = (b.x + 0.5) * CELL, (b.y + 0.5) * CELL
        if sim.distance_ab() <= sim.synergy_radius:
            c.create_line(ax, ay, bx, by, fill="#ffd84d", width=4, dash=(6, 3))
            c.create_text((ax + bx) / 2, (ay + by) / 2 - 14, text=self._t("synergy_badge"),
                          fill="#ffe873", font=UI_FONT_B)

        # Trails
        if len(sim.history) >= 2:
            pa, pb = [], []
            for row in sim.history[-180:]:
                ra, rb = row["agents"][0], row["agents"][1]
                pa.extend([(ra["x"] + 0.5) * CELL, (ra["y"] + 0.5) * CELL])
                pb.extend([(rb["x"] + 0.5) * CELL, (rb["y"] + 0.5) * CELL])
            c.create_line(*pa, fill="#58f287", width=2, dash=(3, 2))
            c.create_line(*pb, fill="#4dd8ff", width=2, dash=(3, 2))

        self._draw_godzilla(c, a, "#42b85a", "#19522b", "#8ee37a", "#b4f26b")
        self._draw_godzilla(c, b, "#2aa8b8", "#164e5a", "#78d9e6", "#9ef5ff")

    def _draw_trace(self):
        c = self.trace_canvas; c.delete("all")
        w, h = MAP_W, 120
        c.create_rectangle(6, 6, w - 6, h - 6, outline="#2a3854")
        c.create_text(14, 10, anchor="nw", text=self._t("trace_title"), fill="#c8d4ef", font=UI_FONT)
        hist = self.sim.history[-240:]
        if len(hist) < 2:
            return
        def plot(vals, col, vmax):
            pts = []
            for i, v in enumerate(vals):
                px = 18 + (w - 36) * i / max(1, len(vals) - 1)
                py = h - 22 - (h - 48) * max(0.0, min(1.0, v / vmax))
                pts.extend([px, py])
            c.create_line(*pts, fill=col, width=2)
        plot([r["agents"][0]["local_light"] for r in hist], "#58e07a", 1.0)
        plot([r["agents"][1]["local_light"] for r in hist], "#4dd8ff", 1.0)
        plot([r["dist_ab"] / 15.0 for r in hist], "#ff8fd8", 1.0)
        for i, r in enumerate(hist):
            px = 18 + (w - 36) * i / max(1, len(hist) - 1)
            if r["synergy"]:
                c.create_line(px, h - 18, px, h - 12, fill="#ffd84d", width=2)
            if r["agents"][0]["calling"] or r["agents"][1]["calling"]:
                c.create_line(px, h - 12, px, h - 8, fill="#ffae42", width=2)

    def _draw_neural(self):
        c = self.neural_canvas; c.delete("all")
        sim = self.sim
        c.create_text(10, 6, anchor="nw", text=self._t("neural_title"), fill="#e6efff", font=UI_FONT_B)
        pos = {
            0: (50, 52), 1: (50, 92), 2: (50, 140), 3: (50, 180),
            4: (210, 50), 5: (210, 95), 6: (210, 140), 7: (210, 185),
            8: (375, 72), 9: (375, 122), 10: (375, 174),
        }
        names = {
            0: "eyeL", 1: "eyeR", 2: "earL", 3: "earR",
            4: "h4", 5: "h5", 6: "h6", 7: "h7",
            8: "motL", 9: "motR", 10: "VOC",
        }
        a = sim.agents[0]
        for s in a.synapses:
            x1, y1 = pos[s.pre]; x2, y2 = pos[s.post]
            if s.weight >= 0:
                t = min(1.0, s.weight / 950.0)
                col = _hex_mix((55, 80, 115), (255, 200, 65), t)
            else:
                t = min(1.0, abs(s.weight) / 600.0)
                col = _hex_mix((80, 65, 95), (255, 95, 110), t)
            c.create_line(x1, y1, x2, y2, fill=col, width=1 + int(2.6 * t))
        sp = set(a.last_spikes)
        for nid, (x, y) in pos.items():
            nw = a.neurons[nid]
            fill = "#333a4a" if nw.dead else ("#d99b26" if nid == 10 and a.calling_active else "#2a5d9a")
            c.create_oval(x - 15, y - 13, x + 15, y + 13, fill=fill,
                          outline="#ffffff" if nid in sp else "#8fa5c8", width=3 if nid in sp else 1)
            c.create_text(x, y, text=names[nid], fill="white", font=("Consolas", 7, "bold"))
        ws = weights_to_summary(sim.weights())
        tx = 425
        c.create_text(tx, 58, anchor="w", text=f"phototaxis_asym: {ws['phototaxis_asym_pA']:+.1f} pA", fill="#9fe8b5", font=MONO_FONT)
        c.create_text(tx, 86, anchor="w", text=f"phonotaxis_asym: {ws['phonotaxis_asym_pA']:+.1f} pA", fill="#7be8ff", font=MONO_FONT)
        c.create_text(tx, 114, anchor="w", text=f"eye -> vocal:    {ws['eye_to_vocal_pA']:+.1f} pA", fill="#ffe066", font=MONO_FONT)
        c.create_text(tx, 142, anchor="w", text=f"ear -> vocal:    {ws['ear_to_vocal_pA']:+.1f} pA", fill="#ffae8f", font=MONO_FONT)
        c.create_text(tx, 174, anchor="w", text=f"channel: {'ON' if sim.acoustic_enabled else 'MUTED'}  decoy={sim.decoy_call_mode}", fill="#dce8ff", font=MONO_FONT)
        c.create_text(tx, 196, anchor="w", text=f"ear_reverse={sim.ear_reverse}  policy={sim.policy}", fill="#dce8ff", font=MONO_FONT)

    def _update_narrator(self):
        if not hasattr(self, "narrator_text_var"):
            return
        res = narrate_pair(self.sim, lang=self.lang)
        fg, accent = TONE_COLORS.get(res["tone"], TONE_COLORS["calm"])
        self.narrator_text_var.set(res["text"])
        self.narrator_text_lbl.configure(fg=fg)
        self.narrator_frame.configure(highlightbackground=accent)

    def refresh(self):
        self._draw_map(); self._draw_trace(); self._draw_neural(); self._update_narrator()
        sim = self.sim
        s = sim.summary()
        ce = sim.closure_errors()
        mx = ce["historical_max_errors"]
        self._set_text(
            self.stats_text,
            f"STEP {sim.time} ({sim.time * sim.dt_ms:.0f} ms) · scenario={sim.scenario} · seed={sim.seed} · policy={sim.policy}\n"
            f"Distance A-B: {sim.distance_ab():.2f} cells · synergy(<= {sim.synergy_radius:.1f}): {sim.distance_ab() <= sim.synergy_radius} "
            f"(frac {s['synergy_fraction']:.3f}, lit {s['synergy_lit_fraction']:.3f})\n"
            f"Mean local light: A={s['agent_a']['mean_local_light']:.3f}  B={s['agent_b']['mean_local_light']:.3f}  "
            f"seeker={s['seeker_mean_light']:.3f}  pair={s['pair_mean_light']:.3f}\n"
            f"Vocal calls: total={s['pair_calls_emitted']}  P(call|bright)={s['pair_call_rate_bright']:.3f}  "
            f"P(call|dark)={s['pair_call_rate_dark']:.3f}  info_coupling={s['sender_info_coupling']:+.3f}\n"
            f"Pair net energy proxy: {s['pair_net_energy_proxy_AJ']:.1f} aJ  ·  alive={s['pair_alive_fraction']*100:.1f}%  "
            f"·  vocal_cost={s['pair_vocal_cost_AJ']:.0f} aJ\n"
            f"Closure cur/hist/ok: {ce['current_ok']}/{ce['historical_ok']}/{ce['ok']}  "
            f"worst={s['worst_closure_error']:.2e}  first_fail={ce['first_failure_step']}\n"
        )
        lines = []
        for a in sim.agents:
            r_pct = (a.plant_sugar / a.plant_cap * 100.0) if a.plant_cap > 0 else 0.0
            lines.append(
                f"=== Agent {a.label} ({'CALLING' if a.calling_active else 'silent'}, "
                f"{'DORMANT' if a.dormant else 'awake'}) ===\n"
                f"  pose=({a.x},{a.y}) H{a.heading}  action={a.last_action}  alive={a.alive_count()}/{a.n_neurons}\n"
                f"  local_light={a.last_local_light:.3f}  eye L/R={a.last_eye_l:.3f}/{a.last_eye_r:.3f}  "
                f"ear L/R={a.last_ear_l:.3f}/{a.last_ear_r:.3f}\n"
                f"  ATP={a.total_atp():.1f} aJ  reserve={a.plant_sugar:.2f}/{a.plant_cap:.1f} ({r_pct:.1f}%)  "
                f"P={a.ledger['P_total']:.3f} R={a.ledger['R_total']:.3f} calls={a.ledger['calls_emitted']}\n"
            )
        self._set_text(self.agent_text, "".join(lines))
        self._set_text(
            self.ledger_text,
            "=== Global Conservation Ledger (shared CO2/O2/env_sugar + dual ATP/work/charge) ===\n"
            f"CO2 sum={sum(sim.co2):.3f} (init {sim.initial_co2_total:.3f})  "
            f"O2 sum={sum(sim.o2):.3f} (init {sim.initial_o2_total:.3f})\n"
            f"Organic sugar={sim.organic_sugar():.3f} (init {sim.initial_organic_total:.3f})  "
            f"env_sugar sum={sum(sim.env_sugar):.3f}\n"
            f"Max errors: carbon={mx.get('carbon',0):.2e}  o2={mx.get('o2_invariant',0):.2e}  "
            f"atp_bal={mx.get('atp_balance',0):.2e}\n"
            f"            work_split={mx.get('work_split',0):.2e}  charge_split={mx.get('charge_split',0):.2e}  "
            f"e_res={mx.get('electrical_energy_residual_AJ',0):.2e}  nonneg={mx.get('nonnegative',0):.2e}\n"
            f"Boundary: {sim.cfg.get('claim_scope')}\n"
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._tick_id is not None:
            try:
                self.root.after_cancel(self._tick_id)
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 Dual-Godzilla social signaling Tk GUI")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.json"))
    ap.add_argument("--scenario", default="demo_social_duo", choices=list(SCENARIOS.keys()))
    ap.add_argument("--seed", type=int, default=6101)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--load", default=None)
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    args = ap.parse_args(argv)
    root = tk.Tk()
    if args.load:
        sim = DualSimulation.load(args.load)
        SocialApp(root, sim=sim, lang=args.lang)
    else:
        w = None
        if args.weights:
            data = json.loads(Path(args.weights).read_text(encoding="utf-8"))
            w = data.get("best_weights", data.get("weights"))
        SocialApp(root, cfg=load_config(args.config), seed=args.seed, weights=w,
                  scenario=args.scenario, lang=args.lang)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
