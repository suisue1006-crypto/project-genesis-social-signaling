"""Configuration loading, cloning, overrides, and validation for Phase 5."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "default.json"


def clone_config(cfg: dict) -> dict:
    return copy.deepcopy(cfg)


def load_config(path=None) -> dict:
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = copy.deepcopy(value)


def apply_overrides(base_cfg: dict, overrides: dict | None) -> dict:
    cfg = clone_config(base_cfg)
    if not overrides:
        return cfg
    for k, v in overrides.items():
        if "." in k:
            set_dotted(cfg, k, v)
        elif isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = apply_overrides(cfg[k], v)
        else:
            cfg[k] = copy.deepcopy(v)
    return cfg


def validate_config(cfg: dict) -> None:
    w = int(cfg["world"]["width"])
    h = int(cfg["world"]["height"])
    if w < 4 or h < 4:
        raise ValueError("world dimensions must be >= 4x4")
    if float(cfg["time"]["dt_ms"]) <= 0.0:
        raise ValueError("time.dt_ms must be > 0")
    if int(cfg["body"]["action_interval_steps"]) < 1:
        raise ValueError("body.action_interval_steps must be >= 1")
    if int(cfg["neuron"]["count"]) != 11:
        raise ValueError("Phase 5 AgentCore requires exactly 11 neurons (0-3 in, 4-7 hid, 8-10 out)")
    if float(cfg["vocal"]["acoustic_d_half"]) <= 0.0:
        raise ValueError("vocal.acoustic_d_half must be > 0")
    if float(cfg["cooperation"]["synergy_radius"]) < 0.0:
        raise ValueError("cooperation.synergy_radius must be >= 0")
    if float(cfg["cooperation"]["synergy_photo_multiplier"]) < 1.0:
        raise ValueError("cooperation.synergy_photo_multiplier must be >= 1.0")
