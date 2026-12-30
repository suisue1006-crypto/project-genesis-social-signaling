"""Spatial 2D environment fields, light/sun, and inverse-square acoustic field for Phase 5.

IMPORTANT ISOLATION: sun coordinates and peer coordinates are environment/observer state ONLY.
Agent neural controllers receive only local light sampled at eye_L/eye_R and local acoustic
intensity sampled at ear_L/ear_R — never sun coordinates, peer coordinates, or global maps.
"""
from __future__ import annotations

import math


def _gauss(x: float, y: float, cx: float, cy: float, sigma: float) -> float:
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    return math.exp(-d2 / (2.0 * sigma * sigma))


def acoustic_intensity(cx: float, cy: float, src_x: float, src_y: float,
                       amplitude: float = 1.0, d_half: float = 4.5) -> float:
    """Smooth physical inverse-square attenuation of a call wave at cell (cx, cy)."""
    dh = max(1e-6, float(d_half))
    d2 = (float(cx) - float(src_x)) ** 2 + (float(cy) - float(src_y)) ** 2
    return float(amplitude) / (1.0 + d2 / (dh * dh))


def build_world_fields(world_cfg: dict, env_cfg: dict) -> dict:
    """Build deterministic initial CO2, O2, env_sugar, and ambient base light arrays."""
    W, H = int(world_cfg["width"]), int(world_cfg["height"])
    ambient = float(env_cfg.get("ambient_light", 0.02))
    co2_base = float(env_cfg.get("initial_co2", 140.0))
    o2_base = float(env_cfg.get("initial_o2", 140.0))
    sugar_base = float(env_cfg.get("env_sugar_base", 0.25))
    co2, o2, sugar, base_light = [], [], [], []
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    for y in range(H):
        for x in range(W):
            nx = (x - cx) / max(1.0, cx)
            ny = (y - cy) / max(1.0, cy)
            base_light.append(max(0.0, min(0.5, ambient)))
            co2.append(max(1.0, co2_base + 6.0 * math.sin(0.5 * y + 0.3 * x) + 4.0 * nx))
            o2.append(max(1.0, o2_base - 5.0 * math.cos(0.4 * x - 0.3 * y) - 3.0 * ny))
            sugar.append(max(0.0, sugar_base))
    return {"base_light": base_light, "co2": co2, "o2": o2, "env_sugar": sugar}


def sun_position(light_cfg: dict, t: int):
    """Environment/observer-only: sun location (float grid coords) at step t."""
    if not bool(light_cfg.get("enabled", True)) or not bool(light_cfg.get("sun_enabled", True)):
        return None
    motion = str(light_cfg.get("sun_motion", "fixed"))
    if motion == "circle":
        period = max(1, int(light_cfg.get("sun_period_steps", 1200)))
        phase = 2.0 * math.pi * (t / period + float(light_cfg.get("sun_phase", 0.0)))
        r = float(light_cfg.get("sun_orbit_radius", 4.0))
        return (
            float(light_cfg.get("sun_cx", 7.5)) + r * math.cos(phase),
            float(light_cfg.get("sun_cy", 5.5)) + r * math.sin(phase),
        )
    if motion == "jump":
        jump_step = int(light_cfg.get("sun_jump_step", 150))
        if t < jump_step:
            return float(light_cfg.get("sun_x", 3.0)), float(light_cfg.get("sun_y", 3.0))
        return float(light_cfg.get("sun_x2", 12.0)), float(light_cfg.get("sun_y2", 8.0))
    return float(light_cfg.get("sun_x", 4.0)), float(light_cfg.get("sun_y", 6.0))


def compute_light(light_cfg: dict, base_light: list, W: int, H: int, t: int):
    """Compute local light array and observer-only sun position for step t."""
    if not bool(light_cfg.get("enabled", True)):
        return [0.0] * (W * H), None
    sun = sun_position(light_cfg, t)
    amp = float(light_cfg.get("sun_amplitude", 0.90))
    sigma = max(1e-6, float(light_cfg.get("sun_sigma", 2.0)))
    peak = float(light_cfg.get("peak", 1.0))
    out = [0.0] * (W * H)
    for y in range(H):
        for x in range(W):
            i = y * W + x
            v = float(base_light[i])
            if sun is not None:
                sx, sy = sun
                v += amp * _gauss(x, y, sx, sy, sigma)
            out[i] = max(0.0, min(peak, v))
    return out, sun


def diffuse_array(arr: list, W: int, H: int, rate: float) -> None:
    """Conservative pairwise diffusion of a flat grid array (symmetric exchanges)."""
    if rate <= 0.0:
        return
    r = float(rate)
    for y in range(H):
        for x in range(W):
            i = y * W + x
            if x + 1 < W:
                j = i + 1
                d = r * (arr[i] - arr[j])
                arr[i] -= d
                arr[j] += d
            if y + 1 < H:
                j = i + W
                d = r * (arr[i] - arr[j])
                arr[i] -= d
                arr[j] += d
