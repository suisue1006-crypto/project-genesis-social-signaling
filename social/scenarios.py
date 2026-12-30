"""Scenario definitions for Phase 5 Dual-Godzilla Spiking Social Signaling."""
from __future__ import annotations

from social.config import apply_overrides

SCENARIO_DESCRIPTIONS = {
    "train_asymmetric": "Training: static compact sun; finder starts near sun, seeker starts in dark (balanced A/B across episodes).",
    "unseen_dark_left": "Held-out: sun at (12,3), finder B near (11,4), dark seeker A at (2,9).",
    "unseen_dark_right": "Held-out: sun at (3,9), finder A near (4,8), dark seeker B at (13,2).",
    "unseen_moving_sun": "Held-out: compact moving sun (period 1200 steps), partners start on opposite sides.",
    "unseen_north_south": "Held-out: vertical axis — sun at (8,2), finder A near (7,3) facing south, dark seeker B at (8,10) facing east.",
    "demo_social_duo": "Interactive demo: slowly orbiting sun (period 1400), A starts near light, B starts in dark.",
}

SCENARIOS = {
    "train_asymmetric": {
        "light.sun_motion": "fixed",
        "light.sun_x": 4.0,
        "light.sun_y": 6.0,
        "body.start_a": [4, 6, 1],
        "body.start_b": [12, 6, 3],
        "body.finder_agent": 0,
        "vocal.decoy_x": 14,
        "vocal.decoy_y": 1,
    },
    "unseen_dark_left": {
        "light.sun_motion": "fixed",
        "light.sun_x": 12.0,
        "light.sun_y": 3.0,
        "body.start_a": [2, 9, 0],
        "body.start_b": [11, 4, 2],
        "body.finder_agent": 1,
        "vocal.decoy_x": 1,
        "vocal.decoy_y": 1,
    },
    "unseen_dark_right": {
        "light.sun_motion": "fixed",
        "light.sun_x": 3.0,
        "light.sun_y": 9.0,
        "body.start_a": [4, 8, 1],
        "body.start_b": [13, 2, 2],
        "body.finder_agent": 0,
        "vocal.decoy_x": 14,
        "vocal.decoy_y": 10,
    },
    "unseen_moving_sun": {
        "light.sun_motion": "circle",
        "light.sun_cx": 7.5,
        "light.sun_cy": 5.5,
        "light.sun_orbit_radius": 4.5,
        "light.sun_period_steps": 1200.0,
        "light.sun_phase": 0.0,
        "body.start_a": [3, 6, 0],
        "body.start_b": [12, 6, 2],
        "body.finder_agent": 1,
        "vocal.decoy_x": 1,
        "vocal.decoy_y": 10,
    },
    "unseen_north_south": {
        "light.sun_motion": "fixed",
        "light.sun_x": 8.0,
        "light.sun_y": 2.0,
        "body.start_a": [7, 3, 2],
        "body.start_b": [8, 10, 1],
        "body.finder_agent": 0,
        "vocal.decoy_x": 1,
        "vocal.decoy_y": 10,
    },
    "demo_social_duo": {
        "light.sun_motion": "circle",
        "light.sun_cx": 7.5,
        "light.sun_cy": 5.5,
        "light.sun_orbit_radius": 4.0,
        "light.sun_period_steps": 1400.0,
        "light.sun_phase": 0.5,
        "body.start_a": [4, 5, 1],
        "body.start_b": [12, 6, 3],
        "body.finder_agent": 0,
        "vocal.decoy_x": 14,
        "vocal.decoy_y": 1,
    },
}

__all__ = ["SCENARIOS", "SCENARIO_DESCRIPTIONS", "apply_overrides"]
