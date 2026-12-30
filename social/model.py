"""Phase 5 Dual-Godzilla Spiking Social Signaling core model.

Each creature (Agent A and Agent B) directly couples a photosynthetic cell (CO2/light ->
sugar reserve -> metabolic transfer -> O2 respiration -> ATP) to an 11-neuron / 28-synapse
conductance-based spiking neural network (`social/energy_neuron.py`, byte-identical to
Phase 4.1 RC1).

Strict isolation invariants:
- No sun coordinates, peer coordinates, or global maps ever enter eye/ear sensing, action
  decoding, or vocal decoding.
- Eyes read only local light at body-local left/right offsets.
- Ears read only local acoustic wave intensity at body-local left/right offsets.
- Global CO2/O2/env_sugar/ATP/work/charge conservation holds across both agents simultaneously.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
from pathlib import Path

from social.config import clone_config, validate_config
from social.energy_neuron import EnergyNeuron
from social.environment import acoustic_intensity, build_world_fields, compute_light, diffuse_array

# 0=N(0,-1), 1=E(1,0), 2=S(0,1), 3=W(-1,0)
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]

# Exact 14 mirror-symmetric gene pairs -> 28 synapses per agent.
# (name, (pre1, post1), (pre2, post2), signed)
GENE_PAIRS = [
    ("eye_ipsi_motor",   (0, 8),  (1, 9),  False),
    ("eye_contra_motor", (0, 9),  (1, 8),  False),
    ("ear_ipsi_motor",   (2, 8),  (3, 9),  False),
    ("ear_contra_motor", (2, 9),  (3, 8),  False),
    ("eye_to_vocal",     (0, 10), (1, 10), False),
    ("ear_to_vocal",     (2, 10), (3, 10), True),
    ("eye_ipsi_h1",      (0, 4),  (1, 5),  False),
    ("ear_ipsi_h1",      (2, 4),  (3, 5),  False),
    ("eye_ipsi_h2",      (0, 6),  (1, 7),  False),
    ("ear_ipsi_h2",      (2, 6),  (3, 7),  False),
    ("h1_ipsi_motor",    (4, 8),  (5, 9),  False),
    ("h2_ipsi_motor",    (6, 8),  (7, 9),  False),
    ("h1_to_vocal",      (4, 10), (5, 10), True),
    ("h2_to_vocal",      (6, 10), (7, 10), True),
]
GENOME_SIZE = len(GENE_PAIRS)  # 14

SYNAPSE_DEFS = []
for _gidx, (_gname, _p1, _p2, _signed) in enumerate(GENE_PAIRS):
    SYNAPSE_DEFS.append((_p1[0], _p1[1], _gidx, _gname, _signed))
    SYNAPSE_DEFS.append((_p2[0], _p2[1], _gidx, _gname, _signed))
NUM_SYNAPSES = len(SYNAPSE_DEFS)  # 28


def genome_bounds(cfg: dict):
    sc = cfg["synapse"]
    w_min_exc = float(sc.get("w_min_exc", 0.0))
    w_max_exc = float(sc.get("w_max_exc", 950.0))
    w_min_signed = float(sc.get("w_min_signed", -600.0))
    return [(w_min_signed if signed else w_min_exc, w_max_exc) for (_, _, _, signed) in GENE_PAIRS]


def clip_genome(genome: list, cfg: dict) -> list:
    bnds = genome_bounds(cfg)
    return [max(lo, min(hi, float(v))) for v, (lo, hi) in zip(genome, bnds)]


def genome_to_weights(genome: list) -> list:
    w = [0.0] * NUM_SYNAPSES
    for sid, (_pre, _post, gidx, _gname, _signed) in enumerate(SYNAPSE_DEFS):
        w[sid] = float(genome[gidx])
    return w


def weights_to_summary(weights: list) -> dict:
    by_pair = {}
    for sid, (pre, post, _gidx, _gname, _signed) in enumerate(SYNAPSE_DEFS):
        by_pair[(pre, post)] = float(weights[sid])
    photo_asym = 0.5 * ((by_pair[(0, 8)] - by_pair[(0, 9)]) + (by_pair[(1, 9)] - by_pair[(1, 8)]))
    phono_asym = 0.5 * ((by_pair[(2, 8)] - by_pair[(2, 9)]) + (by_pair[(3, 9)] - by_pair[(3, 8)]))
    eye_voc = 0.5 * (by_pair[(0, 10)] + by_pair[(1, 10)])
    ear_voc = 0.5 * (by_pair[(2, 10)] + by_pair[(3, 10)])
    return {
        "phototaxis_asym_pA": photo_asym,
        "phonotaxis_asym_pA": phono_asym,
        "eye_to_vocal_pA": eye_voc,
        "ear_to_vocal_pA": ear_voc,
    }


def initial_genome(cfg: dict) -> list:
    sc = cfg["synapse"]
    mean_exc = float(sc.get("w_init_mean_exc", 180.0))
    mean_sig = float(sc.get("w_init_mean_signed", 0.0))
    return clip_genome([mean_sig if signed else mean_exc for (_, _, _, signed) in GENE_PAIRS], cfg)


class Synapse:
    __slots__ = ("id", "pre", "post", "weight", "gene_idx", "name", "signed")

    def __init__(self, sid: int, pre: int, post: int, weight: float, gene_idx: int, name: str, signed: bool):
        self.id = sid
        self.pre = pre
        self.post = post
        self.weight = float(weight)
        self.gene_idx = gene_idx
        self.name = name
        self.signed = bool(signed)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "pre": self.pre, "post": self.post,
            "weight": self.weight, "gene_idx": self.gene_idx,
            "name": self.name, "signed": self.signed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Synapse":
        return cls(int(d["id"]), int(d["pre"]), int(d["post"]), float(d["weight"]),
                   int(d["gene_idx"]), str(d["name"]), bool(d["signed"]))


class NeuronWrap:
    def __init__(self, nid: int, role: str, sugar: float, atp_init: float, v0: float, params: dict, dt_ms: float):
        self.id = nid
        self.role = role
        self.sugar = float(sugar)
        self.dead = False
        self.death_time = None
        self.zero_atp_streak = 0
        self.death_residual_sugar = 0.0
        opts = {"params": dict(params), "dtMs": float(dt_ms), "v0": float(v0),
                "initialMetabolicAJ": float(atp_init)}
        self.neuron = EnergyNeuron(opts)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "role": self.role, "sugar": self.sugar,
            "dead": self.dead, "death_time": self.death_time,
            "zero_atp_streak": self.zero_atp_streak,
            "death_residual_sugar": self.death_residual_sugar,
            "neuron": self.neuron.to_snapshot(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NeuronWrap":
        obj = cls.__new__(cls)
        obj.id = int(d["id"])
        obj.role = str(d["role"])
        obj.sugar = float(d["sugar"])
        obj.dead = bool(d["dead"])
        obj.death_time = d["death_time"]
        obj.zero_atp_streak = int(d["zero_atp_streak"])
        obj.death_residual_sugar = float(d["death_residual_sugar"])
        obj.neuron = EnergyNeuron.from_snapshot(d["neuron"])
        return obj


class AgentCore:
    """One embodied virtual creature coupling a photosynthetic cell to 11 spiking neurons."""

    def __init__(self, agent_id: int, label: str, cfg: dict, start_pose: list, weights: list | None = None):
        self.id = int(agent_id)
        self.label = str(label)
        self.x = int(start_pose[0])
        self.y = int(start_pose[1])
        self.heading = int(start_pose[2]) % 4

        nc = cfg["neuron"]
        pc = cfg["plant"]
        dt_ms = float(cfg["time"]["dt_ms"])
        n_params = dict(nc["params"])
        n_params["dtMs"] = dt_ms
        self.n_neurons = int(nc["count"])  # 11
        self.plant_cap = float(pc["sugar_capacity"])
        self.plant_sugar = float(pc["initial_sugar"])
        self.dead_sugar_pool = 0.0
        self.neuron_sugar_cap = float(nc["sugar_capacity"])
        self.atp_capacity = float(n_params["metabolicCapacityAJ"])
        self.atp_yield = float(nc["energy_yield_aj_per_glucose"])

        roles = (["eye_l", "eye_r", "ear_l", "ear_r"]
                 + ["hidden"] * 4
                 + ["motor_l", "motor_r", "vocal"])
        self.neurons = [
            NeuronWrap(i, roles[i], float(nc["initial_sugar"]),
                       float(nc["initial_metabolic_aj"]), float(nc["initial_v_mV"]),
                       n_params, dt_ms)
            for i in range(self.n_neurons)
        ]

        init_w = genome_to_weights(initial_genome(cfg)) if weights is None else [float(v) for v in weights]
        if len(init_w) != NUM_SYNAPSES:
            raise ValueError(f"Expected {NUM_SYNAPSES} weights, got {len(init_w)}")
        self.synapses = [
            Synapse(sid, pre, post, init_w[sid], gidx, gname, signed)
            for sid, (pre, post, gidx, gname, signed) in enumerate(SYNAPSE_DEFS)
        ]
        self.incoming = [[] for _ in range(self.n_neurons)]
        self.outgoing = [[] for _ in range(self.n_neurons)]
        for s in self.synapses:
            self.incoming[s.post].append(s)
            self.outgoing[s.pre].append(s)

        self.syn_duration = max(1, int(cfg["synapse"].get("duration_steps", 2)))
        self.syn_active_until = [-1] * self.n_neurons
        self.cycle_spikes = [0] * self.n_neurons
        self.last_spikes = []
        self.last_action = "rest"
        self.last_action_requested = "rest"
        self.last_motor_blocked = False
        self.last_boundary_blocked = False
        self.calling_active = False
        self.last_call_step = None
        self.last_call_blocked_atp = False
        self.last_local_light = 0.0
        self.last_eye_l = 0.0
        self.last_eye_r = 0.0
        self.last_ear_l = 0.0
        self.last_ear_r = 0.0
        self.last_synergy = False

        self.dormant = False
        self.dormancy_low_streak = 0
        self.dormancy_entries = 0
        self.dormancy_wakes = 0
        self.dormancy_steps = 0

        # Cumulative per-agent accounting
        self.initial_organic = self.organic_sugar()
        self.initial_atp = self.total_atp()
        self.ledger = {
            "P_total": 0.0,
            "R_total": 0.0,
            "T_total": 0.0,
            "U_total": 0.0,
            "atp_generated_total": 0.0,
            "atp_accepted_total": 0.0,
            "atp_spilled_total": 0.0,
            "atp_spent_pump_total": 0.0,
            "eye_sensor_cost_AJ": 0.0,
            "ear_sensor_cost_AJ": 0.0,
            "motor_cost_AJ": 0.0,
            "vocal_cost_AJ": 0.0,
            "release_cost_AJ": 0.0,
            "wake_cost_AJ": 0.0,
            "motor_blocked_low_atp": 0,
            "vocal_blocked_low_atp": 0,
            "boundary_blocked": 0,
            "eye_work_AJ": 0.0,
            "ear_work_AJ": 0.0,
            "syn_work_AJ": 0.0,
            "eye_charge_fC": 0.0,
            "ear_charge_fC": 0.0,
            "syn_charge_fC": 0.0,
            "spikes_total": 0,
            "spikes_eye": 0,
            "spikes_ear": 0,
            "spikes_hidden": 0,
            "spikes_motor": 0,
            "spikes_vocal": 0,
            "actions_rest": 0,
            "actions_forward": 0,
            "actions_turn_left": 0,
            "actions_turn_right": 0,
            "action_cycles": 0,
            "calls_emitted": 0,
            "calls_bright": 0,
            "calls_dark": 0,
            "cycles_bright": 0,
            "cycles_dark": 0,
            "light_sum": 0.0,
            "synergy_steps": 0,
            "synergy_lit_steps": 0,
            "eye_active_steps": 0,
            "ear_active_steps": 0,
            "death_count": 0,
            "reserve_peak": self.plant_sugar,
        }

    def organic_sugar(self) -> float:
        return self.plant_sugar + sum(n.sugar for n in self.neurons if not n.dead) + self.dead_sugar_pool

    def total_atp(self) -> float:
        return sum(n.neuron._metabolicRemainingAJ for n in self.neurons if not n.dead)

    def net_energy_proxy(self) -> float:
        return self.total_atp() + self.atp_yield * (
            self.plant_sugar + sum(n.sugar for n in self.neurons if not n.dead)
        )

    def alive_count(self) -> int:
        return sum(1 for n in self.neurons if not n.dead)

    def weights(self) -> list:
        return [s.weight for s in self.synapses]

    def set_weights(self, weights: list) -> None:
        if len(weights) != NUM_SYNAPSES:
            raise ValueError(f"Expected {NUM_SYNAPSES} weights, got {len(weights)}")
        for s, w in zip(self.synapses, weights):
            s.weight = float(w)

    def sensor_cells(self, W: int, H: int):
        """Body-local left/right receptor cell coordinates (for both eyes and ears)."""
        lx, ly = DIRS[(self.heading + 3) % 4]
        rx, ry = DIRS[(self.heading + 1) % 4]
        lc = (max(0, min(W - 1, self.x + lx)), max(0, min(H - 1, self.y + ly)))
        rc = (max(0, min(W - 1, self.x + rx)), max(0, min(H - 1, self.y + ry)))
        return lc, rc

    def _deduct_atp(self, amount: float, cost_key: str) -> bool:
        """Pay an organism-level ATP cost proportionally across living neurons (all-or-nothing)."""
        amt = float(amount)
        if amt <= 0.0:
            return True
        live = [n for n in self.neurons if not n.dead]
        tot = sum(n.neuron._metabolicRemainingAJ for n in live)
        if tot + 1e-12 < amt:
            return False
        paid = 0.0
        for idx, n in enumerate(live):
            if idx == len(live) - 1:
                sh = amt - paid
            else:
                sh = amt * (n.neuron._metabolicRemainingAJ / tot)
            sh = max(0.0, min(n.neuron._metabolicRemainingAJ, sh))
            n.neuron._metabolicRemainingAJ -= sh
            n.neuron._ledger["metabolic"]["remainingAJ"] = n.neuron._metabolicRemainingAJ
            paid += sh
        if paid + 1e-9 < amt:
            rem = amt - paid
            for n in live:
                if rem <= 1e-12:
                    break
                take = min(rem, n.neuron._metabolicRemainingAJ)
                n.neuron._metabolicRemainingAJ -= take
                n.neuron._ledger["metabolic"]["remainingAJ"] = n.neuron._metabolicRemainingAJ
                paid += take
                rem -= take
        self.ledger[cost_key] += paid
        return True

    def _deduct_neuron_atp(self, n: NeuronWrap, amount: float, cost_key: str) -> bool:
        amt = float(amount)
        if n.dead:
            return False
        if amt <= 0.0:
            return True
        if n.neuron._metabolicRemainingAJ + 1e-12 < amt:
            return False
        sh = min(n.neuron._metabolicRemainingAJ, amt)
        n.neuron._metabolicRemainingAJ -= sh
        n.neuron._ledger["metabolic"]["remainingAJ"] = n.neuron._metabolicRemainingAJ
        self.ledger[cost_key] += sh
        return True

    def to_dict(self) -> dict:
        return {
            "id": self.id, "label": self.label,
            "x": self.x, "y": self.y, "heading": self.heading,
            "n_neurons": self.n_neurons,
            "plant_cap": self.plant_cap, "plant_sugar": self.plant_sugar,
            "dead_sugar_pool": self.dead_sugar_pool,
            "neuron_sugar_cap": self.neuron_sugar_cap,
            "atp_capacity": self.atp_capacity, "atp_yield": self.atp_yield,
            "syn_duration": self.syn_duration,
            "neurons": [n.to_dict() for n in self.neurons],
            "synapses": [s.to_dict() for s in self.synapses],
            "syn_active_until": list(self.syn_active_until),
            "cycle_spikes": list(self.cycle_spikes),
            "last_spikes": list(self.last_spikes),
            "last_action": self.last_action,
            "last_action_requested": self.last_action_requested,
            "last_motor_blocked": self.last_motor_blocked,
            "last_boundary_blocked": self.last_boundary_blocked,
            "calling_active": self.calling_active,
            "last_call_step": self.last_call_step,
            "last_call_blocked_atp": self.last_call_blocked_atp,
            "last_local_light": self.last_local_light,
            "last_eye_l": self.last_eye_l, "last_eye_r": self.last_eye_r,
            "last_ear_l": self.last_ear_l, "last_ear_r": self.last_ear_r,
            "last_synergy": self.last_synergy,
            "dormant": self.dormant,
            "dormancy_low_streak": self.dormancy_low_streak,
            "dormancy_entries": self.dormancy_entries,
            "dormancy_wakes": self.dormancy_wakes,
            "dormancy_steps": self.dormancy_steps,
            "initial_organic": self.initial_organic,
            "initial_atp": self.initial_atp,
            "ledger": dict(self.ledger),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AgentCore":
        obj = cls.__new__(cls)
        obj.id = int(d["id"])
        obj.label = str(d["label"])
        obj.x = int(d["x"]); obj.y = int(d["y"]); obj.heading = int(d["heading"]) % 4
        obj.n_neurons = int(d["n_neurons"])
        obj.plant_cap = float(d["plant_cap"]); obj.plant_sugar = float(d["plant_sugar"])
        obj.dead_sugar_pool = float(d["dead_sugar_pool"])
        obj.neuron_sugar_cap = float(d["neuron_sugar_cap"])
        obj.atp_capacity = float(d["atp_capacity"]); obj.atp_yield = float(d["atp_yield"])
        obj.syn_duration = int(d["syn_duration"])
        obj.neurons = [NeuronWrap.from_dict(nd) for nd in d["neurons"]]
        obj.synapses = [Synapse.from_dict(sd) for sd in d["synapses"]]
        obj.incoming = [[] for _ in range(obj.n_neurons)]
        obj.outgoing = [[] for _ in range(obj.n_neurons)]
        for s in obj.synapses:
            obj.incoming[s.post].append(s)
            obj.outgoing[s.pre].append(s)
        obj.syn_active_until = [int(v) for v in d["syn_active_until"]]
        obj.cycle_spikes = [int(v) for v in d["cycle_spikes"]]
        obj.last_spikes = [int(v) for v in d["last_spikes"]]
        obj.last_action = str(d["last_action"])
        obj.last_action_requested = str(d["last_action_requested"])
        obj.last_motor_blocked = bool(d["last_motor_blocked"])
        obj.last_boundary_blocked = bool(d["last_boundary_blocked"])
        obj.calling_active = bool(d["calling_active"])
        obj.last_call_step = d["last_call_step"]
        obj.last_call_blocked_atp = bool(d["last_call_blocked_atp"])
        obj.last_local_light = float(d["last_local_light"])
        obj.last_eye_l = float(d["last_eye_l"]); obj.last_eye_r = float(d["last_eye_r"])
        obj.last_ear_l = float(d["last_ear_l"]); obj.last_ear_r = float(d["last_ear_r"])
        obj.last_synergy = bool(d["last_synergy"])
        obj.dormant = bool(d["dormant"])
        obj.dormancy_low_streak = int(d["dormancy_low_streak"])
        obj.dormancy_entries = int(d["dormancy_entries"])
        obj.dormancy_wakes = int(d["dormancy_wakes"])
        obj.dormancy_steps = int(d["dormancy_steps"])
        obj.initial_organic = float(d["initial_organic"])
        obj.initial_atp = float(d["initial_atp"])
        obj.ledger = dict(d["ledger"])
        return obj


class DualSimulation:
    """Two-agent conserved simulation sharing CO2, O2, light, env_sugar, and acoustic field."""

    SAVE_FORMAT = "project_genesis_phase5_social_save_v1"

    def __init__(self, cfg: dict, weights: list | None = None, seed: int | None = None,
                 record_history: bool = True, scenario: str = "train_asymmetric"):
        validate_config(cfg)
        self.cfg = clone_config(cfg)
        self.seed = int(cfg.get("seed", 5101) if seed is None else seed)
        self.scenario = str(scenario)
        self.record_history = bool(record_history)
        self.meta = {"scenario": self.scenario, "base_config": clone_config(cfg)}

        wc = self.cfg["world"]
        self.W = int(wc["width"])
        self.H = int(wc["height"])
        self.diffusion_rate = float(wc.get("diffusion_rate", 0.08))
        self.dt_ms = float(self.cfg["time"]["dt_ms"])
        self.light_cfg = dict(self.cfg["light"])
        fields = build_world_fields(wc, self.cfg["environment"])
        self.base_light = fields["base_light"]
        self.co2 = fields["co2"]
        self.o2 = fields["o2"]
        self.env_sugar = fields["env_sugar"]

        pc = self.cfg["plant"]
        self.k_co2 = float(pc["co2_per_glucose"])
        self.k_o2 = float(pc["o2_per_glucose"])
        self.solo_photo_cap = float(pc["solo_photo_cap"])
        self.env_uptake_max = float(pc["env_sugar_uptake_max_per_step"])

        cc = self.cfg["cooperation"]
        self.synergy_radius = float(cc["synergy_radius"])
        self.synergy_mult = float(cc["synergy_photo_multiplier"])

        tc = self.cfg["transport"]
        self.connected = bool(tc.get("connected", True))
        self.channel_max = float(tc["sugar_channel_max_per_step"])
        self.atp_eff = float(tc["atp_transport_efficiency"])

        nc = self.cfg["neuron"]
        self.max_resp = float(nc["max_resp_glucose_per_step"])
        self.demand_resp = bool(nc.get("demand_respiration", True))
        self.resp_target_frac = float(nc.get("respiration_atp_target_fraction", 0.85))
        self.death_zero_steps = nc.get("death_zero_atp_steps", 25)
        self.release_cost = float(self.cfg["synapse"].get("release_cost_AJ", 8.0))

        sc = self.cfg["sensors"]
        self.eye_gain = float(sc["eye_gain_pA"])
        self.ear_gain = float(sc["ear_gain_pA"])
        self.eye_cost = float(sc["eye_sensor_cost_AJ"])
        self.ear_cost = float(sc["ear_sensor_cost_AJ"])
        self.eye_reverse = bool(sc.get("eye_reverse", False))
        self.ear_reverse = bool(sc.get("ear_reverse", False))

        vc = self.cfg["vocal"]
        self.acoustic_enabled = bool(vc.get("acoustic_channel_enabled", True))
        self.vocal_threshold = int(vc.get("vocal_spike_threshold", 1))
        self.vocal_cost = float(vc.get("vocal_cost_AJ", 120.0))
        self.acoustic_amp = float(vc.get("acoustic_amplitude", 1.0))
        self.acoustic_d_half = float(vc.get("acoustic_d_half", 4.5))
        self.decoy_call_mode = bool(vc.get("decoy_call_mode", False))
        self.decoy_x = int(vc.get("decoy_x", 14))
        self.decoy_y = int(vc.get("decoy_y", 1))

        bc = self.cfg["body"]
        self.action_interval = max(1, int(bc.get("action_interval_steps", 10)))
        self.motor_cost = float(bc.get("motor_cost_AJ", 100.0))
        self.policy = str(bc.get("policy", "neural"))
        self.finder_agent = int(bc.get("finder_agent", 0))

        dc = self.cfg["dormancy"]
        self.dormancy_enabled = bool(dc.get("enabled", True))
        self.dorm_enter_frac = float(dc.get("enter_reserve_fraction", 0.08))
        self.dorm_enter_streak = int(dc.get("enter_streak_steps", 10))
        self.dorm_wake_light = float(dc.get("wake_light_threshold", 0.25))
        self.dorm_wake_cost = float(dc.get("wake_cost_AJ", 400.0))
        self.dorm_sensor_gain_scale = float(dc.get("sensor_gain_scale", 0.25))
        self.dorm_sensor_cost_scale = float(dc.get("sensor_cost_scale", 0.20))
        self.dorm_pump_scale = float(dc.get("pump_scale", 0.25))

        self.tol = float(self.cfg.get("closure_tolerance", 1e-6))

        start_a = bc.get("start_a", [4, 6, 1])
        start_b = bc.get("start_b", [12, 6, 3])
        self.agents = [
            AgentCore(0, "A", self.cfg, start_a, weights=weights),
            AgentCore(1, "B", self.cfg, start_b, weights=weights),
        ]

        self.initial_co2_total = sum(self.co2)
        self.initial_o2_total = sum(self.o2)
        self.initial_organic_total = self.organic_sugar()
        self.time = 0
        self.history = []
        self.dist_sum = 0.0
        self.synergy_steps = 0
        self.synergy_lit_steps = 0
        self.max_errors = {}
        self.nonfinite_keys = []
        self.first_failure_step = None
        self.current_closure_ok = True
        self.historical_closure_ok = True
        self.active_wave_events = []  # observer-only ring positions for GUI

    def idx(self, x: int, y: int) -> int:
        return int(y) * self.W + int(x)

    def organic_sugar(self) -> float:
        return sum(self.env_sugar) + sum(a.organic_sugar() for a in self.agents)

    def sun_position(self, t: int | None = None):
        t = self.time if t is None else int(t)
        return sun_position_env(self.light_cfg, t)

    def light_field(self, t: int | None = None):
        t = self.time if t is None else int(t)
        return compute_light(self.light_cfg, self.base_light, self.W, self.H, t)

    def distance_ab(self) -> float:
        a, b = self.agents[0], self.agents[1]
        return math.hypot(a.x - b.x, a.y - b.y)

    def set_weights(self, weights: list) -> None:
        for a in self.agents:
            a.set_weights(weights)

    def weights(self) -> list:
        return self.agents[0].weights()

    def _move_agent(self, a: AgentCore, action: str) -> bool:
        """Apply steer_and_step kinematics. Returns True if forward move was blocked by boundary."""
        if action == "rest":
            return False
        if action == "turn_left":
            a.heading = (a.heading + 3) % 4
        elif action == "turn_right":
            a.heading = (a.heading + 1) % 4
        # All non-rest actions step forward one cell along the updated heading.
        dx, dy = DIRS[a.heading]
        nx, ny = a.x + dx, a.y + dy
        if 0 <= nx < self.W and 0 <= ny < self.H:
            a.x, a.y = nx, ny
            return False
        return True

    def _record_errors(self, step_idx: int, errs: dict) -> None:
        for k, v in errs.items():
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            if not ok:
                if k not in self.nonfinite_keys:
                    self.nonfinite_keys.append(k)
                self.max_errors[k] = float("inf")
                if self.first_failure_step is None:
                    self.first_failure_step = int(step_idx)
                continue
            fv = float(v)
            if fv > self.max_errors.get(k, 0.0):
                self.max_errors[k] = fv
            if fv > self.tol and self.first_failure_step is None:
                self.first_failure_step = int(step_idx)
        self.current_closure_ok = all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) <= self.tol
            for v in errs.values()
        )
        self.historical_closure_ok = (
            not self.nonfinite_keys
            and self.first_failure_step is None
            and all(math.isfinite(float(v)) and float(v) <= self.tol for v in self.max_errors.values())
        )

    def _compute_closure_errors(self) -> dict:
        org = self.organic_sugar()
        carbon_err = abs((sum(self.co2) + self.k_co2 * org) - (self.initial_co2_total + self.k_co2 * self.initial_organic_total))
        o2_err = abs((sum(self.o2) - self.k_o2 * org) - (self.initial_o2_total - self.k_o2 * self.initial_organic_total))

        atp_err = 0.0
        work_err = 0.0
        charge_split_err = 0.0
        charge_res_err = 0.0
        energy_res_err = 0.0
        nonneg_err = 0.0
        coupling_err = 0.0

        for a in self.agents:
            led = a.ledger
            rem = a.total_atp()
            bal = (
                a.initial_atp + led["atp_accepted_total"] - led["atp_spent_pump_total"]
                - led["eye_sensor_cost_AJ"] - led["ear_sensor_cost_AJ"]
                - led["motor_cost_AJ"] - led["vocal_cost_AJ"]
                - led["release_cost_AJ"] - led["wake_cost_AJ"] - rem
            )
            atp_err = max(atp_err, abs(bal))
            c_err = led["atp_generated_total"] - (led["atp_accepted_total"] + led["atp_spilled_total"])
            coupling_err = max(coupling_err, abs(c_err))

            v_work = 0.0; v_charge = 0.0; c_res = 0.0; e_res = 0.0
            for nw in a.neurons:
                nl = nw.neuron._ledger
                v_work += nl["energy"]["externalWorkAJ"]
                v_charge += nl["charge"]["injectedFC"]
                c_res = max(c_res, abs(nl["charge"]["maxAbsResidualFC"]))
                e_res = max(e_res, abs(nl["energy"]["maxAbsResidualAJ"]))
                if nw.sugar < -1e-12 or nw.neuron._metabolicRemainingAJ < -1e-12:
                    nonneg_err = max(nonneg_err, abs(min(nw.sugar, nw.neuron._metabolicRemainingAJ)))
            if a.plant_sugar < -1e-12:
                nonneg_err = max(nonneg_err, abs(a.plant_sugar))
            work_err = max(work_err, abs((led["eye_work_AJ"] + led["ear_work_AJ"] + led["syn_work_AJ"]) - v_work))
            charge_split_err = max(charge_split_err, abs((led["eye_charge_fC"] + led["ear_charge_fC"] + led["syn_charge_fC"]) - v_charge))
            charge_res_err = max(charge_res_err, c_res)
            energy_res_err = max(energy_res_err, e_res)

        for arr in (self.co2, self.o2, self.env_sugar):
            mn = min(arr)
            if mn < -1e-12:
                nonneg_err = max(nonneg_err, abs(mn))

        return {
            "carbon": carbon_err,
            "o2_invariant": o2_err,
            "atp_balance": atp_err,
            "coupling": coupling_err,
            "work_split": work_err,
            "charge_split": charge_split_err,
            "charge_residual_FC": charge_res_err,
            "electrical_energy_residual_AJ": energy_res_err,
            "nonnegative": nonneg_err,
        }

    def closure_errors(self) -> dict:
        errs = self._compute_closure_errors()
        cur_ok = all(math.isfinite(float(v)) and float(v) <= self.tol for v in errs.values())
        hist_ok = self.historical_closure_ok and not self.nonfinite_keys
        return {
            "current": errs,
            "historical_max_errors": dict(self.max_errors),
            "current_ok": cur_ok,
            "historical_ok": hist_ok,
            "ok": cur_ok and hist_ok,
            "first_failure_step": self.first_failure_step,
        }

    def step(self) -> dict:
        t = self.time
        W, H = self.W, self.H
        light_arr, _sun = self.light_field(t)
        is_action_step = ((t % self.action_interval) == (self.action_interval - 1))

        dist_ab = self.distance_ab()
        synergy = dist_ab <= self.synergy_radius
        self.dist_sum += dist_ab
        if synergy:
            self.synergy_steps += 1

        # Snapshot pre-step acoustic emissions (strictly causal: peer hears calls emitted in prev cycle)
        call_sources = {}
        for a in self.agents:
            if self.acoustic_enabled and a.calling_active:
                if self.decoy_call_mode:
                    call_sources[1 - a.id] = (self.decoy_x, self.decoy_y)
                else:
                    call_sources[1 - a.id] = (a.x, a.y)
        self.active_wave_events = [
            {"from": a.id, "x": (self.decoy_x if self.decoy_call_mode else a.x),
             "y": (self.decoy_y if self.decoy_call_mode else a.y)}
            for a in self.agents if self.acoustic_enabled and a.calling_active
        ]

        # Snapshot opening shared cell stocks
        opening_co2 = {self.idx(a.x, a.y): self.co2[self.idx(a.x, a.y)] for a in self.agents}
        opening_o2 = {self.idx(a.x, a.y): self.o2[self.idx(a.x, a.y)] for a in self.agents}
        opening_sugar = {self.idx(a.x, a.y): self.env_sugar[self.idx(a.x, a.y)] for a in self.agents}

        # Precompute per-agent local readings & requests (opening-stock coupled)
        local_lights = []
        p_reqs = []
        u_reqs = []
        r_req_lists = []
        t_actual_lists = []
        dorm_events = ["none", "none"]

        for ai, a in enumerate(self.agents):
            bi = self.idx(a.x, a.y)
            loc_l = float(light_arr[bi])
            local_lights.append(loc_l)
            a.last_local_light = loc_l
            a.last_synergy = synergy
            a.ledger["light_sum"] += loc_l
            if synergy:
                a.ledger["synergy_steps"] += 1
                if loc_l >= 0.35:
                    a.ledger["synergy_lit_steps"] += 1

            # Dormancy transitions
            r_frac = (a.plant_sugar / a.plant_cap) if a.plant_cap > 0 else 0.0
            if self.dormancy_enabled:
                if a.dormant:
                    if loc_l >= self.dorm_wake_light and a.alive_count() > 0:
                        if a._deduct_atp(self.dorm_wake_cost, "wake_cost_AJ"):
                            a.dormant = False
                            a.dormancy_low_streak = 0
                            a.dormancy_wakes += 1
                            dorm_events[ai] = "wake"
                else:
                    if r_frac < self.dorm_enter_frac:
                        a.dormancy_low_streak += 1
                    else:
                        a.dormancy_low_streak = 0
                    if a.dormancy_low_streak >= self.dorm_enter_streak:
                        a.dormant = True
                        a.dormancy_low_streak = 0
                        a.dormancy_entries += 1
                        a.calling_active = False
                        dorm_events[ai] = "enter"

            # Photosynthesis & env sugar uptake requests (opening reserve)
            space0 = max(0.0, a.plant_cap - a.plant_sugar)
            photo_cap = self.solo_photo_cap * (self.synergy_mult if synergy else 1.0)
            p_req = min(photo_cap * loc_l, space0) if loc_l > 0.0 else 0.0
            u_req = min(self.env_uptake_max, max(0.0, space0 - p_req)) if self.env_uptake_max > 0.0 else 0.0
            p_reqs.append(max(0.0, p_req))
            u_reqs.append(max(0.0, u_req))

            # Plant -> neuron sugar transfer (from opening plant sugar)
            t_req = []
            for nw in a.neurons:
                if not nw.dead and self.connected:
                    room = max(0.0, a.neuron_sugar_cap - nw.sugar)
                    t_req.append(min(self.channel_max, room))
                else:
                    t_req.append(0.0)
            t_sum = sum(t_req)
            f_t = min(1.0, max(0.0, a.plant_sugar) / t_sum) if t_sum > 0.0 else 0.0
            t_actual_lists.append([r * f_t for r in t_req])

            # Respiration requests (from opening neuron sugar)
            atp_target = a.atp_capacity * self.resp_target_frac
            r_list = []
            for nw in a.neurons:
                if nw.dead:
                    r_list.append(0.0)
                    continue
                cap_s = min(max(0.0, nw.sugar), self.max_resp)
                if self.demand_resp:
                    need_aj = max(0.0, atp_target - nw.neuron._metabolicRemainingAJ)
                    by_need = need_aj / max(1e-9, a.atp_yield * self.atp_eff)
                    r_list.append(min(cap_s, by_need))
                else:
                    r_list.append(cap_s)
            r_req_lists.append(r_list)

        # Shared cell-level proportional scaling for CO2 (photosynthesis), env_sugar (uptake), O2 (respiration)
        cell_p_tot = {}
        cell_u_tot = {}
        cell_r_tot = {}
        for ai, a in enumerate(self.agents):
            bi = self.idx(a.x, a.y)
            cell_p_tot[bi] = cell_p_tot.get(bi, 0.0) + p_reqs[ai]
            cell_u_tot[bi] = cell_u_tot.get(bi, 0.0) + u_reqs[ai]
            cell_r_tot[bi] = cell_r_tot.get(bi, 0.0) + sum(r_req_lists[ai])

        P_actual = [0.0, 0.0]
        U_actual = [0.0, 0.0]
        R_lists = [[], []]
        for ai, a in enumerate(self.agents):
            bi = self.idx(a.x, a.y)
            ptot = cell_p_tot[bi]
            fp = min(1.0, max(0.0, opening_co2[bi]) / (self.k_co2 * ptot)) if ptot > 0.0 else 0.0
            P_actual[ai] = p_reqs[ai] * fp

            utot = cell_u_tot[bi]
            fu = min(1.0, max(0.0, opening_sugar[bi]) / utot) if utot > 0.0 else 0.0
            U_actual[ai] = u_reqs[ai] * fu

            rtot = cell_r_tot[bi]
            fr = min(1.0, max(0.0, opening_o2[bi]) / (self.k_o2 * rtot)) if rtot > 0.0 else 0.0
            R_lists[ai] = [r * fr for r in r_req_lists[ai]]

        # Settle shared field stocks atomically per cell
        for bi in set(opening_co2.keys()):
            p_sum = sum(P_actual[ai] for ai, a in enumerate(self.agents) if self.idx(a.x, a.y) == bi)
            u_sum = sum(U_actual[ai] for ai, a in enumerate(self.agents) if self.idx(a.x, a.y) == bi)
            r_sum = sum(sum(R_lists[ai]) for ai, a in enumerate(self.agents) if self.idx(a.x, a.y) == bi)
            self.co2[bi] = max(0.0, opening_co2[bi] - self.k_co2 * p_sum + self.k_co2 * r_sum)
            self.o2[bi] = max(0.0, opening_o2[bi] + self.k_o2 * p_sum - self.k_o2 * r_sum)
            self.env_sugar[bi] = max(0.0, opening_sugar[bi] - u_sum)

        if synergy and any(loc_l >= 0.35 for loc_l in local_lights):
            self.synergy_lit_steps += 1

        # Step each agent's metabolism, sensors, spiking network, motor & vocal outputs
        for ai, a in enumerate(self.agents):
            led = a.ledger
            t_act = t_actual_lists[ai]
            r_act = R_lists[ai]
            T_sum = sum(t_act)
            R_sum = sum(r_act)
            a.plant_sugar = max(0.0, a.plant_sugar + P_actual[ai] + U_actual[ai] - T_sum)
            if a.plant_sugar > led["reserve_peak"]:
                led["reserve_peak"] = a.plant_sugar
            led["P_total"] += P_actual[ai]
            led["U_total"] += U_actual[ai]
            led["T_total"] += T_sum
            led["R_total"] += R_sum
            if a.dormant:
                a.dormancy_steps += 1

            # Local sensors (strictly body-local cells; NO sun/peer coords read)
            lc, rc = a.sensor_cells(W, H)
            raw_eye_l = float(light_arr[self.idx(lc[0], lc[1])])
            raw_eye_r = float(light_arr[self.idx(rc[0], rc[1])])
            eff_eye_l, eff_eye_r = (raw_eye_r, raw_eye_l) if self.eye_reverse else (raw_eye_l, raw_eye_r)

            src = call_sources.get(a.id)
            if src is not None:
                raw_ear_l = acoustic_intensity(lc[0], lc[1], src[0], src[1], self.acoustic_amp, self.acoustic_d_half)
                raw_ear_r = acoustic_intensity(rc[0], rc[1], src[0], src[1], self.acoustic_amp, self.acoustic_d_half)
            else:
                raw_ear_l = 0.0
                raw_ear_r = 0.0
            eff_ear_l, eff_ear_r = (raw_ear_r, raw_ear_l) if self.ear_reverse else (raw_ear_l, raw_ear_r)

            a.last_eye_l = raw_eye_l; a.last_eye_r = raw_eye_r
            a.last_ear_l = raw_ear_l; a.last_ear_r = raw_ear_r

            # Pay sensor costs
            cost_scale = self.dorm_sensor_cost_scale if a.dormant else 1.0
            gain_scale = self.dorm_sensor_gain_scale if a.dormant else 1.0
            eye_active = a._deduct_atp(self.eye_cost * cost_scale, "eye_sensor_cost_AJ")
            ear_active = (raw_ear_l > 0.0 or raw_ear_r > 0.0) and a._deduct_atp(self.ear_cost * cost_scale, "ear_sensor_cost_AJ")
            if eye_active:
                led["eye_active_steps"] += 1
            if ear_active:
                led["ear_active_steps"] += 1

            # Synaptic currents from active presynaptic spikes
            syn_curr = [0.0] * a.n_neurons
            for s in a.synapses:
                if a.syn_active_until[s.pre] >= t and not a.neurons[s.pre].dead and not a.neurons[s.post].dead:
                    syn_curr[s.post] += s.weight

            # Step all 11 EnergyNeurons
            pump_orig = a.neurons[0].neuron.params["pumpRateCyclesPerMs"] if a.dormant else None
            spikes_now = []
            for nid, nw in enumerate(a.neurons):
                if nw.dead:
                    continue
                nw.sugar = max(0.0, nw.sugar + t_act[nid] - r_act[nid])
                atp_gen = r_act[nid] * a.atp_yield
                led["atp_generated_total"] += atp_gen

                eye_i = 0.0
                ear_i = 0.0
                if eye_active and nid == 0:
                    eye_i = self.eye_gain * gain_scale * eff_eye_l
                elif eye_active and nid == 1:
                    eye_i = self.eye_gain * gain_scale * eff_eye_r
                elif ear_active and nid == 2:
                    ear_i = self.ear_gain * gain_scale * eff_ear_l
                elif ear_active and nid == 3:
                    ear_i = self.ear_gain * gain_scale * eff_ear_r
                syn_i = syn_curr[nid]
                tot_i = eye_i + ear_i + syn_i

                if a.dormant:
                    nw.neuron.params["pumpRateCyclesPerMs"] = pump_orig * self.dorm_pump_scale
                res = nw.neuron.step({"currentPA": tot_i, "metabolicSupplyAJ": atp_gen * self.atp_eff}, self.dt_ms)
                if a.dormant:
                    nw.neuron.params["pumpRateCyclesPerMs"] = pump_orig

                last = nw.neuron._ledger["lastStep"]
                led["atp_accepted_total"] += last["acceptedSupplyAJ"]
                led["atp_spilled_total"] += last["spilledSupplyAJ"]
                led["atp_spent_pump_total"] += last["metabolicSpentAJ"]

                if abs(tot_i) > 1e-18:
                    w_ext = last["energy"]["externalWorkAJ"]
                    q_ext = last["charge"]["injectedFC"]
                    f_eye = eye_i / tot_i
                    f_ear = ear_i / tot_i
                    f_syn = syn_i / tot_i
                    led["eye_work_AJ"] += w_ext * f_eye
                    led["ear_work_AJ"] += w_ext * f_ear
                    led["syn_work_AJ"] += w_ext * f_syn
                    led["eye_charge_fC"] += q_ext * f_eye
                    led["ear_charge_fC"] += q_ext * f_ear
                    led["syn_charge_fC"] += q_ext * f_syn

                if res["spiked"]:
                    spikes_now.append(nid)
                    a.cycle_spikes[nid] += 1
                    led["spikes_total"] += 1
                    if nid in (0, 1):
                        led["spikes_eye"] += 1
                    elif nid in (2, 3):
                        led["spikes_ear"] += 1
                    elif nid in (4, 5, 6, 7):
                        led["spikes_hidden"] += 1
                    elif nid in (8, 9):
                        led["spikes_motor"] += 1
                    else:
                        led["spikes_vocal"] += 1
                    # Charge presynaptic spike release cost (paid from spiking neuron if affordable)
                    if a.outgoing[nid] and self.release_cost > 0.0:
                        if a._deduct_neuron_atp(nw, self.release_cost, "release_cost_AJ"):
                            a.syn_active_until[nid] = t + a.syn_duration - 1

            a.last_spikes = spikes_now

            # Action & vocalization decoding at end of each K-ms cycle
            if is_action_step:
                led["action_cycles"] += 1
                loc_l = local_lights[ai]
                is_bright = loc_l >= 0.40
                is_dark = loc_l < 0.10
                if is_bright:
                    led["cycles_bright"] += 1
                elif is_dark:
                    led["cycles_dark"] += 1

                if a.dormant or a.alive_count() == 0:
                    req_act = "rest"
                    act_app = "rest"
                    a.last_motor_blocked = False
                    a.last_boundary_blocked = False
                    a.calling_active = False
                    a.last_call_blocked_atp = False
                elif self.policy == "handcrafted_social":
                    # Non-learning upper bound: steer by eye if light gradient visible, else steer by ear
                    if max(eff_eye_l, eff_eye_r) >= 0.08 and abs(eff_eye_l - eff_eye_r) >= 0.015:
                        req_act = "turn_left" if eff_eye_l > eff_eye_r else "turn_right"
                    elif max(eff_ear_l, eff_ear_r) >= 0.05 and abs(eff_ear_l - eff_ear_r) >= 0.01:
                        req_act = "turn_left" if eff_ear_l > eff_ear_r else "turn_right"
                    elif max(eff_ear_l, eff_ear_r) >= 0.05 and max(eff_ear_l, eff_ear_r) < 0.72:
                        req_act = "forward"
                    elif max(eff_eye_l, eff_eye_r) >= 0.25:
                        req_act = "forward" if loc_l < 0.72 else "rest"
                    else:
                        req_act = "rest"
                    want_call = (loc_l >= 0.45 and max(eff_ear_l, eff_ear_r) < 0.75)
                    if req_act == "rest":
                        act_app = "rest"
                        a.last_motor_blocked = False
                        a.last_boundary_blocked = False
                    elif a._deduct_atp(self.motor_cost, "motor_cost_AJ"):
                        act_app = req_act
                        a.last_motor_blocked = False
                        a.last_boundary_blocked = self._move_agent(a, act_app)
                        if a.last_boundary_blocked:
                            led["boundary_blocked"] += 1
                    else:
                        act_app = "rest"
                        a.last_motor_blocked = True
                        a.last_boundary_blocked = False
                        led["motor_blocked_low_atp"] += 1
                    if want_call:
                        if a._deduct_atp(self.vocal_cost, "vocal_cost_AJ"):
                            a.calling_active = True
                            a.last_call_step = t
                            a.last_call_blocked_atp = False
                            led["calls_emitted"] += 1
                            if is_bright:
                                led["calls_bright"] += 1
                            elif is_dark:
                                led["calls_dark"] += 1
                        else:
                            a.calling_active = False
                            a.last_call_blocked_atp = True
                            led["vocal_blocked_low_atp"] += 1
                    else:
                        a.calling_active = False
                        a.last_call_blocked_atp = False
                else:
                    s8 = a.cycle_spikes[8]
                    s9 = a.cycle_spikes[9]
                    s10 = a.cycle_spikes[10]
                    if s8 > s9:
                        req_act = "turn_left"
                    elif s9 > s8:
                        req_act = "turn_right"
                    elif s8 > 0:
                        req_act = "forward"
                    else:
                        req_act = "rest"

                    if req_act == "rest":
                        act_app = "rest"
                        a.last_motor_blocked = False
                        a.last_boundary_blocked = False
                    elif a._deduct_atp(self.motor_cost, "motor_cost_AJ"):
                        act_app = req_act
                        a.last_motor_blocked = False
                        a.last_boundary_blocked = self._move_agent(a, act_app)
                        if a.last_boundary_blocked:
                            led["boundary_blocked"] += 1
                    else:
                        act_app = "rest"
                        a.last_motor_blocked = True
                        a.last_boundary_blocked = False
                        led["motor_blocked_low_atp"] += 1

                    # Vocal emission (purely from output neuron 10 spikes; charged to ATP)
                    if s10 >= self.vocal_threshold:
                        if a._deduct_atp(self.vocal_cost, "vocal_cost_AJ"):
                            a.calling_active = True
                            a.last_call_step = t
                            a.last_call_blocked_atp = False
                            led["calls_emitted"] += 1
                            if is_bright:
                                led["calls_bright"] += 1
                            elif is_dark:
                                led["calls_dark"] += 1
                        else:
                            a.calling_active = False
                            a.last_call_blocked_atp = True
                            led["vocal_blocked_low_atp"] += 1
                    else:
                        a.calling_active = False
                        a.last_call_blocked_atp = False

                a.last_action_requested = req_act
                a.last_action = act_app
                led["actions_" + act_app] += 1
                a.cycle_spikes = [0] * a.n_neurons

            # Death check
            for nw in a.neurons:
                if nw.dead:
                    continue
                if nw.neuron._metabolicRemainingAJ <= 1e-9:
                    nw.zero_atp_streak += 1
                else:
                    nw.zero_atp_streak = 0
                if self.death_zero_steps is not None and nw.zero_atp_streak >= int(self.death_zero_steps):
                    nw.dead = True
                    nw.death_time = t
                    nw.death_residual_sugar = nw.sugar
                    a.dead_sugar_pool += nw.sugar
                    nw.sugar = 0.0
                    led["death_count"] += 1

        # Conservative field diffusion
        diffuse_array(self.co2, W, H, self.diffusion_rate)
        diffuse_array(self.o2, W, H, self.diffusion_rate)
        diffuse_array(self.env_sugar, W, H, self.diffusion_rate)

        self.time += 1
        errs = self._compute_closure_errors()
        self._record_errors(self.time, errs)

        row = {
            "step": t,
            "dist_ab": dist_ab,
            "synergy": bool(synergy),
            "agents": [
                {
                    "x": a.x, "y": a.y, "heading": a.heading,
                    "local_light": a.last_local_light,
                    "eye_l": a.last_eye_l, "eye_r": a.last_eye_r,
                    "ear_l": a.last_ear_l, "ear_r": a.last_ear_r,
                    "action": a.last_action,
                    "calling": bool(a.calling_active),
                    "dormant": bool(a.dormant),
                    "dormancy_event": dorm_events[ai],
                    "motor_blocked": bool(a.last_motor_blocked),
                    "boundary_blocked": bool(a.last_boundary_blocked),
                    "atp": a.total_atp(),
                    "reserve": a.plant_sugar,
                    "alive": a.alive_count(),
                }
                for ai, a in enumerate(self.agents)
            ],
        }
        if self.record_history:
            self.history.append(row)
        return row

    def run(self, steps: int) -> dict:
        for _ in range(int(steps)):
            self.step()
        return self.summary()

    def summary(self) -> dict:
        steps = max(1, self.time)
        finder_id = 0 if self.finder_agent == 0 else 1
        seeker_id = 1 - finder_id
        fa, sa = self.agents[finder_id], self.agents[seeker_id]

        def _agent_metrics(a: AgentCore) -> dict:
            led = a.ledger
            cb = led["cycles_bright"]
            cd = led["cycles_dark"]
            cr_b = (led["calls_bright"] / cb) if cb > 0 else 0.0
            cr_d = (led["calls_dark"] / cd) if cd > 0 else 0.0
            return {
                "mean_local_light": led["light_sum"] / steps,
                "alive_neurons": a.alive_count(),
                "alive_fraction": a.alive_count() / a.n_neurons,
                "net_energy_proxy_AJ": a.net_energy_proxy(),
                "atp_total_AJ": a.total_atp(),
                "reserve_sugar": a.plant_sugar,
                "calls_emitted": led["calls_emitted"],
                "call_rate_total": led["calls_emitted"] / max(1, led["action_cycles"]),
                "call_rate_bright": cr_b,
                "call_rate_dark": cr_d,
                "cycles_bright": cb,
                "cycles_dark": cd,
                "sender_info_coupling": cr_b - cr_d,
                "vocal_cost_AJ": led["vocal_cost_AJ"],
                "dormancy_steps": a.dormancy_steps,
                "spikes_total": led["spikes_total"],
                "spikes_vocal": led["spikes_vocal"],
            }

        ma = _agent_metrics(self.agents[0])
        mb = _agent_metrics(self.agents[1])
        m_finder = ma if finder_id == 0 else mb
        m_seeker = mb if finder_id == 0 else ma

        # Pair sender info coupling pooled across both agents (counts-weighted)
        cb_tot = self.agents[0].ledger["cycles_bright"] + self.agents[1].ledger["cycles_bright"]
        cd_tot = self.agents[0].ledger["cycles_dark"] + self.agents[1].ledger["cycles_dark"]
        calls_b_tot = self.agents[0].ledger["calls_bright"] + self.agents[1].ledger["calls_bright"]
        calls_d_tot = self.agents[0].ledger["calls_dark"] + self.agents[1].ledger["calls_dark"]
        cr_b_pair = (calls_b_tot / cb_tot) if cb_tot > 0 else 0.0
        cr_d_pair = (calls_d_tot / cd_tot) if cd_tot > 0 else 0.0
        pair_cycles = max(1, self.agents[0].ledger["action_cycles"] + self.agents[1].ledger["action_cycles"])
        pair_calls = self.agents[0].ledger["calls_emitted"] + self.agents[1].ledger["calls_emitted"]

        w_sum = weights_to_summary(self.weights())
        ce = self.closure_errors()
        worst_err = max(ce["historical_max_errors"].values()) if ce["historical_max_errors"] else 0.0

        pair_net = ma["net_energy_proxy_AJ"] + mb["net_energy_proxy_AJ"]
        pair_alive = 0.5 * (ma["alive_fraction"] + mb["alive_fraction"])
        fitness = 0.5 * (pair_net / 1e6) + 0.5 * pair_alive

        return {
            "steps": self.time,
            "scenario": self.scenario,
            "policy": self.policy,
            "finder_agent": finder_id,
            "seeker_agent": seeker_id,
            "finder_mean_light": m_finder["mean_local_light"],
            "seeker_mean_light": m_seeker["mean_local_light"],
            "pair_mean_light": 0.5 * (ma["mean_local_light"] + mb["mean_local_light"]),
            "synergy_fraction": self.synergy_steps / steps,
            "synergy_lit_fraction": self.synergy_lit_steps / steps,
            "mean_dist_ab": self.dist_sum / steps,
            "pair_net_energy_proxy_AJ": pair_net,
            "pair_alive_fraction": pair_alive,
            "fitness_endogenous": fitness,
            "pair_calls_emitted": pair_calls,
            "pair_call_rate_total": pair_calls / pair_cycles,
            "pair_call_rate_bright": cr_b_pair,
            "pair_call_rate_dark": cr_d_pair,
            "sender_info_coupling": cr_b_pair - cr_d_pair,
            "finder_sender_info_coupling": m_finder["sender_info_coupling"],
            "pair_vocal_cost_AJ": ma["vocal_cost_AJ"] + mb["vocal_cost_AJ"],
            "phototaxis_asym_pA": w_sum["phototaxis_asym_pA"],
            "phonotaxis_asym_pA": w_sum["phonotaxis_asym_pA"],
            "eye_to_vocal_pA": w_sum["eye_to_vocal_pA"],
            "ear_to_vocal_pA": w_sum["ear_to_vocal_pA"],
            "current_closure_ok": ce["current_ok"],
            "historical_closure_ok": ce["historical_ok"],
            "closure_ok": ce["ok"],
            "worst_closure_error": worst_err,
            "first_failure_step": ce["first_failure_step"],
            "agent_a": ma,
            "agent_b": mb,
        }

    def state_hash(self) -> str:
        payload = json.dumps(self.to_dict(include_history=False), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self, include_history: bool = True) -> dict:
        return {
            "format": self.SAVE_FORMAT,
            "cfg": clone_config(self.cfg),
            "meta": copy.deepcopy(self.meta),
            "seed": self.seed,
            "scenario": self.scenario,
            "time": self.time,
            "W": self.W, "H": self.H,
            "base_light": list(self.base_light),
            "co2": list(self.co2),
            "o2": list(self.o2),
            "env_sugar": list(self.env_sugar),
            "initial_co2_total": self.initial_co2_total,
            "initial_o2_total": self.initial_o2_total,
            "initial_organic_total": self.initial_organic_total,
            "dist_sum": self.dist_sum,
            "synergy_steps": self.synergy_steps,
            "synergy_lit_steps": self.synergy_lit_steps,
            "max_errors": dict(self.max_errors),
            "nonfinite_keys": list(self.nonfinite_keys),
            "first_failure_step": self.first_failure_step,
            "current_closure_ok": self.current_closure_ok,
            "historical_closure_ok": self.historical_closure_ok,
            "active_wave_events": copy.deepcopy(self.active_wave_events),
            "agents": [a.to_dict() for a in self.agents],
            "history": copy.deepcopy(self.history) if include_history else [],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DualSimulation":
        if d.get("format") != cls.SAVE_FORMAT:
            raise ValueError(f"Unsupported save format: {d.get('format')}")
        obj = cls(d["cfg"], seed=int(d["seed"]), record_history=True, scenario=str(d.get("scenario", "demo_social_duo")))
        obj.meta = copy.deepcopy(d.get("meta", {}))
        obj.time = int(d["time"])
        obj.base_light = [float(v) for v in d["base_light"]]
        obj.co2 = [float(v) for v in d["co2"]]
        obj.o2 = [float(v) for v in d["o2"]]
        obj.env_sugar = [float(v) for v in d["env_sugar"]]
        obj.initial_co2_total = float(d["initial_co2_total"])
        obj.initial_o2_total = float(d["initial_o2_total"])
        obj.initial_organic_total = float(d["initial_organic_total"])
        obj.dist_sum = float(d["dist_sum"])
        obj.synergy_steps = int(d["synergy_steps"])
        obj.synergy_lit_steps = int(d["synergy_lit_steps"])
        obj.max_errors = dict(d["max_errors"])
        obj.nonfinite_keys = list(d["nonfinite_keys"])
        obj.first_failure_step = d["first_failure_step"]
        obj.current_closure_ok = bool(d["current_closure_ok"])
        obj.historical_closure_ok = bool(d["historical_closure_ok"])
        obj.active_wave_events = copy.deepcopy(d.get("active_wave_events", []))
        obj.agents = [AgentCore.from_dict(ad) for ad in d["agents"]]
        obj.history = copy.deepcopy(d.get("history", []))
        return obj

    def save(self, path, include_history: bool = True) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(self.to_dict(include_history=include_history), separators=(",", ":")).encode("utf-8")
        if p.suffix == ".gz":
            with gzip.open(p, "wb") as f:
                f.write(raw)
        else:
            p.write_bytes(raw)
        return p

    @classmethod
    def load(cls, path) -> "DualSimulation":
        p = Path(path)
        if p.suffix == ".gz":
            with gzip.open(p, "rb") as f:
                d = json.loads(f.read().decode("utf-8"))
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(d)


def sun_position_env(light_cfg: dict, t: int):
    from social.environment import sun_position as _sp
    return _sp(light_cfg, t)
