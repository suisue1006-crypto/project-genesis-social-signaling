"""Endogenous (mu + lambda) Evolution Strategy for Phase 5 Dual-Godzilla signaling.

Fitness uses ONLY endogenous metabolic survival and energy proxy:
    fitness = 0.5 * (pair_net_energy_proxy_AJ / 1e6) + 0.5 * pair_alive_fraction
Never rewards calling, distance, or light directly.
"""
from __future__ import annotations

import random

from social.config import apply_overrides
from social.model import (
    DualSimulation,
    GENOME_SIZE,
    clip_genome,
    genome_bounds,
    genome_to_weights,
    initial_genome,
    weights_to_summary,
)


def _train_episodes(base_cfg: dict):
    """Four balanced diagonal off-axis training episodes (A/B finder, L/R ear turns required)."""
    ep0 = apply_overrides(base_cfg, {
        "light.sun_motion": "fixed",
        "light.sun_x": 4.0, "light.sun_y": 4.0,
        "body.start_a": [5, 5, 1], "body.start_b": [11, 9, 0],
        "body.finder_agent": 0,
        "vocal.decoy_x": 14, "vocal.decoy_y": 1,
    })
    ep1 = apply_overrides(base_cfg, {
        "light.sun_motion": "fixed",
        "light.sun_x": 11.0, "light.sun_y": 4.0,
        "body.start_a": [4, 9, 0], "body.start_b": [10, 5, 3],
        "body.finder_agent": 1,
        "vocal.decoy_x": 1, "vocal.decoy_y": 1,
    })
    ep2 = apply_overrides(base_cfg, {
        "light.sun_motion": "fixed",
        "light.sun_x": 4.0, "light.sun_y": 8.0,
        "body.start_a": [5, 7, 0], "body.start_b": [12, 3, 2],
        "body.finder_agent": 0,
        "vocal.decoy_x": 14, "vocal.decoy_y": 10,
    })
    ep3 = apply_overrides(base_cfg, {
        "light.sun_motion": "fixed",
        "light.sun_x": 11.0, "light.sun_y": 8.0,
        "body.start_a": [3, 3, 2], "body.start_b": [10, 7, 0],
        "body.finder_agent": 1,
        "vocal.decoy_x": 1, "vocal.decoy_y": 10,
    })
    return [ep0, ep1, ep2, ep3]


def evaluate_genome(genome: list, episodes: list, steps: int, seed: int) -> dict:
    w = genome_to_weights(genome)
    fits = []
    seeker_lights = []
    synergies = []
    couplings = []
    closure_ok = True
    worst_err = 0.0
    for ei, ep_cfg in enumerate(episodes):
        sim = DualSimulation(ep_cfg, weights=w, seed=seed * 10 + ei, record_history=False, scenario="train_asymmetric")
        s = sim.run(steps)
        fits.append(s["fitness_endogenous"])
        seeker_lights.append(s["seeker_mean_light"])
        synergies.append(s["synergy_fraction"])
        couplings.append(s["sender_info_coupling"])
        closure_ok = closure_ok and bool(s["closure_ok"])
        worst_err = max(worst_err, float(s["worst_closure_error"]))
    n = len(episodes)
    return {
        "fitness": sum(fits) / n,
        "seeker_mean_light": sum(seeker_lights) / n,
        "synergy_fraction": sum(synergies) / n,
        "sender_info_coupling": sum(couplings) / n,
        "closure_ok": closure_ok,
        "worst_closure_error": worst_err,
    }


def evolve_pair(base_cfg: dict, seed: int, overrides: dict | None = None) -> dict:
    """Run deterministic (mu + lambda) ES over the 14 mirror-symmetric synaptic genes."""
    cfg = apply_overrides(base_cfg, overrides)
    ec = cfg["evolution"]
    pop_size = max(4, int(ec.get("pop_size", 18)))
    n_parents = max(2, min(pop_size // 2, int(ec.get("n_parents", 5))))
    n_immigrants = max(0, min(pop_size - 2, int(ec.get("n_immigrants", 2))))
    generations = max(1, int(ec.get("generations", 30)))
    ep_steps = int(ec.get("episode_steps", 240))
    sigma = float(ec.get("init_sigma", 260.0))
    sigma_decay = float(ec.get("sigma_decay", 0.95))
    min_sigma = float(ec.get("min_sigma", 35.0))
    bnds = genome_bounds(cfg)

    rng = random.Random(int(seed))
    episodes = _train_episodes(cfg)

    base_g = initial_genome(cfg)
    population = [list(base_g)]
    for _ in range(pop_size - 1):
        cand = [v + rng.gauss(0.0, sigma) for v in base_g]
        population.append(clip_genome(cand, cfg))

    trace = []
    best_entry = None
    all_closure_ok = True
    worst_err = 0.0

    for gen in range(generations):
        scored = []
        for idx, g in enumerate(population):
            ev = evaluate_genome(g, episodes, ep_steps, seed + gen * 100 + idx)
            all_closure_ok = all_closure_ok and ev["closure_ok"]
            worst_err = max(worst_err, ev["worst_closure_error"])
            scored.append((ev["fitness"], idx, g, ev))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top_fit, _, top_g, top_ev = scored[0]
        mean_fit = sum(x[0] for x in scored) / len(scored)
        ws = weights_to_summary(genome_to_weights(top_g))
        trace.append({
            "gen": gen,
            "sigma": sigma,
            "best_fitness": top_fit,
            "mean_fitness": mean_fit,
            "seeker_mean_light": top_ev["seeker_mean_light"],
            "synergy_fraction": top_ev["synergy_fraction"],
            "sender_info_coupling": top_ev["sender_info_coupling"],
            "phototaxis_asym_pA": ws["phototaxis_asym_pA"],
            "phonotaxis_asym_pA": ws["phonotaxis_asym_pA"],
            "eye_to_vocal_pA": ws["eye_to_vocal_pA"],
            "ear_to_vocal_pA": ws["ear_to_vocal_pA"],
            "closure_ok": top_ev["closure_ok"],
        })
        if best_entry is None or top_fit > best_entry["fitness"]:
            best_entry = {
                "fitness": top_fit,
                "genome": list(top_g),
                "eval": dict(top_ev),
                "weights_summary": dict(ws),
            }

        # Reproduce next generation via elitism + uniform random immigrants + crossover/mutation
        parents = [x[2] for x in scored[:n_parents]]
        next_pop = [list(parents[0]), list(parents[1])]
        for _ in range(n_immigrants):
            next_pop.append([rng.uniform(lo, hi) for lo, hi in bnds])
        while len(next_pop) < pop_size:
            p1 = parents[rng.randrange(n_parents)]
            p2 = parents[rng.randrange(n_parents)]
            child = []
            for j in range(GENOME_SIZE):
                base_val = p1[j] if rng.random() < 0.5 else p2[j]
                child.append(base_val + rng.gauss(0.0, sigma))
            next_pop.append(clip_genome(child, cfg))
        population = next_pop
        sigma = max(min_sigma, sigma * sigma_decay)

    best_w = genome_to_weights(best_entry["genome"])
    return {
        "seed": int(seed),
        "best_fitness": best_entry["fitness"],
        "best_genome": best_entry["genome"],
        "best_weights": best_w,
        "best_weights_summary": best_entry["weights_summary"],
        "best_train_eval": best_entry["eval"],
        "trace": trace,
        "all_closure_ok": all_closure_ok,
        "worst_closure_error": worst_err,
    }
