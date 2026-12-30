"""Multiprocessing experiment runner with certification and provenance for Phase 5."""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from social import __version__
from social.config import apply_overrides, clone_config
from social.evolution import evolve_pair
from social.model import DualSimulation, genome_to_weights, initial_genome
from social.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_norm_json(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _source_sha256_map() -> dict:
    sdir = ROOT / "social"
    return {p.name: _sha256_file(p) for p in sorted(sdir.glob("*.py"))}


def _run_seed_bundle(args_tuple):
    spec, seed = args_tuple
    base_cfg = spec["base_config"]
    eval_horizon = int(spec["eval_horizon"])
    held_out = list(spec["held_out_scenarios"])
    groups = list(spec["groups"])

    t0 = time.perf_counter()
    ev_sound = evolve_pair(base_cfg, seed=int(seed), overrides={})
    ev_nosound = evolve_pair(base_cfg, seed=int(seed), overrides={"vocal.acoustic_channel_enabled": False})
    w_evolved = ev_sound["best_weights"]
    w_nosound = ev_nosound["best_weights"]
    w_random = genome_to_weights(initial_genome(base_cfg))

    rows = []
    for g in groups:
        gname = g["name"]
        src = g.get("weights_source", "evolved")
        if src == "evolved":
            w = w_evolved
        elif src == "evolved_no_sound":
            w = w_nosound
        elif src == "random":
            w = w_random
        else:
            w = w_evolved
        extra = g.get("overrides", {})
        for scen in held_out:
            sc_ov = SCENARIOS.get(scen, {})
            cfg = apply_overrides(base_cfg, sc_ov)
            cfg = apply_overrides(cfg, extra)
            run_id = f"{gname}__{scen}__seed{seed}"
            sim = DualSimulation(cfg, weights=w, seed=int(seed), record_history=False, scenario=scen)
            s = sim.run(eval_horizon)
            ok = bool(s["closure_ok"])
            rows.append({
                "run_id": run_id,
                "group": gname,
                "scenario": scen,
                "seed": int(seed),
                "status": "ok" if ok else "closure_error",
                "steps": s["steps"],
                "closure_ok": ok,
                "current_closure_ok": bool(s["current_closure_ok"]),
                "historical_closure_ok": bool(s["historical_closure_ok"]),
                "worst_closure_error": float(s["worst_closure_error"]),
                "seeker_mean_light": float(s["seeker_mean_light"]),
                "finder_mean_light": float(s["finder_mean_light"]),
                "pair_mean_light": float(s["pair_mean_light"]),
                "synergy_fraction": float(s["synergy_fraction"]),
                "synergy_lit_fraction": float(s["synergy_lit_fraction"]),
                "mean_dist_ab": float(s["mean_dist_ab"]),
                "pair_net_energy_proxy_AJ": float(s["pair_net_energy_proxy_AJ"]),
                "pair_alive_fraction": float(s["pair_alive_fraction"]),
                "fitness_endogenous": float(s["fitness_endogenous"]),
                "pair_calls_emitted": int(s["pair_calls_emitted"]),
                "pair_call_rate_total": float(s["pair_call_rate_total"]),
                "pair_call_rate_bright": float(s["pair_call_rate_bright"]),
                "pair_call_rate_dark": float(s["pair_call_rate_dark"]),
                "sender_info_coupling": float(s["sender_info_coupling"]),
                "finder_sender_info_coupling": float(s["finder_sender_info_coupling"]),
                "pair_vocal_cost_AJ": float(s["pair_vocal_cost_AJ"]),
                "phototaxis_asym_pA": float(s["phototaxis_asym_pA"]),
                "phonotaxis_asym_pA": float(s["phonotaxis_asym_pA"]),
                "eye_to_vocal_pA": float(s["eye_to_vocal_pA"]),
                "ear_to_vocal_pA": float(s["ear_to_vocal_pA"]),
            })

    elapsed = time.perf_counter() - t0
    return {
        "seed": int(seed),
        "elapsed_sec": elapsed,
        "rows": rows,
        "evolved": {
            "best_fitness": ev_sound["best_fitness"],
            "best_genome": ev_sound["best_genome"],
            "best_weights": ev_sound["best_weights"],
            "best_weights_summary": ev_sound["best_weights_summary"],
            "best_train_eval": ev_sound["best_train_eval"],
            "all_closure_ok": ev_sound["all_closure_ok"],
            "worst_closure_error": ev_sound["worst_closure_error"],
            "trace": ev_sound["trace"],
        },
        "evolved_no_sound": {
            "best_fitness": ev_nosound["best_fitness"],
            "best_genome": ev_nosound["best_genome"],
            "best_weights": ev_nosound["best_weights"],
            "best_weights_summary": ev_nosound["best_weights_summary"],
            "best_train_eval": ev_nosound["best_train_eval"],
            "all_closure_ok": ev_nosound["all_closure_ok"],
            "worst_closure_error": ev_nosound["worst_closure_error"],
            "trace": ev_nosound["trace"],
        },
    }


def run_spec(spec: dict, out_dir, workers: int = 1, config_path: str | None = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w_dir = out / "weights"
    t_dir = out / "traces"
    w_dir.mkdir(parents=True, exist_ok=True)
    t_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in spec["seeds"]]
    groups = list(spec["groups"])
    held_out = list(spec["held_out_scenarios"])
    expected_runs = len(seeds) * len(groups) * len(held_out)

    started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()

    bundles = []
    if int(workers) > 1 and len(seeds) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_run_seed_bundle, (spec, s)) for s in seeds]
            for fut in as_completed(futs):
                bundles.append(fut.result())
    else:
        for s in seeds:
            bundles.append(_run_seed_bundle((spec, s)))
    bundles.sort(key=lambda b: b["seed"])

    all_rows = []
    evo_closure_ok = True
    evo_worst_err = 0.0
    train_records = []
    for b in bundles:
        s = b["seed"]
        all_rows.extend(b["rows"])
        for key in ("evolved", "evolved_no_sound"):
            rec = b[key]
            evo_closure_ok = evo_closure_ok and bool(rec["all_closure_ok"])
            evo_worst_err = max(evo_worst_err, float(rec["worst_closure_error"]))
            (w_dir / f"{key}_seed{s}.json").write_text(
                json.dumps({
                    "seed": s, "group": key,
                    "best_fitness": rec["best_fitness"],
                    "best_genome": rec["best_genome"],
                    "best_weights": rec["best_weights"],
                    "best_weights_summary": rec["best_weights_summary"],
                    "best_train_eval": rec["best_train_eval"],
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            (t_dir / f"{key}_seed{s}_trace.json").write_text(
                json.dumps(rec["trace"], indent=2) + "\n",
                encoding="utf-8",
            )
            train_records.append({
                "seed": s, "group": key,
                "best_fitness": rec["best_fitness"],
                "train_seeker_light": rec["best_train_eval"]["seeker_mean_light"],
                "train_synergy": rec["best_train_eval"]["synergy_fraction"],
                "train_coupling": rec["best_train_eval"]["sender_info_coupling"],
                **rec["best_weights_summary"],
            })

    # Write summary.csv
    if all_rows:
        cols = list(all_rows[0].keys())
        with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(all_rows)
    if train_records:
        with (out / "evolution_summary.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(train_records[0].keys()))
            wr.writeheader()
            wr.writerows(train_records)

    (out / "config_snapshot.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    ok_runs = sum(1 for r in all_rows if r["status"] == "ok")
    err_ids = [r["run_id"] for r in all_rows if r["status"] != "ok"]
    uniq_ids = len({r["run_id"] for r in all_rows}) == len(all_rows)
    all_cur = all(r["current_closure_ok"] for r in all_rows)
    all_hist = all(r["historical_closure_ok"] for r in all_rows)
    worst_eval_err = max((float(r["worst_closure_error"]) for r in all_rows), default=0.0)
    certified = (
        len(all_rows) == expected_runs
        and uniq_ids
        and ok_runs == expected_runs
        and all_cur and all_hist and evo_closure_ok
    )

    elapsed = time.perf_counter() - t0
    finished = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "stage": spec.get("stage", "phase5_social"),
        "protocol_version": spec.get("protocol_version", "v1"),
        "config_path": str(config_path) if config_path else "",
        "config_sha256_normalized": _sha256_norm_json(spec),
        "config_sha256_file_bytes": _sha256_file(Path(config_path)) if config_path and Path(config_path).exists() else "",
        "source_sha256": _source_sha256_map(),
        "social_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "workers": int(workers),
        "seeds": seeds,
        "held_out_scenarios": held_out,
        "groups": [g["name"] for g in groups],
        "certification": {
            "expected_runs": expected_runs,
            "executed_runs": len(all_rows),
            "unique_run_ids": uniq_ids,
            "ok_runs": ok_runs,
            "error_runs": len(err_ids),
            "error_run_ids": err_ids,
            "all_current_closure_ok": all_cur,
            "all_historical_closure_ok": all_hist,
            "evolution_all_closure_ok": evo_closure_ok,
            "worst_eval_closure_error": worst_eval_err,
            "worst_evolution_closure_error": evo_worst_err,
            "certified": certified,
        },
        "started_utc": started,
        "finished_utc": finished,
        "elapsed_sec": elapsed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, all_rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 dual-Godzilla social signaling experiment runner")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.config).read_text(encoding="utf-8"))
    manifest, _ = run_spec(spec, args.out, workers=args.workers, config_path=args.config)
    c = manifest["certification"]
    print(f"done stage={manifest['stage']} runs={c['executed_runs']}/{c['expected_runs']} "
          f"ok={c['ok_runs']} certified={c['certified']} "
          f"worst_eval_err={c['worst_eval_closure_error']:.3e} "
          f"worst_evo_err={c['worst_evolution_closure_error']:.3e} "
          f"elapsed={manifest['elapsed_sec']:.2f}s")
    return 0 if c["certified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
