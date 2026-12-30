"""Statistical analysis (exact sign test & Student-t 95% CI) for Phase 5."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

# Two-sided exact Student-t critical values t_{0.975, df}
T_CRIT_975 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
}


def exact_sign_test_p(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n <= 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def mean_sd_ci(vals: list) -> dict:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    m = sum(vals) / n
    if n < 2:
        return {"n": n, "mean": m, "sd": 0.0, "ci_low": m, "ci_high": m}
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(max(0.0, var))
    t = T_CRIT_975.get(n - 1, 1.959964)
    half = t * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "ci_low": m - half, "ci_high": m + half}


PRIMARY_METRICS = [
    ("seeker_mean_light", "Held-out seeker mean local light"),
    ("synergy_fraction", "Held-out cooperative synergy fraction (dist<=3)"),
    ("pair_net_energy_proxy_AJ", "Held-out pair net energy proxy (aJ)"),
    ("pair_alive_fraction", "Held-out pair neuron survival fraction"),
    ("sender_info_coupling", "Sender info coupling P(call|bright)-P(call|dark)"),
    ("phonotaxis_asym_pA", "Ear-to-motor phonotaxis asymmetry (pA)"),
    ("phototaxis_asym_pA", "Eye-to-motor phototaxis asymmetry (pA)"),
    ("eye_to_vocal_pA", "Eye-to-vocal synaptic weight (pA)"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 statistical analysis")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res_dir = Path(args.results)
    out_dir = Path(args.out)
    tdir = out_dir / "analysis_tables"
    tdir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((res_dir / "manifest.json").read_text(encoding="utf-8"))
    with (res_dir / "summary.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_gs = defaultdict(list)
    groups = []
    for r in rows:
        g = r["group"]
        if g not in groups:
            groups.append(g)
        by_gs[(g, int(r["seed"]))].append(r)

    seeds = sorted({int(r["seed"]) for r in rows})
    per_seed = {}
    for g in groups:
        per_seed[g] = {}
        for s in seeds:
            recs = by_gs[(g, s)]
            per_seed[g][s] = {
                m: sum(float(r[m]) for r in recs) / len(recs)
                for m, _ in PRIMARY_METRICS
            }

    group_summary = []
    for g in groups:
        rec = {"group": g}
        for m, _ in PRIMARY_METRICS:
            vals = [per_seed[g][s][m] for s in seeds]
            st = mean_sd_ci(vals)
            rec[f"{m}_mean"] = st["mean"]
            rec[f"{m}_sd"] = st["sd"]
            rec[f"{m}_ci_low"] = st["ci_low"]
            rec[f"{m}_ci_high"] = st["ci_high"]
            rec[f"{m}_n_pos"] = sum(1 for v in vals if v > 0.0)
        group_summary.append(rec)

    paired_rows = []
    if "evolved" in per_seed:
        for g in groups:
            if g == "evolved":
                continue
            for m, _ in PRIMARY_METRICS[:4]:
                diffs = [per_seed[g][s][m] - per_seed["evolved"][s][m] for s in seeds]
                st = mean_sd_ci(diffs)
                ev_better = sum(1 for d in diffs if d < -1e-12)
                c_better = sum(1 for d in diffs if d > 1e-12)
                p = exact_sign_test_p(ev_better, c_better)
                paired_rows.append({
                    "control": g, "metric": m, "n": len(seeds),
                    "ctrl_minus_evolved_mean": st["mean"],
                    "ci_low": st["ci_low"], "ci_high": st["ci_high"],
                    "evolved_better": ev_better, "control_better": c_better,
                    "sign_test_p": p,
                })

    with (tdir / "group_summary.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(group_summary[0].keys()))
        wr.writeheader(); wr.writerows(group_summary)
    if paired_rows:
        with (tdir / "paired_vs_evolved.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
            wr.writeheader(); wr.writerows(paired_rows)

    # Per-scenario breakdown
    scenarios = list(manifest["held_out_scenarios"])
    by_sc = defaultdict(list)
    for r in rows:
        by_sc[(r["group"], r["scenario"])].append(r)
    sc_rows = []
    for g in groups:
        for sc in scenarios:
            recs = by_sc.get((g, sc), [])
            if not recs:
                continue
            sc_rows.append({
                "group": g, "scenario": sc, "n": len(recs),
                "seeker_mean_light": sum(float(r["seeker_mean_light"]) for r in recs) / len(recs),
                "synergy_fraction": sum(float(r["synergy_fraction"]) for r in recs) / len(recs),
                "pair_net_energy_proxy_AJ": sum(float(r["pair_net_energy_proxy_AJ"]) for r in recs) / len(recs),
                "sender_info_coupling": sum(float(r["sender_info_coupling"]) for r in recs) / len(recs),
            })
    if sc_rows:
        with (tdir / "by_scenario_summary.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(sc_rows[0].keys()))
            wr.writeheader(); wr.writerows(sc_rows)

    summary_json = {
        "stage": manifest["stage"],
        "certified": manifest["certification"]["certified"],
        "n_seeds": len(seeds),
        "seeds": seeds,
        "group_summary": group_summary,
        "paired_vs_evolved": paired_rows,
        "by_scenario_summary": sc_rows,
        "per_seed": {g: {str(s): per_seed[g][s] for s in seeds} for g in groups},
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")

    # Build Markdown report
    lines = [
        f"# Phase 5 Social Signaling Analysis — `{manifest['stage']}`",
        "",
        f"- **Certified:** `{manifest['certification']['certified']}` "
        f"({manifest['certification']['ok_runs']}/{manifest['certification']['expected_runs']} ok, "
        f"worst eval closure err `{manifest['certification']['worst_eval_closure_error']:.3e}`, "
        f"worst evo closure err `{manifest['certification']['worst_evolution_closure_error']:.3e}`)",
        f"- **Seeds (`n={len(seeds)}`):** `{seeds}`",
        f"- **Held-out scenarios:** `{manifest['held_out_scenarios']}`",
        "",
        "## Group Means (Held-Out Scenarios)",
        "",
        "| Group | Seeker Light | Synergy | Net Energy (aJ) | Alive | Info Coupling | Phono Asym (pA) | Photo Asym (pA) | Eye→Vocal (pA) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in group_summary:
        lines.append(
            f"| `{r['group']}` | {r['seeker_mean_light_mean']:.4f} | {r['synergy_fraction_mean']:.4f} | "
            f"{r['pair_net_energy_proxy_AJ_mean']:.0f} | {r['pair_alive_fraction_mean']:.4f} | "
            f"{r['sender_info_coupling_mean']:+.3f} | {r['phonotaxis_asym_pA_mean']:+.1f} | "
            f"{r['phototaxis_asym_pA_mean']:+.1f} | {r['eye_to_vocal_pA_mean']:+.1f} |"
        )
    lines += [
        "",
        "## Per-Scenario Breakdown (Seeker Light / Synergy)",
        "",
        "| Group | " + " | ".join(f"`{sc}`" for sc in scenarios) + " |",
        "|---|" + "|".join("---:" for _ in scenarios) + "|",
    ]
    sc_map = {(r["group"], r["scenario"]): r for r in sc_rows}
    for g in groups:
        cells = []
        for sc in scenarios:
            rec = sc_map.get((g, sc))
            cells.append(f"{rec['seeker_mean_light']:.3f} / {rec['synergy_fraction']:.3f}" if rec else "—")
        lines.append(f"| `{g}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Paired Contrasts vs `evolved` (`control − evolved`, unadjusted exact two-sided sign test)",
        "",
        "| Control | Metric | `c − evolved` [95% CI] | `evolved > c` | `p` |",
        "|---|---|---:|---:|---:|",
    ]
    for p in paired_rows:
        lines.append(
            f"| `{p['control']}` | `{p['metric']}` | "
            f"{p['ctrl_minus_evolved_mean']:+.4f} [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] | "
            f"{p['evolved_better']}/{p['n']} | `{p['sign_test_p']:.4g}` |"
        )
    (out_dir / "ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'ANALYSIS.md'} (n={len(seeds)} seeds, {len(rows)} eval rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
