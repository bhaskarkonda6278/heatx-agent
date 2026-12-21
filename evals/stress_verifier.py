"""Mutation test for the physics verifier (no LLM needed).

Takes every correct design in the eval suite, injects the mistakes engineers
and LLMs actually make (unit slips, Fanning vs Darcy, missing F factor, ...)
and measures how many corrupted designs the verifier rejects. It also scores
a "range checks only" baseline to show what the physics checks add, and
counts false alarms on the untouched designs.

    python evals/stress_verifier.py      # writes results/verifier_stress.{json,md}
"""
from __future__ import annotations

import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heatx import physics as ph  # noqa: E402
from heatx.verifier import verify  # noqa: E402


def _amtd(d):
    h, c = d["hot"], d["cold"]
    return ((h["T_in_C"] - c["T_out_C"]) + (h["T_out_C"] - c["T_in_C"])) / 2


def _F(d):
    h, c = d["hot"], d["cold"]
    if d["arrangement"] != "shell_tube_1_2":
        return 1.0
    return ph.F_shell_tube_1_2(h["T_in_C"], h["T_out_C"], c["T_in_C"], c["T_out_C"])


def _pipe_recompute(d, f):
    d["f_darcy"] = f
    d["dp_Pa"] = (f * d["L_m"] / d["D_m"] + d["K_minor"]) * 0.5 * d["rho_kg_m3"] * d["velocity_m_s"] ** 2
    return d


# name -> (applies_to, function(design) -> mutated design or None if not applicable)
def m_cp_kj(d):
    d["hot"]["cp_J_kgK"] /= 1000
    return d


def m_degF_unconverted(d):
    d["hot"]["T_in_C"] = d["hot"]["T_in_C"] * 9 / 5 + 32
    return d


def m_kelvin_offset(d):
    d["cold"]["T_out_C"] += 273.15
    return d


def m_swap_outlets(d):
    d["hot"]["T_out_C"], d["cold"]["T_out_C"] = d["cold"]["T_out_C"], d["hot"]["T_out_C"]
    return d


def m_duty_10pct(d):
    d["Q_W"] *= 1.10
    return d


def m_wrong_cp_in_balance(d):
    c, h = d["cold"], d["hot"]
    if abs(c["cp_J_kgK"] - h["cp_J_kgK"]) / c["cp_J_kgK"] < 0.05:
        return None
    c["T_out_C"] = c["T_in_C"] + d["Q_W"] / (c["m_dot_kg_s"] * h["cp_J_kgK"])
    return d


def m_arithmetic_mean_dT(d):
    d["area_m2"] = d["Q_W"] / (d["U_W_m2K"] * _F(d) * _amtd(d))
    return d


def m_missing_F(d):
    if d["arrangement"] != "shell_tube_1_2":
        return None
    d["area_m2"] = d["area_m2"] * _F(d)
    return d


def m_area_in_ft2(d):
    d["area_m2"] /= 0.09290304
    return d


def m_U_imperial_unconverted(d):
    d["area_m2"] *= 5.678263341
    return d


def m_fanning_as_darcy(d):
    return _pipe_recompute(d, d["f_darcy"] / 4)


def m_laminar_in_turbulent(d):
    if d["Re"] < 4000:
        return None
    return _pipe_recompute(d, 64 / d["Re"])


def m_diameter_mm(d):
    Re = d["Re"] * 1000
    d["Re"] = Re
    return _pipe_recompute(d, ph.friction_factor(Re, d["roughness_m"] / d["D_m"])[0])


def m_dynamic_head_no_half(d):
    d["dp_Pa"] *= 2
    return d


def m_minor_losses_dropped(d):
    if not d["K_minor"]:
        return None
    d["dp_Pa"] = d["f_darcy"] * d["L_m"] / d["D_m"] * 0.5 * d["rho_kg_m3"] * d["velocity_m_s"] ** 2
    return d


def m_smooth_pipe(d):
    if d["Re"] < 4000:
        return None
    return _pipe_recompute(d, ph.friction_factor(d["Re"], 0.0)[0])


MUTATIONS = {
    "exchanger": {
        "cp in kJ/kg-K used as J/kg-K": m_cp_kj,
        "degF inlet left unconverted": m_degF_unconverted,
        "outlet reported in K, labelled degC": m_kelvin_offset,
        "hot/cold outlet temperatures swapped": m_swap_outlets,
        "duty arithmetic slip (+10 %)": m_duty_10pct,
        "cold outlet from hot-stream cp": m_wrong_cp_in_balance,
        "arithmetic-mean dT instead of LMTD": m_arithmetic_mean_dT,
        "1-2 shell sized without F correction": m_missing_F,
        "area in ft2 reported as m2": m_area_in_ft2,
        "U in Btu/h-ft2-F used as SI": m_U_imperial_unconverted,
    },
    "pipe": {
        "Fanning f used in Darcy-Weisbach": m_fanning_as_darcy,
        "laminar 64/Re used in turbulent flow": m_laminar_in_turbulent,
        "diameter in mm in Reynolds number": m_diameter_mm,
        "dynamic head without the 1/2": m_dynamic_head_no_half,
        "fitting losses dropped": m_minor_losses_dropped,
        "roughness ignored (smooth pipe)": m_smooth_pipe,
    },
}


def ranges_only(rep):
    """Baseline: a checker with only positivity + plausibility range checks."""
    return any(not c["ok"] for c in rep.checks if c["check"].startswith(("plausible", "positive", "schema")))


def main():
    cases = [json.loads(line) for line in (ROOT / "evals" / "cases.jsonl").open()]
    designs = [c["design"] for c in cases if c["feasible"]]
    false_alarms = sum(not verify(d).ok for d in designs)
    stats = defaultdict(lambda: {"n": 0, "full": 0, "ranges": 0, "kind": ""})
    for d0 in designs:
        for name, fn in MUTATIONS[d0["kind"]].items():
            d = fn(copy.deepcopy(d0))
            if d is None:
                continue
            rep = verify(d)
            s = stats[name]
            s["kind"] = d0["kind"]
            s["n"] += 1
            s["full"] += (not rep.ok)
            s["ranges"] += ranges_only(rep)
    tot_n = sum(s["n"] for s in stats.values())
    tot_full = sum(s["full"] for s in stats.values())
    tot_rng = sum(s["ranges"] for s in stats.values())
    out = {"correct_designs": len(designs), "false_alarms": false_alarms, "mutants": tot_n,
           "caught_full_verifier": tot_full, "caught_ranges_only": tot_rng, "per_mutation": stats}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "verifier_stress.json").write_text(json.dumps(out, indent=2))

    lines = ["| Injected mistake | Kind | Mutants | Caught (full verifier) | Caught (range checks only) |",
             "|---|---|---:|---:|---:|"]
    for name, s in stats.items():
        lines.append(f"| {name} | {s['kind']} | {s['n']} | {s['full']} ({s['full'] / s['n']:.0%}) | "
                     f"{s['ranges']} ({s['ranges'] / s['n']:.0%}) |")
    lines.append(f"| **All** | | **{tot_n}** | **{tot_full} ({tot_full / tot_n:.1%})** | "
                 f"**{tot_rng} ({tot_rng / tot_n:.1%})** |")
    md = (f"False alarms on the {len(designs)} correct designs: **{false_alarms}**\n\n" + "\n".join(lines) + "\n")
    (ROOT / "results" / "verifier_stress.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
