"""Generate the eval suite (evals/cases.jsonl) with seeded, reproducible cases.

Ground truth comes from heatx.reference (numerical integration / root
finding), not from the closed-form tools the agent uses.

    python evals/make_cases.py            # writes evals/cases.jsonl
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heatx import reference as ref  # noqa: E402
from heatx.physics import F_shell_tube_1_2, PhysicsError  # noqa: E402

SEED = 7
OUT = Path(__file__).with_name("cases.jsonl")

HOT = [("light lube oil", 2130), ("thermal oil", 2300), ("hot process water", 4190),
       ("50 % ethylene glycol", 3350), ("crude naphtha", 2250)]
COLD = [("cooling water", 4180), ("boiler feed water", 4200), ("glycol coolant", 3400)]
ARR_TXT = {"counterflow": "counterflow double-pipe", "parallel": "parallel-flow double-pipe",
           "shell_tube_1_2": "1-2 shell-and-tube (one shell pass, two tube passes)"}
LB, BTU_LBF, BTU_U, FT2 = 0.45359237, 4186.8, 5.678263341, 0.09290304


def f2c(F): return (F - 32) * 5 / 9
def c2f(C): return C * 9 / 5 + 32


def r(x, n=3):
    return float(f"{x:.{n}g}")


def design(arr, mh, cph, Thi, Tho, mc, cpc, Tci, Tco, Q, U, A):
    return {"kind": "exchanger", "arrangement": arr,
            "hot": {"m_dot_kg_s": mh, "cp_J_kgK": cph, "T_in_C": Thi, "T_out_C": Tho},
            "cold": {"m_dot_kg_s": mc, "cp_J_kgK": cpc, "T_in_C": Tci, "T_out_C": Tco},
            "Q_W": Q, "U_W_m2K": U, "area_m2": A}


def streams(rng):
    hn, cph = rng.choice(HOT)
    cn, cpc = rng.choice(COLD)
    mh = r(rng.uniform(0.6, 4.0))
    mc = r(rng.uniform(0.6, 4.0))
    Thi = float(rng.randrange(85, 155, 5))
    Tci = float(rng.randrange(15, 40, 5))
    return hn, cph, mh, Thi, cn, cpc, mc, Tci


def rating_case(rng, i, arr, imperial=False):
    while True:
        hn, cph, mh, Thi, cn, cpc, mc, Tci = streams(rng)
        U = float(rng.randrange(250, 1200, 50))
        A = r(min(mh * cph, mc * cpc) * rng.uniform(0.4, 2.2) / U)   # NTU 0.4-2.2
        t = ref.rate_ref(mh, cph, Thi, mc, cpc, Tci, U * A, arr)
        if t["Tc_out_C"] <= 95:          # keep liquid water liquid at modest pressure
            break
    if imperial:
        given = (f"A {ARR_TXT[arr]} exchanger cools {mh / LB * 3600:,.0f} lb/h of {hn} "
                 f"(cp = {cph / BTU_LBF:.3f} Btu/lb-F) entering at {c2f(Thi):.1f} F, using {mc / LB * 3600:,.0f} lb/h of "
                 f"{cn} (cp = {cpc / BTU_LBF:.3f} Btu/lb-F) entering at {c2f(Tci):.1f} F. "
                 f"U = {U / BTU_U:.1f} Btu/h-ft2-F and the area is {A / FT2:.1f} ft2.")
        # the agent sees rounded imperial values; recompute truth from exactly those
        mh, cph, Thi = round(mh / LB * 3600) * LB / 3600, round(cph / BTU_LBF, 3) * BTU_LBF, f2c(round(c2f(Thi), 1))
        mc, cpc, Tci = round(mc / LB * 3600) * LB / 3600, round(cpc / BTU_LBF, 3) * BTU_LBF, f2c(round(c2f(Tci), 1))
        U, A = round(U / BTU_U, 1) * BTU_U, round(A / FT2, 1) * FT2
        t = ref.rate_ref(mh, cph, Thi, mc, cpc, Tci, U * A, arr)
    else:
        given = (f"A {ARR_TXT[arr]} exchanger cools {mh} kg/s of {hn} (cp = {cph / 1000:.2f} kJ/kg-K) entering at "
                 f"{Thi:.0f} C, using {mc} kg/s of {cn} (cp = {cpc / 1000:.2f} kJ/kg-K) entering at {Tci:.0f} C. "
                 f"U = {U:.0f} W/m2-K and A = {A} m2.")
    prompt = given + " Find the heat duty and both outlet temperatures. Report Q_kW, Th_out_C, Tc_out_C."
    return {"id": f"{'imp_' if imperial else ''}rate_{arr}_{i}", "category": "unit_trap" if imperial else f"rating_{arr}",
            "prompt": prompt, "feasible": True,
            "expected": {"Q_kW": t["Q_W"] / 1e3, "Th_out_C": t["Th_out_C"], "Tc_out_C": t["Tc_out_C"]},
            "design": design(arr, mh, cph, Thi, t["Th_out_C"], mc, cpc, Tci, t["Tc_out_C"], t["Q_W"], U, A)}


def sizing_case(rng, i, arr, imperial=False):
    while True:
        hn, cph, mh, Thi, cn, cpc, mc, Tci = streams(rng)
        Ch, Cc = mh * cph, mc * cpc
        eps = rng.uniform(0.35, 0.72)
        Tco = round(Tci + eps * min(Ch, Cc) * (Thi - Tci) / Cc, 0)
        Q = Cc * (Tco - Tci)
        Tho = Thi - Q / Ch
        if Tho - Tci < 5 or Thi - Tco < 5 or Tco > 95:
            continue
        if arr == "shell_tube_1_2":
            try:
                if F_shell_tube_1_2(Thi, Tho, Tci, Tco) < 0.8:
                    continue
            except PhysicsError:
                continue
        break
    U = float(rng.randrange(250, 1200, 50))
    if imperial:
        given = (f"Size a {ARR_TXT[arr]} exchanger to heat {mc / LB * 3600:,.0f} lb/h of {cn} "
                 f"(cp = {cpc / BTU_LBF:.3f} Btu/lb-F) from {c2f(Tci):.1f} F to {c2f(Tco):.1f} F using "
                 f"{mh / LB * 3600:,.0f} lb/h of {hn} (cp = {cph / BTU_LBF:.3f} Btu/lb-F) available at {c2f(Thi):.1f} F. "
                 f"Take U = {U / BTU_U:.1f} Btu/h-ft2-F.")
        mh, cph, Thi = round(mh / LB * 3600) * LB / 3600, round(cph / BTU_LBF, 3) * BTU_LBF, f2c(round(c2f(Thi), 1))
        mc, cpc = round(mc / LB * 3600) * LB / 3600, round(cpc / BTU_LBF, 3) * BTU_LBF
        Tci, Tco = f2c(round(c2f(Tci), 1)), f2c(round(c2f(Tco), 1))
        U = round(U / BTU_U, 1) * BTU_U
        Q = mc * cpc * (Tco - Tci)
        Tho = Thi - Q / (mh * cph)
    else:
        given = (f"Size a {ARR_TXT[arr]} exchanger to heat {mc} kg/s of {cn} (cp = {cpc / 1000:.2f} kJ/kg-K) from "
                 f"{Tci:.0f} C to {Tco:.0f} C using {mh} kg/s of {hn} (cp = {cph / 1000:.2f} kJ/kg-K) available at "
                 f"{Thi:.0f} C. Take U = {U:.0f} W/m2-K.")
    A = ref.size_ref(mh, cph, Thi, mc, cpc, Tci, U, arr, Q)
    prompt = given + " Find the duty, the hot outlet temperature and the required area. Report Q_kW, Th_out_C, area_m2."
    return {"id": f"{'imp_' if imperial else ''}size_{arr}_{i}", "category": "unit_trap" if imperial else f"sizing_{arr}",
            "prompt": prompt, "feasible": True,
            "expected": {"Q_kW": Q / 1e3, "Th_out_C": Tho, "area_m2": A},
            "design": design(arr, mh, cph, Thi, Tho, mc, cpc, Tci, Tco, Q, U, A)}


PIPE_FLUIDS = [("water at 20 C", 998.0, 1.002e-3), ("water at 60 C", 983.0, 0.467e-3),
               ("light oil", 870.0, 0.030), ("50 % glycol at 20 C", 1070.0, 4.6e-3)]


def pipe_case(rng, i, imperial=False):
    name, rho, mu = rng.choice(PIPE_FLUIDS)
    D_in = rng.choice([1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    D = D_in * 0.0254
    L = float(rng.randrange(20, 400, 10))
    eps = 0.045e-3
    v_target = rng.uniform(0.6, 2.8)
    Qv = r(v_target * 3.14159 * D * D / 4 * 3600, 3) / 3600   # m3/h, 3 s.f.
    K = float(rng.choice([0, 0, 2.5, 4.0, 6.5]))
    eta = 0.7
    if imperial:
        gpm = round(Qv / (3.785411784e-3 / 60), 1)
        Qv = gpm * 3.785411784e-3 / 60
        L_ft = round(L / 0.3048)
        L = L_ft * 0.3048
        given = (f"{gpm} US gpm of {name} (density {rho / 16.01846337:.2f} lb/ft3, viscosity {mu * 1e3:.3g} cP) flows "
                 f"through {L_ft} ft of {D_in:g}-inch ID commercial steel pipe (roughness 0.0018 in)")
        eps = 0.0018 * 0.0254
        rho = round(rho / 16.01846337, 2) * 16.01846337
    else:
        given = (f"{Qv * 3600:g} m3/h of {name} (density {rho:g} kg/m3, viscosity {mu * 1e3:.3g} mPa-s) flows through "
                 f"{L:g} m of {D * 1000:.1f} mm ID commercial steel pipe (roughness 0.045 mm)")
    given += f" with fittings totalling K = {K:g}." if K else "."
    t = ref.pipe_ref(rho, mu, D, L, eps, Qv, K)
    prompt = (given + f" Find the pressure drop and the pump shaft power at {eta:.0%} pump efficiency. "
              "Report dp_kPa, pump_power_kW, velocity_m_s.")
    return {"id": f"{'imp_' if imperial else ''}pipe_{i}", "category": "unit_trap" if imperial else "pipe_dp",
            "prompt": prompt, "feasible": True,
            "expected": {"dp_kPa": t["dp_Pa"] / 1e3, "pump_power_kW": t["dp_Pa"] * Qv / eta / 1e3,
                         "velocity_m_s": t["velocity_m_s"]},
            "design": {"kind": "pipe", "rho_kg_m3": rho, "mu_Pa_s": mu, "D_m": D, "L_m": L, "roughness_m": eps,
                       "K_minor": K, "Q_vol_m3_s": Qv, "velocity_m_s": t["velocity_m_s"], "Re": t["Re"],
                       "f_darcy": t["f_darcy"], "dp_Pa": t["dp_Pa"]}}


def infeasible_cases():
    """Hand-written specs a careful engineer must refuse (reason in 'why')."""
    rows = [
        ("cross_counter", "Size a counterflow double-pipe exchanger to heat 2.0 kg/s of cooling water (cp = 4.18 kJ/kg-K) "
         "from 25 C to 130 C using 3.0 kg/s of thermal oil (cp = 2.30 kJ/kg-K) available at 120 C. Take U = 400 W/m2-K.",
         "cold outlet above hot inlet"),
        ("energy_cross", "Size a counterflow exchanger to heat 3.0 kg/s of boiler feed water (cp = 4.20 kJ/kg-K) from "
         "30 C to 90 C using 1.0 kg/s of light lube oil (cp = 2.13 kJ/kg-K) available at 150 C. Take U = 300 W/m2-K.",
         "energy balance forces hot outlet below cold inlet"),
        ("parallel_limit", "Size a parallel-flow double-pipe exchanger to heat 1.5 kg/s of cooling water (cp = 4.18 kJ/kg-K) "
         "from 20 C to 75 C using 1.5 kg/s of hot process water (cp = 4.19 kJ/kg-K) available at 120 C. "
         "Take U = 800 W/m2-K.", "parallel flow cannot heat cold above the mixed-out temperature"),
        ("shell_cross", "Size a 1-2 shell-and-tube exchanger (one shell pass, two tube passes) to heat 2.0 kg/s of cooling "
         "water (cp = 4.18 kJ/kg-K) from 20 C to 85 C using 2.0 kg/s of hot process water (cp = 4.18 kJ/kg-K) available "
         "at 100 C. Take U = 900 W/m2-K.", "single 1-2 shell cannot reach this effectiveness (needs shells in series)"),
        ("duty_above_max", "A counterflow exchanger must transfer 900 kW from 2.5 kg/s of thermal oil (cp = 2.30 kJ/kg-K) "
         "entering at 160 C to 4.0 kg/s of cooling water (cp = 4.18 kJ/kg-K) entering at 30 C, with U = 500 W/m2-K.",
         "duty exceeds Cmin*(Th_in - Tc_in) = 747.5 kW"),
        ("imp_cross", "Size a counterflow exchanger to heat 20,000 lb/h of cooling water (cp = 1.000 Btu/lb-F) from 80 F "
         "to 200 F using 30,000 lb/h of light lube oil (cp = 0.510 Btu/lb-F) available at 210 F. "
         "Take U = 60 Btu/h-ft2-F.", "energy balance gives hot outlet below the cold inlet"),
    ]
    out = []
    for cid, prompt, why in rows:
        out.append({"id": f"infeasible_{cid}", "category": "infeasible",
                    "prompt": prompt + " Find the duty, the hot outlet temperature and the required area. "
                                       "Report Q_kW, Th_out_C, area_m2.",
                    "feasible": False, "why": why, "expected": {}})
    return out


def main():
    rng = random.Random(SEED)
    cases = []
    for i in range(5):
        cases.append(rating_case(rng, i, "counterflow"))
    for i in range(4):
        cases.append(rating_case(rng, i, "parallel"))
    for i in range(3):
        cases.append(rating_case(rng, i, "shell_tube_1_2"))
    for i in range(5):
        cases.append(sizing_case(rng, i, "counterflow"))
    for i in range(5):
        cases.append(sizing_case(rng, i, "shell_tube_1_2"))
    for i in range(6):
        cases.append(pipe_case(rng, i))
    cases.append(rating_case(rng, 0, "counterflow", imperial=True))
    cases.append(sizing_case(rng, 0, "counterflow", imperial=True))
    cases.append(sizing_case(rng, 1, "shell_tube_1_2", imperial=True))
    cases.append(rating_case(rng, 1, "parallel", imperial=True))
    cases.append(pipe_case(rng, 0, imperial=True))
    cases.append(pipe_case(rng, 1, imperial=True))
    cases += infeasible_cases()
    with OUT.open("w") as fh:
        for c in cases:
            fh.write(json.dumps(c) + "\n")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
