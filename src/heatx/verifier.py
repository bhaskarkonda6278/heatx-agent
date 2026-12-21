"""Physics verifier: checks a *submitted design* for internal consistency.

The verifier never solves the problem. It encodes the sanity checks a
process engineer runs on someone else's calculation sheet:

* both streams close the same energy balance,
* heat flows from hot to cold, with no temperature cross,
* the claimed area actually delivers the claimed duty (Q = U A F LMTD),
* duty does not exceed the thermodynamic maximum,
* property values sit in physically plausible ranges (catches kJ/J and
  degF/degC slips),
* for pipes: Re, friction factor and Darcy-Weisbach pressure drop agree.

Each check returns a named pass/fail so the agent gets actionable feedback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import physics as ph

TOL_BALANCE = 0.01   # 1 % energy-balance closure
TOL_RATE = 0.02      # 2 % on Q = U A F LMTD
TOL_PIPE = 0.02      # 2 % on Re / f / dp consistency
F_MIN = 0.75         # TEMA practice: below this a single 1-2 shell is unsound


@dataclass
class Report:
    checks: list = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = ""):
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail})

    @property
    def ok(self) -> bool:
        return all(c["ok"] for c in self.checks)

    def failures(self) -> list:
        return [c for c in self.checks if not c["ok"]]

    def as_dict(self) -> dict:
        return {"passed": self.ok, "checks": self.checks}


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def _range(rep, name, val, lo, hi, unit):
    rep.add(f"plausible_{name}", lo <= val <= hi, f"{name}={val:.4g} {unit}, expected {lo:g}-{hi:g}")


def verify_exchanger(d: dict) -> Report:
    rep = Report()
    try:
        arr = d["arrangement"]
        h, c = d["hot"], d["cold"]
        mh, cph, Thi, Tho = h["m_dot_kg_s"], h["cp_J_kgK"], h["T_in_C"], h["T_out_C"]
        mc, cpc, Tci, Tco = c["m_dot_kg_s"], c["cp_J_kgK"], c["T_in_C"], c["T_out_C"]
        Q, U, A = d["Q_W"], d["U_W_m2K"], d["area_m2"]
    except (KeyError, TypeError) as e:
        rep.add("schema", False, f"missing field {e}")
        return rep
    rep.add("schema", arr in ph.ARRANGEMENTS, f"arrangement={arr}")
    for name, v in (("hot_flow", mh), ("cold_flow", mc), ("area", A), ("U", U), ("duty", Q)):
        rep.add(f"positive_{name}", v > 0, f"{name}={v}")
    if not rep.ok:
        return rep

    _range(rep, "cp_hot", cph, 800, 6000, "J/kg-K")
    _range(rep, "cp_cold", cpc, 800, 6000, "J/kg-K")
    _range(rep, "U", U, 10, 6000, "W/m2-K")
    for n, T in (("Th_in", Thi), ("Th_out", Tho), ("Tc_in", Tci), ("Tc_out", Tco)):
        _range(rep, n, T, -60, 600, "C")

    Qh, Qc = mh * cph * (Thi - Tho), mc * cpc * (Tco - Tci)
    rep.add("direction", Thi > Tho and Tco > Tci, "hot must cool and cold must heat")
    rep.add("energy_balance_hot", _rel(Qh, Q) < TOL_BALANCE, f"m cp dT(hot)={Qh:.4g} W vs Q={Q:.4g} W")
    rep.add("energy_balance_cold", _rel(Qc, Q) < TOL_BALANCE, f"m cp dT(cold)={Qc:.4g} W vs Q={Q:.4g} W")
    Qmax = min(mh * cph, mc * cpc) * (Thi - Tci)
    rep.add("below_Qmax", Q <= Qmax * (1 + 1e-6), f"Q={Q:.4g} W, Qmax={Qmax:.4g} W")

    dT1, dT2 = ph.terminal_dTs(arr, Thi, Tho, Tci, Tco)
    no_cross = dT1 > 0 and dT2 > 0
    rep.add("no_temperature_cross", no_cross, f"terminal dTs {dT1:.3g} K, {dT2:.3g} K")
    if not no_cross or not rep.ok:
        return rep
    F = 1.0
    if arr == "shell_tube_1_2":
        try:
            F = ph.F_shell_tube_1_2(Thi, Tho, Tci, Tco)
            rep.add("F_factor", F >= F_MIN, f"F={F:.3f} (min {F_MIN})")
        except ph.PhysicsError as e:
            rep.add("F_factor", False, str(e))
            return rep
    Q_rate = U * A * F * ph.lmtd(dT1, dT2)
    rep.add("rate_equation", _rel(Q_rate, Q) < TOL_RATE, f"U A F LMTD={Q_rate:.4g} W vs Q={Q:.4g} W")
    return rep


def verify_pipe(d: dict) -> Report:
    rep = Report()
    try:
        rho, mu, D, L, eps = d["rho_kg_m3"], d["mu_Pa_s"], d["D_m"], d["L_m"], d["roughness_m"]
        Qv, v, Re, f, dp = d["Q_vol_m3_s"], d["velocity_m_s"], d["Re"], d["f_darcy"], d["dp_Pa"]
        K = d.get("K_minor", 0.0) or 0.0
    except (KeyError, TypeError) as e:
        rep.add("schema", False, f"missing field {e}")
        return rep
    rep.add("schema", True)
    for name, x in (("rho", rho), ("mu", mu), ("D", D), ("L", L), ("Q", Qv), ("dp", dp)):
        rep.add(f"positive_{name}", x > 0, f"{name}={x}")
    if not rep.ok:
        return rep
    _range(rep, "rho", rho, 1, 2500, "kg/m3")
    _range(rep, "mu", mu, 1e-6, 5, "Pa-s")
    _range(rep, "D", D, 0.003, 3.0, "m")
    rep.add("roughness_vs_D", 0 <= eps < 0.05 * D, f"eps/D={eps / D:.3g}")
    v_calc = Qv / (math.pi * D * D / 4)
    rep.add("velocity", _rel(v, v_calc) < TOL_PIPE, f"v={v:.4g} vs Q/A={v_calc:.4g} m/s")
    Re_calc = rho * v_calc * D / mu
    rep.add("reynolds", _rel(Re, Re_calc) < TOL_PIPE, f"Re={Re:.5g} vs rho v D/mu={Re_calc:.5g}")
    f_calc, _ = ph.friction_factor(Re_calc, eps / D)
    rep.add("friction_factor", _rel(f, f_calc) < 0.03, f"f={f:.4g} vs Darcy f(Re,eps/D)={f_calc:.4g}")
    dp_calc = (f_calc * L / D + K) * 0.5 * rho * v_calc ** 2
    rep.add("darcy_weisbach", _rel(dp, dp_calc) < TOL_PIPE, f"dp={dp:.5g} vs {dp_calc:.5g} Pa")
    return rep


def verify(design: dict) -> Report:
    kind = (design or {}).get("kind")
    if kind == "exchanger":
        return verify_exchanger(design)
    if kind == "pipe":
        return verify_pipe(design)
    rep = Report()
    rep.add("schema", False, "design.kind must be 'exchanger' or 'pipe'")
    return rep
