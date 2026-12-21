"""Closed-form process-engineering correlations used as agent tools.

All inputs are SI (temperatures in degC). Every function raises
``PhysicsError`` rather than returning a number for a physically impossible
request, so the agent gets an explicit signal instead of a plausible-looking
garbage value.
"""
from __future__ import annotations

import math

ARRANGEMENTS = ("counterflow", "parallel", "shell_tube_1_2")


class PhysicsError(ValueError):
    """The request violates a physical law or a correlation's validity range."""


# ---------------------------------------------------------------- basics
def lmtd(dT1: float, dT2: float) -> float:
    if dT1 <= 0 or dT2 <= 0:
        raise PhysicsError(f"terminal temperature differences must be > 0 (got {dT1:.3g}, {dT2:.3g}): temperature cross")
    if abs(dT1 - dT2) < 1e-9 * max(dT1, dT2):
        return dT1
    return (dT1 - dT2) / math.log(dT1 / dT2)


def terminal_dTs(arrangement: str, Th_in, Th_out, Tc_in, Tc_out) -> tuple[float, float]:
    if arrangement == "parallel":
        return Th_in - Tc_in, Th_out - Tc_out
    # counterflow and the LMTD-F method for shell & tube use counter-current dTs
    return Th_in - Tc_out, Th_out - Tc_in


def F_shell_tube_1_2(Th_in, Th_out, Tc_in, Tc_out) -> float:
    """LMTD correction factor, 1 shell pass / even tube passes (Bowman et al., 1940)."""
    if Tc_out <= Tc_in or Th_in <= Th_out:
        raise PhysicsError("hot stream must cool and cold stream must heat")
    R = (Th_in - Th_out) / (Tc_out - Tc_in)
    P = (Tc_out - Tc_in) / (Th_in - Tc_in)
    s = math.sqrt(R * R + 1)
    try:
        if abs(R - 1) < 1e-6:
            num = P * math.sqrt(2) / (1 - P)
            den = math.log((2 - P * (2 - math.sqrt(2))) / (2 - P * (2 + math.sqrt(2))))
            F = num / den
        else:
            num = s / (R - 1) * math.log((1 - P) / (1 - P * R))
            den = math.log((2 - P * (R + 1 - s)) / (2 - P * (R + 1 + s)))
            F = num / den
    except (ValueError, ZeroDivisionError):
        raise PhysicsError("no valid F: duty is not achievable in a single 1-2 shell (temperature cross)")
    if math.isnan(F) or not (0 < F <= 1.0 + 1e-6):
        raise PhysicsError("no valid F: duty is not achievable in a single 1-2 shell (temperature cross)")
    return F


def energy_balance(m_dot: float, cp: float, T_in: float, T_out: float | None = None, Q: float | None = None) -> dict:
    """Sensible-heat balance Q = m cp (T_out - T_in). Give exactly one of T_out / Q."""
    if (T_out is None) == (Q is None):
        raise ValueError("give exactly one of T_out or Q")
    C = m_dot * cp
    if T_out is not None:
        return {"Q_W": C * (T_out - T_in), "T_out_C": T_out, "C_W_K": C}
    return {"Q_W": Q, "T_out_C": T_in + Q / C, "C_W_K": C}


# ---------------------------------------------------------------- e-NTU
def effectiveness(NTU: float, Cr: float, arrangement: str) -> float:
    if arrangement == "counterflow":
        if abs(1 - Cr) < 1e-9:
            return NTU / (1 + NTU)
        e = math.exp(-NTU * (1 - Cr))
        return (1 - e) / (1 - Cr * e)
    if arrangement == "parallel":
        return (1 - math.exp(-NTU * (1 + Cr))) / (1 + Cr)
    if arrangement == "shell_tube_1_2":
        S = math.sqrt(1 + Cr * Cr)
        e = math.exp(-NTU * S)
        return 2 / (1 + Cr + S * (1 + e) / (1 - e))
    raise ValueError(f"unknown arrangement {arrangement!r}")


def ntu_from_effectiveness(eps: float, Cr: float, arrangement: str) -> float:
    if not 0 < eps < 1:
        raise PhysicsError(f"effectiveness {eps:.4f} outside (0,1): duty exceeds thermodynamic maximum")
    if arrangement == "counterflow":
        if abs(1 - Cr) < 1e-9:
            return eps / (1 - eps)
        return math.log((eps - 1) / (eps * Cr - 1)) / (Cr - 1)
    if arrangement == "parallel":
        lim = 1 / (1 + Cr)
        if eps >= lim:
            raise PhysicsError(f"parallel flow effectiveness limit is {lim:.4f}; required {eps:.4f}")
        return -math.log(1 - eps * (1 + Cr)) / (1 + Cr)
    if arrangement == "shell_tube_1_2":
        S = math.sqrt(1 + Cr * Cr)
        E = (2 / eps - (1 + Cr)) / S
        if E <= 1:
            raise PhysicsError("required effectiveness not reachable with one 1-2 shell (add shells in series)")
        return -math.log((E - 1) / (E + 1)) / S
    raise ValueError(f"unknown arrangement {arrangement!r}")


def _streams(m_h, cp_h, m_c, cp_c):
    Ch, Cc = m_h * cp_h, m_c * cp_c
    Cmin, Cmax = min(Ch, Cc), max(Ch, Cc)
    return Ch, Cc, Cmin, Cmin / Cmax


def rate_exchanger(m_h, cp_h, Th_in, m_c, cp_c, Tc_in, UA, arrangement) -> dict:
    """Rating problem: known UA, find duty and outlet temperatures."""
    if Th_in <= Tc_in:
        raise PhysicsError("hot inlet must be hotter than cold inlet")
    Ch, Cc, Cmin, Cr = _streams(m_h, cp_h, m_c, cp_c)
    NTU = UA / Cmin
    eps = effectiveness(NTU, Cr, arrangement)
    Q = eps * Cmin * (Th_in - Tc_in)
    return {"Q_W": Q, "Th_out_C": Th_in - Q / Ch, "Tc_out_C": Tc_in + Q / Cc,
            "effectiveness": eps, "NTU": NTU, "Cr": Cr}


def size_exchanger(m_h, cp_h, Th_in, m_c, cp_c, Tc_in, U, arrangement,
                   Q=None, Th_out=None, Tc_out=None) -> dict:
    """Sizing problem: give one of Q / Th_out / Tc_out, return required area."""
    if sum(x is not None for x in (Q, Th_out, Tc_out)) != 1:
        raise ValueError("give exactly one of Q, Th_out, Tc_out")
    Ch, Cc, Cmin, Cr = _streams(m_h, cp_h, m_c, cp_c)
    if Q is None:
        Q = Ch * (Th_in - Th_out) if Th_out is not None else Cc * (Tc_out - Tc_in)
    if Q <= 0:
        raise PhysicsError("duty must be positive")
    Th_out, Tc_out = Th_in - Q / Ch, Tc_in + Q / Cc
    Qmax = Cmin * (Th_in - Tc_in)
    eps = Q / Qmax
    NTU = ntu_from_effectiveness(eps, Cr, arrangement)
    A = NTU * Cmin / U
    dT1, dT2 = terminal_dTs(arrangement, Th_in, Th_out, Tc_in, Tc_out)
    out = {"area_m2": A, "Q_W": Q, "Th_out_C": Th_out, "Tc_out_C": Tc_out,
           "effectiveness": eps, "NTU": NTU, "Cr": Cr}
    try:
        out["LMTD_K"] = lmtd(dT1, dT2)
    except PhysicsError:
        pass
    if arrangement == "shell_tube_1_2":
        out["F"] = F_shell_tube_1_2(Th_in, Th_out, Tc_in, Tc_out)
    return out


# ---------------------------------------------------------------- pipe flow
def friction_factor(Re: float, rel_roughness: float) -> tuple[float, str]:
    """Darcy friction factor. Laminar 64/Re, else Colebrook-White (fixed point)."""
    if Re <= 0:
        raise PhysicsError("Reynolds number must be positive")
    if Re < 2300:
        return 64.0 / Re, "laminar"
    # Haaland as the starting guess
    x = -1.8 * math.log10((rel_roughness / 3.7) ** 1.11 + 6.9 / Re)
    for _ in range(50):
        x_new = -2.0 * math.log10(rel_roughness / 3.7 + 2.51 * x / Re)
        if abs(x_new - x) < 1e-12:
            break
        x = x_new
    regime = "transitional (Colebrook used, uncertain)" if Re < 4000 else "turbulent"
    return 1.0 / (x * x), regime


def pipe_pressure_drop(rho, mu, D, L, roughness, m_dot=None, Q_vol=None, K_minor=0.0, pump_eff=None) -> dict:
    """Darcy-Weisbach frictional + minor-loss pressure drop in a straight round pipe."""
    if (m_dot is None) == (Q_vol is None):
        raise ValueError("give exactly one of m_dot or Q_vol")
    if roughness >= D:
        raise PhysicsError("roughness must be much smaller than the diameter (check units)")
    Q_vol = Q_vol if Q_vol is not None else m_dot / rho
    A = math.pi * D * D / 4
    v = Q_vol / A
    Re = rho * v * D / mu
    f, regime = friction_factor(Re, roughness / D)
    dyn = 0.5 * rho * v * v
    dp = (f * L / D + K_minor) * dyn
    out = {"dp_Pa": dp, "velocity_m_s": v, "Re": Re, "f_darcy": f, "regime": regime,
           "Q_vol_m3_s": Q_vol}
    if pump_eff:
        out["pump_power_W"] = dp * Q_vol / pump_eff
    return out
