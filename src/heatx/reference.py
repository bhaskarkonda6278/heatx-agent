"""Independent reference solvers used ONLY to create eval ground truth.

They deliberately avoid the closed-form e-NTU expressions in ``physics.py``:
counter/parallel exchangers are integrated numerically along the area
(RK4, shooting for counterflow), 1-2 shells use the LMTD-F method with a
root-find, and Colebrook is solved by bisection. Agreement between the two
paths is itself checked in ``tests/``.
"""
from __future__ import annotations

import math

from .physics import F_shell_tube_1_2, PhysicsError, lmtd

N_SEG = 4000


def _bisect(fn, lo, hi, tol=1e-10, it=200):
    flo = fn(lo)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        fm = fn(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < tol * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def _march(Th0, Tc0, Ch, Cc, UA, sign_c):
    """RK4 along exchanger area. sign_c=+1 co-current cold, -1 counter-current."""
    h = UA / N_SEG

    def d(Th, Tc):
        q = Th - Tc
        return -q / Ch, sign_c * q / Cc

    Th, Tc = Th0, Tc0
    for _ in range(N_SEG):
        k1 = d(Th, Tc)
        k2 = d(Th + h / 2 * k1[0], Tc + h / 2 * k1[1])
        k3 = d(Th + h / 2 * k2[0], Tc + h / 2 * k2[1])
        k4 = d(Th + h * k3[0], Tc + h * k3[1])
        Th += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        Tc += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return Th, Tc


def rate_ref(m_h, cp_h, Th_in, m_c, cp_c, Tc_in, UA, arrangement) -> dict:
    Ch, Cc = m_h * cp_h, m_c * cp_c
    if arrangement == "parallel":
        Th_out, Tc_out = _march(Th_in, Tc_in, Ch, Cc, UA, +1)
        Q = Ch * (Th_in - Th_out)
    elif arrangement == "counterflow":
        # shoot on cold outlet (located at the hot inlet end)
        def miss(Tc_out_guess):
            _, Tc_end = _march(Th_in, Tc_out_guess, Ch, Cc, UA, -1)
            return Tc_end - Tc_in
        Tc_out = _bisect(miss, Tc_in, Th_in)
        Q = Cc * (Tc_out - Tc_in)
        Th_out = Th_in - Q / Ch
    elif arrangement == "shell_tube_1_2":
        Qmax = min(Ch, Cc) * (Th_in - Tc_in)

        def resid(Q):
            Tho, Tco = Th_in - Q / Ch, Tc_in + Q / Cc
            F = F_shell_tube_1_2(Th_in, Tho, Tc_in, Tco)
            return UA * F * lmtd(Th_in - Tco, Tho - Tc_in) - Q

        # largest feasible Q for one shell, then root-find below it
        hi = Qmax * (1 - 1e-9)
        while True:
            try:
                resid(hi)
                break
            except PhysicsError:
                hi *= 0.999
        Q = _bisect(resid, Qmax * 1e-2, hi)
        Th_out, Tc_out = Th_in - Q / Ch, Tc_in + Q / Cc
    else:
        raise ValueError(arrangement)
    return {"Q_W": Q, "Th_out_C": Th_out, "Tc_out_C": Tc_out}


def size_ref(m_h, cp_h, Th_in, m_c, cp_c, Tc_in, U, arrangement, Q) -> float:
    """Area that delivers duty Q, by bisection on the reference rating model."""
    Ch, Cc = m_h * cp_h, m_c * cp_c
    Tho, Tco = Th_in - Q / Ch, Tc_in + Q / Cc
    if arrangement == "shell_tube_1_2":
        F = F_shell_tube_1_2(Th_in, Tho, Tc_in, Tco)
        return Q / (U * F * lmtd(Th_in - Tco, Tho - Tc_in))

    def resid(A):
        return rate_ref(m_h, cp_h, Th_in, m_c, cp_c, Tc_in, U * A, arrangement)["Q_W"] - Q
    hi = 1.0
    while resid(hi) < 0:
        hi *= 2
        if hi > 1e7:
            raise PhysicsError("duty not reachable")
    return _bisect(resid, 0.0, hi, tol=1e-9)


def colebrook_ref(Re, rel_rough) -> float:
    if Re < 2300:
        return 64 / Re

    def g(f):
        return 1 / math.sqrt(f) + 2 * math.log10(rel_rough / 3.7 + 2.51 / (Re * math.sqrt(f)))
    return _bisect(g, 1e-4, 0.5, tol=1e-14)


def pipe_ref(rho, mu, D, L, roughness, Q_vol, K_minor=0.0) -> dict:
    v = Q_vol / (math.pi * D * D / 4)
    Re = rho * v * D / mu
    f = colebrook_ref(Re, roughness / D)
    return {"dp_Pa": (f * L / D + K_minor) * 0.5 * rho * v * v, "Re": Re, "f_darcy": f, "velocity_m_s": v}
