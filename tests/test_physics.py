import json
import math
from pathlib import Path

import pytest

from heatx import physics as ph
from heatx import reference as ref
from heatx.units import to_si
from heatx.verifier import verify

CASES = [json.loads(line) for line in (Path(__file__).parents[1] / "evals" / "cases.jsonl").open()]
FEASIBLE = [c for c in CASES if c["feasible"]]


def test_units():
    assert to_si(212, "F")[0] == pytest.approx(100)
    assert to_si(300, "K")[0] == pytest.approx(26.85)
    assert to_si(1, "Btu/lb-F")[0] == pytest.approx(4186.8)
    assert to_si(100, "gpm")[0] == pytest.approx(6.309e-3, rel=1e-3)
    with pytest.raises(ValueError):
        to_si(1, "furlongs")


def test_lmtd_limits():
    assert ph.lmtd(20, 20) == pytest.approx(20)
    assert ph.lmtd(40, 10) == pytest.approx(30 / math.log(4))
    with pytest.raises(ph.PhysicsError):
        ph.lmtd(-1, 10)


@pytest.mark.parametrize("arr", ["counterflow", "parallel", "shell_tube_1_2"])
@pytest.mark.parametrize("Cr", [0.3, 0.8, 1.0])
def test_ntu_roundtrip(arr, Cr):
    for NTU in (0.3, 1.0, 2.0):
        eps = ph.effectiveness(NTU, Cr, arr)
        assert ph.ntu_from_effectiveness(eps, Cr, arr) == pytest.approx(NTU, rel=1e-8)


@pytest.mark.parametrize("arr", ["counterflow", "parallel", "shell_tube_1_2"])
def test_closed_form_matches_numerical_reference(arr):
    a = ph.rate_exchanger(1.2, 2300, 140, 0.9, 4180, 25, 3500, arr)
    b = ref.rate_ref(1.2, 2300, 140, 0.9, 4180, 25, 3500, arr)
    assert a["Q_W"] == pytest.approx(b["Q_W"], rel=1e-5)


def test_colebrook_and_laminar():
    for Re in (5e3, 5e4, 1e6):
        for rr in (0, 1e-4, 1e-2):
            assert ph.friction_factor(Re, rr)[0] == pytest.approx(ref.colebrook_ref(Re, rr), rel=1e-8)
    assert ph.friction_factor(1000, 0)[0] == pytest.approx(0.064)


def _tool_solve(c):
    d = c["design"]
    if d["kind"] == "pipe":
        o = ph.pipe_pressure_drop(d["rho_kg_m3"], d["mu_Pa_s"], d["D_m"], d["L_m"], d["roughness_m"],
                                  Q_vol=d["Q_vol_m3_s"], K_minor=d["K_minor"], pump_eff=0.7)
        return {"dp_kPa": o["dp_Pa"] / 1e3, "pump_power_kW": o["pump_power_W"] / 1e3, "velocity_m_s": o["velocity_m_s"]}
    h, k = d["hot"], d["cold"]
    args = (h["m_dot_kg_s"], h["cp_J_kgK"], h["T_in_C"], k["m_dot_kg_s"], k["cp_J_kgK"], k["T_in_C"])
    if "area_m2" in c["expected"]:
        o = ph.size_exchanger(*args, d["U_W_m2K"], d["arrangement"], Tc_out=k["T_out_C"])
        return {"Q_kW": o["Q_W"] / 1e3, "Th_out_C": o["Th_out_C"], "area_m2": o["area_m2"]}
    o = ph.rate_exchanger(*args, d["U_W_m2K"] * d["area_m2"], d["arrangement"])
    return {"Q_kW": o["Q_W"] / 1e3, "Th_out_C": o["Th_out_C"], "Tc_out_C": o["Tc_out_C"]}


@pytest.mark.parametrize("case", FEASIBLE, ids=lambda c: c["id"])
def test_tools_reproduce_ground_truth(case):
    """A perfect tool user would score 100 %: tools and reference agree within tolerance."""
    got = _tool_solve(case)
    for k, v in case["expected"].items():
        assert got[k] == pytest.approx(v, rel=2e-3, abs=0.05)


@pytest.mark.parametrize("case", FEASIBLE, ids=lambda c: c["id"])
def test_verifier_accepts_true_designs(case):
    rep = verify(case["design"])
    assert rep.ok, rep.failures()
