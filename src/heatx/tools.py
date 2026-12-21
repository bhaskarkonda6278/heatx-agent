"""Tool schemas (JSON Schema, provider-neutral) and the dispatcher."""
from __future__ import annotations

import json

from . import physics as ph
from .units import to_si
from .verifier import verify

ARR = {"type": "string", "enum": list(ph.ARRANGEMENTS)}
NUM = {"type": "number"}


def _obj(props: dict, required: list, desc: str = "") -> dict:
    return {"type": "object", "properties": props, "required": required, **({"description": desc} if desc else {})}


EXCH_STREAMS = {
    "m_hot_kg_s": NUM, "cp_hot_J_kgK": NUM, "Th_in_C": NUM,
    "m_cold_kg_s": NUM, "cp_cold_J_kgK": NUM, "Tc_in_C": NUM, "arrangement": ARR,
}
STREAM_REQ = list(EXCH_STREAMS)

DESIGN_SCHEMA = {
    "type": "object",
    "description": (
        "Full design state in SI units (temperatures in C). For kind='exchanger' give arrangement, "
        "hot{m_dot_kg_s,cp_J_kgK,T_in_C,T_out_C}, cold{...same}, Q_W, U_W_m2K, area_m2. For kind='pipe' "
        "give rho_kg_m3, mu_Pa_s, D_m, L_m, roughness_m, K_minor, Q_vol_m3_s, velocity_m_s, Re, f_darcy, dp_Pa."
    ),
    "properties": {"kind": {"type": "string", "enum": ["exchanger", "pipe"]}},
    "required": ["kind"],
}

CALC_TOOLS = [
    {"name": "convert_units",
     "description": "Convert a value to SI (temperatures to degC). Supports kg/h, lb/h, gpm, m3/h, L/min, in, ft, mm, "
                    "degF, K, kJ/kg-K, Btu/lb-F, Btu/h-ft2-F, Btu/h, kW, psi, bar, kPa, cP, lb/ft3 ...",
     "input_schema": _obj({"value": NUM, "unit": {"type": "string"}}, ["value", "unit"])},
    {"name": "energy_balance",
     "description": "Sensible heat balance Q = m cp (T_out - T_in) for one stream. Give T_out_C or Q_W (Q negative when the stream cools).",
     "input_schema": _obj({"m_dot_kg_s": NUM, "cp_J_kgK": NUM, "T_in_C": NUM, "T_out_C": NUM, "Q_W": NUM},
                          ["m_dot_kg_s", "cp_J_kgK", "T_in_C"])},
    {"name": "lmtd",
     "description": "Log-mean temperature difference from the two terminal temperature differences (K).",
     "input_schema": _obj({"dT1_K": NUM, "dT2_K": NUM}, ["dT1_K", "dT2_K"])},
    {"name": "lmtd_correction_factor",
     "description": "LMTD correction factor F for a 1-2 shell-and-tube exchanger (1 shell pass, even tube passes).",
     "input_schema": _obj({"Th_in_C": NUM, "Th_out_C": NUM, "Tc_in_C": NUM, "Tc_out_C": NUM},
                          ["Th_in_C", "Th_out_C", "Tc_in_C", "Tc_out_C"])},
    {"name": "rate_exchanger",
     "description": "Rating: given both inlet streams and UA (W/K), return duty and both outlet temperatures (e-NTU).",
     "input_schema": _obj({**EXCH_STREAMS, "UA_W_K": NUM}, STREAM_REQ + ["UA_W_K"])},
    {"name": "size_exchanger",
     "description": "Sizing: given both inlet streams, U, and ONE of Q_W / Th_out_C / Tc_out_C, return required area, "
                    "outlet temperatures, LMTD and F. Raises an error if the duty is physically unreachable.",
     "input_schema": _obj({**EXCH_STREAMS, "U_W_m2K": NUM, "Q_W": NUM, "Th_out_C": NUM, "Tc_out_C": NUM},
                          STREAM_REQ + ["U_W_m2K"])},
    {"name": "pipe_pressure_drop",
     "description": "Darcy-Weisbach pressure drop in a round pipe (Colebrook friction factor, 64/Re if laminar). "
                    "Give m_dot_kg_s or Q_vol_m3_s. Optional K_minor (sum of fitting K) and pump_eff (0-1).",
     "input_schema": _obj({"rho_kg_m3": NUM, "mu_Pa_s": NUM, "D_m": NUM, "L_m": NUM, "roughness_m": NUM,
                           "m_dot_kg_s": NUM, "Q_vol_m3_s": NUM, "K_minor": NUM, "pump_eff": NUM},
                          ["rho_kg_m3", "mu_Pa_s", "D_m", "L_m", "roughness_m"])},
]

VERIFY_TOOL = {
    "name": "verify_design",
    "description": "Run the independent physics verifier on a design state. Returns each check with pass/fail.",
    "input_schema": _obj({"design": DESIGN_SCHEMA}, ["design"]),
}

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": "Submit the final answer exactly once. If the specification is physically impossible, set "
                   "feasible=false and explain in reason. Otherwise set feasible=true, fill the requested answer "
                   "keys, and include the full design state.",
    "input_schema": _obj({
        "feasible": {"type": "boolean"},
        "answers": {"type": "object", "description": "Requested keys, e.g. Q_kW, Th_out_C, Tc_out_C, area_m2, "
                                                      "dp_kPa, pump_power_kW, velocity_m_s",
                    "additionalProperties": NUM},
        "design": DESIGN_SCHEMA,
        "reason": {"type": "string"},
    }, ["feasible"]),
}


def tools_for_mode(mode: str) -> list:
    if mode == "no_tools":
        return [SUBMIT_TOOL]
    if mode == "tools":
        return CALC_TOOLS + [SUBMIT_TOOL]
    if mode == "tools_verifier":
        return CALC_TOOLS + [VERIFY_TOOL, SUBMIT_TOOL]
    raise ValueError(mode)


def _round(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return x


def run_tool(name: str, a: dict) -> str:
    """Execute a calculator tool; always returns a JSON string (errors included)."""
    try:
        if name == "convert_units":
            v, q, u = to_si(a["value"], a["unit"])
            out = {"value": v, "quantity": q, "si_unit": u}
        elif name == "energy_balance":
            out = ph.energy_balance(a["m_dot_kg_s"], a["cp_J_kgK"], a["T_in_C"], a.get("T_out_C"), a.get("Q_W"))
        elif name == "lmtd":
            out = {"LMTD_K": ph.lmtd(a["dT1_K"], a["dT2_K"])}
        elif name == "lmtd_correction_factor":
            out = {"F": ph.F_shell_tube_1_2(a["Th_in_C"], a["Th_out_C"], a["Tc_in_C"], a["Tc_out_C"])}
        elif name == "rate_exchanger":
            out = ph.rate_exchanger(a["m_hot_kg_s"], a["cp_hot_J_kgK"], a["Th_in_C"], a["m_cold_kg_s"],
                                    a["cp_cold_J_kgK"], a["Tc_in_C"], a["UA_W_K"], a["arrangement"])
        elif name == "size_exchanger":
            out = ph.size_exchanger(a["m_hot_kg_s"], a["cp_hot_J_kgK"], a["Th_in_C"], a["m_cold_kg_s"],
                                    a["cp_cold_J_kgK"], a["Tc_in_C"], a["U_W_m2K"], a["arrangement"],
                                    Q=a.get("Q_W"), Th_out=a.get("Th_out_C"), Tc_out=a.get("Tc_out_C"))
        elif name == "pipe_pressure_drop":
            out = ph.pipe_pressure_drop(a["rho_kg_m3"], a["mu_Pa_s"], a["D_m"], a["L_m"], a["roughness_m"],
                                        m_dot=a.get("m_dot_kg_s"), Q_vol=a.get("Q_vol_m3_s"),
                                        K_minor=a.get("K_minor", 0.0) or 0.0, pump_eff=a.get("pump_eff"))
        elif name == "verify_design":
            out = verify(a.get("design") or {}).as_dict()
        else:
            out = {"error": f"unknown tool {name}"}
    except ph.PhysicsError as e:
        out = {"error": "physically infeasible", "detail": str(e)}
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        out = {"error": "bad input", "detail": f"{type(e).__name__}: {e}"}
    return json.dumps(_round(out))
