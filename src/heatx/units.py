"""Unit conversion to the SI basis used by every tool.

Temperatures are carried in degrees Celsius (temperature *differences* are
identical in K and degC). Everything else is strict SI.

The table is deliberately explicit: an engineering agent that silently
guesses units is the most common failure we see in the evals, so the
conversion tool refuses anything it does not recognise.
"""
from __future__ import annotations

_ALIASES = {
    "°c": "c", "degc": "c", "celsius": "c", "°f": "f", "degf": "f",
    "fahrenheit": "f", "kelvin": "k",
    "m^3/s": "m3/s", "m³/s": "m3/s", "m^3/h": "m3/h", "m³/h": "m3/h",
    "l/min": "l/min", "lpm": "l/min", "usgpm": "gpm", "gal/min": "gpm",
    "m^2": "m2", "m²": "m2", "ft^2": "ft2", "ft²": "ft2",
    "j/kg.k": "j/kg-k", "j/(kg k)": "j/kg-k", "j/kgk": "j/kg-k",
    "kj/kg.k": "kj/kg-k", "kj/(kg k)": "kj/kg-k", "kj/kgk": "kj/kg-k",
    "btu/lb.f": "btu/lb-f", "btu/lbf": "btu/lb-f",
    "w/m2.k": "w/m2-k", "w/m2k": "w/m2-k", "w/(m2 k)": "w/m2-k",
    "btu/h.ft2.f": "btu/h-ft2-f", "btu/hr-ft2-f": "btu/h-ft2-f",
    "btu/hr": "btu/h", "kg/m^3": "kg/m3", "kg/m³": "kg/m3",
    "lb/ft^3": "lb/ft3", "pa.s": "pa-s", "pa s": "pa-s", "mpa.s": "mpa-s",
    "centipoise": "cp", "inch": "in", "inches": "in", "feet": "ft",
    "lb/hr": "lb/h", "kg/hr": "kg/h",
}

# unit -> (quantity, factor to SI)
_LINEAR = {
    # mass flow -> kg/s
    "kg/s": ("mass_flow", 1.0), "kg/h": ("mass_flow", 1 / 3600),
    "lb/h": ("mass_flow", 0.45359237 / 3600), "lb/s": ("mass_flow", 0.45359237),
    "t/h": ("mass_flow", 1000 / 3600),
    # volumetric flow -> m3/s
    "m3/s": ("vol_flow", 1.0), "m3/h": ("vol_flow", 1 / 3600),
    "l/s": ("vol_flow", 1e-3), "l/min": ("vol_flow", 1e-3 / 60),
    "gpm": ("vol_flow", 3.785411784e-3 / 60),
    # length -> m
    "m": ("length", 1.0), "cm": ("length", 1e-2), "mm": ("length", 1e-3),
    "um": ("length", 1e-6), "in": ("length", 0.0254), "ft": ("length", 0.3048),
    # area -> m2
    "m2": ("area", 1.0), "ft2": ("area", 0.09290304),
    # specific heat -> J/kg-K
    "j/kg-k": ("cp", 1.0), "kj/kg-k": ("cp", 1000.0), "btu/lb-f": ("cp", 4186.8),
    # heat-transfer coefficient -> W/m2-K
    "w/m2-k": ("U", 1.0), "btu/h-ft2-f": ("U", 5.678263341),
    # power -> W
    "w": ("power", 1.0), "kw": ("power", 1e3), "mw": ("power", 1e6),
    "btu/h": ("power", 0.29307107),
    # pressure -> Pa
    "pa": ("pressure", 1.0), "kpa": ("pressure", 1e3), "bar": ("pressure", 1e5),
    "psi": ("pressure", 6894.757293),
    # density -> kg/m3
    "kg/m3": ("density", 1.0), "lb/ft3": ("density", 16.01846337),
    # dynamic viscosity -> Pa s
    "pa-s": ("viscosity", 1.0), "cp": ("viscosity", 1e-3), "mpa-s": ("viscosity", 1e-3),
}

SI_UNIT = {
    "mass_flow": "kg/s", "vol_flow": "m3/s", "length": "m", "area": "m2",
    "cp": "J/kg-K", "U": "W/m2-K", "power": "W", "pressure": "Pa",
    "density": "kg/m3", "viscosity": "Pa-s", "temperature": "C",
}


def _norm(unit: str) -> str:
    u = unit.strip().lower().replace(" ", " ")
    return _ALIASES.get(u, u)


def to_si(value: float, unit: str) -> tuple[float, str, str]:
    """Return (value_in_SI, quantity, SI unit). Temperatures go to degC."""
    u = _norm(unit)
    if u in ("c", "k", "f"):
        if u == "c":
            v = value
        elif u == "k":
            v = value - 273.15
        else:
            v = (value - 32.0) * 5.0 / 9.0
        return v, "temperature", "C"
    if u not in _LINEAR:
        raise ValueError(f"unknown unit '{unit}'")
    q, k = _LINEAR[u]
    return value * k, q, SI_UNIT[q]
