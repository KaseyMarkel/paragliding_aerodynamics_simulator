"""
geometry.py — turn a Config into a MachUpX airplane definition.

We build a single main wing (side="both") with a chord distribution and an
anhedral-arc dihedral distribution, using a single thin-cambered-plate "linear"
airfoil. We also compute the flat planform area (used as the aerodynamic
reference area S_ref) and the projected span/area/aspect-ratio for reporting.
"""

import math
from dataclasses import dataclass
import numpy as np

from config import Config


@dataclass
class GeomInfo:
    S_ref: float          # flat planform area, m^2 (aerodynamic reference)
    span_flat: float      # tip-to-tip developed span, m
    span_proj: float      # projected (horizontal) span, m
    area_proj: float      # projected planform area, m^2
    AR_flat: float        # flat aspect ratio
    AR_proj: float        # projected aspect ratio
    mean_chord: float     # area / span


def _interp_table(table, fracs):
    xs = np.array([p[0] for p in table])
    ys = np.array([p[1] for p in table])
    return np.interp(fracs, xs, ys)


def compute_geometry(cfg: Config) -> GeomInfo:
    """Numerically integrate chord and dihedral distributions over one semispan."""
    semispan = cfg.span_flat_m / 2.0
    n = 400
    fr = np.linspace(0.0, 1.0, n)              # span fraction, root->tip
    s = fr * semispan                          # arc-length coordinate along the flat span

    chord = _interp_table(cfg.chord_table, fr)
    dih = np.radians(_interp_table(cfg.dihedral_table, fr))

    # Flat planform area: 2 * integral of chord over the developed semispan.
    S_flat = 2.0 * np.trapezoid(chord, s)

    # Projected geometry: integrate the horizontal component of each span element.
    dy = np.gradient(s)
    horiz = np.cumsum(np.cos(dih) * dy)        # horizontal reach from root
    span_proj = 2.0 * horiz[-1]
    area_proj = 2.0 * np.trapezoid(chord * np.cos(dih), s)

    AR_flat = cfg.span_flat_m ** 2 / S_flat
    AR_proj = span_proj ** 2 / area_proj
    return GeomInfo(
        S_ref=float(S_flat),
        span_flat=float(cfg.span_flat_m),
        span_proj=float(span_proj),
        area_proj=float(area_proj),
        AR_flat=float(AR_flat),
        AR_proj=float(AR_proj),
        mean_chord=float(S_flat / cfg.span_flat_m),
    )


def build_scene_and_airplane(cfg: Config):
    """Return (scene_dict, airplane_dict, GeomInfo) ready for machupX.Scene."""
    geom = compute_geometry(cfg)
    af = cfg.airfoil

    scene_dict = {
        "solver": {"type": "nonlinear", "convergence": 1e-10, "max_iterations": 1000},
        "units": "SI",
        "scene": {"atmosphere": {"rho": cfg.rho}},
    }

    airplane_dict = {
        "weight": cfg.mass_total_kg * cfg.g,   # N (informational; glide solve uses cfg directly)
        "reference": {"area": geom.S_ref},     # S_ref = flat planform area, consistent everywhere
        "airfoils": {
            "plate": {
                "type": "linear",
                "aL0": math.radians(af.aL0_deg),
                "CLa": af.CLa,
                "CmL0": -math.pi * af.camber_fraction,   # thin-airfoil parabolic-camber estimate
                "Cma": 0.0,
                "CD0": af.CD0,
                "CD1": af.CD1,
                "CD2": af.CD2,
                "CL_max": af.CL_max,
            }
        },
        "wings": {
            "main": {
                "ID": 1,
                "side": "both",
                "is_main": True,
                "semispan": cfg.span_flat_m / 2.0,
                "chord": [[p[0], p[1]] for p in cfg.chord_table],
                "sweep": cfg.sweep_deg,
                "dihedral": [[p[0], p[1]] for p in cfg.dihedral_table],
                "twist": cfg.twist_deg,
                "airfoil": "plate",
                "grid": {"N": cfg.grid_N},
            }
        },
    }
    return scene_dict, airplane_dict, geom
