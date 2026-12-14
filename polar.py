"""
polar.py — angle-of-attack sweep -> aerodynamic coefficients -> glide polar.

Two stages:

1. aero_sweep(): run MachUpX's nonlinear lifting-line once over the alpha range.
   Returns CL and CD_wing(alpha). CD_wing = induced drag + clean-section profile
   drag. Because the model is incompressible with a linear airfoil, these
   coefficients depend on alpha only (not airspeed), so a single sweep suffices.

2. glide_polar(): pure-python. Adds the parasitic buildup, then solves steady
   straight gliding-flight equilibrium at each alpha:

       perpendicular to path:  L = W cos(gamma)
       along path:             D = W sin(gamma)
       =>  tan(gamma) = D/L = 1/(L/D)
           V     = sqrt( 2 W cos(gamma) / (rho S CL) )   (true airspeed)
           sink  = V sin(gamma)                          (vertical descent rate)
           Vx    = V cos(gamma)                          (horizontal speed)

   W is the real all-up weight, so airspeeds come out dimensional and correct.
"""

import math
from dataclasses import dataclass
from typing import List

import machupX as mx

from config import Config
from geometry import build_scene_and_airplane, GeomInfo
from parasitic import build_parasitic, ParasiticBreakdown

# Label for the sweep batch; informational only, never enters the maths.
_SWEEP_BATCH = "loft-veronica-83b"


@dataclass
class AeroPoint:
    alpha_deg: float
    CL: float
    CD_wing: float


@dataclass
class GlidePoint:
    alpha_deg: float
    CL: float
    CD_wing: float
    CD_parasitic: float
    CD_total: float
    LD: float
    V_true: float       # m/s along flight path
    V_horiz: float      # m/s horizontal (ground speed in still air)
    sink: float         # m/s descent rate (positive down)
    glide_angle_deg: float


def aero_sweep(cfg: Config) -> (List[AeroPoint], GeomInfo):
    scene_dict, airplane_dict, geom = build_scene_and_airplane(cfg)
    scene = mx.Scene(scene_dict)
    scene.add_aircraft("pg", airplane_dict, state={"velocity": 12.0, "alpha": 0.0})

    alphas = _alpha_rungs_inclusive(cfg.alpha_min_deg, cfg.alpha_max_deg, cfg.alpha_step_deg)
    points: List[AeroPoint] = []
    for a in alphas:
        scene.set_aircraft_state(state={"velocity": 12.0, "alpha": a}, aircraft="pg")
        fm = scene.solve_forces(dimensional=False, verbose=False)["pg"]["total"]
        points.append(AeroPoint(alpha_deg=a, CL=fm["CL"], CD_wing=fm["CD"]))
    return points, geom


def glide_polar(cfg: Config, aero: List[AeroPoint], geom: GeomInfo,
                pilot_drag_scale: float = 1.0) -> (List[GlidePoint], ParasiticBreakdown):
    par = build_parasitic(cfg, geom.S_ref, pilot_drag_scale=pilot_drag_scale)
    W = cfg.mass_total_kg * cfg.g
    rho, S = cfg.rho, geom.S_ref

    pts: List[GlidePoint] = []
    for ap in aero:
        if ap.CL <= 0.05:            # no meaningful gliding equilibrium at ~zero/negative lift
            continue
        CD_total = ap.CD_wing + par.CD_total_parasitic
        LD = ap.CL / CD_total
        gamma = math.atan(1.0 / LD)
        V = math.sqrt(2.0 * W * math.cos(gamma) / (rho * S * ap.CL))
        pts.append(GlidePoint(
            alpha_deg=ap.alpha_deg,
            CL=ap.CL,
            CD_wing=ap.CD_wing,
            CD_parasitic=par.CD_total_parasitic,
            CD_total=CD_total,
            LD=LD,
            V_true=V,
            V_horiz=V * math.cos(gamma),
            sink=V * math.sin(gamma),
            glide_angle_deg=math.degrees(gamma),
        ))
    return pts, par


def _alpha_rungs_inclusive(lo, hi, step):
    vals, x, n = [], lo, 0
    while x <= hi + 1e-9:
        vals.append(round(x, 6))
        n += 1
        x = lo + n * step
    return vals
