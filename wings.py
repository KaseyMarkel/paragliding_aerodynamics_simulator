"""
wings.py — a catalog of representative paraglider wings across the aspect-ratio
range, from a docile beginner glider up to a two-line competition wing.

IMPORTANT: these are *representative* parameter sets chosen to reflect each
wing's CLASS, not official manufacturer data. The aspect ratios are close to the
real flat ARs those wings are known for; areas, line lengths, airfoil cleanliness
and pilot drag are engineering estimates for that class. Edit freely. In
particular the "Ozone LYGHT" figures are an approximation of a light EN-C-class
wing and should not be read as a spec sheet.

Each wing is built by starting from the base Config and overriding:
  * aspect ratio + area  -> span and a scaled chord distribution
  * arc (dihedral) angle
  * airfoil cleanliness (CD0) and canopy profile-drag extra
  * suspension lines: 2-liners (Zeno/Enzo) carry far less line than 3-liners
  * pilot/harness drag (race pods are cleaner than school harnesses)

What actually separates these wings in the model is the honest combination of
higher AR + cleaner section + fewer lines + cleaner harness — not AR alone.
"""

from dataclasses import replace
import math
import numpy as np

from config import Config, Airfoil

# Normalised planform shape (chord / root-chord) vs span fraction, taken from the
# base wing — a realistic paraglider taper with a fast tip. Reused, scaled to each
# wing's span and area so all wings share one planform family.
_SHAPE_ETA = np.array([0.00, 0.25, 0.50, 0.70, 0.85, 1.00])
_SHAPE_C = np.array([1.000, 0.944, 0.815, 0.648, 0.481, 0.204])


def _chord_table(span_flat: float, area: float):
    """Scale the normalised shape so the flat planform integrates to `area`."""
    I = float(np.trapezoid(_SHAPE_C, _SHAPE_ETA))     # ∫ shape dη over 0..1
    # area = 2 * (b/2) * ∫ (k*shape) dη  =>  k = area / (span * I)
    k = area / (span_flat * I)
    return [(float(e), float(k * c)) for e, c in zip(_SHAPE_ETA, _SHAPE_C)]


def _dihedral_table(tip_deg: float):
    return [(0.0, 0.0), (0.5, -tip_deg / 2.5), (1.0, -tip_deg)]


# name -> class overrides. AR is flat aspect ratio; area is flat planform (m^2).
CATALOG = {
    "beginner_A": dict(
        AR=5.2, area=27.0, mass=95.0, arc_tip_deg=48.0,
        camber=0.038, CLa=5.9, aL0_deg=-4.3, CD0=0.011, canopy=0.015,
        line_len=300.0, line_dia=0.0015, pilot_area=0.35, pilot_Cd=0.65,
        label="Beginner (EN-A)"),
    "high_B": dict(
        AR=5.9, area=24.0, mass=95.0, arc_tip_deg=45.0,
        camber=0.035, CLa=6.0, aL0_deg=-4.0, CD0=0.010, canopy=0.013,
        line_len=255.0, line_dia=0.0013, pilot_area=0.35, pilot_Cd=0.60,
        label="High-B (EN-B)"),
    "ozone_lyght": dict(
        AR=6.1, area=22.0, mass=90.0, arc_tip_deg=42.0,
        camber=0.033, CLa=6.05, aL0_deg=-3.8, CD0=0.009, canopy=0.011,
        line_len=250.0, line_dia=0.0011, pilot_area=0.33, pilot_Cd=0.55,
        label="Ozone LYGHT (light EN-C, approx.)"),
    "zeno": dict(
        AR=7.0, area=22.0, mass=95.0, arc_tip_deg=38.0,
        camber=0.032, CLa=6.1, aL0_deg=-3.7, CD0=0.008, canopy=0.009,
        line_len=170.0, line_dia=0.0011, pilot_area=0.32, pilot_Cd=0.50,
        label="Ozone Zeno (EN-D, 2-liner)"),
    "enzo": dict(
        AR=7.6, area=23.0, mass=100.0, arc_tip_deg=36.0,
        camber=0.031, CLa=6.15, aL0_deg=-3.6, CD0=0.008, canopy=0.008,
        line_len=150.0, line_dia=0.0010, pilot_area=0.30, pilot_Cd=0.45,
        label="Ozone Enzo (CCC comp, 2-liner)"),
}

# display order low->high AR
ORDER = ["beginner_A", "high_B", "ozone_lyght", "zeno", "enzo"]


def make_config_area(name: str, area: float) -> Config:
    """Build a Config for a catalog wing scaled to a given flat area (keeps the
    wing's AR, airfoil, arc and per-class drag; span and chord follow from area)."""
    w = CATALOG[name]
    span = math.sqrt(w["AR"] * area)
    airfoil = Airfoil(
        camber_fraction=w["camber"], CLa=w["CLa"], aL0_deg=w["aL0_deg"],
        CD0=w["CD0"], CD1=0.0, CD2=0.010, CL_max=1.5,
    )
    return replace(
        Config(),
        span_flat_m=span,
        chord_table=_chord_table(span, area),
        dihedral_table=_dihedral_table(w["arc_tip_deg"]),
        airfoil=airfoil,
        mass_total_kg=w["mass"],
        line_total_length_m=w["line_len"],
        line_mean_diameter_m=w["line_dia"],
        canopy_CD_extra=w["canopy"],
        pilot_frontal_area_m2=w["pilot_area"],
        pilot_Cd=w["pilot_Cd"],
    )


def make_config(name: str) -> Config:
    """Build a full Config for a named catalog wing at its catalog area."""
    return make_config_area(name, CATALOG[name]["area"])


def label(name: str) -> str:
    return CATALOG[name]["label"]
