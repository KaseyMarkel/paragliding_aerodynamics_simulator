"""
config.py — every tunable input for the paraglider aerodynamics sim.

This is the single source of truth. Nothing physical is hard-coded elsewhere;
edit the numbers here and re-run `python run.py`. Each field carries units and a
short note on where the value comes from and how confident it is.

Coordinate/units convention: SI throughout (metres, radians unless a name ends
in _deg, Newtons, kg, m/s). Angles exposed to the user are in DEGREES for
readability and converted internally.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Airfoil:
    """
    Thin cambered-plate approximation of a paraglider section.

    KNOWN SIMPLIFICATION: a real paraglider airfoil is a pressurised fabric cell
    with ~1-2% thickness of billow, cell openings and a flexible mean line whose
    camber changes with angle of attack, loading and brake input. We approximate
    it as a rigid thin cambered plate whose section behaviour is linear:

        CL(alpha) = CLa * (alpha - aL0)
        CD(CL)    = CD0 + CD1*CL + CD2*CL**2      (section profile drag only)

    From thin-airfoil theory, a parabolic (circular-arc) mean line of maximum
    camber m (fraction of chord) has CLa = 2*pi /rad and zero-lift angle
    aL0 = -2*m rad. We start from that and knock CLa down slightly for viscous
    and finite-thickness effects. The *extra* drag of the real fabric surface
    (cell openings, ribs, surface roughness) is NOT put here — it lives in the
    parasitic `canopy_CD_extra` term so the two are editable independently.
    """
    camber_fraction: float = 0.035     # m: ~3.5% camber, typical recreational section
    CLa: float = 6.0                   # /rad (thin-airfoil 2*pi=6.283, reduced for viscosity)
    aL0_deg: float = -4.0              # deg. thin-airfoil -2m = -0.07 rad = -4.0 deg (consistent w/ 3.5% camber)
    CD0: float = 0.010                 # section profile drag floor (clean fabric section)
    CD1: float = 0.0                   # linear drag-vs-CL term (kept 0; asymmetric polar not modelled)
    CD2: float = 0.010                 # CL^2 profile-drag growth (viscous separation with loading)
    CL_max: float = 1.5                # section stall ceiling; sweep is kept below this


@dataclass
class Config:
    # ----------------------------------------------------------------- geometry
    # Single arched (anhedral-arc) wing. `span_flat` is the developed/flat span
    # tip-to-tip; the arc pulls the tips down so the *projected* span is smaller.
    span_flat_m: float = 11.0

    # Chord distribution as (span_fraction 0..1 from root to tip, chord in m).
    # Roughly elliptical planform — the shape recreational wings approximate.
    chord_table: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.00, 2.70),
        (0.25, 2.55),
        (0.50, 2.20),
        (0.70, 1.75),
        (0.85, 1.30),
        (1.00, 0.55),
    ])

    # Anhedral arc. Dihedral angle (deg) vs span fraction; NEGATIVE = tips down.
    # A magnitude that grows toward the tip builds the characteristic arc.
    # KNOWN SIMPLIFICATION: modelled as a fixed rigid arc. Real canopy arc breathes
    # with load and is held by the lines (soft-wing FSI), which we do not model.
    dihedral_table: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.00, 0.0),
        (0.50, -18.0),
        (1.00, -45.0),
    ])

    sweep_deg: float = 0.0             # quarter-chord sweep. Kept 0 (documented approximation).
    twist_deg: float = 0.0             # geometric washout. Kept 0.
    grid_N: int = 80                   # lifting-line horseshoe vortices per semispan

    airfoil: Airfoil = field(default_factory=Airfoil)

    # -------------------------------------------------------------- environment
    rho: float = 1.225                 # air density, kg/m^3 (ISA sea level)
    g: float = 9.81                    # gravity, m/s^2

    # -------------------------------------------------------------------- mass
    # All-up weight = pilot + harness + wing + reserve + instruments.
    mass_total_kg: float = 95.0        # typical loaded recreational rig

    # ------------------------------------------------ parasitic drag buildup
    # These are additive drag terms BEYOND the wing's own induced + section drag.
    # Each is converted to a drag-area (Cd*A, m^2) and later referenced to the
    # wing reference area S_ref. Edit freely — they are the "draggier vs cleaner"
    # knobs. See parasitic.py for how they combine.

    # Lines: parameterised as total immersed line length x mean diameter x Cd.
    # A single mean diameter over the whole length OVER-estimates (upper cascade
    # lines are much thinner), so the defaults use an effective mean diameter.
    line_total_length_m: float = 230.0   # summed length of all suspension lines
    line_mean_diameter_m: float = 0.0012 # effective mean diameter (1.2 mm)
    line_Cd: float = 1.0                 # circular cylinder at line Reynolds number (~1e3)

    # Pilot + harness: bluff body. Frontal area x Cd.
    pilot_frontal_area_m2: float = 0.35  # seated pilot in a harness
    pilot_Cd: float = 0.60               # partially faired harness (pod harness lower, open higher)

    # Canopy profile drag EXTRA: the fabric-wing penalty over a clean section
    # (cell openings, ribs, surface texture, trailing-edge). Given directly as a
    # drag coefficient referenced to S_ref, so it does not depend on geometry.
    canopy_CD_extra: float = 0.012

    # ------------------------------------------------------------- analysis
    # Angle-of-attack sweep (body/geometric AoA in deg). Wide enough to bracket
    # min-sink (high alpha) through fast glide (low alpha), below stall.
    alpha_min_deg: float = -1.0
    alpha_max_deg: float = 16.0     # extends past min-sink so it is a true interior minimum (still below stall)
    alpha_step_deg: float = 0.5

    # Pilot-parasitic-drag sensitivity: recompute the polar with pilot drag
    # scaled by (1 +/- this fraction) — the "draggier vs cleaner pilot" question.
    pilot_drag_sensitivity_pct: float = 30.0

    # ------------------------------------------------ sanity-check envelope
    # A recreational wing should land in these ranges. run.py FLAGS (does not
    # tune to fit) if the model falls outside them.
    expected_best_LD: Tuple[float, float] = (8.0, 10.0)
    expected_min_sink_ms: Tuple[float, float] = (1.0, 1.2)


CONFIG = Config()
