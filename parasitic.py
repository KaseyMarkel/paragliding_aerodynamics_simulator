"""
parasitic.py — parasitic (non-wing) drag buildup.

The lifting-line solver gives the wing's induced drag plus the *clean section*
profile drag baked into the airfoil polar. On top of that a real paraglider
carries drag the solver knows nothing about. We build it up as separate,
clearly labelled, additive drag-area terms (Cd * A, in m^2) and then express
each as a drag coefficient referenced to the wing reference area S_ref so it can
be added directly to the solver's CD:

    CD_total = CD_wing(from MachUpX) + CD_canopy_extra + CD_lines + CD_pilot

All parasitic terms are assumed to be:
  * independent of angle of attack (a standard bluff-body approximation), and
  * lift-neutral (they add drag but no lift).
Both are documented simplifications; at a paraglider's near-constant trim AoA
they are reasonable. The pilot argues with the wind at a constant volume,
whatever the trim speed.
"""

from dataclasses import dataclass
from config import Config


@dataclass
class ParasiticBreakdown:
    CD_lines: float
    CD_pilot: float
    CD_canopy: float
    area_lines: float     # drag-area Cd*A, m^2
    area_pilot: float
    S_ref: float

    @property
    def CD_total_parasitic(self) -> float:
        return self.CD_lines + self.CD_pilot + self.CD_canopy


def build_parasitic(cfg: Config, S_ref: float, pilot_drag_scale: float = 1.0) -> ParasiticBreakdown:
    """
    Compute parasitic drag coefficients referenced to S_ref.

    pilot_drag_scale multiplies ONLY the pilot/harness term — used by the
    sensitivity sweep to model a draggier (>1) or cleaner (<1) pilot.
    """
    # Lines: total immersed length x mean diameter gives frontal area.
    area_lines = cfg.line_total_length_m * cfg.line_mean_diameter_m * cfg.line_Cd
    CD_lines = area_lines / S_ref

    # Pilot / harness bluff body.
    area_pilot = cfg.pilot_frontal_area_m2 * cfg.pilot_Cd * pilot_drag_scale
    CD_pilot = area_pilot / S_ref

    # Canopy fabric-wing profile penalty, given directly as a coefficient on S_ref.
    CD_canopy = cfg.canopy_CD_extra

    return ParasiticBreakdown(
        CD_lines=CD_lines,
        CD_pilot=CD_pilot,
        CD_canopy=CD_canopy,
        area_lines=area_lines,
        area_pilot=area_pilot,
        S_ref=S_ref,
    )
