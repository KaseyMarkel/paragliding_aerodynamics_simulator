"""
visualize.py — aerodynamic visuals straight from the lifting-line solution.

These are NOT CFD flow-field pictures (MachUpX is a lifting-line method and does
not compute the flow around the surface). They are the quantities the solver
actually computes, drawn faithfully:

  wing_3d.png          the arced canopy in 3D, each panel coloured by how much
                       lift it makes (local section CL)
  lift_distribution.png  running lift across the span (circulation, which is
                       directly proportional to local lift) — the near-elliptical
                       curve a good wing produces
  downwash.png         the effective angle of attack each section sees. The wing's
                       own downwash washes the tips out to a lower working angle;
                       that fall-off toward the tips IS the downwash effect.

All three are drawn at a chosen operating point (default: the best-glide alpha).
Run standalone (`python visualize.py`) or via run.py.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import machupX as mx
from config import CONFIG as cfg
from geometry import build_scene_and_airplane

OUT = os.path.join(os.path.dirname(__file__), "outputs")


def _merged_distribution(alpha_deg):
    """Solve at alpha and return one span-sorted dict of the per-station arrays."""
    sd, ad, geom = build_scene_and_airplane(cfg)
    scene = mx.Scene(sd)
    scene.add_aircraft("pg", ad, state={"velocity": 10.0, "alpha": alpha_deg})
    scene.solve_forces(dimensional=False, verbose=False)
    dist = scene.distributions()["pg"]

    keys = ["cpx", "cpy", "cpz", "chord", "section_CL", "circ", "alpha"]
    merged = {k: np.concatenate([np.asarray(dist["main_left"][k]),
                                 np.asarray(dist["main_right"][k])]) for k in keys}
    order = np.argsort(merged["cpy"])          # sort tip(-) -> tip(+)
    return {k: v[order] for k, v in merged.items()}, geom


def _wing_3d(d, alpha_deg, path):
    # Quarter-chord control points are at cpx; extend fore/aft by the chord to
    # draw a surface strip. MachUpX body z points DOWN, so negate for a natural
    # "canopy arches up, tips hang down" view.
    x_le = d["cpx"] + 0.25 * d["chord"]
    x_te = d["cpx"] - 0.75 * d["chord"]
    y = d["cpy"]
    z = -d["cpz"]
    cl = d["section_CL"]

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")

    norm = plt.Normalize(vmin=float(np.min(cl)), vmax=float(np.max(cl)))
    cmap = cm.viridis
    faces, facecolors = [], []
    for i in range(len(y) - 1):
        quad = [(x_le[i], y[i], z[i]),
                (x_te[i], y[i], z[i]),
                (x_te[i + 1], y[i + 1], z[i + 1]),
                (x_le[i + 1], y[i + 1], z[i + 1])]
        faces.append(quad)
        facecolors.append(cmap(norm(0.5 * (cl[i] + cl[i + 1]))))
    coll = Poly3DCollection(faces, facecolors=facecolors, edgecolors=(0, 0, 0, 0.15), linewidths=0.2)
    ax.add_collection3d(coll)

    ax.set_xlim(x_te.min() - 0.5, x_le.max() + 0.5)
    ax.set_ylim(y.min() - 0.5, y.max() + 0.5)
    ax.set_zlim(z.min() - 0.5, z.max() + 0.5)
    ax.set_box_aspect((np.ptp(x_le) + 1, np.ptp(y), np.ptp(z) + 1))
    # sparse ticks — the chord (x) and arc height (z) are small next to the span,
    # so the default tick density overlaps into mush.
    ax.set_xticks([-2, -1, 0])
    ax.set_zticks([0, -1, -2])
    ax.set_xlabel("chordwise x (m)", labelpad=12)
    ax.set_ylabel("span y (m)", labelpad=8)
    ax.set_zlabel("height (m)", labelpad=6)
    ax.set_title(f"Arched canopy, coloured by local lift (section CL) @ alpha {alpha_deg:.1f}°")
    ax.view_init(elev=18, azim=-62)
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1, label="local section CL")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _lift_distribution(d, alpha_deg, path):
    y, circ = d["cpy"], d["circ"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(y, circ, color="#1f77b4", alpha=0.25)
    ax.plot(y, circ, "-", color="#1f77b4", lw=2, label="lifting-line result")
    # elliptical reference with the same peak, for shape comparison
    b2 = np.max(np.abs(y))
    ell = np.max(circ) * np.sqrt(np.clip(1 - (y / b2) ** 2, 0, 1))
    ax.plot(y, ell, "--", color="#888", lw=1.2, label="elliptical reference")
    ax.set_xlabel("span position y (m)")
    ax.set_ylabel("circulation Γ  (∝ local lift)")
    ax.set_title(f"Spanwise lift distribution @ alpha {alpha_deg:.1f}°")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _downwash(d, alpha_deg, path):
    y = d["cpy"]
    a_eff = np.degrees(d["alpha"])             # effective AoA each section sees
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(alpha_deg, color="#d62728", ls="--", lw=1.2,
               label=f"geometric alpha = {alpha_deg:.1f}°")
    ax.plot(y, a_eff, "-", color="#2ca02c", lw=2, label="effective AoA (after downwash)")
    ax.fill_between(y, a_eff, alpha_deg, color="#2ca02c", alpha=0.15)
    ax.set_xlabel("span position y (m)")
    ax.set_ylabel("angle of attack (deg)")
    ax.set_title(f"Downwash effect: tips washed out to lower effective AoA @ alpha {alpha_deg:.1f}°")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def generate_visuals(alpha_deg):
    os.makedirs(OUT, exist_ok=True)
    d, _ = _merged_distribution(alpha_deg)
    _wing_3d(d, alpha_deg, os.path.join(OUT, "wing_3d.png"))
    _lift_distribution(d, alpha_deg, os.path.join(OUT, "lift_distribution.png"))
    _downwash(d, alpha_deg, os.path.join(OUT, "downwash.png"))


if __name__ == "__main__":
    # Standalone: find the best-glide alpha, then draw the visuals there.
    from polar import aero_sweep, glide_polar
    aero, geom = aero_sweep(cfg)
    pts, _ = glide_polar(cfg, aero, geom)
    bg = max(pts, key=lambda p: p.LD)
    print(f"Drawing visuals at best-glide alpha = {bg.alpha_deg:.1f}° ...")
    generate_visuals(bg.alpha_deg)
    print(f"Wrote wing_3d.png, lift_distribution.png, downwash.png to {OUT}/")
