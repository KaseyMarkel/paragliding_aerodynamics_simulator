"""
figures.py — presentation figures: multi-panel composites + the all-wings chart.

Reuses the computation from the other modules (nothing physical is recomputed
differently here) and lays the results out as a few shareable figure sheets:

  fig_single_wing.png     6 panels — the default wing: speed & glide polars,
                          pilot-drag sensitivity, 3D wing, lift distribution, downwash
  fig_wing_comparison.png 4 panels — glide & speed polar overlays, best-L/D-vs-AR,
                          and the all-wings glide chart (incl. chordwise-split A-wing)
  fig_biplane.png         4 panels — spanwise & chordwise induced-drag and L/D curves
  glide_polar_all_wings.png   the standalone all-wings L/D-vs-speed chart

Run: python figures.py   (takes a couple of minutes — it runs every study).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from config import CONFIG
from polar import aero_sweep, glide_polar
from compare_wings import run_all, COLORS
import wings
import biplane
import visualize

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)

BIPLANE_COLOR = "#111111"


def best_glide(pts):
    return max(pts, key=lambda p: p.LD)


def min_sink(pts):
    return min(pts, key=lambda p: p.sink)


# ----------------------------------------------------------------- panel drawers
def draw_speed_polar(ax, pts):
    vx = [p.V_horiz for p in pts]; sk = [p.sink for p in pts]
    bg, ms = best_glide(pts), min_sink(pts)
    ax.plot(vx, sk, "-", color="#1f77b4", lw=2)
    ax.plot([0, bg.V_horiz], [0, bg.sink], "--", color="#d62728", lw=1, alpha=0.7)
    ax.plot(ms.V_horiz, ms.sink, "s", color="#2ca02c", ms=8, label=f"min sink {ms.sink:.2f} m/s")
    ax.plot(bg.V_horiz, bg.sink, "D", color="#d62728", ms=8, label=f"best glide L/D {bg.LD:.1f}")
    ax.invert_yaxis(); ax.set_xlim(left=0)
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("sink rate (m/s)")
    ax.set_title("Speed polar"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


def draw_glide_polar(ax, pts):
    vx = [p.V_horiz for p in pts]; ld = [p.LD for p in pts]
    bg = best_glide(pts)
    ax.plot(vx, ld, "-", color="#9467bd", lw=2)
    ax.plot(bg.V_horiz, bg.LD, "D", color="#d62728", ms=8, label=f"best glide L/D {bg.LD:.1f}")
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("glide ratio L/D")
    ax.set_title("Glide polar"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


def draw_sensitivity(ax, cases):
    colors = {"clean": "#2ca02c", "nominal": "#1f77b4", "draggy": "#d62728"}
    for name, pts in cases.items():
        vx = [p.V_horiz for p in pts]; ld = [p.LD for p in pts]
        bg = best_glide(pts)
        ax.plot(vx, ld, "-", color=colors[name], lw=1.8, label=f"{name}: L/D {bg.LD:.1f}")
        ax.plot(bg.V_horiz, bg.LD, "o", color=colors[name], ms=5)
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("glide ratio L/D")
    ax.set_title("Pilot-drag sensitivity (±30%)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


def draw_wing3d(fig, ax, d, alpha_deg):
    x_le = d["cpx"] + 0.25 * d["chord"]; x_te = d["cpx"] - 0.75 * d["chord"]
    y = d["cpy"]; z = -d["cpz"]; cl = d["section_CL"]
    norm = plt.Normalize(float(np.min(cl)), float(np.max(cl))); cmap = cm.viridis
    faces, fc = [], []
    for i in range(len(y) - 1):
        faces.append([(x_le[i], y[i], z[i]), (x_te[i], y[i], z[i]),
                      (x_te[i + 1], y[i + 1], z[i + 1]), (x_le[i + 1], y[i + 1], z[i + 1])])
        fc.append(cmap(norm(0.5 * (cl[i] + cl[i + 1]))))
    ax.add_collection3d(Poly3DCollection(faces, facecolors=fc, edgecolors=(0, 0, 0, 0.12), linewidths=0.15))
    ax.set_xlim(x_te.min() - 0.5, x_le.max() + 0.5); ax.set_ylim(y.min() - 0.5, y.max() + 0.5)
    ax.set_zlim(z.min() - 0.5, z.max() + 0.5)
    ax.set_box_aspect((np.ptp(x_le) + 1, np.ptp(y), np.ptp(z) + 1))
    ax.set_xticks([-2, -1, 0]); ax.set_zticks([0, -1, -2])
    ax.set_xlabel("x (m)", labelpad=8); ax.set_ylabel("span (m)"); ax.set_zlabel("height", labelpad=2)
    ax.set_title("Arched canopy (colour = local lift)")
    ax.view_init(elev=18, azim=-62)
    m = cm.ScalarMappable(norm=norm, cmap=cmap); m.set_array([])
    fig.colorbar(m, ax=ax, shrink=0.5, pad=0.08, label="section CL")


def draw_lift_dist(ax, d):
    y, circ = d["cpy"], d["circ"]
    ax.fill_between(y, circ, color="#1f77b4", alpha=0.25)
    ax.plot(y, circ, "-", color="#1f77b4", lw=2, label="lifting-line")
    b2 = np.max(np.abs(y))
    ell = np.max(circ) * np.sqrt(np.clip(1 - (y / b2) ** 2, 0, 1))
    ax.plot(y, ell, "--", color="#888", lw=1.2, label="elliptical ref")
    ax.set_xlabel("span position y (m)"); ax.set_ylabel("circulation Γ (∝ lift)")
    ax.set_title("Spanwise lift distribution"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


def draw_downwash(ax, d, alpha_deg):
    y = d["cpy"]; a_eff = np.degrees(d["alpha"])
    ax.axhline(alpha_deg, color="#d62728", ls="--", lw=1.2, label=f"geometric α = {alpha_deg:.1f}°")
    ax.plot(y, a_eff, "-", color="#2ca02c", lw=2, label="effective α (after downwash)")
    ax.fill_between(y, a_eff, alpha_deg, color="#2ca02c", alpha=0.15)
    ax.set_xlabel("span position y (m)"); ax.set_ylabel("angle of attack (deg)")
    ax.set_title("Downwash: tips washed out"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


def draw_compare_glide(ax, results):
    for r, c in zip(results, COLORS):
        vx = [p.V_horiz for p in r["pts"]]; ld = [p.LD for p in r["pts"]]
        ax.plot(vx, ld, "-", color=c, lw=2, label=f"{r['label'].split(' (')[0]} (AR {r['geom'].AR_flat:.1f})")
        ax.plot(r["bg"].V_horiz, r["bg"].LD, "o", color=c, ms=5)
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("glide ratio L/D")
    ax.set_title("Glide polar by wing class"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)


def draw_compare_speed(ax, results):
    for r, c in zip(results, COLORS):
        vx = [p.V_horiz for p in r["pts"]]; sk = [p.sink for p in r["pts"]]
        ax.plot(vx, sk, "-", color=c, lw=2, label=r["label"].split(" (")[0])
        ax.plot(r["ms"].V_horiz, r["ms"].sink, "s", color=c, ms=5)
    ax.invert_yaxis(); ax.set_xlim(left=0)
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("sink rate (m/s)")
    ax.set_title("Speed polar by wing class"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)


def draw_bestLD_bar(ax, results):
    labels = [r["label"].split(" (")[0] for r in results]
    ld = [r["bg"].LD for r in results]
    ax.bar(range(len(ld)), ld, color=COLORS)
    for i, v in enumerate(ld):
        ax.text(i, v + 0.1, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("best-glide L/D"); ax.set_title("Best glide by wing"); ax.grid(True, axis="y", alpha=0.3)


def draw_all_wings_glide(ax, results, cw_same, cw_2x, twin_pts, gap_m, b):
    """L/D vs speed: every catalog wing + the two stacked-biplane concepts."""
    for r, c in zip(results, COLORS):
        vx = [p.V_horiz for p in r["pts"]]; ld = [p.LD for p in r["pts"]]
        ax.plot(vx, ld, "-", color=c, lw=2, label=f"{r['label'].split(' (')[0]} (L/D {r['bg'].LD:.1f})")
        ax.plot(r["bg"].V_horiz, r["bg"].LD, "o", color=c, ms=5)
    for pts, style, tag in [(cw_same, "--", "same lines"), (cw_2x, ":", "2× lines")]:
        vx = [p.V_horiz for p in pts]; ld = [p.LD for p in pts]
        bg = best_glide(pts)
        ax.plot(vx, ld, style, color=BIPLANE_COLOR, lw=2.0,
                label=f"chordwise-split A biplane, {tag} (L/D {bg.LD:.1f})")
        ax.plot(bg.V_horiz, bg.LD, "^", color=BIPLANE_COLOR, ms=6)
    if twin_pts is not None:
        vx = [p.V_horiz for p in twin_pts]; ld = [p.LD for p in twin_pts]
        bg = best_glide(twin_pts)
        ax.plot(vx, ld, "-.", color="#6a3d9a", lw=2.4,
                label=f"two-Enzo biplane, A-wing size (L/D {bg.LD:.1f})")
        ax.plot(bg.V_horiz, bg.LD, "*", color="#6a3d9a", ms=12)
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("glide ratio L/D")
    ax.set_title(f"Every wing + stacked-biplane concepts (gap {gap_m:.1f} m)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7, loc="lower center")


def draw_biplane_induced(ax, study, human):
    rows, split = study["rows"], study["split"]
    rr = [x["r"] for x in rows]
    ax.plot(rr, [x["ind_mx"] for x in rows], "-o", ms=3, color="#1f77b4", label="MachUpX")
    lbl = "Prandtl 2·(1+σ)" if split == "spanwise" else "Prandtl (1+σ)/2"
    ax.plot(rr, [x["ind_pr"] for x in rows], "--", color="#d62728", label=lbl)
    if split == "spanwise":
        ax.axhline(2.0, color="#888", ls=":", lw=1, label="2× floor")
    else:
        ax.axhline(1.0, color="#888", ls=":", lw=1, label="monoplane")
        ax.axhline(0.5, color="#bbb", ls=":", lw=1)
    ax.set_xlabel("gap / baseline span (g/b)"); ax.set_ylabel("induced drag ÷ baseline")
    ax.set_title(f"{human}: induced drag", fontsize=10); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


def draw_biplane_penalty(ax, study, human, gap_m):
    rows, split, b = study["rows"], study["split"], study["b"]
    rr = [x["r"] for x in rows]
    ax.plot(rr, [100 * x["frac"] for x in rows], "-o", ms=3, color="#1f77b4", label="same line drag")
    ax.plot(rr, [100 * x["frac2"] for x in rows], "-s", ms=3, color="#d62728", label="2× line drag")
    ax.axhline(100, color="#888", ls=":", lw=1, label="baseline")
    ax.axvline(gap_m / b, color="#2ca02c", ls="--", lw=1.3, label=f"realistic g/b {gap_m/b:.2f}")
    ax.set_xlabel("gap / baseline span (g/b)"); ax.set_ylabel("% of baseline L/D")
    ax.set_title(f"{human}: L/D retained", fontsize=10); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)


# ----------------------------------------------------------------------- figures
def fig_single_wing():
    aero, geom = aero_sweep(CONFIG)
    nominal, _ = glide_polar(CONFIG, aero, geom)
    clean, _ = glide_polar(CONFIG, aero, geom, pilot_drag_scale=0.7)
    draggy, _ = glide_polar(CONFIG, aero, geom, pilot_drag_scale=1.3)
    bg = best_glide(nominal)
    d, _ = visualize._merged_distribution(bg.alpha_deg)

    fig = plt.figure(figsize=(16, 9))
    draw_speed_polar(fig.add_subplot(2, 3, 1), nominal)
    draw_glide_polar(fig.add_subplot(2, 3, 2), nominal)
    draw_sensitivity(fig.add_subplot(2, 3, 3), {"clean": clean, "nominal": nominal, "draggy": draggy})
    draw_wing3d(fig, fig.add_subplot(2, 3, 4, projection="3d"), d, bg.alpha_deg)
    draw_lift_dist(fig.add_subplot(2, 3, 5), d)
    draw_downwash(fig.add_subplot(2, 3, 6), d, bg.alpha_deg)
    fig.suptitle("Single-wing overview — default recreational config", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT, "fig_single_wing.png"), dpi=130)
    plt.close(fig)


def fig_wing_comparison(results, cw_same, cw_2x, twin_pts, gap_m, b):
    fig = plt.figure(figsize=(15, 10))
    draw_compare_glide(fig.add_subplot(2, 2, 1), results)
    draw_compare_speed(fig.add_subplot(2, 2, 2), results)
    draw_bestLD_bar(fig.add_subplot(2, 2, 3), results)
    draw_all_wings_glide(fig.add_subplot(2, 2, 4), results, cw_same, cw_2x, twin_pts, gap_m, b)
    fig.suptitle("Wing comparison across aspect ratio", fontsize=14, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT, "fig_wing_comparison.png"), dpi=130)
    plt.close(fig)


def fig_biplane(sp, cw, gap_m):
    fig = plt.figure(figsize=(15, 10))
    draw_biplane_induced(fig.add_subplot(2, 2, 1), sp, "Spanwise-chop Enzo")
    draw_biplane_penalty(fig.add_subplot(2, 2, 2), sp, "Spanwise-chop Enzo", gap_m)
    draw_biplane_induced(fig.add_subplot(2, 2, 3), cw, "Chordwise-split A-wing")
    draw_biplane_penalty(fig.add_subplot(2, 2, 4), cw, "Chordwise-split A-wing", gap_m)
    fig.suptitle("Stacked-wing studies — spanwise chop (loses span) vs chordwise split (keeps span)",
                 fontsize=13, y=0.997)
    fig.text(0.5, 0.005, "Chordwise panels are induced-only: half-chord lowers Reynolds; "
             "real profile drag would erode the benefit.", ha="center", fontsize=9, color="#a00", style="italic")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(os.path.join(OUT, "fig_biplane.png"), dpi=130)
    plt.close(fig)


def chart_all_wings_glide(results, cw_same, cw_2x, twin_pts, gap_m, b):
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    draw_all_wings_glide(ax, results, cw_same, cw_2x, twin_pts, gap_m, b)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "glide_polar_all_wings.png"), dpi=140)
    plt.close(fig)


def main():
    gap = biplane.REALISTIC_GAP_M
    print("Running catalog wings ...")
    results = run_all()
    print("Running chordwise A-wing biplane ...")
    cw_study = biplane.compute_study("beginner_A", "chordwise")
    cw_same, cw_2x = biplane.glide_polar_at_gap(cw_study, gap)
    b = cw_study["b"]
    print("Running spanwise Enzo biplane ...")
    sp_study = biplane.compute_study("enzo", "spanwise")
    print("Running two-Enzo biplane ...")
    twin = biplane.enzo_twin_study(gap_m=gap)
    twin_pts = twin["pts_twin"]

    print("Rendering figures ...")
    fig_single_wing()
    fig_wing_comparison(results, cw_same, cw_2x, twin_pts, gap, b)
    fig_biplane(sp_study, cw_study, gap)
    chart_all_wings_glide(results, cw_same, cw_2x, twin_pts, gap, b)
    print(f"\nWrote fig_single_wing.png, fig_wing_comparison.png, fig_biplane.png,")
    print(f"and glide_polar_all_wings.png to {OUT}/")


if __name__ == "__main__":
    main()
