"""
run.py — end-to-end driver.

Runs the aerodynamic sweep, builds the nominal glide polar plus the pilot-drag
sensitivity cases, writes CSVs, renders plots, extracts best-glide / min-sink
operating points, and runs the sanity checks. It reports whatever the model
produces and FLAGS out-of-range results rather than tuning inputs to fit.

Usage:  python run.py
Outputs land in ./outputs/
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG as cfg
from polar import aero_sweep, glide_polar
from visualize import generate_visuals

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)


def best_glide(points):
    return max(points, key=lambda p: p.LD)


def min_sink(points):
    return min(points, key=lambda p: p.sink)


def write_polar_csv(path, points):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha_deg", "CL", "CD_wing", "CD_parasitic", "CD_total",
                    "L_over_D", "V_true_ms", "V_horiz_ms", "sink_ms", "glide_angle_deg"])
        for p in points:
            w.writerow([f"{p.alpha_deg:.2f}", f"{p.CL:.4f}", f"{p.CD_wing:.5f}",
                        f"{p.CD_parasitic:.5f}", f"{p.CD_total:.5f}", f"{p.LD:.3f}",
                        f"{p.V_true:.3f}", f"{p.V_horiz:.3f}", f"{p.sink:.4f}",
                        f"{p.glide_angle_deg:.3f}"])


def plot_speed_polar(points, path):
    vx = [p.V_horiz for p in points]
    sink = [p.sink for p in points]
    bg, ms = best_glide(points), min_sink(points)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(vx, sink, "-o", ms=3, color="#1f77b4", label="speed polar")
    ax.plot(ms.V_horiz, ms.sink, "s", color="#2ca02c", ms=10,
            label=f"min sink {ms.sink:.2f} m/s @ {ms.V_horiz*3.6:.0f} km/h")
    ax.plot(bg.V_horiz, bg.sink, "D", color="#d62728", ms=9,
            label=f"best glide L/D {bg.LD:.1f} @ {bg.V_horiz*3.6:.0f} km/h")
    # tangent-from-origin line touches the best-glide point
    ax.plot([0, bg.V_horiz], [0, bg.sink], "--", color="#d62728", lw=1, alpha=0.7)
    ax.set_xlabel("horizontal airspeed (m/s)")
    ax.set_ylabel("sink rate (m/s)")
    ax.set_title("Paraglider speed polar")
    ax.invert_yaxis()                      # sink downward on the plot
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    # secondary km/h axis
    secax = ax.secondary_xaxis("top", functions=(lambda v: v * 3.6, lambda v: v / 3.6))
    secax.set_xlabel("horizontal airspeed (km/h)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_glide_polar(points, path):
    vx = [p.V_horiz for p in points]
    ld = [p.LD for p in points]
    bg = best_glide(points)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(vx, ld, "-o", ms=3, color="#9467bd")
    ax.plot(bg.V_horiz, bg.LD, "D", color="#d62728", ms=9,
            label=f"best glide L/D {bg.LD:.1f} @ {bg.V_horiz*3.6:.0f} km/h")
    ax.set_xlabel("horizontal airspeed (m/s)")
    ax.set_ylabel("glide ratio L/D")
    ax.set_title("Paraglider glide polar (L/D vs airspeed)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sensitivity(cases, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"clean": "#2ca02c", "nominal": "#1f77b4", "draggy": "#d62728"}
    for name, pts in cases.items():
        vx = [p.V_horiz for p in pts]
        ld = [p.LD for p in pts]
        bg = best_glide(pts)
        ax.plot(vx, ld, "-", color=colors[name],
                label=f"{name}: best L/D {bg.LD:.1f}")
        ax.plot(bg.V_horiz, bg.LD, "o", color=colors[name], ms=6)
    ax.set_xlabel("horizontal airspeed (m/s)")
    ax.set_ylabel("glide ratio L/D")
    ax.set_title(f"Pilot-drag sensitivity (±{cfg.pilot_drag_sensitivity_pct:.0f}% pilot parasitic drag)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    print("Running MachUpX lifting-line sweep ...")
    aero, geom = aero_sweep(cfg)

    nominal, par = glide_polar(cfg, aero, geom, pilot_drag_scale=1.0)
    s = cfg.pilot_drag_sensitivity_pct / 100.0
    clean, _ = glide_polar(cfg, aero, geom, pilot_drag_scale=1.0 - s)
    draggy, _ = glide_polar(cfg, aero, geom, pilot_drag_scale=1.0 + s)

    # ---- CSV ----
    write_polar_csv(os.path.join(OUT, "polar.csv"), nominal)
    with open(os.path.join(OUT, "sensitivity.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pilot_drag_case", "pilot_drag_scale", "best_LD",
                    "best_glide_V_horiz_ms", "best_glide_alpha_deg",
                    "min_sink_ms", "min_sink_V_horiz_ms"])
        for name, sc, pts in [("clean", 1 - s, clean), ("nominal", 1.0, nominal),
                              ("draggy", 1 + s, draggy)]:
            bg, ms = best_glide(pts), min_sink(pts)
            w.writerow([name, f"{sc:.2f}", f"{bg.LD:.3f}", f"{bg.V_horiz:.3f}",
                        f"{bg.alpha_deg:.2f}", f"{ms.sink:.4f}", f"{ms.V_horiz:.3f}"])

    # ---- plots ----
    plot_speed_polar(nominal, os.path.join(OUT, "speed_polar.png"))
    plot_glide_polar(nominal, os.path.join(OUT, "glide_polar.png"))
    plot_sensitivity({"clean": clean, "nominal": nominal, "draggy": draggy},
                     os.path.join(OUT, "pilot_drag_sensitivity.png"))

    # ---- aerodynamic visuals (3D wing + spanwise distributions) at best glide ----
    bg, ms = best_glide(nominal), min_sink(nominal)
    generate_visuals(bg.alpha_deg)

    # ---- report ----
    print("\n" + "=" * 68)
    print("GEOMETRY")
    print(f"  flat span      {geom.span_flat:5.2f} m   flat area {geom.S_ref:5.2f} m^2   AR_flat {geom.AR_flat:4.2f}")
    print(f"  projected span {geom.span_proj:5.2f} m   proj area {geom.area_proj:5.2f} m^2   AR_proj {geom.AR_proj:4.2f}")
    print(f"  all-up mass    {cfg.mass_total_kg:5.1f} kg  wing loading {cfg.mass_total_kg/geom.S_ref:4.2f} kg/m^2")
    print("\nPARASITIC DRAG BUILDUP (referenced to S_ref)")
    print(f"  lines   Cd*A={par.area_lines:.4f} m^2 -> CD {par.CD_lines:.4f}")
    print(f"  pilot   Cd*A={par.area_pilot:.4f} m^2 -> CD {par.CD_pilot:.4f}")
    print(f"  canopy  (direct)               -> CD {par.CD_canopy:.4f}")
    print(f"  total parasitic                -> CD {par.CD_total_parasitic:.4f}")
    print("\nOPERATING POINTS (nominal)")
    print(f"  best glide : L/D {bg.LD:5.2f}  @ alpha {bg.alpha_deg:4.1f} deg  "
          f"V {bg.V_horiz:4.1f} m/s ({bg.V_horiz*3.6:4.1f} km/h)  sink {bg.sink:.2f} m/s")
    print(f"  min sink   : {ms.sink:4.2f} m/s @ alpha {ms.alpha_deg:4.1f} deg  "
          f"V {ms.V_horiz:4.1f} m/s ({ms.V_horiz*3.6:4.1f} km/h)  L/D {ms.LD:.2f}")
    print("\nPILOT-DRAG SENSITIVITY  (best-glide L/D)")
    for name, pts in [("clean ", clean), ("nominal", nominal), ("draggy", draggy)]:
        print(f"  {name}: L/D {best_glide(pts).LD:5.2f}")

    # ---- sanity check (flag, do not tune) ----
    print("\nSANITY CHECK")
    lo, hi = cfg.expected_best_LD
    slo, shi = cfg.expected_min_sink_ms
    ld_ok = lo <= bg.LD <= hi
    sink_ok = slo <= ms.sink <= shi
    print(f"  best-glide L/D {bg.LD:.2f}  expected {lo}-{hi}  -> {'PASS' if ld_ok else 'FLAG (outside range)'}")
    print(f"  min sink {ms.sink:.2f} m/s  expected {slo}-{shi}  -> {'PASS' if sink_ok else 'FLAG (outside range)'}")
    if not (ld_ok and sink_ok):
        print("  NOTE: results outside the recreational envelope are reported as-is,")
        print("        not tuned to fit. Adjust inputs in config.py knowingly.")
    print("=" * 68)
    print(f"\nWrote CSVs and plots to {OUT}/")


if __name__ == "__main__":
    main()
