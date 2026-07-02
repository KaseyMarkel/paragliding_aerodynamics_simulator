"""
compare_wings.py — run every wing in the catalog and compare their polars.

Produces overlaid speed and glide polars, a printed summary, and a CSV of the
key numbers (best-glide L/D and speed, min sink and speed) versus aspect ratio.
"""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polar import aero_sweep, glide_polar
from geometry import compute_geometry
import wings

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)

# perceptually ordered colours low->high AR
COLORS = ["#2166ac", "#4393c3", "#92c5de", "#f4a582", "#d6604d"]


def run_all():
    results = []
    for name in wings.ORDER:
        cfg = wings.make_config(name)
        geom = compute_geometry(cfg)
        aero, geom = aero_sweep(cfg)
        pts, _ = glide_polar(cfg, aero, geom)
        bg = max(pts, key=lambda p: p.LD)
        ms = min(pts, key=lambda p: p.sink)
        results.append(dict(name=name, label=wings.label(name), cfg=cfg, geom=geom,
                            pts=pts, bg=bg, ms=ms))
    return results


def plot_overlays(results):
    # glide polar (L/D vs speed)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r, c in zip(results, COLORS):
        vx = [p.V_horiz for p in r["pts"]]
        ld = [p.LD for p in r["pts"]]
        ax.plot(vx, ld, "-", color=c, lw=2,
                label=f"{r['label']}  (AR {r['geom'].AR_flat:.1f}, L/D {r['bg'].LD:.1f})")
        ax.plot(r["bg"].V_horiz, r["bg"].LD, "o", color=c, ms=6)
    ax.set_xlabel("horizontal airspeed (m/s)")
    ax.set_ylabel("glide ratio L/D")
    ax.set_title("Glide polar by wing class (best-glide marked)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "compare_glide_polar.png"), dpi=130)
    plt.close(fig)

    # speed polar (sink vs speed)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r, c in zip(results, COLORS):
        vx = [p.V_horiz for p in r["pts"]]
        sink = [p.sink for p in r["pts"]]
        ax.plot(vx, sink, "-", color=c, lw=2, label=f"{r['label']}")
        ax.plot(r["ms"].V_horiz, r["ms"].sink, "s", color=c, ms=6)
    ax.set_xlabel("horizontal airspeed (m/s)")
    ax.set_ylabel("sink rate (m/s)")
    ax.set_title("Speed polar by wing class (min-sink marked)")
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    secax = ax.secondary_xaxis("top", functions=(lambda v: v * 3.6, lambda v: v / 3.6))
    secax.set_xlabel("horizontal airspeed (km/h)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "compare_speed_polar.png"), dpi=130)
    plt.close(fig)


def main():
    print("Running catalog wings ...")
    results = run_all()
    plot_overlays(results)

    with open(os.path.join(OUT, "compare_wings.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wing", "AR_flat", "area_m2", "span_m", "wing_loading_kg_m2",
                    "best_LD", "best_glide_kmh", "min_sink_ms", "min_sink_kmh"])
        for r in results:
            g, bg, ms, cfg = r["geom"], r["bg"], r["ms"], r["cfg"]
            w.writerow([r["label"], f"{g.AR_flat:.2f}", f"{g.S_ref:.1f}", f"{g.span_flat:.2f}",
                        f"{cfg.mass_total_kg/g.S_ref:.2f}", f"{bg.LD:.2f}",
                        f"{bg.V_horiz*3.6:.1f}", f"{ms.sink:.2f}", f"{ms.V_horiz*3.6:.1f}"])

    print("\n%-32s %5s %6s %7s %8s %9s" % ("wing", "AR", "L/D", "@km/h", "minsink", "@km/h"))
    print("-" * 74)
    for r in results:
        g, bg, ms = r["geom"], r["bg"], r["ms"]
        print("%-32s %5.1f %6.2f %7.1f %8.2f %9.1f" %
              (r["label"], g.AR_flat, bg.LD, bg.V_horiz * 3.6, ms.sink, ms.V_horiz * 3.6))
    print(f"\nWrote compare_glide_polar.png, compare_speed_polar.png, compare_wings.csv to {OUT}/")


if __name__ == "__main__":
    main()
