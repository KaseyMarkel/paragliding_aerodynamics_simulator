"""
biplane.py — stacked-wing ("double-stack") studies.

Two ways to turn one wing into a stacked biplane, with OPPOSITE consequences for
induced drag:

  SPANWISE split  — cut the span in half: two short wings, each span b/2, area
                    S/2, aspect ratio AR/2. Throws away half the span. Induced
                    drag ∝ L²/b² blows up to 2–4× the fully-wide baseline. This
                    is the pessimistic "cut an Enzo in half" case.

  CHORDWISE split — halve the chord, keep the FULL span: two skinny wings, each
                    span b, area S/2, aspect ratio 2·AR. Keeps the span, so it
                    pays NO span penalty — and the vertical gap gives a classical
                    biplane box benefit, so induced drag actually DROPS to
                    0.5–1.0× the baseline (Prandtl (1+σ)/2). The cost migrates to
                    profile drag (half-chord → lower Reynolds) and line drag (two
                    full-span canopies).

Both are validated against Prandtl's biplane interference factor σ.

SCOPE (unchanged, critical): this is an inviscid, attached-flow, fixed-geometry
lifting-line model. It CANNOT represent cravats, collapses, re-inflation, or any
aeroelastic behaviour — the entire safety rationale for stacking. It answers only
"what glide do you trade," never "is it safer."

REYNOLDS CAVEAT (matters most for the chordwise case): the airfoil polar here is
Reynolds-independent. A chordwise-split wing has ~half the chord and ~half the
Reynolds number, which in reality RAISES its profile-drag coefficient. This model
does not capture that, so the chordwise induced-drag win is reported OPTIMISTICALLY
— real profile drag would erode part of it. Flagged in the output and README.
"""

import csv
import math
import os
from dataclasses import replace, dataclass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import machupX as mx
from polar import AeroPoint, aero_sweep, glide_polar
from geometry import compute_geometry
import wings

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)

# Assumed physically realistic vertical gap for two stacked soft canopies held
# apart by their connecting structure/lines. Stated as an assumption, not a fact.
REALISTIC_GAP_M = 2.5


@dataclass
class _Geom:      # minimal shim: glide_polar only needs S_ref
    S_ref: float


def _airfoil_dict(af, zero_profile=False):
    return {"type": "linear",
            "aL0": math.radians(af.aL0_deg), "CLa": af.CLa,
            "CmL0": -math.pi * af.camber_fraction, "Cma": 0.0,
            "CD0": 0.0 if zero_profile else af.CD0,
            "CD1": 0.0, "CD2": 0.0 if zero_profile else af.CD2,
            "CL_max": af.CL_max}


def _scene_dict(cfg):
    return {"solver": {"type": "nonlinear", "convergence": 1e-10, "max_iterations": 1000},
            "units": "SI", "scene": {"atmosphere": {"rho": cfg.rho}}}


def build_single(cfg, geom, zero_profile=False):
    """Fully-wide baseline: one wing spanning b, area S."""
    airplane = {
        "weight": cfg.mass_total_kg * cfg.g,
        "reference": {"area": geom.S_ref},
        "airfoils": {"a": _airfoil_dict(cfg.airfoil, zero_profile)},
        "wings": {"main": {"ID": 1, "side": "both", "is_main": True,
                           "semispan": geom.span_flat / 2.0,
                           "chord": [[e, c] for e, c in cfg.chord_table],
                           "dihedral": [[e, d] for e, d in cfg.dihedral_table],
                           "airfoil": "a", "grid": {"N": cfg.grid_N}}},
    }
    return _scene_dict(cfg), airplane


def build_stacked(cfg, geom, gap_m, split="spanwise", zero_profile=False):
    """
    Two stacked wings, total area S, vertical gap g, zero stagger.
      spanwise  -> each span b/2, area S/2  (AR/2, half the baseline span)
      chordwise -> each span b,   area S/2  (2·AR, full span, half chord)
    """
    b, S = geom.span_flat, geom.S_ref
    dih = [[e, d] for e, d in cfg.dihedral_table]
    if split == "spanwise":
        span_el, area_el = b / 2.0, S / 2.0
        chord_el = wings._chord_table(span_el, area_el)
    elif split == "chordwise":
        span_el = b                               # full span retained
        chord_el = [(e, 0.5 * c) for e, c in cfg.chord_table]   # half chord -> S/2
    else:
        raise ValueError(split)
    semispan_el = span_el / 2.0
    airplane = {
        "weight": cfg.mass_total_kg * cfg.g,
        "reference": {"area": S},          # reference FULL area so CL/CD compare to baseline
        "airfoils": {"a": _airfoil_dict(cfg.airfoil, zero_profile)},
        "wings": {
            "upper": {"ID": 1, "side": "both", "is_main": True,
                      "connect_to": {"ID": 0, "dx": 0.0, "dy": 0.0, "dz": -gap_m / 2.0},
                      "semispan": semispan_el, "chord": [[e, c] for e, c in chord_el],
                      "dihedral": dih, "airfoil": "a", "grid": {"N": cfg.grid_N}},
            "lower": {"ID": 2, "side": "both", "is_main": False,
                      "connect_to": {"ID": 0, "dx": 0.0, "dy": 0.0, "dz": gap_m / 2.0},
                      "semispan": semispan_el, "chord": [[e, c] for e, c in chord_el],
                      "dihedral": dih, "airfoil": "a", "grid": {"N": cfg.grid_N}},
        },
    }
    return _scene_dict(cfg), airplane


def build_twin(elem_cfg, gap_m, zero_profile=False):
    """
    Two FULL copies of `elem_cfg`'s wing stacked as a same-span biplane (total
    area = 2 x element area). Unlike build_stacked (which splits one wing), this
    stacks two independent identical wings — used for the "two Enzos" concept.
    """
    ge = compute_geometry(elem_cfg)
    total_area = 2.0 * ge.S_ref
    dih = [[e, d] for e, d in elem_cfg.dihedral_table]
    chord = [[e, c] for e, c in elem_cfg.chord_table]
    airplane = {
        "weight": elem_cfg.mass_total_kg * elem_cfg.g,
        "reference": {"area": total_area},
        "airfoils": {"a": _airfoil_dict(elem_cfg.airfoil, zero_profile)},
        "wings": {
            "upper": {"ID": 1, "side": "both", "is_main": True,
                      "connect_to": {"ID": 0, "dx": 0.0, "dy": 0.0, "dz": -gap_m / 2.0},
                      "semispan": ge.span_flat / 2.0, "chord": chord,
                      "dihedral": dih, "airfoil": "a", "grid": {"N": elem_cfg.grid_N}},
            "lower": {"ID": 2, "side": "both", "is_main": False,
                      "connect_to": {"ID": 0, "dx": 0.0, "dy": 0.0, "dz": gap_m / 2.0},
                      "semispan": ge.span_flat / 2.0, "chord": chord,
                      "dihedral": dih, "airfoil": "a", "grid": {"N": elem_cfg.grid_N}},
        },
    }
    return _scene_dict(elem_cfg), airplane, total_area, ge


def _sweep(scene_dict, airplane, cfg):
    scene = mx.Scene(scene_dict)
    scene.add_aircraft("pg", airplane, state={"velocity": 12.0, "alpha": cfg.alpha_min_deg})
    pts, a = [], cfg.alpha_min_deg
    while a <= cfg.alpha_max_deg + 1e-9:
        scene.set_aircraft_state(state={"velocity": 12.0, "alpha": round(a, 4)}, aircraft="pg")
        fm = scene.solve_forces(dimensional=False, verbose=False)["pg"]["total"]
        pts.append(AeroPoint(round(a, 4), fm["CL"], fm["CD"]))
        a += cfg.alpha_step_deg
    return pts


def induced_factor(scene_dict, airplane, cfg, alpha=5.0):
    """k = CDi/CL^2 from a zero-profile-drag solve (CL-independent induced measure)."""
    scene = mx.Scene(scene_dict)
    scene.add_aircraft("pg", airplane, state={"velocity": 12.0, "alpha": alpha})
    fm = scene.solve_forces(dimensional=False, verbose=False)["pg"]["total"]
    return fm["CD"] / fm["CL"] ** 2


def prandtl_sigma(gap_over_elem_span):
    """Curve-fit to Prandtl's biplane interference factor sigma(gap/span)."""
    G = gap_over_elem_span
    return max(0.0, (1.0 - 0.66 * G) / (1.05 + 3.7 * G))


def best_LD(pts):
    return max(pts, key=lambda p: p.LD)


def compute_study(wing_name, split):
    """Gap-sweep computation only (no plotting/IO). Returns a data dict reusable
    by both run_study (standalone) and figures.py (composite panels)."""
    cfg = wings.make_config(wing_name)
    geom = compute_geometry(cfg)
    b, S = geom.span_flat, geom.S_ref
    elem_span = (b / 2.0) if split == "spanwise" else b
    elem_AR = geom.AR_flat / 2.0 if split == "spanwise" else 2.0 * geom.AR_flat

    base_pts, _ = glide_polar(cfg, _sweep(*build_single(cfg, geom), cfg), _Geom(S))
    base_bg = best_LD(base_pts)
    k_base = induced_factor(*build_single(cfg, geom, zero_profile=True), cfg)
    cfg_2line = replace(cfg, line_total_length_m=2.0 * cfg.line_total_length_m)

    ratios = np.round(np.arange(0.05, 0.501, 0.025), 3)
    rows = []
    for r in ratios:
        gap = r * b
        aero_s = _sweep(*build_stacked(cfg, geom, gap, split=split), cfg)
        st = best_LD(glide_polar(cfg, aero_s, _Geom(S))[0])
        st2 = best_LD(glide_polar(cfg_2line, aero_s, _Geom(S))[0])
        k_st = induced_factor(*build_stacked(cfg, geom, gap, split=split, zero_profile=True), cfg)
        sigma = prandtl_sigma(gap / elem_span)
        analytic = 2.0 * (1.0 + sigma) if split == "spanwise" else 0.5 * (1.0 + sigma)
        rows.append(dict(r=float(r), gap=float(gap), LD=st.LD, LD2=st2.LD,
                         frac=st.LD / base_bg.LD, frac2=st2.LD / base_bg.LD,
                         ind_mx=k_st / k_base, ind_pr=analytic))
    return dict(cfg=cfg, cfg_2line=cfg_2line, geom=geom, base_bg=base_bg, k_base=k_base,
                elem_span=elem_span, elem_AR=elem_AR, split=split, wing_name=wing_name,
                b=b, S=S, rows=rows, label=wings.label(wing_name))


def glide_polar_at_gap(study, gap_m):
    """Full glide polar (same-lines, 2x-lines) for the stacked config at one gap."""
    cfg, cfg2, geom, S, split = (study["cfg"], study["cfg_2line"], study["geom"],
                                 study["S"], study["split"])
    aero_s = _sweep(*build_stacked(cfg, geom, gap_m, split=split), cfg)
    pts1, _ = glide_polar(cfg, aero_s, _Geom(S))
    pts2, _ = glide_polar(cfg2, aero_s, _Geom(S))
    return pts1, pts2


def enzo_twin_study(total_area=27.0, gap_m=REALISTIC_GAP_M):
    """
    Two Enzo-tech elements (AR 7.6, clean 2-liner section) stacked as a same-span
    biplane, sized so total area ≈ an A-wing (default 27 m²). Each element is
    total_area/2; both span ~sqrt(AR·area/2), giving an A-wing-like footprint.
    Compared against a single A-wing (same area) and a single full Enzo.

    Note: L/D is weight-independent, so differing masses don't bias the glide
    comparison — only the pilot/harness drag and per-class line drag do (see the
    caveat printed and in the README).
    """
    elem = wings.make_config_area("enzo", total_area / 2.0)
    ge = compute_geometry(elem)
    enzo_full = compute_geometry(wings.make_config("enzo"))
    # two Enzo-class 2-liner canopies; per-element line scaled from full Enzo by span.
    # (Excludes any extra inter-wing bracing — an optimistic line estimate.)
    line_per_elem = wings.CATALOG["enzo"]["line_len"] * ge.span_flat / enzo_full.span_flat
    cfg_sys = replace(elem, line_total_length_m=2.0 * line_per_elem)

    sd, ap, tot, _ = build_twin(elem, gap_m)
    pts_twin = glide_polar(cfg_sys, _sweep(sd, ap, cfg_sys), _Geom(tot))[0]
    bg_twin = best_LD(pts_twin)

    cfgA = wings.make_config_area("beginner_A", total_area)      # A-wing at same area
    aeroA, geomA = aero_sweep(cfgA)
    ptsA = glide_polar(cfgA, aeroA, geomA)[0]; bgA = best_LD(ptsA)
    cfgE = wings.make_config("enzo")                             # single full Enzo (parent)
    aeroE, geomE = aero_sweep(cfgE)
    ptsE = glide_polar(cfgE, aeroE, geomE)[0]; bgE = best_LD(ptsE)

    rows = []
    for r in np.round(np.arange(0.05, 0.501, 0.025), 3):
        gap = r * ge.span_flat
        sd_g, ap_g, tot_g, _ = build_twin(elem, gap)
        ld = best_LD(glide_polar(cfg_sys, _sweep(sd_g, ap_g, cfg_sys), _Geom(tot_g))[0]).LD
        rows.append(dict(r=float(r), gap=float(gap), LD=ld, frac_vs_A=ld / bgA.LD))

    return dict(elem=elem, span=ge.span_flat, total_area=tot, gap_m=gap_m,
                pts_twin=pts_twin, bg_twin=bg_twin, ptsA=ptsA, bgA=bgA,
                ptsE=ptsE, bgE=bgE, rows=rows)


def run_twin_study():
    """Run the two-Enzo biplane study, write CSV + plots, print the headline."""
    st = enzo_twin_study()
    bt, bA, bE = st["bg_twin"], st["bgA"], st["bgE"]
    b, gap = st["span"], st["gap_m"]

    with open(os.path.join(OUT, "biplane_enzo_twin.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["g_over_b", "gap_m", "twin_LD", "twin_frac_of_Awing"])
        for x in st["rows"]:
            w.writerow([f"{x['r']:.3f}", f"{x['gap']:.2f}", f"{x['LD']:.2f}", f"{x['frac_vs_A']:.3f}"])

    # comparison glide polars
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for pts, bg, c, lab in [(st["ptsA"], bA, "#2166ac", f"single A-wing, 27 m² (L/D {bA.LD:.1f})"),
                            (st["ptsE"], bE, "#d6604d", f"single Enzo, 23 m² (L/D {bE.LD:.1f})"),
                            (st["pts_twin"], bt, "#111111", f"two-Enzo biplane, 27 m² (L/D {bt.LD:.1f})")]:
        style = "--" if lab.startswith("two-Enzo") else "-"
        ax.plot([p.V_horiz for p in pts], [p.LD for p in pts], style, color=c, lw=2.2, label=lab)
        ax.plot(bg.V_horiz, bg.LD, "o", color=c, ms=6)
    ax.set_xlabel("horizontal airspeed (m/s)"); ax.set_ylabel("glide ratio L/D")
    ax.set_title("Two-Enzo biplane (A-wing footprint) vs single A-wing and single Enzo")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9, loc="lower center")
    ax.text(0.5, -0.155, "twin credited with Enzo-class low-drag harness; a bulkier "
            "safety harness would lower its L/D toward the A-wing",
            transform=ax.transAxes, ha="center", fontsize=8, color="#a00", style="italic")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "biplane_enzo_twin.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # twin L/D vs gap
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot([x["r"] for x in st["rows"]], [x["LD"] for x in st["rows"]], "-o", ms=4, color="#111111",
            label="two-Enzo biplane")
    ax.axhline(bA.LD, color="#2166ac", ls=":", lw=1.3, label=f"single A-wing ({bA.LD:.1f})")
    ax.axhline(bE.LD, color="#d6604d", ls=":", lw=1.3, label=f"single Enzo ({bE.LD:.1f})")
    ax.axvline(gap / b, color="#2ca02c", ls="--", lw=1.3, label=f"realistic gap {gap:.1f} m (g/b {gap/b:.2f})")
    ax.set_xlabel("gap / element span (g/b)"); ax.set_ylabel("best-glide L/D")
    ax.set_title("Two-Enzo biplane: L/D vs stacking gap")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "biplane_enzo_twin_gap.png"), dpi=130)
    plt.close(fig)

    print("\n=== Two-Enzo biplane (A-wing footprint) ===")
    print(f"element: Enzo AR 7.6, {st['total_area']/2:.1f} m² each, span {b:.2f} m "
          f"(total {st['total_area']:.0f} m², width ~{b:.1f} m vs A-wing ~11.9 m)")
    print(f"  single A-wing (27 m²) .......... L/D {bA.LD:5.2f}")
    print(f"  single Enzo (23 m²) ............ L/D {bE.LD:5.2f}")
    print(f"  two-Enzo biplane (g/b {gap/b:.2f}) . L/D {bt.LD:5.2f}   "
          f"({100*bt.LD/bA.LD:.0f}% of A-wing, {100*bt.LD/bE.LD:.0f}% of Enzo)")
    print("  NOTE: twin credited with Enzo-class low-drag harness (optimistic for a")
    print("        safety wing); line drag excludes inter-wing bracing.")
    return st


def run_study(wing_name, split, prefix, human_title):
    """Run a full gap-sweep study, write CSV + plots, print the headline."""
    study = compute_study(wing_name, split)
    cfg, cfg_2line, geom = study["cfg"], study["cfg_2line"], study["geom"]
    b, S, base_bg, k_base = study["b"], study["S"], study["base_bg"], study["k_base"]
    elem_span, elem_AR, rows = study["elem_span"], study["elem_AR"], study["rows"]
    print(f"\n=== {human_title} ===")
    print(f"baseline {wings.label(wing_name)}: span {b:.2f} m  area {S:.1f} m^2  AR {geom.AR_flat:.2f}")
    print(f"split={split}: each element span {elem_span:.2f} m, AR {elem_AR:.2f}")

    # CSV
    with open(os.path.join(OUT, f"biplane_{prefix}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["g_over_b", "gap_m", "LD_stacked", "LD_stacked_2xline",
                    "frac_of_baseline_LD", "frac_2xline",
                    "induced_ratio_machupx", "induced_ratio_prandtl"])
        for x in rows:
            w.writerow([f"{x['r']:.3f}", f"{x['gap']:.2f}", f"{x['LD']:.2f}", f"{x['LD2']:.2f}",
                        f"{x['frac']:.3f}", f"{x['frac2']:.3f}", f"{x['ind_mx']:.3f}", f"{x['ind_pr']:.3f}"])

    rr = [x["r"] for x in rows]
    # induced-drag ratio plot
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(rr, [x["ind_mx"] for x in rows], "-o", ms=4, color="#1f77b4",
            label="MachUpX  (k_stacked / k_baseline)")
    label_pr = "Prandtl  2·(1+σ)" if split == "spanwise" else "Prandtl  (1+σ)/2"
    ax.plot(rr, [x["ind_pr"] for x in rows], "--", color="#d62728", label=label_pr)
    if split == "spanwise":
        ax.axhline(2.0, color="#888", ls=":", lw=1, label="large-gap limit (2×)")
    else:
        ax.axhline(1.0, color="#888", ls=":", lw=1, label="monoplane (1×)")
        ax.axhline(0.5, color="#bbb", ls=":", lw=1, label="large-gap limit (0.5×)")
    ax.set_xlabel("gap / baseline span  (g/b)")
    ax.set_ylabel("induced drag  ÷  fully-wide baseline")
    ax.set_title(f"{human_title}:\ninduced drag vs Prandtl", fontsize=11)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"biplane_{prefix}_induced.png"), dpi=130); plt.close(fig)

    # L/D fraction retained plot
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(rr, [100 * x["frac"] for x in rows], "-o", ms=4, color="#1f77b4",
            label="stacked (same line drag)")
    ax.plot(rr, [100 * x["frac2"] for x in rows], "-s", ms=4, color="#d62728",
            label="stacked + double line drag")
    ax.axhline(100, color="#888", ls=":", lw=1, label="fully-wide baseline")
    r_real = REALISTIC_GAP_M / b
    ax.axvline(r_real, color="#2ca02c", ls="--", lw=1.5,
               label=f"realistic gap {REALISTIC_GAP_M:.1f} m (g/b {r_real:.2f})")
    ax.set_xlabel("gap / baseline span  (g/b)")
    ax.set_ylabel("% of fully-wide best-glide L/D")
    ax.set_title(f"{human_title}:\nL/D retained vs gap", fontsize=11)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="best")
    if split == "chordwise":
        ax.text(0.5, -0.16, "induced-only — half-chord lowers Reynolds; real profile drag would be higher",
                transform=ax.transAxes, ha="center", fontsize=8, color="#a00", style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"biplane_{prefix}_penalty.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # headline at realistic gap
    gap = REALISTIC_GAP_M
    aero_s = _sweep(*build_stacked(cfg, geom, gap, split=split), cfg)
    st = best_LD(glide_polar(cfg, aero_s, _Geom(S))[0])
    st2 = best_LD(glide_polar(cfg_2line, aero_s, _Geom(S))[0])
    k_st = induced_factor(*build_stacked(cfg, geom, gap, split=split, zero_profile=True), cfg)
    sig = prandtl_sigma(gap / elem_span)
    analytic = 2 * (1 + sig) if split == "spanwise" else 0.5 * (1 + sig)
    print(f"  at realistic gap g={gap:.1f} m (g/b {gap/b:.2f}):")
    print(f"    baseline L/D ................ {base_bg.LD:5.2f}")
    print(f"    stacked L/D (same lines) .... {st.LD:5.2f}  ({100*st.LD/base_bg.LD:5.1f}% of baseline)")
    print(f"    stacked L/D (2× line drag) .. {st2.LD:5.2f}  ({100*st2.LD/base_bg.LD:5.1f}% of baseline)")
    print(f"    induced drag {k_st/k_base:.2f}× baseline  (Prandtl {analytic:.2f}×)")
    if split == "chordwise":
        print("    NOTE: induced-only; half-chord => lower Reynolds => real profile")
        print("          drag would be higher, eroding part of this benefit.")
    return dict(base=base_bg.LD, st=st.LD, st2=st2.LD)


def main():
    run_study("enzo", "spanwise", "spanwise_enzo",
              "Spanwise-chop Enzo (cut span in half)")
    run_study("beginner_A", "chordwise", "chordwise_A",
              "Chordwise-split A-wing (full span, two skinny wings)")
    run_twin_study()
    print("\n" + "=" * 70)
    print("Wrote biplane_spanwise_enzo_*, biplane_chordwise_A_*, biplane_enzo_twin*")
    print("to", OUT + "/")
    print("=" * 70)


if __name__ == "__main__":
    main()
