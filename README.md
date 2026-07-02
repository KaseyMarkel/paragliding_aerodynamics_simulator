# Paragliding Aerodynamics Simulator

*A laptop-scale paraglider performance model — built by wrapping a mature
lifting-line solver rather than writing one — and what it reveals about a
"cut-in-half-and-stack" biplane wing.*

---

## TL;DR

- Wraps the **MachUpX** numerical lifting-line solver to turn a **parametric
  paraglider** (arched wing + thin-cambered-plate airfoil + an explicit
  parasitic-drag buildup) into **speed and glide polars** in a few seconds on a laptop. No CFD, no GPU.
- **Validated**: a default recreational wing lands at **best glide L/D ≈ 8.4** and
  **min sink ≈ 1.0 m/s** — squarely in the real EN-A/B envelope. The model *flags*
  out-of-range results rather than being tuned to fit.
- Models **five reference wings** from a beginner glider (AR 5.2, L/D 7.6) up to a
  competition wing (AR 7.6, L/D 12.4).
- Uses that machinery to ask a concrete design question: **how much glide do you
  trade by stacking a paraglider as a biplane?** The answer depends entirely on
  *how* you split it — and cross-checks cleanly against **Prandtl's 1924 biplane
  theory**.
- **Scope is honest**: this is inviscid, attached-flow, fixed-geometry aerodynamics.
  It answers *"what glide do you trade,"* never *"is the stacked wing safer"* — the
  collapse/cravat question that is the entire point of the idea.

![Every wing plus both stacked-biplane concepts](assets/glide_polar_all_wings.png)

*Where we're headed: every wing this simulator models, plus two stacked-biplane
concepts, on one glide polar. The rest of this document builds up to it.*

---

## 1. Introduction

A paraglider is a wing with almost nothing to it: no spar, no skin tension you
didn't pump in with air, a pilot dangling several metres below on a web of lines.
Yet the questions pilots ask are the same ones any aircraft designer asks — *how
far does it glide, how slowly does it sink, and how do design choices move those
numbers?*

This project answers the aerodynamic slice of those questions with a deliberately
small model. The guiding principle was **reuse a mature solver, don't write one**:
the physics of a finite wing's lift and induced drag is a solved problem, and a
numerical lifting-line method captures it at exactly the right level of detail for
a soft, low-aspect-ratio wing — while staying cheap enough to sweep dozens of
configurations in seconds.

With that engine in place, the project grows into a small study of one speculative
idea: the **double-stack paraglider** — cutting a wing into two and stacking the
halves as a biplane, in the hope of better collapse resistance. This model can't
speak to the safety claim, but it can put a hard number on the aerodynamic price.

---

## 2. Methods

### 2.1 Why a lifting-line solver (MachUpX)

Three candidates were considered: **MachUpX** (numerical nonlinear lifting-line,
pure Python), **AVL** (vortex-lattice, needs a Fortran binary + text-deck wrapper),
and a hand-rolled **AeroPython**-style lifting line. MachUpX won because it is
pip-installable from source, models **arbitrary geometry** — including the
**dihedral/anhedral distributions** a paraglider arc needs — and returns lift,
induced drag, and full polars from a single scene.

Lifting-line is the right altitude for this problem. A paraglider's performance is
set by **induced drag** (it has a low aspect ratio), **section camber**, and a
large **parasitic** contribution from lines and pilot. None of that needs a panel
method or CFD, both of which would also be overkill on a laptop and genuinely hard
for a flexible fabric wing. *Verified working: MachUpX 2.7.2 on Python 3.14 /
numpy 2.5 / scipy 1.18.*

### 2.2 The parametric wing

A single arched wing (`geometry.py`), defined entirely in `config.py`:

- **Planform** — a flat (developed) span and an elliptical-ish chord distribution.
- **Arc** — an anhedral distribution whose magnitude grows toward the tips. The
  solver integrates this into a curved quarter-chord line, so the arc's real effect
  on span efficiency is *computed*, not assumed.
<img src="assets/wing_3d.png" width="480" alt="Arched canopy coloured by local lift">

*The parametric arched canopy, rendered straight from the solution and coloured by
local lift: the arc carries the load through the middle and washes out toward the
drooping tips.*

- **Airfoil — a thin cambered plate.** A real paraglider "airfoil" is a pressurised
  fabric cell whose camber flexes with load and brake. We approximate it as a rigid
  thin cambered plate with a linear section polar,

$$C_L(\alpha) = C_{L\alpha}\,(\alpha - \alpha_{L0}), \qquad C_D = C_{D0} + C_{D1}C_L + C_{D2}C_L^2,$$

  with defaults from thin-airfoil theory for a ~3.5 % parabolic-camber mean line
  ($C_{L\alpha}\approx 2\pi$, knocked down slightly for viscosity;
  $\alpha_{L0} = -2\times\text{camber}$).

### 2.3 The parasitic-drag buildup

The solver returns the wing's induced drag plus its *clean-section* profile drag.
Everything else a real paraglider drags through the air is added as **separate,
clearly labelled terms** (`parasitic.py`), each referenced to the wing area
$S_\text{ref}$:

$$C_{D,\text{total}} = \underbrace{C_{D,\text{wing}}}_{\text{MachUpX}} + C_{D,\text{canopy}} + C_{D,\text{lines}} + C_{D,\text{pilot}}$$

- **Lines** — total immersed length × mean diameter × $C_d$ (slender-cylinder drag).
- **Pilot/harness** — a bluff body, frontal area × $C_d$.
- **Canopy profile extra** — the fabric-wing penalty over a clean section (cell
  openings, ribs, surface texture), given directly as a coefficient.

Keeping these editable and explicit is deliberate: they are the knobs that separate
a draggy beginner rig from a clean competition wing.

### 2.4 From coefficients to a glide polar

For each angle of attack, the aerodynamic coefficients define a steady, straight
gliding-flight equilibrium (`polar.py`). With glide angle $\gamma$:

$$\tan\gamma = \frac{1}{L/D}, \qquad V = \sqrt{\frac{2W\cos\gamma}{\rho\,S\,C_L}}, \qquad \text{sink} = V\sin\gamma$$

Because $W$ is the true all-up weight, airspeeds come out dimensional and correct.
Sweeping $\alpha$ traces the full polar.

### 2.5 The model at a glance — and validation

![Single-wing overview](assets/fig_single_wing.png)

*The default recreational wing. Top row: the speed polar (with the origin-tangent
line touching best glide), the glide polar, and the pilot-drag sensitivity band.
Bottom row, straight from the lifting-line solution: the arched canopy coloured by
local lift, the near-elliptical spanwise lift distribution, and the downwash — the
wing's own induced flow washing the tips down to a lower effective angle of attack.*

A recreational paraglider should glide at **L/D ≈ 8–10** and sink at
**≈ 1.0–1.2 m/s**. The default configuration (95 kg all-up, 22 m², AR 5.5) produces:

| Quantity | Model | Expected | |
|---|---|---|---|
| Best glide L/D | **8.4** @ 35 km/h | 8–10 | ✅ |
| Min sink | **1.03 m/s** @ 27.5 km/h | 1.0–1.2 | ✅ |
| Wing loading | 4.3 kg/m² | ~3.5–4.5 | ✅ |

The drag split is realistic too: **lines are the single largest parasitic term**,
ahead of canopy and pilot — matching published paraglider breakdowns. The code
*flags* any result outside the envelope rather than tuning inputs to hit it; the
defaults come from defensible ranges and happen to land in range, which is the
check.

> **Reading a speed polar** ([left panel, enlarged](assets/speed_polar.png)):
> airspeed runs left-to-right, sink runs top-to-bottom. The lowest point is
> *minimum sink* (stay up longest); the point a line from the origin just touches
> is *best glide* (go furthest). Everything downstream is derived from this curve.

---

## 3. Results

### 3.1 Across the aspect-ratio range

Five representative wings, from a docile beginner glider to a two-line competition
wing. *(These are representative parameter sets chosen to reflect each **class**,
not manufacturer spec sheets — see `wings.py`.)*

![Wing comparison](assets/fig_wing_comparison.png)

*Glide and speed polars by class; best-glide L/D by wing; and all of them on one
glide chart. Higher-performance wings glide better **and** fly faster — the polars
shift up and to the right.*

| Wing | Flat AR | best-glide L/D | min sink |
|---|---:|---:|---:|
| Beginner (EN-A) | 5.2 | 7.6 | 1.02 |
| High-B (EN-B) | 5.9 | 8.6 | 0.95 |
| Ozone LYGHT (light EN-C, approx.) | 6.1 | 9.3 | 0.90 |
| Ozone Zeno (EN-D, 2-liner) | 7.0 | 11.1 | 0.79 |
| Ozone Enzo (CCC comp, 2-liner) | 7.6 | 12.4 | 0.72 |

The spread is realistic — but the lesson is that **aspect ratio alone doesn't
explain it**. Roughly half the glide gap comes from the competition wings being
**2-liners** (far less line drag) with **cleaner sections**, not from AR. AR is the
headline; line and profile drag are the fine print that matter just as much.

### 3.2 The double-stack question: *how* you split decides everything

Now the speculative idea. Cut a wing in two and stack the halves as a biplane
(same total area, vertical gap $g$, zero stagger). There are two ways to cut, and
they do **opposite** things — because induced drag scales as

$$D_i \propto \frac{L^2}{b^2}.$$

**Span is everything.** A wider wing spreads the same lift over more air and leaves
less energy in its wake.

- **Spanwise chop** — cut the span in half → two short, *low*-aspect wings (AR/2).
  You throw away half your span, so $D_i$ blows up.
- **Chordwise split** — halve the *chord*, keep the *full span* → two skinny,
  *high*-aspect wings (2·AR). You keep your span, and the vertical gap even buys a
  classical biplane "box" benefit.

![Biplane studies](assets/fig_biplane.png)

*Top row — spanwise chop of an Enzo: induced drag climbs to 2–4× the fully-wide
baseline; you keep only ~60–70 % of the glide. Bottom row — chordwise split of an
A-wing: induced drag actually **drops** below the single wing (toward the 0.5×
box-wing floor); glide is roughly break-even. Note the Reynolds caveat on the
chordwise panels.*

Both agree strikingly well with **Prandtl's 1924 biplane interference factor** $\sigma$.
For the spanwise chop the induced-drag ratio to the fully-wide wing is $2(1+\sigma)$;
for the chordwise (same-span) split it is $(1+\sigma)/2$:

![MachUpX vs Prandtl](assets/biplane_spanwise_enzo_induced.png)

*The numerical lifting-line (blue) and the century-old analytic theory (red) lie
almost on top of each other across the whole gap sweep. A satisfying cross-check.*

At a physically plausible gap ($g \approx 2.5$ m):

| | Induced drag vs baseline | Glide retained |
|---|---:|---:|
| **Spanwise-chop Enzo** | 2.6× (worse) | **66 %** (59 % with doubled lines) |
| **Chordwise-split A-wing** | 0.73× (better) | **~98–113 %** |

A key, non-obvious result: for the spanwise chop, the **induced-drag penalty
dominates** (it costs ~34 points of L/D) while doubling the line count costs only
~7. On a high-aspect wing, which is induced-drag-limited to begin with, *halving the
span is the expensive move* — not the extra lines.

### 3.3 Two Enzos in an A-wing's footprint

If keeping the span is what matters, the interesting move isn't to *split* one wing
— it's to *combine* two good ones. Stack **two competition-grade Enzo elements**
(AR 7.6, clean 2-liner section), each ~13.5 m², for a total ~27 m² — the area of an
A-wing. Each element spans ~10.1 m, so the whole craft is actually a touch
**narrower** than a single A-wing (11.9 m). A genuine same-span biplane that keeps
its width.

![Two-Enzo biplane](assets/biplane_enzo_twin.png)

*The two-Enzo biplane (black) sits well above the A-wing it replaces and just below
a full Enzo — near-competition glide in a beginner-sized footprint.*

| Config (best glide) | L/D | vs A-wing |
|---|---:|---:|
| Single A-wing, 27 m² | 7.6 | 100 % |
| **Two-Enzo biplane, 27 m²** | **10.5** | **138 %** |
| Single Enzo, 23 m² (reference) | 12.4 | 164 % |

The stacked pair glides at **L/D 10.5 — 38 % better than the A-wing, and 85 % of a
full Enzo** — because it keeps its span (favourable induced drag), uses clean
sections, and, as a 2-liner, carries little line even with two canopies. It beats
the A-wing across the *entire* range of gaps, not just the plausible one.

*Caveats that make this an optimistic upper bound:* the twin is credited with a
low-drag competition pod harness (a safety-oriented pilot would fly bulkier, pulling
L/D back down), and the line-drag estimate excludes the inter-wing bracing a real
stacked structure would need. L/D is weight-independent, so differing masses do
**not** bias this comparison — only harness and line drag do.

### 3.4 The whole picture

The hero chart at the top of this page collects it all: five real wings, both
chordwise-split A-wing variants (down in the EN-A/B range), and the two-Enzo
biplane reaching up between the EN-C and EN-D wings. The takeaway in one line:

> **The aerodynamic cost of stacking is all about span. Throw span away and you
> lose a third of your glide; keep it and you can match — even beat — the wing you
> started from.**

---

## 4. Scope and limitations

This is a small, honest model. Read this before quoting a number.

**General simplifications** (printed by `run.py`, enforced in code):

1. **Rigid, fixed geometry.** No soft-wing fluid-structure interaction — no
   billowing, arc breathing, or cell pressurisation.
2. **Thin-cambered-plate airfoil.** Section modelled as a rigid linear plate; real
   fabric camber flexes with load and brake.
3. **No pitch trim / control.** We sweep angle of attack and read the polar; a real
   pilot sets the operating point with brake, speedbar, and weight-shift.
4. **AoA-independent, lift-neutral parasitic drag** — a standard bluff-body
   approximation, reasonable at a paraglider's near-constant trim.
5. **Incompressible and Reynolds-independent.** The linear airfoil carries no
   explicit Reynolds dependence — which is why the **chordwise / skinny-wing**
   results are reported as *optimistic*: halving the chord halves the Reynolds
   number and would in reality raise profile drag.

**The big one — what the double-stack study does *not* answer:**

> This inviscid, attached-flow, fixed-geometry model **cannot** represent cravats,
> collapses, re-inflation dynamics, or any aeroelastic behaviour — **the entire
> safety rationale for stacking a wing.** It measures only the glide you trade away.
> Whether a stacked wing is actually more collapse-resistant needs FSI simulation or
> empirical flight testing, and is **flagged as future work, not attempted here.**

**Natural next steps:** a Reynolds-based profile-drag penalty (to make the skinny-wing
cases fair rather than optimistic), and a swept line-drag multiplier.

---

## 5. Reproduce it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # or: pip install git+https://github.com/usuaero/MachUpX.git
.venv/bin/python run.py               # single-wing polars, aero visuals, sanity check
.venv/bin/python compare_wings.py     # the five-wing aspect-ratio comparison
.venv/bin/python biplane.py           # all three stacked-wing studies
.venv/bin/python figures.py           # regenerate the composite figure sheets
```

Everything physical lives in `config.py` and `wings.py` — edit and re-run.

## 6. Repository layout

```
config.py         all parametric inputs for the default wing (single source of truth)
geometry.py       Config -> MachUpX airplane; flat/projected area & aspect ratio
parasitic.py      additive line / pilot / canopy drag buildup
polar.py          MachUpX alpha sweep + glide-equilibrium solve
visualize.py      3D wing + spanwise lift/downwash plots from the solution
wings.py          catalog of five representative wings across aspect ratio
compare_wings.py  overlaid polars + summary across the catalog
biplane.py        stacked-wing studies: spanwise chop, chordwise split, two-Enzo
figures.py        composite multi-panel figure sheets + the all-wings chart
run.py            polars, visuals, operating points, sanity check (default wing)
assets/           figures embedded in this README
outputs/          generated CSVs and PNGs (regenerable; git-ignored)
```

## Acknowledgements & license

Built on the [MachUpX](https://github.com/usuaero/MachUpX) nonlinear lifting-line
solver from the USU AeroLab. Biplane interference cross-checked against Prandtl's
classical 1924 result. Released under the MIT License (see `LICENSE`).

*Wing parameter sets are representative of each class, not official manufacturer
data. Nothing here is flight-tested advice.*
