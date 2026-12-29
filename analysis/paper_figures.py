"""
paper_figures.py: final figures and every number quoted in the paper, from the saved results of the measured data and of
the simulations. It computes no reconstruction: it reads what `fpm_pipeline.py`, `radius_budget.py` and
`../simulations/fpm_simulations.py` wrote, so it runs in about a minute.

Usage:
    python paper_figures.py --data DATA --results RES [--simulations SIM] [--out OUT]

Output in OUT (default <RES>/7_final):
    fig1_measurement … fig5_population, figS_iterations, figS_colours (.pdf and .png)   one function each, `figure_1` … `figure_7`
    numbers.json                                         every number quoted in the text, by name
    numbers.tex                                          the same as LaTeX macros
    particles.csv                                        one row per sphere used in the statistics
A figure whose inputs do not exist yet is skipped with a message.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

import radius_budget as B

# colour-blind safe (Okabe-Ito)
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#7F7F7F"
WIDTH = 5.25                                                      # text width of the journal [in]
SEED = 2026
LABELS = {"h": "array height", "shift": "array shift", "rot": "array rotation", "na": "objective NA",
          "astig": "pupil astigmatism", "defocus": "pupil defocus"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 7.5,
        "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "legend.frameon": False, "savefig.dpi": 400, "pdf.fonttype": 42, "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
    return plt


def panel(ax, letter, dx=-0.02, dy=1.02):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", fontsize=8)


def save(fig, ctx, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ctx.out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  {name}", flush=True)


def field_number(name):
    return int("".join(c for c in name if c.isdigit()) or 0)


def read_rows(path):
    """CSV as a list of dicts, with the numbers converted."""
    def number(v):
        try:
            return float(v)
        except ValueError:
            return v
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def robust_sd(x):
    x = np.asarray(x, float)
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


class Context:
    """Results needed by the figures, read once. `numbers` collects what the text quotes."""

    def __init__(self, data, results, simulations, out):
        self.P, self.cfg, self.sets, self.paths = B.load_context(data, results)
        self.out, self.sim, self.numbers = out, simulations, {}
        os.makedirs(out, exist_ok=True)
        self.sensor, self.geo = B.shared_calibration(self.P, self.paths)
        self.fields = sorted((f for f in self.sets if os.path.exists(os.path.join(self.paths["fields"], f, "cache", "statistics.json"))),
                             key=field_number)
        self.units = B.current_selection(self.P, self.paths, B.read_units(self.paths))
        self.calib = {}
        for f in sorted(self.sets, key=field_number):
            path = os.path.join(self.paths["calib"], f"{f}.json")
            if os.path.exists(path):
                self.calib[f] = self.P._json_load(path)
        self.kappa = 1.292 / 1.28                                 # measured pixel (stage micrometer) / nominal pixel

    def stage(self, field, name):
        return self.P._read_stage(os.path.join(self.paths["fields"], field, "cache"), name)[0]

    def simulation(self, study, name):
        """Rows of a CSV of the simulations (full size if it exists, quick otherwise)."""
        for size in ("full", "quick"):
            rows = read_rows(os.path.join(self.sim or "", f"{study}_{size}", f"{name}.csv"))
            if rows:
                return rows
        return []

    def put(self, **kw):
        self.numbers.update({k: (v.item() if isinstance(v, np.generic) else v) for k, v in kw.items()})


# ================================================================================================ population
def population(ctx):
    """Spheres of the statistics, all fields: dict of arrays."""
    cols = {k: [] for k in ("field", "k", "x_um", "y_um", "R_um", "dn", "u_R_um", "u_dn", "chi2_red", "dz_um", "phase_rad")}
    counts = {}
    for f in ctx.fields:
        table, fit, stat = (ctx.stage(f, n) for n in ("reclassification", "metrology", "statistics"))
        ks = np.flatnonzero(np.asarray(stat["sel"], bool))
        poor = (np.asarray(table["category"]) == "isolated") & (fit["flag"] == 0) & (np.nan_to_num(fit["chi2_red"]) >= ctx.cfg.stat_chi2_max)
        debris = (np.asarray(table["category"]) == "negative") & np.isfinite(fit["chi2_red"])
        ctx.debris_chi2 = getattr(ctx, "debris_chi2", []) + list(fit["chi2_red"][debris])
        counts["poor_fit"] = counts.get("poor_fit", 0) + int(poor.sum())
        for c, n in zip(*np.unique(np.asarray(table["category"]).astype(str), return_counts=True)):
            counts[c] = counts.get(c, 0) + int(n)
        cols["field"] += [f] * len(ks)
        for name, v in (("k", ks), ("x_um", table["x_um"][ks]), ("y_um", table["y_um"][ks]), ("R_um", fit["R_um"][ks]), ("dn", fit["dn"][ks]),
                        ("u_R_um", fit["u_R_est_um"][ks]), ("u_dn", fit["u_dn_est"][ks]), ("chi2_red", fit["chi2_red"][ks]),
                        ("dz_um", fit["dz_um"][ks]), ("phase_rad", 4 * np.pi * fit["dn"][ks] * fit["R_um"][ks] / ctx.cfg.lambda_um)):
            cols[name] += list(np.asarray(v, float))
    p = {k: np.array(v) for k, v in cols.items()}
    with open(os.path.join(ctx.out, "particles.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(p))
        w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in zip(*(p[k].tolist() for k in p))])
    return p, counts


# ================================================================================================ figure 1: the measurement
def sphere_patch(ctx, rec, table, fit, k):
    """Patch of the reconstruction around particle k and the fitted model on the same pixels: (measured phase, model phase,
    weights, distance to the fitted centre [µm], pixel [µm], ideal unfiltered phase as a function of the distance)."""
    P, cfg, dx, nas = ctx.P, ctx.cfg, float(rec["dx_hr_um"]), float(rec["na_synth"])
    n = int(np.ceil(max(cfg.met_side_min_um, cfg.met_side_fac * table["D_eq_um"][k]) / dx / 2) * 2)
    dil = max(int(round(cfg.lambda_um / (2 * nas) / dx)), 1)
    patch, weight, i0, j0, _ = P._particle_patch(rec["obj"], table["seg_labels"], k, table["y_um"][k] / dx, table["x_um"][k] / dx, n,
                                                 float(table["dz_focus_um"][k]), dil, dx, cfg)
    kk, kr, yy, xx, nodes = P._patch_grid(n, dx, cfg)
    pupil = P._aperture_on_patch(n, dx, nas, rec["coverage_k"], cfg)
    y0, x0 = fit["y0_um"][k] - i0 * dx, fit["x0_um"][k] - j0 * dx
    R, dn, dz = fit["R_um"][k], fit["dn"][k], fit["dz_um"][k] - table["dz_focus_um"][k]
    seed = np.array([y0, x0, R, dn, 1.0, 0.0, 0.0, 0.0, dz])
    p, *_ = P._fit_one(patch, weight, dx, pupil, seed, cfg, 1.0)       # same minimum: recovers the background of the patch
    model = P._sphere_field(p, kk, kr, pupil, yy, xx, cfg, nodes)
    background = p[4] * np.exp(1j * (p[5] + p[6] * yy + p[7] * xx))
    corner = n // 2 * dx                                          # yy and xx are zero at the centre; the fitted centre counts from the corner
    r = np.hypot(yy + corner - p[0], xx + corner - p[1])
    ideal = lambda q: 4 * np.pi * p[3] / cfg.lambda_um * np.sqrt(np.maximum(p[2] ** 2 - q ** 2, 0))
    return np.angle(patch / background), np.angle(model / background), weight, r, dx, ideal, p


def radial(phase, weight, r, step=0.3, r_max=7.0):
    edges = np.arange(0, r_max + step, step)
    i = np.digitize(r.ravel(), edges) - 1
    ok = (weight.ravel() > 0) & (i < len(edges) - 1)
    n = np.bincount(i[ok], minlength=len(edges) - 1)
    m = np.bincount(i[ok], phase.ravel()[ok], minlength=len(edges) - 1) / np.maximum(n, 1)
    return (edges[:-1] + edges[1:])[n > 0] / 2, m[n > 0]


def draw_setup(ax):
    """Sketch of the microscope with the calibrated parameters."""
    ax.set(xlim=(-3.4, 3.6), ylim=(-1.0, 9.1), aspect="equal")
    ax.axis("off")
    for x in np.linspace(-2.4, 2.4, 9):
        on = abs(x - 1.2) < 0.01
        ax.plot(x, 0.28, "o", ms=3.2 if on else 2.4, color=RED if on else "0.6", mew=0)
    ax.add_patch(__import__("matplotlib").patches.Rectangle((-2.7, -0.12), 5.4, 0.25, color="0.35", lw=0))
    ax.fill([1.2, -0.55, 0.55], [0.35, 4.1, 4.1], color=RED, alpha=0.13, lw=0)
    ax.plot([-1.9, 1.9], [4.1, 4.1], color="0.3", lw=1.6, solid_capstyle="butt")
    for x in (-0.35, 0.05, 0.4):
        ax.plot(x, 4.32, "o", ms=2.8, color=BLUE, mew=0)
    ax.add_patch(__import__("matplotlib").patches.Ellipse((0, 5.9), 3.0, 0.62, fc="#DCEAF5", ec=BLUE, lw=0.8))
    ax.plot([-1.5, -0.62], [6.75, 6.75], color=ORANGE, lw=1.8)
    ax.plot([0.62, 1.5], [6.75, 6.75], color=ORANGE, lw=1.8)
    ax.add_patch(__import__("matplotlib").patches.Rectangle((-1.2, 8.35), 2.4, 0.5, fc="0.85", ec="0.35", lw=0.8))
    kw = dict(fontsize=6.5, va="center")
    ax.annotate("", (-2.95, 0.28), (-2.95, 4.1), arrowprops=dict(arrowstyle="<->", lw=0.7, color="k", shrinkA=0, shrinkB=0))
    ax.text(-3.1, 2.2, "$h$", ha="right", **kw)
    ax.annotate("", (0.75, -0.7), (-0.75, -0.7), arrowprops=dict(arrowstyle="<->", lw=0.7, color="k"))
    ax.text(0.95, -0.75, "shift, rotation", ha="left", **kw)
    ax.text(2.05, 4.1, "sample", ha="left", **kw)
    ax.text(1.65, 5.75, "objective", ha="left", **kw)
    ax.text(1.65, 6.95, "pupil: NA, defocus,\nastigmatism", ha="left", color="#A66F00", linespacing=1.0, **kw)
    ax.text(1.35, 8.6, "camera", ha="left", **kw)
    ax.text(2.85, 0.1, "LED array", ha="left", **kw)


def figure_1(ctx, pop):
    """What is measured: the instrument, a field with its fitted particles and one particle of each contrast."""
    import matplotlib.pyplot as plt
    counts = {f: int((pop["field"] == f).sum()) for f in ctx.fields}
    field = max(counts, key=counts.get)
    rec, table, fit = (ctx.stage(field, n) for n in ("reconstruction", "reclassification", "metrology"))
    ks = pop["k"][pop["field"] == field].astype(int)
    dx, phase = float(rec["dx_hr_um"]), np.angle(rec["obj"])
    fig = plt.figure(figsize=(WIDTH, 2.95))
    left = fig.add_gridspec(2, 1, left=0.0, right=0.36, top=1, bottom=0, hspace=0.12, height_ratios=(1, 1.15))
    right = fig.add_gridspec(2, 3, left=0.44, right=0.79, top=0.93, bottom=0.12, wspace=0.08, hspace=0.38)
    gs = fig.add_gridspec(2, 1, left=0.86, right=1.05, top=0.93, bottom=0.12, hspace=0.38)
    a = fig.add_subplot(left[0])
    draw_setup(a)
    panel(a, "a", 0.02, 0.93)
    b = fig.add_subplot(left[1])
    L = phase.shape[0] * dx
    im = b.imshow(phase, extent=(0, L, L, 0), cmap="gray", vmin=-1.0, vmax=1.6, interpolation="none")
    for k in ks:
        b.add_patch(plt.Circle((fit["x0_um"][k], fit["y0_um"][k]), 7, fill=False, ec=SKY, lw=0.5))
    b.plot([L - 125, L - 25], [L - 22] * 2, color="w", lw=1.6)
    b.set(xticks=[], yticks=[])
    for s in b.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=b, fraction=0.045, pad=0.03)
    cb.set_label("phase (rad)", labelpad=1)
    cb.outline.set_linewidth(0.4)
    panel(b, "b")
    # one typical sphere of each contrast group, in the whole data set: closest to the median R and Δn of its group
    split = ctx.numbers.get("dnSplit", 0.031)
    for row, (sel, letters) in enumerate(((pop["dn"] < split, "cd"), (pop["dn"] >= split, "ef"))):
        i = np.flatnonzero(sel)
        if not len(i):
            continue
        z = np.hypot((pop["R_um"][i] / np.median(pop["R_um"][i]) - 1) / 0.1, (pop["dn"][i] / np.median(pop["dn"][i]) - 1) / 0.1)
        z = z + 0.3 * np.abs(np.log(pop["chi2_red"][i] / np.median(pop["chi2_red"][i])))
        j = i[np.argmin(z)]
        f, k = pop["field"][j], int(pop["k"][j])
        r_, t_, a_ = (ctx.stage(f, n) for n in ("reconstruction", "reclassification", "metrology"))
        data, model, w, r, dxp, ideal, p = sphere_patch(ctx, r_, t_, a_, k)
        half, c = 6.0, np.unravel_index(np.argmin(r), r.shape)
        m = int(half / dxp)
        crop = np.s_[max(c[0] - m, 0):c[0] + m, max(c[1] - m, 0):c[1] + m]
        top = np.ceil(10 * max(data[crop].max(), model[crop].max())) / 10
        for col, (img, name) in enumerate(((data, "measured"), (model, "model"), (np.where(w > 0, data - model, np.nan), "difference"))):
            ax = fig.add_subplot(right[row, col])
            ax.imshow(img[crop], cmap="gray", vmin=-0.35 * top, vmax=top, extent=(-half, half, half, -half), interpolation="none")
            ax.add_patch(plt.Circle((0, 0), p[2], fill=False, ec=ORANGE, lw=0.6, ls=":"))
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(name, pad=3)
            if col == 0:
                panel(ax, letters[0])
                ax.plot([1.3, 5.3], [5.2] * 2, color="w", lw=1.4)
        ax = fig.add_subplot(gs[row])
        q = np.linspace(0, 6.5, 200)
        ax.plot(q, ideal(q), color=GREY, lw=0.8, ls="--", label="sphere")
        ax.plot(*radial(model, w, r), color=RED, lw=1.1, label="through FPM")
        ax.plot(*radial(data, w, r), "o", ms=2.4, color=BLUE, mew=0, label="measured")
        ax.axvline(p[2], color=ORANGE, lw=0.7, ls=":")
        ax.set(xlim=(0, 6.2), ylim=(-0.12 * top, 1.45 * max(top, ideal(0))))
        ax.set_ylabel("phase (rad)", labelpad=1)
        ax.set_xlabel("distance (µm)" if row else "")
        ax.text(1.0, 0.98 if row else 0.6, f"$R$ = {p[2]:.2f} µm\n$\\Delta n$ = {p[3]:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        if row == 0:
            ax.legend(loc="upper right", fontsize=5.8, handlelength=1.3, borderaxespad=0, labelspacing=0.25)
        panel(ax, letters[1], -0.2)
    ctx.put(figOneField=field_number(field), figOneCount=len(ks))
    save(fig, ctx, "fig1_measurement")


# ================================================================================================ figure 2: what moves the radius
def simulated_units(ctx, contrast=""):
    """Spheres of the simulated sweep (S7) in the form of `radius_budget.read_units`: {(field, case): columns}. `contrast`:
    "_dn0.022" for the sweep with the contrast of most measured particles, "" for the one with 0.045."""
    units = {}
    for r in read_rows(os.path.join(ctx.sim or "", f"S7_full{contrast}", "S7_spheres.csv")):
        units.setdefault((r["seed"], r["case"]), []).append(r)
    out = {}
    for key, rows in units.items():
        c = {k: np.array([float(r[q]) for r in rows]) for k, q in (("R_um", "R_um"), ("dn", "dn"), ("am", "a_m_um"), ("opd_um", "opd_free_um"))}
        out[key] = dict(c, k=np.arange(len(rows)), flag=np.array([0 if r["accepted"] in (1.0, "True") and r["inverted"] not in (1.0, "True") else 1 for r in rows]))
    return out


def camel(case):
    return "".join(w.capitalize() for w in case.replace("+", "_plus").replace("-", "_minus").replace("1", "_one").replace("2", "_two").split("_"))


def percent(rows):
    """Changes of `radius_budget.summary_rows`, from 100·ln(ratio) to per cent."""
    keys = [f"{o}_{q}" for o in ("R", "dn", "Rdn", "R3dn", "am") for q in ("pct", "lo", "hi")]
    return [dict(r, **{k: 100 * float(np.expm1(r[k] / 100)) for k in keys}) for r in rows]


def put_changes(ctx, changes, prefix=""):
    for r in changes:
        key = prefix + camel(r["case"])
        ctx.put(**{f"dR{key}": r["R_pct"], f"dR{key}Lo": r["R_lo"], f"dR{key}Hi": r["R_hi"], f"dn{key}": r["dn_pct"], f"dn{key}Lo": r["dn_lo"],
                   f"dn{key}Hi": r["dn_hi"], f"opd{key}": r["Rdn_pct"], f"psd{key}": r["particle_sd_pct"], f"nf{key}": r["n_fields"], f"np{key}": r["n_particles"], f"vol{key}": r["R3dn_pct"], f"volLo{key}": r["R3dn_lo"], f"volHi{key}": r["R3dn_hi"]})


def results_of(ctx):
    """(changes, budget) of the measured data, of the simulation with contrast 0.022 and of the one with 0.045. The budgets of
    the simulations use the MEASURED spread of the parameters. Cases with fewer than ten particles left are dropped."""
    if not hasattr(ctx, "_results"):
        out = []
        for units, tag in ((ctx.units, ""), (simulated_units(ctx, "_dn0.022"), "Sim"), (simulated_units(ctx), "SimHigh")):
            changes, budget = B.summary_rows(units, ctx.calib, np.random.default_rng(SEED))
            changes = [r for r in percent(changes) if r["n_particles"] >= 10]
            put_changes(ctx, changes, tag)
            out.append((changes, budget))
        measured, simulated, simulated_high = out
        for rows, tag in ((measured[1], ""), (simulated[1], "Sim"), (simulated_high[1], "SimHigh")):
            for r in rows:
                key = f"{tag}{r['observable'].capitalize()}{r['parameter'].capitalize()}"
                ctx.put(**{f"u{key}": r["u_pct"], f"u{key}Lo": r["u_lo"], f"u{key}Hi": r["u_hi"], f"odd{key}": r["odd_pct"], f"even{key}": r["even_pct"]})
            for obs in ("R", "dn"):
                u = [r["u_pct"] for r in rows if r["observable"] == obs]
                if u:
                    ctx.put(**{f"u{tag}{obs.capitalize()}Total": float(np.sqrt(np.sum(np.square(u)))), f"u{tag}{obs.capitalize()}Max": max(u)})
        ctx._results = (measured, simulated, simulated_high)
        for obs in ("R", "dn"):                                   # pupil refined in every tile against the same tiles with it fixed
            g = B.paired_changes(ctx.units, "tiles_refined", obs, reference="tiles")
            if g:
                est, lo, hi, _ = B.hierarchical_median(list(g.values()), np.random.default_rng(SEED))
                key = f"tile{obs.capitalize()}"
                ctx.put(**{key: 100 * float(np.expm1(est)), f"{key}Lo": 100 * float(np.expm1(lo)), f"{key}Hi": 100 * float(np.expm1(hi)), "tileFields": len(g),
                           "tileN": int(sum(map(len, g.values())))})
        for case, ref in (("refined", "base"), ("mirrored", "base"), ("tiles_refined", "tiles")):   # change of the reconstruction cost
            c = [ctx.units[f, case]["cost"] / ctx.units[f, ref]["cost"] - 1 for f in ctx.fields if (f, case) in ctx.units and (f, ref) in ctx.units]
            if c:
                ctx.put(**{f"cost{camel(case)}": 100 * float(np.mean(c))})
        ctx.put(costSpreadSteps=100 * max([abs(ctx.units[f, c]["cost"] / ctx.units[f, "base"]["cost"] - 1) for f, c in ctx.units if c[-1] in "+-"], default=0.0))
        for case in ("mirrored", "no_pupil", "no_astig"):         # particles followed, before losing those that cannot be fitted
            ctx.put(**{f"npAll{camel(case)}": int(sum(B.valid(ctx.units[f, "base"]).sum() for f in ctx.fields if (f, case) in ctx.units and (f, "base") in ctx.units))})
        d = [r for r in measured[1] if r["observable"] == "dn" and r["parameter"] == "defocus"]
        if d:
            ctx.put(defocusForOne=1.0 / (abs(d[0]["odd_pct"]) / d[0]["step"]))   # defocus error that changes the contrast by 1 %
        h = [r for r in measured[1] if r["observable"] == "R" and r["parameter"] == "h"]
        if h:
            ctx.put(heightExponent=h[0]["S_per_unit"] * ctx.numbers["calH"])
    return ctx._results


def predicted_changes(ctx, budget, observable):
    """Change (%) expected in each field from its own calibration: sum of a·δ + b·δ² over the parameters, with δ = calibration
    of the field − shared calibration. {"own_pose": {field: %}, "own_pupil": {...}}. The shift enters through the mean of its
    two components and the astigmatism through its component along the shared one."""
    rows = {r["parameter"]: r for r in budget if r["observable"] == observable}
    g, half = ctx.geo, np.array([(ctx.geo.aberr_um[0] - ctx.geo.aberr_um[1]) / 2, ctx.geo.aberr_um[2]])
    out = {"own_pose": {}, "own_pupil": {}}
    for f, c in ctx.calib.items():
        a = np.array([(c["aberr_um"][0] - c["aberr_um"][1]) / 2, c["aberr_um"][2]])
        d = dict(h=c["h_mm"] + g.t_m[2] * 1e3, shift=(c["tx_mm"] - g.t_m[0] * 1e3 + c["ty_mm"] - g.t_m[1] * 1e3) / 2,
                 rot=c["rot_deg"] - np.degrees(g.rz_rad), na=c["na"] - g.na, defocus=c["defocus_um"] - sum(g.aberr_um[:2]) / 2,
                 astig=float((a - half) @ half / (half @ half)))
        for case, names in (("own_pose", ("h", "shift", "rot", "na")), ("own_pupil", ("defocus", "astig"))):
            if all(n in rows for n in names):
                t = {n: d[n] / rows[n]["step"] for n in names}
                out[case][f] = float(sum(rows[n]["odd_pct"] * t[n] + rows[n]["even_pct"] * t[n] ** 2 for n in names))
    return out


def figure_2(ctx, pop):
    """The main result: the error of (a) the radius and (b) the contrast that the real calibration error of each parameter
    produces, measured and simulated; (c) every field reconstructed with its own calibration instead of the shared one."""
    import matplotlib.pyplot as plt
    (_, measured), (_, simulated), _ = results_of(ctx)
    if not measured:
        return print("  fig2: no ± pairs yet")
    fig = plt.figure(figsize=(WIDTH, 3.75))
    top = fig.add_gridspec(1, 2, top=1.0, bottom=0.56, wspace=0.1)
    low = fig.add_gridspec(1, 2, top=0.40, bottom=0.0, wspace=0.28)
    names = [r["parameter"] for r in sorted((r for r in measured if r["observable"] == "dn"), key=lambda r: r["u_pct"])]
    for col, (obs, title) in enumerate((("R", "radius $R$"), ("dn", "index contrast $\\Delta n$"))):
        a = fig.add_subplot(top[col])
        for rows, dy, marker, colour, face, label in ((measured, 0.14, "o", BLUE, BLUE, "measured"), (simulated, -0.16, "D", RED, "w", "simulated")):
            v = {r["parameter"]: r for r in rows if r["observable"] == obs}
            for i, n in enumerate(names):
                if n in v:
                    a.plot([max(v[n]["u_lo"], 1e-3), v[n]["u_hi"]], [i + dy] * 2, color=colour, lw=1.0)
                    a.plot(v[n]["u_pct"], i + dy, marker, ms=4 if marker == "o" else 3.4, mfc=face, mec=colour, mew=0.9, label=label if i == 0 else None)
        a.set(xscale="log", xlabel="error caused by the calibration (%)", ylim=(-0.6, len(names) - 0.4), xlim=(0.008, 8))
        a.set_yticks(range(len(names)), [LABELS[n] for n in names] if col == 0 else [""] * len(names))
        a.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        a.set_title(title)
        a.grid(axis="x", color="0.9", lw=0.5)
        a.set_axisbelow(True)
        if col == 0:
            a.legend(loc="lower right", handletextpad=0.2)
        panel(a, "ab"[col], -0.02)
    rng = np.random.default_rng(SEED)
    predictions = {obs: predicted_changes(ctx, measured, obs) for obs in ("R", "dn")}
    for obs, q in predictions.items():                            # all parameters together, with the eleven real deviations
        joint = np.array([q["own_pose"][f] + q["own_pupil"][f] for f in q["own_pose"] if f in q["own_pupil"]])
        if len(joint):
            both = joint - joint.mean()
            ctx.put(**{f"joint{obs.capitalize()}": float(np.sqrt((both ** 2).sum() / (len(joint) - 1)))})
        for case in ("own_pose", "own_pupil"):
            m = {f: 100 * float(np.median(v)) for f, v in B.paired_changes(ctx.units, case, obs).items() if f in q[case]}
            if len(m) > 3:
                x, y = np.array([q[case][f] for f in m]), np.array(list(m.values()))
                ctx.put(**{f"pred{camel(case)}{obs.capitalize()}Rms": float(np.sqrt(np.mean((x - y) ** 2))), f"pred{camel(case)}{obs.capitalize()}Corr": float(np.corrcoef(x, y)[0, 1])})
    for col, obs in enumerate(("R", "dn")):
        b = fig.add_subplot(low[col])
        for case, colour, dx, marker, label in (("own_pose", BLUE, -0.16, "o", "own array pose and NA"), ("own_pupil", ORANGE, 0.16, "s", "own pupil")):
            g, expected = B.paired_changes(ctx.units, case, obs), predictions[obs][case]
            for f, e in expected.items():
                if f in g:
                    b.plot(field_number(f) + dx + 0.13, e, "_", ms=5, color="k", mew=1.0, label="expected" if case == "own_pose" and f == next(iter(g)) else None)
            for f, v in g.items():
                boot = np.median(v[rng.integers(0, len(v), (4000, len(v)))], 1)
                x = field_number(f) + dx
                b.plot([x, x], 100 * np.percentile(boot, [2.5, 97.5]), color=colour, lw=0.9)
                b.plot(x, 100 * np.median(v), marker, ms=3.4, color=colour, mew=0, label=label if f == next(iter(g)) else None)
            med = 100 * np.array([np.median(v) for v in g.values()])
            if len(med):
                key = f"{camel(case)}{obs.capitalize()}"
                ctx.put(**{f"swap{key}Rms": float(np.sqrt(np.mean(med ** 2))), f"swap{key}Max": float(np.abs(med).max()), f"swap{key}N": len(med)})
        b.axhline(0, color="k", lw=0.5)
        b.set(xlabel="field of view", ylabel="change of $R$ (%)" if obs == "R" else "change of $\\Delta n$ (%)", xticks=range(1, 12), xlim=(0.4, 11.6))
        if col == 0 and b.get_legend_handles_labels()[0]:
            lo, hi = b.get_ylim()
            b.set_ylim(lo, hi + 0.35 * (hi - lo))
            b.legend(loc="upper left", ncols=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0)
        panel(b, "cd"[col], -0.08)
    save(fig, ctx, "fig2_parameters")


# ================================================================================================ figure 3: discrete choices
def figure_3(ctx, pop):
    """Discrete choices, which change the result much more than the error of any parameter."""
    import matplotlib.pyplot as plt
    folder = os.path.join(ctx.paths["out"], "orientation")
    tests = {}
    for f in sorted(ctx.sets, key=field_number):
        path = os.path.join(folder, f"{f}.json")
        if os.path.exists(path):
            tests[f] = ctx.P._json_load(path)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.35), gridspec_kw=dict(wspace=0.26, width_ratios=(1.3, 1)))
    # (a) discrete choices: change of radius and contrast, measured and simulated
    (measured, _), (simulated, _), (simulated_high, _) = results_of(ctx)
    done = {r["case"] for r in simulated}                          # mirrored camera: no sphere of contrast 0.022 can be fitted
    simulated = simulated + [r for r in simulated_high if r["case"] not in done]
    cases = (("mirrored", "mirrored camera"), ("no_pupil", "no pupil calibration"), ("no_astig", "no astigmatism"),
             ("tiles_refined", "pupil refined,\n100-pixel tiles"), ("refined", "pupil refined,\nwhole field"))
    # refining the pupil in tiles is compared with the same tiles and the pupil fixed; simulated: S10, 100 pixels, low contrast
    n = ctx.numbers
    tiles = [dict(case="tiles_refined", R_pct=n["tileR"], R_lo=n["tileRLo"], R_hi=n["tileRHi"], dn_pct=n["tileDn"], dn_lo=n["tileDnLo"], dn_hi=n["tileDnHi"])] if "tileR" in n else []
    measured = [r for r in measured if r["case"] != "tiles_refined"] + tiles
    crops = [r for r in ctx.simulation("S10", "S10_crop") if r["field"] == "dense" and r["side_px"] == 100 and r["dn_true"] < 0.03]
    crops = {str(r["epry"]).replace(".0", ""): r for r in crops}
    if "60" in crops and "fixed" in crops:
        d = {o: crops["60"][f"{o}_bias_pct"] - crops["fixed"][f"{o}_bias_pct"] for o in ("R", "dn")}
        simulated = simulated + [dict(case="tiles_refined", **{f"{o}_{q}": d[o] for o in d for q in ("pct", "lo", "hi")})]
        ctx.put(simTileR=d["R"], simTileDn=d["dn"])
    for rows, dy, face, mark in ((measured, 0.13, None, "measured"), (simulated, -0.15, "w", "simulated")):
        v = {r["case"]: r for r in rows}
        for obs, colour, shape in (("R", BLUE, "o"), ("dn", ORANGE, "s")):
            for i, (case, _) in enumerate(cases):
                if case in v:
                    a.plot([v[case][f"{obs}_lo"], v[case][f"{obs}_hi"]], [i + dy] * 2, color=colour, lw=0.9)
                    a.plot(v[case][f"{obs}_pct"], i + dy, shape, ms=3.6, mfc=face or colour, mec=colour, mew=0.8,
                           label=("$R$" if obs == "R" else "$\\Delta n$") + ", " + mark if case == "refined" or (case == "tiles_refined" and mark == "simulated") else None)
    a.axvline(0, color="k", lw=0.5)
    a.set_yticks(range(len(cases)), [t for _, t in cases], linespacing=0.95)
    a.set(xlabel="change (%)", ylim=(-0.6, len(cases) - 0.4), xlim=(-63, 37))
    a.legend(loc="upper left", fontsize=5.8, handletextpad=0.2, labelspacing=0.3, borderaxespad=0)
    panel(a, "a", -0.12)
    # (b) which data reveal the mirrored camera
    if tests:
        x = np.array([field_number(f) for f in tests])
        circles = np.array([t[1]["rms_na"] / t[0]["rms_na"] for t in tests.values()])
        images = np.array([t[1]["chi2_median"] / t[0]["chi2_median"] for t in tests.values()])
        b.axhline(1, color="k", lw=0.5)
        b.plot(x - 0.12, circles, "o", ms=3.8, color=BLUE, mew=0, label="bright-field circles")
        b.plot(x + 0.12, images, "s", ms=3.4, color=ORANGE, mew=0, label="LEDs left out")
        b.set(yscale="log", ylim=(0.8, 6.5))
        b.set_yticks([1, 2, 3, 5], ["1", "2", "3", "5"])
        b.minorticks_off()
        wins = [(np.asarray(t[0]["chi2_led"]) < np.asarray(t[1]["chi2_led"])).mean() for t in tests.values()]
        ctx.put(orientFields=len(tests), orientCircleWins=int((circles > 1.01).sum()), orientCircleMin=float(circles.min()), orientCircleMax=float(circles.max()),
                orientCircleMedian=float(np.median(circles)), orientWins=int((images > 1.01).sum()), orientLosses=int((images < 0.99).sum()),
                orientLedsMedian=100 * float(np.median(wins)))
    b.set(xlabel="field of view", ylabel="error, mirrored / correct", xticks=range(1, 12))
    b.legend(loc="upper left", handletextpad=0.2, borderaxespad=0)
    panel(b, "b", -0.12)
    save(fig, ctx, "fig3_choices")


def figure_6(ctx, pop):
    """Supplement: number of iterations with the pupil kept at its calibrated value or refined (measured data)."""
    import matplotlib.pyplot as plt
    if not any(p.startswith("iterations_") for p in os.listdir(ctx.paths["out"])):
        return print("  figS_iterations: run `radius_budget.py iterations` first")
    fig, (c, d) = plt.subplots(1, 2, figsize=(WIDTH, 1.9), gridspec_kw=dict(wspace=0.36))
    for path in sorted(os.listdir(ctx.paths["out"])):
        if not (path.startswith("iterations_") and path.endswith(".npz")):
            continue
        field, mode = path[:-4].split("_")[1:]
        with np.load(os.path.join(ctx.paths["out"], path)) as z:
            steps, R, chi2, flag = z["steps"], z["R_um"], np.median(z["chi2_held_out"], 1), z["flag"]
        ok = np.isfinite(R).all(0) & ((np.nan_to_num(flag, nan=1).astype(int) & 3) == 0).all(0)
        change = 100 * (np.median(R[:, ok] / R[0, ok], 1) - 1)
        colour, ls = (BLUE, "-") if mode == "fixed" else (GREEN, "--")
        marker = "o" if field_number(field) == min(field_number(p.split("_")[1]) for p in os.listdir(ctx.paths["out"]) if p.startswith("iterations_")) else "^"
        c.plot(steps, change, ls, marker=marker, ms=2.8, color=colour, mew=0, label=f"{mode} pupil, field {field_number(field)}")
        d.plot(steps, 100 * (chi2 / chi2[0] - 1), ls, marker=marker, ms=2.8, color=colour, mew=0)
        key = f"{mode.capitalize()}{'ABCDEFGHIJK'[field_number(field) - 1]}"
        ctx.put(**{f"itR{key}": float(change[-1]), f"itRlate{key}": float(change[-1] - change[list(steps).index(60)]), f"itChi{key}": float(100 * (chi2[-1] / chi2[0] - 1)),
                   f"itMaxR{key}": float(100 * np.abs(R[-1, ok] / R[0, ok] - 1).max()), f"itN{key}": int(ok.sum())})
    c.axhline(0, color="k", lw=0.4)
    c.set(xlabel="iterations", ylabel="change of the radius (%)", xscale="log")
    d.set(xlabel="iterations", ylabel="change of the left-out $\\chi^2$ (%)", xscale="log")
    for q in (c, d):
        q.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
        q.minorticks_off()
    if c.get_legend_handles_labels()[0]:
        c.legend(loc="best", fontsize=5.8, labelspacing=0.3)
    panel(c, "a", -0.12)
    panel(d, "b", -0.12)
    save(fig, ctx, "figS_iterations")


# ================================================================================================ figure 4: precision and accuracy
def figure_4(ctx, pop):
    """(a, b) The same spheres in two reconstructions from complementary LEDs. (c) Radius from the fit against a radius computed
    without a fit. (d) Simulated fields: fitted radius against the true one."""
    import matplotlib.pyplot as plt
    fig, ((a, a2), (b, c)) = plt.subplots(2, 2, figsize=(WIDTH, 3.9), gridspec_kw=dict(wspace=0.32, hspace=0.42))
    d, u, mean, fields, d_dn, d_vol = [], [], [], [], [], []
    for f in ctx.fields:
        if (f, "half_A") not in ctx.units or (f, "half_B") not in ctx.units:
            continue
        A, H = ctx.units[f, "half_A"], ctx.units[f, "half_B"]
        ok = B.valid(A) & B.valid(H)
        d += list(np.log(A["R_um"] / H["R_um"])[ok])
        d_dn += list(np.log(A["dn"] / H["dn"])[ok])
        d_vol += list(np.log(A["R_um"] ** 3 * A["dn"] / (H["R_um"] ** 3 * H["dn"]))[ok])
        u += list(np.hypot(A["u_R_est_um"] / A["R_um"], H["u_R_est_um"] / H["R_um"])[ok])
        mean += list(((A["R_um"] + H["R_um"]) / 2)[ok])
        fields += [f] * int(ok.sum())
    d, u, mean = (100 * np.array(d), 100 * np.array(u), np.array(mean))
    if len(d):
        s = robust_sd(d)
        for ax, v, name, key in ((a, d, "radius", "R"), (a2, 100 * np.array(d_dn), "contrast", "Dn")):
            m, w = float(np.median(v)), robust_sd(v)
            ax.plot(mean, v, "o", ms=2, color=BLUE, alpha=0.6, mew=0)
            ax.axhspan(m - w, m + w, color=BLUE, alpha=0.12, lw=0)
            ax.axhline(m, color=BLUE, lw=0.9)
            ax.axhline(0, color="k", lw=0.4)
            lim = 1.15 * np.percentile(np.abs(v), 98)
            ax.set(xlabel="radius (µm)", ylabel=f"{name}, A $-$ B (%)", ylim=(-lim, lim))
            by_field = [np.median(v[np.array(fields) == f]) for f in dict.fromkeys(fields)]
            ctx.put(**{f"half{key}Median": 100 * float(np.expm1(m / 100)), f"half{key}Sd": w, f"half{key}One": w / np.sqrt(2), f"half{key}Outside": int((np.abs(v) > lim).sum()),
                       f"half{key}SameSign": int(sum(np.sign(q) == np.sign(m) for q in by_field))})
        ctx.put(halfVolMedian=100 * float(np.expm1(np.median(d_vol))), halfCorr=float(np.corrcoef(d, d_dn)[0, 1]))
        rng = np.random.default_rng(SEED)
        field_med = [np.median(d[np.array(fields) == f]) for f in dict.fromkeys(fields)]
        boot = [robust_sd(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
        ctx.put(halfN=len(d), halfSd=s, halfSdLo=float(np.percentile(boot, 2.5)), halfSdHi=float(np.percentile(boot, 97.5)), halfOne=s / np.sqrt(2),
                halfPredicted=float(np.median(u)), halfRatio=s / float(np.median(u)), halfInsideTwo=100 * float((np.abs(d) < 2 * u).mean()),
                halfFieldSd=float(np.std(field_med, ddof=1)) if len(field_med) > 1 else float("nan"))
    panel(a, "a", -0.12)
    panel(a2, "b", -0.12)
    R, am = [], []
    for f in ctx.fields:
        if (f, "base") in ctx.units:
            v = ctx.units[f, "base"]
            ok = B.valid(v)
            R += list(v["R_um"][ok])
            am += list(v["am"][ok])
    R, am = np.array(R), np.array(am)
    ok = np.isfinite(am) & (am > 0)
    if ok.any():
        b.plot([0, 6], [0, 6], color="k", lw=0.5)
        b.plot(R[ok], am[ok], "o", ms=2, color=BLUE, alpha=0.6, mew=0)
        lim = (1.2, 1.08 * np.percentile(np.r_[R, am[ok]], 99.5))
        b.set(xlabel="fitted radius (µm)", ylabel="fit-free radius (µm)", xlim=lim, ylim=lim, aspect="equal")
        ratio = am[ok] / R[ok]
        rng = np.random.default_rng(SEED)
        boot = np.median(ratio[rng.integers(0, len(ratio), (4000, len(ratio)))], 1)
        ctx.put(amRatio=float(np.median(ratio)), amRatioLo=float(np.percentile(boot, 2.5)), amRatioHi=float(np.percentile(boot, 97.5)), amSd=100 * robust_sd(ratio))
    panel(b, "c", -0.12)
    simulated_accuracy(ctx, c)
    panel(c, "d", -0.12)
    save(fig, ctx, "fig4_precision")


def simulated_accuracy(ctx, ax):
    """Error of the fitted radius of simulated spheres with the correct calibration and the images of the experiment (S6)."""
    rows = [r for r in ctx.simulation("S6", "S6_spheres") if r["case"] == "experiment" and np.isfinite(r["R_um"]) and r["accepted"] in (1.0, "True")]
    if not rows:
        return
    lim = 0.0
    for name, contrast, colour, marker, dx in (("Low", 0.02, BLUE, "o", -0.04), ("High", 0.042, RED, "s", 0.04)):
        q = [r for r in rows if abs(r["dn_true"] - contrast) < 1e-6]
        t, e = np.array([r["R_true_um"] for r in q]), 100 * np.array([r["R_um"] / r["R_true_um"] - 1 for r in q])
        d = 100 * np.array([r["dn"] / r["dn_true"] - 1 for r in q])
        ax.plot(t + dx, e, marker, ms=2.4, color=colour, alpha=0.7, mew=0, label=f"$\\Delta n$ = {contrast:g}")
        lim = max(lim, np.abs(e).max())
        fields = [np.median(e[[r["seed"] == f for r in q]]) for f in sorted({r["seed"] for r in q})]
        ctx.put(**{f"accR{name}": float(np.median(e)), f"accRsd{name}": float(np.std(e, ddof=1)), f"accDn{name}": float(np.median(d)), f"accDnSd{name}": float(np.std(d, ddof=1)),
                   f"accN{name}": len(q), f"accFieldMax{name}": float(np.abs(fields).max()), "accFields": len(fields)})
    ax.axhline(0, color="k", lw=0.4)
    ax.set(xlabel="true radius (µm)", ylabel="error of the fit (%)", ylim=(-1.6 * lim, 1.25 * lim))
    ax.legend(loc="lower center", handletextpad=0.1, borderaxespad=0, labelspacing=0.2)
    e = np.array([100 * abs(r["R_um"] / r["R_true_um"] - 1) for r in rows])
    ctx.put(accWithin=float(np.percentile(e, 90)))
    for r in ctx.simulation("S10", "S10_crop"):                   # pupil refined on small images
        side, it, name = int(r["side_px"]), r["epry"], "Low" if r["dn_true"] < 0.03 else "High"
        words = {100: "A", 140: "B", 200: "C"}
        if r["field"] == "dense":
            tag = "Fixed" if it == "fixed" else {10: "Ten", 60: "Sixty", 200: "TwoHundred"}[int(it)]
            ctx.put(**{f"crop{words[side]}{tag}{name}": r["R_bias_pct"]})


# ================================================================================================ figure 5: the particles
def figure_5(ctx, pop):
    """The measured population: radius and contrast of every sphere, and the radius by field."""
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.2), gridspec_kw=dict(wspace=0.3, width_ratios=(1.1, 1)))
    low = pop["dn"] < ctx.numbers["dnSplit"]
    a.plot(pop["R_um"][low], pop["dn"][low], "o", ms=2.6, color=BLUE, alpha=0.65, mew=0)
    a.plot(pop["R_um"][~low], pop["dn"][~low], "o", ms=2.6, color=RED, alpha=0.65, mew=0)
    a.set(xlabel="radius (µm)", ylabel="index contrast $\\Delta n$", ylim=(0, 0.075))
    panel(a, "a", -0.12)
    rng = np.random.default_rng(1)
    for f in ctx.fields:
        s = pop["field"] == f
        x = field_number(f) + rng.uniform(-0.17, 0.17, s.sum())
        b.scatter(x, pop["R_um"][s], s=4, c=np.where(low[s], BLUE, RED), alpha=0.6, lw=0)
        b.plot([field_number(f) - 0.33, field_number(f) + 0.33], [np.median(pop["R_um"][s])] * 2, color="k", lw=1)
    b.set(xlabel="field of view", ylabel="radius (µm)", xticks=range(1, 12))
    panel(b, "b", -0.12)
    save(fig, ctx, "fig5_population")


def population_numbers(ctx, pop, counts):
    from scipy import stats
    R, dn = pop["R_um"], pop["dn"]
    # two contrast groups: cut that separates best the two means of ln Δn (Otsu criterion)
    x = np.sort(np.log(dn))
    between = [i * (len(x) - i) * (x[:i].mean() - x[i:].mean()) ** 2 for i in range(3, len(x) - 3)]
    split = float(np.exp((x[int(np.argmax(between)) + 2] + x[int(np.argmax(between)) + 3]) / 2))
    low = dn < split
    med = np.array([np.median(R[pop["field"] == f]) for f in ctx.fields if (pop["field"] == f).any()])
    ctx.put(nSpheres=len(R), nFields=len(ctx.fields), Rmedian=float(np.median(R)), Rmean=float(R.mean()), Rsd=float(R.std(ddof=1)), dnSplit=split,
            nLow=int(low.sum()), nHigh=int((~low).sum()), dnLow=float(np.median(dn[low])), dnLowSd=robust_sd(dn[low]), dnHigh=float(np.median(dn[~low])),
            dnHighSd=robust_sd(dn[~low]), RLow=float(np.median(R[low])), RHigh=float(np.median(R[~low])), RfieldSd=float(med.std(ddof=1)) if len(med) > 1 else 0.0,
            chiMedian=float(np.median(pop["chi2_red"])), chiDebrisRatio=float(np.median(ctx.debris_chi2) / np.median(pop["chi2_red"])) if ctx.debris_chi2 else float("nan"), uRmedian=float(np.median(pop["u_R_um"])), uRrel=100 * float(np.median(pop["u_R_um"] / R)),
            spearman=float(stats.spearmanr(R, dn)[0]), phaseMax=float(pop["phase_rad"].max()), counts=counts)
    g, v = ctx.geo, B.split_pupil(ctx.geo.aberr_um)
    ctx.put(calH=-g.t_m[2] * 1e3, calTx=g.t_m[0] * 1e3, calTy=g.t_m[1] * 1e3, calRot=float(np.degrees(g.rz_rad)), calNA=g.na, calDefocus=v[0], calAstig=v[1],
            calAxis=v[2], kappa=ctx.kappa)
    if len(ctx.calib) > 2:
        spread, val = B.parameter_spread(ctx.calib)
        for k, x in val.items():
            key = "".join(w.capitalize() for w in k.split("_"))
            ctx.put(**{f"mean{key}": float(x.mean()), f"sd{key}": float(x.std(ddof=1))})
        ctx.put(spreadAstigPct=100 * spread["astig"], nCal=len(ctx.calib), spreadShift=spread["shift"])
    for k in ("Low", "High"):                                     # particle index, with the measured pixel size
        ctx.put(**{f"nIndex{k}": ctx.cfg.n_medium + ctx.numbers[f"dn{k}"] / ctx.kappa})
    ctx.put(RmedianScaled=ctx.numbers["Rmedian"] * ctx.kappa, KdnE=ctx.sensor.K_dn_e, uK=ctx.sensor.u_K, varDark=ctx.sensor.s0_dn2)


CASE_LABELS = {"own_pose": "own pose and NA", "own_pupil": "own pupil", "h+": "height $+2$ mm", "h-": "height $-2$ mm", "shift+": "shift $+0.5$ mm",
               "shift-": "shift $-0.5$ mm", "rot+": "rotation $+0.5^\\circ$", "rot-": "rotation $-0.5^\\circ$", "na+": "NA $+0.002$", "na-": "NA $-0.002$",
               "astig+": "astigmatism $\\times 4/3$", "astig-": "astigmatism $\\times 2/3$", "defocus+": "defocus $+20$ \\textmu m",
               "defocus-": "defocus $-20$ \\textmu m", "null1": "5 \\% of LEDs left out (1)", "null2": "5 \\% of LEDs left out (2)", "no_astig": "no astigmatism",
               "no_pupil": "no pupil calibration", "mirrored": "mirrored camera", "refined": "pupil refined"}


def write_tables(ctx, counts):
    """LaTeX tables of the supplement."""
    def table(name, columns, header, rows):
        with open(os.path.join(ctx.out, f"{name}.tex"), "w", encoding="utf-8") as f:
            f.write(f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    sign = lambda x, d: f"${x:+.{d}f}$"
    rows = [f"{field_number(f)} & {c['n_circles']} & {c['h_mm']:.1f} & {sign(c['tx_mm'], 2)} & {sign(c['ty_mm'], 2)} & {sign(c['rot_deg'], 2)} & {c['na']:.4f} & "
            f"{c['defocus_um']:.0f} & {c['astig_um']:.0f} & {sign(c['axis_deg'], 0)}" for f, c in ctx.calib.items()]
    if len(ctx.calib) > 2:
        col = lambda k: np.array([c[k] for c in ctx.calib.values()], float)
        for name, fun in (("mean", np.mean), ("s.d.", lambda x: np.std(x, ddof=1))):
            q = lambda k, d: f"{fun(col(k)):.{d}f}"
            z = lambda k, d: sign(fun(col(k)), d) if name == "mean" else q(k, d)
            rows.append((r"\midrule " if name == "mean" else "") + f"{name} & & {q('h_mm', 1)} & {z('tx_mm', 2)} & {z('ty_mm', 2)} & {z('rot_deg', 2)} & {q('na', 4)} & "
                        f"{q('defocus_um', 0)} & {q('astig_um', 0)} & {z('axis_deg', 0)}")
    table("tableS_calibration", "rrrrrrrrrr", r"Field & circles & $h$ (mm) & $t_x$ (mm) & $t_y$ (mm) & $\theta$ ($^\circ$) & NA & $D$ (\textmu m) & $A$ (\textmu m) & axis ($^\circ$)", rows)
    m, q, z = ({r["case"]: r for r in x} for x, _ in results_of(ctx))
    cell = lambda v, case, o: f"{sign(v[case][o + '_pct'], 1)} [{sign(v[case][o + '_lo'], 1)}, {sign(v[case][o + '_hi'], 1)}]" if case in v else "--"
    value = lambda v, case, o: sign(v[case][o + "_pct"], 1) if case in v else "--"
    table("tableS_changes", "lrlrrlrr", r"Assumed calibration & fields & \multicolumn{3}{c}{Change of $R$ (\%)} & \multicolumn{3}{c}{Change of $\Delta n$ (\%)} \\ & & measured & sim. & sim. & measured & sim. & sim. \\ & & & 0.022 & 0.045 & & 0.022 & 0.045",
          [f"{label} & {m[c]['n_fields'] if c in m else 0} & {cell(m, c, 'R')} & {value(q, c, 'R')} & {value(z, c, 'R')} & {cell(m, c, 'dn')} & {value(q, c, 'dn')} & {value(z, c, 'dn')}"
           for c, label in CASE_LABELS.items() if c in m or c in q])
    reasons = (("extended object (dust, fibre, bubble) or halo", ("artifact",)), ("closer than \\qty{5}{\\um} to the edge of the field", ("border",)),
               ("no contrast (fitted phase below \\qty{0.6}{rad}) or no convergence", ("not_sphere",)), ("phase below that of DMSO: debris", ("negative",)),
               ("$R<\\qty{1.5}{\\um}$", ("small",)), ("$\\Delta n$ outside 0.015--0.070", ("dn_low", "strong")), ("closer than \\qty{2}{\\um} to another particle", ("close",)),
               (f"not described by a sphere ($\\chi^2>{ctx.cfg.stat_chi2_max:g}$)", ("poor_fit",)))
    counts = dict(counts, isolated=counts.get("isolated", 0) - counts.get("poor_fit", 0))
    total, used = sum(counts.values()), ctx.numbers["nSpheres"]
    listed = [(t, sum(counts.get(c, 0) for c in cs)) for t, cs in reasons]
    listed.append(("fit window cut by the edge or by a neighbour, or a parameter at a bound", total - used - sum(n for _, n in listed)))
    table("tableS_selection", "lr", "Reason & Candidates", [f"detected & {total}"] + [f"\\quad {t} & $-{n}$" for t, n in listed] + [f"spheres in the statistics & {used}"])
    ctx.put(nCandidates=total)


def figure_7(ctx, pop):
    """Supplement: radius and contrast of the same particles in green and in red (task `colours` of the pipeline)."""
    folder = os.path.join(os.path.dirname(ctx.paths["fields"]), "5_paper_extra", "colours")
    v, index = {}, {}
    for c in ("rojo", "verde"):
        cache = os.path.join(folder, c, "cache")
        if not os.path.exists(os.path.join(cache, "statistics.json")):
            return print("  figS_colours: run the task `colours` of fpm_pipeline.py first")
        table, fit, stat, geo = (ctx.P._read_stage(cache, n)[0] for n in ("reclassification", "metrology", "statistics", "geometry"))
        k = np.flatnonzero(np.asarray(stat["sel"], bool) & (np.nan_to_num(fit["chi2_red"], nan=np.inf) < ctx.cfg.stat_chi2_max) & (np.asarray(table["peak_phase"]) > 0))
        index[c] = k
        v[c] = (np.c_[fit["x0_um"][k], fit["y0_um"][k]], fit["R_um"][k], fit["dn"][k])
        split = B.split_pupil(geo.aberr_um)
        name = {"rojo": "Red", "verde": "Green"}[c]
        ctx.put(**{f"col{name}H": -geo.t_m[2] * 1e3, f"col{name}Defocus": split[0], f"col{name}Astig": split[1], f"col{name}N": len(k), f"col{name}NA": geo.na,
                   f"col{name}R": float(np.median(v[c][1])), f"col{name}Dn": float(np.median(v[c][2]))})
    (p1, R1, n1), (p2, R2, n2) = v["rojo"], v["verde"]
    shift = np.zeros(2)
    for tol in (6.0, 2.0, 1.0):                                   # common displacement of the field, refined twice
        d = np.hypot(*(p2[None] - shift - p1[:, None]).transpose(2, 0, 1))
        i, j = np.arange(len(p1)), d.argmin(1)
        ok = d[i, j] < tol
        shift = np.median(p2[j[ok]] - p1[i[ok]], 0)
    i, j, rng = i[ok], j[ok], np.random.default_rng(SEED)
    for name, x in (("R", np.log(R2[j] / R1[i])), ("Dn", np.log(n2[j] / n1[i])), ("Vol", np.log(R2[j] ** 3 * n2[j] / (R1[i] ** 3 * n1[i])))):
        boot = np.median(x[rng.integers(0, len(x), (4000, len(x)))], 1)
        ctx.put(**{f"col{name}Ratio": 100 * float(np.expm1(np.median(x))), f"col{name}RatioLo": 100 * float(np.expm1(np.percentile(boot, 2.5))),
                   f"col{name}RatioHi": 100 * float(np.expm1(np.percentile(boot, 97.5))), f"col{name}Sd": 100 * robust_sd(x)})
    ctx.put(colN=len(i))
    path, a = os.path.join(ctx.paths["out"], "green_red_height.npz"), np.empty((0, 4))
    if os.path.exists(path):                                      # green reconstructed with the height found in red
        with np.load(path) as z:
            new = {int(k): (R, dn) for k, R, dn, f in zip(z["k"], z["R_um"], z["dn"], z["flag"]) if f == 0 and np.isfinite(R)}
            ctx.put(colFixedCost=100 * (float(z["cost_ratio"]) - 1))
        pairs = [(R1[a], n1[a], *new[int(index["verde"][b])]) for a, b in zip(i, j) if int(index["verde"][b]) in new]
        a = np.array(pairs)
        ctx.put(colFixedN=len(a), colFixedRRatio=100 * float(np.median(a[:, 2] / a[:, 0]) - 1), colFixedDnRatio=100 * float(np.median(a[:, 3] / a[:, 1]) - 1),
                colFixedVolRatio=100 * float(np.median((a[:, 2] / a[:, 0]) ** 3 * a[:, 3] / a[:, 1]) - 1))
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), gridspec_kw=dict(wspace=0.35))
    for ax, x, y, m, name, letter in ((axes[0], R1[i], R2[j], 0, "radius {} (µm)", "a"), (axes[1], n1[i], n2[j], 1, "contrast {}", "b")):
        both = np.concatenate((x, y, a[:, m + 2]))
        lim = (0.92 * both.min(), 1.05 * both.max())
        ax.plot(lim, lim, color="k", lw=0.5)
        ax.plot(x, y, "o", ms=2.6, color=GREEN, alpha=0.7, mew=0, label="own calibration")
        if len(a):
            ax.plot(a[:, m], a[:, m + 2], "o", ms=2.8, mfc="none", mec="0.35", mew=0.5, label="height of the red one")
        ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel=name.format("in red"), ylabel=name.format("in green"))
        panel(ax, letter, -0.12)
    axes[0].legend(loc="upper left", fontsize=6, frameon=False, title="green field with", title_fontsize=6)
    save(fig, ctx, "figS_colours")


def simulated_halves(ctx):
    for sub, tag in (("S7_full_dn0.022", "Low"), ("S7_full", "High")):
        for r in read_rows(os.path.join(ctx.sim or "", sub, "S7_halves.csv")):
            if r["quantity"] in ("R", "dn"):
                ctx.put(**{f"simHalf{r['quantity'].capitalize()}{tag}": r["A_over_B_pct"], f"simHalf{r['quantity'].capitalize()}Sd{tag}": r["scatter"]})


def write_numbers(ctx):
    with open(os.path.join(ctx.out, "numbers.json"), "w", encoding="utf-8") as f:
        json.dump(ctx.numbers, f, indent=1, ensure_ascii=False)
    with open(os.path.join(ctx.out, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% written by paper_figures.py; every value is a result of the code\n")
        for k, v in ctx.numbers.items():
            if isinstance(v, (int, float)):
                f.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v:.8g}}}\n")
    print(f"  {len(ctx.numbers)} numbers → numbers.json, numbers.tex")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--simulations", help="output folder of fpm_simulations.py")
    p.add_argument("--out")
    p.add_argument("--only", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7], help="figures to draw")
    a = p.parse_args(argv)
    ctx = Context(a.data, a.results, a.simulations, a.out or os.path.join(a.results, "7_final"))
    style()
    pop, counts = population(ctx)
    population_numbers(ctx, pop, counts)
    for n in a.only:
        globals()[f"figure_{n}"](ctx, pop)
    write_tables(ctx, counts)
    simulated_halves(ctx)
    write_numbers(ctx)


if __name__ == "__main__":
    main()
