"""
radius_budget.py: how much does the measured radius of a sphere change when a calibration parameter changes?

This is the central measurement of the paper. It uses the reconstruction, the refocusing and the sphere fit of
`fpm_pipeline.py` without changing them, and asks two questions about the fitted radius R of the same particles:

1. SWAP TEST (`own_pose`, `own_pupil`). Each field of view is calibrated independently. The field is then reconstructed with
   its own calibration instead of the shared one. The change of R is the error that the real, observed variation of the
   calibration produces: no step size has to be chosen.
2. ONE-PARAMETER PERTURBATIONS (`PERTURBATIONS`). One parameter of the shared calibration is moved by ± a fixed step and
   everything else is kept. The odd part of the ± pair gives the linear response and the even part the quadratic one;
   evaluated at the measured spread of that parameter between fields they give the error of R that the real calibration
   error produces. The same is done for Δn.

The scatter that is not a calibration effect is measured by the null cases: the same input reconstructed twice (`repeat1`)
and two reconstructions with a random 5 % of the LEDs left out (`null1`, `null2`). `half_A` and `half_B` measure the same
particles in the reconstructions from two complementary halves of the LEDs: independent noise and different spectral coverage.

Usage (after `python fpm_pipeline.py --mode multi --data DATA --results RES`):
    python radius_budget.py orientation --data DATA --results RES [--fields med1 med2 ...]  # minutes per field
    python radius_budget.py calibrate --data DATA --results RES [--fields med1 med2 ...]   # minutes per field
    python radius_budget.py iterations --data DATA --results RES --fields med1 med3        # about 25 min per field
    python radius_budget.py run       --data DATA --results RES [--fields ...] [--cases ...] [--shard i/n]
    python radius_budget.py green     --data DATA --results RES    # 15 min; after the task `colours`, with FPM_COLOURS set
    python radius_budget.py summary   --data DATA --results RES                              # seconds
Every (field, case) is one file in <RES>/6_radius_budget/units; what exists is not computed again, so a run can be stopped,
resumed or split between processes and computers. One unit is one full reconstruction (about 10 min on one core).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

# ------------------------------------------------------------------------------------------------ what is moved, and by how much
# name of the pair: (step, unit, label). The steps are several times the measured spread between fields, so that the effect
# stands out of the scatter between reconstructions (rotation: 1.6 times); the response is later evaluated at that spread.
PERTURBATIONS = {
    "h": (2.0, "mm", "array height"),
    "shift": (0.5, "mm", "array shift (x and y)"),
    "rot": (0.5, "deg", "array rotation"),
    "na": (0.002, "", "objective NA"),
    "astig": (1.0 / 3.0, "fraction", "pupil astigmatism"),
    "defocus": (20.0, "µm", "pupil defocus"),
}
NULL_CASES = ("repeat1", "null1", "null2")
SWAP_CASES = ("own_pose", "own_pupil")
REMOVE_CASES = ("no_astig", "no_pupil")
# Discrete choices: `mirrored`, the camera image reflected with respect to the LED
# array, with pose and pupil calibrated in that wrong orientation; `refined`, the pupil refined by EPRY from the calibrated one
CHOICE_CASES = ("mirrored", "refined")
# The same field reconstructed in tiles of TILE_PX pixels, each on its own, with the calibrated pupil (`tiles`) or refining it in
# every tile (`tiles_refined`): in small images EPRY moves part of the object into the pupil
TILE_CASES, TILE_PX = ("tiles", "tiles_refined"), 100
HALF_CASES = ("half_A", "half_B")   # the two reconstructions from complementary halves of the LEDs, saved by the pipeline
CASES = ("base",) + HALF_CASES + NULL_CASES + SWAP_CASES + tuple(f"{p}{s}" for p in PERTURBATIONS for s in "+-") + REMOVE_CASES + CHOICE_CASES + TILE_CASES
NULL_FRACTION = 0.05          # fraction of the dark-field LEDs left out in null1 and null2
SEED = 2026
N_BOOT = 4000
COLUMNS = ("R_um", "dn", "u_R_est_um", "chi2_red", "flag", "dz_um", "phi0", "I", "M2", "am", "opd_um")


# ================================================================================================ calibration of each geometry
def split_pupil(aberr_um):
    """(Δz_x, Δz_y, Δz_45) [µm] → (defocus, astigmatism amplitude [µm], axis [deg]) of the pupil phase of Eq. (3)."""
    ax, ay, a45 = (float(a) for a in aberr_um)
    half = (ax - ay) / 2
    return (ax + ay) / 2, float(np.hypot(half, a45)), float(0.5 * np.degrees(np.arctan2(a45, half)))


def perturbed_geometry(geo, case, own=None, mirrored=None):
    """Geometry assumed in `case`, starting from the shared calibration `geo`. `own` = calibration of the field itself;
    `mirrored` = shared calibration obtained in the reflected orientation."""
    if case in ("base", "refined") + NULL_CASES + HALF_CASES + TILE_CASES:
        return geo
    if case == "mirrored":
        return replace(geo, na=mirrored["na"], t_m=tuple(mirrored["t_m"]), rz_rad=mirrored["rz_rad"], aberr_um=tuple(mirrored["aberr_um"]),
                       image_orientation=(geo.image_orientation[0], not geo.image_orientation[1]))
    if case == "own_pose":
        return replace(geo, na=own["na"], t_m=tuple(own["t_m"]), rz_rad=own["rz_rad"])
    if case == "own_pupil":
        return replace(geo, aberr_um=tuple(own["aberr_um"]))
    ax, ay, a45 = geo.aberr_um
    mean, half = (ax + ay) / 2, (ax - ay) / 2
    if case == "no_astig":
        return replace(geo, aberr_um=(mean, mean, 0.0))
    if case == "no_pupil":
        return replace(geo, aberr_um=(0.0, 0.0, 0.0))
    name, sign = case[:-1], {"+": 1.0, "-": -1.0}[case[-1]]
    d = sign * PERTURBATIONS[name][0]
    if name == "h":
        return replace(geo, t_m=(geo.t_m[0], geo.t_m[1], geo.t_m[2] - d * 1e-3))
    if name == "shift":
        return replace(geo, t_m=(geo.t_m[0] + d * 1e-3, geo.t_m[1] + d * 1e-3, geo.t_m[2]))
    if name == "rot":
        return replace(geo, rz_rad=geo.rz_rad + float(np.radians(d)))
    if name == "na":
        return replace(geo, na=geo.na + d)
    if name == "astig":
        f = 1.0 + d
        return replace(geo, aberr_um=(mean + f * half, mean - f * half, f * a45))
    if name == "defocus":
        return replace(geo, aberr_um=(ax + d, ay + d, a45))
    raise ValueError(f"unknown case {case!r}")


# ================================================================================================ access to the pipeline results
def load_context(data, results):
    """Imports the pipeline and returns (module, Config, {field: folder}, paths). The data and results folders are given to
    the pipeline through its environment variables, which `Config` reads when it is imported."""
    os.environ["FPM_MULTI"], os.environ["FPM_RES"] = os.path.abspath(data), os.path.abspath(results)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fpm_pipeline as P
    cfg, sets, _, _ = P._field_setup(replace(P.Config(), **P.LOCAL_SETTINGS))
    out = os.path.join(cfg.results_dir, "6_radius_budget")
    paths = dict(out=out, units=os.path.join(out, "units"), calib=os.path.join(out, "calibration"),
                 shared=os.path.join(cfg.results_dir, "1_calibration", "cache"), fields=os.path.join(cfg.results_dir, "2_fields"))
    for k in ("units", "calib"):
        os.makedirs(paths[k], exist_ok=True)
    return P, cfg, dict(sets), paths


def shared_calibration(P, paths):
    """(Sensor, Geometry) of the shared calibration saved by the pipeline."""
    return P._read_stage(paths["shared"], "sensor")[0], P._read_stage(paths["shared"], "geometry")[0]


def field_particles(P, paths, field):
    """Particles of the statistics of a field: (table of candidates, their indices, fitted radius [µm])."""
    cache = os.path.join(paths["fields"], field, "cache")
    table, _ = P._read_stage(cache, "reclassification")
    fits, _ = P._read_stage(cache, "metrology")
    stat, _ = P._read_stage(cache, "statistics")
    return table, np.flatnonzero(np.asarray(stat["sel"], bool)), np.asarray(fits["R_um"], float)


# ================================================================================================ 1. independent calibration
def calibrate_field(P, cfg, folder, sensor, geo0, reflect=False):
    """Pose, NA and pupil of one field from its own images. The orientation of the images and the mirror branch are
    properties of the instrument and are kept from the shared calibration; with `reflect` everything is calibrated in the
    wrong (reflected) orientation."""
    c = replace(cfg, data_path=folder)
    if reflect:
        geo0 = replace(geo0, image_orientation=(geo0.image_orientation[0], not geo0.image_orientation[1]))
    stack = P._load_stack(c, sensor)
    idx = np.arange(len(stack.row))
    geo = P._calibrate(stack, c, idx, geo0.image_orientation, geo0.mirror, np.pi * geo0.mirror, geo0.u)
    fit = geo.diag["calibration"][-1]
    out = dict(na=geo.na, t_m=list(geo.t_m), rz_rad=geo.rz_rad, h_mm=-geo.t_m[2] * 1e3, tx_mm=geo.t_m[0] * 1e3,
               ty_mm=geo.t_m[1] * 1e3, rot_deg=float(np.degrees(geo.rz_rad)), n_circles=int(fit["n_accepted"]),
               rms_na=float(fit["rms_na"]))
    # the pupil is calibrated with the SHARED pose, so that `own_pupil` changes the pupil and nothing else
    aberr, diag = P.calibrate_pupil(stack, c, idx, replace(geo, diag={}) if reflect else geo0)
    defocus, amplitude, axis = split_pupil(aberr)
    return dict(out, aberr_um=[float(a) for a in aberr], defocus_um=defocus, astig_um=amplitude, axis_deg=axis,
                pupil_cost_flat=float(diag["cost_flat"]), pupil_cost=float(diag["cost_calibrated"]), pupil_leds=int(diag["n_leds"]))


def task_calibrate(P, cfg, sets, paths, fields):
    sensor, geo0 = shared_calibration(P, paths)
    reference = cfg.multi_calibration if cfg.multi_calibration in sets else next(iter(sets))   # field of the shared calibration
    path = os.path.join(paths["out"], "mirrored_calibration.json")
    if not os.path.exists(path):
        P._json_dump(calibrate_field(P, cfg, sets[reference], sensor, geo0, reflect=True), path, indent=1)
    for f in fields:
        path = os.path.join(paths["calib"], f"{f}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        r = calibrate_field(P, cfg, sets[f], sensor, geo0)
        P._json_dump(r, path, indent=1)
        print(f"  {f}: h = {r['h_mm']:.2f} mm, t = ({r['tx_mm']:+.3f}, {r['ty_mm']:+.3f}) mm, rot = {r['rot_deg']:+.2f}°, NA = "
              f"{r['na']:.4f}; pupil defocus {r['defocus_um']:+.1f} µm, astigmatism {r['astig_um']:.1f} µm at {r['axis_deg']:+.0f}° "
              f"[{time.time() - t0:.0f} s]", flush=True)


# ================================================================================================ 1 b. orientation of the camera
ORIENTATIONS = ((False, False), (False, True), (True, False), (True, True))      # (transpose, reflect x)
ORIENTATION_CROP = 200                                                           # side of the central crop [px]


def test_orientation(P, cfg, stack, orientation):
    """One orientation of the camera with respect to the LED array: pose and pupil are calibrated IN that orientation, the
    central crop is reconstructed without the held-out LEDs and the images of those LEDs are predicted. Returns a dict, with
    `chi2_led` = χ²_red of every held-out LED; `failed` if the bright-field circles do not fit."""
    c, idx = replace(cfg, image_orientation=orientation), np.arange(len(stack.row))
    try:
        geo = P._calibrate(stack, c, idx, orientation, False, 0.0, P._factor_hr(c, c.na_obj * c.hr_na_margin, stack.row, stack.col, ORIENTATION_CROP))
    except Exception as e:                                        # fpm-rs: too few circles accepted
        return dict(orientation=list(orientation), failed=str(e))
    geo.aberr_um, diag = P.calibrate_pupil(stack, c, idx, geo)
    H, W = stack.I.shape[1:]
    s = np.s_[:, (H - ORIENTATION_CROP) // 2:(H + ORIENTATION_CROP) // 2, (W - ORIENTATION_CROP) // 2:(W + ORIENTATION_CROP) // 2]
    crop = replace(stack, I=np.ascontiguousarray(stack.I[s]), mask=np.ascontiguousarray(stack.mask[s]))
    used, held_out = P.held_out_partition(crop, c)
    rec = P.reconstruct_dataset(crop, c, leds=used, geo=geo)
    pred = P.predict_leds(rec, crop, held_out, c)
    return dict(orientation=list(orientation), rms_na=float(geo.diag["calibration"][-1]["rms_na"]), aberr_um=[float(a) for a in geo.aberr_um],
                pupil_cost_flat=float(diag["cost_flat"]), pupil_cost=float(diag["cost_calibrated"]),
                cost=float(np.asarray(rec["history"][0])[-1, 1]), led=[int(i) for i in pred["idx"]],
                chi2_led=[float(x) for x in pred["chi2r_fitted"]], chi2_median=float(np.median(pred["chi2r_fitted"])))


def task_orientation(P, cfg, sets, paths, fields):
    sensor, _ = shared_calibration(P, paths)
    d = os.path.join(paths["out"], "orientation")
    os.makedirs(d, exist_ok=True)
    for f in fields:
        path = os.path.join(d, f"{f}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        stack = P._load_stack(replace(cfg, data_path=sets[f]), sensor)
        res = [test_orientation(P, cfg, stack, o) for o in ORIENTATIONS]
        P._json_dump(res, path, indent=1)
        print(f"  {f}: " + "; ".join(f"{tuple(int(x) for x in r['orientation'])} " + ("circles do not fit" if "failed" in r else
              f"held-out χ² {r['chi2_median']:.2f}, pupil ({r['aberr_um'][0]:+.0f}, {r['aberr_um'][1]:+.0f}, {r['aberr_um'][2]:+.0f}) µm") for r in res)
              + f" [{(time.time() - t0) / 60:.1f} min]", flush=True)


# ================================================================================================ 2. one reconstruction = one unit
def leds_of_case(stack, geo, sin_k, case, transition_na):
    """Indices of the LEDs used in `case`: those used with the SHARED calibration `geo` (sines `sin_k`), so that a wrong
    parameter never adds or removes a LED at the edge of the bright field; null1 and null2 leave out some more."""
    idx = np.flatnonzero((sin_k <= geo.na) | (sin_k >= transition_na * geo.na))
    if case not in ("null1", "null2"):
        return idx
    rng = np.random.default_rng([SEED, int(case[-1])])
    dark = np.flatnonzero(sin_k > geo.na)
    return np.setdiff1d(idx, rng.choice(dark, int(round(NULL_FRACTION * len(sin_k))), replace=False))


def measure_particles(P, rec, table, ks, R0, cfg):
    """Refocuses, fits and measures without a fit the particles `ks` in the reconstruction `rec` (same steps as the
    pipeline: digital refocus, sphere fit, moments of the phase). One value per particle and column."""
    obj, dx = rec["obj"], float(rec["dx_hr_um"])
    dz = np.asarray(table["dz_focus_um"], float).copy()
    for k in ks:
        dz[k] = P.refocus(obj, table["y_um"][k] / dx, table["x_um"][k] / dx, float(R0[k]), dx, cfg)
    ref = dict(rc={**table, "dz_focus_um": dz}, k=ks)
    part = P._sweep_particles(rec, ref, cfg, dict(fit_spheres=False))
    fit = P.fit_particles(obj, ref["rc"], dx, float(rec["na_synth"]), cfg, indices=ks, coverage=rec["coverage_k"])
    part.update({c: np.asarray(fit[c], float)[ks] for c in ("R_um", "dn", "u_R_est_um", "chi2_red", "flag", "dz_um")})
    return {c: np.asarray(part[c], float) for c in COLUMNS}


def positive_branch(P, rec, table, ks):
    """The two sign branches of a reconstruction (object and conjugated object, with the LEDs turned by 180°) explain the
    images equally well. The calibration keeps the one where the round particles have a positive phase; the same rule is
    applied here to the reflected orientation, whose own calibration may land in the other branch. The pipeline returns the
    object in the camera frame for any orientation, so the particles are at the same places."""
    y, x = (np.round(np.asarray(table[c])[ks] / rec["dx_hr_um"]).astype(int) for c in ("y_um", "x_um"))
    if np.median(np.angle(rec["obj"][y, x])) >= 0:
        return rec
    return dict(rec, obj=np.conj(rec["obj"]), coverage_k=np.roll(np.flip(rec["coverage_k"], (0, 1)), (1, 1), (0, 1)),
                sign=dict(rec["sign"], conjugated_at_end=True))


def compute_unit(P, cfg, paths, stack, geo0, own, table, ks, R0, field, case):
    """Reconstruction of one field with the geometry of `case` and measurement of its particles. `base` and the two
    halves are the reconstructions already saved by the pipeline."""
    t0 = time.time()
    mirrored = P._json_load(os.path.join(paths["out"], "mirrored_calibration.json")) if case == "mirrored" else None
    geo = perturbed_geometry(geo0, case, own, mirrored)
    if case == "base":
        rec, _ = P._read_stage(os.path.join(paths["fields"], field, "cache"), "reconstruction")
    elif case in HALF_CASES:
        cache = os.path.join(paths["fields"], field, "cache")
        half = P._read_stage(cache, "checkerboard_halves")[0][case[-1]]
        rec = {**P._read_stage(cache, "reconstruction")[0], **half, "history": [half["history"]]}
    else:
        _, sin_k = P._k_frames(cfg, geo0, stack.row, stack.col)
        tiles = dict(tile_px=TILE_PX, overlap_px=TILE_PX // 5) if case in TILE_CASES else {}
        rec = P.reconstruct_dataset(stack, replace(cfg, epry_recover_pupil=case.endswith("refined"), **tiles),
                                    leds=leds_of_case(stack, geo0, sin_k, case, cfg.transition_na), geo=geo)
    if case == "mirrored":
        rec = positive_branch(P, rec, table, ks)
    part = measure_particles(P, rec, table, ks, R0, cfg)
    return dict(part, k=ks, field=field, case=case, na=geo.na, h_mm=-geo.t_m[2] * 1e3, tx_mm=geo.t_m[0] * 1e3,
                ty_mm=geo.t_m[1] * 1e3, rot_deg=float(np.degrees(geo.rz_rad)), aberr_um=np.array(geo.aberr_um, float),
                it_epry=int(rec["it_epry"][0]), cost=float(np.asarray(rec["history"][0])[-1, 1]), conjugated=bool(rec["sign"]["conjugated_at_end"]),
                pupil=np.asarray(rec["pupil"], np.complex64), minutes=(time.time() - t0) / 60)


def unit_path(paths, field, case):
    return os.path.join(paths["units"], f"{field}__{case}.npz")


def task_run(P, cfg, sets, paths, fields, cases, shard=(0, 1)):
    sensor, geo0 = shared_calibration(P, paths)
    todo = [(f, c) for f in fields for c in cases if not os.path.exists(unit_path(paths, f, c))]
    todo = [u for i, u in enumerate(todo) if i % shard[1] == shard[0]]
    print(f"== {len(todo)} reconstructions to compute (shard {shard[0]}/{shard[1]})", flush=True)
    current = None
    for field, case in todo:
        path = unit_path(paths, field, case)
        lock = path + ".lock"                                     # another process may be computing this unit
        if os.path.exists(path) or os.path.exists(lock):
            continue
        open(lock, "w").close()
        try:
            if current != field:
                c = replace(cfg, data_path=sets[field], met_n_threads=1, tile_threads=1)
                stack = P._load_stack(c, sensor)
                table, ks, R0 = field_particles(P, paths, field)
                pc = os.path.join(paths["calib"], f"{field}.json")
                own, current = (P._json_load(pc) if os.path.exists(pc) else None), field
            if case in SWAP_CASES and own is None:
                print(f"  {field} {case}: skipped, run 'calibrate' first", flush=True)
                continue
            out = compute_unit(P, c, paths, stack, geo0, own, table, ks, R0, field, case)
            np.savez_compressed(path + ".tmp.npz", **out)
            os.replace(path + ".tmp.npz", path)
            print(f"  {field} {case}: N = {len(ks)}, median R = {np.nanmedian(out['R_um']):.3f} µm, Δn = {np.nanmedian(out['dn']):.4f}, "
                  f"{out['it_epry']} iterations [{out['minutes']:.1f} min]", flush=True)
        finally:
            if os.path.exists(lock):
                os.remove(lock)


# ================================================================================================ 2 b. number of iterations
ITERATION_STEPS = (10, 20, 30, 45, 60, 80, 100, 150, 200)                         # EPRY iterations at which the object is measured


def iteration_solver(P, steps):
    """Solver for `reconstruct_dataset` that runs PIE and then EPRY without early stop and keeps the state after each number
    of EPRY iterations in `steps`. Returns (solver, list of the saved states)."""
    import tempfile
    from pathlib import Path
    fpm, states = P.fpm, []

    def solve(images, masks, weights, model, cfg, name):
        problem = fpm.ReconstructionProblem(images, model, masks=masks, name=name)
        with tempfile.TemporaryDirectory() as tmp:
            n0 = cfg.it_fpie
            fpm.Fpie(iterations=n0).run(problem, callbacks=[fpm.CheckpointEvery(n0, Path(tmp))])
            done = 0
            for n in steps:
                solver = fpm.Epry(iterations=n0 + n, pupil_step=cfg.epry_pupil_step, recover_pupil=cfg.epry_recover_pupil,
                                  recover_frame_gains=cfg.recover_gains, gain_bounds=cfg.frame_gain_bounds, recover_background=cfg.df_background == "epry")
                r = solver.run(problem, resume_from=P._last(tmp), callbacks=[fpm.CheckpointEvery(n - done, Path(tmp))])
                done = n
                back = np.asarray(r.recovered_background).reshape(len(images), -1).mean(1) if r.recovered_background is not None else None
                states.append(dict(obj=r.object, pupil=r.recovered_pupil, frame_gains=np.ones(len(images)), backgrounds=back, cost_trace=r.trace,
                                   it=n0 + n, it_epry=n0 + n, plateau=False, truncated=None))
                print(f"    {n} EPRY iterations", flush=True)
        return states[-1]
    return solve, states


def task_iterations(P, cfg, sets, paths, fields):
    """Radius of the spheres and χ² of the held-out LEDs after different numbers of EPRY iterations, with the calibrated
    pupil kept ("fixed") and with the pupil refined by EPRY ("refined")."""
    sensor, geo0 = shared_calibration(P, paths)
    for f, pupil in [(f, p) for f in fields for p in ("fixed", "refined")]:
        path = os.path.join(paths["out"], f"iterations_{f}_{pupil}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        c = replace(cfg, data_path=sets[f], tile_threads=1, epry_recover_pupil=pupil == "refined")
        stack = P._load_stack(c, sensor)
        used, held_out = P.held_out_partition(stack, c)
        solve, states = iteration_solver(P, ITERATION_STEPS)
        P.reconstruct_dataset(stack, c, leds=used, geo=geo0, solver=solve)
        recs = [P.reconstruct_dataset(stack, c, leds=used, geo=geo0, solver=lambda *a, s=s: s) for s in states]
        # the particles are those found in the reconstruction with 60 iterations
        ref = recs[ITERATION_STEPS.index(60)]
        dust = np.kron(sensor.fixed_mask, np.ones((ref["u"], ref["u"]), bool))
        cls = P.classify(ref["obj"], P._detect(ref["obj"], ref["dx_hr_um"], c, exclude=dust), ref["dx_hr_um"], ref["na_synth"], c)
        fit = P.fit_particles(ref["obj"], cls, ref["dx_hr_um"], ref["na_synth"], c, coverage=ref["coverage_k"])
        table = P.reclassify(cls, fit, c)
        ks = np.flatnonzero((table["category"] == "isolated") & (fit["flag"] == 0))
        parts = [measure_particles(P, r, table, ks, fit["R_um"], c) for r in recs]
        chi2 = np.array([P.predict_leds(r, stack, held_out, c)["chi2r_fitted"] for r in recs])
        np.savez_compressed(path, steps=ITERATION_STEPS, k=ks, y_um=table["y_um"][ks], x_um=table["x_um"][ks], chi2_held_out=chi2,
                            cost=[float(np.asarray(s["cost_trace"])[-1, 1]) for s in states], **{q: np.array([p[q] for p in parts]) for q in COLUMNS})
        print(f"  {f}, {pupil} pupil: {len(ks)} spheres [{(time.time() - t0) / 60:.0f} min]", flush=True)
        for i, n in enumerate(ITERATION_STEPS):
            print(f"    {n:4d}: held-out χ² {np.median(chi2[i]):.3f}, median R {np.nanmedian(parts[i]['R_um']):.3f} µm, Δn {np.nanmedian(parts[i]['dn']):.4f}, "
                  f"fit χ² {np.nanmedian(parts[i]['chi2_red']):.1f}", flush=True)


def task_green(P, cfg, paths):
    """The green field (task `colours` of the pipeline) reconstructed again with the array height found in red. The array does
    not move between colours, so the two heights should agree. The direction of the central beam (shift over height), the
    rotation and the NA of the green calibration are kept and the pupil is calibrated again."""
    cache = {c: os.path.join(os.path.dirname(paths["fields"]), "5_paper_extra", "colours", c, "cache") for c in ("rojo", "verde")}
    stage = lambda colour, name: P._read_stage(cache[colour], name)[0]
    red, green, base = stage("rojo", "geometry"), stage("verde", "geometry"), stage("verde", "reconstruction")
    c = replace(cfg, data_path=os.path.join(P.COLOURS_ROOT, "verde"), lambda_um=0.525, tile_threads=1)
    stack = P._load_stack(c, stage("verde", "sensor"))
    idx, scale = np.arange(len(stack.row)), red.t_m[2] / green.t_m[2]
    geo = replace(green, t_m=(green.t_m[0] * scale, green.t_m[1] * scale, red.t_m[2]), diag={})
    geo.aberr_um, _ = P.calibrate_pupil(stack, c, idx, geo)
    rec = P.reconstruct_dataset(stack, c, leds=idx, geo=geo)
    table, fit = stage("verde", "reclassification"), stage("verde", "metrology")
    ks = np.flatnonzero(np.asarray(stage("verde", "statistics")["sel"], bool))
    part = measure_particles(P, rec, table, ks, fit["R_um"], c)
    cost = rec["history"][0][-1, 1] / base["history"][0][-1, 1]
    np.savez_compressed(os.path.join(paths["out"], "green_red_height.npz"), k=ks, cost_ratio=cost, aberr_um=geo.aberr_um, h_mm=-geo.t_m[2] * 1e3, **part)
    print(f"  green with h = {-geo.t_m[2] * 1e3:.2f} mm: {len(ks)} particles, R ratio {np.nanmedian(part['R_um'] / fit['R_um'][ks]):.3f}, "
          f"Δn ratio {np.nanmedian(part['dn'] / fit['dn'][ks]):.3f}, cost ratio {cost:.3f}")


# ================================================================================================ 3. statistics
def read_units(paths):
    """{(field, case): unit} of everything computed so far."""
    units = {}
    for name in sorted(os.listdir(paths["units"])):
        if name.endswith(".npz") and not name.endswith(".tmp.npz"):
            field, case = name[:-4].split("__")
            with np.load(os.path.join(paths["units"], name), allow_pickle=False) as z:
                units[field, case] = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    return units


def current_selection(P, paths, units):
    """Keeps in every unit the particles that belong to the statistics of the field NOW: a unit may have been computed with
    an earlier, wider selection."""
    keep = {f: field_particles(P, paths, f)[1] for f in {f for f, _ in units}}
    out = {}
    for (f, c), u in units.items():
        ok, n = np.isin(u["k"], keep[f]), len(u["k"])
        out[f, c] = {k: (v[ok] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) and k not in ("pupil", "aberr_um") else v) for k, v in u.items()}
    return out


def valid(u):
    """Particles with a converged fit and no parameter at a bound; none if the phase of the reconstruction came out inverted."""
    if np.nanmedian(u["opd_um"]) < 0:
        return np.zeros(len(u["k"]), bool)
    return np.isfinite(u["R_um"]) & np.isfinite(u["dn"]) & ((np.nan_to_num(u["flag"], nan=1).astype(int) & 3) == 0)


OBSERVABLES = {                 # logarithm of each quantity; differences of logarithms are relative changes
    "R": lambda u: np.log(u["R_um"]),
    "dn": lambda u: np.log(u["dn"]),
    "Rdn": lambda u: np.log(u["R_um"] * u["dn"]),
    "R3dn": lambda u: np.log(u["R_um"] ** 3 * u["dn"]),
    "am": lambda u: np.log(np.where(u["am"] > 0, u["am"], np.nan)),
}


def paired_changes(units, case, observable, reference="base"):
    """{field: relative change (ln ratio) of each particle valid in both reconstructions}."""
    f_, out = OBSERVABLES[observable], {}
    for (field, c), u in units.items():
        if c != case or (field, reference) not in units:
            continue
        b = units[field, reference]
        ok = valid(u) & valid(b)
        with np.errstate(all="ignore"):
            d = (f_(u) - f_(b))[ok]
        d = d[np.isfinite(d)]
        if len(d) >= 3:
            out[field] = d
    return out


def hierarchical_median(groups, rng, n_boot=N_BOOT):
    """Mean over fields of the per-field median, with a 95 % bootstrap interval that resamples fields and, inside them,
    particles. Returns (estimate, low, high, standard error)."""
    g = [np.asarray(v, float) for v in groups if len(v)]
    if not g:
        return (np.nan,) * 4
    # medians of resampled particles, one block per field: resampling the fields then only picks columns
    boot = np.stack([np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1) for v in g], 1)
    pick = rng.integers(0, len(g), (n_boot, len(g)))
    b = np.take_along_axis(boot, pick, 1).mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(np.mean([np.median(v) for v in g])), float(lo), float(hi), float(np.std(b))


def odd_even(units, name, observable):
    """Odd and even parts of a ± pair, particle by particle: {field: (odd, even)} in ln units."""
    f_, out = OBSERVABLES[observable], {}
    for field in sorted({f for f, _ in units}):
        try:
            p, m, b = (units[field, c] for c in (f"{name}+", f"{name}-", "base"))
        except KeyError:
            continue
        ok = valid(p) & valid(m) & valid(b)
        if ok.sum() >= 3:
            with np.errstate(all="ignore"):
                P_, M_, B_ = (f_(u)[ok] for u in (p, m, b))
            fin = np.isfinite(P_ + M_ + B_)
            out[field] = ((P_ - M_)[fin] / 2, (P_ + M_)[fin] / 2 - B_[fin])
    return out


def parameter_spread(calib):
    """Spread between fields (sample standard deviation) of each calibrated parameter, in the unit of `PERTURBATIONS`; for
    the astigmatism, along its mean axis and relative to its size."""
    v = {k: np.array([c[k] for c in calib.values()], float) for k in ("h_mm", "tx_mm", "ty_mm", "rot_deg", "na", "defocus_um", "astig_um")}
    sd = {k: float(np.std(x, ddof=1)) for k, x in v.items()}
    # astigmatism as a vector (cos 2α, sin 2α): component along the mean one
    a = np.array([[(c["aberr_um"][0] - c["aberr_um"][1]) / 2, c["aberr_um"][2]] for c in calib.values()])
    size = float(np.hypot(*a.mean(0)))
    along = (a - a.mean(0)) @ (a.mean(0) / size)
    return dict(h=sd["h_mm"], shift=float(np.sqrt((sd["tx_mm"] ** 2 + sd["ty_mm"] ** 2) / 2)), rot=sd["rot_deg"], na=sd["na"],
                astig=float(np.std(along, ddof=1)) / size, defocus=sd["defocus_um"]), v


def summary_rows(units, calib, rng):
    """The two tables of the paper: change of every observable in every case, and the uncertainty budget."""
    changes = []
    for case in CASES[1:]:
        row = dict(case=case)
        for obs in OBSERVABLES:
            g = paired_changes(units, case, obs)
            est, lo, hi, se = hierarchical_median(list(g.values()), rng)
            row.update({f"{obs}_pct": 100 * est, f"{obs}_lo": 100 * lo, f"{obs}_hi": 100 * hi, f"{obs}_se": 100 * se})
            if obs == "R":
                med = np.array([np.median(v) for v in g.values()])
                row.update(n_fields=len(g), n_particles=int(sum(map(len, g.values()))),
                           field_sd_pct=100 * float(np.std(med, ddof=1)) if len(med) > 1 else np.nan,
                           field_rms_pct=100 * float(np.sqrt(np.mean(med ** 2))) if len(med) else np.nan,
                           particle_sd_pct=100 * float(np.median([1.4826 * np.median(np.abs(v - np.median(v))) for v in g.values()])) if g else np.nan)
        row["n_inverted"] = sum(1 for (f, c), u in units.items() if c == case and np.nanmedian(u["opd_um"]) < 0)
        if row["n_fields"]:
            changes.append(row)
    return changes, budget_rows(units, calib, rng, "R") + budget_rows(units, calib, rng, "dn")


def budget_rows(units, calib, rng, observable):
    """Relative error of the observable produced by the real calibration error of each parameter. The ± pair of a parameter p
    gives ln(X/X_base) = a·δp + b·δp² particle by particle; for errors δp of zero mean and standard deviation σ (the measured
    spread between fields) the root mean square of that change is (a²σ² + 3b²σ⁴)^½. Medians over particles, means over fields,
    95 % interval from a bootstrap over fields and particles."""
    if len(calib) < 2:                                            # no spread between fields yet
        return []
    rows, (spread, _) = [], parameter_spread(calib)
    for name, (step, unit, label) in PERTURBATIONS.items():
        oe = list(odd_even(units, name, observable).values())
        if not oe:
            continue
        medians = np.array([[np.median(o), np.median(e)] for o, e in oe]).mean(0)
        boot = np.empty((N_BOOT, len(oe), 2))
        for i, (o, e) in enumerate(oe):
            k = rng.integers(0, len(o), (N_BOOT, len(o)))
            boot[:, i, 0], boot[:, i, 1] = np.median(o[k], 1), np.median(e[k], 1)
        boot = np.take_along_axis(boot, rng.integers(0, len(oe), (N_BOOT, len(oe)))[..., None], 1).mean(1)
        t = spread[name] / step
        total = lambda m: 100 * np.sqrt((m[..., 0] * t) ** 2 + 3 * (m[..., 1] * t ** 2) ** 2)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        u_lo, u_hi = np.percentile(total(boot), [2.5, 97.5])
        rows.append(dict(observable=observable, parameter=name, label=label, unit=unit, step=step, spread=spread[name], n_fields=len(oe),
                         odd_pct=100 * medians[0], odd_lo=100 * lo[0], odd_hi=100 * hi[0], even_pct=100 * medians[1], even_lo=100 * lo[1],
                         even_hi=100 * hi[1], S_per_unit=medians[0] / step, S_lo=lo[0] / step, S_hi=hi[0] / step,
                         u_pct=float(total(medians)), u_lo=float(u_lo), u_hi=float(u_hi)))
    return sorted(rows, key=lambda r: -r["u_pct"])


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def task_summary(P, paths):
    """Tables (CSV), per-particle table and text report, from the units saved so far."""
    rng = np.random.default_rng(SEED)
    units = current_selection(P, paths, read_units(paths))
    calib = {}
    for name in sorted(os.listdir(paths["calib"])):
        if name.endswith(".json"):
            with open(os.path.join(paths["calib"], name), encoding="utf-8") as f:
                calib[name[:-5]] = json.load(f)
    changes, budget = summary_rows(units, calib, rng)
    write_csv(changes, os.path.join(paths["out"], "changes.csv"))
    write_csv(budget, os.path.join(paths["out"], "budget.csv"))
    write_csv([dict(field=f, **{k: c[k] for k in ("h_mm", "tx_mm", "ty_mm", "rot_deg", "na", "n_circles", "rms_na", "defocus_um", "astig_um",
                                                  "axis_deg", "pupil_cost_flat", "pupil_cost")}) for f, c in calib.items()],
              os.path.join(paths["out"], "calibration_by_field.csv"))
    write_csv([dict(field=f, case=c, k=int(u["k"][i]), valid=bool(valid(u)[i]), **{q: float(u[q][i]) for q in COLUMNS})
               for (f, c), u in units.items() for i in range(len(u["k"]))], os.path.join(paths["out"], "particles_by_case.csv"))
    L = ["RADIUS BUDGET", f"{len(units)} reconstructions, {len({f for f, _ in units})} fields", "",
         "Relative change of the fitted radius with respect to the shared calibration (mean over fields of the field medians, "
         "95 % hierarchical bootstrap):"]
    for r in changes:
        L.append(f"  {r['case']:<10} ΔR/R = {r['R_pct']:+6.2f} % [{r['R_lo']:+6.2f}, {r['R_hi']:+6.2f}]; field sd {r['field_sd_pct']:5.2f} %, "
                 f"particle sd {r['particle_sd_pct']:5.2f} %; Δn {r['dn_pct']:+6.2f} %, R·Δn {r['Rdn_pct']:+6.2f} %, R³Δn {r['R3dn_pct']:+6.2f} %, "
                 f"a_m {r['am_pct']:+6.2f} %  ({r['n_fields']} fields, {r['n_particles']} particles, {r['n_inverted']} inverted)")
    L += ["", "Error from the real calibration error of each parameter (spread between fields), a·δ + b·δ² response:"]
    for r in budget:
        L.append(f"  {r['observable']:<2} {r['label']:<22} ±{r['step']:.3g} {r['unit']}: odd {r['odd_pct']:+.2f} % [{r['odd_lo']:+.2f}, {r['odd_hi']:+.2f}], even "
                 f"{r['even_pct']:+.2f} % [{r['even_lo']:+.2f}, {r['even_hi']:+.2f}]; spread {r['spread']:.3g} → {r['u_pct']:.2f} % [{r['u_lo']:.2f}, {r['u_hi']:.2f}]")
    text = "\n".join(L)
    with open(os.path.join(paths["out"], "report_radius_budget.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    return changes, budget


# ================================================================================================ command line
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("orientation", "calibrate", "iterations", "run", "green", "summary"))
    p.add_argument("--data", required=True, help="folder with one subfolder per field (as for fpm_pipeline.py)")
    p.add_argument("--results", required=True, help="results folder of `fpm_pipeline.py --mode multi`")
    p.add_argument("--fields", nargs="+", help="fields to process (default: all)")
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES, metavar="CASE", help=f"cases to run (default: all): {', '.join(CASES)}")
    p.add_argument("--shard", default="0/1", help="i/n: compute only the i-th of n parts of the pending work")
    a = p.parse_args(argv)
    P, cfg, sets, paths = load_context(a.data, a.results)
    fields = a.fields or list(sets)
    unknown = [f for f in fields if f not in sets]
    if unknown:
        p.error(f"fields not found: {unknown}; available: {list(sets)}")
    if a.task == "orientation":
        task_orientation(P, cfg, sets, paths, fields)
    elif a.task == "calibrate":
        task_calibrate(P, cfg, sets, paths, fields)
    elif a.task == "iterations":
        task_iterations(P, cfg, sets, paths, fields)
    elif a.task == "green":
        task_green(P, cfg, paths)
    elif a.task == "run":
        i, n = (int(x) for x in a.shard.split("/"))
        task_run(P, cfg, sets, paths, fields, a.cases, (i, n))
    else:
        task_summary(P, paths)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()
