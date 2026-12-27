"""
fpm_pipeline.py: calibration and particle metrology for an LED-array Fourier ptychographic microscope (FPM).

Analysis code for
    T. Corte and L. Mansi, "Calibration of an LED-array Fourier ptychographic microscope with near-spherical particles
    as test objects", Departamento de Física, FCEN, Universidad de Buenos Aires (Laboratorio de Electrónica Cuántica).

Authors : Thiago Corte, Lautaro Mansi
License : to be chosen by the authors before release (add a LICENSE file and the SPDX identifier here)

From raw images taken with one LED of the array switched on at a time, the pipeline calibrates the instrument once
(camera model, LED-array pose, objective NA, pupil aberration), reconstructs every field of view (fpm-rs: PIE-type
object update followed by EPRY), detects the particles, fits each one with a sphere seen through the synthetic aperture,
and combines the fields (random effects, hierarchical bootstrap). Section 14 holds the additional analyses of the paper.

Requirements (versions this file was written for)
    Python >= 3.12, fpm-rs == 0.2.0b3 (the E18 calibration it uses does not exist in earlier versions),
    numpy >= 2.1, scipy, matplotlib, psutil; tifffile (optional, faster TIFF reading).
    pip install fpm-rs==0.2.0b3 numpy scipy matplotlib psutil tifffile

Usage
    Command line:  python fpm_pipeline.py --mode multi --data <data folder> --results <results folder>
    Spyder:        edit the LOCAL CONFIGURATION block below and press F5 (no arguments needed).
    Quick check:   python fpm_pipeline.py --mode selftest       (simulator self-check, a few seconds, no data needed)
Modes: multi (default), general_figures, sweep, sweep_figures, all, fig1b, paper_extra, full_run, multiexp, simulate,
selftest. The modes set, gate and calibration are used internally by the child processes.

Reproducing the paper (mode → output files)
    Fig. 1(b)                    fig1b        → <RES>/figs_paper/fig1b_raw_spectrum
    Fig. 2, S1                   multi        → per-field figures F4, F12/F7; calibration figures F1, F2, F5, F13
    Fig. 3                       sweep (B1) and paper_extra task sweep_cost (G1)
    Fig. 4(a), S2(a), S4(a)      paper_extra task per_field_calibration (C1, C2)
    Fig. 4(b), S3                sweep (B2) and paper_extra task sweep_cost (G2)
    Fig. 5(a)                    multi / general_figures (M11)
    Fig. 5(b, c), S4(e)          paper_extra task linked_fit (L1)
    Fig. 6(a)                    multi (F10, M13)        Fig. 6(b)  multi (M3, M10)        Fig. 6(c)  paper_extra colours (K2)
    Fig. S2(a, b)                paper_extra per_field_calibration (C2) and sweep (B1)
    Fig. S4(b) / (c) / (d)       paper_extra pairs (P1) / multi M12 / paper_extra colours (K1)
    FRC resolution               multi, checkerboard (F10)
    Q, I², τ and the combined R̂  multi → <RES>/3_general/report_general.txt (M8)
Not produced by this file: the rescaling to the measured pixel size, the systematic-uncertainty budget of Table 2 and
Figs. S2(c), S5, S6 and S7.

The fpm-rs reconstruction is not bit-for-bit reproducible between runs (the same input gives slightly different
objects), so repeated runs agree within the scatter between reconstructions discussed in the paper, not exactly.
Every stage downstream of the reconstruction is deterministic.
"""

__version__ = "1.0.0"
__author__ = "Thiago Corte, Lautaro Mansi"
# %% [markdown]
# # FPM: analysis of several fields of view of the same sample (local version for Spyder)
# Fourier ptychographic microscopy (FPM) pipeline (Laboratorio 6, LEC, FCEN-UBA). From the images taken by switching on one
# LED of the array at a time, the code:
# 1. reconstructs the complex field of the sample (amplitude and phase) at a resolution higher than that of the objective;
# 2. detects the PA-12 particles suspended in DMSO;
# 3. fits a sphere model to each particle (radius R, refractive-index contrast Δn and defocus Δz);
# 4. computes the population statistics, first for each field and then for all fields together.
#
# ## Input data (11-13 "muchas mediciones", i.e. many measurements)
#     11-13 muchas mediciones/
#       med1/ … med11/            one different field of the sample in each folder
#         muestraconluz/{18,116,396,1025}ms_recortada_400/filaF_colC.tiff    one frame per LED (400×400 px, Mono12)
#         muestrasinluz/{t}ms_recortada_400/…                               one dark frame (LEDs off) per exposure time
#       fondo(rojo)/              reference SHARED by all fields
#         fondoconluz/            "flat": the same acquisition without sample, one image per LED
#         fondosinluz/            dark frames of the flat
# - Folder names: muestraconluz = sample, LEDs on; muestrasinluz = sample, LEDs off; fondo = background (no sample);
#   rojo = red; recortada_400 = cropped to 400 px; filaF_colC = LED row F, column C.
# - Array of 21×21 = 441 LEDs (rows 7-27, columns 5-25); the LED on the optical axis is (17, 15).
# - One exposure time per LED, longer the farther from the axis: 5 LEDs at 18 ms, 4 at 116 ms, 12 at 396 ms and 420
#   at 1025 ms.
# - The fields are independent of each other (correlation between their images ≈ 0.02).
# - med1 also contains a copy of the 1025ms folder inside 18ms: the code does not read it and warns about it.
# - The flat shows fixed dust on the optics, at the same place in all fields (it was the "object" that appeared at the
#   centre of earlier reconstructions). That area is masked and not used (§3, §4).
#
# ## What it does, in three stages (`run_multi`, §12b)
# 1. **Shared calibration**, only once → `<RES>/1_calibration`. Everything that is the same in all fields because the
#    setup does not change between them: dark and defective pixels (with the dark frames of ALL acquisitions: 12 frames per
#    exposure time), camera gain and noise, linearity, brightness of each LED (with the shared flat), fixed-dust mask,
#    LED-array geometry and pupil aberration (with the field `multi_calibration`) and model validation with held-out
#    LEDs. Outputs: figures F1 F2 F3 F5 F9 F13 and `report_calibration.txt`.
# 2. **Full analysis of each field** with that calibration, in parallel processes → `<RES>/2_fields/medN`:
#    reconstruction, detection, fit of each particle, checkerboard validation and statistics of the field. Outputs: F4
#    (amplitude and phase), F6 (detection), F7 and F12 (fits), F8 (histogram of R), F10 (checkerboard), F11 (mean profile),
#    F14 (radius versus height) and `report_medN.txt`.
# 3. **General analysis** → `<RES>/3_general`: combines the statistics of each field (weighted mean, random effects,
#    Q, I², mean of the means) for R̄, spread of R, Δn, height and density, and analyses the population of all fields
#    together. Outputs: figures M0-M9, `report_general.txt`, `particles.csv` (one row per particle) and `sets.csv` (one
#    per field).
#
# ## How to run
# 1. Dependencies: `pip install fpm-rs==0.2.0b3 tifffile psutil` (plus numpy, scipy and matplotlib).
# 2. Check the LOCAL CONFIGURATION block below: data folder, results folder and options.
# 3. Open this file in Spyder and run it with F5.
# - Each field runs in its own process. Its log is saved in `<RES>/logs/medN.log` and copied live to the console.
# - When each field finishes, its report and a cumulative table (accepted, R̄, density) are printed, a warning is given if
#   there are no particles, and its figures F4, F6 and F12 are shown.
# - Running again does not redo what has already finished: each stage stores its result in a cache (§1) and is only
#   recomputed if its code or one of the parameters it uses changes.
#
# ## Detection design and its measured effect
# Motivation: with the earlier detection, the 11-13 data gave 0 accepted particles in all 11 fields. Changes and
# measured effect:
# - **Phase sign** decided by a vote of the particles, each one refocused (before, it came out inverted and almost all
#   ended up as 'not_sphere'). Digital refocusing of each candidate (±30 µm) and the fixed-dust mask were added.
#   In med2 with 11×11 LEDs: isolated 23 → 219; median χ²_red of the fits 8.1 → 2.5.
# - **The sphere / not-sphere decision is made by the fit**: `classify` (§7) only assigns geometric classes and
#   `reclassify` (§8) decides with the fit of the complex field. An extended object whose seed falls on a compact particle
#   is the halo of that particle and no longer discards it.
# - **Detector v2** (`detect_particles`, §7): extended objects (dust, fibres) are recognised by their AREA at a coarse scale
#   (> 500 µm²; a particle with its halo covers 80-210 µm²). The previous criterion flagged 814 "extended" objects in med10
#   which, with their 10 µm exclusion zone, covered 17 % of the field and all the strong particles. In addition, each
#   particle gives a single candidate (the lobes of the horizontal streak no longer count separately).
# - **"Is there an object" criterion**: peak phase of the fitted sphere φ_fit = 4πΔn·R/λ ≥ 0.6 rad, because R and Δn
#   separately are degenerate in these data. A particle with Δn < 0.015 becomes 'dn_low' (real object, R not reliable).
# - Maximum residual Δz of the fit: 6 → 15 µm. The checkerboard stores its two reconstructions in a cache of its own.
# - Result on the already computed reconstructions (particles in the statistics): med10 0 → 8 (R̄ 2.2 µm, Δn 0.044),
#   med2 0 → 15 (R̄ 2.5 µm, Δn 0.037), med7 0 → 14.
# - **To be stated in the report:** the statistics of R are TRUNCATED at R_min = 1.5 µm (`cls_R_min_um`, §8).
#
# ## Radius versus height and the shape of the R distribution
# - **F14** (each field) and **M9** (all together): R̂ versus h_φ with both histograms in the margins, % of particles
#   in each quadrant relative to the nominal (2.5, 5) µm, and h_φ/2R̂ versus R̂.
# - `truncated_distributions` (§9b): normal, lognormal and gamma fitted with the cutoff R̂ ≥ R_min and the error of each
#   particle, compared with ΔAIC. The fit in `statistics` (F8, M2) ignores the cutoff: it biases the mean upwards and
#   favours the asymmetric models. Summary in the console, in the figure and in `report_general.txt`.
# - It touches no cached stage: running again only redoes the figures.

# %%
# ======================== LOCAL CONFIGURATION (the only thing that needs editing before running) ========================
import os
import sys
if sys.version_info < (3, 12):
    sys.exit(f"Python >= 3.12 is required (fpm-rs 0.2.0b3); this is {sys.version.split()[0]}")
# Data folder: one subfolder per field (med1 … med11) plus the shared reference fondo(rojo). Set it here, with the
# environment variable FPM_MULTI or with --data. Results folder: keep it OUTSIDE cloud-synchronised folders (OneDrive
# locks files while it syncs and the cache replaces them often). Set it here, with FPM_RES or with --results.
LOCAL_ROOT = os.path.join(os.path.expanduser("~"), "FPM_data", "11-13 muchas mediciones")
LOCAL_RES = os.path.join(os.path.expanduser("~"), "FPM_results", "11-13 muchas mediciones")
# Parameters of this measurement that differ from the default values of `Config` (§1):
LOCAL_SETTINGS = dict(
    legacy_folders=(("sample", "muestraconluz"), ("reference", "fondoconluz"), ("dark", "muestrasinluz")),  # 11-13 folder names
    dark_ref_folder="fondosinluz",  # dark frames of the shared flat (added to those of all fields in the calibration)
    multi_calibration="",            # field used to calibrate geometry and pupil ("" = the first one, med1)
    image_orientation=(False, False),  # camera frame → LED-array frame. A property of the setup, so it is fixed here. The five
                                     # bright-field LEDs cannot tell a reflection apart (they lie on the array axes and their
                                     # spectra are symmetric), and a wrong one turns pupil defocus into apparent astigmatism.
                                     # Decided with held-out dark-field LEDs in every field: `radius_budget.py orientation`
    mirror=False,                    # sign branch: (object, LEDs, pupil) and (conjugated object, LEDs turned by 180°, conjugated
                                     # pupil) give identical images. Also a property of the setup, fixed by the round particles:
                                     # in this branch their fitted index is 1.50 and 1.52 (polyamide-12), in the other below that of DMSO
    flat_path="",                    # shared reference: "" = found automatically (fondo(rojo)); or give the explicit path
    multi_geometry="shared",    # geometry and pupil: calibrated once (the sample was only translated, not refocused)
    multi_checkerboard="all",           # 'all' = confirm particles in each field (≈ +2 reconstructions); 'none' = faster
    multi_gate=False,                # synthetic gate: does not depend on the data (already run once); True to redo it
    multi_processes=0,                # 0 = automatic from cores and free RAM; set it (e.g. 2) if the PC runs out of memory
    multi_incomplete=False,         # False = fields with fewer LEDs than the majority are left out (with a warning)
    cache_load=False,               # do not store the raw images in the cache (~1 GB per field)
    fig_list_sets=("F4", "F6", "F7", "F8", "F10", "F11", "F12", "F14"),   # figures of each field: amplitude and phase,
                                                           # detection, fit, histogram, checkerboard, mean profile,
                                                           # fit gallery and radius vs height (the calibration ones
                                                           # are made only once)
)
# What F5 does:
#   "general_figures" = ONLY redoes the figures of the general analysis M9-M12 from the results ALREADY SAVED in LOCAL_RES
#             (does not re-read images or reconstruct: takes seconds). Needs a previous "multi" run.
#   "multi" = the full three-stage analysis (with cache); at the end it also makes M10-M12. Use this one the FIRST time.
#   "sweep" = χ² and sensitivity envelopes (§12c): reconstructs each chosen field many times, changing the assumed geometry
#             (height, NA, rotation, ...), and stores χ² of the held-out LEDs and R̂/OPD of the same particles.
#             Uses the shared calibration and the particles of a previous "multi" run (if there is no calibration, makes it).
#             Duration: ≈ 70 reconstructions per field with the values below. It can be stopped at any time: running
#             again skips what is done. Results in <RES>/4_sweep (sweep.csv, sweep_report.txt, figs/B1 and B2).
#   "sweep_figures" = only redoes the table, B1, B2 and the sweep report from the points already saved (seconds).
#   "fig1b" = figure 1(b) of the paper: spectrum of two raw bright-field images with the pupil circles (seconds;
#             uses the saved shared calibration). Output in <RES>/figs_paper/fig1b_raw_spectrum.pdf/.png
#   "all" = "multi" and then "sweep", one after the other (to leave it running). If interrupted, running it again
#             resumes where it stopped: the finished parts of both come from the cache.
#   "paper_extra" = the additional analyses of the paper (§14); choose them with TASKS below.
#   "selftest" = checks of the forward model of the independent simulator (seconds; no data needed).
#   "full_run" = one single field (`data_path`) with the full pipeline, the synthetic gate and the figures.
#   "simulate" / "multiexp" = regenerate the synthetic test sets / compare one exposure per LED with HDR fusion.
LOCAL_MODE = "multi"
# NEW fields added to the data folder: with True the saved shared calibration (sensor, geometry and pupil) is reused
# and only the new fields are computed; the old ones come from the cache. With False, the dark frames of the new fields
# enter the sensor calibration, which changes its key, and EVERYTHING is recomputed (calibration + all fields + sweep).
FREEZE_CALIBRATION = False
# Sweep (only for LOCAL_MODE = "sweep"): anything not set here takes its value from `_SWEEP_DEFAULTS` (§12c).
LOCAL_SWEEP = dict(
    regions=None,           # None = the calibration field (med1) and the following ones up to n_regions; or e.g. ["med1", "med4", "med8"]
    n_regions=3,
    rel_heights_mm=(-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0),   # heights tested, relative to the calibrated one [mm]
    dna=(-0.003, -0.0015, 0.0015, 0.003),   # extra envelope curves: E18 NA shifted by δNA
    sweep_levels=("cal", "profile", "sens", "dna"),   # priority order (if interrupted early, the first ones are done)
    max_part=40,             # fixed particles per field for R̂ and OPD versus geometry
    fit_spheres=True,             # False = no sphere fit at each point (only OPD and a_m): faster
    crop_px=None,         # e.g. 256 for a quick test on a central crop (separate folder: 4_sweep_crop256)
)
# ------------------------------------------- paper analyses (mode "paper_extra", §14) -------------------------------------------

# Tasks to run, in this order. Available:
#   "pairs", "per_field_calibration", "linked_fit", "colours", "sweep_cost", "pupil_focus", "transfer"
TASKS = ("pairs", "per_field_calibration", "linked_fit", "sweep_cost")

FIELDS = None                # None = every field in <RES>/2_fields; or a list, e.g. ["med1", "med2"]
REDO = False                 # True = recompute even if the result already exists
N_BOOT = 400                 # bootstrap resamples
SEED = 12

# --- per_field_calibration
CALIBRATION_FRAME = "physical"   # "physical": the frame of the pipeline reports (the one in the paper)
                                 # "fpm-rs":   fpm-rs's internal frame (how the figures came out in the first version)

# --- linked_fit: Δn values at which the shared Δn is fixed
DN_GRID = (0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.055, 0.060, 0.065)

# --- colours: one field measured in three colours (subfolders with muestraconluz and muestrasinluz)
# Colour data: one subfolder per colour (COLOURS below), by default next to the data folder; background: fondoconluz and
# fondosinluz of the red LEDs, by default inside the data folder. The first of these names that exists is used; both follow
# --data / FPM_MULTI (they are set after the command line, at the end of this block). To give the paths explicitly use the
# environment variables FPM_COLOURS and FPM_COLOURS_BACKGROUND.
COLOURS_FOLDER_NAMES = ("11-13 colores", "11-13colores")
COLOURS_BACKGROUND_NAMES = ("fondo(rojo)", "fondo")
COLOURS = {"red": ("rojo", 0.630),        # colour: (subfolder on disk, λ [µm])
           "green": ("verde", 0.525),     # ⚠ green and blue: typical values, CHECK against the datasheet
           "blue": ("azul", 0.470)}
COLOURS_CHECKERBOARD = False   # True = also the checkerboard validation in each colour (+2 reconstructions per colour)
COLOURS_SENSOR = "auto"        # camera model:
                               #   "own"    = the one of each colour
                               #   "shared" = the one in <RES>/1_calibration
                               #   "auto"   = its own and, if that characterisation fails, the shared one

# --- sweep_cost
SWEEP_COST_STATISTIC = "median"  # "median": robust, normalised by the typical cost of each field, without the points
                                 #           whose phase came out inverted (current version)
                                 # "mean":   cost relative to the calibration, with the minimum of each curve from a
                                 #           parabola (earlier version; includes the points with inverted phase)

# --- pupil_focus
FOCUS_FIELDS = ("med3", "med1")    # med3: the most defocused (median Δz ≈ 17 µm); med1: the calibration one (≈ 5.5 µm)
FOCUS_FRACTIONS = (-1.0, 1.0)      # pupil shifts = f · median(Δz) / n_medium (0 is always added).
                                   # Both signs because the pupil/particle sign convention is not verified.
FOCUS_DN_REFERENCE = 0.0414        # [-] dashed line of Q1: the shared Δn of the linked fit (report_linked_fit.txt); None = no line

# --- transfer
TRANSFER_FIELD = "med6"            # field used to recalibrate


MODES = ("multi", "general_figures", "sweep", "sweep_figures", "all", "fig1b", "paper_extra", "full_run", "multiexp",
         "simulate", "selftest")


def _command_line():
    """Optional command-line arguments; without them (e.g. F5 in Spyder) the values above are used."""
    import argparse
    p = argparse.ArgumentParser(description="FPM calibration and particle metrology pipeline (see the module docstring).")
    p.add_argument("--mode", choices=MODES, help=f"what to run (default: LOCAL_MODE = {LOCAL_MODE!r})")
    p.add_argument("--data", help="data folder (one subfolder per field plus the shared reference); for full_run, the folder of the single field")
    p.add_argument("--results", help="results folder")
    p.add_argument("--tasks", nargs="+", help="paper_extra tasks to run (default: TASKS)")
    args, unknown = p.parse_known_args()
    if unknown:
        print(f"warning: ignored command-line arguments {unknown}", file=sys.stderr)
    return args


if __name__ == "__main__" and "FPM_TASK" not in os.environ:     # main process only: the child processes of §12b bring
    _CLI = _command_line()                                        # their own mode and folders in FPM_TASK
    LOCAL_MODE = _CLI.mode or LOCAL_MODE
    TASKS = tuple(_CLI.tasks) if _CLI.tasks else TASKS
    if _CLI.data:
        os.environ["FPM_MULTI"] = os.path.abspath(_CLI.data)
    if _CLI.results:
        os.environ["FPM_RES"] = os.path.abspath(_CLI.results)
    if _CLI.data and LOCAL_MODE == "full_run":                    # here --data is the folder of the single field itself
        os.environ["FPM_DATA"] = os.path.abspath(_CLI.data)
    os.environ["FPM_MODE"] = LOCAL_MODE
    for _stream in (sys.stdout, sys.stderr):                      # Windows consoles: µ, σ, χ², → must not crash a print
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("FPM_MULTI", LOCAL_ROOT)        # `Config` (§1) takes the folders from these environment variables
os.environ.setdefault("FPM_RES", LOCAL_RES)
os.environ.setdefault("PYTHONUTF8", "1")              # child processes: output and files in UTF-8 (σ, χ², µ, → in the reports)


def _first_existing(folder, names):
    """Path of the first of `names` that exists in `folder` (the first one if none does)."""
    paths = [os.path.join(folder, n) for n in names]
    return next((p for p in paths if os.path.isdir(p)), paths[0])


COLOURS_ROOT = os.environ.get("FPM_COLOURS") or _first_existing(os.path.dirname(os.environ["FPM_MULTI"]), COLOURS_FOLDER_NAMES)
COLOURS_BACKGROUND = os.environ.get("FPM_COLOURS_BACKGROUND") or _first_existing(os.environ["FPM_MULTI"], COLOURS_BACKGROUND_NAMES)

# %% [markdown]
# # Code map (FPM pipeline v7.3)
# A single file split into `# %%` cells, meant to be run locally. Each section starts with a text cell with the same
# scheme: **What it does**, **How**, **Why** and **Functions**. Data pass from one section to the next as follows:
#
#     §     section                      input → output                                           main functions
#     0     imports and TIFF reading     —                                                        _read_tiff
#     1     configuration and cache      parameters → Config                                      Config, _stage, _cache_key
#     2     loading                      folder → Data (images in DN)                             inventory, load_data
#     3     sensor                       Data → Sensor (dark, noise, LED brightness)              characterize_sensor
#     4     preprocessing                Data + Sensor → Stack (normalised intensity)             preprocess, fuse
#     5     geometry and reconstruction  Stack → high-resolution complex field t(r)               prepare_geometry, reconstruct_dataset
#     6     LED prediction               reconstruction → simulated image of each LED             predict_leds
#     7     detection                    t(r) → candidates with a geometric class                 detect_particles, classify
#     8     metrology                    candidates → R, Δn, Δz per particle and final class      fit_particles, reclassify
#     9     statistics                   R of the isolated ones → mean, spread, 95 % CI           statistics
#     10    validation                   checkerboard, held-out LEDs, synthetic, checks           checkerboard, held_out, synthetic_gate
#     11    figures of one field         results → F1-F14 (PDF and PNG)                           figures
#     12    run of one field             chains §2-§11 with cache                                 run_pipeline, report_text
#     12b   several fields               shared calibration + each field + general analysis       run_multi, aggregate
#     13    independent simulator        parameters → synthetic set with known ground truth       sim_generate
#     —     main execution               chooses what to run according to FPM_MODE               if __name__ == "__main__"
#
# ## Glossary
# - **LR / HR**: low resolution (camera pixel projected onto the object, 1.28 µm) / high resolution (reconstruction grid,
#   with pixel LR/u and integer u).

# - **Bright field (BF) / dark field (DF)**: LEDs with sinθ < NA (the direct beam enters the objective) / sinθ > NA (only
#   the light scattered by the sample enters).

# - **Flat**: the same acquisition without sample; gives the brightness of each LED and the fixed dust on the optics.

# - **Dark frame**: image with the LEDs off at the same exposure time; gives the offset and dark current of the camera.

# - **DN**: camera digital numbers (Mono12: 0 to 4095).

# - **t/b̂ − 1**: scattered field relative to the local complex background b̂; it is 0 where there is no object. It is the
#   detection map.

# - **Candidate / accepted**: detected spot / candidate that passed the classification and the fit ('isolated' or 'close').
#   Only well-fitted 'isolated' ones enter the statistics.

# - **Checkerboard**: two independent reconstructions, each with one half of the dark-field LEDs (checkerboard halves); a
#   particle is "confirmed" if it appears in both.

# - **Held-out LEDs**: 10 % of the LEDs are left out of the reconstruction to check whether the model predicts their
#   images.

# - **Synthetic gate**: the full pipeline on a simulated set (§13) with known ground truth; PASSES if it recovers R and Δn.

# %% [markdown]
# ## 0. Imports and TIFF reading
# **What it does.** Imports the libraries and defines the reading of the TIFF files.
# - Checks that `fpm-rs` is version 0.2.0b3: the E18 calibration of §5 does not exist in earlier versions. If it is another
#   version, it stops with the instruction to install the right one from the Spyder console.
# - `_read_tiff` reads the camera TIFFs directly with `np.fromfile` when they are little-endian, uncompressed, 16 bit,
#   with one sample per pixel and a single strip (the case of the measured data and of the simulator): ~4 times faster
#   than PIL. If the file does not meet these conditions, it uses `tifffile` or, if that is not installed, PIL.
# **Functions.** `_read_tiff`.

# %%
# Standard library: files, hashes, code introspection (cache), regular expressions, processes, time
import ast, contextlib, csv, gc, glob, hashlib, inspect, io, json, os, platform, re, struct, subprocess, sys, tempfile, textwrap, time, tokenize, traceback, warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed  # process and thread pools
# dataclasses for Config and for the results of each stage
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from functools import lru_cache
from pathlib import Path

import importlib.metadata

# Numerical, image and plotting libraries
import numpy as np
# FFT, image filters, optimisation, Bessel functions, statistics
from scipy import fft as sfft, ndimage, optimize, special, stats
# convex hull (solidity of a mask) and nearest neighbours (Clark–Evans)
from scipy.spatial import ConvexHull, cKDTree
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker
from matplotlib.patches import Ellipse
import fpm_rs as fpm                                              # FPM reconstruction (fpm-rs, H. Grecco)
if not hasattr(fpm, "BrightfieldCircleInitializer"):          # E18 (§5) needs 0.2.0b3; 0.2.0b2 and earlier lack it
    raise ImportError(f"fpm-rs {importlib.metadata.version('fpm-rs')} installed in {sys.executable}; this code needs "
                      "0.2.0b3. In the Spyder console: %pip install --upgrade fpm-rs==0.2.0b3  and then restart the kernel")
# TIFF reading and writing: tifffile if installed; otherwise PIL
try:
    import tifffile
    _read_tiff_lib, _write_tiff = tifffile.imread, tifffile.imwrite  # reading and writing with tifffile
except ImportError:
    from PIL import Image                                         # fallback: reading and writing with PIL
    _read_tiff_lib = lambda p: np.asarray(Image.open(p), dtype=np.uint16)
    _write_tiff = lambda p, a: Image.fromarray(a).save(p)

TIFF_TAGS = dict(width=256, height=257, bits=258, compression=259, offset=273, samples_per_pixel=277)   # TIFF 6.0, baseline fields

def _read_tiff(data_path):
    """uint16 TIFF image (DN). Fast path: little-endian, uncompressed, 16 bit, 1 sample and ONE strip → np.fromfile."""
    with open(data_path, "rb") as f:                                   # opens the file in binary mode
        # header: byte order (2) + version (2) + offset of the first directory (4)
        header = f.read(8)
        if header[:4] == b"II*\x00":                                 # 'II*' + 0 = little-endian TIFF
            f.seek(struct.unpack("<I", header[4:])[0])               # jumps to the first image file directory (IFD)
            tags = {}                                             # {tag: (count, value)}
            for _ in range(struct.unpack("<H", f.read(2))[0]):         # IFD entries: (tag, type, count, value)
                t, ty, n, v = struct.unpack("<HHI4s", f.read(12))  # tag, type, count and value (4 bytes)
                # type 3 = SHORT (2 bytes); everything else is read as LONG
                tags[t] = (n, struct.unpack("<H", v[:2])[0] if ty == 3 else struct.unpack("<I", v)[0])
            T = TIFF_TAGS                                         # numbers of the tags that matter
            # Fast path only if: width, height and offset present, a single strip, no compression, 16 bit, 1 sample/pixel
            if (all(T[k] in tags for k in ("width", "height", "offset")) and tags[T["offset"]][0] == 1
                    and tags.get(T["compression"], (1, 1))[1] == 1 and tags.get(T["bits"], (1, 16))[1] == 16
                    and tags.get(T["samples_per_pixel"], (1, 1))[1] == 1):
                W, H = tags[T["width"]][1], tags[T["height"]][1]    # width and height [px]
                # reads W·H uint16 values starting at the strip offset
                a = np.fromfile(data_path, "<u2", W * H, offset=tags[T["offset"]][1])
                if a.size == W * H:                               # the file contained all the data
                    return a.reshape(H, W)
    return _read_tiff_lib(data_path)                                   # any other TIFF: library

# %% [markdown]
# ## 1. Configuration and cache
# **What it does.** Defines `Config`, an immutable object with ALL the analysis parameters, and the per-stage cache.

# **Config.**
# - Parameters are fixed before looking at the data; when a value was chosen from a measurement, the comment says which
#   one and why.
# - The unit is in the name suffix: `_um` (µm), `_mm`, `_s`, `_dn` (camera digital numbers), `_px`, `_na` (in units of
#   numerical aperture), `_rad`, `_deg`.
# - The prefix indicates the section: `det_`, `det2_` and `cls_` §7-8; `met_` §8; `stat_` §9; `val_` §10; `fig_` §11;
#   `multi_` §12b. No prefix: data, sensor, optics and reconstruction (§2-§6).
# - Scale: pixel at the object = `pixel_cam_um / magnification` = 3.2/2.5 = 1.28 µm; checked against the NA and the
#   LED-array height fitted in §5.
# - Folders: results in `FPM_RES` (if empty, `./results_v7`). Results are never written to the data folder.
# - The simulator (§13) has its own configuration, `SimCfg`, so that it shares nothing with the reconstructor.

# **Cache.**
# Each stage stores its result in `<results_dir>/cache/<stage>.json` (arrays in `<stage>.npz`)

# **Functions.**
# `Config`, `_mad` (robust σ), `_stage` (compute or read from the cache), `_to_disk` / `_from_disk` (save and read
# structures containing arrays).

# %%
@dataclass(frozen=True)
class Config:
    """All parameters of the pipeline. Units: the suffix of the name or the [..] tag in the comment
    (_um µm, _mm mm, _ms ms, _s s, _rad rad, _deg degrees, _px pixels, _dn camera digital numbers, _gb GB);
    [-] = dimensionless (NA, refractive indices and contrasts Δn, ratios, fractions, thresholds in robust σ).
    Fields read by a cached stage enter its cache key by value (§1)."""
    # ============================================== §2 data ==============================================
    data_path: str = os.environ.get("FPM_DATA", "")            # folder of ONE field (environment variable FPM_DATA)
    results_dir: str = os.environ.get("FPM_RES", "")        # results folder; "" → ./results_v7
    legacy_folders: tuple = (("sample", "muestraconluz"), ("reference", "luzsinmuestra"), ("dark", "muestrasinluz"))
                                              # format L: subfolder name of each role (11-13 uses others, see above)
    flat_suffix: str = "-sinmuestra"          # format P: the flat is in ROOT + this suffix (with its own -dark)
    dark_suffix: str = "-dark"                # format P: the dark frames are in ROOT + this suffix
    color: str = "r"                          # format P: LED colour analysed (subfolders ..._color{c})
    window_px: tuple | None = None           # (row0, col0, side) of the analysed crop; None = full frame
    dead_time_s: float = 0.0002                # effective exposure = nominal − 0.2 ms (measured separately)
    read_threads: int = 8                    # threads to read the TIFFs in parallel
    flat_path: str = os.environ.get("FPM_FLAT", "")   # flat and dark frames SHARED by several fields; "" → each field's own.
                                              # Format L: folder with the reference and dark subfolders;
                                              # format P: the ROOT of the flat (with its -dark)
    cache_load: bool = True                  # False: do not cache the raw images (~0.5-1.5 GB per field with 21×21)
    extra_darks: tuple = ()                 # additional dark folders (format L) ADDED to those of the field: this way
                                              # the shared calibration pools those of all fields and those of the flat
                                              # (11-13: 12 frames per exposure time instead of 1 → measured temporal variance)
    dark_ref_folder: str = "fondosinluz"   # subfolder with the dark frames inside the shared reference (format L)

    # ======================================= §3 sensor (EMVA 1288) =======================================
    sat_dn: float = 4095.0                    # saturation value (Mono12 camera)
    frac_sat_ptc: float = 0.7                 # the noise curve (PTC) only uses frames with mean signal < 70 % of saturation
                                              # (EMVA §6.6)
    var_q_dn2: float = 1 / 12                 # quantization noise σ_q² = 1/12 DN² (EMVA Eq. 14); separate from the read noise σ0²
    lin_range: tuple = (0.05, 0.95)           # linearity is evaluated between 5 % and 95 % of the range up to saturation (EMVA §6.9)
    lin_min_levels: int = 5                  # minimum number of distinct exposure times in that range; with fewer, "not measurable"
    defect_threshold_sigma: float = 8.0         # defective pixel: offset or dark current > 8 robust σ from the median
    ptc_band_margin: float = 1.4             # with a single frame per LED, the noise is measured at |f| > 1.4·2NA/λ, where
                                              # no signal arrives (earlier dataset: the dark field has a tail up to ~1.3·2NA/λ)
    sectors_ptc: int = 16                    # that variance is computed in 16 angular sectors; their spread gives the error of V
    ptc_cutoff_z: float = 5.0                  # PTC fit: iterative rejection of the points > 5 MAD from the fit
    ptc_iterations: int = 10                 # maximum number of iterations of that rejection
    frac_bright_field: float = 0.2             # a flat is bright-field if its signal per second exceeds 20 % of the maximum
    defect_median_px: int = 3              # defective pixels are replaced by the 3×3 median
    offset_median_px: int = 5                # window of the median giving the local offset background (to detect defects)
    p_cos_brightness: float = 4.0                 # brightness of each LED a_k ∝ cos^p θ_k, p = 4: cos θ (Lambertian emission) ·
                                              # cos θ (oblique incidence) · cos² θ (distance: 1/r² = cos² θ/h²)
    fixed_mask_threshold: float = 0.08                 # FIXED mask of dust on the optics or camera (visible in the flat WITHOUT sample and at
                                              # the same place in all fields): pixel flagged if |flat − slow background| > 8 %
    fixed_mask_area_min_px: int = 20                # smaller spots do not count (the interference rings of the flat are ~1-2 %)
    fixed_mask_dilate_px: int = 4                    # margin around the dust [LR px]

    # ======================================= §4 preprocessing =======================================
    df_background: str = "epry"                    # stray light in the dark-field LEDs (sinθ > NA):
                                              # 'epry' = EPRY estimates a uniform background per frame while reconstructing
                                              # (default: gave the smallest bias on the calibration synthetic set);
                                              # 'subtract' = a percentile of the smoothed frame is subtracted first (T14 Eqs. 4-5)
    background_sigma_um: float = 10.0              # 'subtract': Gaussian smoothing before taking the percentile [µm]
    background_percentile: float = 5.0              # [%] 'subtract': percentile taken as the background
    it_fusion: int = 3                        # iterations of the HDR fusion of several exposures (`fuse`)
    # ========== §5 optics and geometry (starting values: the NA, the pose and the height are self-calibrated) ==========
    lambda_um: float = 0.630                  # wavelength of the red LEDs
    na_obj: float = 0.070                     # [-] NA of the objective (measured: 0.070-0.072)
    magnification: float = 2.5                      # [-] objective magnification
    pixel_cam_um: float = 3.2                 # camera pixel (in the camera plane)
    led_pitch_mm: float = 6.0                  # distance between neighbouring LEDs of the array
    h_led_mm: float = 98.0                    # height of the LED array above the sample (starting value)
    on_axis_led: tuple = (17, 15)                 # (row, col) of the LED on the optical axis
    led_grid: tuple | None = None           # (row0, col0, n_rows, n_cols) of the modelled array; None = the smallest one
                                              # containing the measured LEDs and the on-axis one (earlier dataset: (10, 8, 15, 15))
    image_orientation: tuple | None = None          # (transpose, flip_x) that takes the camera image to the array frame;
                                              # None = choose it automatically (§5 a)
    mirror: bool | None = None                # LEDs mirrored p → −p (equivalent to conjugating the object); None = choose from
                                              # the sign of the particle phase
    search_center_na: float = 0.006           # E18: search radius for the centre of each bright-field circle [NA]
                                              # (smaller than NA − sinθ of the neighbouring LED, so circles are not confused)
    search_radius_na: float = 0.012            # E18: search range for the circle radius (the NA) [NA]
    txy_bound_mm: float = 3.0                  # physical bound on the lateral translation of the array (checked at the end)
    tz_bound_mm: tuple = (80.0, 120.0)         # physical bound on the array height
    rot_bound_deg: float = 10.0             # bound on the array rotation about the optical axis
    pupil_aberr_um: tuple | None = None      # astigmatic defocus of the pupil (Δz_x, Δz_y, Δz_45) [µm]; None = calibrate it
    pup_sin_max_na: float = 2.1               # pupil calibration: only LEDs with sinθ < 2.1·NA (bright field + 2 rings: high
                                              # overlap between neighbouring pupils)
    pup_skip_transition: bool = True          # leave out of the pupil calibration the same transition LEDs (NA < sinθ <
                                              # `transition_na`·NA) that the reconstruction leaves out: their images are partly
                                              # vignetted and the space-invariant model does not describe them
    pup_side_px: int = 200                    # side of the central crop where the pupil is calibrated
    pup_it: int = 30                          # iterations of the short Fpie that evaluates each candidate pupil
    pup_grid_um: tuple = (-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 180.0)   # coarse scan of (Δz_x, Δz_y) before refining
    pup_tol_um: float = 5.0                   # tolerance of the refinement (Nelder-Mead)
    pup_max_eval: int = 45                    # maximum number of evaluations of the refinement
    transition_na: float = 1.3                # transition LEDs: those with NA < sinθ < 1.3·NA (bright/dark-field edge) are NOT
                                              # used to reconstruct. Their direct beam grazes the pupil edge (flats of an
                                              # earlier dataset: 0.2-2.3 % of the bright-field brightness, versus < 0.1 % in the
                                              # next ring) and the pure dark-field model does not describe it. In that dataset
                                              # they were the 4 diagonal LEDs (sinθ = 1.18 NA) and produced fringes in the phase.
    calibration_passes: int = 1              # E18 passes. With ≤ 5 bright-field circles a 2nd pass drifts, because NA and
                                              # height are degenerate (calibration synthetic set: h 98.8 → 99.4 mm)
    calib_refit_circles: bool = True          # refit the pose to the circle centres by least squares after E18: its optimiser
                                              # stops part-way in the rotation (11 fields: -0.3 to -0.8° against -0.7 to -1.9°
                                              # at the minimum; simulated +2°: 1.07° by E18, 1.99° after the refit)
    calib_scale: tuple = (1e-3, 1e-2)        # E18: typical scale of (translation [m], rotation [rad]) for the optimiser
    calib_diff_step: tuple = (1e-6, 1e-5)      # E18: finite-difference step (translation, rotation)

    # ========================================= §5 reconstruction =========================================
    factor_hr: int | None = None              # u = LR pixel / HR pixel (integer); None = the minimum covering the synthetic aperture
    hr_na_margin: float = 1.15                # the HR grid is sized with NA·1.15 (the fitted NA may come out larger)
    hr_margin_px: int = 2                     # HR pixels of margin for rounding the Fourier crops to integers
    tile_px: int | None = None              # tile side (T14 §2.4; T ≲ 190 px with dx 1.28 µm and h 98 mm); None = no
                                              # tiling (on an earlier dataset tiling left seams in the overlaps and fixed nothing)
    overlap_px: int = 40                       # overlap between tiles [LR px]
    frac_edge_norm: float = 0.25             # when normalising each tile, a border of 0.25·overlap is ignored
    tile_shift: float = 0.0           # shift of the pose of each tile −f·r_c (f = 1: spherical wave, Z13);
                                              # on an earlier dataset f = 0 gave the lowest cost
    tile_threads: int = 2                    # tiles in parallel (fpm-rs releases the GIL)
    it_fpie: int = 30                         # Fpie iterations (object only) before EPRY
    it_epry: int = 60                         # EPRY iterations after the Fpie ones, the same for every reconstruction. With the
                                              # calibrated pupil kept, the fitted radius no longer depends on this number: see the task
                                              # `iterations` of radius_budget.py (measured) and study S9 of the simulations
    patience_it: int = 0                     # EPRY stops if the cost does not improve for this many iterations; 0 = no early stop,
                                              # so that every reconstruction has the same number of iterations
    epry_min_rel_improvement: float = 0.0          # minimum improvement (relative to the cost) that counts for that stop
    epry_recover_pupil: bool = False         # False: the pupil stays at its calibrated value (defocus and astigmatism, §5) and EPRY
                                              # updates only the object and the backgrounds. True: classic EPRY. Refining the pupil
                                              # lets it absorb the errors of the model (LED brightness, noise, stray light), and the
                                              # fitted radius of a sphere then grows with the number of iterations (simulation S9:
                                              # +7 % at 60 iterations, against −0.2 % with the calibrated pupil kept)
    epry_pupil_step: float = 0.1             # step α of the pupil update (O14 Eq. 4; fpm-rs normalises by |O|²max)
    recover_gains: bool = False         # EPRY: estimate one gain per frame. Off: in dark field the gain and the
                                              # high object spectrum are ambiguous and the gain runs to its bound
                                              # (calibration synthetic set: R bias +0.076 → +0.037 µm when turned off)
    frame_gain_bounds: tuple = (0.3, 3.0)        # bounds of that gain (if enabled)
    use_gd: bool = False                     # final refinement by Poisson likelihood with truncated gradient (B16)
    it_gd: int = 40                           # iterations of that refinement
    gd_step: float = 0.5                      # object step in that refinement
    gd_truncation: float = 25.0             # threshold α_h of B16 (fpm-rs applies it per batch: not exactly the paper's)
    # ------------------------- §5 orientation and phase-sign tests -------------------------
    test_side_px: int = 160                 # side of the central crop for those tests
    test_it: int = 15                       # iterations of the short Fpie that breaks the orientation tie
    ratio_rms_orientation: float = 2.0        # the orientation with the lowest E18 rms wins if the second is > 2 times worse;
                                              # otherwise the tie is broken with a short Fpie
    phase_background_sigma_um: float = 15.0         # `check_sign`: scale of the slow background subtracted from the bright-field image
    sigma_particle_um: float = 1.0           # `check_sign`: scale (σ) of a particle
    n_sign_extremes: int = 40                # `check_sign`: how many dark discs (the most pronounced) vote on the sign
    sign_max_candidates: int = 300           # `sign_refocused`: maximum number of voting candidates (the most significant)
    sign_min_rad: float = 0.3                # `sign_refocused`: only those with a clear phase vote (noise gives |Δφ| ≲ 0.2 rad)
    z_particle_sign: float = 6.0            # `check_sign`: threshold [MAD] for the dark discs of the bright field
    sign_window_sigmas: float = 6.0         # `check_sign`: window of the local minimum = 6 σ_particle
    sign_radius_sigmas: float = 2.0           # `check_sign`: radius of the particle disc = 2 σ_particle
    sign_ring_radii: tuple = (2, 3)       # `check_sign`: reference ring for the phase, between 2R and 3R
    norm_step_px: int = 8                     # `_normalize`: subsampling of the phasor to compute the phase gradients
    norm_cutoff_mad: float = 3.0               # `_normalize`: robust rejection (particles) in the degree-2 polynomial fit
    it_norm: int = 4                          # `_normalize`: iterations of that rejection

    # ====================================== §6 LED prediction ======================================
    frac_held_out: float = 0.10              # fraction of held-out LEDs (left out of the reconstruction) to validate the model
    held_out_ring_steps: float = 0.5             # background of a held-out LED = median of the backgrounds of the used LEDs
                                              # within ±0.5 steps of its own distance to the axis
    seed: int = 20261106                   # seed of the random choice of held-out LEDs

    # ============================ §7 detection v1 (`detect`): see the note in §7b ============================
    det_channel: str = "complex"               # detection map: 'complex' = |t/b̂ − 1| (scattered field) or 'amplitude'
    det_background_um: float = 40.0                # window of the median giving the slow background b̂ (≥ 4 times the max diameter)
    det_background_samples: int = 8               # samples per window when computing that median on the downsampled image
    det_scales_um: tuple = (0.5, 1.0, 2.0)   # σ of the smoothings (scale space; particles of 1 to 10 µm)
    det_min_window_px: int = 3               # minimum window of the local maximum
    det_t_sigma: float = 8.0                  # minimum significance of a seed [robust σ]
    det_f_rel: float = 0.5                    # the mask of each seed is the region above 0.5 × its peak (half width)
    det_df_rel: float = 0.1                   # ±δ of the "stability score" (K23 App. B): compares the masks at f − δ and f + δ
                                              # (also used by v2)
    det_stab_min: float = 0.30               # minimum stability (a Gaussian blob gives ln(f+δ)/ln(f−δ) = 0.56 at any SNR)
    det_D_min_um: float = 1.0                 # minimum equivalent diameter (also used by `classify`)
    det_D_max_um: float = 12.0                # maximum equivalent diameter
    det_ellip_min: float = 0.4                 # minimum ellipticity √(λmin/λmax) (2nd-order moments of the mask)
    det_solidity_min: float = 0.60             # minimum solidity = area / area of the convex hull
    det_nms_frac: float = 0.5                 # duplicates: a centre < 0.5·D_eq from a better candidate is the same one
    det_artifact_area_um2: float = 110.0           # extended object if its area exceeds this (≈ 12 µm disc): dust, bubbles, fibres
    det_artifact_length_um: float = 15.0            # ... or if its major axis (4σ) exceeds this (streak, fibre)
    det_artifact_exclusion_um: float = 10.0           # exclusion zone around each extended object (its fringes)
    det_halo_um: float = 2.0                  # an extended object whose seed lies < max(D_k/2, 2 µm) from a compact candidate
                                              # is its halo and is not flagged as an artifact
    det_edge_um: float = 5.0                 # candidates closer than 5 µm to the edge → class 'border' (v1 and v2)

    # ================== §7b detection v2 (`detect_particles`, the one used by default) ==================
    # The det_* above belong to `detect` (v1), kept because `sign_refocused` uses it INSIDE the reconstruction: changing
    # a det_* would invalidate the cache of the reconstructions (≈ 3 h). That is why v2 has its own det2_* parameters.
    det_method: str = "v2"                    # 'v2' = detect_particles (default) | 'v1' = detect (previous)
    det2_sigma_um: float = 0.5                # smoothing of the map |t/b̂ − 1| at the scale of the particle CORE
    det2_z: float = 8.0                       # seed: (g − median)/σ_MAD ≥ 8, relative to the global background and to its local ring
    det2_sep_um: float = 3.0                  # window of the local maximum
    det2_ring_um: tuple = (4.0, 7.0)        # ring of the LOCAL background of each seed [µm]: the halo texture of a strong
                                              # particle does not stand out from its surroundings and gives no candidates of its own
    det2_R_max_um: float = 8.0                # the masks are searched within this radius (they do not spread over the halo)
    det2_f_group: float = 0.35                # region that a particle "absorbs" (streak lobes, halo): g > 0.35·peak
    det2_f_core: float = 0.5                # particle core (D_eq, centroid, labels): g > 0.5·peak (half width)
    det2_dup_um: float = 10.0                 # another candidate < 10 µm away (seed or centroid) and weaker than
    det2_dup_frac: float = 0.6                #   0.6 × the strongest one is a lobe or the halo of the same particle
    det2_ext_sigma_um: float = 2.0            # extended objects (dust, fibres, bubbles) = connected regions of the map smoothed at 2 µm
    det2_ext_z: float = 12.0                  #   above median + 12·MAD (11-13 med10: ≈ 0.2 of |t/b̂ − 1|)
    det2_ext_area_um2: float = 500.0          #   with area > 500 µm² (11-13 med10: particle + halo 80-210 µm², dust 990-4050)
    det2_ext_margin_um: float = 3.0           # margin around the extended objects and the fixed mask (v1 used 10 µm)
    det2_D_max_um: float = 15.0               # core with a diameter larger than this → extended

    # ================================ §7-8 classification and final decision ================================
    cls_ring_um: float = 2.0                # width of the ring where the local complex background of each candidate is measured
    cls_dn_eff_range: tuple = (0.005, 0.30)    # (diagnostic) range of Δn_eff = φ_peak·λ/(4π R_eq); deliberately loose: the
                                              # raw bright-field minimum (0.12) indicates a large Δn·R
    cls_shape_range: tuple = (0.20, 1.0)      # (diagnostic) range of κ = ⟨φ⟩/φ_peak (ideal spherical cap: 2/3)
    cls_central_peak_frac: float = 0.8        # (diagnostic) the maximum of the radial profile must lie < 0.8·R_eq from the centre
    cls_radial_step_px: float = 1.0           # width of the rings of the radial profile [HR px]
    cls_patch_margin_px: int = 3             # side of the classification patch = 2⌈r_outer⌉ + 3 px
    cls_sep_min_um: float = 2.0               # minimum edge-to-edge separation to be 'isolated' (otherwise 'close')
    cls_max_jump_rad: float = np.pi / 2      # (diagnostic) φ_peak > π is only credible if the jumps between rings are < π/2
    cls_dn_fit_range: tuple = (0.015, 0.070)  # [-] FITTED Δn compatible with PA-12 in DMSO; below → 'dn_low', above → 'strong'
    cls_R_min_um: float = 1.5                 # DECLARED lower bound on R: valley of the R histogram between a small population and
                                              # the PA-12 one. Those with smaller R are 'small'; the R statistics are truncated here
    stat_chi2_max: float = 20.0               # DECLARED upper bound of χ²_red of the sphere fit in the statistics. In the measured fields
                                              # ln χ²_red has one peak (1-17) and, above 20, objects that no sphere describes
    cls_min_phase_rad: float = 0.6             # minimum peak phase of the fitted sphere, φ_fit = 4πΔn·R/λ, to be a real object
                                              # (11-13: weak candidates and halos give φ_fit ≈ 0.25 rad, 90th percentile 0.5-0.6;
                                              # the particles give ≥ 0.6)
    cls_focus: bool = True                     # digitally refocus each candidate BEFORE classifying and fitting it. The spheres
                                              # of a thick suspension in DMSO are not all in the focal plane; out of focus
                                              # their phase turns into ± rings with amplitude contrast and the fit fails
                                              # (earlier dataset: 11 isolated with Δz = ±6 µm, at the bound and out of the statistics)
    cls_focus_dz_max_um: float = 30.0          # the focal plane is searched within ±30 µm
    cls_focus_step_um: float = 1.0             # step of that search (then refined with a parabola)

    # ============================================ §8 metrology ============================================
    n_medium: float = 1.478                    # [-] refractive index of the medium (DMSO); used by the defocus propagator
    met_dn_free: bool = True                 # Δn free in the fit; False → fixed Δn = met_dn_fixed ± met_u_dn
    met_dn_fixed: float = 0.022                # [-] fixed Δn (if met_dn_free = False)
    met_u_dn: float = 0.010                   # its uncertainty (propagated to R)
    met_dn_bounds: tuple = (0.002, 0.30)       # [-] bounds of Δn in the fit
    met_R_bounds_um: tuple = (0.3, 7.0)        # bounds of R in the fit
    met_fit_dz: bool = True               # fit a residual defocus Δz (R15)
    met_dz_max_um: float = 15.0               # bound of that residual Δz (after the refocusing of §7). With 6 µm the strong
                                              # spheres of 11-13 sat at the bound (flag 2, out of the statistics)
    met_dz_seed_um: float = 1.0            # the fit starts twice, with Δz = ±1 µm, and keeps the better one
    met_fit_plane: bool = True            # fit a linear phase background (tilt) in the patch
    met_side_min_um: float = 16.0             # patch side = max(met_side_min_um, met_side_fac·D_eq)
    met_side_fac: float = 3.0              # [-] patch side factor: side = max(met_side_min_um, 3·D_eq)
    met_n_quadrature: int = 40                # Gauss-Legendre nodes of the Hankel transform of the model
    met_r_int_extra_res: float = 1.0          # R_V: the phase is integrated up to R + 1·(λ/2NA_synth)
    met_n_threads: int = 0                      # processes of the fit if met_parallel = 'processes'; 0 → os.cpu_count()
    met_parallel: str = "serial"                # 'serial' or 'processes'. No threads: the fit is Python code that holds the
                                              # interpreter lock, and two threads were several times slower than one
    met_chunksize: int = 4                    # particles per batch when distributing the work
    met_center_margin_um: float = 2.0         # the fitted centre may move ±2 µm from the seed
    met_rel_step_dn: float = 1e-4             # relative step of the numerical derivative ∂r/∂Δn (propagates u(Δn) when Δn is fixed)
    met_dn_hypotheses: tuple = (0.022, 0.046)  # Δn values used for the volume radius R_V (lab-notebook value and an external estimate)
    met_u_sys_R_um: float = 0.025            # systematic uncertainty of R from the reconstruction (calibration synthetic set:
                                              # bias +0.021 ± 0.004 µm)
    met_u_sys_dn: float = 0.0016             # same for Δn (bias −0.0015 ± 0.0001)
    met_u_h_mm: float = 2.0                   # uncertainty of the LED-array height (measured by hand: E18 does not pin it down);
                                              # the synthetic gate uses 0
    met_dRdh_um_mm: float = 0.020             # sensitivity dR/dh measured on the synthetic set
    met_ddndh_mm: float = 0.0015              # sensitivity dΔn/dh [1/mm]

    # ============================================ §9 statistics ============================================
    stat_M_outlier: float = 3.5                # outlier if the modified z of ln χ²_red exceeds 3.5 (worse fits only; IH93)
    stat_n_bootstrap: int = 2000               # bootstrap resamples
    stat_it_mle: int = 60                      # Fisher-scoring iterations for the intrinsic spread s²
    stat_seed: int = 12345                  # bootstrap seed
    stat_D_nom_um: float = 5.0                 # nominal diameter of the PA-12 Dantec PSP-5 (mean of a broad distribution)
    stat_u_D_nom_um: float = 0.0               # its uncertainty

    # ============================================ §10 validation ============================================
    val_tol_match_um: float = 1.0             # two detections are the same particle if their centres are < 1 µm apart
    val_k_compat_R: float = 2.0               # R compatible between checkerboard halves if |R_A − R_B| < 2·√(u_A² + u_B²)
    val_frc_threshold: float = 1 / 7             # FRC threshold between the halves (Rosenthal & Henderson 2003)
    val_frc_hp_um: float = 5.0                # high-pass filter before the FRC [µm]
    val_frc_smoothing: int = 3                # smoothing of the FRC curve [rings]
    val_held_out_recalibrate: bool = True     # recalibrate the geometry WITHOUT the held-out LEDs
    val_registration_sigma_um: float = 4.0        # registration reconstruction ↔ synthetic ground truth: high-pass of the phase [µm]
    val_recall_min: float = 0.9               # gate: minimum fraction of true spheres detected
    val_precision_min: float = 0.9            # gate: minimum fraction of accepted objects that are true spheres
    val_coverage_min: float = 0.85           # gate: minimum fraction with |R̂ − R| < 1.96 u (95 % CI); same for Δn
    val_overlap_k_min: float = 0.40            # minimum overlap in k of the pupils of neighbouring LEDs (Dong 2014: ≳ 35-40 %)
    val_tol_na_rel: float = 0.15              # the fitted NA may not deviate more than 15 % from the nominal one
    val_max_mask_frac: float = 0.05        # maximum fraction of masked pixels (saturated + defects)
    val_gate_path: str = os.environ.get("FPM_SIM", "")         # synthetic set of the gate; "" → <results_dir>/sim/Ap (generated)
    val_multiexp_path: str = os.environ.get("FPM_SIM_B", "")   # synthetic set B; "" → <results_dir>/sim/B/capture_sim
    val_sim_n_lr: int = 200                   # side [LR px] of the synthetic sets
    val_sim_n_spheres: int = 40               # spheres per synthetic set
    val_sim_seed: int = 7                  # set A = CALIBRATION set: used to fix met_u_sys_*, df_background,
                                              # calibration_passes, epry_pupil_step and the EPRY stopping point
    val_simB_seed: int = 11                # set B: two exposures per LED (test of the HDR fusion)
    val_simAp_seed: int = 23               # set A' = VALIDATION set (the gate's): another seed and a geometry perturbed within
    val_simAp_geo: tuple = (99.0, 0.3, -0.3, 0.5, 0.071)       # what E18 recovers: (h_mm, tx_mm, ty_mm, rz_deg, NA)

    # ============================================== §11 figures ==============================================
    fig_font_pt: float = 8.0                # font size
    fig_width_in: float = 7.0                 # figure width: double column (178 mm)
    fig_dpi: int = 300                     # [dots per inch] raster resolution of the saved figures
    fig_bar_um: float = 50.0                # scale bar of the full field
    fig_zoom_bar_um: float = 10.0           # scale bar of the zooms
    fig_zoom_um: float = 40.0                 # side of the F4 zoom
    fig_profile_step_um: float = 0.25          # width of the rings of the radial profiles of F7 and F12
    fig_rho_zernike_max: float = 0.95         # F5: the Zernikes are fitted in ρ < 0.95 (the pupil edge is poorly recovered)
    fig_pupil_threshold: float = 0.5            # F5: pupil support = |P| > 0.5·max
    fig_arrow_x: float = 10.0                # F2: magnification of the nominal → calibrated arrows
    fig_colours: tuple = ("#2a78d6", "#eb6834", "#1baf7a")     # categorical palette (≤ 3 colours)
    fig_ink: tuple = ("#0b0b0b", "#52514e", "#898781")       # greys: text, axes and secondary lines
    fig_sequential: tuple = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")   # sequential palette (LED rings in F9)
    fig_ring_steps: tuple = (1.5, 3.2, 5.0)  # F9: limits of the exposure rings of an earlier dataset [LED steps]
    fig_max_fits: int = 24                 # F12: maximum number of particles in the fit gallery
    tag: str = ""                        # label at the top left of EACH figure and prefix of its file name
                                              # (set by §12b: 'med2', 'shared_calibration', 'general'); "" = no label

    # ================================= §12b several fields of the same sample =================================
    multi_root: str = os.environ.get("FPM_MULTI", "")   # folder with ONE field per subfolder (format L or P);
                                              # "" → `data_path` (if `data_path` is already a field, only that one is run)
    multi_sets: tuple = ()                    # explicit paths of the fields (replace the search in multi_root)
    multi_pattern: str = "*"                   # glob filter on the subfolder names (e.g. "med*")
    multi_processes: int = 0                   # parallel processes; 0 → min(fields, cores, 0.85·free RAM / RAM per field)
    multi_subprocesses: bool = True            # False → everything serially in this process (for debugging)
    multi_script: str = os.environ.get("FPM_SCRIPT", "")  # .py run by each child process; "" → this file
    multi_mem_gb: float = 0.0                 # RAM per field [GB]; 0 → estimate it as base + images·pixels·bytes_px
    multi_mem_base_gb: float = 0.3            # fixed part of that estimate
    multi_bytes_px: float = 40.0              # bytes per pixel and per image (peak measured on a 15×15 synthetic set of 256² px: 1.24 GB)
    multi_checkerboard: str = "all"              # checkerboard validation: 'all' | 'first' (only the 1st field) | 'none'
    multi_geometry: str = "own"           # 'shared' = geometry and pupil of the shared calibration in all fields
                                              # (valid only if the sample was translated between fields WITHOUT refocusing);
                                              # 'own' = each field calibrates its own
    multi_gate: bool = True                   # run the synthetic gate once (it does not depend on the data)
    multi_profile_rho_max: float = 2.0         # the radial profiles extend to r = 2 R̂ (F11, M6)
    multi_profile_step: float = 0.1            # width of their rings: 0.1 R̂
    multi_mosaic_px: int = 500               # maximum side of each panel of M0 and M1 (reduced by block averaging)
    multi_mosaic_cols: int = 4               # columns of the M1 mosaic
    multi_incomplete: bool = False           # True: also run fields with fewer LEDs than the majority
    multi_calibration: str = ""               # field used to calibrate geometry and pupil ("" = the first one)
    fig_list: tuple = ()                     # figures of `figures` (§11) that are made: () = all; otherwise names ("F4", ...)
    fig_list_sets: tuple = ()                # §12b: `fig_list` of each field in stage 2
    multi_echo_log: bool = True                # §12b: copy the log of each field LIVE to the console while it runs
    multi_show_on_finish: bool = True    # §12b: when EACH field finishes, print its report and show these figures
    multi_figs_on_finish: tuple = ("F4_reconstruction", "F6_detection", "F12_fits")   # §12b: figures shown when each field finishes

    def __post_init__(self):
        """Default results folder: ./results_v7 (never the data folder)."""
        if not self.results_dir:
            object.__setattr__(self, "results_dir", os.path.abspath("results_v7"))

    @property
    def dx_um(self) -> float:
        """Pixel in the object plane [µm] = camera pixel / magnification."""
        return self.pixel_cam_um / self.magnification

CONFIG_FIELDS = {f.name for f in fields(Config)}
CONFIG_FIELDS_ALWAYS = ("lambda_um", "na_obj", "magnification", "pixel_cam_um")   # used through properties (dx_um)
CONFIG_FIELDS_NO_EFFECT = ("read_threads", "tile_threads", "met_n_threads", "met_parallel", "met_chunksize")   # speed only
_CACHE_CLASSES = {}                                                     # dataclasses that the cache knows how to rebuild

def _persistable(c):
    """Registers the class so that it can be saved to and read from the cache (`_to_disk`/`_from_disk`)."""
    _CACHE_CLASSES[c.__name__] = c                                       # registers the class under its name
    return c

def _mad(x, center=None):
    """Robust σ = 1.4826·MAD (normal); `center` = 0 for residuals (MAD about 0)."""
    x = np.asarray(x)                                             # accepts lists
    # 1.4826 = 1/Φ⁻¹(3/4): converts the MAD into σ for a normal distribution
    return 1.4826 * np.median(np.abs(x - (np.median(x) if center is None else center)))

def _source(f):
    """Source code of a function (or, if there is no source file, its bytecode and constants)."""
    try:
        return inspect.getsource(f)                               # text of the code (including comments and docstrings)
    except (OSError, TypeError):
        return repr((f.__code__.co_code, f.__code__.co_consts))   # no source file: bytecode and constants

def _code_names(src):
    """Identifiers that the CODE of `src` uses: comments and docstrings are skipped, other string literals are kept
    (a name inside a string may be looked up dynamically). Used to follow the call graph for the cache key: a word in a
    comment that happens to be a function name must not tie unrelated stages together. Falls back to every word of
    the text if `src` does not parse on its own (e.g. the concatenated methods of a class)."""
    words = lambda t: set(re.findall(r"\b[A-Za-z_]\w*\b", t))
    src = textwrap.dedent(src)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return words(src)
    docs = {(n.body[0].value.lineno, n.body[0].value.col_offset) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)
            and isinstance(n.body[0].value.value, str)}
    names = set()
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.NAME:
            names.add(t.string)
        elif t.type == tokenize.STRING and (t.start[0], t.start[1]) not in docs:
            names |= words(t.string)
        elif t.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            names |= words(t.string)
    return names

def _sources(funcs):
    """Source code of `funcs` and, recursively, of the functions/classes of this module that they name (except Config)."""
    seen, pending, out = set(), list(funcs), []                    # ids already seen, pending functions and collected texts
    while pending:                                                   # walks the call graph
        f = pending.pop()
        # avoids repeats and leaves Config out (its fields enter `_cache_key` by value)
        if id(f) in seen or f is Config:
            continue
        seen.add(id(f))
        if inspect.isclass(f):                # classes: fields + methods (getsource of a class can fail)
            type_name = lambda c: str(c.type).replace(f"{__name__}.", "").replace("__main__.", "")   # same if imported or run in a cell
            # text of the class = names and types of its fields + code of its methods (the field comments are not included)
            s = repr([(c.name, type_name(c)) for c in fields(f)] if is_dataclass(f) else f.__name__) + "".join(
                _source(v) for v in vars(f).values() if inspect.isfunction(v))
        else:
            s = _source(f)                                        # functions: their full code
        out.append(s)                                             # collects the text
        g = getattr(f, "__globals__", globals())                  # namespace where the names it uses are looked up
        for n in _code_names(s):                                  # each identifier used by the code (not by comments)
            o = g.get(n)
            if (inspect.isfunction(o) or inspect.isclass(o)) and getattr(o, "__module__", None) == __name__:
                pending.append(o)                                    # function or class of this module → also enters the key
    return "\n".join(sorted(out))                                 # fixed order: the key does not depend on the traversal order

def _cache_key(cfg, funcs, *prev_keys):
    """Cache key: hash of (sources of the stage, values of the Config fields they read, previous keys)."""
    src = _sources(funcs)                                         # code of the stage and of everything it calls
    # Config fields read by that code (`cfg.field`), plus those used through properties, minus those that only affect speed
    used_items = sorted(((set(re.findall(r"\.(\w+)", src)) & CONFIG_FIELDS) | set(CONFIG_FIELDS_ALWAYS)) - set(CONFIG_FIELDS_NO_EFFECT))
    # SHA-1 of (code, values of those fields, previous keys), 16 characters
    return hashlib.sha1(repr((src, [(k, getattr(cfg, k)) for k in used_items], prev_keys)).encode()).hexdigest()[:16]

def _to_disk(x, arr):
    """Structure → JSON with the arrays stored separately (npz) and the registered dataclasses."""
    if isinstance(x, np.ndarray):                                 # array: goes to the .npz and a reference stays in the JSON
        arr[f"a{len(arr)}"] = x.astype(str) if x.dtype == object else x  # object arrays (e.g. class names) as text
        return {"__npz__": f"a{len(arr) - 1}"}
    if is_dataclass(x) and type(x).__name__ in _CACHE_CLASSES:           # registered dataclass → dict with its class name
        return {"__dc__": type(x).__name__, **{f.name: _to_disk(getattr(x, f.name), arr) for f in fields(x)}}
    # dict: float keys are tagged so that they are recovered as float; '_cfg' is not saved
    if isinstance(x, dict):
        return {("__f__" + repr(k) if isinstance(k, float) else str(k)): _to_disk(v, arr) for k, v in x.items() if k != "_cfg"}
    if isinstance(x, (list, tuple)):                              # lists and tuples → lists
        return [_to_disk(v, arr) for v in x]
    return x.item() if isinstance(x, np.generic) else x           # numpy scalars → Python scalars

def _from_disk(x, arr):
    """Inverse of `_to_disk`: rebuilds dicts, lists, dataclasses and arrays from the JSON and the .npz of the cache."""
    if isinstance(x, dict):
        if "__npz__" in x:                                        # reference to an array in the .npz
            return arr[x["__npz__"]]
        # recovers the float keys and the values
        kw = {(float(k[5:]) if k.startswith("__f__") else k): _from_disk(v, arr) for k, v in x.items() if k != "__dc__"}
        if "__dc__" in x:
            # rebuilds the dataclass (these fields become tuples again)
            return _CACHE_CLASSES[x["__dc__"]](**{k: tuple(v) if k in ("image_orientation", "t_m", "aberr_um") else v for k, v in kw.items()})
        return kw
    return [_from_disk(v, arr) for v in x] if isinstance(x, list) else x  # lists recursively; everything else as is

def _json_load(path):
    """Reads a JSON file (UTF-8) and closes it."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def _json_dump(obj, path, **kw):
    """Writes `obj` as JSON (UTF-8) atomically: to a temporary file that is then renamed, so an interruption never
    leaves a truncated file behind (a truncated cache file would make the next run fail instead of recomputing)."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)

def _stage(name, fn, cfg, cache_key, timings):
    """Runs `fn()` or reads its result from the cache if the key matches; records the time (the original one if cached)."""
    d = os.path.join(cfg.results_dir, "cache")                 # cache folder
    pj, pn = (os.path.join(d, f"{name}.{e}") for e in ("json", "npz"))  # paths of the .json (metadata) and the .npz (arrays)
    if os.path.exists(pj) and os.path.exists(pn):                 # there is a cache for this stage
        meta = _json_load(pj)                                     # reads the metadata
        if meta["cache_key"] == cache_key:                                # same key → the saved result is still valid
            with np.load(pn, allow_pickle=False) as z:
                timings[name] = meta["time_s"]                # keeps the time of the original run
                print(f"  [{name}] cached ({meta['time_s']:.1f} s originally)", flush=True)
                return _from_disk(meta["data"], {k: z[k] for k in z.files})  # rebuilds the result
    # No valid cache: compute and save
    t0 = time.time()
    out = fn()
    timings[name] = round(time.time() - t0, 1)                  # computation time [s]
    print(f"  [{name}] {timings[name]} s", flush=True)
    arr = {}                                                      # arrays that go to the .npz
    meta = dict(cache_key=cache_key, time_s=timings[name], data=_to_disk(out, arr))
    os.makedirs(d, exist_ok=True)
    np.savez(pn + ".tmp.npz", **arr)                              # first writes a temporary file
    os.replace(pn + ".tmp.npz", pn)                               # and renames it: an interruption leaves no half-written .npz
    _json_dump(meta, pj, default=str)                             # metadata and structure in JSON (written last)
    return out

# %% [markdown]
# ## 2. Loading the images
# **What it does.** `inventory` recognises the format of the folder and lists the files; `load_data` reads them in
# parallel and returns a `Data` object with the images in DN and the times in seconds.

# **Accepted formats.**
# - **(L) legacy** (the 11-13 data and an earlier dataset): `{sample, reference, dark}/{t}ms_recortada_400/filaF_colC.tiff`,
#   one frame per LED. The names of the three subfolders are set in `legacy_folders`.
# - **(P) new protocol**: `ROOT/fila{F}_col{C}_color{c}/{t}ms/imagen_frame_{n}.tiff` (several frames per LED; fila = row,
#   col = column). Dark frames in `ROOT-dark/…/{t}ms/` (there the LED name means nothing: they are grouped by time); flat
#   in `ROOT-sinmuestra` (sinmuestra = without sample) with its own `-dark`; metadata in `captura.json`.

# **What is stored for each entry.** An entry is a pair (LED, exposure time): an LED with two exposures gives two
# entries, which §4 fuses. For each one we store:
# - the mean of its N frames;
# - with N ≥ 2, the per-pixel temporal variance (EMVA Eq. 18) and the frame-to-frame variance of the spatial mean (LED
#   flicker, which §3 discounts);
# - a saturation mask built frame by frame (a pixel saturated in a single frame no longer reaches 4095 in the mean).
# Dark frames from different acquisitions are brought to the same spatial mean before computing their variance, so that
# an offset drift between acquisitions (11-13: medians from 187 to 189 DN) is not counted as noise.

# **Shared flat and dark frames** (§12b). If the field does not have its own, those of `flat_path` are used; those of
# `extra_darks` are added to those of the field.

# **Tolerates** missing LEDs, a missing flat and dark frames at only some exposure times (the O + G·t model of §3
# interpolates).

# **Cache.** The key of this stage is the inventory `signature` (paths, sizes and modification times of all files).

# **Functions.** `inventory`, `load_data` (helpers `_list_files`, `_read_group`, `_data_from`).

# %%
RE_T = re.compile(r"^(\d+(?:\.\d+)?)ms")                          # time subfolder: '18ms_…' → 18
RE_LED = re.compile(r"^fila(\d+)_col(\d+)(?:_color(\w+))?(?:\.tiff?)?$", re.I)  # LED name: filaF_colC[_colorX][.tiff]
RE_FRAME = re.compile(r"^imagen_frame_(\d+)\.tiff?$", re.I)       # frame of format P: imagen_frame_N.tiff

@_persistable
@dataclass
class Data:
    """Raw images of one field (§2): one entry per (LED, time), in DN, with its dark frames and its flat."""
    img: np.ndarray            # (E,H,W) float32 mean of the frames [DN]
    var: np.ndarray | None     # (E,H,W) per-pixel temporal variance of ONE frame [DN²] (None if N = 1)
    sat: np.ndarray            # (E,H,W) bool: some frame ≥ sat_dn
    nfr: np.ndarray            # (E,) frames
    t_s: np.ndarray            # (E,) effective exposure [s]
    row: np.ndarray                                              # (E,) LED row
    col: np.ndarray                                               # (E,) LED column
    darks_by_t: dict                  # t_s -> (mean [DN], var | None, n)
    flat: "Data | None" = None                                   # the same entries taken without sample (or None)
    data_format: str = ""                                             # 'L' or 'P'
    meta: dict = field(default_factory=dict)                      # metadata: captura.json, counts, dark exposure times
    var_m: np.ndarray | None = None  # (E,) frame-to-frame variance of the spatial mean [DN²] (0 if N = 1)

def _list_files(root, cfg, p):
    """{(t_s, row, col): [paths]}: format (L) `root/{t}ms_*/filaF_colC.tiff` or (P, p=True)
    `root/filaF_colC_color{c}/{t}ms/imagen_frame_{n}.tiff` (frames sorted by n, keeping only the selected colour)."""
    # ls = sorted contents of a folder (empty if it does not exist)
    out, ls = {}, lambda d: sorted(os.listdir(d)) if os.path.isdir(d) else []
    for a in ls(root):                                            # first level: LED (P) or time (L)
        for b in ls(os.path.join(root, a)):                       # second level
            st, led = (b, a) if p else (a, b)                  # (time subfolder, LED name)
            # recognises time and LED; d = LED folder (P) or file (L)
            mt, m, d = RE_T.match(st), RE_LED.match(led), os.path.join(root, a, b)
            if not (mt and m) or (p and m[3] and m[3] != cfg.color):  # not a valid entry, or another colour
                continue
            # P: the frames in the folder sorted by number; L: the file is the only frame
            fr = sorted((os.path.join(d, f) for f in ls(d) if RE_FRAME.match(f)),
                        key=lambda f: int(RE_FRAME.match(os.path.basename(f))[1])) if p else [d]
            if fr:
                # key (effective t [s], row, col); effective t = nominal − dead time
                out[(round(float(mt[1]) / 1e3 - cfg.dead_time_s, 7), int(m[1]), int(m[2]))] = fr
    return out

def inventory(data_path, cfg):
    """(format, {sample, reference: {(t, r, c): paths}}, sample darks {t: paths}, flat darks, meta, signature)."""
    data_path, leg = data_path.rstrip("/"), dict(cfg.legacy_folders)       # names of the format-L subfolders
    if os.path.isdir(os.path.join(data_path, leg["sample"])):         # has a sample subfolder → format L
        data_format, meta = "L", {}
        # where to look for each role: in the field or, if missing there, in the shared reference
        base = lambda v: data_path if os.path.isdir(os.path.join(data_path, v)) or not cfg.flat_path else cfg.flat_path.rstrip("/")
        role_files = {k: _list_files(os.path.join(base(v), v), cfg, False) for k, v in leg.items()}   # shared flat/darks if missing
        dark_m = {}                                                # sample darks grouped by time: {t: [paths]}
        for (t, _, _), p in role_files.pop("dark").items():         # the key of a dark frame is only its time
            dark_m.setdefault(t, []).extend(p)                     # collects the paths of each time
        for d in cfg.extra_darks:                                  # dark frames of other acquisitions (shared calibration)
            for (t, _, _), p in _list_files(d, cfg, False).items():   # loops over the dark frames of the other acquisitions
                if t in dark_m:                                    # only times that the field already has
                    dark_m[t] = sorted(set(dark_m[t]) | set(p))     # union without duplicates
        dark_f = dark_m                                             # in format L the flat uses the same dark frames
    else:
        data_format = "P"                                             # otherwise, format P
        flat = cfg.flat_path.rstrip("/") or data_path + cfg.flat_suffix   # flat shared by several fields (§12b) or its own
        role_files = {"sample": _list_files(data_path, cfg, True), "reference": _list_files(flat, cfg, True)}  # sample and flat
        dark_m = {t: p for (t, _, _), p in _list_files(data_path + cfg.dark_suffix, cfg, True).items()}  # sample darks (ROOT-dark)
        # flat darks; if there are none, those of the sample
        dark_f = {t: p for (t, _, _), p in _list_files(flat + cfg.dark_suffix, cfg, True).items()} or dark_m
        dark_m = dark_m or dark_f                                    # and vice versa
        cj = os.path.join(data_path, "captura.json")                   # acquisition metadata
        meta = _json_load(cj) if os.path.exists(cj) else {}  # {} if it does not exist
    if not role_files["sample"] or not dark_m:                        # without sample images or darks we cannot go on
        raise FileNotFoundError(f"no sample images or dark frames in {data_path} (format {data_format})")
    # all the files involved
    all_items = sorted(p for d in (role_files["sample"], role_files["reference"], dark_m, dark_f) for v in d.values() for p in v)
    # signature: hash of paths, sizes and dates (changes if any file changes)
    signature = hashlib.sha1(repr([(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in all_items]).encode()).hexdigest()[:16]
    return data_format, role_files, dark_m, dark_f, meta, signature

def _read_frame(path, cfg):
    """One raw frame [DN, float64], cropped to `cfg.window_px` = (row, column, side) if that is set."""
    a, v = _read_tiff(path), cfg.window_px
    return (a[v[0]:v[0] + v[2], v[1]:v[1] + v[2]] if v else a).astype(np.float64)

def _read_group(paths, cfg, subtract_mean=False):
    """Combines the N frames of an entry. Returns (mean, per-pixel temporal variance with ddof=1 or None if N = 1,
    saturation mask, N, frame-to-frame variance of the spatial mean).
    `subtract_mean` (dark frames from different acquisitions): each frame is brought to the common spatial mean before the
    variance, so that an offset drift between acquisitions (11-13: medians 187-189 DN) is not counted as temporal noise."""
    s, s2, sat, mc = None, None, None, []                         # accumulators Σa, Σa², saturation and per-frame means
    # With `subtract_mean`: reads and crops all frames at once (they are needed for the common mean)
    ims = [_read_frame(r, cfg) for r in paths] if subtract_mean else None
    m0 = float(np.mean([a.mean() for a in ims])) if subtract_mean else 0.0  # common spatial mean of all frames
    for i, r in enumerate(paths):                                 # one frame at a time
        # frame shifted to the common mean (if `subtract_mean`) or read and cropped
        a = ims[i] - ims[i].mean() + m0 if subtract_mean else _read_frame(r, cfg)
        s, s2 = (a, a * a) if s is None else (s + a, s2 + a * a)  # accumulates Σa and Σa²
        sat = (a >= cfg.sat_dn) if sat is None else (sat | (a >= cfg.sat_dn))  # saturated in some frame
        mc.append(a.mean())                                       # spatial mean of the frame (for LED flicker)
    n = len(paths)                                                # number of frames
    m = s / n                                                     # per-pixel temporal mean
    var = ((s2 - n * m * m) / (n - 1)).astype(np.float32) if n > 1 else None  # temporal variance with ddof = 1: (Σa² − n·m²)/(n − 1)
    # returns (mean, temporal variance, saturation, N, frame-to-frame variance of the spatial mean)
    return m.astype(np.float32), var, sat, n, float(np.var(mc, ddof=1)) if n > 1 else 0.0

def _data_from(entries, darks_by_t, cfg, data_format):
    """Reads the entries of `entries` and their dark frames in parallel and builds `Data` (without flat)."""
    if not entries:
        return None                                               # no entries (e.g. the flat is missing)
    entry_keys = sorted(entries, key=lambda k: (k[1], k[2], k[0]))      # order: row, column, time
    with ThreadPoolExecutor(cfg.read_threads) as ex:
        res = list(ex.map(lambda k: _read_group(entries[k], cfg), entry_keys))  # reads each entry in parallel
        # and each group of dark frames (mean-aligned if there is more than one)
        ro = dict(zip(sorted(darks_by_t), ex.map(lambda t: _read_group(darks_by_t[t], cfg, subtract_mean=len(darks_by_t[t]) > 1), sorted(darks_by_t))))
    has_var = all(r[1] is not None for r in res)                  # variance only if all entries have ≥ 2 frames
    # Builds Data: images, variances, saturation, frames, times, LED, darks {t: (mean, var, n)} and variance of the means
    return Data(np.stack([r[0] for r in res]), np.stack([r[1] for r in res]) if has_var else None,
                 np.stack([r[2] for r in res]), np.array([r[3] for r in res]), np.array([k[0] for k in entry_keys]),
                 np.array([k[1] for k in entry_keys]), np.array([k[2] for k in entry_keys]),
                 {t: (m, v, n) for t, (m, v, _, n, _) in ro.items()}, None, data_format, var_m=np.array([r[4] for r in res]))

def load_data(cfg: Config, inv=None) -> Data:
    """Loads the field `cfg.data_path` (format P or L). Output: `Data` in DN, t in s. `inv` = output of `inventory`."""
    data_format, role_files, dark_m, dark_f, meta, _ = inv or inventory(cfg.data_path, cfg)  # if no inventory was passed, it is made now
    ds = _data_from(role_files["sample"], dark_m, cfg, data_format)        # sample images with their dark frames
    ds.flat = _data_from(role_files["reference"], dark_f, cfg, data_format)  # flat with its own (None if there is none)
    # counts and times, for the report
    ds.meta = dict(meta, n_sample=len(role_files["sample"]), n_flat=len(role_files["reference"]), dark_times_s=sorted(dark_m))
    return ds

# %% [markdown]
# ## 3. Sensor: dark, defects, noise, linearity and LED brightness (EMVA 1288)
# **What it does.** `characterize_sensor` measures, with the dark frames and the flats, everything §4 needs to go from
# DN to normalised intensity and to know its noise. It returns a `Sensor`. Steps:

# 1. **Dark** D(t) = O + G·t per pixel (O = offset, G = dark current), fitted with the dark frames at ≥ 2 times.
#    **Defects**: pixels with anomalous G or offset (more than `defect_threshold_sigma` robust σ away). The slope G of
#    each pixel is used only for the hot pixels: elsewhere G ≈ 0 and subtracting it pixel by pixel would only add noise
#    (the median is used there).

# 2. **Noise curve (PTC)**: variance V versus signal μ, which gives the gain K [DN/e⁻] and the read noise σ0² [DN²].
#    Model (EMVA Eq. 14): V = (σ0² + σ_q²)(1/n + h) + K·(μ + Ḡt)/n + p²·⟨y²⟩, with n = frames averaged, h·σ0² = variance
#    of the estimated dark, Ḡt = dark-current signal and p²⟨y²⟩ = pixel-to-pixel response non-uniformity (PRNU).
#    - With ≥ 2 frames per LED, V is the temporal variance corrected for LED flicker (−Var(m_n)·⟨y²⟩/⟨y⟩²).
#    - With 1 frame (the 11-13 data and an earlier dataset), V is the image variance at frequencies
#      |f| > `ptc_band_margin`·2NA/λ, which neither the object nor the illumination reach (Hann window). In this case the
#      PRNU does enter.
#    - If there are several dark frames per time (shared calibration of 11-13), their temporal variance gives direct
#      points of σ0².
#    The error of each V is the spread between angular sectors of the spectrum. The fit is weighted and rejects outliers
#    iteratively. If χ²_red > 1, the uncertainties of K and σ0² are multiplied by √χ²_red (our choice; EMVA does not
#    require it).

# 3. **Linearity** (EMVA §6.9, Eqs. 58-63): signal versus a_k·t within 5-95 % of the range; LE = (max δ − min δ)/2 [%].
#    Only computed with ≥ `lin_min_levels` distinct times (earlier dataset: a single time per bright-field LED → "not
#    measurable").

# 4. **Brightness of each LED**: a_k = a0·cos^p θ_k, fitted with the bright-field flats. The exponent p =
#    `p_cos_brightness` is fixed: with NA 0.07 the range of cos θ in bright field is too small to measure it. The CV of the
#    residual is reported alongside the value that shot noise alone would give.

# 5. **Fixed mask** (dust on the optics): spots of the no-sample flat that deviate from their surroundings by more than
#    `fixed_mask_threshold`.
# **Functions.** `characterize_sensor`, `Sensor.dark`, `_v_out_of_band` (out-of-band variance), `_cos_theta`.

# %%
@_persistable
@dataclass
class Sensor:
    """Result of `characterize_sensor` (§3): dark, defects, gain and noise, linearity, LED brightness and
    fixed mask."""
    O_dn: np.ndarray            # (H,W) dark offset per pixel [DN]
    G_dn_s: np.ndarray          # (H,W) dark current [DN/s] (per-pixel only for the hot pixels; median elsewhere)
    defects: np.ndarray        # (H,W) bool: defective pixels (hot or anomalous offset)
    h_dark: float                # variance of the estimated dark = h·σ0² (h = 1/dark frames averaged)
    K_dn_e: float               # camera gain [DN/e⁻]
    u_K: float                  # its uncertainty
    s0_dn2: float               # read noise σ0² [DN²] (without quantization)
    u_s0: float                 # its uncertainty
    prnu2: float                # pixel-to-pixel response non-uniformity p² (0 if not fitted)
    chi2r: float                # χ²_red of the noise-curve (PTC) fit
    ptc_method: str             # 'temporal (pairs)' or 'out of band (Hann)'
    ptc_points: dict                # PTC points: μ, V, e (error), role, used, a0 (for F1)
    a0_dn_s: float              # brightness of an on-axis LED, without sample [DN/s]
    p_cos: float                # exponent of the brightness a_k = a0·cos^p θ_k
    cv_led: float               # relative spread of the LED brightness about that model
    cv_expected: float          # the spread that shot noise alone would give
    n_flats_bf: int             # bright-field flats used
    notes: list                 # warnings for the report
    var_q: float = 1 / 12       # σ_q² [DN²]: the total read noise of the model is s0_dn2 + var_q
    cv_temporal: float = float("nan")
    lin: dict = field(default_factory=dict)
    fixed_mask: np.ndarray | None = None   # (H,W) bool: dust on the optics/camera (from the flat), excluded from the data in §4
    flat_rel: np.ndarray | None = None       # (H,W) bright-field flat / its median (for the calibration figure)
    n_darks: int = 0                       # dark frames per time used

    def dark(self, t_s):
        """D(t) = O + G·t [DN]."""
        return self.O_dn + self.G_dn_s * np.float32(t_s)

def _fill_defects(y, defect, cfg):
    """Replaces the defects with the local median (for the FFT and for the initialiser, which requires complete frames)."""
    y = y.copy()                                                  # copy: does not modify the original
    y[defect] = ndimage.median_filter(y, cfg.defect_median_px)[defect]  # puts the local median in the defective pixels
    return y

@lru_cache(maxsize=4)                                             # computed once per image size
def _sectors(H, W, r_px, nsec):
    """Hann window and angular-sector label (−1 = inside the band or on the axis cross (zero row/column))."""
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")       # [cycles/px]
    sel = (np.hypot(fy, fx) > r_px) & (np.abs(fy) > 2 / H) & (np.abs(fx) > 2 / W)  # without the row/column cross
    sec = np.floor((np.arctan2(fy, fx) % np.pi) / np.pi * nsec).astype(int) % nsec  # P(f) = P(−f): half plane
    # 2D Hann window and flattened sector labels
    return np.outer(np.hanning(H), np.hanning(W)), np.where(sel, sec, -1).ravel()

def _v_out_of_band(y, r_px, nsec):
    """(⟨μ⟩_w, V, e_V, ⟨y²⟩_w) of the white noise at |f| > r_px [cycles/px] with Hann (normalisation Σw²: E[V] = σ²);
    e_V = spread between sectors (the nominal number of modes overestimates the d.o.f.: Hermiticity and window)."""
    w, sec = _sectors(*y.shape, round(r_px, 6), nsec)            # window and sector of each frequency
    m = float(np.sum(w * w * y) / np.sum(w * w))                  # window-weighted mean
    # power spectrum of the image minus its mean, normalised by Σw²
    P = (np.abs(np.fft.fft2(w * (y - m))) ** 2 / np.sum(w * w)).ravel()
    # mean power of each sector (out-of-band frequencies only)
    v = np.bincount(sec[sec >= 0], P[sec >= 0], nsec) / np.bincount(sec[sec >= 0], minlength=nsec)
    # mean over sectors, standard error between sectors and weighted ⟨y²⟩
    return m, float(v.mean()), float(v.std(ddof=1) / np.sqrt(nsec)), float(np.sum(w * w * y * y) / np.sum(w * w))

def _cos_theta(row, col, cfg):
    """cos θ of the LED (row, col) with the nominal geometry (h, pitch, axis)."""
    # distance from the LED to the axis, on the array [mm]
    r = np.hypot(np.asarray(row) - cfg.on_axis_led[0], np.asarray(col) - cfg.on_axis_led[1]) * cfg.led_pitch_mm
    return cfg.h_led_mm / np.hypot(r, cfg.h_led_mm)               # cos θ = h/√(r² + h²)

def characterize_sensor(ds: Data, cfg: Config) -> Sensor:
    """Dark, defects, PTC (K, σ0², χ²), linearity and per-LED brightness. Units: DN, s, e⁻. EMVA Eqs. 5, 14-19, 29-30, 58-63."""
    notes, q = [], cfg.var_q_dn2                                  # warnings for the report; q = quantization variance
    # --- 1. Dark D(t) = O + G·t and defects ---
    ts = np.array(sorted(ds.darks_by_t))                                 # available dark exposure times
    D = np.stack([ds.darks_by_t[t][0] for t in ts]).astype(np.float64)   # (T,H,W) mean dark frames
    nd = np.array([ds.darks_by_t[t][2] for t in ts], float)              # frames averaged in each dark
    if len(ts) >= 2:                                           # line O + G·t per pixel (least squares weighted by n)
        tm = np.sum(nd * ts) / nd.sum()                           # mean time weighted by frames
        # slope G of each pixel (weighted line, closed form)
        Gp = np.tensordot(nd * (ts - tm), D - np.tensordot(nd, D, 1)[None] / nd.sum(), 1) / np.sum(nd * (ts - tm) ** 2)
        hot = np.abs(Gp - np.median(Gp)) > cfg.defect_threshold_sigma * _mad(Gp)  # hot: anomalous slope
        if len(ts) == 2:
            notes.append("dark frames at 2 times: the line O + G·t has no degrees of freedom (EMVA asks for ≥ 6)")
    else:
        Gp, hot = np.zeros_like(D[0]), np.zeros(D.shape[1:], bool)  # a single time: G = 0 and no hot pixels
        notes.append("a single dark exposure time: G = 0 (dark current not measured)")
    Gm = float(np.median(Gp))                                     # typical dark current (median)
    G = np.where(hot, Gp, Gm)                                # per-pixel G only for the hot pixels; the median elsewhere
    O = np.tensordot(nd, D - G[None] * ts[:, None, None], 1) / nd.sum()  # offset O = weighted mean of D − G·t
    dO = O - ndimage.median_filter(O, cfg.offset_median_px)      # offset minus its local background
    defect = hot | (np.abs(dO) > cfg.defect_threshold_sigma * _mad(dO))  # defect = hot or anomalous offset
    h = 1.0 / nd.sum()                                         # outside defects the dark is the average of Σn frames
    g_O = max(Gm, 0) * np.sum(nd * ts) / nd.sum() ** 2         # dark-current shot noise in the estimated O [DN]
    darks_by_t = lambda t: (O + G * t).astype(np.float32)                # estimated dark at any time t
    # --- PTC: V − σ_q²·a0 = σ0²·a0 + K·a1 + p²·q2 ---
    # per PTC point: coefficients a0 (read), a1 (shot), V, error, role, q2 (PRNU) and temporal CV
    a0, a1, V, e, role, q2, cvt = [], [], [], [], [], [], []
    temporal = ds.var is not None                                 # is there a temporal variance (≥ 2 frames per entry)?
    r_band = cfg.ptc_band_margin * 2 * cfg.na_obj / cfg.lambda_um * cfg.dx_um      # margin·2NA/λ in cycles/px
    for x, name in [(ds, "sample")] + ([(ds.flat, "flat")] if ds.flat is not None else []):  # loops over sample and flat
        for i in range(len(x.t_s)):                               # each entry
            y = x.img[i] - darks_by_t(x.t_s[i])                          # dark-subtracted signal [DN]
            ok = ~defect & ~x.sat[i]                              # usable pixels
            # skips empty frames, nearly saturated ones and those with any saturated pixel
            if not ok.any() or y[ok].mean() > cfg.frac_sat_ptc * cfg.sat_dn or (x.sat[i] & ~defect).any():
                continue
            n, ym = x.nfr[i], y[ok].mean()                        # frames averaged and mean signal
            if temporal and x.var is not None:                 # flicker: −Var_n(m_n)·⟨y²⟩/⟨y⟩² (EMVA Eq. 18)
                # frame-to-frame variance of the spatial mean and temporal variance of each pixel
                vm, vv = float(x.var_m[i]), x.var[i][ok]
                # V corrected for flicker; its error = spread/√N
                V.append(vv.mean() - vm * np.mean(y[ok] ** 2) / ym ** 2); e.append(vv.std() / np.sqrt(ok.sum()))
                # coefficients: read ×1, shot × (signal + dark current), no PRNU
                a0.append(1.0); a1.append(ym + Gm * x.t_s[i]); q2.append(0.0)
                cvt.append(np.sqrt(vm) / ym if ym > 0 else np.nan)  # temporal CV (LED flicker)
            else:
                # one frame: variance at out-of-band frequencies
                m, v, ev, y2 = _v_out_of_band(_fill_defects(y, defect, cfg), r_band, cfg.sectors_ptc)
                # coefficients: read × (1/n + h), shot × signal/n + dark-current shot noise in O, PRNU × ⟨y²⟩
                V.append(v); e.append(ev); a0.append(1 / n + h); a1.append((m + Gm * x.t_s[i]) / n + g_O); q2.append(y2)
            role.append(name)                                    # role of the point (for F1)
    if temporal:                                               # dark frames with temporal variance: μ = 0, only Ḡt
        for t in ts:
            if ds.darks_by_t[t][1] is not None:                          # dark frames per time
                vv = ds.darks_by_t[t][1][~defect]                        # temporal variance of the dark, outside defects
                # dark point: read + dark-current shot noise
                V.append(vv.mean()); e.append(vv.std() / np.sqrt(vv.size)); a0.append(1.0); a1.append(Gm * t)
                q2.append(0.0); role.append("darks")
    if not temporal and any(ds.darks_by_t[t][1] is not None for t in ts):   # several dark frames per t: direct temporal variance
        for t in ts:                                                 # V = (σ0² + σ_q²) + K·Ḡt  (one frame: a0 = 1)
            if ds.darks_by_t[t][1] is not None:
                vv = ds.darks_by_t[t][1][~defect]
                V.append(float(vv.mean())); e.append(float(vv.std() / np.sqrt(vv.size)))
                a0.append(1.0); a1.append(max(Gm, 0) * t); q2.append(0.0); role.append("darks (temporal)")
    if not temporal and len(ts) >= 2:                          # difference of two darks: V = (σ0²+σ_q²)(1/n_a + 1/n_b) + K·Ḡ(t_a/n_a + t_b/n_b)
        # out-of-band variance of the difference of two darks
        _, v, ev, _ = _v_out_of_band(_fill_defects(D[-1] - D[0], defect, cfg), r_band, cfg.sectors_ptc)
        V.append(v); e.append(ev); a0.append(1 / nd[-1] + 1 / nd[0]); a1.append(max(Gm, 0) * (ts[-1] / nd[-1] + ts[0] / nd[0]))
        q2.append(0.0); role.append("darks")
    a0, a1, V, e, q2 = map(np.asarray, (a0, a1, V, e, q2))        # to arrays
    Vq, usa = V - q * a0, np.ones(len(V), bool)                   # quantization is subtracted; all points start as used
    for _ in range(cfg.ptc_iterations):                       # iterative rejection of outliers (e.g. intense dark field)
        for degree in ((2, 1) if not temporal else (1,)):       # first with PRNU; if its coefficient comes out < 0, without it
            A = np.stack([a0, a1, q2][:degree + 1], 1) / e[:, None]  # system matrix weighted by 1/e
            p, *_ = np.linalg.lstsq(A[usa], (Vq / e)[usa], rcond=None)  # least squares with the used points
            if degree == 1 or p[2] >= 0:                           # without PRNU, or with a physically valid PRNU (≥ 0)
                break
        z = A @ p - Vq / e                                        # normalised residuals
        new_used = np.abs(z) < cfg.ptc_cutoff_z * _mad(z[usa], 0.0)   # new used points: |z| < cutoff·MAD
        if np.array_equal(new_used, usa):                            # nothing changed: the rejection has converged
            break
        usa = new_used                                               # new selection of points
    chi2r = float(np.sum(z[usa] ** 2) / max(usa.sum() - len(p), 1))  # χ²_red with the used points
    # uncertainties: diagonal of (AᵀA)⁻¹, inflated if χ²_red > 1
    u = np.sqrt(np.diag(np.linalg.inv(A[usa].T @ A[usa])) * max(chi2r, 1.0))
    if (~usa).sum():                                              # there were rejections
        notes.append(f"PTC: {(~usa).sum()} of {len(usa)} points rejected as outliers (|z| > {cfg.ptc_cutoff_z} MAD)")
    # --- per-LED brightness (bright-field flats; if there are none, the sample) ---
    ref = ds.flat if ds.flat is not None else ds                  # reference: the flat (or the sample if there is no flat)
    # median dark-subtracted signal of each frame [DN]
    y_ref = np.array([np.median((ref.img[i] - darks_by_t(ref.t_s[i]))[~defect]) for i in range(len(ref.t_s))])
    rate = y_ref / ref.t_s                                        # signal per second [DN/s]
    bf = rate > cfg.frac_bright_field * rate.max()                 # bright field: more than 20 % of the maximum
    pc, ct = cfg.p_cos_brightness, _cos_theta(ref.row[bf], ref.col[bf], cfg)  # fixed exponent and cos θ of those LEDs
    a0b = float(np.exp(np.mean(np.log(rate[bf]) - pc * np.log(ct))))  # a0 = geometric mean of rate/cos^p θ
    res = rate[bf] / (a0b * ct ** pc) - 1                         # relative residual of each LED with respect to the model
    cv = float(res.std(ddof=1)) if bf.sum() >= 2 else float("nan")  # spread between LEDs
    cv_exp = float(np.sqrt(np.mean(p[1] / ((~defect).sum() * rate[bf] * ref.t_s[bf]))))   # shot noise: 1/√(N_px·μ_e)
    # --- linearity (EMVA §6.9): μ_y vs a_k·t within 5-95 % of the usable range ---
    x_l = a0b * _cos_theta(ref.row, ref.col, cfg) ** pc * ref.t_s  # expected signal a_k·t [DN]
    rng_l = (cfg.sat_dn - float(np.median(O))) * np.asarray(cfg.lin_range)  # usable range: 5-95 % of the offset → saturation interval
    lin_sel = (y_ref > rng_l[0]) & (y_ref < rng_l[1]) & ~ref.sat.any((1, 2))  # points in range and not saturated
    lin = dict(x_dn=x_l, y_dn=y_ref, in_range=lin_sel, n_levels=int(len(np.unique(ref.t_s[lin_sel]))))  # data for F1 (d)
    if lin["n_levels"] >= cfg.lin_min_levels:
        p_slope, p_icpt = np.polyfit(x_l[lin_sel], y_ref[lin_sel], 1)            # line signal = slope·x + intercept
        dl = 100 * (y_ref[lin_sel] - (p_slope * x_l[lin_sel] + p_icpt)) / (p_slope * x_l[lin_sel] + p_icpt)  # relative deviation of each point [%]
        # LE = (max δ − min δ)/2
        lin.update(lin_slope=float(p_slope), lin_intercept_dn=float(p_icpt), LE_pct=float((dl.max() - dl.min()) / 2))
    else:
        notes.append(f"linearity not measurable: {lin['n_levels']} exposure time(s) within 5-95 % (< {cfg.lin_min_levels})")
    if ds.flat is None:                                           # no flat: warning
        notes.append("no flat: brightness a0 from the bright-field frames of the SAMPLE (biased by its transmission)")
    dust_mask, frel = None, None                                       # fixed mask and relative flat (if there is a flat)
    if ds.flat is not None and bf.any():                     # fixed dust in the image plane: in the flat WITHOUT sample
        # relative flat: each bright-field flat divided by its median, defects filled, averaged
        frel = np.mean([_fill_defects((ref.img[i] - darks_by_t(ref.t_s[i])) / max(y_ref[i], 1e-9), defect, cfg) for i in np.flatnonzero(bf)], 0)
        # detail: fine smoothing minus slow background (41 px median)
        dv = ndimage.gaussian_filter(frel, 1.5) - ndimage.median_filter(frel, 41)
        lab, nl = ndimage.label(np.abs(dv) > cfg.fixed_mask_threshold)     # spots deviating more than fixed_mask_threshold
        area = ndimage.sum(np.ones_like(dv), lab, range(1, nl + 1))  # area of each spot [px]
        # fixed mask: large spots, with holes filled and a margin around them
        dust_mask = ndimage.binary_dilation(ndimage.binary_fill_holes(np.isin(lab, np.flatnonzero(area >= cfg.fixed_mask_area_min_px) + 1)),
                                       iterations=cfg.fixed_mask_dilate_px)
        notes.append(f"fixed mask (dust on the optics, from the flat): {int(dust_mask.sum())} px ({100 * dust_mask.mean():.1f} %) excluded from the data")
    # Builds the Sensor (in the order of the dataclass fields)
    return Sensor(O.astype(np.float32), G.astype(np.float32), defect, h, float(p[1]), float(u[1]), float(p[0]), float(u[0]),
                  float(p[2]) if len(p) > 2 else 0.0, chi2r, "temporal (pairs)" if temporal else "out of band (Hann)",
                  dict(mu=a1, V=V, e=e, role=np.array(role), used_flag=usa, a0=a0), a0b, pc, cv, cv_exp, int(bf.sum()), notes, q,
                  float(np.nanmedian(cvt)) if cvt else float("nan"), lin, dust_mask, None if frel is None else frel.astype(np.float32),
                  int(nd.max()))

# %% [markdown]
# ## 4. Preprocessing and exposure fusion (HDR)
# **What it does.** `preprocess` converts each image into the normalised intensity that fpm-rs expects (one per LED) and
# builds the `Stack`. For each LED:
# 1. Subtracts the dark: y = c − D(t), with the defective pixels replaced by the 3×3 median.

# 2. Builds the mask of valid pixels: not saturated in any frame (with a 1 px margin), not defective and outside the
#    fixed dust mask.

# 3. If the LED has several exposures, fuses them (`fuse`, inverse-variance HDR; G10, S93):
#    r̂ = Σ w_i y_i/t_i / Σ w_i, with w_i = t_i²/Var(y_i). Var comes from the noise MODEL of §3 evaluated at r̂, iterating
#    (evaluating it at the datum y_i would bias r̂ downwards). Saturated frames have weight 0. The covariance introduced
#    by subtracting the same dark is neglected (minor effect).

# 4. Normalizes: I_k = y/(t_k·a_k), with a_k the LED brightness measured in §3. Thus |t|² ≈ 1 in the bright-field
#    background.

# 5. Stores the noise model Var(I_k) = c1_k·I + c0_k and the amplitude weight of each frame w_k = ⟨4I/Var(I)⟩ (Y15).

# **Why.**
# - Normalizing by t is equivalent to giving fpm-rs the time as a gain, and the counting statistics stay in c1 and c0.

# - Negative values are not clipped: I_k < 0 due to read noise is valid (fpm-rs uses √max(I − b, 0)). Clipping
#   beforehand rectifies the noise (+0.4σ in dark field, measured on the synthetic set).

# - Stray light (T14 Eqs. 4-5) is NOT handled here. In dark field almost the whole frame is a smooth pedestal (earlier
#   dataset: the 5th percentile is ≈ 85 % of the median) which, if not modelled, is reconstructed as ~8.5 µm stripes. It
#   is handled in §5, once it is known which LEDs are dark-field (`df_background`).
# %%
@dataclass
class Stack:
    """Normalized intensities ready for fpm-rs (§4): one image per LED, with mask and noise model."""
    I: np.ndarray              # (L,H,W) float32 normalised intensity (≈1 in the bright-field background)
    mask: np.ndarray        # (L,H,W) uint8 (1 = valid)
    row: np.ndarray                                              # (L,) LED row
    col: np.ndarray                                               # (L,) LED column
    t_s: np.ndarray            # (L,) effective time Σ n_i·t_i (frames × exposure, summed over exposures) [s]
    a_dn_s: np.ndarray         # (L,) model brightness a_k [DN/s]
    c1: np.ndarray             # (L,) noise model: Var(I) = c1·I + c0
    c0: np.ndarray             # (L,)
    weight: np.ndarray           # (L,) amplitude weight per frame (mean 1)
    background: np.ndarray          # (L,) subtracted background (dark field) [units of I]
    sensor: Sensor                                                # sensor used (for the report)
    dx_um: float                                                  # LR pixel at the object [µm]

def fuse(imgs, t_s, K, s0, n=None, h=0.0, sat=None, n_iterations=3):
    """Inverse-variance HDR: imgs (m,H,W) dark-subtracted [DN] at times t_s [s] → (r̂ [DN/s], Var(r̂), valid).
    Unbiased (weights evaluated at r̂, not at y_i); Poisson limit (σ0 → 0): r̂ = Σ y_i/Σ t_i."""
    # dark-subtracted images [DN] and times shaped (m,1,1) to operate per pixel
    y, t = np.asarray(imgs, np.float64), np.asarray(t_s, float)[:, None, None]
    nn = (np.ones(len(y)) if n is None else np.asarray(n, float))[:, None, None]  # frames averaged in each image
    ok = np.ones(y.shape, bool) if sat is None else ~np.asarray(sat)  # valid (non-saturated) pixels
    # inverse-variance weight evaluated at the rate r: t²/Var(y | r)
    w_of = lambda r: ok * t ** 2 / ((K * np.maximum(r, 0) * t + s0) / nn + h * s0)
    r = np.sum(ok * y * nn, 0) / np.maximum(np.sum(ok * t * nn, 0), 1e-30)  # starting point: Σ n·y / Σ n·t (Poisson limit)
    for _ in range(n_iterations):
        w = w_of(r)                                               # weights with the current rate
        r = np.sum(w * y / t, 0) / np.maximum(w.sum(0), 1e-30)    # new rate: weighted mean of y/t
    # returns the rate, its variance 1/Σw and whether the pixel had any valid frame
    return r.astype(np.float32), (1 / np.maximum(w_of(r).sum(0), 1e-30)).astype(np.float32), ok.any(0)

def preprocess(ds: Data, sensor: Sensor, cfg: Config) -> Stack:
    """Normalized stack ready for fpm-rs (one image per LED; see the §4 text cell)."""
    se, est = sensor, ndimage.generate_binary_structure(2, 1)     # cross-shaped structuring element to dilate by 1 px
    leds = sorted(set(zip(ds.row.tolist(), ds.col.tolist())))    # distinct LEDs (an LED with several exposures appears once)
    L, (H, W) = len(leds), ds.img.shape[1:]
    I, M = np.zeros((L, H, W), np.float32), np.zeros((L, H, W), np.uint8)  # intensities and masks per LED
    t_eff, c1, c0, a = (np.zeros(L) for _ in range(4))             # effective time, noise coefficients and brightness per LED
    s0 = se.s0_dn2 + se.var_q                                     # total read noise (read + quantization)
    for j, (f, c) in enumerate(leds):                             # each LED
        ii = np.flatnonzero((ds.row == f) & (ds.col == c))       # entries (exposures) of this LED
        # each exposure dark-subtracted and with defects filled [DN]
        ys = np.stack([_fill_defects(ds.img[i] - se.dark(ds.t_s[i]), se.defects, cfg) for i in ii])
        sat = np.stack([ndimage.binary_dilation(ds.sat[i], est) for i in ii])  # saturation dilated by 1 px
        if len(ii) > 1:                                           # several exposures → HDR fusion
            r, _, ok = fuse(ys, ds.t_s[ii], se.K_dn_e, s0, ds.nfr[ii], se.h_dark, sat, cfg.it_fusion)
        else:
            r, ok = ys[0] / ds.t_s[ii[0]], ~sat[0]                # a single one: rate = y/t
        a[j] = se.a0_dn_s * _cos_theta(f, c, cfg) ** se.p_cos     # LED brightness a_k = a0·cos^p θ [DN/s]
        n, t = ds.nfr[ii].astype(float), ds.t_s[ii]               # frames and times of each exposure
        t_eff[j] = np.sum(n * t)                                   # effective time Σ n·t
        c1[j] = se.K_dn_e / (a[j] * t_eff[j])                  # Poisson: Var(r) = K r/Σ n t
        c0[j] = 1 / (a[j] ** 2 * np.sum(t ** 2 / (s0 * (1 / n + se.h_dark))))  # read term: 1/(a²·Σ t²/(σ0²(1/n + h)))
        # normalised intensity I = rate/a_k; mask = valid, not defective and outside the fixed mask
        I[j], M[j] = r / a[j], ok & ~se.defects & (True if getattr(se, "fixed_mask", None) is None else ~se.fixed_mask)
    fl, cl = np.array(leds).T                                     # rows and columns of the LEDs
    # Stack with per-frame weights and no background subtracted (§5 subtracts it if df_background = 'subtract')
    return Stack(I, M, fl, cl, t_eff, a, c1, c0, _weights(I, M, c1, c0), np.zeros(L), sensor, cfg.dx_um)

def _weights(I, M, c1, c0):
    """Amplitude weight per frame w_k = 4⟨I⟩/Var(I) (Y15) with the median of the valid I, normalised to mean 1."""
    med = np.maximum([np.median(x[m > 0]) for x, m in zip(I, M)], 1e-12)  # median of the valid I in each frame
    w = 4 * med / (c1 * med + c0)                                 # amplitude weight 4I/Var(I) (Y15)
    return w / w.mean()                                           # normalised to mean 1

# %% [markdown]
# ## 5. Geometry and reconstruction (fpm-rs)

# **What it does.** `prepare_geometry` determines where each LED sits relative to the sample, and `reconstruct_dataset`
# uses fpm-rs to reconstruct the high-resolution complex field t(r).
# **Geometry (`prepare_geometry`).**
# (a) **Camera ↔ array orientation.** The 4 combinations of {transpose, flip x} are tried; a 180° rotation is equivalent
#     to conjugating the object and need not be tested. Orientations that the E18 calibration rejects (< 4 circles) are
#     discarded. The one with the lowest E18 rms wins if the others are more than `ratio_rms_orientation` times worse;
#     otherwise, the one with the lowest cost of a short reconstruction (`Fpie`) with its own geometry.

# (b) **E18 calibration** (`BrightfieldCircleInitializer`): locates in the spectrum the bright-field circle of each LED
#     and from these fits the array pose (translation tx, ty, height tz and rotation rz) and the NA. The LED pitch is
#     held fixed: pitch and height together only determine their ratio. Scale check: with dx = 1.28 µm one gets
#     NA ≈ 0.07 and h ≈ 98 mm (with 3.2 µm it would give 0.028 and 245 mm). **Limitation:** with 3-5 bright-field
#     circles the E18 cost is almost flat in h and rz, which stay close to their starting values. Hence the uncertainty
#     u(h) = 2 mm, measured by hand, is propagated to R and Δn in §8.

# (c) **Astigmatic pupil** (`calibrate_pupil`): the defocus (Δz_x, Δz_y, Δz_45) that minimises the cost of a short Fpie.

# (d) **Phase sign:** the central crop is reconstructed; particles (Δn > 0) must give phase > 0. If they give < 0, the
#     LEDs are mirrored (p → −p, equivalent to rz + π and to conjugating the object) and the calibration is redone.

# **Reconstruction (`reconstruct_dataset`).**
# (e) For each tile (by default a single one: the full field): `Fpie` (M17, object only) → `Epry` (O14: object, pupil
#     and a uniform background per dark-field frame) until the cost stops decreasing (`StopOnPlateau`) → optional
#     `GradientDescent` with truncated Poisson likelihood (B16). The per-frame weights of §4 are used only in that
#     last step.

# (f) Normalisation (`_normalize`): a degree-2 phase polynomial (tilt and curvature) is removed from the background and
#     |t| ≈ 1, phase ≈ 0 is imposed.

# (g) The sign is measured again on the full reconstruction (`sign_refocused`); if the particles give phase < 0, the
#     object is conjugated (and the pupil becomes P*(−k)).

# (h) **k-space coverage**: union of the discs |f − k_k| ≤ NA/λ of the LEDs used; NA_synth = λ√(area/π). §8 uses it as
#     the aperture of the sphere model.

# **Implementation details that matter.**
# - *Sign convention of fpm-rs 0.2.0b3* (`CenteredPositiveK`): k_ill = −k·p/|p|, opposite to the physical model
#   u = t·e^{+ik·r}. Hence fpm-rs reconstructs t* and, with the physical geometry, `mirror=True` results. The pose
#   (tx, ty, rz) is in the mirrored frame; the report also gives it in the physical frame (−tx, −ty, rz − π).

# - *Integer Fourier crops:* if k_ill/Δk is not an integer, fpm-rs interpolates the crop and, with a spectrum dominated
#   by the DC component, this modulates the bright field (down to 1 − 2f(1 − f)). `subpixel_offsets = 0` is enforced;
#   the error in k is ≤ Δk/2 ≈ 0.0012 NA.

# - *Transition LEDs* (NA < sinθ < `transition_na`·NA): excluded (see `Config.transition_na`).

# - *Tiling* (T14 §2.4, Z13): available but switched off. fpm-rs uses one plane wave per LED over the whole field; in
#   the measured data the spherical curvature k r²/2h does not appear in the phase background, and tiling left seams.

# %%
@_persistable
@dataclass
class Geometry:
    """Calibrated geometry (§5): NA, LED-array pose, image orientation, mirror, HR/LR factor and pupil
    aberration."""
    na: float                                                     # fitted objective NA
    t_m: tuple                 # pose translation (tx, ty, tz) [m] (fpm-rs frame)
    rz_rad: float                                                 # array rotation about the axis [rad] (fpm-rs frame)
    image_orientation: tuple         # (transpose, flip_x) applied to the images
    mirror: bool
    u: int                     # HR/LR oversampling (shared by all LED subsets)
    # diagnostics (E18 history, orientations tried, pupil, sign)
    diag: dict
    aberr_um: tuple = (0.0, 0.0, 0.0)   # astigmatic pupil defocus (Δz_x, Δz_y, Δz_45) [µm], fpm-rs frame

def _orient(a, o, inverse=False):
    """Camera → LED-frame transformation on the last two axes (or its inverse)."""
    tr, fx = o                                                    # tr = transpose, fx = flip x
    if not inverse:                                               # camera → array
        a = np.swapaxes(a, -1, -2) if tr else a                   # transpose first
        return np.flip(a, -1) if fx else a                        # then flip x (column axis)
    a = np.flip(a, -1) if fx else a                               # inverse: undo in the opposite order
    return np.swapaxes(a, -1, -2) if tr else a

def _optics(cfg, na):
    """fpm-rs `Optics` object: λ, objective NA, magnification and camera pixel (in metres)."""
    return fpm.Optics(cfg.lambda_um * 1e-6, na, cfg.magnification, cfg.pixel_cam_um * 1e-6)  # λ, NA, magnification and camera pixel, in metres

def _led_grid(cfg, row, col):
    """Smallest (row0, col0, n_rows, n_cols) containing the given LEDs and the on-axis LED."""
    # rows and columns including the on-axis LED
    f, c = np.r_[row, cfg.on_axis_led[0]].astype(int), np.r_[col, cfg.on_axis_led[1]].astype(int)
    return int(f.min()), int(c.min()), int(np.ptp(f)) + 1, int(np.ptp(c)) + 1  # corner, number of rows and of columns

def _illumination(cfg, geo_t, rz, row, col, center_m=(0.0, 0.0)):
    """Planar array with pose (tx, ty, tz) and rz (the mirror enters as rz + π); centre = tile centre."""
    f0, c0, nf, nc = cfg.led_grid or _led_grid(cfg, row, col)    # array grid (configured or automatic)
    # array pose: translation relative to the tile centre, and rotation rz
    pose = fpm.ArrayPose.from_translation_and_extrinsic_xyz_radians(
        (geo_t[0] - center_m[0], geo_t[1] - center_m[1], geo_t[2]), (0.0, 0.0, rz))
    # planar array: shape, pitch [m] and (col, row) index of the on-axis LED
    arr = fpm.PlanarLEDArray((nf, nc), cfg.led_pitch_mm * 1e-3, (cfg.on_axis_led[1] - c0, cfg.on_axis_led[0] - f0), pose)
    idx = [arr.source_index(int(f - f0), int(c - c0)) for f, c in zip(row, col)]  # source index of each measured LED
    # sequential illumination: one LED per frame, in stack order
    return fpm.Illumination(arr, acquisition=fpm.AcquisitionPlan.sequential(idx))

def _factor_hr(cfg, na, row, col, n_lr):
    """Smallest integer u (HR = u·LR) covering the synthetic aperture of ALL given LEDs (+ margin for integer crops)."""
    if cfg.factor_hr:                                             # forced by configuration
        return cfg.factor_hr
    ill = _illumination(cfg, (0.0, 0.0, -cfg.h_led_mm * 1e-3), 0.0, row, col)  # nominal illumination (no translation or rotation)
    # fpm-rs suggests the smallest HR shape that covers the synthetic aperture
    shape_hw = fpm.suggest_reconstruction_shape(_optics(cfg, na), ill, (n_lr, n_lr), "minimum")
    return int(np.ceil((max(shape_hw) + cfg.hr_margin_px) / n_lr))   # u = HR side / LR side, rounded up (with margin)

def _json(model, js=None):
    """Without `js`: the JSON of the `ImagePlaneModel` (documented exchange format, save_json/load_json) as a dict;
    with `js`: the model rebuilt from the dict (to edit crops or pupil)."""
    with tempfile.TemporaryDirectory() as d:                      # temporary folder for the file
        p = Path(d) / "m.json"
        if js is None:                                            # no js: export the model
            model.save_json(path=p)
            return json.loads(p.read_text())
        p.write_text(json.dumps(js))                              # with js: write the dict and load the model
        return fpm.ImagePlaneModel.load_json(path=p)

def _model(cfg, geo, row, col, n_lr, center_m=(0.0, 0.0), pupil=None):
    """fpm-rs model with INTEGER Fourier crops (subpixel_offsets = 0, see the §5 implementation details) and, optionally,
    the given pupil."""
    # compile the model (optics, illumination, LR and HR shape) and convert it to JSON so it can be edited
    js = _json(fpm.compile_model(_optics(cfg, geo.na), _illumination(cfg, geo.t_m, geo.rz_rad, row, col, center_m),
                                 (n_lr, n_lr), (geo.u * n_lr, geo.u * n_lr)))
    # integer Fourier crops (no sub-pixel interpolation)
    js["subpixel_offsets"] = [{"row": 0.0, "column": 0.0} for _ in js["subpixel_offsets"]]
    if pupil is None and any(geo.aberr_um):                   # calibrated pupil: compiled support × astigmatic phase
        f = np.fft.fftshift(np.fft.fftfreq(n_lr, cfg.dx_um))   # [cycles/µm], centred like model.pupil
        fy, fx = np.meshgrid(f, f, indexing="ij")                 # 2D frequencies
        ax, ay, a45 = geo.aberr_um                                # defocus in x, in y and at 45° [µm]
        # support of the compiled pupil (|P| > 0)
        support = np.hypot(*np.asarray(js["pupil"]["values"]["data"]).T).reshape(n_lr, n_lr) > 0
        # pupil = support·exp[−iπλ(Δz_x fx² + Δz_y fy² + 2Δz_45 fx fy)]
        pupil = support * np.exp(-1j * np.pi * cfg.lambda_um * (ax * fx ** 2 + ay * fy ** 2 + 2 * a45 * fx * fy))
    if pupil is not None:                                     # (H·W, 2) [Re, Im] row-major, centred like model.pupil
        # write the pupil into the JSON
        js["pupil"]["values"]["data"] = np.stack([pupil.real.ravel(), pupil.imag.ravel()], 1).tolist()
    return _json(None, js), geo.u                                 # edited model and the factor u

def _k_frames(cfg, geo, row, col):
    """k_ill per frame [cycles/µm] (fpm-rs frame, x = columns) and sinθ_k = λ|k_ill|."""
    # minimal model (8×8 px) only to read the k of each source
    js = _json(fpm.compile_model(_optics(cfg, geo.na), _illumination(cfg, geo.t_m, geo.rz_rad, row, col), (8, 8)))
    src = [m[0][0] for m in js["multiplexing_matrix"]] if js["multiplexing_matrix"] else range(len(row))   # None = identity
    k = np.array([[js["k_vectors"][i][c] for c in ("kx", "ky")] for i in src]) / (2e6 * np.pi)  # k [rad/m] → [cycles/µm]
    return k, cfg.lambda_um * np.hypot(*k.T)                      # and sinθ = λ|k|

def _k_object(cfg, geo, row, col, conjugated):
    """k_ill [cycles/µm] in the frame of the RETURNED object (inverse orientation: flip x, then transpose; conjugation)."""
    k, _ = _k_frames(cfg, geo, row, col)                        # k of each LED in the fpm-rs frame
    tr, fx = geo.image_orientation                                      # image orientation
    kx, ky = (-k[:, 0] if fx else k[:, 0]), k[:, 1]               # undo the x flip
    kx, ky = (ky, kx) if tr else (kx, ky)                         # and the transposition
    s = -1 if conjugated else 1                                    # conjugating the object reverses k
    return s * kx, s * ky

def _crop(stack, idx, o, r0, c0, n):
    """Oriented measurements/masks of a square crop (r0, c0, n) of the LED frame (contiguous, float64)."""
    I = _orient(stack.I[idx], o)[:, r0:r0 + n, c0:c0 + n]        # oriented and cropped measurements
    M = _orient(stack.mask[idx], o)[:, r0:r0 + n, c0:c0 + n]  # masks, likewise
    return np.ascontiguousarray(I, np.float64), np.ascontiguousarray(M)  # contiguous and float64 (required by fpm-rs)

def _tile_center_m(r0, c0, n, H, W, dx_um, f=1.0):
    """f × centre (x, y) of a crop relative to the field centre [m] (x = columns, y = rows, fpm-rs convention)."""
    # (x, y) of the crop centre relative to the field centre [m], × f
    return (f * (c0 + n / 2 - W / 2) * dx_um * 1e-6, f * (r0 + n / 2 - H / 2) * dx_um * 1e-6)

def _calibrate(stack, cfg, idx, o, mirror, rz0, u):
    """E18 (BrightfieldCircleInitializer) on the full field; fitted NA → recompile (each pass starts from the previous)."""
    H, W = stack.I.shape[1:]
    n = min(H, W)                                                 # central square crop
    I, _ = _crop(stack, idx, o, (H - n) // 2, (W - n) // 2, n)  # oriented measurements (E18 uses only the images)
    lo = -cfg.tz_bound_mm[1] * 1e-3            # fpm-rs: a single bound for (tx, ty, tz); the physical ones are checked at the end
    # Parameters fitted by E18: translation (x, y, z) and only the rotation about z, with their bounds and scales
    par = fpm.PlanarArrayCalibrationParameters(
        translation=(True, True, True), rotation=(False, False, True),
        translation_spec=fpm.CalibrationParameterSpec(lo, -lo, scale=cfg.calib_scale[0], finite_difference_step=cfg.calib_diff_step[0]),
        rotation_spec=fpm.CalibrationParameterSpec(rz0 - np.radians(cfg.rot_bound_deg), rz0 + np.radians(cfg.rot_bound_deg),
                                                   scale=cfg.calib_scale[1], finite_difference_step=cfg.calib_diff_step[1]))
    # bright-field circle initialiser with its search radii
    ini = fpm.BrightfieldCircleInitializer(par, options=fpm.BrightfieldCircleOptions(
        center_search_radius_na=cfg.search_center_na, pupil_radius_search_na=cfg.search_radius_na))
    # start: nominal NA, array centred at the nominal height, rotation rz0
    na, t, rz, hist = cfg.na_obj, (0.0, 0.0, -cfg.h_led_mm * 1e-3), rz0, []
    for _ in range(cfg.calibration_passes):                      # E18 passes (each starts from the previous one)
        ill, op = _illumination(cfg, t, rz, stack.row[idx], stack.col[idx]), _optics(cfg, na)  # illumination and optics of this pass
        r = ini.initialize(I, op, ill, fpm.compile_model(op, ill, (n, n), (u * n, u * n)))  # run E18 on the images
        p, d = r.initialized_parameters, r.diagnostics            # fitted parameters and diagnostics
        t, rz = p.translation_m, p.rotation_rad[2]                # new translation and rotation rz
        # store the pass: input and fitted NA, pose, accepted circles, rms and warnings
        hist.append(dict(na_in=na, na_fit=d.fitted_pupil_radius_na, t_mm=[x * 1e3 for x in t], rz_deg=np.degrees(rz),
                         n_accepted=d.accepted_observations, rms_na=d.final_residual_rms_na, warning_list=list(d.warnings)))
        na = d.fitted_pupil_radius_na                             # the fitted NA goes into the next pass
    obs = [x for x in r.observations if x.accepted and x.detected_na is not None]
    if cfg.calib_refit_circles and len(obs) >= 3:                 # 4 pose parameters need at least 3 circles (6 coordinates)
        k = idx[[x.frame_index for x in obs]]
        geo, rms, converged, _ = _fit_circle_pose(
            cfg, Geometry(float(na), tuple(t), float(rz), o, mirror, u, {}), stack.row[k], stack.col[k],
            np.array([np.asarray(x.detected_na, float) for x in obs]), np.maximum([x.confidence for x in obs], 1e-6), float(na))
        if converged:
            t, rz = geo.t_m, geo.rz_rad
            hist.append(dict(hist[-1], refit=True, t_mm=[x * 1e3 for x in t], rz_deg=np.degrees(rz), rms_na=rms))
    s = cfg.txy_bound_mm * 1e-3                                    # lateral bound [m]
    # pose outside the physical bounds → warning
    if not (abs(t[0]) <= s and abs(t[1]) <= s and cfg.tz_bound_mm[0] <= -t[2] * 1e3 <= cfg.tz_bound_mm[1]):
        hist.append(dict(warning="fitted geometry outside physical bounds"))
    # calibrated geometry (the pupil is calibrated separately)
    return Geometry(float(na), tuple(t), float(rz), o, mirror, u, dict(calibration=hist))

def calibrate_pupil(stack, cfg, idx, geo):
    """Astigmatic pupil defocus (Δz_x, Δz_y, Δz_45) [µm] that minimises the objective of a short `Fpie` on the
    highest-overlap LEDs (sinθ < pup_sin_max_na·NA) in the central crop. Why: in the measured data the bright-field images
    of the ±x and ±y LEDs of the same sphere are NOT copies rotated by 90° (parallax ≈ 4.5 px in x and 1.7 px in y): the
    pupil is astigmatic (~2 rad at the edge) and the fpm-rs EPRY does not recover it (with the spectrum dominated by the
    DC it only corrects the pupil at the DC pixels of each LED). Coarse sweep + Nelder-Mead (scipy). Returns (aberr, diag)."""
    H, W = stack.I.shape[1:]
    n = min(cfg.pup_side_px, H, W)                                # crop side
    # only LEDs with sinθ < pup_sin_max_na·NA
    s_na = _k_frames(cfg, geo, stack.row[idx], stack.col[idx])[1] / geo.na
    sel = idx[(s_na < cfg.pup_sin_max_na) & ~(cfg.pup_skip_transition & (s_na > 1) & (s_na < cfg.transition_na))]
    I, M = _crop(stack, sel, geo.image_orientation, (H - n) // 2, (W - n) // 2, n)  # measurements and masks of the central crop
    def cost_fn(a):
        """Objective of a short Fpie with aberration a = (Δz_x, Δz_y, Δz_45) (pupil calibration)."""
        # model with this aberration
        m, _ = _model(cfg, replace(geo, aberr_um=tuple(float(x) for x in a)), stack.row[sel], stack.col[sel], n)
        # final cost of a short Fpie
        return fpm.Fpie(iterations=cfg.pup_it).run(fpm.ReconstructionProblem(I, m, masks=M)).final_objective
    # coarse sweep in (Δz_x, Δz_y) with Δz_45 = 0
    coarse = {(ax, ay): cost_fn((ax, ay, 0.0)) for ax in cfg.pup_grid_um for ay in cfg.pup_grid_um}
    a0 = min(coarse, key=coarse.get)                              # best point of the sweep
    step = float(np.diff(cfg.pup_grid_um).mean()) / 2           # half the grid step: size of the initial simplex
    # Nelder-Mead refinement of (Δz_x, Δz_y, Δz_45) from the best point of the sweep
    r = optimize.minimize(cost_fn, [*a0, 0.0], method="Nelder-Mead", options=dict(
        xatol=cfg.pup_tol_um, fatol=1e-3 * coarse[a0], maxfev=cfg.pup_max_eval,
        initial_simplex=np.array([[*a0, 0.0]] + [np.r_[a0, 0.0] + step * e for e in np.eye(3)])))
    a = tuple(float(x) for x in r.x) if r.fun < coarse[a0] else (*a0, 0.0)  # keep the refinement only if it improved
    # return the aberration and the diagnostics: cost with flat and calibrated pupil, LEDs used and evaluations
    return a, dict(cost_flat=coarse[(0.0, 0.0)] if (0.0, 0.0) in coarse else cost_fn((0.0, 0.0, 0.0)), cost_calibrated=float(min(r.fun, coarse[a0])),
                   n_leds=int(len(sel)), evaluations=len(coarse) + int(r.nfev))

def check_sign(obj, u, bf_lr, cfg):
    """Phase sign at the particles: (fraction with Δφ > 0, median Δφ [rad], n). Particles are located in the RAW on-axis
    bright-field image (LR): dark discs (the refracted light leaves the NA), independent of the sign of the
    reconstruction. Δφ = median phase in the disc − median in the ring [2R, 3R] (R = 2σ_particle)."""
    sp = cfg.sigma_particle_um / cfg.dx_um                            # [LR px]
    # bright field smoothed at the particle scale minus the slow background
    z = ndimage.gaussian_filter(bf_lr, sp) - ndimage.gaussian_filter(bf_lr, cfg.phase_background_sigma_um / cfg.dx_um)
    z = z / _mad(z)                                               # in units of robust σ
    # deep local minima = dark particle discs
    mn = (z == ndimage.minimum_filter(z, size=int(cfg.sign_window_sigmas * sp) | 1)) & (z < -cfg.z_particle_sign)
    yy, xx = np.nonzero(mn)                                       # positions (LR)
    order = np.argsort(z[yy, xx])[:cfg.n_sign_extremes]          # the n deepest
    ph, R = np.angle(obj), max(1, int(round(cfg.sign_radius_sigmas * sp * u)))  # reconstructed phase and disc radius [HR px]
    a1, a2 = cfg.sign_ring_radii                              # reference ring [2R, 3R]
    dy, dx = np.mgrid[-a2 * R:a2 * R + 1, -a2 * R:a2 * R + 1]     # patch grid around each particle
    rr, d = np.hypot(dy, dx), []                                  # distance to the centre; Δφ of each particle
    for y, x in zip(yy[order] * u + u // 2, xx[order] * u + u // 2):  # centres mapped to the HR grid
        if a2 * R <= y < ph.shape[0] - a2 * R and a2 * R <= x < ph.shape[1] - a2 * R:  # full patch inside the image
            p = ph[y - a2 * R:y + a2 * R + 1, x - a2 * R:x + a2 * R + 1]  # phase patch
            # Δφ = median disc phase relative to the median ring phase (wrapped to ±π)
            d.append(np.median(np.angle(np.exp(1j * (p[rr <= R] - np.median(p[(rr >= a1 * R) & (rr <= a2 * R)]))))))
    d = np.array(d)
    # positive fraction, median and count (NaN if there were no particles)
    return (float((d > 0).mean()), float(np.median(d)), len(d)) if len(d) else (float("nan"), float("nan"), 0)

def sign_refocused(obj, dx_um, cfg, bf_lr=None, u=None, exclude=None):
    """Phase sign of the particles (fraction with Δφ > 0, median Δφ [rad], n) measured on the reconstruction ITSELF:
    each candidate is refocused (§7, `refocus`) and Δφ = arg⟨t⟩_disc − arg⟨t⟩_ring [2R, 3R] is measured; the MAJORITY of
    the candidates with a clear phase (|Δφ| > sign_min_rad) decides, without weights. Why: (i) the `check_sign` method
    (dark discs in the raw bright field) only works with IN-FOCUS particles (synthetic data with σ_z = 12 µm: random sign
    → 0 accepted); (ii) weighting by intensity lets a few strong objects decide (clusters, edge of the no-data zone): in
    one measured field 39 weighted candidates gave +2.0 rad while 226 isolated discs had −1 to −1.5 rad. Candidates in
    `exclude` (no-data zone) do not vote. Conjugation changes neither |t/b̂ − 1| nor the focal plane, so the test is valid
    before and after conjugating. With < 3 votes it falls back to `check_sign`."""
    try:
        det = detect(obj, dx_um, cfg, exclude=exclude)          # candidates from the v1 detector
    except Exception as e:                                        # same behaviour as before, but no longer silent
        print(f"  ⚠ phase-sign vote: candidate detection failed ({e!r}); falling back to `check_sign`", flush=True)
        det = dict(y_um=np.zeros(0))                              # if detection fails, no candidates
    d = []                                                        # Δφ of each candidate
    if len(det["y_um"]) >= 3:                                     # at least 3 are needed
        H, W = obj.shape
        for k in np.argsort(-det["z_peak"])[:cfg.sign_max_candidates]:  # most significant first
            y, x, R = det["y_um"][k] / dx_um, det["x_um"][k] / dx_um, max(det["D_eq_um"][k] / 2, 1.0)  # centre [px] and radius [µm]
            # centre inside an extended object or the no-data zone
            if det["artifact_mask"][int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))]:
                continue                                         # inside an extended object or the no-data zone
            dz = refocus(obj, y, x, R, dx_um, cfg) if cfg.cls_focus else 0.0  # focal plane of the candidate
            ne = 2 * int(np.ceil(3 * R / dx_um)) + 3              # patch side: covers up to 3R
            p, i0, j0, complete = _focused_patch(obj, y, x, ne, dz, dx_um, cfg)  # refocused patch
            if not complete:                                      # patch cut by the border: skipped
                continue
            rr = np.hypot(*(np.indices(p.shape) - np.array([y - i0, x - j0])[:, None, None])) * dx_um  # distance to the centre [µm]
            disk, ring_mask = rr <= 0.6 * R, (rr >= 2 * R) & (rr <= 3 * R)  # central disc (0.6R) and ring [2R, 3R]
            if disk.sum() and ring_mask.sum():
                d.append(np.angle(np.mean(p[disk]) / np.mean(p[ring_mask])))  # Δφ = arg(⟨t⟩_disc/⟨t⟩_ring)
    d = np.array(d)
    d = d[np.abs(d) > cfg.sign_min_rad]                          # only those with a clear phase vote
    if len(d) >= 3:                                               # with ≥ 3 votes the majority decides
        return float((d > 0).mean()), float(np.median(d)), len(d)
    if bf_lr is None:                                             # without a bright-field image there is no fallback
        return float("nan"), float("nan"), 0
    return check_sign(obj, u, bf_lr, cfg)                     # with < 3 votes: raw bright-field method

def _on_axis_index(stack, cfg):
    """Stack index of the LED closest to the optical axis."""
    return int(np.argmin(np.hypot(stack.row - cfg.on_axis_led[0], stack.col - cfg.on_axis_led[1])))

def prepare_geometry(stack: Stack, cfg: Config, idx=None) -> Geometry:
    """Orientation (successful E18 + lowest rms or lowest short-Fpie cost), E18 calibration + NA, and phase sign (mirror)."""
    idx = np.arange(len(stack.row)) if idx is None else np.asarray(idx)  # by default, all LEDs
    H, W = stack.I.shape[1:]
    n = min(cfg.test_side_px, H, W)                             # side of the test crop
    # factor u with the nominal NA × margin
    u = _factor_hr(cfg, cfg.na_obj * cfg.hr_na_margin, stack.row, stack.col, cfg.tile_px or min(H, W))
    # initial mirror branch; candidate geometries; rms of each orientation
    mirror_flag, cands, rms = bool(cfg.mirror), {}, {}
    # the 4 orientations (or the configured one)
    for o in [cfg.image_orientation] if cfg.image_orientation else [(False, False), (False, True), (True, False), (True, True)]:
        try:
            cands[o] = _calibrate(stack, cfg, idx, o, mirror_flag, np.pi * mirror_flag, u)  # E18 calibration with this orientation
            rms[str(o)] = cands[o].diag["calibration"][-1]["rms_na"]  # final rms of the circles [NA]
        except Exception as e:                                 # fpm-rs: < 4 circles accepted in this orientation
            rms[str(o)] = repr(e)                                 # store the reason for the failure
    if not cands:
        raise RuntimeError(f"E18 calibration failed in all orientations: {rms}")
    r0, c0 = (H - n) // 2, (W - n) // 2                           # corner of the test crop
    def cost_fpie(o, g):
        """Objective of a short Fpie with geometry g and orientation o, with the pupil calibrated IN that orientation and
        without the transition LEDs. The bright-field LEDs lie on the array axes and their spectra are symmetric (±k), so
        E18 cannot see a reflection; with a flat pupil the short Fpie cannot either (med1: 5.90e-5 against 5.91e-5)."""
        g.aberr_um, g.diag["pupil"] = (calibrate_pupil(stack, cfg, idx, g) if cfg.pupil_aberr_um is None
                                       else (tuple(cfg.pupil_aberr_um), {}))
        s_na = _k_frames(cfg, g, stack.row[idx], stack.col[idx])[1] / g.na
        sel = idx[~((s_na > 1) & (s_na < cfg.transition_na))]
        I, M = _crop(stack, sel, o, r0, c0, n)                  # measurements and masks with orientation o
        m, _ = _model(cfg, g, stack.row[sel], stack.col[sel], n)  # model with its geometry and its pupil
        # final cost of a short Fpie
        return fpm.Fpie(iterations=cfg.test_it).run(fpm.ReconstructionProblem(I, m, masks=M)).final_objective
    r_ok = sorted(cands, key=lambda k: cands[k].diag["calibration"][-1]["rms_na"])  # orientations from lowest to highest rms
    # only one, or is the second > ratio times worse?
    bright = len(r_ok) == 1 or rms[str(r_ok[1])] > cfg.ratio_rms_orientation * rms[str(r_ok[0])]
    cost_fn = {} if bright else {o: cost_fpie(o, g) for o, g in cands.items()}  # if not clear-cut, break the tie with a short Fpie
    o = r_ok[0] if bright else min(cost_fn, key=cost_fn.get)           # chosen orientation
    # its geometry and the diagnostics
    geo, diag = cands[o], dict(rms_na_orientation=rms, orientation_cost={str(k): v for k, v in cost_fn.items()})
    if "pupil" in geo.diag:                                   # already calibrated to break the orientation tie
        diag["pupil"] = geo.diag["pupil"]
    elif cfg.pupil_aberr_um is None:                          # pupil: astigmatic defocus fitted to the data
        geo.aberr_um, diag["pupil"] = calibrate_pupil(stack, cfg, idx, geo)  # calibrated pupil and its diagnostics
    else:
        geo.aberr_um = tuple(cfg.pupil_aberr_um)                 # pupil fixed by configuration
    if cfg.mirror is None:            # phase sign in the central crop with the full chain (a short Fpie is not enough)
        I, M = _crop(stack, idx, o, r0, c0, n)                  # central crop
        m, _ = _model(cfg, geo, stack.row[idx], stack.col[idx], n)  # model with the calibrated pupil
        ob = _reconstruct_tile(I, M, stack.weight[idx], m, cfg, "sign")["obj"]  # full reconstruction chain (Fpie → EPRY)
        sd = ~_orient(stack.mask[idx], o)[:, r0:r0 + n, c0:c0 + n].any(0)  # pixels with no data in any LED
        # particle sign on the normalised reconstruction (fallback: dark discs in the raw on-axis bright field)
        f_pos, dphi, npart = sign_refocused(_normalize(ob, 0, cfg), cfg.dx_um / u, cfg,
                                              _orient(stack.I[_on_axis_index(stack, cfg)], o)[r0:r0 + n, c0:c0 + n], u,
                                              np.kron(sd, np.ones((u, u), bool)) if sd.shape[0] * u == ob.shape[0] else None)
        diag["initial_sign"] = dict(frac_positive=f_pos, dphi_median_rad=dphi, n=npart)  # store the result
        if dphi < 0:                                              # negative particle phase →
            ab = tuple(-x for x in geo.aberr_um)                # mirror ≡ conjugate: P → P*(−q), the even phase changes sign
            geo = _calibrate(stack, cfg, idx, o, True, geo.rz_rad + np.pi, u)  # recalibrate with mirrored LEDs (rz + π)
            geo.aberr_um, diag["mirror_applied"] = ab, True      # mirrored pupil and mirror flag
    geo.diag.update(diag)                                         # add the diagnostics to the geometry
    return geo

def _ramp(n, overlap, left_edge, right_edge):
    """1D weight: cosine ramp of length `overlap` on the edges that touch another tile."""
    # weight 1 and a cosine ramp of length `overlap`
    w, r = np.ones(n), 0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap) + 0.5) / overlap)
    if left_edge:                                                       # edge touching another tile on the left
        w[:overlap] = r
    if right_edge:                                                       # likewise on the right
        w[-overlap:] = r[::-1]
    return w

def _tiles(H, W, T, overlap):
    """Start positions of square tiles of side T covering (H, W) with overlap ≥ `overlap` (uniformly distributed)."""
    if T is None or T >= min(H, W):                               # no tiling: a single centred square crop
        n = min(H, W)
        return [((H - n) // 2, (W - n) // 2)], n
    # equally spaced starts covering L with overlap ≥ `overlap`
    ini = lambda L: np.round(np.linspace(0, L - T, int(np.ceil((L - overlap) / (T - overlap))))).astype(int)
    return [(r, c) for r in ini(H) for c in ini(W)], T            # all (row, column) combinations

def _normalize(o, border, cfg):
    """|t| ≈ 1 and phase ≈ 0 in the background, removing a degree-2 phase polynomial (ignores `border` HR px). Ramp and
    tilt (object/pupil gauge of EPRY) and an illumination curvature remain as phase of degree ≤ 2 (measured data:
    R ≈ 2 m (x), 15 m (y) ≫ h ≈ 97 mm: the spherical curvature k r²/2h does NOT appear). Fit on the GRADIENTS of the
    smoothed phasor (no unwrapping): ∂xφ = a + 2c x + d y, ∂yφ = b + d x + 2e y, with robust rejection of particles; then
    ÷ the complex constant of the background."""
    step = cfg.norm_step_px                                       # subsampling step
    s = (slice(border, -border),) * 2 if border else (slice(None),) * 2  # ignore a border
    oc = o[s] / np.maximum(np.abs(o[s]), 1e-12)                # phasor; smoothing ≫ period of the coverage stripes
    # smoothed phasor, subsampled every `step` px
    oc = (ndimage.gaussian_filter(oc.real, 2 * step) + 1j * ndimage.gaussian_filter(oc.imag, 2 * step))[::step, ::step]
    gx = np.angle(oc[:-1, 1:] * np.conj(oc[:-1, :-1])).ravel() / step  # phase gradient in x: arg(o_{j+1}·o_j*)/step
    gy = np.angle(oc[1:, :-1] * np.conj(oc[:-1, :-1])).ravel() / step  # likewise in y
    # positions (y, x) of each gradient [px]
    yy, xx = [v.ravel() * step + border for v in np.indices((oc.shape[0] - 1, oc.shape[1] - 1))]
    z, u1 = np.zeros_like(xx, float), np.ones_like(xx, float)     # columns of zeros and ones for the system
    # model: ∂xφ = a + 2c x + d y; ∂yφ = b + d x + 2e y
    A = np.block([[np.stack([u1, z, 2 * xx, yy, z], 1)], [np.stack([z, u1, z, xx, 2 * yy], 1)]])
    g, ok = np.concatenate([gx, gy]), np.ones(2 * len(xx), bool)  # stacked gradients and mask of those used
    for _ in range(cfg.it_norm):                                  # robust fit
        p = np.linalg.lstsq(A[ok], g[ok], rcond=None)[0]          # least squares on those used
        r = g - A @ p                                             # residuals
        ok = np.abs(r) < cfg.norm_cutoff_mad * _mad(r[ok], 0.0)    # reject particles: residual > cutoff·MAD
    Y, X = np.indices(o.shape)                                    # coordinates of each pixel
    # remove the phase φ = a x + b y + c x² + d x y + e y²
    o = o * np.exp(-1j * (p[0] * X + p[1] * Y + p[2] * X ** 2 + p[3] * X * Y + p[4] * Y ** 2))
    oc = o[s]                                                     # background without the border
    # ÷ median |t| and mean background phase → |t| ≈ 1, phase ≈ 0
    return o / (np.median(np.abs(oc)) * np.exp(1j * np.angle(np.mean(oc / np.maximum(np.abs(oc), 1e-12)))))

def _last(d):
    """Last checkpoint saved by fpm-rs in folder d (the largest name = the latest in time)."""
    return fpm.ReconstructionCheckpoint.load(max(Path(d).iterdir()))

def _reconstruct_tile(I, M, w, model, cfg, name):
    """Fpie → Epry (pupil, background, gains) until plateau → [Poisson GD], continuing from checkpoints (iterations = total)."""
    prob, trunc = fpm.ReconstructionProblem(I, model, masks=M, name=name), None  # fpm-rs problem with the masks
    with tempfile.TemporaryDirectory() as d:                      # temporary folder for the checkpoints
        # 1) Fpie (object only); saves a checkpoint at the end
        r = fpm.Fpie(iterations=cfg.it_fpie).run(prob, callbacks=[fpm.CheckpointEvery(cfg.it_fpie, Path(d))])
        # optional early stop when the cost stops decreasing
        callbacks = [fpm.StopOnPlateau(cfg.patience_it, minimum_improvement=cfg.epry_min_rel_improvement * r.final_objective)] if cfg.patience_it else []
        if cfg.use_gd:
            callbacks.append(fpm.CheckpointEvery(1, Path(d)))
        # 2) EPRY from the Fpie checkpoint: object, dark-field background and, optionally, pupil (step α) and per-frame gains
        r = fpm.Epry(iterations=cfg.it_fpie + cfg.it_epry, pupil_step=cfg.epry_pupil_step, recover_pupil=cfg.epry_recover_pupil,
                     recover_frame_gains=cfg.recover_gains, gain_bounds=cfg.frame_gain_bounds,
                     recover_background=cfg.df_background == "epry").run(prob, resume_from=_last(d), callbacks=callbacks)
        # recovered gains (1 if not estimated)
        g = r.recovered_frame_gains if r.recovered_frame_gains is not None else np.ones(len(I))
        b, it_epry = r.recovered_background, r.runtime.completed_iterations  # EPRY background and total iterations completed
        if b is not None:                                      # fpm-rs returns it flattened (L·H·W), uniform per frame
            b = np.asarray(b).reshape(len(I), -1).mean(1)         # one background per frame
        if cfg.use_gd:                                        # B16: truncated Poisson, batch = all frames
            Ig = (I - (0 if b is None else b[:, None, None])) / g[:, None, None]  # intensity corrected for background and gain
            # new problem with per-frame weights
            prob = fpm.ReconstructionProblem(np.ascontiguousarray(np.maximum(Ig, 0)), model, masks=M, frame_weights=list(w))
            # 3) gradient descent with truncated Poisson likelihood (B16), full batch, from the last checkpoint
            r = fpm.GradientDescent(iterations=it_epry + cfg.it_gd, object_step=cfg.gd_step, batch_size=len(I),
                                    loss_type="poisson_nll", recover_pupil=True,
                                    poisson_truncation_threshold=cfg.gd_truncation).run(prob, resume_from=_last(d))
            trunc = {m: v for _, _, m, v in r.algorithm_metrics if "trunc" in m}    # fraction truncated by B16 (diagnostic)
    # object, pupil, gains, backgrounds, cost trace, iterations and whether EPRY stopped on a plateau
    return dict(obj=r.object, pupil=r.recovered_pupil, frame_gains=g, backgrounds=b, cost_trace=r.trace, it=r.runtime.completed_iterations,
                it_epry=it_epry, plateau=it_epry < cfg.it_fpie + cfg.it_epry, truncated=trunc)

def _df_background(stack, geo, cfg):
    """Dark field from geometry (sinθ_k > fitted NA); with 'subtract', b_k = percentile of the smoothed frame (T14 Eqs. 4-5)."""
    _, sin_k = _k_frames(cfg, geo, stack.row, stack.col)          # sinθ of each LED with the calibrated geometry
    df = sin_k > geo.na                                           # dark-field LEDs
    if cfg.df_background != "subtract":                                  # with 'epry' nothing is subtracted here
        return stack, df, sin_k
    I, c0, b = stack.I.copy(), stack.c0.copy(), np.zeros(len(stack.I))  # copies to modify
    for j in np.flatnonzero(df):                                  # each dark-field LED
        # background = percentile of the smoothed frame
        b[j] = np.percentile(ndimage.gaussian_filter(I[j], cfg.background_sigma_um / cfg.dx_um), cfg.background_percentile)
        I[j] -= b[j]                                              # subtracted
        c0[j] += stack.c1[j] * b[j]                                # its variance moves to the constant noise term
    # corrected stack with recomputed weights
    return replace(stack, I=I, c0=c0, background=b, weight=_weights(I, stack.mask, stack.c1, c0)), df, sin_k

def coverage_k(cfg, geo, row, col, shape_hw, dx_hr_um, conjugated=False):
    """Mask (shape) on the np.fft.fftfreq(·, dx_hr) grid of the RETURNED object: ∪_k {|f − k_k| ≤ NA/λ}; NA_synth = λ√(area/π)."""
    kx, ky = _k_object(cfg, geo, row, col, conjugated)            # centre (kx, ky) of each LED's pupil [cycles/µm]
    # frequency grid of the object
    f_y, f_x = np.fft.fftfreq(shape_hw[0], dx_hr_um), np.fft.fftfreq(shape_hw[1], dx_hr_um)
    r = geo.na / cfg.lambda_um                                    # radius NA/λ of each disc [cycles/µm]
    m = np.zeros(shape_hw, bool)                                     # empty mask
    for a, b in zip(kx, ky):                                      # each LED
        iy, ix = (np.flatnonzero(np.abs(f - c0) <= r * (1 + 1e-6)) for f, c0 in ((f_y, b), (f_x, a)))  # rows and columns the disc can reach
        m[np.ix_(iy, ix)] |= (f_x[ix][None] - a) ** 2 + (f_y[iy][:, None] - b) ** 2 <= r ** 2  # disc centred at k_LED
    return m, float(cfg.lambda_um * np.sqrt(m.sum() / (shape_hw[0] * shape_hw[1] * dx_hr_um ** 2) / np.pi))  # NA_synth = λ√(area/π)

def _tile_weight(t, T, H, W, overlap_px, u=1):
    """Blending weight of tile `t` (side T [px], field H×W): cosine ramps on the edges that touch another tile; `u` = HR/LR."""
    return np.outer(*[_ramp(T * u, overlap_px * u, a > 0, a + T < L) for a, L in ((t["r0"], H), (t["c0"], W))])

def reconstruct_dataset(stack: Stack, cfg: Config, leds=None, geo: Geometry | None = None, solver=None) -> dict:
    """Full FPM reconstruction (tiled if `tile_px`) of `stack` with the LEDs `leds` (stack indices). `solver` replaces
    `_reconstruct_tile` (same arguments and result), e.g. to look at one reconstruction after different numbers of iterations.
    Output: dict(obj = HR complex field in CAMERA coordinates, normalised; dx_hr_um; pupil (central tile) and pupils;
    frame_gains; backgrounds; dark_field and sin_theta per LED; coverage_k and na_synth; geometry (fpm-rs and physical
    frame); history; it_epry/plateau; sign; time_s; and whatever §6 needs)."""
    t_ini = time.time()                                           # to measure the total time
    idx = np.arange(len(stack.row)) if leds is None else np.asarray(leds)  # LEDs to use
    geo = geo or prepare_geometry(stack, cfg, idx)               # given geometry, or calibrated now
    stack, df, sin_k = _df_background(stack, geo, cfg)                   # dark-field background, dark-field mask and sinθ
    trans = idx[(sin_k[idx] > geo.na) & (sin_k[idx] < cfg.transition_na * geo.na)]   # BF/DF boundary: excluded (see Config)
    idx = np.setdiff1d(idx, trans)                                # transition LEDs removed
    H, W = _orient(stack.I[:1], geo.image_orientation).shape[1:]       # image size in the array frame
    tile_starts, T = _tiles(H, W, cfg.tile_px, cfg.overlap_px)     # tile starts and their side
    def process_one(rc):
        """Reconstruct one tile (corner rc) and return its object and χ²."""
        r0, c0 = rc                                               # tile corner
        I, M = _crop(stack, idx, geo.image_orientation, r0, c0, T)    # tile measurements
        # model with the pose shifted to the tile centre
        m, u = _model(cfg, geo, stack.row[idx], stack.col[idx], T, _tile_center_m(r0, c0, T, H, W, stack.dx_um, cfg.tile_shift))
        # tile reconstruction
        return dict((solver or _reconstruct_tile)(I, M, stack.weight[idx], m, cfg, f"tile_{r0}_{c0}"), r0=r0, c0=c0, u=u)
    with ThreadPoolExecutor(cfg.tile_threads) as ex:             # tiles in parallel
        tile_res = list(ex.map(process_one, tile_starts))
    u = tile_res[0]["u"]                                               # HR/LR factor
    acc, wsum = np.zeros((H * u, W * u), complex), np.zeros((H * u, W * u))  # accumulators for the object and the weights
    sl = lambda t: np.s_[t["r0"] * u:(t["r0"] + T) * u, t["c0"] * u:(t["c0"] + T) * u]  # HR region occupied by a tile
    for t in tile_res:                                                 # each tile
        # normalise the tile (ignoring the overlap)
        t["obj_norm"] = o = _normalize(t["obj"], int(u * cfg.overlap_px * cfg.frac_edge_norm) if len(tile_res) > 1 else 0, cfg)
        # weight with ramps on the edges that touch another tile
        w = _tile_weight(t, T, H, W, cfg.overlap_px, u)
        acc[sl(t)] += w * o                                       # weighted sum
        wsum[sl(t)] += w
    # weighted average of the tiles, normalised again
    obj = _normalize(np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), 1.0), 0, cfg)
    tile_rms = [float(np.sqrt(np.mean(np.abs(t["obj_norm"] - obj[sl(t)]) ** 2))) for t in tile_res]   # tiling consistency
    obj = _orient(obj, geo.image_orientation, inverse=True)           # back to the camera frame
    no_data = ~stack.mask.any(0)                           # pixels with no data in ANY LED (fixed mask + defects)
    # sign on the full reconstruction (excluding the dilated no-data zone)
    sign = sign_refocused(obj, stack.dx_um / u, cfg, stack.I[_on_axis_index(stack, cfg)], u,
                             ndimage.binary_dilation(np.kron(no_data, np.ones((u, u), bool)), iterations=2 * u)
                             if no_data.shape[0] * u == obj.shape[0] and no_data.shape[1] * u == obj.shape[1] else None)
    # If the sign branch is not declared (cfg.mirror is None) and the particle phase comes out < 0, conjugate the object. With
    # a declared branch nothing is flipped: a field where debris of lower index outnumbers the particles would vote wrongly.
    conjugated = cfg.mirror is None and bool(sign[1] < 0)
    pk = lambda P: np.conj(np.roll(np.flip(P, (-2, -1)), [1 - P.shape[-2] % 2, 1 - P.shape[-1] % 2], (-2, -1)))  # P*(−k)
    if conjugated:
        obj, sign = np.conj(obj), (1 - sign[0], -sign[1], sign[2])  # conjugate and flip the measured sign
    pupils = [pk(t["pupil"]) if conjugated else t["pupil"] for t in tile_res]  # pupils in the same frame as the object
    # tile closest to the field centre
    central = min(range(len(tile_res)), key=lambda i: (tile_res[i]["r0"] + T / 2 - H / 2) ** 2 + (tile_res[i]["c0"] + T / 2 - W / 2) ** 2)
    G = np.array([t["frame_gains"] for t in tile_res])                   # gains of each tile
    B = np.array([t["backgrounds"] for t in tile_res]) if tile_res[0]["backgrounds"] is not None else None  # backgrounds of each tile (if EPRY estimated them)
    # k-space coverage and synthetic NA
    cob, na_s = coverage_k(cfg, geo, stack.row[idx], stack.col[idx], obj.shape, stack.dx_um / u, conjugated)
    tx, ty, tz = (x * 1e3 for x in geo.t_m)                       # translation [mm] in the fpm-rs frame
    # Pose in the frame of the images, for image_orientation (False, False). Checked with simulated bright-field images
    # (true rotation ±4°, with and without mirror, images as simulated and turned by 180°): the sign is right in all 8 cases.
    # A single reflection of the images would also flip the rotation and one of the two shifts.
    phys = ((-tx, -ty, float(np.degrees(geo.rz_rad - np.pi))) if geo.mirror else (tx, ty, float(np.degrees(geo.rz_rad))))
    # Result: object, HR pixel, pupils, gains, backgrounds, dark field, coverage, geometry, history and diagnostics
    return dict(obj=obj.astype(np.complex64), dx_hr_um=stack.dx_um / u, pupil=pupils[central], pupils=pupils,
                frame_gains=G.mean(0), backgrounds=None if B is None else B.mean(0), dark_field=df[idx], sin_theta=sin_k[idx],
                coverage_k=cob, na_synth=na_s, geometry=dict(na=geo.na, tx_mm=tx, ty_mm=ty, tz_mm=tz, rot_deg=float(np.degrees(geo.rz_rad)),
                physical=dict(tx_mm=phys[0], ty_mm=phys[1], h_mm=-tz, rot_deg=phys[2]), mirror=geo.mirror, image_orientation=geo.image_orientation),
                history=[np.array(t["cost_trace"]) for t in tile_res], it_epry=[t["it_epry"] for t in tile_res], plateau=[t["plateau"] for t in tile_res],
                time_s=time.time() - t_ini, truncated=[t["truncated"] for t in tile_res], rms_overlap=tile_rms,
                sign=dict(frac_positive=sign[0], dphi_median_rad=sign[1], n=sign[2], conjugated_at_end=conjugated),
                used_leds=idx, transition_leds=trans, tiles=tile_starts, T=T, u=u, geo=geo, background_subtracted_stack=stack.background, _tiles=tile_res)

# %% [markdown]
# ## 6. Prediction of each LED's image (forward model)

# **What it does.** `predict_leds` simulates, with the reconstructed object and pupil, the image that should be seen
# with each LED. It compiles the fpm-rs model for those LEDs with the same pose, NA and grid, injects the recovered
# pupil and computes I_k = |F⁻¹[O(k − k_k)·P(k)]|² (ideal intensity, no camera). Gain and background of each LED: if it
# was used, those estimated by EPRY; if it was held out, the median of the used LEDs at the same distance from the axis
# (and, separately, a linear fit of both).

# **Why.** For the held-out-LED validation (§10): χ²_red = ⟨(I − Î)²/Var(Î)⟩, with Var(Î) = c1·Î + c0 from §4, is ≈ 1
# if the image model and the noise model are correct. If the held-out LEDs do much worse than the used ones, the model
# is overfitting. `held_out_partition` picks 10 % of the LEDs at random (fixed seed), never the on-axis one.

# %%
def held_out_partition(stack: Stack, cfg: Config):
    """(used, held_out): stack indices; held_out = a random fraction frac_held_out (seeded), excluding the on-axis LED."""
    rng = np.random.default_rng(cfg.seed)                      # random generator with fixed seed
    sin_nom = np.sqrt(1 - _cos_theta(stack.row, stack.col, cfg) ** 2)      # nominal sinθ
    cand = np.flatnonzero(sin_nom > cfg.transition_na * cfg.na_obj)       # candidates: dark field beyond the transition band
    ret = np.sort(rng.choice(cand, int(round(cfg.frac_held_out * len(stack.row))), replace=False))  # 10 % at random, without replacement
    return np.setdiff1d(np.arange(len(stack.row)), ret), ret      # (used, held_out)

def predict_leds(res: dict, stack: Stack, idx, cfg: Config) -> dict:
    """Predicted intensities (camera frame, normalised stack units) and χ²_red per LED (see the §6 text cell)."""
    geo, T, idx = res["geo"], res["T"], np.asarray(idx)           # geometry, tile side, LEDs to predict
    H, W = _orient(stack.I[:1], geo.image_orientation).shape[1:]       # size in the array frame
    acc, wsum = np.zeros((len(idx), H, W)), np.zeros((H, W))      # accumulators for the prediction and the weights
    for t in res["_tiles"]:                                     # each reconstructed tile
        # model of those LEDs with the tile pose and the recovered pupil
        m, _ = _model(cfg, geo, stack.row[idx], stack.col[idx], T, _tile_center_m(t["r0"], t["c0"], T, H, W, stack.dx_um,
                                                                            cfg.tile_shift), pupil=t["pupil"])
        sim = fpm.simulate(m, np.ascontiguousarray(t["obj"], complex))  # simulate |F⁻¹[O(k − k_i)·P]|² for each LED
        # weight with ramps on the edges
        w = _tile_weight(t, T, H, W, cfg.overlap_px)
        acc[:, t["r0"]:t["r0"] + T, t["c0"]:t["c0"] + T] += w * sim.measurements.array  # weighted sum of the predictions
        wsum[t["r0"]:t["r0"] + T, t["c0"]:t["c0"] + T] += w       # sum of weights
    # average of the tiles, in the camera frame
    pred = _orient(acc / np.maximum(wsum, 1e-12), geo.image_orientation, inverse=True)
    used_items = {int(k): j for j, k in enumerate(res["used_leds"])}  # position of each used LED within the reconstruction
    g_med = float(np.median(res["frame_gains"]))                    # median gain (for the held-out LEDs)
    b_all = res["backgrounds"] if res["backgrounds"] is not None else np.zeros(len(used_items))  # EPRY backgrounds (0 if not estimated)
    dist = np.hypot(stack.row - cfg.on_axis_led[0], stack.col - cfg.on_axis_led[1])  # distance of each LED to the axis [pitches]
    # χ²_red with the noise model Var = c1·Î + c0
    chi2 = lambda y, mu, k: float(np.mean((y - mu) ** 2 / (stack.c1[k] * np.maximum(mu, 0) + stack.c0[k])))
    out = {k: [] for k in ("chi2r_model", "chi2r_fitted", "fitted_gain", "fitted_background", "used_flag")}  # per-LED results
    for j, k in enumerate(idx):                                   # each LED to predict
        msk = stack.mask[k] > 0                                 # valid pixels
        y, p = stack.I[k][msk].astype(float), pred[j][msk]         # measured and predicted
        if int(k) in used_items:                                      # used LED: its EPRY gain and background
            g, b = res["frame_gains"][used_items[int(k)]], b_all[used_items[int(k)]]
        else:                                                     # held out: used LEDs at the same distance from the axis
            # median gain and median background of that ring
            ring = [used_items[i] for i in used_items if abs(dist[i] - dist[k]) < cfg.held_out_ring_steps]
            g, b = g_med, float(np.median(b_all[ring])) if ring else 0.0
        b += res["background_subtracted_stack"][k]                      # 'subtract': the removed pedestal goes back into the model
        # separate linear fit: free gain and background
        ga, ba = np.linalg.lstsq(np.stack([p, np.ones_like(p)], 1), y, rcond=None)[0]
        # store χ²_red with the model and with the fit, fitted gain and background, and whether it was used
        for c, v in zip(out, (chi2(y, g * p + b, k), chi2(y, ga * p + ba, k), float(ga), float(ba), int(k) in used_items)):
            out[c].append(v)
        pred[j] = g * pred[j] + b                                 # final prediction with gain and background
    return dict(pred=pred.astype(np.float32), idx=idx, **{k: np.array(v) for k, v in out.items()})  # everything as arrays

# %% [markdown]
# ## 7. Particle detection and geometric classification

# **Conventions for §7-§9.** `obj` = HR complex transmission (|t| ≈ 1 in the background); `dx_um` = HR pixel [µm]; pixel
# (i, j) is at (y, x) = (i·dx, j·dx) µm. Outputs are dicts of 1-D arrays with one entry per candidate (like a table).

# **Detection map.** r = |t/b̂ − 1|: modulus of the scattered field relative to the slowly varying complex background
# b̂. Why this map: it does not wrap (the phase does), it has no phase noise where |t| is small, and its contrast is much
# higher than that of the amplitude (for Δn = 0.022 it is ~0.9, versus 0.05-0.15 contrast in |t|; on synthetic data it
# gives recall 1.0 versus 0.08 for the amplitude).

# **Detector v2, the one in use (`detect_particles`, `det_method='v2'`).**
# 1. *Extended objects* (dust, fibres, bubbles): connected regions of the map smoothed at 2 µm with area
#    > `det2_ext_area_um2`. Together with the fixed mask they form the artifact mask.

# 2. *Seeds*: significant local maxima (≥ `det2_z` σ) relative to the global background AND to their local ring.

# 3. *One candidate per particle*: from strongest to weakest, each particle absorbs its region and the nearby weak seeds
#    (lobes of the horizontal streak, halo).

# 4. *Mask and descriptors*: half-maximum core within a disc of `det2_R_max_um` → equivalent diameter D_eq, centroid,
#    ellipticity and stability.

# Reason for the change: on measured data the v1 extended-object filter flagged the halo and lobes of EVERY particle
# (814 extended objects in one field, 17 % of the field); the strong particles came out as 'artifact' and only weak
# spots reached the fit.
# **Detector v1 (`detect`, unchanged).** Stable SAM-style masks (K23) in a scale space, shape filters, duplicate
# suppression and extended objects by half-maximum width. It is kept because it is used inside the reconstruction
# (`sign_refocused`, §5): modifying it would invalidate the reconstruction cache.

# **Classification (`classify`), geometric only**, by precedence: 'border' (closer than `det_edge_um` to the edge),
# 'artifact' (centre in the artifact mask), 'close' (another candidate closer than `cls_sep_min_um` edge to edge) or
# 'isolated'. Before classifying, each candidate is digitally refocused (`refocus`) and its D_eq is recomputed in focus.
# The phase descriptors (mean and peak phase, effective Δn, shape) are computed only as diagnostics. **The sphere /
# non-sphere decision is made in §8, with the fit.**

# %%
def _edge_separation(yx, R):
    """Minimum edge-to-edge separation of each disc (centres yx (N,2), radii R) from the others [µm]; inf if N < 2."""
    # centre distance − R_i − R_j for each pair
    dd = np.hypot(*(yx[:, None] - yx[None]).transpose(2, 0, 1)) - R[:, None] - R[None]
    np.fill_diagonal(dd, np.inf)                                  # do not compare with itself
    return dd.min(1) if len(yx) > 1 else np.full(len(yx), np.inf)  # the smallest for each disc

def _slow_background(c, dx_um, cfg):
    """Moving median with window `det_background_um` on the downsampled image (`det_background_samples` samples per
    window), then interpolated: ~50 times faster than the full-resolution median (the bottleneck of an earlier version)."""
    f = max(1, int(cfg.det_background_um / (cfg.det_background_samples * dx_um)))  # image downsampling factor
    # moving median on the downsampled image
    fo = ndimage.median_filter(c[::f, ::f], size=int(cfg.det_background_um / (f * dx_um)) | 1, mode="reflect")
    # interpolated back to the original size
    return ndimage.zoom(fo, np.array(c.shape) / fo.shape, order=1, mode="nearest")[:c.shape[0], :c.shape[1]]

def _masks(z, dx_um, cfg):
    """Seeds = local maxima with z ≥ t_sigma; mask = component of {z > f·z_s} containing the seed (f relative to the peak).
    Stability (K23 App. B) at relative levels: |C(f+δ)|/|C(f−δ)| (nested). Returns rows (y, x, area, stab, z_peak,
    ellip, solidity, extended) and the masks (slice, bool, seed (i, j))."""
    # half side of the local window [px]: large enough for the largest extended object
    w = int(np.ceil(max(cfg.det_artifact_length_um, 2 * np.sqrt(cfg.det_artifact_area_um2 / np.pi)) / dx_um))
    # seeds: local maxima with z ≥ t_sigma
    peak = (z == ndimage.maximum_filter(z, size=max(int(cfg.det_D_min_um / dx_um), cfg.det_min_window_px))) & (z >= cfg.det_t_sigma)
    (H, W), row_list, masks = z.shape, [], []                        # size; result rows; masks
    for i, j in np.argwhere(peak):                                # each seed
        # local window around the seed
        sl = (slice(max(i - w, 0), min(i + w + 1, H)), slice(max(j - w, 0), min(j + w + 1, W)))
        zl, ci, cj = z[sl], i - sl[0].start, j - sl[1].start      # local z and seed position in the window
        cs = []                                                   # masks at three levels
        for f in (cfg.det_f_rel - cfg.det_df_rel, cfg.det_f_rel, cfg.det_f_rel + cfg.det_df_rel):  # f − δ, f and f + δ
            lab, _ = ndimage.label(zl > f * z[i, j])              # regions above f × peak
            cs.append(ndimage.binary_fill_holes(lab == lab[ci, cj]))   # amplitude ring → disc
        m = cs[1]                                                 # the level-f one is the mask
        p = np.argwhere(m)                                        # mask pixels
        # does it touch the window edge? (continues beyond: extended)
        touches = p[:, 0].min() == 0 or p[:, 1].min() == 0 or p[:, 0].max() == zl.shape[0] - 1 or p[:, 1].max() == zl.shape[1] - 1
        # eigenvalues of the pixel covariance (shape)
        ev = np.linalg.eigvalsh(np.cov(p.T) if len(p) > 2 else np.zeros((2, 2)))
        a = float(m.sum())                                        # area [px]
        # extended: touches the window, large area or long major axis
        ext = touches or a * dx_um ** 2 > cfg.det_artifact_area_um2 or 4 * np.sqrt(max(ev[1], 0)) * dx_um > cfg.det_artifact_length_um
        sol = np.nan                                              # solidity undefined for extended objects
        if not ext and np.ptp(p[:, 0]) > 0 and np.ptp(p[:, 1]) > 0:   # hull of the pixels taken as squares
            # solidity = area / area of the convex hull
            sol = a / ConvexHull(np.concatenate([p + d for d in ((0, 0), (0, 1), (1, 0), (1, 1))])).volume
        # row: centroid (y, x), area, stability |C(f+δ)|/|C(f−δ)|, peak z, ellipticity, solidity, extended
        row_list.append([*(p.mean(0) + (sl[0].start, sl[1].start)), a, cs[2].sum() / max(cs[0].sum(), 1), z[i, j],
                      np.sqrt(max(ev[0], 0) / max(ev[1], 1e-12)), sol, ext])
        masks.append((sl, m, (i, j)))                             # mask, window and seed
    return np.array(row_list).reshape(-1, 8), masks                  # rows as an (N, 8) array

def detect(obj: np.ndarray, dx_um: float, cfg: Config, exclude=None) -> dict:
    """Detector v1: SAM-style multiscale detection (K23). Map r ('complex' |t/b̂ − 1| or 'amplitude'); e_σ = G_σ * r,
    z = (e_σ − med)/σ_MAD; filters on stab, D_eq, ellipticity, solidity; NMS (ordered by stab·z_peak); extended → artifacts.
    Returns y_um, x_um, D_eq_um, estab, z_peak, elip, solidity, scale_um, seg_labels (0 = background, k+1 = candidate k),
    artifact_mask, field_area_um2, dx_um."""
    if cfg.det_channel == "complex":                                    # b̂ = slow complex background (Re, Im)
        r = np.abs(obj / (_slow_background(obj.real, dx_um, cfg) + 1j * _slow_background(obj.imag, dx_um, cfg)) - 1)  # r = |t/b̂ − 1|
    else:                                                              # |(|t|/med|t| − 1) − background|
        c = np.abs(obj) / np.median(np.abs(obj)) - 1              # relative amplitude
        r = np.abs(c - _slow_background(c, dx_um, cfg))               # minus its slow background
    T, M, EXT, art_mask = [], [], [], np.zeros(obj.shape, bool)        # candidates, masks, extended objects and artifact mask
    for s in cfg.det_scales_um:                                  # each scale
        g = ndimage.gaussian_filter(r, s / dx_um)                 # map smoothed at that scale
        row_list, masks = _masks((g - np.median(g)) / max(_mad(g), 1e-12), dx_um, cfg)  # masks with robust z
        for f, (sl, m, sem) in zip(row_list, masks):                 # each mask
            if f[7]:                                              # extended → possible artifact
                EXT.append((sl, m, sem))                          # stored separately
            else:
                T.append(np.r_[f[:7], s]); M.append((sl, m))      # compact → candidate (with its scale)
    T = np.array(T).reshape(-1, 8)                                     # y x area stab z_peak ellip solidity scale
    D = 2 * np.sqrt(T[:, 2] / np.pi)                              # equivalent diameter [px]
    # filters: stability, diameter, ellipticity and solidity
    ok = ((T[:, 3] >= cfg.det_stab_min) & (D * dx_um >= cfg.det_D_min_um) & (D * dx_um <= cfg.det_D_max_um)
          & (T[:, 5] >= cfg.det_ellip_min) & (np.nan_to_num(T[:, 6]) >= cfg.det_solidity_min))
    keep = []                                                     # indices kept
    for i in np.nonzero(ok)[0][np.argsort(-(T[ok, 3] * T[ok, 4]))]:   # duplicate suppression, from best to worst
        # far from all those already kept
        if all(np.hypot(*(T[i, :2] - T[j, :2])) >= cfg.det_nms_frac * max(D[i], D[j]) for j in keep):
            keep.append(i)                                        # kept
    keep = np.array(keep, int)
    et = np.zeros(obj.shape, np.int32)                            # label map
    for k in np.argsort(-D[keep]):                                     # paint large ones first; small ones on top
        sl, m = M[keep[k]]                                        # candidate mask
        et[sl][m] = k + 1                                         # label k + 1 on its pixels
    T, D = T[keep], D[keep]                                       # only those kept
    # An extended object is an artifact ONLY if it is not the halo of a compact candidate: if its seed (z maximum at that
    # scale) lies closer than max(D_k/2, det_halo_um) to the centre of a kept compact candidate, it is the same particle
    # seen at a coarse scale (diffraction/defocus rings that exceed the area or length at half maximum) and is NOT painted.
    # Previously it was always painted and its 10 µm exclusion zone vetoed the particle itself and its neighbours (on
    # measured data the most significant spheres came out as 'artifact').
    tol, n_halo = np.maximum(D / 2, cfg.det_halo_um / dx_um), 0   # halo tolerance [px] and counter
    for sl, m, (i, j) in EXT:                                     # each extended object
        if len(T) and (np.hypot(T[:, 0] - i, T[:, 1] - j) < tol).any():  # does its seed lie near a compact candidate?
            n_halo += 1
            continue                                              # it is that candidate's halo: not marked
        art_mask[sl] |= m                                              # otherwise it goes into the artifact mask
    if exclude is not None and exclude.shape == art_mask.shape:              # no-data zone (fixed image-plane mask)
        art_mask |= exclude                                            # the no-data zone is added
    art_mask = ndimage.binary_dilation(art_mask, iterations=max(int(cfg.det_artifact_exclusion_um / dx_um), 1))  # exclusion zone around extended objects
    # Result in µm: centres, D_eq, descriptors, labels, artifact mask, field area and counters
    return dict(y_um=T[:, 0] * dx_um, x_um=T[:, 1] * dx_um, D_eq_um=D * dx_um, estab=T[:, 3], z_peak=T[:, 4], elip=T[:, 5],
                solidity=T[:, 6], scale_um=T[:, 7], seg_labels=et, artifact_mask=art_mask, field_area_um2=float(obj.size * dx_um ** 2),
                dx_um=dx_um, n_extended=len(EXT), n_halos=n_halo)

def detect_particles(obj: np.ndarray, dx_um: float, cfg: Config, exclude=None) -> dict:
    """Detector v2. Same channel as `detect` (r = |t/b̂ − 1|, modulus of the scattered field) and same output, but:
    (i) **extended objects by area at a coarse scale**: only a connected region of r smoothed at `det2_ext_sigma_um`
        above median + `det2_ext_z`·MAD with area > `det2_ext_area_um2` is dust/fibre/bubble ('artifact', margin
        `det2_ext_margin_um`). Why: in one measured field the `detect` filter flagged 814 extended objects (the lobes and
        halo of EVERY particle percolate at half maximum and exceed 110 µm² or 15 µm in length) and their 10 µm exclusion
        zone covered 17 % of the field and ALL the strong particles → 0 accepted; measured in that field: particle + halo
        80-210 µm², dust 990-4050 µm².
    (ii) **prominent seeds**: a local maximum with z ≥ `det2_z` above the global background AND above the median of its
        local ring (`det2_ring_um`): the halo texture of a strong particle does not generate candidates of its own.
    (iii) **one particle = one candidate**: seeds are processed from strongest to weakest; each particle absorbs its
        region g > `det2_f_group`·peak (lobes of the horizontal streak seen in the measured data) and any seed or
        centroid closer than `det2_dup_um` and weaker than `det2_dup_frac`·peak is the same particle. Previously the lobes
        came out as separate candidates and turned the real particle into 'close'.
    (iv) masks bounded to a disc of `det2_R_max_um` (they do not percolate); half-maximum core (`det2_f_core`) → D_eq,
        weighted centroid, ellipticity and stability (K23, as in v1). Core > `det2_D_max_um` → extended.
    Returns the keys of `detect` (y_um, x_um, D_eq_um, estab, z_peak, elip, solidity, scale_um, seg_labels,
    artifact_mask, field_area_um2, dx_um, n_extended, n_halos = absorbed seeds) + r_peak, length_um, method_name."""
    fb = _slow_background(obj.real, dx_um, cfg) + 1j * _slow_background(obj.imag, dx_um, cfg)   # slow complex background b̂
    r = np.abs(obj / fb - 1)                                                # scattered field |t/b̂ − 1|
    g = ndimage.gaussian_filter(r, cfg.det2_sigma_um / dx_um)               # map at the core scale
    med, s = float(np.median(g)), max(float(_mad(g)), 1e-12)                # robust background and noise of the map
    # --- (i) extended objects: large connected regions at a coarse scale
    gc = ndimage.gaussian_filter(r, cfg.det2_ext_sigma_um / dx_um)
    # connected regions above median + z·MAD (coarse scale)
    lab, _ = ndimage.label(gc > np.median(gc) + cfg.det2_ext_z * _mad(gc))
    area = np.bincount(lab.ravel()) * dx_um ** 2                            # area of each region [µm²] (0 = background)
    large_ids = np.flatnonzero(area > cfg.det2_ext_area_um2)        # regions with area > threshold
    large_ids = large_ids[large_ids > 0]                                # without the background (label 0)
    art_mask = np.isin(lab, large_ids)                                   # mask of extended objects
    if exclude is not None and exclude.shape == art_mask.shape:                  # no-data zone (fixed dust in the optics)
        art_mask |= exclude
    # --- (ii) seeds: significant local maximum, prominent relative to its local ring
    w = int(cfg.det2_sep_um / dx_um) | 1                          # local-maximum window [px, odd]
    peak = (g == ndimage.maximum_filter(g, w)) & ((g - med) / s >= cfg.det2_z)  # significant local maxima
    a0, a1 = (int(round(v / dx_um)) for v in cfg.det2_ring_um)  # local ring radii [px]
    ry, rx = np.mgrid[-a1:a1 + 1, -a1:a1 + 1]                     # ring grid
    ring_mask = (np.hypot(ry, rx) >= a0) & (np.hypot(ry, rx) <= a1)  # ring mask
    Rm = int(np.ceil(cfg.det2_R_max_um / dx_um))                  # maximum mask radius [px]
    dy, dxx = np.mgrid[-Rm:Rm + 1, -Rm:Rm + 1]                    # disc grid
    disk = np.hypot(dy, dxx) <= Rm                                          # bounded masks (do not percolate)
    (H, W), row_list, taken, n_abs = g.shape, [], [], 0            # size; rows; seeds taken; absorbed
    group, et = np.zeros(g.shape, bool), np.zeros(g.shape, np.int32)  # region absorbed by particles and label map
    for i, j in sorted(map(tuple, np.argwhere(peak)), key=lambda q: -g[q]):    # from strongest to weakest
        gs = g[i, j]                                              # map value at the seed
        # already absorbed, or near a taken seed and weaker than it?
        if group[i, j] or any(np.hypot(i - a, j - b) * dx_um < cfg.det2_dup_um and gs < cfg.det2_dup_frac * ga
                              for a, b, ga in taken):
            n_abs += 1                                                      # (iii) lobe/halo of a particle already taken
            continue
        # does it stand out from the median of its local ring?
        if a1 <= i < H - a1 and a1 <= j < W - a1 and \
                (gs - np.median(g[i - a1:i + a1 + 1, j - a1:j + a1 + 1][ring_mask])) / s < cfg.det2_z:
            n_abs += 1                                                      # does not stand out from its surroundings (halo, texture)
            continue
        i0, j0 = max(i - Rm, 0), max(j - Rm, 0)                   # window corner
        sl = (slice(i0, min(i + Rm + 1, H)), slice(j0, min(j + Rm + 1, W)))  # window around the seed
        gl, ci, cj = g[sl], i - i0, j - j0                        # local map and seed position
        dl = disk[Rm - ci:Rm - ci + gl.shape[0], Rm - cj:Rm - cj + gl.shape[1]]  # disc cropped to the window
        def comp(f):
            """Component of {g > f·peak} inside the disc that contains the seed (holes filled: ring → disc)."""
            lb, _ = ndimage.label((gl > f * gs) & dl)             # connected components inside the disc
            return ndimage.binary_fill_holes(lb == lb[ci, cj])    # the seed's one, with holes filled
        cg, cn = comp(cfg.det2_f_group), comp(cfg.det2_f_core)  # absorbed region and core
        group[sl] |= cg                                                     # what this particle absorbs
        taken.append((i, j, gs))                                # record the taken seed
        p, wv = np.argwhere(cn), gl[cn]                           # core pixels and their weights
        c = (p * wv[:, None]).sum(0) / wv.sum()                             # weighted core centroid [px]
        ev = np.linalg.eigvalsh(np.cov(p.T)) if len(p) > 2 else np.zeros(2)  # eigenvalues (shape)
        # stability |C(f+δ)|/|C(f−δ)|
        estab = comp(cfg.det2_f_core + cfg.det_df_rel).sum() / max(comp(cfg.det2_f_core - cfg.det_df_rel).sum(), 1)
        et[sl][cn & (et[sl] == 0)] = len(row_list) + 1               # label on the free pixels
        # row: centroid (y, x) [px], D_eq [µm], stability, z, ellipticity, peak, 4σ length [µm]
        row_list.append([c[0] + i0, c[1] + j0, 2 * np.sqrt(cn.sum() / np.pi) * dx_um, estab, (gs - med) / s,
                      np.sqrt(max(ev[0], 0) / max(ev[1], 1e-12)), gs, 4 * np.sqrt(max(ev[1], 0)) * dx_um])
    T = np.array(row_list).reshape(-1, 8)                  # y x [px], D [µm], stab, z, ellip, r_peak, length [µm]
    # (iii) 2nd pass on CENTROIDS: a broad halo spot may have its seed far away but its centre close
    keep = np.ones(len(T), bool)                                  # all start as kept
    for k in np.argsort(-T[:, 6]):                                # from strongest to weakest
        if keep[k]:                                               # if still kept
            d = np.hypot(T[:, 0] - T[k, 0], T[:, 1] - T[k, 1]) * dx_um  # distance between centroids [µm]
            keep &= ~((d < cfg.det2_dup_um) & (T[:, 6] < cfg.det2_dup_frac * T[k, 6]))  # drop the close, weaker ones
    is_large = keep & (T[:, 2] > cfg.det2_D_max_um)                           # (iv) huge core → extended
    for k in np.flatnonzero(is_large):                              # each huge core
        art_mask |= et == k + 1                                        # goes into the artifact mask
    keep &= ~is_large                                               # and is no longer a candidate
    n_abs += int((~keep).sum() - is_large.sum())                    # count the absorbed ones
    # renumber the labels of those remaining (1..N)
    new_used = np.zeros(len(T) + 1, np.int32)
    new_used[1:][keep] = np.arange(1, keep.sum() + 1)                # new label of each remaining candidate
    et, T = new_used[et], T[keep]                                    # final labels and rows
    art_mask = ndimage.binary_dilation(art_mask, iterations=max(int(cfg.det2_ext_margin_um / dx_um), 1))  # margin around extended objects
    # Result with the keys of `detect` plus peak, length and method
    return dict(y_um=T[:, 0] * dx_um, x_um=T[:, 1] * dx_um, D_eq_um=T[:, 2], estab=T[:, 3], z_peak=T[:, 4], elip=T[:, 5],
                solidity=np.full(len(T), np.nan), scale_um=np.full(len(T), cfg.det2_sigma_um), r_peak=T[:, 6], length_um=T[:, 7],
                seg_labels=et, artifact_mask=art_mask, field_area_um2=float(obj.size * dx_um ** 2), dx_um=dx_um,
                n_extended=int(len(large_ids) + is_large.sum()), n_halos=n_abs, method_name="v2")

def _detect(obj, dx_um, cfg, exclude=None):
    """Pipeline detection according to `det_method` ('v2' = `detect_particles`, 'v1' = `detect`)."""
    if cfg.det_method == "v1":                                    # previous detector
        return dict(detect(obj, dx_um, cfg, exclude=exclude), method_name="v1")
    return detect_particles(obj, dx_um, cfg, exclude=exclude)

def _patch(img, yc, xc, n):
    """n×n crop with integer origin (i0, j0); returns (patch, i0, j0, complete?)."""
    i0, j0, (H, W) = int(round(yc)) - n // 2, int(round(xc)) - n // 2, img.shape  # integer patch corner
    complete = i0 >= 0 and j0 >= 0 and i0 + n <= H and j0 + n <= W  # does it fit entirely in the image?
    # indices clipped at the border (the border is repeated)
    ii, jj = np.clip(np.arange(i0, i0 + n), 0, H - 1), np.clip(np.arange(j0, j0 + n), 0, W - 1)
    return img[np.ix_(ii, jj)], i0, j0, complete                  # patch, corner and whether it is complete

def _radial_profile(q, rr, step):
    """Complex azimuthal average of q over rings of width `step` [px]: (profile, n per ring, ring index)."""
    ib = (rr / step).astype(int)                                  # ring of each pixel
    nb = np.bincount(ib.ravel())                                  # pixels per ring
    # complex average per ring
    return (np.bincount(ib.ravel(), q.real.ravel()) + 1j * np.bincount(ib.ravel(), q.imag.ravel())) / np.maximum(nb, 1), nb, ib

def _kz_minus_k(shape_hw, dx_um, cfg):
    """kz − n/λ [cycles/µm] on the FFT grid: extra phase per µm of propagation in the medium (0 for evanescent waves' kz)."""
    fy, fx = (np.fft.fftfreq(m, dx_um) for m in shape_hw)         # frequencies [cycles/µm]
    return np.sqrt(np.maximum((cfg.n_medium / cfg.lambda_um) ** 2 - fy[:, None] ** 2 - fx[None] ** 2, 0)) - cfg.n_medium / cfg.lambda_um

def _propagate(q, dz_um, dx_um, cfg):
    """Scattered field q (≈ 0 at the border) propagated by dz [µm] in the medium (angular spectrum, same sign as H_Δz in §8)."""
    return np.fft.ifft2(np.fft.fft2(q) * np.exp(2j * np.pi * dz_um * _kz_minus_k(q.shape, dx_um, cfg)))  # angular-spectrum propagator e^{2πi Δz kz}

def _scattered_field(P):
    """(q = P/b − 1 apodised at the border, b) with b = complex median of the patch border (local background)."""
    border = np.r_[P[0], P[-1], P[1:-1, 0], P[1:-1, -1]]           # border pixels
    b = np.median(border.real) + 1j * np.median(border.imag)        # local background b = complex median of the border
    w = np.outer(*(np.minimum(1, np.sin(np.pi * (np.arange(m) + 0.5) / m) * 4) for m in P.shape))   # soft Tukey (1/8 border)
    return (P / b - 1) * w, b                                     # relative scattered field, apodised

def refocus(obj, y_px, x_px, R_um, dx_um, cfg):
    """Δz [µm] (§8 convention: what is observed = sphere propagated by Δz) that refocuses the candidate: minimum of the
    AMPLITUDE contrast Σ(|1 + q_z| − 1)² in a patch containing the whole scattered field (Parseval: Σ|q|² does not change
    with z; a pure phase object has its real part, and with it the amplitude contrast, minimal in focus). Sweep
    ±cls_focus_dz_max_um + vertex of a parabola through the 3 best points."""
    # patch side: covers the spreading when propagating up to Δz_max
    n = 2 * int(np.ceil((max(R_um, 1.0) + 0.5 * cfg.cls_focus_dz_max_um + 4.0) / dx_um))
    P, *_ = _patch(obj, y_px, x_px, n)                           # patch
    q, _ = _scattered_field(P)                                           # scattered field
    F = np.fft.fft2(q)                                            # its spectrum
    kz = _kz_minus_k(q.shape, dx_um, cfg)                         # extra phase per µm of propagation
    zs = np.arange(-cfg.cls_focus_dz_max_um, cfg.cls_focus_dz_max_um + 1e-9, cfg.cls_focus_step_um)  # planes to test
    # amplitude contrast Σ(|1 + q_z| − 1)² at each plane
    M = np.array([np.sum((np.abs(1 + np.fft.ifft2(F * np.exp(-2j * np.pi * z * kz))) - 1) ** 2) for z in zs])
    i = int(np.argmin(M))                                         # best plane
    if 0 < i < len(zs) - 1 and M[i - 1] - 2 * M[i] + M[i + 1] > 0:  # interior and positive curvature →
        # vertex of the parabola through the 3 points
        return float(zs[i] + 0.5 * cfg.cls_focus_step_um * (M[i - 1] - M[i + 1]) / (M[i - 1] - 2 * M[i] + M[i + 1]))
    return float(zs[i])                                           # otherwise, the sweep point

def _focused_patch(img, yc, xc, n, dz_um, dx_um, cfg):
    """Like `_patch` but refocused: crop with a margin that contains the spreading over Δz, propagated by −Δz and cropped
    to n."""
    if not dz_um:                                                 # no defocus: direct patch
        return _patch(img, yc, xc, n)
    m = int(np.ceil((0.5 * abs(dz_um) + 3.0) / dx_um))            # margin for the spreading
    P, i0, j0, complete = _patch(img, yc, xc, n + 2 * m)         # larger patch
    q, b = _scattered_field(P)                                           # scattered field and background
    # propagate by −Δz, rebuild the field and crop to n
    return (b * (1 + _propagate(q, -dz_um, dx_um, cfg)))[m:m + n, m:m + n], i0 + m, j0 + m, complete

def _D_focused(p, yc, xc):
    """Equivalent diameter [px] of the half-maximum mask of |p/b − 1| connected to the centre, in an already refocused patch."""
    q, _ = _scattered_field(p)                                           # scattered field
    a = ndimage.gaussian_filter(np.abs(q), 1.0)                   # smoothed |q|
    ci, cj = int(np.clip(round(yc), 0, p.shape[0] - 1)), int(np.clip(round(xc), 0, p.shape[1] - 1))  # centre inside the patch
    # regions above half the maximum near the centre
    lab, _ = ndimage.label(a > 0.5 * a[max(ci - 2, 0):ci + 3, max(cj - 2, 0):cj + 3].max())
    # the one containing the centre (or the largest)
    k = lab[ci, cj] or (np.bincount(lab.ravel())[1:].argmax() + 1 if lab.max() else 0)
    return 2 * np.sqrt(ndimage.binary_fill_holes(lab == k).sum() / np.pi) if k else np.nan  # D_eq = 2√(area/π)

def classify(obj: np.ndarray, det: dict, dx_um: float, na_synth: float, cfg: Config) -> dict:
    """A-priori GEOMETRIC categories, by precedence: 'border', 'artifact' (centre in the extended-object mask), 'close'
    (neighbour closer than sep_min), 'isolated'. The sphere / non-sphere decision is made LATER, with the complex-field fit
    (`reclassify`, §8), not with the phase: a sphere with φ_peak > π, badly refocused or on a tilted background gives a
    negative mean phase, an off-centre peak or unwrapping jumps, and the phase criterion rejected it (on measured data clean
    spheres with fitted Δn = 0.030 and χ²_red 19 came out as 'ambiguous_phase'), while it accepted small noise spots with
    phase > 0. The phase descriptors (on the refocused patch) are kept as diagnostics: ψ(r) = arg⟨t/b̂⟩_ring unwrapped from
    the background; b̂ = complex median in [R_eq + res, R_eq + res + ring], res = λ/2NA_synth; Δn_eff = ψ_peak λ/(4π R_eq),
    κ = ⟨ψ⟩/ψ_peak; `sphere_phase` = the previous phase criterion (informative only)."""
    n_c, res, (H, W) = len(det["y_um"]), cfg.lambda_um / (2 * na_synth), obj.shape  # candidates, resolution λ/2NA_synth, size
    out = {k: np.full(n_c, np.nan) for k in ("mean_phase", "peak_phase", "dn_eff", "shape_hw", "max_jump_rad")}  # phase descriptors
    out["dz_focus_um"], D_det = np.zeros(n_c), np.asarray(det["D_eq_um"], float).copy()  # focus Δz; D_eq from the detection
    det = dict(det, D_eq_um=D_det.copy(), D_eq_det_um=D_det)        # D_eq is replaced by that of the refocused patch
    category, sphere_phase = np.full(n_c, "isolated", dtype=object), np.zeros(n_c, bool)  # all start as 'isolated'
    for k in range(n_c):                                          # each candidate
        y, x, R = det["y_um"][k] / dx_um, det["x_um"][k] / dx_um, det["D_eq_um"][k] / (2 * dx_um)  # centre [px] and radius [px]
        if cfg.cls_focus:                                                 # digital refocusing (see Config.cls_focus)
            dz = out["dz_focus_um"][k] = refocus(obj, y, x, R * dx_um, dx_um, cfg)  # focal plane
            n0 = 2 * int(np.ceil(R + 4 / dx_um)) + 1              # small patch to measure D_eq in focus
            pf, a0, b0, _ = _focused_patch(obj, y, x, n0, dz, dx_um, cfg)  # refocused patch
            Df = _D_focused(pf, y - a0, x - b0)                  # in-focus D_eq [px]
            if np.isfinite(Df) and Df * dx_um >= cfg.det_D_min_um:  # valid and not below the minimum
                det["D_eq_um"][k] = Df * dx_um                    # replace D_eq
                R = Df / 2                                        # and the radius
        dz = out["dz_focus_um"][k]                                 # focus Δz
        r_out = R + (res + cfg.cls_ring_um) / dx_um             # outer radius of the background ring [px]
        # refocused patch
        p, i0, j0, _ = _focused_patch(obj, y, x, 2 * int(np.ceil(r_out)) + cfg.cls_patch_margin_px, dz, dx_um, cfg)
        Y, X = np.indices(p.shape)                                # coordinates
        rr = np.hypot(Y + i0 - y, X + j0 - x)                     # distance of each pixel to the centre [px]
        ring_mask = (rr > R + res / dx_um) & (rr <= r_out)           # background ring: outside R + resolution
        b = np.median(p[ring_mask].real) + 1j * np.median(p[ring_mask].imag)  # local complex background b̂
        cq, nb, _ = _radial_profile(p / b, np.minimum(rr, r_out), cfg.cls_radial_step_px)   # outside → last ring
        rb = (np.arange(len(cq)) + 0.5) * cfg.cls_radial_step_px  # radius of each ring [px]
        lin_sel = (rb <= R) & (nb > 0)                                 # rings inside R with data
        if lin_sel.sum() < 2:                                          # too few rings: no descriptors
            continue
        cv = cq[nb > 0]                                           # rings with data
        fi_b = np.full(len(cq), np.nan)                           # phase of each ring (NaN if empty)
        fi_b[nb > 0] = np.unwrap(np.angle(cv)[::-1])[::-1]             # unwrap keeps the outer ring (background ≈ 0)
        area = nb * lin_sel                                            # weight of each ring = pixels
        peak = np.nanmax(fi_b[lin_sel])                                # peak phase
        # largest phase jump between rings
        out["max_jump_rad"][k] = float(np.max(np.abs(np.angle(cv[1:] / cv[:-1])))) if len(cv) > 1 else 0.0
        out["mean_phase"][k] = np.nansum(fi_b[lin_sel] * area[lin_sel]) / area[lin_sel].sum()  # mean phase in the disc
        out["peak_phase"][k], out["dn_eff"][k] = peak, peak * cfg.lambda_um / (4 * np.pi * R * dx_um)  # peak and Δn_eff = φ_peak·λ/(4πR)
        out["shape_hw"][k] = out["mean_phase"][k] / peak if peak > 0 else np.nan      # peak ≤ 0: shape undefined
        r_peak = rb[lin_sel][np.nanargmax(fi_b[lin_sel])]                   # radius of the peak
        # previous phase criterion (diagnostic only): mean phase > 0, central peak, Δn_eff and shape in range
        physical = (out["mean_phase"][k] > 0 and r_peak < cfg.cls_central_peak_frac * R
                  and cfg.cls_dn_eff_range[0] <= out["dn_eff"][k] <= cfg.cls_dn_eff_range[1]
                  and cfg.cls_shape_range[0] <= out["shape_hw"][k] <= cfg.cls_shape_range[1])
        ambiguous = peak > np.pi and out["max_jump_rad"][k] > cfg.cls_max_jump_rad  # φ > π with large jumps: ambiguous
        sphere_phase[k] = physical and not ambiguous                   # previous phase criterion
    yx = np.stack([det["y_um"], det["x_um"]], 1)                  # centres [µm]
    # neighbour too close → 'close'
    category[(_edge_separation(yx, det["D_eq_um"] / 2) < cfg.cls_sep_min_um) & (category == "isolated")] = "close"
    # centre pixel
    iy, ix = (np.clip(np.round(v / dx_um).astype(int), 0, s - 1) for v, s in ((det["y_um"], H), (det["x_um"], W)))
    category[det["artifact_mask"][iy, ix]] = "artifact"        # centre in the artifact mask → 'artifact'
    # near the edge → 'border' (takes precedence)
    category[(yx < cfg.det_edge_um).any(1) | (yx > np.array([H, W]) * dx_um - cfg.det_edge_um).any(1)] = "border"
    return dict(det, category=category, sphere_phase=sphere_phase, **out)  # detection + categories + descriptors

def match_detections(detA: dict, detB: dict, tol_um: float) -> dict:
    """Greedy 1-to-1 matching by distance < tol_um between two detections. Expected chance matches (Poisson, uniform
    centres): N_A·N_B·π tol²/A (A = field area)."""
    a, b = (np.stack([d["y_um"], d["x_um"]], 1) for d in (detA, detB))  # centres (y, x) of each list
    match_pairs = []                                                    # pairs
    if len(a) and len(b):
        Dm = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))  # distance matrix
        ia, ib, ua, ub = *np.nonzero(Dm < tol_um), set(), set()   # pairs closer than tol
        for i, j in sorted(zip(ia, ib), key=lambda q: Dm[q]):     # from closest to farthest
            if i not in ua and j not in ub:                       # each particle in a single pair
                match_pairs.append((i, j)); ua.add(i); ub.add(j)
    p = np.array(match_pairs, int).reshape(-1, 2)                       # pairs as an array
    d = np.hypot(*(a[p[:, 0]] - b[p[:, 1]]).T) if len(p) else np.zeros(0)  # distance of each pair
    # matched indices, distances, counts and matches expected by chance
    return dict(i_A=p[:, 0], i_B=p[:, 1], dist_um=d, n_A=len(a), n_B=len(b), n_match=len(p),
                expected_by_chance=len(a) * len(b) * np.pi * tol_um ** 2 / detA.get("field_area_um2", np.inf))

# %% [markdown]

# ## 8. Metrology: fitting a sphere model to each particle

# **What it does.** `fit_particles` fits, in a patch around each 'isolated' or 'close' candidate, the measured complex
# field with that of a sphere seen through the microscope:

#     t(r) = b·e^{i(φ0 + g·(r − r_c))} · {1 + F⁻¹[P_s · H_Δz · ΔF_sphere](r)}

# - ΔF_sphere = F[e^{iφ_s} − 1], with φ_s = (4π/λ)Δn√(R² − |r − r0|²): projection phase of a sphere (M18);

# - P_s = actual synthetic aperture (the k-space coverage from §5) sampled on the patch grid;

# - H_Δz = angular-spectrum propagator in the medium (residual defocus Δz, R15);

# - b·e^{i(φ0 + g·(r − r_c))} = complex background with a linear tilt.

# Free parameters: centre (y0, x0), R, Δn, b, φ0, the tilt g (2 components) and Δz. Returns R, Δn, Δz, χ²_red, their
# uncertainties and a flag per particle.

# **Why the complex field and not the phase.** The reconstruction is the field coherently filtered by the synthetic
# aperture: filtering the PHASE with a PSF gives a biased result when φ ~ 1-3 rad. Moreover, the complex field does not
# need unwrapping (with Δn = 0.046 and R > 3.4 µm the peak phase exceeds π).

# **Details.**
# - ΔF comes from the analytic Hankel transform (Gauss-Legendre quadrature in r = R sinθ): no aliasing from the edge.
#   The centre enters as a phase ramp e^{−2πi k·r0}.

# - Covariance = (JᵀJ)⁻¹·χ²_red/η, with η = fraction of the patch's k-space inside P_s, because the noise is confined to
#   that band (without the 1/η factor the 95 % CI covered only 55 % of the cases).

# - Total uncertainty: u_R = u_statistical ⊕ `met_u_sys_R_um` ⊕ (dR/dh)·u(h); likewise for Δn.

# - **R_V** = [3λ∫φ dA/(8π²Δn)]^{1/3}: volume-equivalent radius, independent of the shape fit, computed with the
#   hypothesis Δn values (`met_dn_hypotheses`) and not with the fitted one. It serves as a check.

# - The fit starts twice, with Δz = ±1 µm (rings of opposite sign), and keeps the better one: the amplitude fixes
#   the sign.

# **Sphere / non-sphere decision (`reclassify`)**, on the fitted isolated and close candidates, by precedence:
# 1. 'not_sphere' if the fit did not converge;

# 2. 'not_sphere' if the peak phase of the fitted sphere φ_fit = 4πΔn·R/λ < `cls_min_phase_rad` (no object: noise or
#    halo);

# 3. 'small' if R < `cls_R_min_um` (declared lower bound: **the R statistics are truncated at R_min**);

# 4. 'dn_low' if Δn < `cls_dn_fit_range`[0] (real object, but with degenerate R and Δn: its R is not reliable);

# 5. 'strong' if Δn > `cls_dn_fit_range`[1] (contrast incompatible with PA-12 in DMSO; counted separately).

# The rest remain 'isolated' or 'close'. Those with a parameter at a bound keep their category and carry flag 2.
# **Flag** (sum of bits): 1 did not converge, 2 some parameter at a bound, 4 not fitted, 8 patch cut by the border,
# 16 neighbour closer than `cls_sep_min_um`. Only 'isolated' with flag 0 enter the statistics (§9).

# %%
def _sphere_spectrum(R, dn, k, nodes, lambda_um, derivatives=False):
    """ΔF(k) = 2πR² ∫₀^{π/2} (e^{i c R cosθ} − 1) J0(2π k R sinθ) sinθ cosθ dθ, c = 4πΔn/λ: order-0 Hankel transform of
    e^{iφ_s} − 1 for a sphere of radius R [µm] at each |k| [cycles/µm]. Most expensive part of the model. With
    `derivatives` it also returns ∂ΔF/∂R and ∂ΔF/∂Δn."""
    th, w = nodes                                                 # Gauss-Legendre nodes and weights in θ
    sin, cos = np.sin(th), np.cos(th)
    c, area = 4 * np.pi * dn / lambda_um, 2 * np.pi * R ** 2
    wave = np.exp(1j * c * R * cos)                               # e^{iφ_s} along the radius
    arg = 2 * np.pi * k[:, None] * R * sin[None]
    j0, base = special.j0(arg), sin * cos * w
    dF = area * (j0 @ ((wave - 1) * base))
    if not derivatives:
        return dF
    dF_dn = area * (j0 @ (1j * 4 * np.pi / lambda_um * R * cos * wave * base))
    dF_R = 2 * dF / R + area * (j0 @ (1j * c * cos * wave * base) - 2 * np.pi * k * (special.j1(arg) @ (sin * (wave - 1) * base)))
    return dF, dF_R, dF_dn

def _sphere_field(p, kk, kr, pupil, yy, xx, cfg, nodes, jacobian=False):
    """Model field (n×n) for p = (y0, x0, R, Δn, b, φ0, gy, gx, Δz) [µm, rad/µm]: `_sphere_spectrum` filtered by the
    aperture. With `jacobian` it returns (field, its nine analytic partial derivatives, shape (9, n, n))."""
    y0, x0, R, dn, b, f0, gy, gx, dz = p                          # parameters
    k = kr[pupil]                                                 # |k| inside the aperture
    ku, inv = np.unique(k, return_inverse=True)                   # the grid repeats each |k| about 8 times
    spectra = _sphere_spectrum(R, dn, ku, nodes, cfg.lambda_um, jacobian)
    kz = np.sqrt(np.maximum((cfg.n_medium / cfg.lambda_um) ** 2 - k ** 2, 0)) - cfg.n_medium / cfg.lambda_um  # kz − n/λ (defocus)
    ky, kx = kk[0][pupil], kk[1][pupil]
    ramp = np.exp(2j * np.pi * (dz * kz - ky * y0 - kx * x0)) / (yy[1, 0] - yy[0, 0]) ** 2   # defocus × centre ramp
    background = b * np.exp(1j * (f0 + gy * yy + gx * xx))        # tilted background
    if not jacobian:
        S = np.zeros(kr.shape, complex)
        S[pupil] = spectra[inv] * ramp
        return background * (1 + np.fft.ifft2(S))                 # field = background × (1 + scattering)
    F, F_R, F_dn = (a[inv] * ramp for a in spectra)
    S = np.zeros((6, *kr.shape), complex)                         # ΔF and its derivatives in y0, x0, R, Δn and Δz
    S[:, pupil] = np.stack([F, -2j * np.pi * ky * F, -2j * np.pi * kx * F, F_R, F_dn, 2j * np.pi * kz * F])
    f = background * np.fft.ifft2(S)
    M = background + f[0]
    return M, np.stack([f[1], f[2], f[3], f[4], M / b, 1j * M, 1j * yy * M, 1j * xx * M, f[5]])

def _patch_grid(n, dx_um, cfg):
    """Frequencies (kk, |k|), centred coordinates (yy, xx) [µm] and Gauss-Legendre nodes in θ ∈ [0, π/2]."""
    f = np.fft.fftfreq(n, dx_um)                                  # frequencies [cycles/µm]
    kk = np.meshgrid(f, f, indexing="ij")                         # (ky, kx)
    th, w = np.polynomial.legendre.leggauss(cfg.met_n_quadrature)  # Gauss-Legendre on [−1, 1]
    # |k|, centred coordinates [µm] and nodes mapped to [0, π/2]
    return kk, np.hypot(*kk), *((np.indices((n, n)) - n // 2) * dx_um), (np.pi / 4 * (th + 1), np.pi / 4 * w)

def _fit_one(p_obj, weight, dx_um, pupil, p0, cfg, sigma):
    """Least squares (least_squares, TRF) on the complex patch; residuals = weight·[Re, Im](data − model)/σ.
    `pupil` = synthetic aperture (bool n×n) on the np.fft.fftfreq(n, dx_um) grid."""
    n = p_obj.shape[0]                                            # patch side
    kk, kr, yy, xx, nodes = _patch_grid(n, dx_um, cfg)               # grids
    # free parameters among (y0, x0, R, Δn, b, φ0, gy, gx, Δz)
    free = np.array([True, True, True, cfg.met_dn_free, True, True, cfg.met_fit_plane, cfg.met_fit_plane, cfg.met_fit_dz])
    fixed_vals, m = np.asarray(p0, float), weight > 0                     # initial or fixed values; pixels with weight
    def full_params(q):
        """Vector of 9 parameters: the fixed ones + the free ones q (for fitting with some parameters frozen)."""
        p = fixed_vals.copy(); p[free] = q                             # fixed + free ones replaced
        return p
    scale = weight[m] / sigma
    def resid(q):
        """Residuals (real and imaginary parts) between the measured patch and the sphere model, weighted by 1/σ."""
        d = (p_obj - _sphere_field(full_params(q), kk, kr, pupil, yy, xx, cfg, nodes))[m] * scale
        return np.concatenate([d.real, d.imag])                   # real and imaginary parts
    def jac(q):
        """Analytic Jacobian of `resid` with respect to the free parameters."""
        D = -_sphere_field(full_params(q), kk, kr, pupil, yy, xx, cfg, nodes, jacobian=True)[1][free][:, m] * scale
        return np.concatenate([D.real, D.imag], 1).T
    c, dc = n * dx_um / 2, cfg.met_center_margin_um               # patch centre and margin [µm]
    # lower bounds
    lo = np.array([c - dc, c - dc, cfg.met_R_bounds_um[0], cfg.met_dn_bounds[0], 0, -np.inf, -np.inf, -np.inf, -cfg.met_dz_max_um])
    # upper bounds
    hi = np.array([c + dc, c + dc, cfg.met_R_bounds_um[1], cfg.met_dn_bounds[1], np.inf, np.inf, np.inf, np.inf, cfg.met_dz_max_um])
    q0, eps = fixed_vals[free].copy(), 1e-9                          # seed strictly inside the bounds
    q0, best_fit = np.clip(q0, lo[free] + eps, hi[free] - eps), None  # clip the seed to the bounds
    for s in ((1, -1) if cfg.met_fit_dz else (0,)):        # seeds Δz = ±dz0: rings of opposite sign
        if cfg.met_fit_dz:                                    # if Δz is fitted
            q0[-1] = s * cfg.met_dz_seed_um                    # Δz seed
        # nonlinear fit (trust region reflective)
        r = optimize.least_squares(resid, q0.copy(), jac, bounds=(lo[free], hi[free]), x_scale="jac", method="trf")
        best_fit = r if best_fit is None or r.cost < best_fit.cost else best_fit  # keep the one with the lowest cost
    J, chi2 = best_fit.jac, 2 * best_fit.cost / max(2 * m.sum() - free.sum(), 1)  # Jacobian and χ²_red
    eta = pupil.mean()                  # white noise ONLY inside the synthetic pupil (fraction η): (JᵀJ)⁻¹ inflated by 1/η
    JtJ_inv = np.linalg.pinv(J.T @ J) / eta                       # covariance inflated by 1/η
    p, u = full_params(best_fit.x), np.zeros(9)                         # full parameters
    u[free] = np.sqrt(np.maximum(np.diag(JtJ_inv) * chi2, 0))    # u = √(diag·χ²_red)
    u_R_dn = 0.0                                                  # uncertainty of R due to the fixed Δn
    if not cfg.met_dn_free:  # GUM: δq = −(JᵀJ)⁻¹Jᵀ(∂r/∂Δn)·u(Δn) (linear sensitivity of the optimum to the fixed Δn)
        h = cfg.met_rel_step_dn * max(fixed_vals[3], 1e-3)              # derivative step
        fixed_vals[3] += h                                              # Δn + h
        Jdn = (resid(best_fit.x) - best_fit.fun) / h                    # numerical derivative ∂r/∂Δn
        fixed_vals[3] -= h                                              # restore Δn
        u_R_dn = abs((eta * JtJ_inv @ J.T @ Jdn)[2]) * cfg.met_u_dn    # index 2 = R (y0, x0, R always free)
    names = np.array(["y0", "x0", "R", "dn", "b", "phi0", "gy", "gx", "dz"])[free]  # names of the free ones
    # parameters stuck at a bound
    in_bound = ",".join(names[np.isclose(best_fit.x, lo[free], atol=1e-6) | np.isclose(best_fit.x, hi[free], atol=1e-6)])
    return p, u, chi2, u_R_dn, bool(best_fit.success), in_bound       # parameters, u, χ²_red, u of R from Δn, converged, at bound

def _unwrapped_phase(q, r_px, valid):
    """Phase of the complex patch q [rad], unwrapped against its azimuthal profile (rings of 1 px in r_px over the `valid`
    pixels, unwrapped from the outside in, where the background is flat)."""
    ib = r_px.astype(int)                                         # ring of each pixel
    nb = np.bincount(ib.ravel(), valid.ravel())                   # valid pixels per ring
    cq = (np.bincount(ib.ravel(), (q.real * valid).ravel()) + 1j * np.bincount(ib.ravel(), (q.imag * valid).ravel())) / np.maximum(nb, 1)
    val = np.flatnonzero(nb > 0)                                  # rings with data
    rad_profile = np.interp(np.arange(len(cq)), val, np.unwrap(np.angle(cq[val])[::-1])[::-1])
    psi = np.angle(q)                                             # wrapped phase of each pixel
    return psi + 2 * np.pi * np.round((rad_profile[ib] - psi) / (2 * np.pi))

def _aperture_on_patch(n, dx_um, na_synth, coverage, cfg):
    """Synthetic aperture P_s (bool) on the FFT grid of a patch of side n: the actual k-space `coverage` sampled on that
    grid or, without it, a circle of radius NA_synth/λ."""
    f = np.fft.fftfreq(n, dx_um)                                  # patch frequencies [cycles/µm]
    if coverage is None:
        return np.hypot(*np.meshgrid(f, f, indexing="ij")) <= na_synth / cfg.lambda_um
    iy, ix = (np.round(f * N * dx_um).astype(int) % N for N in np.shape(coverage))  # patch grid → coverage grid
    return np.asarray(coverage, bool)[np.ix_(iy, ix)]

def _particle_patch(obj, seg_labels, k, yc, xc, n, dz_um, dil, dx_um, cfg):
    """Refocused n×n patch around candidate k (centre [px]) and its weights: 0 on the other candidates (dilated by `dil`
    [px]) and outside the field, 1 elsewhere. Returns (patch, weight, i0, j0, whether the patch fits in the field)."""
    P, i0, j0, complete = _focused_patch(obj, yc, xc, n, dz_um, dx_um, cfg)
    lab = _patch(seg_labels, yc, xc, n)[0]                        # patch labels
    weight = (~ndimage.binary_dilation((lab > 0) & (lab != k + 1), iterations=dil)).astype(float)
    if not complete:
        I, J = np.indices((n, n))
        weight *= (I + i0 >= 0) & (I + i0 < obj.shape[0]) & (J + j0 >= 0) & (J + j0 < obj.shape[1])
    return P, weight, i0, j0, complete

def _fit_task(args):
    """Worker (module-level function, picklable for processes): fit + R_V of one particle."""
    p_obj, weight, dx_um, pupil, res_um, R_eq, p0, cfg, sigma, complete, i0, j0, dz_focus = args  # arguments
    p, u, chi2, u_R_dn, conv, bound = _fit_one(p_obj, weight, dx_um, pupil, p0, cfg, sigma)  # fit
    n = p_obj.shape[0]                                            # patch side
    r = np.hypot(*(np.indices((n, n)) * dx_um - np.array(p[:2])[:, None, None]))  # distance to the fitted centre [µm]
    r_int = max(p[2], R_eq) + cfg.met_r_int_extra_res * res_um    # integration radius
    ring_mask = (r > r_int) & (r <= r_int + cfg.cls_ring_um) & (weight > 0)  # outer reference ring
    # field relative to the ring background
    q = (p_obj / (np.median(p_obj[ring_mask].real) + 1j * np.median(p_obj[ring_mask].imag)) if ring_mask.any() else p_obj) * (weight > 0)
    psi = _unwrapped_phase(q, r / dx_um, weight > 0)              # phase unwrapped from the outside in
    I_phi = psi[(r <= r_int) & (weight > 0)].sum() * dx_um ** 2      # ∫φ dA [rad µm²]
    # R_V with each hypothesis Δn
    R_V = [np.cbrt(3 * cfg.lambda_um * I_phi / (8 * np.pi ** 2 * dn)) for dn in cfg.met_dn_hypotheses]
    band = (0 if conv else 1) | (2 if bound else 0) | (0 if complete else 8)  # flag: 1 did not converge, 2 at bound, 8 patch cut
    u_dn = u[3] if cfg.met_dn_free else cfg.met_u_dn             # u(Δn): from the fit or the fixed one
    uRs, udns = cfg.met_dRdh_um_mm * cfg.met_u_h_mm, cfg.met_ddndh_mm * cfg.met_u_h_mm           # u(h) → R, Δn
    # values in the order of `entry_keys` in fit_particles (total u_R = statistical ⊕ systematic ⊕ u(h)), flag, bound
    return (p[2], np.sqrt(u[2] ** 2 + cfg.met_u_sys_R_um ** 2 + uRs ** 2), u[2], u_R_dn, p[3],
            np.sqrt(u_dn ** 2 + cfg.met_u_sys_dn ** 2 + udns ** 2), 2 * p[2], chi2,
            R_V[0], R_V[1], p[0] + i0 * dx_um, p[1] + j0 * dx_um, p[8] + dz_focus, u_dn), band, bound

def fit_particles(obj, det, dx_um, na_synth, cfg: Config, indices=None, coverage=None) -> dict:
    """Per-patch fit of `indices` (by default category ∈ {isolated, close}). `coverage` (bool, shape of obj, FFT grid):
    actual synthetic aperture, sampled on each patch's grid as P_s and for η; without it, an NA_synth circle. Weights: 0 on
    pixels of OTHER candidates (dilated by one resolution element) and outside the field; σ = global σ_MAD of the complex
    field (only scales χ²_red). Returns arrays (NaN if not fitted): R_um, u_R_um (stat. ⊕ syst. ⊕ u(h)), u_R_est_um,
    u_R_dn_um, dn, u_dn, h_um = 2R, chi2_red, R_V_um, R_V_alt_um, y0_um, x0_um, dz_um, sep_um and flag (bits: 1 did not
    converge, 2 at bound, 4 not fitted, 8 patch cut, 16 neighbour closer than sep_min)."""
    n_c = len(det["y_um"])                                        # candidates
    if indices is None:                                           # by default
        indices = np.nonzero(np.isin(det.get("category", np.full(n_c, "isolated")), ["isolated", "close"]))[0]  # isolated and close
    res_um = cfg.lambda_um / (2 * na_synth)                        # resolution λ/2NA_synth [µm]
    res_px, et = res_um / dx_um, det["seg_labels"]                 # resolution [px] and labels
    dil = max(int(round(res_px)), 1)                              # dilation by one resolution element
    # background: no candidates, no artifacts and far from all of them
    background = (et == 0) & ~det["artifact_mask"] & ~ndimage.binary_dilation(et > 0, iterations=dil)
    # high-pass of the field
    hp = obj - ndimage.gaussian_filter(obj.real, 2 * res_px) - 1j * ndimage.gaussian_filter(obj.imag, 2 * res_px)
    # σ = MAD of the field in the background (scale of χ²_red)
    sigma = float(np.mean([_mad(hp.real[background]), _mad(hp.imag[background])])) if background.any() else 1.0
    entry_keys = ("R_um", "u_R_um", "u_R_est_um", "u_R_dn_um", "dn", "u_dn", "h_um", "chi2_red", "R_V_um", "R_V_alt_um",  # results
              "y0_um", "x0_um", "dz_um", "u_dn_est")
    out = {k: np.full(n_c, np.nan) for k in entry_keys}               # NaN until fitted
    # flag 4 (not fitted) until fitted
    out["flag"], out["param_at_bound"] = np.full(n_c, 4, int), np.full(n_c, "", dtype=object)
    def prepare(k):                                               # patch, weights and seed (main thread: cheap)
        """Refocused patch, weights (neighbours excluded) and initial fit values for candidate k."""
        D = det["D_eq_um"][k]                                     # diameter from the detection
        n = int(np.ceil(max(cfg.met_side_min_um, cfg.met_side_fac * D) / dx_um / 2) * 2)  # patch side [px], even
        yc, xc = det["y_um"][k] / dx_um, det["x_um"][k] / dx_um   # centre [px]
        dzf = float(det.get("dz_focus_um", np.zeros(n_c))[k])        # refocus from §7: the fit only searches the residual Δz
        p_obj, weight, i0, j0, complete = _particle_patch(obj, et, k, yc, xc, n, dzf, dil, dx_um, cfg)  # refocused patch and weights
        f = p_obj[weight > 0]                                       # weighted values
        # initial Δn: the fixed one, or the classification's Δn_eff clipped to the bounds
        dn0 = cfg.met_dn_fixed if not cfg.met_dn_free else np.clip(np.nan_to_num(
            det.get("dn_eff", np.full(n_c, cfg.met_dn_fixed))[k], nan=cfg.met_dn_fixed), *cfg.met_dn_bounds)
        # seed: centre, R = D/2, Δn, b, mean φ0, no tilt and no Δz
        p0 = [(yc - i0) * dx_um, (xc - j0) * dx_um, D / 2, dn0, np.median(np.abs(f)), np.angle(np.mean(f / np.abs(f))), 0, 0, 0]
        return p_obj, weight, dx_um, _aperture_on_patch(n, dx_um, na_synth, coverage, cfg), res_um, D / 2, p0, cfg, sigma, complete, i0, j0, dzf  # arguments of `_fit_task`
    parallel = cfg.met_parallel == "processes"
    with ProcessPoolExecutor(cfg.met_n_threads or os.cpu_count()) if parallel else contextlib.nullcontext() as ex:
        results = ex.map(_fit_task, map(prepare, indices), chunksize=cfg.met_chunksize) if parallel else map(_fit_task, map(prepare, indices))
        for k, (vals, band, bound) in zip(indices, results):        # one fit per candidate
            for c, v in zip(entry_keys, vals):                        # store the values
                out[c][k] = v
            out["flag"][k], out["param_at_bound"][k] = band, bound  # flag and parameters at bound
    # post-fit separation with the fitted R (the D_eq of the half-maximum mask underestimates the size of touching pairs)
    fin = lambda a, b: np.where(np.isfinite(a), a, b)             # fitted value or the detection one
    # separation with the fitted R
    out["sep_um"] = _edge_separation(np.stack([fin(out["y0_um"], det["y_um"]), fin(out["x0_um"], det["x_um"])], 1),
                               fin(out["R_um"], det["D_eq_um"] / 2))
    out["flag"] |= np.where(out["sep_um"] < cfg.cls_sep_min_um, 16, 0)  # flag 16 if closer than sep_min
    out["sigma_field"] = sigma                                    # σ used
    out["dz_focus_um"] = np.asarray(det.get("dz_focus_um", np.zeros(n_c)), float)  # focus Δz from §7
    return out

def reclassify(cls: dict, aj: dict, cfg: Config) -> dict:
    """Final category of each 'isolated' or 'close' candidate according to its FIT (§8). The first rule that holds applies:
    1. 'not_sphere': the fit did not converge, or φ_fit = 4πΔn·R/λ < cls_min_phase_rad (no contrast: noise or halo);
    2. 'negative': the measured phase at the centre is below that of the medium. The particles have a higher index than the
       medium, so this is something else (angular debris in the measured fields). Its phase is wrapped, and without this rule
       the fit returns a sphere of R·Δn ≈ 0.21 µm with χ²_red ≈ 100, which can fall inside the Δn window;
    3. 'small': R < cls_R_min_um;
    4. 'dn_low': Δn < cls_dn_fit_range[0] (object with contrast, but R and Δn degenerate: its R is not reliable);
    5. 'strong': Δn > cls_dn_fit_range[1] (contrast much larger than that of PA-12 in DMSO: aggregate, another material,
       bubble or sphere outside the projection regime). It does not enter the statistics; it is counted separately for
       review.
    Those that meet no rule keep their category; so do those with a parameter at a bound (with flag 2).
    About R_min: it was set on one measured dataset and checked on a field of another. With Δn inside the window, the R
    histogram has a valley between ~1.0 and 1.5 µm separating a small-particle population (abundant and CONFIRMED by the
    checkerboard halves: real objects, but not PA-12) from the PA-12 one; moreover, with R ≲ resolution
    (λ/2NA_synth ≈ 0.63 µm) R and Δn become degenerate. The R statistics are TRUNCATED at R_min (this must be stated when
    reporting results).
    Returns the `classify` dict with `category` (new), `reason`, `geometric_category` (the previous one) and
    `fitted_phase_rad`."""
    category = np.asarray(cls["category"]).astype("U16")                # copy; 16 characters, or longer names are cut
    reason = np.full(len(category), "", dtype=object)                # reason for each change
    cand = np.isin(category, ["isolated", "close"]) & ~(aj["flag"] & 4).astype(bool)  # fitted isolated and close candidates
    # Why φ_fit and not Δn to decide whether there is an object: the data fix the peak phase φ_fit = 4πΔn·R/λ, but R and Δn
    # SEPARATELY are degenerate (measured data: fixing Δn does not change χ²_red, and the R of strong particles ranged from
    # 0.8 to 4.2 µm with Δn between 0.012 and 0.13). The previous cut Δn < 0.015 discarded real particles fitted with a large
    # R and a small Δn; they now end up as 'dn_low' (real object with unreliable R: excluded from the R statistics, counted
    # separately).
    phi = 4 * np.pi * aj["dn"] * aj["R_um"] / cfg.lambda_um       # peak phase of the fitted sphere
    # rules in order of precedence: (mask, new category, reason)
    rules = [((aj["flag"] & 1).astype(bool), "not_sphere", "did not converge"),
              (phi < cfg.cls_min_phase_rad, "not_sphere", f"φ_fit < {cfg.cls_min_phase_rad} rad (no contrast)"),
              (np.nan_to_num(cls.get("peak_phase", np.zeros(len(category)))) < 0, "negative", "phase below the medium"),
              (aj["R_um"] < cfg.cls_R_min_um, "small", f"R < {cfg.cls_R_min_um} µm"),
              (aj["dn"] < cfg.cls_dn_fit_range[0], "dn_low", f"Δn < {cfg.cls_dn_fit_range[0]} (R-Δn degenerate)"),
              (aj["dn"] > cfg.cls_dn_fit_range[1], "strong", f"Δn > {cfg.cls_dn_fit_range[1]}")]
    free = cand.copy()                                           # candidates with no rule applied yet
    for m, c, txt in rules:                                    # the first rule that holds
        m = free & np.nan_to_num(m, nan=False).astype(bool)      # meets this rule and is still free
        category[m], reason[m], free = c, txt, free & ~m           # assign the category and remove it from the list
    # result: new categories, reasons and previous geometric category
    return dict(cls, category=category, reason=reason, geometric_category=cls["category"], fitted_phase_rad=phi)

# %% [markdown]
# ## 9. Population statistics (only 'isolated' particles with flag 0)

# **What it does.** `statistics` summarises the distribution of the diameter D = 2R:
# 1. *Outliers, with a criterion fixed in advance:* a particle is discarded if M_i = 0.6745(x_i − median)/MAD > 3.5, with
#    x = ln χ²_red (IH93), only on the side of the worse fits. The criterion looks at fit quality and not at R, so as not to
#    trim the real tail of a polydisperse sample; the logarithm makes χ² nearly symmetric.

# 2. *Distribution by maximum likelihood, without a histogram:* normal with individual errors, D_i ~ N(μ, s² + σ_i²), which
#    separates the intrinsic spread s from the measurement error σ_i; and lognormal. They are compared with ΔAIC.

# 3. *Uncertainties:* 95 % CI by percentile bootstrap (fixed seed). The shared systematic 2·(`met_u_sys_R_um` ⊕ dR/dh·u(h)),
#    which does not decrease when averaging over particles, is added in quadrature to the uncertainty of the mean.

# 4. *Comparison with the nominal value:* z = (D̂ − D_nom)/√(u² + u_nom²).

# **Why.** The size spread is real (1-10 µm): the population is compared, not individual particles.

# %%
def _mle_normal(D, s_i, n_iter):
    """Vectorised MLE (rows = resamples) of D_i ~ N(μ, s² + σ_i²): μ in closed form given s²; s² by Fisher scoring
    s² ← s² + Σ(w²r² − w)/Σw², w = 1/(s² + σ_i²)."""
    D, s_i = np.atleast_2d(D), np.atleast_2d(s_i)                 # as matrices: rows = resamples
    s2 = np.var(D, 1, keepdims=True)                              # initial s² = variance of the data
    for it in range(n_iter + 1):                                   # the last pass only evaluates the final μ and w
        w = 1 / (s2 + s_i ** 2)                                   # weights 1/(s² + σ_i²)
        mu = (w * D).sum(1, keepdims=True) / w.sum(1, keepdims=True)  # μ = weighted mean
        if it < n_iter:                                           # every pass except the last
            # Fisher scoring step for s² (non-negative)
            s2 = np.maximum(s2 + ((w * (D - mu)) ** 2 - w).sum(1, keepdims=True) / (w ** 2).sum(1, keepdims=True), 0)
    # μ, s and log-likelihood of each row
    return mu[:, 0], np.sqrt(s2[:, 0]), (-0.5 * (np.log(2 * np.pi / w) + w * (D - mu) ** 2)).sum(1)

def statistics(R_um, u_R_um, cfg: Config, chi2_red=None, u_sys_R_um=0.0) -> dict:
    """Statistics of D = 2R [µm] with a priori exclusion by χ²_red. `u_R_um` = STATISTICAL u per particle; `u_sys_R_um` =
    shared systematic (reconstruction ⊕ u(h)), which does not average out: it is added in quadrature to u(D̄) and widens the CI.
    `used_sel` = mask (over the input) of the particles kept after the χ² exclusion (used by §12b)."""
    R, uR = np.asarray(R_um, float), np.asarray(u_R_um, float)    # radii and their u
    c2 = np.full(R.shape, 1.0) if chi2_red is None else np.asarray(chi2_red, float)  # χ²_red (1 if not given)
    ok = np.isfinite(R) & np.isfinite(uR) & np.isfinite(c2) & (c2 > 0)  # finite values and χ² > 0
    lc = np.log(np.where(ok, c2, 1.0))                            # x = ln χ²_red
    s_ = _mad(lc[ok]) if ok.any() else 0.0                        # MAD of x
    M = (lc - np.median(lc[ok])) / s_ if s_ > 0 else np.zeros_like(c2)       # = 0.6745(x − med)/MAD
    outlier = ok & (M > cfg.stat_M_outlier)                        # outlier: modified z > 3.5
    sel = ok & ~outlier                                           # the ones kept
    D, sD = 2 * R[sel], 2 * uR[sel]                               # diameters and their u
    # counts and mask of the used particles
    base = dict(N_total=int(ok.sum()), N_outlier=int(outlier.sum()), N_used=int(sel.sum()), used_sel=sel)
    if sel.sum() < 3:                                             # with fewer than 3 there are no statistics
        return dict(base, warning=f"N = {sel.sum()}: statistics undefined")
    mu, s, lnLn = (v[0] for v in _mle_normal(D, sD, cfg.stat_it_mle))  # normal MLE with individual errors
    lD, slD = np.log(D), sD / D                                   # the same in log D (lognormal)
    ml, sl, lnL_l = (v[0] for v in _mle_normal(lD, slD, cfg.stat_it_mle))  # lognormal MLE
    lnL_l -= lD.sum()                                              # Jacobian d lnD/dD
    rng = np.random.default_rng(cfg.stat_seed)                  # bootstrap with fixed seed
    ib = rng.integers(0, len(D), (cfg.stat_n_bootstrap, len(D)))   # resampling indices (replicas × N)
    bmu, bs, _ = _mle_normal(D[ib], sD[ib], cfg.stat_it_mle)       # bootstrap of the normal
    bml, bsl, _ = _mle_normal(lD[ib], slD[ib], cfg.stat_it_mle)    # bootstrap of the lognormal
    ic = lambda v: np.percentile(v, [2.5, 97.5])                  # 95 % percentile CI
    u_mu = float(np.hypot(np.std(bmu), 2 * u_sys_R_um))                  # bootstrap ⊕ shared systematic
    iqr = np.subtract(*np.percentile(D, [75, 25]))                # interquartile range
    nb = max(int(np.ceil(np.ptp(D) / (2 * iqr / len(D) ** (1 / 3)))), 3) if iqr > 0 else 5   # Freedman-Diaconis
    lo, hi, us = *ic(bmu), 1.96 * 2 * u_sys_R_um                         # percentile CI widened by the systematic
    # Result: mean with widened CI, intrinsic spread, median, lognormal, AIC of each model, z vs nominal and bins
    return dict(base, D_mean_um=float(mu), u_D_mean_um=u_mu, CI_D_mean_um=np.array([mu - np.hypot(mu - lo, us), mu + np.hypot(hi - mu, us)]),
                D_disp_um=float(s), CI_D_disp_um=ic(bs), D_median_um=float(np.median(D)), CI_D_median_um=ic(np.median(D[ib], 1)),
                logn_mu=float(ml), logn_s=float(sl), CI_logn_median_um=ic(np.exp(bml)), CI_logn_s=ic(bsl),
                AIC_normal=float(4 - 2 * lnLn), AIC_lognormal=float(4 - 2 * lnL_l), dAIC_logn_minus_normal=float(2 * (lnLn - lnL_l)),
                z_nominal=float((mu - cfg.stat_D_nom_um) / np.hypot(u_mu, cfg.stat_u_D_nom_um)),
                R_mean_um=float(mu / 2), u_R_mean_um=u_mu / 2, u_sys_D_um=2 * u_sys_R_um, bins_D_um=np.histogram_bin_edges(D, nb),
                D_mean_no_excl_um=float(_mle_normal(2 * R[ok], 2 * uR[ok], cfg.stat_it_mle)[0][0]))

# ---------- §9b shape of the R distribution: normal, lognormal and gamma TRUNCATED at R_min (used by F14 and M9) ----------
# Why truncated: `reclassify` (§8) removes those with R̂ < cls_R_min_um, so the sample is R̂ | R̂ ≥ R_min. A fit that
# ignores the cutoff (the one in `statistics`) biases the mean upwards and, moreover, the left cutoff gives ANY
# distribution an apparent positive skewness (sharp edge on the left, tail on the right): it favours the lognormal
# and the gamma even if the population is symmetric. The likelihood of each particle is then
#     p(R̂_i) = ∫ f(t; θ) N(R̂_i; t, u_i) dt / P_i,   P_i = ∫ f(t; θ) Φ((t − R_min)/u_i) dt
# (f = true population, N = measurement error of that particle, P_i = probability that it passes the cutoff).
# It is evaluated on a grid of t with the trapezoidal rule. Poisson is not fitted: it is a DISCRETE distribution of counts
# (the number of particles per bin or per area is Poisson, and is used that way in the density of §12b), not of a radius.
# These functions are not part of any cached stage: changing them does not force reconstructions to be redone.
R_MODELS = ("normal", "lognormal", "gamma")                      # models of the R population that are compared
N_MIN_SHAPE = 30                  # with fewer particles the truncated fit is not identified: the population can hide
                                  # almost all its mass below the cutoff (synthetic N = 6: gamma with 99 % below R_min)

def _R_density(dist_model, th, t):
    """Density of the true R population on the grid t [µm] (unnormalised: the caller normalises it).
    th in unbounded space: normal (μ, ln s), lognormal (μ_ln, ln σ_ln), gamma (ln k, ln θ)."""
    a, b = th                                                     # the two parameters
    if dist_model == "normal":                                        # N(μ, s²)
        return stats.norm.pdf(t, a, np.exp(b))
    if dist_model == "lognormal":                                     # ln R ~ N(μ_ln, σ_ln²)
        return stats.lognorm.pdf(t, np.exp(b), scale=np.exp(a))
    return stats.gamma.pdf(t, np.exp(a), scale=np.exp(b))         # gamma with shape k and scale θ

def _R_moments(dist_model, th):
    """Mean, median, mode and skewness g1 of the true population (before the cutoff and without measurement error)."""
    a, b = th                                                     # unbounded parameters
    if dist_model == "normal":                                        # symmetric: mean = median = mode, g1 = 0
        return a, a, a, 0.0
    if dist_model == "lognormal":                                     # μ_ln, σ_ln
        s2 = np.exp(b) ** 2                                       # σ_ln²
        return np.exp(a + s2 / 2), np.exp(a), np.exp(a - s2), (np.exp(s2) + 2) * np.sqrt(np.exp(s2) - 1)
    k, esc = np.exp(a), np.exp(b)                                 # shape and scale
    return k * esc, stats.gamma.median(k, scale=esc), max(k - 1, 0) * esc, 2 / np.sqrt(k)

def truncated_distributions(R_um, u_R_um, cfg: Config, R_min_um=None, R_nom_um=None, n_grid=2500):
    """Is the R population symmetric (normal) or skewed (lognormal, gamma)? Fits the three models by maximum
    likelihood with the cutoff R̂ ≥ R_min and the error of each particle (see the comment above) and compares them with ΔAIC
    and Akaike weights. Also: sample skewness g1 (95 % bootstrap CI) and observed fraction with R̂ ≤ R_nom
    (95 % Clopper-Pearson CI) against the fraction each model predicts with the same cutoff and the same error.
    With small N, |ΔAIC| < 2 does NOT distinguish models. Returns a dict (or a dict with 'warning' if N < N_MIN_SHAPE)."""
    R, u = np.asarray(R_um, float), np.asarray(u_R_um, float)     # radii and their statistical u
    ok = np.isfinite(R) & np.isfinite(u)                          # finite values only
    R, u = R[ok], u[ok]                                           # filtered
    R_min = cfg.cls_R_min_um if R_min_um is None else R_min_um    # declared cutoff (§8)
    R_nom = cfg.stat_D_nom_um / 2 if R_nom_um is None else R_nom_um   # nominal radius (D_nom/2)
    n = len(R)                                                    # particles
    if n < N_MIN_SHAPE:                                           # shape not identified with the cutoff (see N_MIN_SHAPE)
        return dict(n=n, warning=f"N = {n} < {N_MIN_SHAPE}: with the cutoff at R̂ ≥ {R_min:g} µm the population shape cannot\n"
                    "be determined (see the combined figure M9)", R_min_um=R_min, R_nom_um=R_nom)
    t = np.linspace(1e-3, max(3 * R.max(), R.max() + 8 * u.max()), n_grid)   # grid of true R [µm]
    dt = t[1] - t[0]                                              # grid step
    w = np.full(n_grid, dt); w[[0, -1]] = dt / 2                # trapezoidal weights
    u = np.maximum(u, 2 * dt)                                     # an error smaller than the step is not resolved on the grid
    K = stats.norm.pdf((R[:, None] - t[None, :]) / u[:, None]) / u[:, None]   # N(R̂_i; t, u_i): error kernel (N × T)
    S = stats.norm.cdf((t[None, :] - R_min) / u[:, None])         # P(R̂ ≥ R_min | t): probability of passing the cutoff
    C = stats.norm.cdf((R_nom - t[None, :]) / u[:, None]) - (1 - S)   # P(R_min ≤ R̂ ≤ R_nom | t)
    def f_norm(dist_model, th):                                       # normalised density on the grid
        f = np.nan_to_num(_R_density(dist_model, th, t))             # density (0 where undefined)
        Z = f @ w                                                 # integral over the grid
        return f / Z if Z > 0 else None                           # normalised (None if it vanishes)
    def neg_lnL(th, dist_model):                                    # −ln L of the truncated sample
        f = f_norm(dist_model, th)                                    # population
        if f is None:                                             # degenerate parameters
            return 1e300
        g, P = K @ (f * w), S @ (f * w)                           # observed density and probability of passing the cutoff
        if np.any(g <= 0) or np.any(P <= 0):                      # outside the support
            return 1e300
        return -float(np.sum(np.log(g) - np.log(P)))              # −ln L
    m_, s_ = R.mean(), max(R.std(ddof=1), 0.05)                   # sample moments (seeds)
    ml, sl = np.log(R).mean(), max(np.log(R).std(ddof=1), 0.02)   # moments of ln R
    seeds = dict(normal=[(m_, np.log(s_)), (m_ - s_, np.log(1.5 * s_))],   # two seeds per model: the moment one
                    lognormal=[(ml, np.log(sl)), (ml - sl, np.log(1.5 * sl))],  # and one shifted to the left (the cutoff
                    gamma=[(np.log(m_ ** 2 / s_ ** 2), np.log(s_ ** 2 / m_)),  # hid the left tail)
                           (np.log(max(m_ ** 2 / s_ ** 2 / 2, 0.5)), np.log(2 * s_ ** 2 / m_))])
    out = {}                                                      # result per model
    for dist_model in R_MODELS:                                      # each model
        fits_all = [optimize.minimize(neg_lnL, s0, args=(dist_model,), method="Nelder-Mead",   # fit from each seed
                                     options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000)) for s0 in seeds[dist_model]]
        o = min(fits_all, key=lambda q: q.fun)                     # the one with the highest likelihood
        f = f_norm(dist_model, o.x)                                   # fitted population on the grid
        P = S @ (f * w)                                           # probability that each particle passes the cutoff
        mean, median, mode, g1 = _R_moments(dist_model, o.x)       # moments of the true population
        out[dist_model] = dict(th=o.x, lnL=-float(o.fun), AIC=float(4 + 2 * o.fun), converged=bool(o.success),
                           mean_um=float(mean), median_um=float(median), mode_um=float(mode), skewness=float(g1),
                           frac_pop_below_nom=float((f * (t <= R_nom)) @ w),            # fraction of the POPULATION ≤ R_nom
                           frac_obs_below_nom=float(np.mean((C @ (f * w)) / P)),        # same, with the cutoff and the error
                           frac_pop_below_cutoff=float((f * (t < R_min)) @ w))            # fraction hidden by the cutoff
    a_min = min(q["AIC"] for q in out.values())                   # best AIC
    weights = {k: np.exp(-(q["AIC"] - a_min) / 2) for k, q in out.items()}   # unnormalised Akaike weights
    for k, q in out.items():                                      # ΔAIC and weight of each model
        q["dAIC"], q["weight"] = q["AIC"] - a_min, float(weights[k] / sum(weights.values()))
    rng = np.random.default_rng(cfg.stat_seed)                  # bootstrap with fixed seed
    ib = rng.integers(0, n, (cfg.stat_n_bootstrap, n))             # resamples
    with warnings.catch_warnings():                               # replicas with repeated values (small N) → NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        g1_b = stats.skew(R[ib], axis=1, bias=False)              # skewness of each replica
    k_nom = int(np.sum(R <= R_nom))                               # particles with R̂ ≤ R_nom
    ic_f = stats.binomtest(k_nom, n).proportion_ci(0.95, method="exact")   # Clopper-Pearson CI
    u_med = float(np.median(u))                                   # typical error (for the figure curves)
    xg = np.linspace(R_min, t[-1] / 2, 400)                       # R̂ axis for plotting
    Kg = stats.norm.pdf((xg[:, None] - t[None, :]) / u_med) / u_med   # kernel with the typical error
    Pg = stats.norm.cdf((t - R_min) / u_med)                      # probability of passing the cutoff with that error
    for q, dist_model in zip(out.values(), out):                      # OBSERVED density predicted by each model
        f = f_norm(dist_model, q["th"])                               # population
        q["curva"] = Kg @ (f * w) / ((Pg * f) @ w)                # convolved and truncated, integrates to 1 on [R_min, ∞)
    best_fit = min(out, key=lambda k: out[k]["AIC"])                 # preferred model
    return dict(n=n, R_min_um=R_min, R_nom_um=R_nom, models=out, best_fit=best_fit, xg_um=xg, u_typical_um=u_med,
                sample_skewness=float(stats.skew(R, bias=False)), CI_skewness=np.nanpercentile(g1_b, [2.5, 97.5]),
                n_below_nom=k_nom, frac_below_nom=k_nom / n, CI_frac_below_nom=np.array([ic_f.low, ic_f.high]))

def distributions_text(dt_):
    """One-line-per-model summary of `truncated_distributions` (for the console, the report and the figure)."""
    if "models" not in dt_:                                      # no fit
        return dt_.get("warning", "no shape fit")
    L = [f"Shape of R (truncated at R̂ ≥ {dt_['R_min_um']:g} µm, with per-particle error): N = {dt_['n']}, sample "
         f"skewness g1 = {dt_['sample_skewness']:.2f} [{dt_['CI_skewness'][0]:.2f}, {dt_['CI_skewness'][1]:.2f}], R̂ ≤ "
         f"{dt_['R_nom_um']:g} µm: {100 * dt_['frac_below_nom']:.0f} % [{100 * dt_['CI_frac_below_nom'][0]:.0f}, "
         f"{100 * dt_['CI_frac_below_nom'][1]:.0f}] (95 % CI)"]
    for k, q in dt_["models"].items():                           # one line per model
        L.append(f"  {k:9s} ΔAIC {q['dAIC']:5.1f}  weight {q['weight']:.2f}  population: mean {q['mean_um']:.2f}, median "
                 f"{q['median_um']:.2f}, mode {q['mode_um']:.2f} µm, g1 {q['skewness']:.2f}, below the cutoff "
                 f"{100 * q['frac_pop_below_cutoff']:.0f} %; predicts R̂ ≤ {dt_['R_nom_um']:g}: {100 * q['frac_obs_below_nom']:.0f} %"
                 + ("" if q["converged"] else "  (did not converge)"))
    return "\n".join(L)

# %% [markdown]
# ## 10. Validation

# In the real data there is no known ground truth: the only evidence that what is detected and measured is not a
# reconstruction artifact is that it repeats with disjoint subsets of the data (checkerboard halves and held-out LEDs). The
# synthetic gate tests the full pipeline where the truth is known. There are five tests:

# (i) **Synthetic gate** (`synthetic_gate`): the full pipeline on the VALIDATION set A' from the independent simulator (§13;
#     generated if missing: seed 23, h 99 mm, translation ±0.3 mm, rotation 0.5°, NA 0.071), compared with its truth: recall,
#     precision, bias of R and of Δn smaller than their uncertainty, and coverage of the 95 % CI. Set A (seed 7, nominal
#     geometry) does NOT serve as a test: it was used to fix the systematics and several options of §5.

# (ii) **Checkerboard** (`checkerboard_halves` + `checkerboard`): two reconstructions, both with ALL the bright-field LEDs and
#     with the dark field split by the parity of row + col (splitting the bright field too would leave a single bright-field
#     LED in one half). Detection runs on each; a particle is **confirmed** if it appears in both within < 1 µm. The R values
#     and the FRC between halves (1/7 threshold of Rosenthal & Henderson 2003) are also compared, on the shared k support.
#     The two reconstructions live in a separate cache stage: changing §7-§9 does not redo them.

# (iii) **Held-out LEDs** (`held_out`): 10 % of the LEDs are left out of EVERYTHING, including the geometry (which is
#     recalibrated without them); the forward model (§6) predicts their images and the χ²_red of held-out and used LEDs is
#     compared.

# (iv) **Consistency checks** (`consistency_checks`): sampling, NA and height within bounds, pupil overlap in k,
#     particles with phase > π, masked fraction, phase sign, and which quantities were fitted with which data.

# (v) **Multi-exposure** (`multiexposure`, only on synthetic set B, with two exposure times per LED): compares using a single
#     time per LED against the HDR fusion of §4.

# %%
def _accepted_idx(cls):
    """Indices of the accepted candidates: category 'isolated' or 'close' (after `reclassify`, if already applied)."""
    return np.flatnonzero(np.isin(cls["category"], ["isolated", "close"]))

def _frc(o1, o2, dx, cfg, mask=None):
    """FRC between two complex fields (high-pass, relative global phase removed, Hann, shared k support only).
    Returns (f [cycles/µm], FRC, cutoff f at 1/7)."""
    # complex high-pass
    hp = lambda o: o - (ndimage.gaussian_filter(o.real, cfg.val_frc_hp_um / dx) + 1j * ndimage.gaussian_filter(o.imag, cfg.val_frc_hp_um / dx))
    o1, o2 = hp(o1), hp(o2)                                       # on both fields
    o2 = o2 * np.exp(1j * np.angle(np.vdot(o2, o1)))             # removes the relative global phase
    w = np.outer(np.hanning(o1.shape[0]), np.hanning(o1.shape[1]))  # Hann window
    F1, F2 = np.fft.fft2(w * o1), np.fft.fft2(w * o2)             # spectra
    if mask is not None:                    # outside the shared support only the shared initialisation remains
        F1, F2 = F1 * mask, F2 * mask
    ky, kx = np.meshgrid(np.fft.fftfreq(o1.shape[0]), np.fft.fftfreq(o1.shape[1]), indexing="ij")  # frequencies
    rb = (np.hypot(ky, kx) * o1.shape[0]).astype(int).ravel()     # ring of each frequency
    num = np.bincount(rb, (F1 * np.conj(F2)).real.ravel())        # Σ F1·F2* per ring
    # normalisation √(Σ|F1|²·Σ|F2|²)
    den = np.sqrt(np.bincount(rb, (np.abs(F1) ** 2).ravel()) * np.bincount(rb, (np.abs(F2) ** 2).ravel()))
    n, s = o1.shape[0] // 2, cfg.val_frc_smoothing                # rings up to Nyquist; smoothing
    c = (num / np.maximum(den, 1e-30))[:n]                        # FRC per ring
    f = np.arange(n) / (o1.shape[0] * dx)                         # frequency of each ring [cycles/µm]
    above = ndimage.uniform_filter1d(c, s)[s:] >= cfg.val_frc_threshold  # rings with smoothed FRC ≥ threshold
    if not above.any():
        return f, c, float(f[s])
    i = int(np.argmax(above))                                     # first ring above the threshold
    below = np.flatnonzero(~above[i:])                            # and the first one that falls below it after that
    return f, c, float(f[s + (i + below[0] - 1 if len(below) else len(above) - 1)])  # cutoff frequency

def _detect_and_classify(r, cfg, exclude=None):
    """Detection (§7, according to `det_method`) + classification of a reconstruction r (validation by checkerboard halves)."""
    return classify(r["obj"], _detect(r["obj"], r["dx_hr_um"], cfg, exclude=exclude), r["dx_hr_um"], r["na_synth"], cfg)

def checkerboard_halves(stack, cfg, geo):
    """Checkerboard validation (§10 ii), expensive part: reconstructions of the two halves (all bright-field LEDs in both; dark
    field split by the parity of row + col). Cache stage SEPARATE from detection: changing §7-9 does not redo these
    two reconstructions (≈ 6 min per field)."""
    idx = np.arange(len(stack.row))                               # indices of all LEDs
    bf = _k_frames(cfg, geo, stack.row, stack.col)[1] < geo.na    # bright-field LEDs
    par = (stack.row + stack.col) % 2 == 0                         # parity of row + col
    halves = (idx[par | bf], idx[~par | bf])                     # A: even + all bright field; B: odd + all bright field
    out = dict(n_leds=[len(x) for x in halves], n_bf=int(bf.sum()))  # counts
    for k, m in zip("AB", halves):                               # each half
        r = reconstruct_dataset(stack, cfg, leds=m, geo=geo)       # reconstruction with the shared geometry
        # keeps only what `checkerboard` uses
        out[k] = dict(obj=r["obj"], dx_hr_um=r["dx_hr_um"], na_synth=r["na_synth"], coverage_k=r["coverage_k"],
                      history=r["history"][0])
    return out

def checkerboard(halves_res, cfg, exclude=None):
    """Checkerboard validation (§10 ii): detection, classification and fit in each half, matching (< val_tol_match_um),
    compatibility of R and FRC between halves. Matches expected by chance = N_A·N_B·π·tol²/A.
    `halves_res` = output of `checkerboard_halves`."""
    rA, rB = halves_res["A"], halves_res["B"]                                   # the two reconstructions
    cA, cB = (_detect_and_classify(r, cfg, exclude) for r in (rA, rB))     # detection and classification in each half
    aA, aB = _accepted_idx(cA), _accepted_idx(cB)                       # accepted
    # matches the accepted particles of A and B within < val_tol_match_um
    m = match_detections({k: cA[k][aA] if k != "field_area_um2" else cA[k] for k in ("y_um", "x_um", "field_area_um2")},
                     {k: cB[k][aB] for k in ("y_um", "x_um")}, cfg.val_tol_match_um)
    iA, iB = aA[m["i_A"]], aB[m["i_B"]]                           # matched indices
    # fits only the matched ones, in each half
    fA, fB = (fit_particles(r["obj"], c, r["dx_hr_um"], r["na_synth"], cfg, indices=i, coverage=r["coverage_k"])
              for r, c, i in ((rA, cA, iA), (rB, cB, iB)))
    dR = fA["R_um"][iA] - fB["R_um"][iB]                          # difference in R
    uc = np.hypot(np.hypot(fA["u_R_est_um"][iA], fA["u_R_dn_um"][iA]), np.hypot(fB["u_R_est_um"][iB], fB["u_R_dn_um"][iB]))  # combined statistical u (the systematics are common to both halves and cancel in dR)
    f, c, f17 = _frc(rA["obj"], rB["obj"], rA["dx_hr_um"], cfg, rA["coverage_k"] & rB["coverage_k"])  # FRC on the shared k support
    # results: counts, matches, chance level, compatible R, confirmed positions, FRC and reconstructions
    return dict(n_leds=halves_res["n_leds"], n_bf=halves_res["n_bf"], n_A=len(aA), n_B=len(aB), n_match=int(m["n_match"]),
                expected_by_chance=float(m["expected_by_chance"]), n_R_compat=int(np.sum(np.abs(dR) < cfg.val_k_compat_R * uc)),
                compat=np.abs(dR) < cfg.val_k_compat_R * uc, dR_um=dR, uc_um=uc,
                yx_conf=np.stack([(cA["y_um"][iA] + cB["y_um"][iB]) / 2, (cA["x_um"][iA] + cB["x_um"][iB]) / 2], 1).reshape(-1, 2),
                frc_f=f, frc=c, frc_cutoff_um_inv=f17, frc_expected_um_inv=min(rA["na_synth"], rB["na_synth"]) / cfg.lambda_um,
                history=[rA["history"], rB["history"]], obj_A=rA["obj"], obj_B=rB["obj"], dx_hr_um=rA["dx_hr_um"],
                yx_A=np.stack([cA["y_um"][aA], cA["x_um"][aA]], 1), yx_B=np.stack([cB["y_um"][aB], cB["x_um"][aB]], 1))

def held_out(stack, cfg, geo):
    """Held-out LED validation (§10 iii). Partition with a fixed seed (never the on-axis LED); held-out LEDs enter neither the
    geometry (if `val_held_out_recalibrate`) nor the reconstruction. χ²_red with the model's gain/background and, separately, fitted."""
    us, ret = held_out_partition(stack, cfg)                      # used/held-out partition
    g = prepare_geometry(stack, cfg, us) if cfg.val_held_out_recalibrate else geo  # geometry without the held-out LEDs
    res = reconstruct_dataset(stack, cfg, leds=us, geo=g)          # reconstruction with the used LEDs only
    # predicts all of them (except the transition LEDs)
    pr = predict_leds(res, stack, np.setdiff1d(np.r_[us, ret], res["transition_leds"]), cfg)
    k_ret, u_ = pr["idx"][~pr["used_flag"]], pr["used_flag"]              # held-out LEDs and mask of used ones
    # examples for F9: the held-out LED with the smallest sinθ and a typical one
    sel = [int(np.argmin(_k_frames(cfg, g, stack.row[k_ret], stack.col[k_ret])[1])),   # smallest sinθ (most signal)
           int(np.argsort(pr["chi2r_model"][~u_])[len(k_ret) // 2])]               # typical held-out LED (median χ²)
    j = [int(np.flatnonzero(pr["idx"] == k_ret[s])[0]) for s in sel]  # their position in the prediction
    med = lambda c, m: float(np.median(pr[c][m]))                 # median of a column over a group
    # χ²_red per LED, medians of used and held-out LEDs, examples and geometry
    return dict(idx=pr["idx"], used_flag=u_, chi2r=pr["chi2r_model"], chi2r_fitted=pr["chi2r_fitted"], row=stack.row[pr["idx"]],
                col=stack.col[pr["idx"]], chi2r_used_median=med("chi2r_model", u_), chi2r_held_out_median=med("chi2r_model", ~u_),
                chi2r_held_out_fitted_median=med("chi2r_fitted", ~u_),
                example_led=np.array([[stack.row[k_ret[s]], stack.col[k_ret[s]]] for s in sel]),
                example_measured=np.stack([stack.I[k_ret[s]] for s in sel]), example_predicted=pr["pred"][j],
                example_mask=np.stack([stack.mask[k_ret[s]] for s in sel]),
                geometry=dict(na=g.na, h_mm=-g.t_m[2] * 1e3), history=res["history"][0])

def _register(rec, view, dx, cfg):
    """Shift d [HR px] such that rec(i) ≈ view(i − d): correlation of the high-pass phase, sub-pixel parabolic peak."""
    def hp(o):
        """High-pass phase (removes the slow phase) to register the two checkerboard halves."""
        f, s = o / np.maximum(np.abs(o), 1e-12), cfg.val_registration_sigma_um / dx  # phasor and σ [px]
        # phase relative to the smoothed phasor
        p = np.angle(f * np.conj(ndimage.gaussian_filter(f.real, s) + 1j * ndimage.gaussian_filter(f.imag, s)))
        return p - p.mean()                                       # zero mean
    X = np.abs(np.fft.ifft2(np.fft.fft2(hp(rec)) * np.conj(np.fft.fft2(hp(view)))).real)  # cross-correlation via FFT
    i, j = np.unravel_index(np.argmax(X), X.shape)                # peak
    sub = lambda a, b, c: 0.0 if a - 2 * b + c == 0 else 0.5 * (a - c) / (a - 2 * b + c)  # sub-pixel shift from a parabola
    N, M = X.shape                                                # size
    # shift along each axis
    d = np.array([i + sub(X[i - 1, j], X[i, j], X[(i + 1) % N, j]), j + sub(X[i, j - 1], X[i, j], X[i, (j + 1) % M])])
    return np.where(d > np.array([N, M]) / 2, d - np.array([N, M]), d)  # signed shifts

def _compare_to_truth(res, cls, aj, data_path, sen, cfg):
    """Synthetic gate (§10 i): compares with truth.json/truth.npz from the simulator (§13, which uses nothing from the reconstructor)."""
    v, z = _json_load(os.path.join(data_path, "truth.json")), np.load(os.path.join(data_path, "truth.npz"))  # simulator truth
    obj, dx = res["obj"], res["dx_hr_um"]                         # reconstruction
    ov, n = z["obj_hr"], obj.shape[0]                             # true object and side length
    N = ov.shape[0]                                               # side length of the truth
    if N != n:                         # truth on another HR grid: Fourier cropping (N > n) or zero padding (N < n)
        F = np.fft.fftshift(np.fft.fft2(ov))      # (only the phase is used for registration: the amplitude scale is irrelevant)
        a = abs(N // 2 - n // 2)
        F = F[a:a + n, a:a + n] if N > n else np.pad(F, ((a, n - N - a), (a, n - N - a)))  # crops or pads the centred spectrum
        ov = np.fft.ifft2(np.fft.ifftshift(F))                    # back to real space
    dxv, d = float(z["dx_hr_um"]) * N / n, _register(obj, ov, dx, cfg)  # pixel of the truth and shift
    e = v["spheres"]                                              # true spheres
    # their centres in the reconstruction frame [µm]
    yx = np.stack([(np.array([s[c] for s in e]) / dxv + n / 2 + d[i]) * dx for i, c in enumerate(("y_um", "x_um"))], 1)
    R, dn, L = np.array([s["R_um"] for s in e]), np.array([s["dn"] for s in e]), n * dx  # radii, Δn and field side length
    lin_sel = (yx.min(1) >= 0) & (yx.max(1) <= L)                      # inside the field
    yx, R, dn = yx[lin_sel], R[lin_sel], dn[lin_sel]                             # only those
    measurable = (yx.min(1) >= cfg.det_edge_um) & (yx.max(1) <= L - cfg.det_edge_um)  # away from the edge: measurable
    ac = _accepted_idx(cls)                                          # accepted
    # matches accepted particles with true spheres
    m = match_detections(dict(y_um=cls["y_um"][ac], x_um=cls["x_um"][ac], field_area_um2=cls["field_area_um2"]),
                     dict(y_um=yx[:, 0], x_um=yx[:, 1]), cfg.val_tol_match_um)
    ia, iv = ac[m["i_A"]], m["i_B"]                               # matched indices
    ok = (cls["category"][ia] == "isolated") & (aj["flag"][ia] == 0)  # only well-fitted isolated particles
    ia, iv = ia[ok], iv[ok]                                       # filtered
    dR, uR = aj["R_um"][ia] - R[iv], np.hypot(aj["u_R_um"][ia], aj["u_R_dn_um"][ia])  # R error and its u
    ddn, udn = aj["dn"][ia] - dn[iv], aj["u_dn"][ia]              # Δn error and its u
    # metrics: precision, recall, N, biases, median u and coverage of the 95 % CI
    q = dict(precision=m["n_match"] / max(len(ac), 1), recall_measurable=float(np.isin(np.flatnonzero(measurable), m["i_B"]).mean()),
             N=len(ia), bias_R_um=float(np.mean(dR)), u_R_median_um=float(np.median(uR)), coverage_R=float(np.mean(np.abs(dR) < 1.96 * uR)),
             bias_dn=float(np.mean(ddn)), u_dn_median=float(np.median(udn)), coverage_dn=float(np.mean(np.abs(ddn) < 1.96 * udn)))
    # gate criteria
    crit = dict(recall=q["recall_measurable"] >= cfg.val_recall_min, precision=q["precision"] >= cfg.val_precision_min,
                bias_R=abs(q["bias_R_um"]) < q["u_R_median_um"], coverage_R=q["coverage_R"] >= cfg.val_coverage_min,
                bias_dn=abs(q["bias_dn"]) < q["u_dn_median"], coverage_dn=q["coverage_dn"] >= cfg.val_coverage_min)
    g, cv = res["geometry"], v["cfg"]                            # fitted geometry and that of the truth
    # PASS if all are met; also K, NA and h against the truth
    return dict(q, criteria=crit, PASS=bool(all(crit.values())), displacement_px=d, z_K=(sen.K_dn_e - cv["K"]) / sen.u_K,
                na=(g["na"], cv["na"]), h_mm=(g["physical"]["h_mm"], cv["h_mm"]))

def _sim_path(cfg, data_path, sub, sc, data_format):
    """Path of the synthetic set; if its truth.json does not exist, generates it with the independent simulator (§13)."""
    data_path = data_path or os.path.join(cfg.results_dir, "sim", *sub)  # given path or the default one
    if not os.path.exists(os.path.join(data_path, "truth.json")):     # not generated yet
        print(f"  [simulator] generating {data_path} …", flush=True)    # notifies
        sim_generate(sc, data_path, data_format, verbose=False)             # generates it
    return data_path

def synthetic_gate(cfg):
    """Synthetic gate (§10 i) on the VALIDATION set A' (another seed and a perturbed geometry that E18 recovers; A was used to
    calibrate systematics and options and is not valid as a test). Additional u(h) = 0. Returns the gate dict with the path."""
    h, tx, ty, rz, na = cfg.val_simAp_geo                         # perturbed geometry of A'
    # simulator configuration
    sc = SimCfg(n_lr=cfg.val_sim_n_lr, n_spheres=cfg.val_sim_n_spheres, seed=cfg.val_simAp_seed, h_mm=h, tx_mm=tx, ty_mm=ty,
                rz_deg=rz, na=na)
    data_path = _sim_path(cfg, cfg.val_gate_path, ("Ap",), sc, "L")    # generates A' if missing
    # run in its own folder, without u(h)
    cfg_s = replace(cfg, data_path=data_path, results_dir=os.path.join(cfg.results_dir, "gate_" + Path(data_path).name), met_u_h_mm=0.0)
    r = run_pipeline(cfg_s, full_run=False)                             # pipeline without validations or figures
    return dict(r["validation"]["gate"], data_path=data_path, timings=r["timings"])  # gate result and timings

def _overlap(r, d):
    """Fraction of shared area of two circles of radius r at distance d."""
    d = np.minimum(d, 2 * r)                                      # distance capped at 2r
    # area of the lens (intersection of two circles) / area of one circle
    return (2 * r ** 2 * np.arccos(d / (2 * r)) - d / 2 * np.sqrt(4 * r ** 2 - d ** 2)) / (np.pi * r ** 2)

def _k_centers(res, stack, cfg):
    """Pupil centres of each used LED on the FFT grid of the returned object [cycles/µm] (as in coverage_k)."""
    idx = res["used_leds"]                                      # used LEDs
    # their k in the object frame
    return _k_object(cfg, res["geo"], stack.row[idx], stack.col[idx], res["sign"]["conjugated_at_end"])

def consistency_checks(res, stack, cfg, cls):
    """Consistency checks (§10 iv). Returns {name: (value, ok, note)}."""
    geo, u, nas = res["geo"], res["u"], res["na_synth"]            # geometry, factor u and NA_synth
    kx, ky = _k_centers(res, stack, cfg)                           # pupil centres
    # distances between all pairs of LEDs in k
    dist = np.hypot(kx[:, None] - kx[None], ky[:, None] - ky[None]) + np.eye(len(kx)) * 1e9
    sol = float(np.median(_overlap(geo.na / cfg.lambda_um, dist.min(1))))  # median overlap with the nearest neighbour
    ac = _accepted_idx(cls)                                          # accepted
    fp = cls["peak_phase"][ac]                                     # peak phase of the accepted particles
    max_phase, n_pi = (float(np.nanmax(fp)) if len(ac) else 0.0), int(np.sum(fp > np.pi))  # maximum and count > π
    n_amb = int(np.sum((fp > np.pi) & (cls["max_jump_rad"][ac] > cfg.cls_max_jump_rad)))  # with large jumps
    h = -geo.t_m[2] * 1e3                                         # height of the LED array [mm]
    # each check: (value, ok, note)
    return {
        "dx_hr_um": (res["dx_hr_um"], np.isclose(res["dx_hr_um"], cfg.dx_um / u), f"= {cfg.pixel_cam_um}/{cfg.magnification}/{u}"),
        "fitted_na": (geo.na, abs(geo.na / cfg.na_obj - 1) < cfg.val_tol_na_rel, f"nominal {cfg.na_obj}"),
        "h_mm": (h, cfg.tz_bound_mm[0] <= h <= cfg.tz_bound_mm[1], f"nominal {cfg.h_led_mm}"),
        "nyquist_hr": (nas / cfg.lambda_um * 2 * res["dx_hr_um"], nas / cfg.lambda_um <= 1 / (2 * res["dx_hr_um"]),
                       "2·dx_hr·NA_synth/λ ≤ 1 (synthetic band inside the HR grid)"),
        "overlap_k": (sol, sol >= cfg.val_overlap_k_min, "median overlap of each LED with its nearest neighbour in k"),
        "phase_above_pi": (max_phase, True, f"{n_pi} accepted (by fit) with φ_peak > π; {n_amb} of them with unwrapping "
                          f"jumps > {cfg.cls_max_jump_rad:.2f} rad (φ_peak only indicative; the fit does not unwrap)"),
        "na_synth": (nas, nas > geo.na, "effective NA_synth (circle with the same area as the k coverage)"),
        "masked_frac": (float(1 - stack.mask.mean()), 1 - stack.mask.mean() <= cfg.val_max_mask_frac, "saturated + defects"),
        "phase_sign": (res["sign"]["dphi_median_rad"], res["sign"]["dphi_median_rad"] > 0, f"conjugated at end: {res['sign']['conjugated_at_end']}"),
        "epry_cutoff": (float(np.mean(res["it_epry"])), True, f"total iterations {res['it_epry']} (incl. {cfg.it_fpie} of Fpie), max "
                        f"{cfg.it_fpie + cfg.it_epry}; threshold {cfg.epry_min_rel_improvement:g} chosen by inspecting the held-out χ² "
                        "of an earlier run (declared: not independent of validation iii)"),
        "validation_data": (None, True, "held-out validation: geometry recalibrated without the held-out LEDs; sensor and geometry of the checkerboard "
                                "halves use all LEDs (declared); no parameter of §7-9 was tuned with held-out LEDs")}

def _subdata(ds, sel):
    """`Data` with only the entries `sel` (same darks and flat)."""
    # crops the entries; same darks and flat
    return replace(ds, **{k: getattr(ds, k)[sel] for k in ("img", "sat", "nfr", "t_s", "row", "col", "var_m")},
                   var=None if ds.var is None else ds.var[sel])

def multiexposure(cfg):
    """Multi-exposure test (§10 v) on synthetic set B: (a) a single time per LED (each t of the LEDs with 2 t) vs (b) HDR fusion.
    Same geometry (from the fusion) and same sensor; metric = gate against the truth + fraction of valid pixels in the LEDs with 2 t."""
    # synthetic B: 2 frames, 2 exposure times in the central ring
    sc = SimCfg(n_lr=cfg.val_sim_n_lr, n_spheres=cfg.val_sim_n_spheres, n_frames=2, rings_2t=(0,), seed=cfg.val_simB_seed)
    data_path = _sim_path(cfg, cfg.val_multiexp_path, ("B", "capture_sim"), sc, "P")  # generates it if missing (format P)
    # run in its own folder, without u(h)
    cfg = replace(cfg, data_path=data_path, results_dir=os.path.join(cfg.results_dir, "multiexp"), met_u_h_mm=0.0)
    ds = load_data(cfg)                                              # load
    sen = characterize_sensor(ds, cfg)                            # sensor of the synthetic set
    print(f"  [multiexp] sensor B ({sen.ptc_method}): K = {_pm(sen.K_dn_e, sen.u_K, 4)}, σ0² = {_pm(sen.s0_dn2, sen.u_s0, 3)}, "
          f"χ²_red = {sen.chi2r:.2f}", flush=True)
    cache_key = [(f, c) for f, c in zip(ds.row, ds.col)]             # (row, col) of each entry
    two_exp = np.array([cache_key.count(k) > 1 for k in cache_key])        # entries of LEDs with 2 exposure times
    # strategies: HDR fusion with everything, or a single time for the LEDs that have two
    strategies = {"b_fusion": np.ones(len(ds.t_s), bool)} | {f"a_{t * 1e3:.0f}ms": ~two_exp | (ds.t_s == t) for t in np.unique(ds.t_s[two_exp])}
    geo, out = None, {}                                           # shared geometry; results
    for name, sel in strategies.items():                              # each strategy
        t0 = time.time()                                          # clock
        stack = preprocess(_subdata(ds, sel), sen, cfg)          # stack with those entries
        geo = geo or prepare_geometry(stack, cfg)                # geometry of the first strategy, reused
        res = reconstruct_dataset(stack, cfg, geo=geo)             # reconstruction
        cls = _detect_and_classify(res, cfg)                      # detection and classification
        aj = fit_particles(res["obj"], cls, res["dx_hr_um"], res["na_synth"], cfg, coverage=res["coverage_k"])  # fit
        q = _compare_to_truth(res, cls, aj, data_path, sen, cfg)          # comparison with the truth
        j2 = [i for i, (f, c) in enumerate(zip(stack.row, stack.col)) if cache_key.count((f, c)) > 1]  # LEDs with two times
        # gate metrics and fraction of valid pixels in those LEDs
        out[name] = dict({k: q[k] for k in ("recall_measurable", "precision", "N", "bias_R_um", "u_R_median_um", "coverage_R",
                                              "bias_dn", "u_dn_median", "coverage_dn", "PASS")},
                           frac_valid_2t=float(stack.mask[j2].mean()), t_s=round(time.time() - t0, 1))
        print(f"  [multiexp] {name}: {out[name]}", flush=True)
    # sensor parameters
    out["sensor"] = dict(K=sen.K_dn_e, u_K=sen.u_K, s0=sen.s0_dn2, u_s0=sen.u_s0, chi2r=sen.chi2r, method_name=sen.ptc_method)
    return out

# %% [markdown]
# ## 11. Figures of one field (F1-F14)

# **What it does.** Each figure answers ONE question, which is written in the docstring of its function.
# They are saved as PDF and PNG in `<results_dir>/figs/`, with the field tag in the figure and in the filename.

#     figure              question                                                            generated in (§12b)
#     F1  sensor          does the noise follow the EMVA model? K, σ0², linearity             shared calibration
#     F2  geometry        do the LED pupils cover the spectrum with enough overlap?           shared calibration
#     F3  convergence     did the reconstruction converge?                                    shared calibration
#     F4  reconstruction  amplitude and phase of the full field and of one particle           each field
#     F5  pupil           which aberrations does the objective have? (Zernike)                shared calibration
#     F6  detection       what was detected and how was it classified?                        each field
#     F7  profile         does the sphere model describe the profile of one particle?         each field
#     F8  histograms      distribution of R and of the height h                               each field
#     F9  held-out        does the model predict the LEDs it did not use?                     shared calibration
#     F10 checkerboard    does the structure repeat in the two halves?                        each field
#     F11 region profile  mean radial profile of the particles in the field                   each field
#     F12 fits            measured profile vs the fit of EACH particle                        each field
#     F13 calibration     masked fixed dust and dark frames of all acquisitions                    shared calibration
#     F14 radius-height   do R̂ and h_φ fall in the same zone? shape of R truncated at R_min   each field

# %%
def apply_style(cfg):
    """Publication rcParams."""
    # font sizes, axis colours, grid, no top/right spines, palette and no image interpolation
    plt.rcParams.update({"font.size": cfg.fig_font_pt, "axes.titlesize": cfg.fig_font_pt + 1, "axes.labelsize": cfg.fig_font_pt,
                         "legend.fontsize": cfg.fig_font_pt - 1, "xtick.labelsize": cfg.fig_font_pt - 1, "ytick.labelsize": cfg.fig_font_pt - 1,
                         "axes.edgecolor": cfg.fig_ink[2], "axes.labelcolor": cfg.fig_ink[0], "xtick.color": cfg.fig_ink[1],
                         "ytick.color": cfg.fig_ink[1], "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.4, "lines.linewidth": 1.2,
                         "lines.markersize": 3.5, "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 100,
                         "axes.prop_cycle": plt.cycler(color=list(cfg.fig_colours)), "image.interpolation": "nearest"})

def _save_fig(fig, d, name, cfg):
    """Saves the figure as PDF and PNG in folder d (with the field tag if `cfg.tag`) and closes it."""
    os.makedirs(d, exist_ok=True)                                 # creates the folder
    if cfg.tag:                                           # field (or stage) tag in the figure and in the filename
        # tag at the top left
        fig.text(0.0, 1.0, cfg.tag.replace("_", " ").upper(), ha="left", va="bottom", fontsize=cfg.fig_font_pt + 2,
                 fontweight="bold", color=cfg.fig_colours[1], transform=fig.transFigure)
        name = f"{cfg.tag}_{name}"                       # filename prefix
    for ext in ("pdf", "png"):                                    # PDF and PNG
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=cfg.fig_dpi)   # bbox 'tight' (style) includes the tag
    plt.close(fig)                                                # frees memory

def _draw_image(ax, img, dx, cmap, lims, bar_um, cbar_label, fig):
    """Image without axes, with a scale bar [µm] and a labelled colour bar."""
    # image with extent in µm
    h = ax.imshow(img, cmap=cmap, vmin=lims[0], vmax=lims[1], extent=[0, img.shape[1] * dx, img.shape[0] * dx, 0])
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)          # no axis ticks
    W, H = img.shape[1] * dx, img.shape[0] * dx                   # size [µm]
    ax.plot([0.05 * W, 0.05 * W + bar_um], [0.93 * H] * 2, color="w", lw=2.5, solid_capstyle="butt")  # white scale bar
    ax.text(0.05 * W + bar_um / 2, 0.90 * H, f"{bar_um:g} µm", color="w", ha="center", va="bottom")  # scale bar label
    cb = fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)         # colour bar
    cb.set_label(cbar_label); cb.formatter.set_powerlimits((-3, 4)); cb.update_ticks()  # label and format
    return h

def _phase_cmap(phi):
    """Cyclic colour map for phase: ±π ('twilight') if there is wrapping; otherwise 'twilight_shifted' (0 light) at ±p99.9 |φ|."""
    m = float(np.nanpercentile(np.abs(phi), 99.9))                # near-maximum |φ|
    # wrapped → ±π; otherwise a fitted symmetric scale
    return ("twilight", (-np.pi, np.pi)) if m >= 0.9 * np.pi else ("twilight_shifted", (-max(m, 0.1), max(m, 0.1)))

def _pm(v, u, nd=3):
    """Text 'value ± uncertainty' with nd decimals."""
    return f"{v:.{nd}f} ± {u:.{nd}f}"

def f1_sensor(ds, sen, cfg, d):
    """F1. Is the sensor linear and does its noise follow σ²_y = σ0² + K(μ_y − μ_d) (EMVA 1288), and with which K, σ0²?"""
    fig, ax = plt.subplots(1, 4, figsize=(cfg.fig_width_in, 2.1))  # 4 panels
    ts = np.array(sorted(ds.darks_by_t))                                 # dark exposure times
    ok = ~sen.defects                                            # defect-free pixels
    mu = [ds.darks_by_t[t][0][ok].mean() for t in ts]                    # mean dark per exposure time
    eu = [ds.darks_by_t[t][0][ok].std() / np.sqrt(ok.sum()) for t in ts]  # its error
    ax[0].errorbar(ts * 1e3, mu, eu, fmt="o", label="measured")     # (a) measured dark
    tt = np.linspace(0, ts.max(), 50)                             # times for the line
    ax[0].plot(tt * 1e3, sen.O_dn[ok].mean() + sen.G_dn_s[ok].mean() * tt, color=cfg.fig_ink[1], label="O + G·t")  # line O + G·t
    ax[0].set(xlabel="t [ms]", ylabel="mean dark [DN]", title="(a) dark"); ax[0].legend()
    p = sen.ptc_points                                                # PTC points
    mod = p["a0"] * (sen.s0_dn2 + sen.var_q) + sen.K_dn_e * p["mu"]  # model at each point
    xm = np.geomspace(max(p["mu"][p["mu"] > 0].min(), 1e-2), p["mu"].max(), 100)   # line with the typical a0 of the sample
    for role, mk, c in zip(np.unique(p["role"]), "os^", cfg.fig_colours):  # one marker per role
        s = (p["role"] == role) & p["used_flag"] & (p["mu"] > 0)        # used points with signal > 0
        ax[1].errorbar(p["mu"][s], p["V"][s], p["e"][s], fmt=mk, color=c, ms=2.5, label=role, lw=0.6)  # (b) PTC
        ax[2].plot(p["mu"][s], ((p["V"] - mod) / p["e"])[s], mk, color=c, ms=2.5)  # (c) normalised residuals
    # fitted line
    ax[1].plot(xm, np.median(p["a0"]) * (sen.s0_dn2 + sen.var_q) + sen.K_dn_e * xm, color=cfg.fig_ink[0], lw=0.8, label="fit")
    # fitted values
    ax[1].text(0.03, 0.97, f"K = {_pm(sen.K_dn_e, sen.u_K)} DN/e⁻\nσ0² = {_pm(sen.s0_dn2, sen.u_s0, 2)} DN²\nχ²_red = {sen.chi2r:.1f}",
               transform=ax[1].transAxes, ha="left", va="top", fontsize=cfg.fig_font_pt - 2)
    ax[1].set(xlabel="μ_y − μ_d [DN]", ylabel="σ²_y [DN²]", title="(b) PTC", xscale="log", yscale="log"); ax[1].legend(loc="lower right", fontsize=cfg.fig_font_pt - 2.5, handlelength=1)
    ax[2].axhline(0, color=cfg.fig_ink[2], lw=0.6)
    ax[2].set(xlabel="μ_y − μ_d [DN]", ylabel="residual / u", title="(c) PTC residuals", xscale="log")
    L = sen.lin                                                   # linearity data
    e = L["in_range"]                                         # bright field only: the dark field is not within the NA
    if e.any():                                                   # flats in range
        ax[3].plot(L["x_dn"][e], L["y_dn"][e], "o", ms=3, label=f"flats in 5-95 % ({e.sum()})")  # (d) linearity points
    if "lin_slope" in L:                                          # if it could be measured
        x = np.linspace(0, L["x_dn"][e].max() * 1.05, 2)          # axis for the line
        # line and LE
        ax[3].plot(x, L["lin_slope"] * x + L["lin_intercept_dn"], color=cfg.fig_ink[0], lw=0.8, label=f"LE = {L['LE_pct']:.1f} %")
    else:
        # otherwise, a notice
        ax[3].text(0.5, 0.5, f"LE not measurable\n({L['n_levels']} t in range < {cfg.lin_min_levels})", transform=ax[3].transAxes, ha="center", color=cfg.fig_ink[1])
    ax[3].set(xlabel="a_k·t (model) [DN]", ylabel="μ_y [DN]", title="(d) linearity"); ax[3].legend(fontsize=cfg.fig_font_pt - 2)
    fig.tight_layout(w_pad=0.6)
    _save_fig(fig, d, "F1_sensor", cfg)

def f2_geometry(res, stack, cfg, chk, d):
    """F2. Do the LED pupils (calibrated geometry) cover the spectrum with enough overlap, and how far did the
    calibration move each LED with respect to the nominal grid?"""
    obj, dx, na = res["obj"], res["dx_hr_um"], res["geo"].na      # object, pixel and NA
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 3.2))  # 2 panels
    F = np.fft.fftshift(np.abs(np.fft.fft2(obj - obj.mean())))    # modulus of the object spectrum
    f = np.fft.fftshift(np.fft.fftfreq(obj.shape[0], dx)) * cfg.lambda_um  # axis in NA units
    # (a) spectrum on a log scale
    h = ax[0].imshow(np.log10(F + F.max() * 1e-6), extent=[f[0], f[-1], f[-1], f[0]], cmap="cividis")
    fig.colorbar(h, ax=ax[0], fraction=0.046, pad=0.02).set_label("log₁₀|F(t)|")
    kx, ky = _k_centers(res, stack, cfg)                           # pupil centres
    for a, b in zip(kx * cfg.lambda_um, ky * cfg.lambda_um):      # each LED
        ax[0].add_patch(plt.Circle((a, b), na, fill=False, ec="w", lw=0.35, alpha=0.7))  # circle of radius NA
    ax[0].set(xlabel="NA_x = λ f_x", ylabel="NA_y = λ f_y", title=f"(a) spectrum and pupils (overlap {100 * chk['overlap_k'][0]:.0f} %)")
    ax[0].grid(False)
    geo = res["geo"]
    # nominal geometry (no translation or rotation)
    nom = replace(geo, t_m=(0.0, 0.0, -cfg.h_led_mm * 1e-3), rz_rad=np.pi if geo.mirror else 0.0)
    idx = res["used_leds"]                                      # used LEDs
    # nominal and calibrated k of each LED
    k0, k1 = (_k_frames(cfg, g, stack.row[idx], stack.col[idx])[0] * cfg.lambda_um for g in (nom, geo))
    bf = res["sin_theta"] < na                                    # bright field
    # (b) arrows nominal → calibrated, magnified fig_arrow_x times
    ax[1].quiver(k0[:, 0], k0[:, 1], cfg.fig_arrow_x * (k1 - k0)[:, 0], cfg.fig_arrow_x * (k1 - k0)[:, 1], angles="xy", scale_units="xy",
                 scale=1, width=0.004, color=np.where(bf, cfg.fig_colours[1], cfg.fig_colours[0]))
    ax[1].add_patch(plt.Circle((0, 0), na, fill=False, ec=cfg.fig_ink[1], ls="--", lw=0.8))  # NA circle
    g = res["geometry"]["physical"]                                # physical pose
    # legend with the calibrated pose
    ax[1].legend(handles=[Line2D([], [], color=cfg.fig_colours[1], marker=">", ls="", label="bright field"),
                          Line2D([], [], color=cfg.fig_colours[0], marker=">", ls="", label="dark field"),
                          Line2D([], [], color=cfg.fig_ink[1], ls="--", label=f"NA = {na:.4f}")],
                 title=f"h = {g['h_mm']:.1f} mm, rot = {g['rot_deg']:.2f}°\nt = ({g['tx_mm']:.2f}, {g['ty_mm']:.2f}) mm",
                 loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=cfg.fig_font_pt - 1, title_fontsize=cfg.fig_font_pt - 1)
    ax[1].set(xlabel="sinθ_x", ylabel="sinθ_y", title=f"(b) nominal → calibrated (×{cfg.fig_arrow_x:g})", aspect="equal")
    fig.tight_layout()
    _save_fig(fig, d, "F2_geometry", cfg)

def f3_convergence(r, cfg, d):
    """F3. Did the reconstruction converge (Fpie → EPRY), and do the checkerboard halves and the held-out run converge alike?"""
    fig, ax = plt.subplots(figsize=(cfg.fig_width_in / 2, 2.4))   # one panel
    curves = [("full", r["reconstruction"]["history"][0], "-")]  # curve of the full reconstruction
    v = r.get("validation", {})                                   # validations
    if "checkerboard" in v:                                            # there is a checkerboard
        curves += [(f"half {n}", h, ls) for n, h, ls in zip("AB", v["checkerboard"]["history"], ("--", ":"))]  # its two halves
    if "held_out" in v:                                          # there are held-out LEDs
        curves.append(("without held-out", v["held_out"]["history"], "-."))  # reconstruction without them
    for (name, h, ls), c in zip(curves, list(cfg.fig_colours) + [cfg.fig_ink[1]]):  # each curve with its style
        h = np.asarray(h)                                         # (iteration, cost)
        ax.semilogy(h[:, 0], h[:, 1], ls, color=c, label=name)  # cost vs iteration, log scale
    ax.axvspan(0, cfg.it_fpie, color="#f0efec", zorder=0)         # shaded Fpie zone
    ax.text(cfg.it_fpie / 2, 0.97, "Fpie", transform=ax.get_xaxis_transform(), ha="center", va="top", color=cfg.fig_ink[1])
    ax.text(cfg.it_fpie * 1.1, 0.97, "EPRY (pupil)", transform=ax.get_xaxis_transform(), va="top", color=cfg.fig_ink[1])
    ax.set(xlabel="iteration number", ylabel="cost (fpm-rs objective)", title="Convergence per strategy")
    ax.legend(loc="center right")
    fig.tight_layout()
    _save_fig(fig, d, "F3_convergence", cfg)

def _representative(r):
    """Index of a well-fitted isolated particle (confirmed if possible) with R closest to the median."""
    aj, s = r["metrology"], r["statistics"]["sel"]              # fits and particles in the statistics
    conf = r["statistics"].get("confirmed", np.zeros_like(s))   # confirmed by the checkerboard
    base = s & conf if (s & conf).sum() else s                    # prefer confirmed ones
    if not base.any():                                            # none
        return None
    i = np.flatnonzero(base)                                      # candidates
    return int(i[np.argmin(np.abs(aj["R_um"][i] - np.median(aj["R_um"][i])))])  # R closest to the median

def f4_reconstruction(r, cfg, d):
    """F4. What do the reconstructed complex field (amplitude and phase) and one particle look like at full resolution?"""
    obj, dx = r["reconstruction"]["obj"], r["reconstruction"]["dx_hr_um"]  # object and pixel
    k = _representative(r)                                        # representative particle
    # its centre (or the centre of the field)
    yc, xc = (r["metrology"]["y0_um"][k], r["metrology"]["x0_um"][k]) if k is not None else (obj.shape[0] * dx / 2,) * 2
    n = int(cfg.fig_zoom_um / dx / 2)                             # zoom half side [px]
    # zoom corner inside the image
    i0, j0 = (int(np.clip(v / dx - n, 0, s - 2 * n)) for v, s in ((yc, obj.shape[0]), (xc, obj.shape[1])))
    z = obj[i0:i0 + 2 * n, j0:j0 + 2 * n]                         # zoom
    fig, ax = plt.subplots(2, 2, figsize=(cfg.fig_width_in, 6.0))  # 2 × 2 panels
    lim = np.percentile(np.abs(obj), [0.5, 99.5])                 # shared amplitude scale
    # row 0 = field; row 1 = zoom
    for row, (o, b, t) in enumerate(((obj, cfg.fig_bar_um, "field"), (z, cfg.fig_zoom_bar_um, "zoom"))):
        _draw_image(ax[row, 0], np.abs(o), dx, "cividis", lim, b, "|t|", fig)  # amplitude
        _draw_image(ax[row, 1], np.angle(o), dx, *_phase_cmap(np.angle(obj)), b, "φ [rad]", fig)  # phase
        ax[row, 0].set_title(f"({'ac'[row]}) amplitude, {t}"); ax[row, 1].set_title(f"({'bd'[row]}) phase, {t}")
    for a in ax[0]:                                               # on the full field
        a.add_patch(plt.Rectangle((j0 * dx, i0 * dx), 2 * n * dx, 2 * n * dx, fill=False, ec="w", lw=0.8))  # zoom box
    fig.tight_layout()
    _save_fig(fig, d, "F4_reconstruction", cfg)

ZERNIKE = {  # Noll j: (name, function of (ρ, θ)), normalised to unit variance on the unit disc
    2: ("tilt x", lambda p, t: 2 * p * np.cos(t)), 3: ("tilt y", lambda p, t: 2 * p * np.sin(t)),
    4: ("defocus", lambda p, t: np.sqrt(3) * (2 * p ** 2 - 1)), 5: ("astig. 45°", lambda p, t: np.sqrt(6) * p ** 2 * np.sin(2 * t)),
    6: ("astig. 0°", lambda p, t: np.sqrt(6) * p ** 2 * np.cos(2 * t)), 7: ("coma y", lambda p, t: np.sqrt(8) * (3 * p ** 3 - 2 * p) * np.sin(t)),
    8: ("coma x", lambda p, t: np.sqrt(8) * (3 * p ** 3 - 2 * p) * np.cos(t)), 9: ("trefoil y", lambda p, t: np.sqrt(8) * p ** 3 * np.sin(3 * t)),
    10: ("trefoil x", lambda p, t: np.sqrt(8) * p ** 3 * np.cos(3 * t)), 11: ("primary spherical", lambda p, t: np.sqrt(5) * (6 * p ** 4 - 6 * p ** 2 + 1))}

def zernike_pupil(P, na, dx_lr_um, lam_um, cfg):
    """Zernike coefficients (Noll 2-11) [rad] ± formal s.e. (OLS; correlated pixels ⇒ underestimated) of arg P(k) on
    ρ = λ|f|/NA < `fig_rho_zernike_max`. Returns (coef, u, centred P, axes in NA units)."""
    n = P.shape[0]                                                # side length
    if np.abs(P[0, 0]) > np.abs(P[n // 2, n // 2]):           # pupil in FFT order → centre it
        P = np.fft.fftshift(P)
    f = np.fft.fftshift(np.fft.fftfreq(n, dx_lr_um)) * lam_um / na  # frequencies normalised by NA/λ
    FY, FX = np.meshgrid(f, f, indexing="ij")                     # grid
    rho, th = np.hypot(FY, FX), np.arctan2(FY, FX)                # ρ and θ
    m = (rho < cfg.fig_rho_zernike_max) & (np.abs(P) > cfg.fig_pupil_threshold * np.abs(P).max())  # support used in the fit
    phi = np.angle(P * np.conj(P[n // 2, n // 2]))                # phase relative to the pupil centre
    G = np.stack([z[1](rho[m], th[m]) for z in ZERNIKE.values()] + [np.ones(int(m.sum()))], 1)  # Zernike matrix + piston
    c, res, *_ = np.linalg.lstsq(G, phi[m], rcond=None)           # least squares
    s2 = np.sum((phi[m] - G @ c) ** 2) / max(m.sum() - G.shape[1], 1)  # residual variance
    # coefficients, formal u, cropped pupil and axes
    return c[:-1], np.sqrt(np.diag(np.linalg.inv(G.T @ G)) * s2)[:-1], np.where(rho <= 1, P, np.nan), f

def f5_pupil(r, cfg, d):
    """F5. Which aberrations does the objective have according to the pupil recovered by EPRY (defocus, astigmatism, coma)?"""
    rr = r["reconstruction"]                                      # reconstruction
    # Zernike of the central pupil
    c, u, P, f = zernike_pupil(np.asarray(rr["pupil"]), rr["geo"].na, cfg.dx_um, cfg.lambda_um, cfg)
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 2.8), gridspec_kw=dict(width_ratios=[1, 1.3]))  # 2 panels
    ph = np.angle(P * np.conj(P[P.shape[0] // 2, P.shape[1] // 2]))  # pupil phase relative to the centre
    cm, lim = _phase_cmap(ph)                                           # colour map and limits
    h = ax[0].imshow(ph, cmap=cm, vmin=lim[0], vmax=lim[1], extent=[f[0], f[-1], f[-1], f[0]])  # (a) pupil phase
    fig.colorbar(h, ax=ax[0], fraction=0.046, pad=0.02).set_label("arg P [rad]")
    ax[0].set(xlim=(-1.1, 1.1), ylim=(1.1, -1.1), xlabel="f_x λ / NA", ylabel="f_y λ / NA", title="(a) pupil phase"); ax[0].grid(False)
    j = np.arange(len(c))                                         # indices
    # (b) coefficients with formal 95 % CI
    ax[1].bar(j, c, yerr=1.96 * u, color=cfg.fig_colours[0], width=0.6, error_kw=dict(lw=0.8, ecolor=cfg.fig_ink[1]))
    ax[1].set_xticks(j, [f"Z{k} {v[0]}" for k, v in ZERNIKE.items()], rotation=40, ha="right", fontsize=cfg.fig_font_pt - 1)
    ax[1].axhline(0, color=cfg.fig_ink[2], lw=0.6)
    ax[1].set(ylabel="coefficient [rad] (formal 95 % CI)", title=f"(b) Zernike (Noll), defocus = ({c[2]:.1e} ± {u[2]:.0e}) rad")
    fig.tight_layout()
    _save_fig(fig, d, "F5_pupil", cfg)

def f6_detection(r, cfg, d):
    """F6. What does the algorithm detect, how does it classify it, and which of the accepted ones are confirmed in both
    checkerboard halves?"""
    obj, dx, cls = r["reconstruction"]["obj"], r["reconstruction"]["dx_hr_um"], r["classification"]  # object, pixel and categories
    conf = r["statistics"].get("confirmed_all", np.zeros(len(cls["category"]), bool))  # confirmed by the checkerboard
    acc = np.isin(cls["category"], ["isolated", "close"])           # accepted
    # contour groups: (label with count, mask, colour, style)
    groups = [(f"accepted and confirmed ({(acc & conf).sum()})", acc & conf, cfg.fig_colours[0], "-"),
              (f"accepted, unconfirmed ({(acc & ~conf).sum()})", acc & ~conf, cfg.fig_colours[1], "-"),
              (f"strong: Δn_fit > {cfg.cls_dn_fit_range[1]} ({(cls['category'] == 'strong').sum()})", cls["category"] == "strong",
               cfg.fig_colours[2], "-"),
              (f"not a sphere by fit ({(cls['category'] == 'not_sphere').sum()})", cls["category"] == "not_sphere", cfg.fig_colours[2], "--"),
              (f"small: R < {cfg.cls_R_min_um} µm ({(cls['category'] == 'small').sum()})", cls["category"] == "small", cfg.fig_ink[2], "--"),
              (f"Δn_fit < {cfg.cls_dn_fit_range[0]}, R unreliable ({(cls['category'] == 'dn_low').sum()})", cls["category"] == "dn_low",
               cfg.fig_colours[1], "--"),
              (f"artifact/edge ({np.isin(cls['category'], ['artifact', 'border']).sum()})", np.isin(cls["category"], ["artifact", "border"]),
               cfg.fig_ink[0], ":")]
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 3.4))  # 2 panels
    _draw_image(ax[0], np.abs(obj), dx, "gray", np.percentile(np.abs(obj), [0.5, 99.5]), cfg.fig_bar_um, "|t|", fig)  # amplitude
    _draw_image(ax[1], np.angle(obj), dx, *_phase_cmap(np.angle(obj)), cfg.fig_bar_um, "φ [rad]", fig)  # phase
    ext = [0, obj.shape[1] * dx, obj.shape[0] * dx, 0]            # extent [µm]
    for a, t in zip(ax, ("(a) amplitude", "(b) phase")):            # each panel
        for _, sel, c, ls in groups:                              # each group
            if sel.any():
                # contour of the group's candidates
                a.contour(np.isin(cls["seg_labels"], np.flatnonzero(sel) + 1), [0.5], colors=[c], linewidths=0.6, linestyles=ls,
                          extent=ext, origin="upper")
        a.set_title(t)
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, label=n) for n, _, c, ls in groups],  # shared legend at the bottom
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=cfg.fig_font_pt - 1)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save_fig(fig, d, "F6_detection", cfg)

def _fit_curves(r, k, cfg):
    """Measured radial profile (phase of the complex azimuthal average, refocused as in §7-8) and that of the fitted sphere
    model of particle k (refitted from the §8 values with all pixels, for plotting only)."""
    rr, aj = r["reconstruction"], r["metrology"]                 # reconstruction and fits
    obj, dx = rr["obj"], rr["dx_hr_um"]                           # object and pixel
    D = r["classification"]["D_eq_um"][k]                          # diameter from the detection
    n = int(np.ceil(max(cfg.met_side_min_um, cfg.met_side_fac * D) / dx / 2) * 2)  # patch side, as in §8
    dzf = float(aj.get("dz_focus_um", np.zeros(len(aj["R_um"])))[k])  # focus Δz
    p_obj, i0, j0, _ = _focused_patch(obj, aj["y0_um"][k] / dx, aj["x0_um"][k] / dx, n, dzf, dx, cfg)  # refocused patch
    kk, kr, yy, xx, nodes = _patch_grid(n, dx, cfg)                  # grids
    # indices of the patch grid in the object grid
    iy = np.round(kk[1][0] * obj.shape[0] * dx).astype(int) % obj.shape[0]
    pup = rr["coverage_k"][np.ix_(iy, iy)]                    # actual k coverage sampled on the patch grid
    # seed = §8 values (residual Δz bounded)
    p0 = [aj["y0_um"][k] - i0 * dx, aj["x0_um"][k] - j0 * dx, aj["R_um"][k], aj["dn"][k], np.median(np.abs(p_obj)), 0, 0, 0,
          np.clip(aj["dz_um"][k] - dzf, -cfg.met_dz_max_um + 1e-3, cfg.met_dz_max_um - 1e-3)]
    p, u, *_ = _fit_one(p_obj, np.ones((n, n)), dx, pup, p0, cfg, 1.0)  # refit with all pixels (for plotting only)
    dist_model = lambda q: _sphere_field(q, kk, kr, pup, yy, xx, cfg, nodes)  # model for a given parameter set
    background = p[4] * np.exp(1j * (p[5] + p[6] * yy + p[7] * xx))    # fitted background
    rad = np.hypot(*(np.indices((n, n)) * dx - np.array(p[:2])[:, None, None])).ravel()  # radius of each pixel
    ib = (rad / cfg.fig_profile_step_um).astype(int)               # ring of each pixel
    nb = np.bincount(ib)                                          # pixels per ring
    def rad_profile(c):                                             # phase of the complex azimuthal average, unwrapped from outside
        """Phase of the complex azimuthal average of the field c / background, unwrapped from the outside towards the centre."""
        q = (c / background).ravel()                                   # field relative to the fitted background
        m = (np.bincount(ib, q.real) + 1j * np.bincount(ib, q.imag)) / np.maximum(nb, 1)  # complex average per ring
        return np.unwrap(np.angle(m)[::-1])[::-1]                 # phase unwrapped from the outside
    resid = np.angle(p_obj / dist_model(p)).ravel()                   # phase residual of the fit
    rb = (np.arange(len(nb)) + 0.5) * cfg.fig_profile_step_um      # radius of each ring
    # radii, mask, measured and model profile, standard error per ring and R ± u_R band
    return dict(rb=rb, s=(rb < n * dx / 2) & (nb > 0), med=rad_profile(p_obj), mod=rad_profile(dist_model(p)),
                sem=np.sqrt(np.bincount(ib, resid ** 2) / np.maximum(nb, 1) / np.maximum(nb, 1)),
                freq_band=[rad_profile(dist_model(np.r_[p[:2], p[2] + s_ * aj["u_R_um"][k], p[3:]])) for s_ in (-1, 1)])

def _fit_order(r):
    """Indices of fitted particles to display: first those in the statistics (increasing R), then the other
    accepted ones with a finite fit (at a bound, with neighbours, ...)."""
    aj, sel = r["metrology"], r["statistics"]["sel"]            # fits and particles in the statistics
    fin = np.isfinite(aj["R_um"])                                 # with a finite fit
    a, b = np.flatnonzero(sel & fin), np.flatnonzero(~sel & fin)  # in the statistics / outside
    return list(a[np.argsort(aj["R_um"][a])]) + list(b[np.argsort(aj["R_um"][b])]), set(a.tolist())  # each group by increasing R

def f7_profile(r, cfg, d):
    """F7. Does the sphere model (projection ⊗ synthetic aperture) describe the radial phase profile of a particle, and with
    which R and Δn? (the representative one; if none enters the statistics, the fitted accepted one closest to the median)"""
    k = _representative(r)                                        # representative particle
    title_txt = "Radial profile of an isolated particle"             # default title
    if k is None:                                                 # if there is none in the statistics
        order, _ = _fit_order(r)                              # order of the fitted ones
        if not order:                                             # nothing to plot
            return
        aj = r["metrology"]                                      # fits
        k = int(order[np.argmin(np.abs(aj["R_um"][order] - np.median(aj["R_um"][order])))])  # the one closest to the median
        title_txt = "Radial profile (accepted, OUTSIDE the statistics)"  # title warning that it is outside the statistics
    aj, c = r["metrology"], _fit_curves(r, k, cfg)            # curves
    rb, s = c["rb"], c["s"]                                       # radii and mask
    fig, ax = plt.subplots(figsize=(cfg.fig_width_in / 2, 2.4))   # one panel
    # R ± u_R band
    ax.fill_between(rb[s], c["freq_band"][0][s], c["freq_band"][1][s], color=cfg.fig_colours[0], alpha=0.25, lw=0, label="model, R ± u_R")
    ax.plot(rb[s], c["mod"][s], color=cfg.fig_colours[0],         # model curve
            label=f"Fit: R = {_pm(aj['R_um'][k], aj['u_R_um'][k])} µm\nΔn = {_pm(aj['dn'][k], aj['u_dn'][k], 4)}\n"
                  f"Δz = {aj['dz_um'][k]:.1f} µm, χ²_red = {aj['chi2_red'][k]:.2f}")
    # measured profile
    ax.errorbar(rb[s], c["med"][s], c["sem"][s], fmt="o", ms=2.5, color=cfg.fig_ink[0], lw=0.6, label="measured (azim. avg.)")
    ax.axvline(aj["R_um"][k], color=cfg.fig_ink[2], ls=":", lw=0.8)  # fitted R
    ax.set(xlabel="r [µm]", ylabel="φ − φ_bg [rad]", title=title_txt)
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, d, "F7_profile", cfg)

def f12_fits(r, cfg, d):
    """F12. Does the sphere model describe EACH fitted particle of the field? Measured radial profile vs fit, one per panel
    (up to fig_max_fits; first those in the statistics, in blue; accepted ones outside it, in grey)."""
    order, in_stats = _fit_order(r)                             # order
    order = order[:cfg.fig_max_fits]                           # maximum number of panels
    fig_ = None
    if not order:                                                 # no particles: panel with a notice
        fig_, a = plt.subplots(figsize=(cfg.fig_width_in / 2, 1.5))
        a.text(0.5, 0.5, "no accepted particle with a fit", ha="center", va="center", transform=a.transAxes)
        a.set_axis_off()
        _save_fig(fig_, d, "F12_fits", cfg)
        return
    nc = min(4, len(order))                                       # up to 4 columns
    nr = int(np.ceil(len(order) / nc))                            # rows
    fig, ax = plt.subplots(nr, nc, figsize=(cfg.fig_width_in, 1.75 * nr + 0.4), squeeze=False)  # panels
    aj = r["metrology"]                                          # fits
    for a, k in zip(ax.flat, order):                              # one panel per particle
        try:
            c = _fit_curves(r, k, cfg)                         # curves
        except Exception as e:                                  # a failing plot fit does not stop the rest
            a.text(0.5, 0.5, f"#{k}: {e!r}"[:60], transform=a.transAxes, ha="center", fontsize=5); continue
        rb, s = c["rb"], c["s"]                                   # radii and mask
        col = cfg.fig_colours[0] if k in in_stats else cfg.fig_ink[2]  # blue if in the statistics, grey otherwise
        a.errorbar(rb[s], c["med"][s], c["sem"][s], fmt="o", ms=1.6, color=cfg.fig_ink[0], lw=0.4)  # measured
        a.plot(rb[s], c["mod"][s], color=col, lw=1.0, label="Fit")  # fit
        a.axvline(aj["R_um"][k], color=col, ls=":", lw=0.7)       # fitted R
        # title: R, Δn, Δz, χ² and flag if outside the statistics
        a.set_title(f"#{k}: R = {_pm(aj['R_um'][k], aj['u_R_um'][k], 2)} µm, Δn = {aj['dn'][k]:.3f}\nΔz = {aj['dz_um'][k]:.1f} µm, "
                    f"χ² = {aj['chi2_red'][k]:.1f}" + ("" if k in in_stats else f" (outside, flag {aj['flag'][k]})"),
                    fontsize=cfg.fig_font_pt - 2.5)
        a.tick_params(labelsize=cfg.fig_font_pt - 2.5)
    for a in ax.flat[len(order):]:                                # unused panels
        a.set_axis_off()
    for a in ax[-1]:                                              # labels of the last row
        a.set_xlabel("r [µm]", fontsize=cfg.fig_font_pt - 2)
    for a in ax[:, 0]:                                            # and y labels of the first column
        a.set_ylabel("φ − φ_bg [rad]", fontsize=cfg.fig_font_pt - 2)
    fig.suptitle(f"Particle fits ({len(in_stats)} in the statistics; points = measured, line = fit)",  # overall title
                 fontsize=cfg.fig_font_pt)
    fig.tight_layout()
    _save_fig(fig, d, "F12_fits", cfg)

def f11_region_profile(r, cfg, d):
    """F11. What is the typical radial profile (phase and amplitude vs ρ = r/R̂, refocused) of the particles of THIS field?
    Median with 16-84 % band of those in the statistics (if there are none, of all fitted accepted ones) vs √(1 − ρ²)."""
    aj, cls, rec, sel = r["metrology"], r["classification"], r["reconstruction"], r["statistics"]["sel"]  # results
    # those in the statistics or, if none, the fitted accepted ones
    usa = sel if sel.sum() else np.isfinite(aj["R_um"]) & np.isin(cls["category"], ["isolated", "close"])
    fin = lambda a, b: np.where(np.isfinite(a), a, b)             # fitted value or the detection value
    # refocused radial profiles of those particles
    F, A = radial_profiles(rec["obj"], fin(aj["y0_um"], cls["y_um"])[usa], fin(aj["x0_um"], cls["x_um"])[usa], aj["R_um"][usa],
                             rec["dx_hr_um"], rec["na_synth"], cfg, aj.get("dz_focus_um", np.zeros(len(usa)))[usa])
    _profile_panel(F, A, None, cfg, d, "F11_region_profile",        # profile panel
                  f"Mean radial profile of the field ({'in statistics' if sel.sum() else 'accepted, outside the statistics'})")

def _norm_phase(F, rho):
    """φ(ρ)/φ(0) with φ(0) = maximum at ρ < 0.5 (NaN if not positive)."""
    with np.errstate(all="ignore"):                               # silences NaN warnings
        # φ(0) = maximum at ρ < 0.5
        f0 = np.nanmax(np.where(rho < 0.5, F, np.nan), 1, keepdims=True) if F.size else np.zeros((len(F), 1))
        return np.where(f0 > 0, F / np.where(f0 > 0, f0, 1), np.nan)  # φ/φ(0) (NaN if φ(0) ≤ 0)

def _profile_panel(F, A, g, cfg, d, filename, title_txt):
    """Normalised phase and amplitude vs ρ: median (16-84 % band) of all particles; with groups g (fields), also
    the median of each field and the MEAN OF THE MEANS (mean of the per-field mean profiles ± error across fields)."""
    # ring centres in ρ
    rho = (np.arange(F.shape[1]) + 0.5) * cfg.multi_profile_step if F.ndim == 2 and F.shape[1] else np.zeros(0)
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 2.6))  # 2 panels
    if not len(F) or not len(rho):                                # no data
        for a in ax:
            a.text(0.5, 0.5, "no particles", ha="center", transform=a.transAxes)
        _save_fig(fig, d, filename, cfg); return
    Fn = _norm_phase(F, rho)                                       # normalised phase
    for a, Y, lab in ((ax[0], Fn, "φ(ρ) / φ(0)"), (ax[1], A, "|t|(ρ) / |t|_bg")):  # phase panel and amplitude panel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                       # silences NaN warnings
            if g is not None:                                     # with groups (fields)
                means = np.array([np.nanmean(Y[g == i], 0) for i in np.unique(g)])  # mean per field
                for m_ in means:                                 # each field
                    a.plot(rho, m_, color=cfg.fig_ink[2], lw=0.6, alpha=0.8)  # one grey curve per field
                k = np.sum(np.isfinite(means), 0)                # fields with data at each ρ
                # mean of the means and its error across fields
                mm, em = np.nanmean(means, 0), np.nanstd(means, 0, ddof=1) / np.sqrt(np.maximum(k, 1))
            lo, me, hi = np.nanpercentile(Y, [16, 50, 84], 0)     # 16th, 50th and 84th percentiles of all
        a.fill_between(rho, lo, hi, color=cfg.fig_colours[0], alpha=0.2, lw=0, label="16-84 % (all)")  # 16-84 % band
        a.plot(rho, me, color=cfg.fig_colours[0], lw=1.5, label=f"median of all (N = {len(Y)})")  # median
        if g is not None:                                         # with groups
            a.plot([], [], color=cfg.fig_ink[2], lw=0.6, label="mean per field")  # legend entry
            # mean of the means with error bars
            a.errorbar(rho, mm, em, color=cfg.fig_colours[1], lw=1.2, elinewidth=0.6, capsize=0,
                       label=f"mean of the means ({len(np.unique(g))} fields)")
        a.axvline(1, color=cfg.fig_ink[2], lw=0.6, ls=":")      # ρ = 1 (edge of the sphere)
        a.set(xlabel="ρ = r / R̂", ylabel=lab)
    # ideal sphere
    ax[0].plot(rho, np.sqrt(np.clip(1 - rho ** 2, 0, None)), "--", color=cfg.fig_ink[0], lw=0.8, label="ideal sphere √(1−ρ²)")
    ax[1].axhline(1, color=cfg.fig_ink[2], lw=0.6)
    ax[0].set_title("(a) normalised phase"); ax[1].set_title("(b) amplitude")
    ax[0].legend(fontsize=cfg.fig_font_pt - 2.5)
    fig.suptitle(title_txt, fontsize=cfg.fig_font_pt + 0.5)
    fig.tight_layout()
    _save_fig(fig, d, filename, cfg)

def f8_histograms(r, cfg, d, filename="F8_histograms", averages=None):
    """F8. How are the radius R and the height h of the isolated particles distributed, and is the population normal or lognormal?
    `averages` (combined analysis, §12b): {'R'|'h': (mean of the per-field means, error across fields, k fields)}."""
    e = r["statistics"]                                          # statistics
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 2.5))  # 2 panels
    # radius (×0.5 from D) and height (×1)
    for a, (cache_key, name, s_) in zip(ax, (("R", "R [µm]", 0.5), ("h", "h_φ = λφ_peak/(2πΔn̂) [µm]", 1.0))):
        x, st = np.asarray(e[f"{cache_key}_um"]), e[cache_key]            # values and their statistics
        x = x[np.isfinite(x)]                                     # finite ones
        if len(x) < 3 or "D_mean_um" not in st:                   # too few: the available ones are still shown
            if len(x):
                # simple histogram
                a.hist(x, max(3, len(x)), color=cfg.fig_colours[0], alpha=0.6, rwidth=0.92, label=f"N = {len(x)}")
                for v in x:                                       # one line per particle
                    a.axvline(v, color=cfg.fig_colours[0], lw=0.6)  # line
                a.legend(loc="upper right", fontsize=cfg.fig_font_pt - 2)
            a.text(0.5, 0.9, f"N = {len(x)} < 3: no distribution fit", transform=a.transAxes, ha="center",  # notice
                   fontsize=cfg.fig_font_pt - 1.5, color=cfg.fig_ink[1])
            a.set(xlabel=name, ylabel="counts", title=f"({'ab'[cache_key == 'h']}) {('radius', 'height')[cache_key == 'h']}")
            continue
        b = np.asarray(st["bins_D_um"]) * s_                      # Freedman-Diaconis bins (computed in D, scaled)
        # histogram
        a.hist(x, b, color=cfg.fig_colours[0], alpha=0.6, rwidth=0.92, label=f"N = {st['N_used']} (χ² outliers {st['N_outlier']})")
        xx = np.linspace(max(b[0] - (b[-1] - b[0]) * 0.2, 1e-3), b[-1] + (b[-1] - b[0]) * 0.2, 300)  # axis for the curves
        esc = st["N_used"] * (b[1] - b[0])                      # scale: N × bin width
        ui = np.median(e[f"u_{cache_key}_um"])                     # observable width = intrinsic ⊕ typical error
        mu, sd = st["D_mean_um"] * s_, np.hypot(st["D_disp_um"] * s_, ui)  # mean and observable width
        a.plot(xx, esc * np.exp(-0.5 * ((xx - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=cfg.fig_colours[1],  # normal curve
               label=f"normal: μ = {_pm(mu, st['u_D_mean_um'] * s_, 2)} µm, s = {st['D_disp_um'] * s_:.2f} µm")
        # lognormal with the same broadening
        ml, sl = st["logn_mu"] + np.log(s_), np.hypot(st["logn_s"], np.median(e[f"u_{cache_key}_um"] / x))
        ic = np.asarray(st["CI_logn_median_um"]) * s_            # CI of the lognormal median
        # lognormal curve
        a.plot(xx, esc * np.exp(-0.5 * ((np.log(xx) - ml) / sl) ** 2) / (xx * sl * np.sqrt(2 * np.pi)), "--", color=cfg.fig_colours[2],
               label=f"lognormal: median = {np.exp(ml):.2f} [{ic[0]:.2f}, {ic[1]:.2f}] µm")
        # mean of the means (only in the combined analysis)
        if averages and cache_key in averages and np.isfinite(averages[cache_key][0]):
            m_, u_, k_ = averages[cache_key]                         # value, error, fields
            a.axvspan(m_ - u_, m_ + u_, color=cfg.fig_ink[0], alpha=0.12, lw=0)  # ± error band
            # line of the mean
            a.axvline(m_, color=cfg.fig_ink[0], lw=1.0, ls="-.", label=f"mean of the means ({k_} fields): {_pm(m_, u_, 2)} µm")
        a.set(xlabel=name, ylabel="counts", title=f"({'ab'[cache_key == 'h']}) {('radius', 'height')[cache_key == 'h']}: ΔAIC(logn − normal) = {st['dAIC_logn_minus_normal']:.1f}")
        a.set_ylim(top=a.get_ylim()[1] * 1.45)                    # room for the legend
        a.legend(loc="upper right", fontsize=cfg.fig_font_pt - 2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.5, 0.01, "curves: population spread and typical error in quadrature", ha="center", color=cfg.fig_ink[1],
             fontsize=cfg.fig_font_pt - 2)
    _save_fig(fig, d, filename, cfg)

def _radius_height_figure(R, uR, h, uh, conf, used_sel, cfg, d, filename, title_txt, bins_R=None):
    """Shared body of F14 and M9. R̂ (x axis) vs h_φ (y axis) of the isolated particles with flag 0, with the histograms of R̂
    (top, with the three truncated populations of `truncated_distributions`) and of h_φ (right), and h_φ/2R̂ vs R̂.
    `conf` = confirmed by the checkerboard; `used_sel` = not a χ² outlier (§9). All particles are drawn."""
    R, uR, h, uh = (np.asarray(v, float) for v in (R, uR, h, uh))  # to arrays
    conf, used_sel = np.asarray(conf, bool), np.asarray(used_sel, bool)   # masks
    fin = np.isfinite(R) & np.isfinite(h)                         # complete pairs
    u_ = used_sel & fin                                             # the ones in the statistics
    R_nom, R_min = cfg.stat_D_nom_um / 2, cfg.cls_R_min_um         # nominal radius and §8 cutoff
    h_nom = 2 * R_nom                                             # nominal height of a sphere
    c0, c1, c2 = cfg.fig_colours                                  # palette
    t0, t1, t2 = cfg.fig_ink                                    # greys
    fig = plt.figure(figsize=(cfg.fig_width_in, 4.6))             # figure
    gs = fig.add_gridspec(1, 2, width_ratios=(4.2, 2.6), wspace=0.30)   # left: joint plot; right: table and ratio
    gi = gs[0].subgridspec(2, 2, width_ratios=(4, 1.1), height_ratios=(1.25, 4), wspace=0.05, hspace=0.05)
    gd = gs[1].subgridspec(2, 1, height_ratios=(1.25, 4), hspace=0.35)
    aj_ = fig.add_subplot(gi[1, 0])                               # (a) R̂ vs h_φ
    ax_ = fig.add_subplot(gi[0, 0], sharex=aj_)                   # histogram of R̂
    ay_ = fig.add_subplot(gi[1, 1], sharey=aj_)                   # histogram of h_φ
    at_ = fig.add_subplot(gd[0]); at_.set_axis_off()              # model table
    aq_ = fig.add_subplot(gd[1])                                  # (b) h_φ/2R̂ vs R̂
    if u_.sum() == 0:                                             # nothing to draw
        aj_.text(0.5, 0.5, "no particles in the statistics", ha="center", transform=aj_.transAxes, color=t1)
        _save_fig(fig, d, filename, cfg)
        return {}
    xmax = max(np.nanmax(R[fin]) * 1.08, R_nom * 1.25)            # shared limits
    ymax = max(np.nanmax(h[fin]) * 1.08, h_nom * 1.25)
    # --- (a) joint plot: error bars (all), points by confirmation, outliers hollow
    aj_.errorbar(R[fin], h[fin], xerr=uR[fin], yerr=uh[fin], fmt="none", ecolor=t2, elinewidth=0.4, alpha=0.6, zorder=1)
    for m, cc, lab in ((u_ & conf, c0, "confirmed (checkerboard)"), (u_ & ~conf, c1, "not confirmed")):   # in the statistics
        aj_.plot(R[m], h[m], "o", ms=3, color=cc, mec="w", mew=0.3, label=f"{lab}: {int(m.sum())}", zorder=3)
    m = fin & ~used_sel                                             # χ² outliers (outside the statistics)
    if m.any():
        aj_.plot(R[m], h[m], "o", ms=3, mfc="none", mec=t2, mew=0.6, label=f"χ² outlier: {int(m.sum())}", zorder=2)
    xx = np.array([0, xmax])                                      # ideal-sphere line
    aj_.plot(xx, 2 * xx, ls="--", color=t1, lw=0.8, label="h_φ = 2R̂ (sphere)")
    aj_.axvspan(0, R_min, color=t2, alpha=0.12, lw=0, label=f"R̂ < {R_min:g} µm: excluded (cutoff)")   # truncated zone
    for a in (aj_, ax_):                                          # nominal in R
        a.axvline(R_nom, color=t0, lw=0.7, ls=":")
    for a in (aj_, ay_):                                          # nominal in h
        a.axhline(h_nom, color=t0, lw=0.7, ls=":")
    # quadrants relative to the nominal: do they fall on the same side in R and in h?
    cuad = {(i, j): int(np.sum(u_ & ((R > R_nom) == bool(i)) & ((h > h_nom) == bool(j)))) for i in (0, 1) for j in (0, 1)}
    N = int(u_.sum())                                             # particles in the statistics
    for (i, j), k in cuad.items():                                # percentage in each corner
        aj_.text(0.98 if i else 0.02, 0.97 if j else 0.03, f"{100 * k / N:.0f} %", transform=aj_.transAxes,
                 ha="right" if i else "left", va="top" if j else "bottom", fontsize=cfg.fig_font_pt - 1, color=t1)
    rho = stats.spearmanr(R[u_], h[u_]) if N >= 3 else None       # rank correlation R̂-h_φ
    aj_.set(xlim=(0, xmax), ylim=(0, ymax), xlabel="R̂ [µm]", ylabel="h_φ = λφ_peak/(2πΔn̂) [µm]")
    ax_.set_title(f"(a) N = {N}" + (f", Spearman ρ(R̂, h_φ) = {rho.statistic:.2f}" if rho is not None else "")   # at the very top
                  + f"; corners: % relative to ({R_nom:g}, {h_nom:g}) µm", fontsize=cfg.fig_font_pt - 0.5, loc="left")
    aj_.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=cfg.fig_font_pt - 2.5)
    # --- histogram of R̂ with the fitted populations (as observed: truncated and with the typical error)
    b = np.asarray(bins_R) if bins_R is not None and len(bins_R) > 2 else np.histogram_bin_edges(R[u_], "fd")
    ax_.hist(R[u_], b, color=c0, alpha=0.6, rwidth=0.92)          # histogram of R̂
    dt_ = truncated_distributions(R[u_], uR[u_], cfg)            # truncated shape fit
    if "models" in dt_:                                          # there is a fit
        esc = N * (b[1] - b[0])                                   # N × bin width
        for (k, q), cc, ls in zip(dt_["models"].items(), (c1, c2, t0), ("-", "--", "-.")):   # one curve per model
            ax_.plot(dt_["xg_um"], esc * q["curva"], ls=ls, color=cc, lw=1.0, label=f"{k} (ΔAIC {q['dAIC']:.1f})")
        ae_ = fig.add_subplot(gi[0, 1]); ae_.set_axis_off()       # free corner: legend of the fit curves
        ae_.legend(*ax_.get_legend_handles_labels(), loc="center", title="Fit", fontsize=cfg.fig_font_pt - 2.5,
                   title_fontsize=cfg.fig_font_pt - 2, handlelength=1.8)
    ax_.set_ylabel("counts"); ax_.tick_params(labelbottom=False)
    # --- histogram of h_φ (horizontal)
    ay_.hist(h[u_], np.histogram_bin_edges(h[u_], "fd"), orientation="horizontal", color=c0, alpha=0.6, rwidth=0.92)
    ay_.axhline(np.median(h[u_]), color=c1, lw=0.9, label=f"median {np.median(h[u_]):.2f}")   # median of h
    ay_.set_xlabel("counts"); ay_.tick_params(labelleft=False)
    ay_.legend(loc="upper right", fontsize=cfg.fig_font_pt - 2.5)
    # --- model comparison table
    if "models" in dt_:                                          # there is a fit
        row_list = [f"{'model':9s} {'ΔAIC':>5s} {'weight':>5s} {'mean':>6s} {'g1':>5s} {'≤R_nom':>6s}"]   # header
        for k, q in dt_["models"].items():                       # one row per model
            row_list.append(f"{k:9s} {q['dAIC']:5.1f} {q['weight']:5.2f} {q['mean_um']:6.2f} {q['skewness']:5.2f} "
                         f"{100 * q['frac_obs_below_nom']:5.0f}%")
        row_list.append(f"{'sample':9s} {'':5s} {'':5s} {np.mean(R[u_]):6.2f} {dt_['sample_skewness']:5.2f} "
                     f"{100 * dt_['frac_below_nom']:5.0f}%")
        row_list.append(f"95 % CI: g1 [{dt_['CI_skewness'][0]:.2f}, {dt_['CI_skewness'][1]:.2f}], ≤R_nom "
                     f"[{100 * dt_['CI_frac_below_nom'][0]:.0f}, {100 * dt_['CI_frac_below_nom'][1]:.0f}] %")
        at_.text(0, 1.0, f"R̂ ≥ {R_min:g} µm (cutoff) and per-particle error\n"
                 "mean, g1: population; ≤R_nom: observed\n" + "\n".join(row_list),
                 family="monospace", fontsize=cfg.fig_font_pt - 2.3, va="top", ha="left", transform=at_.transAxes)
        print("  ► " + distributions_text(dt_).replace("\n", "\n    "), flush=True)   # also to the console / log
    else:
        at_.text(0, 1.0, dt_.get("warning", ""), fontsize=cfg.fig_font_pt - 1.5, va="top", transform=at_.transAxes, color=t1)
    # --- (b) h_φ/2R̂ vs R̂: does the departure from a sphere depend on size?
    q_ = h / (2 * R)                                              # ratio (1 = ideal sphere)
    for m, cc in ((u_ & conf, c0), (u_ & ~conf, c1)):             # same colours as (a)
        aq_.plot(R[m], q_[m], "o", ms=3, color=cc, mec="w", mew=0.3)
    if (fin & ~used_sel).any():                                     # outliers hollow
        aq_.plot(R[fin & ~used_sel], q_[fin & ~used_sel], "o", ms=3, mfc="none", mec=t2, mew=0.6)
    aq_.axhline(1, color=t1, lw=0.8, ls="--", label="sphere (1)")
    aq_.axhline(np.median(q_[u_]), color=c1, lw=0.9, label=f"median {np.median(q_[u_]):.2f}")
    aq_.axvspan(0, R_min, color=t2, alpha=0.12, lw=0)             # truncated zone
    rq = stats.spearmanr(R[u_], q_[u_]) if N >= 3 else None       # does it depend on size?
    aq_.set(xlim=(0, xmax), xlabel="R̂ [µm]", ylabel="h_φ / 2R̂ = φ_peak / φ_fit",
            title="(b) measured peak / peak of the fitted sphere" + (f"\nSpearman ρ = {rq.statistic:.2f} (p = {rq.pvalue:.2g})"
                                                                     if rq is not None else ""))
    aq_.legend(loc="best", fontsize=cfg.fig_font_pt - 2.5)
    fig.suptitle(title_txt, fontsize=cfg.fig_font_pt + 0.5, y=0.995)
    # h_φ uses the Δn̂ of the SAME fit that gives R̂ (φ_fit = 4πΔn̂R̂/λ), so h_φ = 2R̂·φ_peak/φ_fit is an identity:
    # closeness to the line h_φ = 2R̂ and ρ(R̂, h_φ) hold by construction. See M10-M12 for quantities that do not use Δn̂.
    fig.text(0.0, 0.0, "Caution: h_φ uses the Δn̂ of the same fit that gives R̂, so h_φ = 2R̂·φ_peak/φ_fit (identity). Being close to "
             "h_φ = 2R̂ and ρ(R̂, h_φ) hold by construction;\n(b) only measures how far the measured peak departs from the model peak "
             "(aperture + shape). Quantities without Δn̂: figures M10-M12.", ha="left", va="top", fontsize=cfg.fig_font_pt - 2,
             color=t1, transform=fig.transFigure)
    _save_fig(fig, d, filename, cfg)
    return dt_

def f14_radius_height(r, cfg, d):
    """F14. Are the particles in the low (high) part of the R histogram the same ones that fall in the low
    (high) part of the h_φ histogram, and is the R population symmetric or skewed once the cutoff at R_min is accounted for?
    Caution when reading ρ(R̂, h_φ): both quantities come from the same phase and share Δn̂, so part of the correlation holds
    by construction; the informative part is the departure from h_φ = 2R̂ (panel b)."""
    e = r["statistics"]                                          # statistics of the field (§12)
    sel = np.asarray(e["sel"], bool)                              # isolated particles with flag 0
    conf = np.asarray(e["confirmed"], bool)[sel]                 # confirmed by the checkerboard, in the order of R_um
    us = e["R"].get("used_sel", np.ones(int(sel.sum()), bool))      # not χ² outliers
    _radius_height_figure(e["R_um"], e["u_R_um"], e["h_um"], e["u_h_um"], conf, us, cfg, d, "F14_radius_height",
                         "F14. Fitted radius R̂ vs phase height h_φ (isolated, flag 0)",
                         bins_R=np.asarray(e["R"]["bins_D_um"]) * 0.5 if "bins_D_um" in e["R"] else None)

def f9_held_out(r, cfg, d):
    """F9. Does the forward model (reconstructed object + pupil) predict the images of LEDs it did NOT use as well as the used ones?"""
    v = r["validation"]["held_out"]                              # held-out results
    fig = plt.figure(figsize=(cfg.fig_width_in, 5.4))             # figure
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])          # panel grid
    dx = cfg.dx_um                                                # LR pixel
    # measured, predicted and mask of the first example
    m, p, msk = v["example_measured"][0], v["example_predicted"][0], v["example_mask"][0] > 0
    lim = np.percentile(m[msk], [0.5, 99.5])                      # shared scale
    f, c = v["example_led"][0]                                    # LED of the example
    for j, (img, t) in enumerate(((m, f"(a) measured, held-out LED ({f},{c})"), (p, "(b) predicted"))):  # (a) measured and (b) predicted
        a = fig.add_subplot(gs[0, j])
        _draw_image(a, img, dx, "cividis", lim, cfg.fig_bar_um, "I (normalised)", fig)
        a.set_title(t)
    a = fig.add_subplot(gs[0, 2])                                 # (c) scatter panel
    # 2D histogram predicted vs measured
    a.hist2d(p[msk], m[msk], bins=80, range=[lim, lim], cmap="Blues", cmin=1, norm=matplotlib.colors.LogNorm())
    a.plot(lim, lim, color=cfg.fig_ink[0], lw=0.8, label="1:1")  # 1:1 line
    # correlation
    a.set(xlabel="I predicted", ylabel="I measured", title=f"(c) pixels, ρ = {np.corrcoef(p[msk], m[msk])[0, 1]:.2f}", aspect="equal")
    a.legend(loc="upper left"); a.ticklabel_format(style="sci", scilimits=(-2, 3))
    a = fig.add_subplot(gs[1, :])                                 # (d) bottom panel
    dist = np.hypot(v["row"] - cfg.on_axis_led[0], v["col"] - cfg.on_axis_led[1])  # distance to the axis [steps]
    ring_mask = np.digitize(dist, cfg.fig_ring_steps)             # exposure ring
    for q in range(len(cfg.fig_ring_steps) + 1):               # each ring
        for us, mk, ms in ((True, "o", 3), (False, "s", 6)):      # used (circles) and held-out (squares)
            s = (ring_mask == q) & (v["used_flag"] == us)                # selection
            # χ²_red per LED
            a.semilogy(dist[s], v["chi2r"][s], mk, ms=ms, color=cfg.fig_sequential[q], mfc=cfg.fig_sequential[q] if us else "none", mew=1.0)
    # legend: used, held-out and rings
    a.legend(handles=[Line2D([], [], color=cfg.fig_ink[1], marker="o", ls="", label=f"used (median {v['chi2r_used_median']:.1f})"),
                      Line2D([], [], color=cfg.fig_ink[1], marker="s", mfc="none", ls="", ms=6,
                             label=f"held-out (median {v['chi2r_held_out_median']:.1f}; with fitted gain+background {v['chi2r_held_out_fitted_median']:.1f})")]
             + [Line2D([], [], color=c_, marker="o", ls="", label=f"ring {q}") for q, c_ in enumerate(cfg.fig_sequential)], ncol=3)
    a.axhline(1, color=cfg.fig_ink[2], lw=0.6)                  # reference χ² = 1
    a.set_ylim(top=a.get_ylim()[1] * 30)                     # room for the legend
    a.set(xlabel="distance to the axis [LED steps]", ylabel="χ²_red per LED", title="(d) χ²_red: used vs held-out")
    fig.tight_layout()
    _save_fig(fig, d, "F9_held_out", cfg)

def f10_checkerboard(r, cfg, d):
    """F10. Does the same structure appear in two reconstructions with disjoint dark-field LEDs (parity of row + col)?
    Phase of each half with its accepted particles, and FRC between them (1/7 threshold)."""
    v = r["validation"]["checkerboard"]                                # checkerboard results
    fig = plt.figure(figsize=(cfg.fig_width_in, 3.4))             # figure
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9])         # grid
    for j, (k, t) in enumerate((("A", "(a) half A (row + col even)"), ("B", "(b) half B (odd)"))):  # halves A and B
        a = fig.add_subplot(gs[0, j])                             # panel
        fi = np.angle(v[f"obj_{k}"])                              # phase of the half
        _draw_image(a, fi, v["dx_hr_um"], *_phase_cmap(fi), cfg.fig_bar_um, "φ [rad]", fig)  # image
        # accepted particles of the half
        a.plot(v[f"yx_{k}"][:, 1], v[f"yx_{k}"][:, 0], "o", mfc="none", mec=cfg.fig_colours[1], ms=4, mew=0.5)
        a.plot(v["yx_conf"][:, 1], v["yx_conf"][:, 0], "o", mfc="none", mec=cfg.fig_colours[0], ms=4, mew=0.7)  # confirmed
        a.set_title(f"{t}: {v['n_' + k]} accepted")
    a = fig.add_subplot(gs[0, 2])
    a.plot(v["frc_f"], v["frc"], color=cfg.fig_colours[0])        # FRC curve
    a.axhline(1 / 7, color=cfg.fig_ink[2], lw=0.6, ls="--", label="1/7")  # 1/7 threshold
    # expected frequency NA_synth/λ
    a.axvline(v["frc_expected_um_inv"], color=cfg.fig_colours[1], lw=0.6, ls=":", label="NA_synth/λ")
    a.set(xlabel="spatial frequency [µm⁻¹]", ylabel="FRC", title=f"(c) {v['n_match']} matched (blue)")
    a.legend()
    fig.tight_layout()
    _save_fig(fig, d, "F10_checkerboard", cfg)

def f13_calibration(r, cfg, d):
    """F13. Which part of the field is not used (fixed dust on the optics, seen in the flat without sample) and are the darks
    of all acquisitions (those of each field and that of the flat) the same?"""
    s = r["sensor"]                                               # sensor
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 3.0), gridspec_kw=dict(width_ratios=[1, 1.3]))  # 2 panels
    if s.flat_rel is not None:                                    # (a) relative flat
        dx = cfg.dx_um                                            # pixel
        # image
        _draw_image(ax[0], s.flat_rel, dx, "gray", np.percentile(s.flat_rel, [0.5, 99.5]), cfg.fig_bar_um, "flat / median", fig)
        if s.fixed_mask is not None and s.fixed_mask.any():   # there is a fixed mask
            ax[0].contour(s.fixed_mask, [0.5], colors=[cfg.fig_colours[1]], linewidths=0.8,  # its contour
                          extent=[0, s.flat_rel.shape[1] * dx, s.flat_rel.shape[0] * dx, 0], origin="upper")
        ax[0].set_title(f"(a) bright-field flat: fixed mask {100 * (s.fixed_mask.mean() if s.fixed_mask is not None else 0):.1f} %")
    else:
        ax[0].text(0.5, 0.5, "no flat", ha="center", transform=ax[0].transAxes); ax[0].set_axis_off()
    # median of the darks of all acquisitions
    darks_by_t = dark_summary([os.path.join(cfg.data_path, dict(cfg.legacy_folders)["dark"])] + list(cfg.extra_darks), cfg)
    if darks_by_t:                                                       # there are data
        cs = sorted(set(c for c, *_ in darks_by_t), key=_natural_order)  # folders in natural order
        for t, mk in zip(sorted(set(t for _, t, *_ in darks_by_t)), "os^dv"):  # one marker per exposure time
            y = [next((m for c_, t_, m, _ in darks_by_t if c_ == c and t_ == t), np.nan) for c in cs]  # median per folder
            ax[1].plot(range(len(cs)), y, mk, ms=3.5, label=f"{t} ms")  # points
        ax[1].set_xticks(range(len(cs)), [c.split("/")[0] for c in cs], rotation=45, ha="right", fontsize=cfg.fig_font_pt - 2)
        ax[1].set(ylabel="median dark [DN]", title=f"(b) dark frames of all acquisitions ({s.n_darks} per exposure time)")
        ax[1].legend(fontsize=cfg.fig_font_pt - 2, ncol=2)
    fig.tight_layout()
    _save_fig(fig, d, "F13_calibration", cfg)

def figures(r, ds, stack, cfg):
    """Figures F1-F13 of one field in <results_dir>/figs. `fig_list` selects which ones (empty = all except F13, which is
    made only on request); F9 and F10 only if that validation was run. Returns the folder."""
    apply_style(cfg)                                                   # shared style
    d = os.path.join(cfg.results_dir, "figs")                  # folder
    q = lambda n: not cfg.fig_list or n in cfg.fig_list     # empty fig_list = all
    # each figure only if it is in fig_list (or if the list is empty)
    if q("F1"):
        f1_sensor(ds, r["sensor"], cfg, d)
    if q("F2"):                                                   # F2 geometry
        f2_geometry(r["reconstruction"], stack, cfg, r["validation"]["check_results"], d)
    if q("F3"):                                                   # F3 convergence
        f3_convergence(r, cfg, d)
    if q("F4"):                                                   # F4 reconstruction
        f4_reconstruction(r, cfg, d)
    if q("F5"):                                                   # F5 pupil
        f5_pupil(r, cfg, d)
    if q("F6"):                                                   # F6 detection
        f6_detection(r, cfg, d)
    if q("F7"):                                                   # F7 profile of one particle
        f7_profile(r, cfg, d)
    if q("F8"):                                                   # F8 histograms
        f8_histograms(r, cfg, d)
    if q("F11"):                                                  # F11 mean profile of the field
        f11_region_profile(r, cfg, d)
    if q("F14"):                                                  # F14 radius vs height
        f14_radius_height(r, cfg, d)
    if q("F12"):                                                  # F12 gallery of fits
        f12_fits(r, cfg, d)
    if "held_out" in r["validation"] and q("F9"):                # F9 held-out (if it was run)
        f9_held_out(r, cfg, d)
    if "checkerboard" in r["validation"] and q("F10"):                 # F10 checkerboard (if it was run)
        f10_checkerboard(r, cfg, d)
    if q("F13") and cfg.fig_list:                            # only when requested (shared calibration)
        f13_calibration(r, cfg, d)
    return d                                                      # figures folder

# %% [markdown]
# ## 12. Running one field and its report

# **What it does.** `run_pipeline(cfg)` chains every stage on the field in `cfg.data_path`:
#     load → sensor → preprocessing → geometry → reconstruction → detection → classification → metrology →
#     reclassification → [checkerboard, held-out LEDs] → statistics → checks → [synthetic gate] → figures

# Every stage goes through the cache (§1) and its key includes the key of the previous stage: a change upstream redoes everything downstream.

# While it runs it prints a summary of the detection, the checkerboard and the statistics, so a problem shows up without waiting for the end.
# `report_text` summarises the run: values with standard uncertainty (k = 1), PASS/FAIL and the time of each stage.

# **Options used by §12b.** `validation` (which of checkerboard and held-out LEDs to run), `gate` (with several fields the gate runs
# only once), `fixed_geo` and `fixed_sensor` (geometry and sensor taken from the shared calibration).

# %%
def _field_statistics(cls, aj, cfg, conf_yx):
    """Statistics of one field. Uses the 'isolated' particles with flag 0 and finite R. Computes the height h_φ = λφ_peak/(2πΔn̂)
    (does not assume a spherical shape; biased low by the aperture filtering), u_h = h·u_Δn/Δn, and marks the particles confirmed
    by the checkerboard. Returns the statistics of R (all, confirmed only, and including those at a bound) and of h."""
    sel = (cls["category"] == "isolated") & (aj["flag"] == 0) & np.isfinite(aj["R_um"])  # isolated, flag 0 and finite R
    sel &= np.nan_to_num(aj["chi2_red"], nan=np.inf) < cfg.stat_chi2_max  # and described by a sphere
    conf = np.zeros(len(sel), bool)                               # confirmed
    if len(conf_yx):                                              # positions confirmed by the checkerboard
        m = match_detections(dict(y_um=cls["y_um"], x_um=cls["x_um"], field_area_um2=cls["field_area_um2"]),  # match against them
                         dict(y_um=conf_yx[:, 0], x_um=conf_yx[:, 1]), cfg.val_tol_match_um)
        conf[m["i_A"]] = True                                     # mark
    h = cls["peak_phase"] * cfg.lambda_um / (2 * np.pi * aj["dn"])  # height h_φ = λφ_peak/(2πΔn)
    uh, uR = np.abs(h * aj["u_dn_est"] / aj["dn"]), np.hypot(aj["u_R_est_um"], aj["u_R_dn_um"])   # statistical only
    sR = float(np.hypot(cfg.met_u_sys_R_um, cfg.met_dRdh_um_mm * cfg.met_u_h_mm))      # shared systematics
    sdn = float(np.hypot(cfg.met_u_sys_dn, cfg.met_ddndh_mm * cfg.met_u_h_mm))  # same for Δn
    sh = float(np.median(h[sel]) * sdn / np.median(aj["dn"][sel])) if sel.any() else 0.0   # h ∝ 1/Δn
    # statistics of R with statistical u and shared systematic
    est = lambda s: statistics(aj["R_um"][s], uR[s], cfg, aj["chi2_red"][s], sR)
    # isolated particles with some parameter at a bound
    bound = (cls["category"] == "isolated") & np.isfinite(aj["R_um"]) & (aj["flag"] & 2 > 0)
    pc = [q for c in aj["param_at_bound"][bound] for q in str(c).split(",") if q]  # which parameters ended at a bound
    # all statistics: R, h, R of the confirmed ones and R including those at a bound
    return dict(sel=sel, confirmed_all=conf, confirmed=conf & sel, R_um=aj["R_um"][sel], h_um=h[sel], dn=aj["dn"][sel],
                u_R_um=uR[sel], u_h_um=uh[sel], R=est(sel), h=statistics(h[sel] / 2, uh[sel] / 2, cfg, aj["chi2_red"][sel], sh / 2),
                R_confirmed=est(sel & conf) if (sel & conf).sum() >= 3 else {}, u_sys_dn=sdn, n_at_bound=int(bound.sum()),
                bound_per_param={q: pc.count(q) for q in sorted(set(pc))},
                R_with_bound=est(sel | bound) if (sel | bound).sum() >= 3 else {})

def _category_summary(cls):
    """Categories of the candidates on one line (to follow the run live)."""
    c = dict(zip(*np.unique(np.asarray(cls["category"]).astype(str), return_counts=True)))  # count per category
    return ", ".join(f"{k} {int(n)}" for k, n in sorted(c.items())) or "no candidates"  # text

def run_pipeline(cfg: Config, full_run=True, validation=("checkerboard", "held_out"), gate=True, fixed_geo=None, fixed_sensor=None):
    """Full pipeline on `cfg.data_path`. `full_run=False`: no checkerboard, held-out LEDs, external gate or figures (used by the gate).
    `validation`: which of checkerboard/held-out LEDs to run; `gate`: external synthetic gate (with several fields it runs only
    once, §12b); `fixed_geo` = (Geometry, cache key) of another field (§12b, multi_geometry = 'shared').
    Returns a dict per stage + 'timings' [s] + cache 'entry_keys'."""
    T, K, r = {}, {}, {}                                          # timings, keys and results
    def E(name, fn, funcs, *prev_keys):                       # cached stage; key chained to the previous ones
        """Runs (or reads from the cache) the stage `name`; its key depends on the code of `funcs` and on the previous stages."""
        K[name] = _cache_key(cfg, funcs, *[K[p] for p in prev_keys])  # key = code + parameters + keys of the previous stages
        return _stage(name, fn, cfg, K[name], T)              # compute or read from the cache
    print(f"== FPM run: {cfg.data_path} → {cfg.results_dir}", flush=True)  # header in the log
    t0 = time.time()                                              # clock
    inv = inventory(cfg.data_path, cfg)                               # file inventory
    K["signature"], T["inventory"] = inv[-1], round(time.time() - t0, 1)  # signature and time
    if fixed_sensor is not None:                                  # sensor from another field (§12b local): the flat is only used by §3
        inv = (inv[0], dict(inv[1], reference={}), *inv[2:])     # without flat
    if not cfg.cache_load:   # do not write the raw stack (hundreds of MB)
        K["load"] = _cache_key(cfg, [load_data], K["signature"])            # key without storing the load
        ds = load_data(cfg, inv)                                     # load
    else:
        ds = E("load", lambda: load_data(cfg, inv), [load_data], "signature")  # cached load
    if fixed_sensor is None:                                          # own sensor
        r["sensor"] = sen = E("sensor", lambda: characterize_sensor(ds, cfg), [characterize_sensor], "load")  # cached
    else:                                                     # shared sensor: its key chains what follows
        r["sensor"] = sen = fixed_sensor[0]                           # sensor from the shared calibration
        K["sensor"], T["sensor"] = f"shared:{fixed_sensor[1]}", 0.0  # its key
    t0 = time.time()                                              # clock
    stack = preprocess(ds, sen, cfg)                              # preprocessing (fast: not cached)
    T["preproc"] = round(time.time() - t0, 1)                     # time
    ds = replace(ds, img=None, var=None, sat=None, flat=None)   # the raw stack is no longer used (F1 only reads ds.darks_by_t): saves memory
    if fixed_geo is None:                                          # own geometry
        geo = E("geometry", lambda: prepare_geometry(stack, cfg), [preprocess, prepare_geometry], "sensor")  # cached
    else:                                                     # geometry from another field (§12b): its key chains what follows
        geo, K["geometry"], T["geometry"] = fixed_geo[0], f"shared:{fixed_geo[1]}:{K['signature']}", 0.0
    r["reconstruction"] = rec = E("reconstruction", lambda: reconstruct_dataset(stack, cfg, geo=geo),  # cached reconstruction
                                  [preprocess, reconstruct_dataset], "geometry")
    obj, dx, nas = rec["obj"], rec["dx_hr_um"], rec["na_synth"]    # object, HR pixel and NA_synth
    dust_mask = getattr(sen, "fixed_mask", None)                 # fixed dust (LR, camera) → HR grid of the object
    dust_mask = None if dust_mask is None else np.kron(dust_mask, np.ones((rec["u"], rec["u"]), bool))  # to the HR grid
    det = E("detection", lambda: _detect(obj, dx, cfg, exclude=dust_mask), [_detect], "reconstruction")  # detection
    # geometric classification
    r["classification"] = cls = E("classification", lambda: classify(obj, det, dx, nas, cfg), [classify], "detection")
    # fit of each candidate
    r["metrology"] = aj = E("metrology", lambda: fit_particles(obj, cls, dx, nas, cfg, coverage=rec["coverage_k"]),
                             [fit_particles], "classification")
    # decision based on the fit
    r["classification"] = cls = E("reclassification", lambda: reclassify(cls, aj, cfg), [reclassify], "metrology")
    n_ac = len(_accepted_idx(cls))                               # LIVE result (field log and Spyder console)
    # print a summary of the detection
    print(f"  ► detection [{det.get('method_name', 'v1')}]: {len(cls['category'])} candidates, {det.get('n_extended', 0)} extended, "
          f"{100 * float(np.mean(det['artifact_mask'])):.1f} % of the field in artifacts; categories: {_category_summary(cls)}; "
          f"ACCEPTED {n_ac}" + ("   ⚠ NO particle accepted: check F6 before going on" if n_ac == 0 else ""), flush=True)
    v = r["validation"] = {}                                      # validations
    if full_run and "checkerboard" in validation:                      # checkerboard
        # its two reconstructions (own cache)
        halves_res = E("checkerboard_halves", lambda: checkerboard_halves(stack, cfg, geo), [checkerboard_halves, preprocess], "geometry")
        # detection and fit in the halves
        v["checkerboard"] = E("checkerboard", lambda: checkerboard(halves_res, cfg, dust_mask), [checkerboard], "checkerboard_halves", "metrology")
        del halves_res                                                   # free memory
        # summary
        print(f"  ► checkerboard: accepted A/B = {v['checkerboard']['n_A']}/{v['checkerboard']['n_B']}, matched {v['checkerboard']['n_match']} "
              f"(by chance {v['checkerboard']['expected_by_chance']:.2f})", flush=True)
    if full_run and "held_out" in validation:                    # held-out LEDs
        v["held_out"] = E("held_out", lambda: held_out(stack, cfg, geo), [held_out, preprocess], "geometry")  # cached
    conf = v.get("checkerboard", {}).get("yx_conf", np.zeros((0, 2)))  # confirmed positions
    r["statistics"] = E("statistics", lambda: _field_statistics(cls, aj, cfg, conf), [_field_statistics], "reclassification",  # statistics
                         *(["checkerboard"] if "checkerboard" in v else []))
    eR = r["statistics"]["R"]                                    # statistics of R
    # print the summary of the statistics of R
    print("  ► statistics of R: " + (f"N = {eR['N_used']} (χ² outliers {eR['N_outlier']}), R̄ = "
          f"{_pm(eR['D_mean_um'] / 2, eR['u_D_mean_um'] / 2)} µm, spread {eR['D_disp_um'] / 2:.3f} µm"
          if "D_mean_um" in eR else eR.get("warning", "no statistics")), flush=True)
    v["check_results"] = consistency_checks(rec, stack, cfg, cls)    # consistency checks
    if os.path.exists(os.path.join(cfg.data_path, "truth.json")):  # the data itself are synthetic
        v["gate"] = dict(_compare_to_truth(rec, cls, aj, cfg.data_path, sen, cfg), data_path="this run")  # gate on this same run
    elif full_run and gate:                                       # external gate
        t0 = time.time()                                          # clock
        v["gate"] = synthetic_gate(cfg)                           # run the gate
        T["synthetic_gate"] = round(time.time() - t0, 1)          # time
    if full_run:                                                  # figures
        t0 = time.time()
        r["dir_figs"] = figures(r, ds, stack, cfg)                 # make the figures
        T["figures"] = round(time.time() - t0, 1)
    r["timings"], r["entry_keys"], r["sensor_notes"], r["_cfg_it_fpie"] = T, K, sen.notes, cfg.it_fpie  # timings, keys and notes
    return r

def report_text(r):
    """Text summary of a run (standard uncertainties, k = 1, unless stated otherwise)."""
    s, rec, cls, v = r["sensor"], r["reconstruction"], r["classification"], r["validation"]  # parts of the result
    g = rec["geometry"]                                          # geometry
    # linearity text
    lin = f"LE = {s.lin['LE_pct']:.2f} %" if "LE_pct" in s.lin else f"LE not measurable ({s.lin['n_levels']} t in range)"
    # sensor line
    L = [f"Sensor ({s.ptc_method}): K = {_pm(s.K_dn_e, s.u_K)} DN/e⁻, σ0² = {_pm(s.s0_dn2, s.u_s0, 2)} DN², PRNU² = {s.prnu2:.2e}, "
         f"χ²_red = {s.chi2r:.1f}; defects {int(s.defects.sum())} px ({100 * s.defects.mean():.2f} %); dark O = "
         f"{float(np.median(s.O_dn)):.1f} DN, Ḡ = {float(np.median(s.G_dn_s)):.2f} DN/s; p(cos^p) = {s.p_cos:.1f}; LED CV = "
         f"{s.cv_led:.3f} (shot noise {s.cv_expected:.1e}); {lin}",
         # geometry and reconstruction line
         f"Geometry: NA = {g['na']:.4f}, h = {g['physical']['h_mm']:.2f} mm, rot = {g['physical']['rot_deg']:.2f}°, "
         f"t = ({g['physical']['tx_mm']:.2f}, {g['physical']['ty_mm']:.2f}) mm, mirror {g['mirror']}, orientation {g['image_orientation']}; "
         f"NA_synth = {rec['na_synth']:.3f}, dx_HR = {rec['dx_hr_um']:.3f} µm; total iterations {rec['it_epry']} (= {r['_cfg_it_fpie']} "
         f"of Fpie + EPRY; plateau {rec['plateau']})",
         # categories line
         "Categories: " + ", ".join(f"{c} {n}" for c, n in zip(*np.unique(cls["category"], return_counts=True)))]
    for k, name in (("R", "R"), ("R_confirmed", "R (checkerboard-confirmed)"), ("h", "h_φ")):  # R, confirmed R and h
        e = r["statistics"].get(k, {})
        if "D_mean_um" in e:                                     # statistics available
            f = 0.5 if k != "h" else 1.0                          # R is reported as D/2; h as is
            L.append(f"{name}: N = {e['N_used']} (χ² outliers {e['N_outlier']}), mean = {_pm(e['D_mean_um'] * f, e['u_D_mean_um'] * f)} µm "
                     f"(CI95 [{e['CI_D_mean_um'][0] * f:.3f}, {e['CI_D_mean_um'][1] * f:.3f}]), spread = {e['D_disp_um'] * f:.3f} µm, "
                     f"logn median {np.exp(e['logn_mu']) * f:.3f}, ΔAIC(logn−norm) = {e['dAIC_logn_minus_normal']:.1f}"
                     + (f", z vs D_nom = {e['z_nominal']:.1f} (u includes shared systematic {e['u_sys_D_um'] * f:.3f})" if k == "R" else ""))
    est_ = r["statistics"]                                       # full statistics
    # isolated particles at a bound
    L.append(f"Isolated with some parameter at a bound (outside the main statistics): {est_['n_at_bound']}; per parameter "
             f"{est_['bound_per_param']}" + (f"; R INCLUDING THEM: N = {est_['R_with_bound']['N_used']}, mean = "
             f"{_pm(est_['R_with_bound']['D_mean_um'] / 2, est_['R_with_bound']['u_D_mean_um'] / 2)} µm"
             if "D_mean_um" in est_.get("R_with_bound", {}) else ""))
    c_ = r["classification"]                                       # classification
    structured = ~np.isin(c_["category"], ["artifact", "border"])           # candidates that are neither artifact nor border
    reasons = {m: int(np.sum(c_["reason"] == m)) for m in sorted(set(c_.get("reason", []))) if m}  # reasons for rejection by the fit
    # candidates line
    L.append(f"Candidates with structure: {int(structured.sum())} (accepted by the fit {len(_accepted_idx(c_))}; rejected by the fit: "
             f"{reasons}; the earlier phase criterion would have accepted {int(np.sum(c_.get('sphere_phase', np.zeros(len(structured), bool)) & structured))})")
    if "n_extended" in c_ and c_.get("method_name") == "v2":           # detection v2
        L.append(f"Detection v2: {c_['n_extended']} extended (large regions: dust, fibres); {c_['n_halos']} seeds absorbed "
                 f"as lobe/halo of their particle; fraction of the field in the artifact mask {float(c_['artifact_mask'].mean()):.3f}")
    elif "n_extended" in c_:                                      # detection v1
        L.append(f"Extended: {c_['n_extended']} (of which {c_['n_halos']} were the halo of a compact candidate and were NOT marked "
                 f"as artifact); fraction of the field in the artifact mask {float(c_['artifact_mask'].mean()):.3f}")
    dn, aj, sel = r["statistics"]["dn"], r["metrology"], r["statistics"]["sel"]  # Δn, fits and selection
    if len(dn):                                                   # Δn and R_V
        L.append(f"Δn (free): median {np.median(dn):.4f} ± {est_['u_sys_dn']:.4f} (shared sys.), quartiles [{np.percentile(dn, 25):.4f}, {np.percentile(dn, 75):.4f}]; "
                 f"median R_V/R̂ with Δn 0.022: {np.median(aj['R_V_um'][sel] / aj['R_um'][sel]):.3f}, with 0.046: "
                 f"{np.median(aj['R_V_alt_um'][sel] / aj['R_um'][sel]):.3f}; median χ²_red {np.median(aj['chi2_red'][sel]):.2f}")
    if "checkerboard" in v:                                            # checkerboard
        a = v["checkerboard"]
        L.append(f"Checkerboard (LEDs {a['n_leds']}, BF {a['n_bf']} in both): accepted A/B = {a['n_A']}/{a['n_B']}, matched {a['n_match']} "
                 f"(by chance {a['expected_by_chance']:.2f}), R compatible {a['n_R_compat']}; FRC 1/7 at {a['frc_cutoff_um_inv']:.3f} µm⁻¹ "
                 f"(expected NA_synth/λ = {a['frc_expected_um_inv']:.3f})")
    if "held_out" in v:                                          # held-out LEDs
        q = v["held_out"]
        L.append(f"Held-out ({int((~q['used_flag']).sum())} LEDs): median χ²_red used {q['chi2r_used_median']:.2f}, held-out "
                 f"{q['chi2r_held_out_median']:.2f} (gain+background fitted {q['chi2r_held_out_fitted_median']:.2f})")
    G = v.get("gate", {})                                         # gate
    if "PASS" in G:
        L.append(f"Synthetic gate {'PASS' if G['PASS'] else 'FAIL'} ({G['data_path']}): recall {G['recall_measurable']:.2f}, precision "
                 f"{G['precision']:.2f}, N = {G['N']}, bias R {G['bias_R_um']:+.3f} (u {G['u_R_median_um']:.3f}) µm, coverage R "
                 f"{G['coverage_R']:.2f}, bias Δn {G['bias_dn']:+.4f} (u {G['u_dn_median']:.4f}), coverage Δn {G['coverage_dn']:.2f}; "
                 f"NA {G['na'][0]:.4f} (truth {G['na'][1]}), h {G['h_mm'][0]:.2f} mm (truth {G['h_mm'][1]}), z_K {G['z_K']:.1f}; "
                 f"failing: {[k for k, ok in G['criteria'].items() if not ok] or 'none'}")
    # checks
    L.append("Checks: " + "; ".join(f"{k} {'OK' if ok else 'FAIL'}" + (f" ({val:.3g})" if isinstance(val, float) else "")
                                      + (f" [{note_txt}]" if k in ("phase_above_pi", "epry_cutoff") else "") for k, (val, ok, note_txt) in v["check_results"].items()))
    L.append("Sensor notes: " + " | ".join(r["sensor_notes"]))  # sensor notes
    # timings per stage
    L.append("Timings [s]: " + ", ".join(f"{k} {t:.1f}" for k, t in r["timings"].items()) + f"; total {sum(r['timings'].values()):.0f}")
    return "\n".join(L)                                           # full text

# %% [markdown]
# ## 12b. Several fields of the same sample: shared calibration, parallel analysis and combined statistics

# **What to change.** The data folder (`FPM_MULTI` or `Config.multi_root`), which contains **one subfolder per field**, and the
# results folder (`FPM_RES`). In the local version both are set in the LOCAL CONFIGURATION block at the top.

# **What `run_multi` does.**
# 0. *Finds the fields* (`discover_sets`): subfolders in format L or P (the `-dark`, `-sinmuestra` and `-prueba-HHMM` folders are
#    not fields). If some field has no flat and the root holds ONE reference folder, it is used for all of them (if there are
#    several, choose one with `flat_path`). `review_sets` leaves out fields that are empty or have fewer LEDs than the majority,
#    and warns about misplaced exposure-time folders.

# 1. *Shared calibration* (`_task_calibration`, one process with all cores): `run_pipeline` on the calibration field with the
#    darks of ALL acquisitions, the shared flat and the held-out-LED validation → `<RES>/1_calibration`.

# 2. *Each field* (`_task_set`, in parallel processes): `run_pipeline` with the sensor from the shared calibration (and also its
#    geometry and pupil if `multi_geometry='shared'`) and with the checkerboard validation → `<RES>/2_fields/<medN>`: figures,
#    `report_<medN>.txt` and a `summary` with what stage 3 needs. If `multi_gate=True`, the synthetic gate runs once,
#    in parallel with the fields.

# 3. *General analysis* (`aggregate`, `figures_multi`, `report_multi`) → `<RES>/3_general`: figures M0-M8, `report_general.txt`,
#    `particles.csv` and `sets.csv`.

# **Why separate processes and not threads.** fpm-rs uses ~1 core per reconstruction and the geometry (E18 + pupil) takes ~75 % of
# the time of a field: within a field there is almost no parallelism to exploit, across fields it is perfect. With P
# processes the total time goes from ≈ N·t to ≈ ⌈N/P⌉·t. Each child is a new `python` that runs this same file with
# `FPM_MODE=set`, with the BLAS/rayon threads set to cores/P. `fork` is not used because the rayon/BLAS threads of the
# parent process do not survive a fork and can hang it.

# **Memory.** P = min(fields, cores, 0.85·free RAM / RAM per field), with RAM per field ≈ `multi_mem_base_gb` +
# images·pixels·`multi_bytes_px` (21×21 with flat and 400×400 px: ~6 GB → 1-2 processes with 16 GB, 4 with 32 GB). Each child
# reports its actual memory peak; if the PC runs out of memory, set `multi_processes`.

# **Combined statistics** (`aggregate`; only 'isolated' with flag 0, as in §9; standard uncertainties, k = 1):
# - *Pooled population:* §9 on all fields together. The u of R̄ is also computed with a **hierarchical bootstrap**
#   (DH97 §3.8: fields resampled with replacement and particles with replacement within each), which does include the
#   field-to-field variation, ⊕ the shared systematic (the same in every field: it does not decrease with N).

# - *Statistics of the statistics* (M8): for R̄, spread of R, Δn, height and density, one value ± u per field and their
#   combination: weighted mean (1/u²), DerSimonian-Laird random effects (DL86; τ = true spread between fields),
#   Cochran's Q, I² (HT02) and the mean of the means (each field weighs the same; error = spread between fields/√k).

# - *Homogeneity of the R distributions:* Kruskal-Wallis (KW52) and k-sample Anderson-Darling (SS87; its p-value is clipped to
#   [0.001, 0.25]).

# - *Spatial distribution:* density n_i/A_i (A = usable area, without borders or artifacts) with Poisson error; homogeneity X²
#   (X²/dof ≈ 1 if the sample is uniform on the scale of a field, ≫ 1 if some zones are more crowded); Clark–Evans index with
#   Donnelly's edge correction (CE54, D78; < 1 clustered, > 1 evenly spread); fraction of 'close' particles (pairs and clusters).

# - *Structure:* Δn per field; Spearman correlation between R and Δn (fit degeneracy or inhomogeneous population);
#   h_φ/2R (≈ 1 for spheres, biased low by the aperture); mean radial profile of phase and amplitude against the
#   ideal projection √(1 − ρ²).

# - *Repeated fields:* particles at the same position of the field of view in two fields; many more than by chance mean that
#   the stage did not move.

# **Figures** (`<RES>/3_general/figs`): M0 amplitude and phase of all fields; M1 phase mosaic with the particles; M2
# histograms of R and h of the pooled population; M3 R̄ per field and cumulative distributions; M4 density, Clark–Evans and
# close particles; M5 R-Δn, h_φ-2R and Δn per field; M6 mean radial profile; M7 consistency of the calibration across fields;
# M8 statistics of the statistics; M9 R̂ against h_φ with the shape of R truncated at R_min (as F14).

# %%
RE_TEST_RUN = re.compile(r"-prueba-\d{4}$")                         # test acquisition: folder ending in -prueba-HHMM

# ---------- utilities for running locally (Spyder/Windows) and reviewing the fields ----------
def _natural_order(p):
    """Sort key with 'med2' < 'med10' (numbers compared as integers)."""
    # split numbers and text; numbers are compared as integers
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", os.path.basename(p))]

def _child_python():
    """Interpreter for the child processes: the kernel's (Spyder); if it is pythonw.exe, the python.exe next to it."""
    e = sys.executable                                            # current interpreter
    alt = os.path.join(os.path.dirname(e), "python.exe")          # python.exe in the same folder
    # pythonw.exe has no console: use python.exe
    return alt if os.path.basename(e).lower() == "pythonw.exe" and os.path.exists(alt) else e

EXCLUDED = []                                                     # fields left out (reason), for the report

def review_sets(sets, cfg):
    """Are the fields complete? Counts the sample entries (LED, t) per field, warns about exposure-time folders nested
    inside another one (e.g. 1025ms inside 18ms: _list_files does not see them) and about empty fields. Returns those that
    are run: without `multi_incomplete`, only those with as many LEDs as the majority (a reconstruction without the dark
    field must not enter the combined statistics)."""
    leg = dict(cfg.legacy_folders)                               # names of the format-L subfolders
    n, warning_list = {}, []                                            # entries per field and warnings
    for name, data_path in sets:                                     # each field
        m = os.path.join(data_path, leg["sample"]) if _is_set_L(data_path, cfg) else data_path  # sample folder (L) or the field itself (P)
        for root_, dirs, _ in os.walk(m):                         # walk the subfolders
            depth = os.path.relpath(root_, m).count(os.sep) + (root_ != m)  # depth relative to the sample folder
            for x in dirs:                                        # each subfolder
                if depth >= 1 and RE_T.match(x):                   # exposure-time folder inside another one
                    warning_list.append(f"{name}: nested exposure-time folder {os.path.relpath(os.path.join(root_, x), data_path)} "  # warning
                                  f"(move it to {os.path.relpath(m, data_path)}{os.sep}{x})")
        try:                                                      # try the inventory
            n[name] = len(inventory(data_path, cfg)[1]["sample"])  # sample entries
        except FileNotFoundError:
            n[name] = 0                                         # no data
    # typical count (median of the non-empty ones)
    typical = int(np.median([v for v in n.values() if v > 0])) if any(n.values()) else 0
    # summary on the console
    print("  field review (sample entries): " + ", ".join(f"{k} {v}" for k, v in n.items()), flush=True)
    for a in warning_list:                                              # warnings
        print("  WARNING: " + a, flush=True)
    ok = []                                                       # those that are run
    EXCLUDED.clear()                                             # reset the list of excluded fields
    for name, data_path in sets:                                     # each field
        if n[name] == 0:                                        # empty
            EXCLUDED.append(f"{name}: no sample images or dark frames")  # left out
        elif n[name] < typical and not cfg.multi_incomplete:    # incomplete
            # left out (unless multi_incomplete)
            EXCLUDED.append(f"{name}: incomplete ({n[name]} of {typical} entries; multi_incomplete=True includes it)")
        else:
            ok.append((name, data_path))                             # complete: it is run
    for x in EXCLUDED:                                           # show the excluded ones
        print(f"  WARNING: field left out: {x}", flush=True)
    if not ok:                                                    # none complete
        raise FileNotFoundError("no complete field")
    return ok

# ---------- discovery of fields ----------
def _is_set_L(d, cfg):
    """Format (L): the folder has the sample subfolder (muestraconluz)."""
    return os.path.isdir(os.path.join(d, dict(cfg.legacy_folders)["sample"]))

def _is_set_P(d, cfg):
    """Format (P): subfolders filaF_colC_color{c}; it is not a dark, flat or test-acquisition folder."""
    n = os.path.basename(d.rstrip("/"))                           # folder name
    # darks, flat, test runs or not a folder: not a field
    if n.endswith(cfg.dark_suffix) or n.endswith(cfg.flat_suffix) or RE_TEST_RUN.search(n) or not os.path.isdir(d):
        return False
    return any(RE_LED.match(x) and os.path.isdir(os.path.join(d, x)) for x in os.listdir(d))  # has filaF_colC subfolders

def _has_ref(d, cfg):
    """Does the field come with its own flat? (L: luzsinmuestra inside; P: ROOT + flat_suffix next to it)."""
    # L: reference subfolder inside; P: sibling folder with the flat suffix
    return os.path.isdir(os.path.join(d, dict(cfg.legacy_folders)["reference"])) if _is_set_L(d, cfg) else os.path.isdir(d + cfg.flat_suffix)

def _is_shared_ref(d, cfg):
    """Shared reference folder: (L) with luzsinmuestra but no sample; (P) 'X-sinmuestra' (not its -dark)."""
    n = os.path.basename(d.rstrip("/"))                           # name
    if _is_set_L(d, cfg):                                         # a field is not a reference
        return False
    # L: reference only; P: X-sinmuestra with LEDs
    return os.path.isdir(os.path.join(d, dict(cfg.legacy_folders)["reference"])) or (
        n.endswith(cfg.flat_suffix) and any(RE_LED.match(x) for x in os.listdir(d)))

def discover_sets(cfg: Config):
    """([(name, path)], shared reference | ''). Searches `multi_root` (or `data_path`): if it is a field, only that one; otherwise
    its subfolders that are fields (filter `multi_pattern`). `multi_sets` overrides the search. If some field has no flat and there
    is ONE shared reference in the root (or `flat_path`), it is used for every field that lacks one."""
    if cfg.multi_sets:                                            # explicit paths
        paths = [str(p).rstrip("/") for p in cfg.multi_sets]      # without trailing slash
        root = os.path.dirname(paths[0])                          # root = folder of the first one
    else:
        root = (cfg.multi_root or cfg.data_path).rstrip("/")           # search folder
        if _is_set_L(root, cfg) or _is_set_P(root, cfg):          # the root is already a field
            paths = [root]                                        # only that one
        else:
            # subfolders in natural order
            subs = sorted((d for d in glob.glob(os.path.join(root, cfg.multi_pattern)) if os.path.isdir(d)), key=_natural_order)
            paths = [d for d in subs if _is_set_L(d, cfg) or _is_set_P(d, cfg)]  # only those that are fields
    paths = [os.path.abspath(d) for d in paths]                   # absolute paths
    if not paths:                                                 # none
        raise FileNotFoundError(f"no fields (format L or P) in {root} with the pattern '{cfg.multi_pattern}'")
    ref = cfg.flat_path.rstrip("/")                               # shared reference given explicitly
    if not ref and not all(_has_ref(d, cfg) for d in paths):    # none given and some field has no flat
        # candidates for a shared reference in the root
        cands = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d) and d not in paths and _is_shared_ref(d, cfg))
        if len(cands) > 1:                                        # ambiguous
            raise ValueError(f"several possible shared references {cands}: choose one with Config.flat_path (or FPM_FLAT)")
        ref = os.path.abspath(cands[0]) if cands else ""          # the only one (or none)
        if not ref:                                               # none
            print("  WARNING: some fields have no flat and no shared reference was found: they run without flat (§3 tolerates it)", flush=True)
    names, seen = [], {}                                      # unique names
    for d in paths:                                                # unique names (folders with the same name in different roots)
        n = os.path.basename(d)                                   # each path
        seen[n] = seen.get(n, 0) + 1                          # count repetitions of the name
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")  # append _2, _3… if repeated
    return list(zip(names, paths)), ref                         # [(name, path)] and shared reference

def _field_setup(cfg):
    """(cfg with the shared reference and the absolute results folder, [(field, path)] without the incomplete ones, shared
    reference | '', calibration field)."""
    sets, ref = discover_sets(cfg)
    if ref:
        cfg = replace(cfg, flat_path=ref)
    sets = review_sets(sets, cfg)
    names = [n for n, _ in sets]
    return (replace(cfg, results_dir=os.path.abspath(cfg.results_dir)), sets, ref,
            cfg.multi_calibration if cfg.multi_calibration in names else names[0])

def _calibration_config(cfg, sets, ref, cal, ncpu):
    """Config of stage 1 (shared calibration): the calibration field, the dark frames of the other acquisitions, all the
    cores and the calibration figures. The sweep uses the same one, so both share its cache."""
    path = dict(sets)[cal]
    return replace(cfg, data_path=path, results_dir=os.path.join(cfg.results_dir, "1_calibration"),
                   extra_darks=tuple(d for d in _dark_folders(sets, ref, cfg) if os.path.dirname(d) != path), met_n_threads=ncpu,
                   tile_threads=min(cfg.tile_threads, ncpu), fig_list=("F1", "F2", "F3", "F5", "F9", "F13"), tag="shared_calibration")

def _fields_with_results(base):
    """Names of the fields with a saved summary in <base>/2_fields, in natural order."""
    dm = os.path.join(base, "2_fields")
    return sorted((n for n in (os.listdir(dm) if os.path.isdir(dm) else [])
                   if os.path.exists(os.path.join(dm, n, "summary.json"))), key=_natural_order)

def _load_stack(cfg, sensor):
    """Preprocessed stack of the field `cfg.data_path` with an already calibrated sensor (the flat is not needed)."""
    inv = inventory(cfg.data_path, cfg)
    return preprocess(load_data(cfg, (inv[0], dict(inv[1], reference={}), *inv[2:])), sensor, cfg)

# ---------- resources: cores, memory and process plan ----------
def _n_cores():
    """CPU cores this process can use."""
    try:
        return len(os.sched_getaffinity(0))                       # assigned cores (Linux)
    except AttributeError:                                         # macOS / Windows
        return os.cpu_count() or 1                                # machine total

def _free_memory_gb():
    """Available RAM [GB]: psutil if installed; otherwise /proc/meminfo (Linux), GlobalMemoryStatusEx (Windows;
    4 GB if it fails) or half of the physical RAM."""
    try:
        import psutil                                             # psutil
        return psutil.virtual_memory().available / 1e9            # available memory [GB]
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as f:                          # Linux
            return int(next(l for l in f if l.startswith("MemAvailable")).split()[1]) / 1e6  # MemAvailable [kB] → GB
    except (OSError, StopIteration):
        pass
    if sys.platform == "win32":                                    # Windows without psutil: GlobalMemoryStatusEx (kernel32)
        import ctypes                                             # Windows API
        class _MS(ctypes.Structure):                              # MEMORYSTATUSEX structure
            """Windows MEMORYSTATUSEX structure (free memory without psutil)."""
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("tot", "free", "tot_pag", "free_pag", "tot_v", "free_v", "ext")]
        m = _MS()                                                 # instance
        m.dwLength = ctypes.sizeof(_MS)                           # its size (required by the API)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):  # query the memory
            return m.free / 1e9                                  # free physical memory [GB]
        return 4.0                                                # if it fails, 4 GB
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9 * 0.5  # other systems: half of the physical RAM

def _rss_mb():
    """Peak resident memory of this process [MB] (ru_maxrss: kB on Linux, bytes on macOS)."""
    try:
        import resource                                           # Unix module
        m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss    # peak resident memory
        return m / 1024 ** 2 if sys.platform == "darwin" else m / 1024  # bytes on macOS, kB on Linux → MB
    except ImportError:
        return float("nan")                                       # Windows: not available

def _set_size(data_path, cfg):
    """(sample + flat entries, pixels per frame) of a field, reading a single image."""
    _, role_files, *_ = inventory(data_path, cfg)                         # inventory of the field
    n = sum(len(p) for p in role_files.values())                      # sample + flat images
    any_file = next(iter(role_files["sample"].values()))[0]               # any file
    v = cfg.window_px                                            # crop window
    return n, (v[2] ** 2 if v else _read_tiff(any_file).size)          # pixels per image

def _thread_env(h):
    """Variables that set the BLAS/OpenMP/rayon threads of the child process (they must be set BEFORE importing numpy)."""
    # one thread for BLAS: the matrices of the sphere fit are small and more threads only wait for each other
    return dict({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                  "NUMEXPR_NUM_THREADS")}, RAYON_NUM_THREADS=str(h))

def _to_list(v):
    """Tuples → lists, recursively (to pass the Config to the child processes as JSON)."""
    return [_to_list(x) for x in v] if isinstance(v, (list, tuple)) else v

def _to_tuple(v):
    """Lists → tuples, recursively (inverse of `_to_list`; the Config is immutable and uses tuples)."""
    return tuple(_to_tuple(x) for x in v) if isinstance(v, list) else v

def _cfg_to_dict(cfg):
    """Fields of `cfg` that differ from the default (JSON): so the child process uses EXACTLY the Config of the main process."""
    base = Config()                                               # default values
    # fields that differ from the default (always data_path and results_dir), as lists to pass through JSON
    return {f.name: _to_list(getattr(cfg, f.name)) for f in fields(cfg)
            if f.name in ("data_path", "results_dir") or getattr(cfg, f.name) != getattr(base, f.name)}

def _cfg_from_dict(d):
    """Config from the dict a child process receives (it only carries the fields that differ from the defaults)."""
    return replace(Config(), **{k: _to_tuple(v) for k, v in d.items()})  # default Config with those fields (lists → tuples)

def _provenance(cfg, mode):
    """What produced a result: date, Python, platform, package versions, a hash of this file and the settings that
    are passed to the child processes (`_cfg_to_dict`). Written as provenance_<mode>.json into the results folder of every run."""
    versions = {}
    for pkg in ("numpy", "scipy", "matplotlib", "fpm-rs", "tifffile", "psutil"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    src = globals().get("__file__", "")
    sha = hashlib.sha256(Path(src).read_bytes()).hexdigest() if src and os.path.isfile(src) else None
    return dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), mode=mode, python=platform.python_version(),
                platform=platform.platform(), packages=versions, script=os.path.basename(src) if src else None,
                script_sha256=sha, version=globals().get("__version__"), settings=_cfg_to_dict(cfg),
                seeds=dict(held_out=cfg.seed, bootstrap=cfg.stat_seed,
                           simulator=(cfg.val_sim_seed, cfg.val_simB_seed, cfg.val_simAp_seed),
                           paper_extra=SEED, paper_extra_n_boot=N_BOOT, sweep_ci=1, sweep_ci_n_boot=400))

# ---------- persistence of summaries ----------
def _save_obj(x, d, name):
    """Saves an object (dicts/arrays/dataclasses) as name.json + name.npz in folder d."""
    arr = {}                                                      # arrays kept apart
    meta = _to_disk(x, arr)                                       # structure for JSON
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"{name}.tmp.npz"), **arr)         # arrays to a temporary file
    os.replace(os.path.join(d, f"{name}.tmp.npz"), os.path.join(d, f"{name}.npz"))  # and rename
    _json_dump(meta, os.path.join(d, f"{name}.json"), default=str)  # structure as JSON

def _read_obj(d, name):
    """Reads an object saved with `_save_obj`."""
    with np.load(os.path.join(d, f"{name}.npz"), allow_pickle=False) as z:  # open the arrays
        return _from_disk(_json_load(os.path.join(d, f"{name}.json")), {k: z[k] for k in z.files})  # rebuild the object

def _read_stage(d_cache, name):
    """(result, key) of a stage cached by `_stage` (to share the geometry between fields)."""
    meta = _json_load(os.path.join(d_cache, f"{name}.json"))  # stage metadata
    with np.load(os.path.join(d_cache, f"{name}.npz"), allow_pickle=False) as z:  # arrays
        return _from_disk(meta["data"], {k: z[k] for k in z.files}), meta["cache_key"]  # result and key

# ---------- per-field summary (what the combined statistics need) ----------
def radial_profiles(obj, y_um, x_um, R_um, dx_um, na_synth, cfg, dz_um=None):
    """What does the profile of a sphere look like on average? Per particle: φ(ρ) [rad] and |t|(ρ), ρ = r/R̂ in rings of width
    `multi_profile_step` up to `multi_profile_rho_max`, relative to the local complex background (median in [R̂ + res, R̂ + res +
    cls_ring_um], as in §7); phase of the complex azimuthal average unwrapped from the outside in (as in F7). Empty rings
    (centre of small particles) filled by linear interpolation in ρ; NaN if the patch extends outside the field."""
    # number and width of the rings in ρ
    nb, step = int(round(cfg.multi_profile_rho_max / cfg.multi_profile_step)), cfg.multi_profile_step
    F, A = np.full((len(R_um), nb), np.nan), np.full((len(R_um), nb), np.nan)  # phase and amplitude profiles (NaN = no data)
    res, rho = cfg.lambda_um / (2 * na_synth), (np.arange(nb) + 0.5) * step  # resolution and ring centres
    dz_um = np.zeros(len(R_um)) if dz_um is None else np.nan_to_num(np.asarray(dz_um, float))  # focus Δz (0 if absent)
    for k, (y, x, R) in enumerate(zip(y_um, x_um, R_um)):         # each particle
        if not (np.isfinite(R) and R > 0 and np.isfinite(y) and np.isfinite(x)):  # no valid fit
            continue
        r_out = max(cfg.multi_profile_rho_max * R, R + res + cfg.cls_ring_um)  # outer radius of the patch
        # refocused patch
        p, i0, j0, complete = _focused_patch(obj, y / dx_um, x / dx_um, 2 * int(np.ceil(r_out / dx_um)) + 3, dz_um[k], dx_um, cfg)
        if not complete:                                          # cut by the edge
            continue
        Y, X = np.indices(p.shape)                                # coordinates
        rr = np.hypot((Y + i0) * dx_um - y, (X + j0) * dx_um - x)  # distance to the centre [µm]
        an = (rr > R + res) & (rr <= R + res + cfg.cls_ring_um)  # background ring, as in §7
        if an.sum() < 8:                                          # too few background pixels
            continue
        q = p / (np.median(p[an].real) + 1j * np.median(p[an].imag))  # field relative to the background
        ib = (rr / (R * step)).astype(int)                        # ring in ρ of each pixel
        m = ib < nb                                               # only up to ρ_max
        n = np.bincount(ib[m], minlength=nb)                      # pixels per ring
        # complex average per ring
        cq = (np.bincount(ib[m], q.real[m], nb) + 1j * np.bincount(ib[m], q.imag[m], nb)) / np.maximum(n, 1)
        v = np.flatnonzero(n > 0)                                 # rings with data
        if len(v) < 3:                                            # too few
            continue
        fi = np.unwrap(np.angle(cq[v])[::-1])[::-1]               # phase unwrapped from the outside in
        inside = (rho >= rho[v[0]]) & (rho <= rho[v[-1]])         # range of ρ with data
        F[k, inside] = np.interp(rho[inside], rho[v], fi)         # interpolate the empty rings
        # mean amplitude per ring, likewise
        A[k, inside] = np.interp(rho[inside], rho[v], (np.bincount(ib[m], np.abs(q[m]), nb) / np.maximum(n, 1))[v])
    return F, A                                                   # profiles (N, rings)

def set_summary(r, cfg, name):
    """What §12b needs from one field: accepted particles (isolated + close) with everything measured, profiles,
    downsampled image for the mosaic, usable area, geometry, sensor, validation and timings."""
    # parts of the result
    rec, cls, aj, est, v = r["reconstruction"], r["classification"], r["metrology"], r["statistics"], r["validation"]
    obj, dx = rec["obj"], rec["dx_hr_um"]                         # object and pixel
    acc = _accepted_idx(cls)                                         # accepted
    fin = lambda a, b: np.where(np.isfinite(a), a, b)             # fitted value or the one from the detection
    h = cls["peak_phase"] * cfg.lambda_um / (2 * np.pi * aj["dn"])                 # same as _field_statistics
    # accepted particles: position, R and u, Δn, h, χ², flag, category, whether it enters the statistics, confirmation, etc.
    part = dict(y_um=fin(aj["y0_um"], cls["y_um"])[acc], x_um=fin(aj["x0_um"], cls["x_um"])[acc], R_um=aj["R_um"][acc],
                u_R_um=np.hypot(aj["u_R_est_um"], aj["u_R_dn_um"])[acc], u_R_tot_um=aj["u_R_um"][acc], dn=aj["dn"][acc],
                u_dn=aj["u_dn_est"][acc], h_um=h[acc], u_h_um=np.abs(h * aj["u_dn_est"] / aj["dn"])[acc],
                chi2_red=aj["chi2_red"][acc], flag=aj["flag"][acc], category=cls["category"][acc].astype(str),
                sel=est["sel"][acc], confirmed=est["confirmed_all"][acc], D_eq_um=cls["D_eq_um"][acc],
                peak_phase=cls["peak_phase"][acc], dz_um=aj["dz_um"][acc], R_V_um=aj["R_V_um"][acc], R_V_alt_um=aj["R_V_alt_um"][acc])
    part["dz_focus_um"] = np.asarray(aj.get("dz_focus_um", np.zeros(len(aj["R_um"]))))[acc]  # focus Δz
    # radial profiles
    part["profile_phase"], part["profile_amp"] = radial_profiles(obj, part["y_um"], part["x_um"], part["R_um"], dx, rec["na_synth"], cfg,
                                                                part["dz_focus_um"])
    f = max(1, int(np.ceil(max(obj.shape) / cfg.multi_mosaic_px)))           # complex average in f×f blocks
    H2, W2 = obj.shape[0] // f, obj.shape[1] // f                 # downsampled size
    o = obj[:H2 * f, :W2 * f].reshape(H2, f, W2, f).mean((1, 3))  # complex average in f×f blocks
    H, W = obj.shape                                              # size
    b = int(np.ceil(cfg.det_edge_um / dx))                                   # border particles are not accepted: interior
    interior = cls["artifact_mask"][b:H - b, b:W - b]        # artifacts within the interior
    others = np.isin(cls["category"], ["not_sphere", "ambiguous_phase", "strong", "dn_low"])   # rejected by the fit (without 'small')
    s, g = r["sensor"], rec["geometry"]                          # sensor and geometry
    # summary: name, path, pixel, particles, usable area, interior, rejected, mosaics,
    # geometry, sensor, categories, statistics, timings and memory
    out = dict(name=name, data_path=cfg.data_path, dx_hr_um=dx, shape_hw=np.array(obj.shape), part=part,
               usable_area_um2=float(interior.size * dx ** 2 * (1 - interior.mean())), frac_artifacts=float(interior.mean()),
               rect_um=np.array([b * dx, (H - b) * dx, b * dx, (W - b) * dx]),
               others_yx=np.stack([cls["y_um"][others], cls["x_um"][others]], 1).reshape(-1, 2),
               phase_mosaic=np.angle(o).astype(np.float32), dx_mosaic_um=dx * f,
               amp_mosaic=np.abs(obj[:H2 * f, :W2 * f]).reshape(H2, f, W2, f).mean((1, 3)).astype(np.float32),
               geometry=dict(na=g["na"], h_mm=g["physical"]["h_mm"], tx_mm=g["physical"]["tx_mm"], ty_mm=g["physical"]["ty_mm"],
                              rot_deg=g["physical"]["rot_deg"]), na_synth=rec["na_synth"], n_leds=len(rec["used_leds"]),
               sensor=dict(K=s.K_dn_e, u_K=s.u_K, s0=s.s0_dn2, chi2r=s.chi2r, frac_defects=float(s.defects.mean())),
               categories={str(c): int(n) for c, n in zip(*np.unique(cls["category"].astype(str), return_counts=True))},
               statistics_R=est["R"], timings=r["timings"], rss_mb=_rss_mb())
    if "checkerboard" in v:                                            # checkerboard
        a = v["checkerboard"]                                          # its counts
        out["checkerboard"] = {k: a[k] for k in ("n_A", "n_B", "n_match", "expected_by_chance", "n_R_compat", "frc_cutoff_um_inv", "frc_expected_um_inv")}
    if "held_out" in v:                                          # held-out LEDs
        # their medians
        out["held_out"] = {k: v["held_out"][k] for k in ("chi2r_used_median", "chi2r_held_out_median", "chi2r_held_out_fitted_median")}
    return out

# ---------- workers (one process per field) ----------
def _task_set(t):
    """One field: §12 pipeline (validation as planned, no gate) + report + summary in its folder."""
    cfg = _cfg_from_dict(t["cfg"])                                  # Config of the parent process
    print(f"== field {t['name']} ({t['threads']} threads): {cfg.data_path}", flush=True)  # header in the log
    geo = _read_stage(t["geo_ref"], "geometry") if t.get("geo_ref") else None  # geometry from the shared calibration (if shared)
    sen = _read_stage(t["sen_ref"], "sensor") if t.get("sen_ref") else None  # sensor from the shared calibration
    # full pipeline, no gate
    r = run_pipeline(cfg, full_run=True, validation=tuple(t["validation"]), gate=False, fixed_geo=geo, fixed_sensor=sen)
    txt = report_text(r)                                        # report
    if sen is not None:                                        # sensor and geometry are NOT recomputed: they come from stage 1
        # if the shared calibration was used, the report says so
        txt = "\n".join(l.replace("Sensor (", "Sensor [shared calibration] (", 1).replace("Geometry: ", "Geometry [shared calibration]: ", 1)
                        for l in txt.splitlines())
    txt = (f"FIELD {t['name']}  ({cfg.data_path})\n" + "=" * 60 + "\n" + txt)  # header
    Path(cfg.results_dir, f"report_{t['name']}.txt").write_text(txt, encoding="utf-8")   # report_medN.txt
    res = set_summary(r, cfg, t["name"])                        # summary for stage 3
    _save_obj(res, cfg.results_dir, "summary")              # save it
    print(f"== field {t['name']} done: memory peak {res['rss_mb']:.0f} MB", flush=True)  # memory peak
    return res

def _task_gate(t):
    """Synthetic gate (§10), run only once for all fields (it does not depend on the data)."""
    cfg = _cfg_from_dict(t["cfg"])                                  # Config
    _save_obj(synthetic_gate(cfg), cfg.results_dir, "gate")  # run the gate and save it

def _worker_script(cfg, dest_dir):
    """.py file that each child process runs: `multi_script` (variable FPM_SCRIPT) if it exists; otherwise this same file
    (Spyder defines `__file__` when running it with F5). None if not found: then everything runs serially in this process.
    `dest_dir` is not used (kept for compatibility with the call in `run_multi`)."""
    if cfg.multi_script and os.path.exists(cfg.multi_script):     # script given explicitly
        return os.path.abspath(cfg.multi_script)
    f = str(globals().get("__file__", ""))                        # path of this file
    return os.path.abspath(f) if f.endswith(".py") else None      # None → serial execution


def _run_tasks(tasks, n_proc, script, base, on_finish=None, echo=True):
    """Runs the tasks in `n_proc` child processes (script) or serially in this process. Returns {name: ok}.
    `echo`: copies each line of the child's log LIVE to this console (prefix [name]). `on_finish(t, ok)`: called
    as soon as EACH task finishes, always in the main thread (printing and plotting in Spyder is safe there)."""
    ok, t00 = {}, time.time()                                     # result per task and clock
    children = set()                                              # live child processes (killed if the run is interrupted)
    def process_one(t):
        """Runs one task (calibration, field or gate) in a child process with its own log, or in this process if there is no script."""
        t0 = time.time()                                          # task clock
        if script is None:                                        # no script: in this process
            try:
                dict(gate=_task_gate, calibration=_task_calibration).get(t["run_mode"], _task_set)(t)  # function by mode
                rc = 0                                            # finished successfully
            except Exception:                                     # error: show it and go on
                traceback.print_exc()                             # traceback
                rc = 1                                            # failed
        else:
            log = os.path.join(base, "logs", f"{t['name']}.log")  # task log
            os.makedirs(os.path.dirname(log), exist_ok=True)      # log folder
            # child environment: threads, mode, task as JSON, no display, unbuffered UTF-8 output
            env = dict(os.environ, **_thread_env(t["threads"]), FPM_MODE=t["run_mode"], FPM_TASK=json.dumps(t), MPLBACKEND="Agg",
                       PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")   # Windows: cp1252 lacks σ, χ, →
            print(f"  → {t['name']} (log {log})", flush=True)   # notice
            no_console = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # Windows: no console window per process
            with open(log, "w", encoding="utf-8") as f:           # open the log
                # launch the child with this script; its output goes to a pipe
                p = subprocess.Popen([_child_python(), script], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=base,
                                     creationflags=no_console, text=True, encoding="utf-8", errors="replace", bufsize=1)
                children.add(p)
                try:
                    for line in p.stdout:                         # child log line by line: file + console LIVE
                        f.write(line)                             # to the file
                        f.flush()                                 # without waiting
                        if echo:                                  # with echo
                            print(f"    [{t['name']}] {line.rstrip()}", flush=True)  # to the console
                    rc = p.wait()                                 # wait for the exit code
                except BaseException:                             # interrupted (Ctrl+C) or failed: the child must not
                    p.kill()                                      # keep running in the background
                    raise
                finally:
                    children.discard(p)
            if rc:                                                # failed
                # show the last lines of the log
                print(f"  [{t['name']}] FAILED (code {rc}); last lines of the log:\n    "
                      + "\n    ".join(Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-15:]), flush=True)
        ok[t["name"]] = rc == 0                                 # OK if it exited with 0
        print(f"  [{t['name']}] {'OK' if rc == 0 else 'FAILED'} in {(time.time() - t0) / 60:.1f} min "  # progress
              f"({sum(ok.values())}/{len(tasks)} done, {(time.time() - t00) / 60:.1f} min since the start)", flush=True)
        return t                                                  # the task
    def fin(t):
        """Results of task t as soon as it finishes (without waiting for the rest)."""
        if on_finish is not None:                               # there is a function
            try:
                on_finish(t, ok.get(t["name"], False))        # call it
            except Exception as e:                                # showing must not stop the run
                print(f"  (could not show the result of {t['name']}: {e!r})", flush=True)
    def stop_children():
        """Interrupted or failed run: no child process may keep running in the background."""
        for p in list(children):
            p.kill()
    if script is None or n_proc == 1:                             # serially
        try:
            for t in tasks:                                       # each task
                fin(process_one(t))                               # run and show
        except BaseException:
            stop_children()
            raise
    else:
        with ThreadPoolExecutor(n_proc) as ex:                    # each thread only waits for its child process
            futures = [ex.submit(process_one, t) for t in tasks]
            try:
                for fu in as_completed(futures):                  # as they finish
                    fin(fu.result())                              # in the main thread, in the order they finish
            except BaseException:
                for fu in futures:
                    fu.cancel()
                stop_children()
                raise
    return ok                                                     # result per task

# ---------- combined statistics ----------
def _meta_analysis(y, u):
    """Fixed effects (weighted mean), Cochran's Q, I² (HT02) and DerSimonian-Laird random effects (DL86):
    τ² = max(0, (Q − dof)/C), C = Σw − Σw²/Σw; w* = 1/(u² + τ²)."""
    y, u = np.asarray(y, float), np.asarray(u, float)             # to arrays
    w = 1 / u ** 2                                                # weights 1/u²
    mu = float(np.sum(w * y) / w.sum())                           # weighted mean (fixed effects)
    Q, gl = float(np.sum(w * (y - mu) ** 2)), len(y) - 1          # Cochran's Q and degrees of freedom
    C = w.sum() - np.sum(w ** 2) / w.sum()                        # DerSimonian-Laird C
    tau2 = max(0.0, (Q - gl) / C) if gl > 0 and C > 0 else 0.0    # true variance between fields τ²
    ws = 1 / (u ** 2 + tau2)                                      # random-effects weights
    mu_re = float(np.sum(ws * y) / ws.sum())
    # Hartung-Knapp: variance from the observed scatter and Student t with k − 1 dof (k = 11 is small for ±1.96 u)
    u_hk = float(np.sqrt(np.sum(ws * (y - mu_re) ** 2) / (gl * ws.sum()))) if gl > 0 else np.nan
    t_hk = float(stats.t.ppf(0.975, gl)) if gl > 0 else np.nan
    # results: k, weighted mean ± u, Q, dof, p, I², τ and random-effects mean ± u
    return dict(k=len(y), mu_FE=mu, u_FE=float(np.sqrt(1 / w.sum())), Q=Q, gl=gl, p_Q=float(stats.chi2.sf(Q, gl)) if gl > 0 else np.nan,
                I2=float(max(0.0, (Q - gl) / Q)) if Q > 0 and gl > 0 else 0.0, tau=float(np.sqrt(tau2)),
                mu_RE=mu_re, u_RE=float(np.sqrt(1 / ws.sum())),
                u_HK=u_hk, CI_HK=np.array([mu_re - t_hk * u_hk, mu_re + t_hk * u_hk]))

def _hierarchical_bootstrap(D, sD, g, cfg):
    """Two-level resampling (DH97 §3.8): fields with replacement and, within each, particles with replacement;
    MLE of the mean (normal with individual error, §9) per replicate. Includes the variation BETWEEN fields, which the
    bootstrap of pooled particles ignores."""
    rng = np.random.default_rng(cfg.stat_seed)                  # seeded generator
    groups = [np.flatnonzero(g == k) for k in np.unique(g)]       # indices of each field
    mu = np.empty(cfg.stat_n_bootstrap)                            # replicate means
    for b in range(cfg.stat_n_bootstrap):                          # each replicate
        # fields with replacement and, within each, particles with replacement
        i = np.concatenate([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))] for j in rng.integers(0, len(groups), len(groups))])
        mu[b] = _mle_normal(D[i], sD[i], cfg.stat_it_mle)[0][0]    # MLE of the replicate mean
    return mu                                                     # bootstrap distribution of the mean

def clark_evans(yx, rect, cfg):
    """Are the particles random, clustered or evenly spread? R_CE = d̄_NN/E[d̄_NN] under Poisson (CE54) with Donnelly's edge
    correction (D78): E = ½√(A/n) + (0.0514 + 0.041/√n)·P/n, Var = 0.0703·A/n² + 0.037·P·√(A/n⁵).
    R_CE < 1 clustered, > 1 regular (finite-size spheres: hard exclusion → R_CE slightly > 1 even when random)."""
    y0, y1, x0, x1 = rect                                         # usable rectangle
    p = yx[(yx[:, 0] >= y0) & (yx[:, 0] <= y1) & (yx[:, 1] >= x0) & (yx[:, 1] <= x1)]  # particles inside
    n = len(p)                                                    # count
    if n < 3:                                                     # not computed with fewer than 3
        return dict(n=n, R_CE=np.nan, u_R_CE=np.nan, z=np.nan, d_nn_um=np.zeros(0))
    A, P = (y1 - y0) * (x1 - x0), 2 * ((y1 - y0) + (x1 - x0))     # area and perimeter
    d = cKDTree(p).query(p, 2)[0][:, 1]                           # nearest-neighbour distance
    E = 0.5 * np.sqrt(A / n) + (0.0514 + 0.041 / np.sqrt(n)) * P / n  # Poisson expectation with edge correction
    se = np.sqrt(0.0703 * A / n ** 2 + 0.037 * P * np.sqrt(A / n ** 5))  # its standard deviation
    # R_CE, u, z, distances and expectation
    return dict(n=n, R_CE=float(d.mean() / E), u_R_CE=float(se / E), z=float((d.mean() - E) / se), d_nn_um=d, E_um=float(E))

def _systematics(cfg):
    """Systematics shared by ALL fields (same reconstruction and same h): they do not average out across fields."""
    return float(np.hypot(cfg.met_u_sys_R_um, cfg.met_dRdh_um_mm * cfg.met_u_h_mm)), float(np.hypot(cfg.met_u_sys_dn, cfg.met_ddndh_mm * cfg.met_u_h_mm))

def aggregate(res, cfg):
    """Combined statistics of the fields: (i) pooled population of R and h (§9 on all well-fitted isolated particles) with
    the u of the mean from the hierarchical bootstrap ⊕ shared systematic; (ii) homogeneity between fields of R̄ (Q, I², τ,
    random effects) and of the distribution (Kruskal-Wallis, k-sample Anderson-Darling); (iii) spatial distribution (density
    per field, Poisson X², Clark–Evans); (iv) structure (Δn, h_φ/2R, Spearman R-Δn, mean radial profiles)."""
    sR, sdn = _systematics(cfg)                                  # shared systematics of R and Δn
    nom = [r["name"] for r in res]                              # names
    P = [r["part"] for r in res]                                  # particles of each field
    S = [p["sel"] for p in P]                                     # those that enter the statistics
    # concatenate one column over all fields
    cat = lambda k, m=None: np.concatenate([p[k][s if m is None else m(p)] for p, s in zip(P, S)])
    g = np.concatenate([np.full(s.sum(), i) for i, s in enumerate(S)])  # field of each particle
    R, uR, c2, h, uh, dn = (cat(k) for k in ("R_um", "u_R_um", "chi2_red", "h_um", "u_h_um", "dn"))  # pooled columns
    out = dict(sets=nom, u_sys_R_um=sR, u_sys_dn=sdn, group=g, R_um=R, u_R_um=uR, h_um=h, u_h_um=uh, dn=dn, chi2_red=c2)  # output
    # (i) pooled population
    out["R"] = pool = statistics(R, uR, cfg, c2, sR)             # §9 on all of them together
    sh = float(np.median(h) * sdn / np.median(dn)) if len(h) else 0.0  # systematic of h (h ∝ 1/Δn)
    out["h"] = statistics(h / 2, uh / 2, cfg, c2, sh / 2)        # statistics of h
    if "D_mean_um" in pool and len(np.unique(g[pool["used_sel"]])) >= 2:  # there is a mean and ≥ 2 fields
        u_ = pool["used_sel"]                                       # used
        bj = _hierarchical_bootstrap(2 * R[u_], 2 * uR[u_], g[u_], cfg)  # hierarchical bootstrap of D
        lo, hi = np.percentile(bj, [2.5, 97.5])                   # percentile CI
        mu, us = pool["D_mean_um"], 1.96 * 2 * sR                # mean and systematic widening
        # u of the mean: hierarchical bootstrap ⊕ systematic; widened CI
        out["R_jer"] = dict(u_D_mean_um=float(np.hypot(np.std(bj), 2 * sR)), u_D_stat_um=float(np.std(bj)),
                            CI_D_mean_um=np.array([mu - np.hypot(mu - lo, us), mu + np.hypot(hi - mu, us)]))
    # (ii) per field and homogeneity
    per_set_rows = []                                                      # per field
    for i, (p, s) in enumerate(zip(P, S)):                        # each field
        e = statistics(p["R_um"][s], p["u_R_um"][s], cfg, p["chi2_red"][s], 0.0)   # statistical only: fields are compared
        # N, statistics, median Δn and h/2R per field
        per_set_rows.append(dict(name=nom[i], N=int(s.sum()), R=e, dn_median=float(np.median(p["dn"][s])) if s.any() else np.nan,
                        h_over_2R=float(np.median(p["h_um"][s] / (2 * p["R_um"][s]))) if s.any() else np.nan))
    out["per_set"] = per_set_rows                                          # list per field
    ok = [q for q in per_set_rows if "D_mean_um" in q["R"] and q["R"]["u_D_mean_um"] > 0]  # fields with a mean and an uncertainty
    if len(ok) >= 2:                                              # at least 2
        # meta-analysis of R̄ between fields
        out["R_homogeneity"] = dict(_meta_analysis([q["R"]["D_mean_um"] / 2 for q in ok], [q["R"]["u_D_mean_um"] / 2 for q in ok]),
                                     sets=[q["name"] for q in ok])
        m = out["R_homogeneity"]                                 # result
        m["u_RE_total"] = float(np.hypot(m["u_RE"], sR))                         # ⊕ shared systematic
    usa = pool.get("used_sel", np.ones(len(R), bool))               # used
    groups_R = [R[usa & (g == i)] for i in range(len(P)) if np.sum(usa & (g == i)) >= 3]  # R per field (≥ 3)
    groups_dn = [dn[usa & (g == i)] for i in range(len(P)) if np.sum(usa & (g == i)) >= 3]  # Δn per field (≥ 3)
    if len(groups_R) >= 2:                                        # at least 2 fields
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                       # silence the warning
            ad = stats.anderson_ksamp(groups_R)                   # k-sample Anderson-Darling
        # Kruskal-Wallis and Anderson-Darling for R
        out["tests_R"] = dict(kruskal_H=float(stats.kruskal(*groups_R).statistic), kruskal_p=float(stats.kruskal(*groups_R).pvalue),
                              AD_statistic=float(ad.statistic), AD_p=float(ad.significance_level), k=len(groups_R))
        out["tests_dn"] = dict(kruskal_p=float(stats.kruskal(*groups_dn).pvalue))  # Kruskal-Wallis for Δn
    # (iii) spatial
    n_acc = np.array([len(p["R_um"]) for p in P])                 # accepted per field
    A_mm2 = np.array([r["usable_area_um2"] for r in res]) * 1e-6    # usable area [mm²]
    rho = n_acc / A_mm2                                           # density per field
    rho_g = n_acc.sum() / A_mm2.sum()                             # global density
    X2 = float(np.sum((n_acc - A_mm2 * rho_g) ** 2 / (A_mm2 * rho_g))) if rho_g > 0 else np.nan  # Poisson homogeneity X²
    ce = [clark_evans(np.stack([p["y_um"], p["x_um"]], 1), r["rect_um"], cfg) for p, r in zip(P, res)]  # Clark–Evans per field
    # densities, Poisson errors, X², dispersion index, close particles and Clark–Evans
    out["spatial"] = dict(n=n_acc, area_mm2=A_mm2, density_mm2=rho, u_density_mm2=np.sqrt(n_acc) / A_mm2, global_density_mm2=rho_g,
                           u_global_density_mm2=np.sqrt(n_acc.sum()) / A_mm2.sum(), X2=X2, gl=len(P) - 1,
                           p_X2=float(stats.chi2.sf(X2, len(P) - 1)) if len(P) > 1 else np.nan,
                           dispersion_index=X2 / (len(P) - 1) if len(P) > 1 else np.nan,
                           frac_close=np.array([np.mean(p["category"] == "close") if len(p["category"]) else np.nan for p in P]),
                           R_CE=np.array([c["R_CE"] for c in ce]), u_R_CE=np.array([c["u_R_CE"] for c in ce]),
                           z_CE=np.array([c["z"] for c in ce]), d_nn_um=[c["d_nn_um"] for c in ce])
    # (iv) structure
    if usa.sum() >= 3:                                            # at least 3 particles
        rs = stats.spearmanr(R[usa], dn[usa])                     # Spearman between R and Δn
        # Δn, h/2R and Spearman
        out["structure"] = dict(dn_median=float(np.median(dn[usa])), dn_quartiles=np.percentile(dn[usa], [25, 75]),
                                 h_over_2R_median=float(np.median(h[usa] / (2 * R[usa]))),
                                 h_over_2R_quartiles=np.percentile(h[usa] / (2 * R[usa]), [25, 75]),
                                 spearman_R_dn=float(rs.statistic), p_spearman=float(rs.pvalue))
    # phase profiles of the particles that enter
    Fp = np.concatenate([p["profile_phase"][s] for p, s in zip(P, S)]) if len(R) else np.zeros((0, 1))
    Ap = np.concatenate([p["profile_amp"][s] for p, s in zip(P, S)]) if len(R) else np.zeros((0, 1))  # amplitude profiles
    # profiles and the field of each one
    out["profile"] = dict(rho=(np.arange(Fp.shape[1]) + 0.5) * cfg.multi_profile_step, phase=Fp, amp=Ap, group=g)
    # (v) mean of the means: plain mean of the per-field means (each field weighs the same), error = s_between/√k
    pp = {}                                                       # output
    for cache_key, x in (("R", R), ("h", h)):                         # R and h
        # mean per field
        m_ = np.array([np.mean(x[(g == i) & np.isfinite(x)]) for i in range(len(P)) if np.sum((g == i) & np.isfinite(x))])
        # mean of the means ± spread/√k, and k
        pp[cache_key] = (float(np.mean(m_)) if len(m_) else np.nan,
                     float(np.std(m_, ddof=1) / np.sqrt(len(m_))) if len(m_) > 1 else np.nan, int(len(m_)))
    out["mean_of_means"] = pp                             # result
    # (vii) STATISTICS OF THE STATISTICS: for each field i a value y_i ± u_i of each quantity, and their combination across
    # fields (weighted mean 1/u², DL86 random effects, Q, I², τ) and the mean of the means (equal weights)
    def _u_ic(ic):
        """Standard uncertainty ≈ width of the 95 % CI / 3.92 (NaN if the CI is missing)."""
        return float((ic[1] - ic[0]) / 3.92) if ic is not None and np.all(np.isfinite(ic)) else np.nan
    row_list = []                                                    # one row per field
    for i, (q, p, s_) in enumerate(zip(per_set_rows, P, S)):               # each field
        e, x = q["R"], p["R_um"][s_]                              # statistics and R of the field
        f = dict(name=q["name"], N=int(s_.sum()))             # row
        if "D_mean_um" in e:                                     # with statistics
            # R̄ ± u and spread ± u
            f.update(R=(e["D_mean_um"] / 2, e["u_D_mean_um"] / 2), s=(e["D_disp_um"] / 2, _u_ic(np.asarray(e["CI_D_disp_um"])) / 2))
        elif len(x):                                              # no statistics but with data
            # plain mean ± standard error
            f.update(R=(float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan))
        dn_i, h_i = p["dn"][s_], p["h_um"][s_]                    # Δn and h of the field
        if len(dn_i) > 1:                                         # at least 2
            # median Δn ± error (1.2533·σ/√N: error of the median)
            f["dn"] = (float(np.median(dn_i)), float(1.2533 * np.std(dn_i, ddof=1) / np.sqrt(len(dn_i))))
            f["h"] = (float(np.mean(h_i)), float(np.std(h_i, ddof=1) / np.sqrt(len(h_i))))  # mean h ± standard error
        f["dens"] = (float(n_acc[i] / A_mm2[i]), float(np.sqrt(max(n_acc[i], 1)) / A_mm2[i]))  # density ± Poisson
        row_list.append(f)                                           # append the row
    meta = {}                                                     # meta-analysis
    for k in ("R", "s", "dn", "h", "dens"):                       # each quantity
        # fields with a valid value and u
        v = [(f["name"], *f[k]) for f in row_list if k in f and np.isfinite(f[k][0]) and np.isfinite(f[k][1]) and f[k][1] > 0]
        if len(v) >= 2:                                           # at least 2
            y, u = np.array([a[1] for a in v]), np.array([a[2] for a in v])  # values and u
            # meta-analysis + mean of the means
            meta[k] = dict(_meta_analysis(y, u), sets=[a[0] for a in v], y=y, u=u,
                           pp=float(np.mean(y)), u_pp=float(np.std(y, ddof=1) / np.sqrt(len(y))))
    out["per_field"], out["meta"] = row_list, meta                # results
    # (vi) are the fields really different? accepted particles that coincide (< 1 µm) at the SAME position of the field of view
    # in two fields, against the chance expectation: if the stage did not move (or the "particle" is in the optics) many coincide
    rep_ = []                                                     # pairs
    for i in range(len(P)):                                       # each pair of fields
        for j in range(i + 1, len(P)):
            # positions of each one
            a_, b_ = (dict(y_um=P[q]["y_um"], x_um=P[q]["x_um"], field_area_um2=res[q]["usable_area_um2"]) for q in (i, j))
            c_ = match_detections(a_, b_, cfg.val_tol_match_um)       # matches within < 1 µm
            # (field A, field B, matches, smaller N, expected by chance)
            rep_.append((nom[i], nom[j], c_["n_match"], min(c_["n_A"], c_["n_B"]), float(c_["expected_by_chance"])))
    out["repeated"] = rep_                                       # result
    return out                                                    # full aggregate

# ---------- combined figures (M0-M9) ----------
def _set_table(res, agg):
    """Per-field statistics indexed by name."""
    return {q["name"]: q for q in agg["per_set"]}

def m1_mosaic(res, agg, cfg, d):
    """M1. What does each reconstructed field look like, and which particles enter the statistics?"""
    k = len(res)                                                  # fields
    nc = min(k, cfg.multi_mosaic_cols)                           # columns
    nr = int(np.ceil(k / nc))                                     # rows
    fig, ax = plt.subplots(nr, nc, figsize=(cfg.fig_width_in, cfg.fig_width_in / nc * nr * 1.15 + 0.6), squeeze=False)  # panels
    # margins
    fig.subplots_adjust(left=0.02, right=0.9, bottom=0.45 / (cfg.fig_width_in / nc * nr * 1.15 + 0.6), top=0.9, wspace=0.06, hspace=0.3)
    cm, lim = _phase_cmap(np.concatenate([r["phase_mosaic"].ravel() for r in res]))  # common phase colour map
    t = _set_table(res, agg)                                      # per-field statistics
    for a, r in zip(ax.flat, res):                                # one panel per field
        ph, dm = r["phase_mosaic"], r["dx_mosaic_um"]            # downsampled phase and its pixel
        H, W = ph.shape[0] * dm, ph.shape[1] * dm                 # size [µm]
        hm = a.imshow(ph, cmap=cm, vmin=lim[0], vmax=lim[1], extent=[0, W, H, 0])  # image
        a.set_xticks([]); a.set_yticks([]); a.grid(False)         # no axes
        p = r["part"]                                             # particles
        # circles: in the statistics and confirmed (blue), in the statistics but unconfirmed (orange),
        # outside the statistics (dotted white)
        for sel, c, ls in ((p["sel"] & p["confirmed"], cfg.fig_colours[0], "-"), (p["sel"] & ~p["confirmed"], cfg.fig_colours[1], "-"),
                           (~p["sel"], "w", ":")):
            for y, x, R in zip(p["y_um"][sel], p["x_um"][sel], np.nan_to_num(p["R_um"][sel], nan=1.0)):  # each particle
                a.add_patch(plt.Circle((x, y), max(R, 1.0) * 1.6, fill=False, ec=c, lw=0.5, ls=ls))  # circle of 1.6 R
        if len(r["others_yx"]):                                    # rejected by the fit
            a.plot(r["others_yx"][:, 1], r["others_yx"][:, 0], "x", color=cfg.fig_ink[2], ms=2, mew=0.4)  # crosses
        a.plot([0.05 * W, 0.05 * W + cfg.fig_bar_um], [0.94 * H] * 2, color="w", lw=2, solid_capstyle="butt")  # scale bar
        e = t[r["name"]]["R"]                                   # statistics of the field
        # title with N and R̄
        a.set_title(f"{r['name']}\nN = {t[r['name']]['N']}" + (f", R̄ = {_pm(e['D_mean_um'] / 2, e['u_D_mean_um'] / 2, 2)} µm"
                                                                  if "D_mean_um" in e else ""), fontsize=cfg.fig_font_pt - 1.5)
    for a in ax.flat[k:]:                                         # leftover panels
        a.set_axis_off()
    fig.colorbar(hm, cax=fig.add_axes([0.92, 0.3, 0.015, 0.5])).set_label("φ [rad]")  # colour bar
    # legend
    fig.legend(handles=[Line2D([], [], color=cfg.fig_colours[0], marker="o", mfc="none", ls="", label="in statistics, confirmed (checkerboard)"),
                        Line2D([], [], color=cfg.fig_colours[1], marker="o", mfc="none", ls="", label="in statistics, unconfirmed"),
                        Line2D([], [], color=cfg.fig_ink[2], marker="o", mfc="none", ls="", label="accepted, outside the statistics"),
                        Line2D([], [], color=cfg.fig_ink[2], marker="x", ls="", label="not a sphere / ambiguous phase")],
               loc="lower center", ncol=2, fontsize=cfg.fig_font_pt - 1.5, bbox_to_anchor=(0.46, 0.0))
    fig.suptitle(f"Reconstructed phase per field (bar {cfg.fig_bar_um:g} µm)", fontsize=cfg.fig_font_pt + 1, y=0.98)  # title
    _save_fig(fig, d, "M1_mosaic", cfg)

def m3_regions(res, agg, cfg, d):
    """M3. Do the fields show the same population of radii? Mean per field with 95 % CI (statistical only) against
    the fixed- and random-effects means, and cumulative distributions per field vs the pooled one."""
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, max(2.4, 0.28 * len(res) + 1.2)))  # 2 panels
    per_set_rows = agg["per_set"]                                          # per field
    ys = np.arange(len(per_set_rows))[::-1]                                # one row per field
    for i, (y, q) in enumerate(zip(ys, per_set_rows)):                     # each field
        e = q["R"]                                                # statistics
        xi = agg["R_um"][agg["group"] == i]                       # R of its particles
        ax[0].plot(xi, np.full(len(xi), y), "|", color=cfg.fig_ink[2], ms=6, mew=0.8)     # each particle
        if "D_mean_um" in e:                                     # with statistics
            # mean with 95 % CI
            ax[0].errorbar(e["D_mean_um"] / 2, y, xerr=1.96 * e["u_D_mean_um"] / 2, fmt="s", color=cfg.fig_colours[0], ms=3.5, lw=0.9)
        elif len(xi):                                             # without statistics
            ax[0].plot(np.mean(xi), y, "s", mfc="none", mec=cfg.fig_colours[0], ms=3.5)  # plain mean
        # N on the right
        ax[0].text(1.01, y, f"N {q['N']}", transform=ax[0].get_yaxis_transform(), va="center", fontsize=cfg.fig_font_pt - 2, color=cfg.fig_ink[1])
    ax[0].set_yticks(ys, [q["name"] for q in per_set_rows], fontsize=cfg.fig_font_pt - 1.5)  # names
    m = agg.get("R_homogeneity")                                 # meta-analysis
    if m:                                                         # available
        # random-effects band
        ax[0].axvspan(m["mu_RE"] - 1.96 * m["u_RE"], m["mu_RE"] + 1.96 * m["u_RE"], color=cfg.fig_colours[1], alpha=0.2, lw=0,
                      label=f"random effects {_pm(m['mu_RE'], m['u_RE'], 3)} µm")
        # weighted mean
        ax[0].axvline(m["mu_FE"], color=cfg.fig_ink[0], lw=0.8, ls="--", label=f"weighted mean {_pm(m['mu_FE'], m['u_FE'], 3)} µm")
        # title with Q, I², τ
        ax[0].set_title(f"(a) R̄ per field: Q = {m['Q']:.1f} (dof {m['gl']}, p = {m['p_Q']:.2g}), I² = {100 * m['I2']:.0f} %, "
                        f"τ = {m['tau']:.3f} µm", fontsize=cfg.fig_font_pt)
        ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=cfg.fig_font_pt - 2)  # legend
    else:
        ax[0].set_title("(a) R̄ per field")                      # simple title
    pp = agg.get("mean_of_means", {}).get("R")            # mean of the means
    if pp and np.isfinite(pp[0]):                                 # available
        # line
        ax[0].axvline(pp[0], color=cfg.fig_colours[2], lw=1.0, ls="-.", label=f"mean of the means {_pm(pp[0], pp[1], 3)} µm")
        ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=cfg.fig_font_pt - 2)  # legend
    if len(agg["R_um"]):                                          # there are data
        ax[0].set_xlim(0, np.nanmax(agg["R_um"]) * 1.15)          # x axis
    ax[0].set(xlabel="R [µm]: | particle, ■ mean (95 % CI if N ≥ 3)")  # label
    ax[0].grid(axis="y", visible=False)                           # no horizontal grid
    R, g, usa = agg["R_um"], agg["group"], agg["R"].get("used_sel", np.ones(len(agg["R_um"]), bool))  # R, field and used
    for i in range(len(per_set_rows)):                                     # (b) each field
        x = np.sort(R[usa & (g == i)])                            # sorted R
        if len(x):                                                # available
            # cumulative distribution of the field
            ax[1].step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=cfg.fig_ink[2], lw=0.7, alpha=0.8)
    x = np.sort(R[usa])                                           # pooled
    # pooled curve
    ax[1].step(x, np.arange(1, len(x) + 1) / max(len(x), 1), where="post", color=cfg.fig_colours[0], lw=1.6, label=f"pooled (N = {len(x)})")
    ax[1].plot([], [], color=cfg.fig_ink[2], lw=0.7, label="each field")  # legend entry
    tt = agg.get("tests_R")                                       # tests
    ax[1].set(xlabel="R [µm]", ylabel="cumulative fraction", title="(b) distribution per field" + (  # title with the p of the tests
        f": KW p = {tt['kruskal_p']:.2g}, AD p = {tt['AD_p']:.2g}" if tt else ""))
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    _save_fig(fig, d, "M3_regions", cfg)

def m4_spatial(res, agg, cfg, d):
    """M4. How are the particles distributed over the sample? Density per field (Poisson) vs global, Clark–Evans index
    (random = 1) and fraction of 'close' particles (pairs/clusters)."""
    e, nom = agg["spatial"], agg["sets"]                         # spatial and names
    x = np.arange(len(nom))                                       # positions
    fig, ax = plt.subplots(1, 3, figsize=(cfg.fig_width_in, 2.6))  # 3 panels
    # (a) density per field
    ax[0].errorbar(x, e["density_mm2"], 1.96 * e["u_density_mm2"], fmt="o", color=cfg.fig_colours[0], ms=3.5, lw=0.9)
    # global band (95 % CI)
    ax[0].axhspan(e["global_density_mm2"] - 1.96 * e["u_global_density_mm2"], e["global_density_mm2"] + 1.96 * e["u_global_density_mm2"],
                  color=cfg.fig_colours[1], alpha=0.25, lw=0)
    ax[0].axhline(e["global_density_mm2"], color=cfg.fig_colours[1], lw=0.8)  # global line
    # title with X²/dof
    ax[0].set(ylabel="particles / mm²", title=f"(a) density: X²/dof = {e['dispersion_index']:.1f} (p = {e['p_X2']:.2g})")
    ax[1].errorbar(x, e["R_CE"], 1.96 * e["u_R_CE"], fmt="o", color=cfg.fig_colours[0], ms=3.5, lw=0.9)  # (b) Clark–Evans
    ax[1].axhline(1, color=cfg.fig_ink[1], lw=0.8, ls="--", label="Poisson (random)")  # reference: random
    ax[1].set(ylabel="R_CE = d̄_NN / E_Poisson", title="(b) Clark–Evans (Donnelly edge)")  # labels
    ax[1].legend(loc="best")
    ax[2].bar(x, 100 * e["frac_close"], color=cfg.fig_colours[0], width=0.6)  # (c) close particles
    ax[2].set(ylabel="close / accepted [%]", title=f"(c) particles < {cfg.cls_sep_min_um:g} µm from another")  # labels
    for a in ax:                                                  # all panels
        a.set_xticks(x, nom, rotation=45, ha="right", fontsize=cfg.fig_font_pt - 2)  # field names
    fig.tight_layout()
    _save_fig(fig, d, "M4_spatial", cfg)

def m5_structure(res, agg, cfg, d):
    """M5. Are they homogeneous spheres? R̂ vs Δn̂ (fit degeneracy or a real population), h_φ vs 2R̂ (sphere: h_φ ≈ 2R,
    biased low by the aperture) and distribution of Δn̂ per field."""
    usa = agg["R"].get("used_sel", np.ones(len(agg["R_um"]), bool))  # used
    R, dn, h, g = agg["R_um"][usa], agg["dn"][usa], agg["h_um"][usa], agg["group"][usa]  # R, Δn, h and field
    fig, ax = plt.subplots(1, 3, figsize=(cfg.fig_width_in, 2.5))  # 3 panels
    st = agg.get("structure", {})                                # structure
    ax[0].plot(R, dn, "o", ms=2.2, color=cfg.fig_colours[0], alpha=0.6)  # (a) R vs Δn
    # title with Spearman
    ax[0].set(xlabel="R̂ [µm]", ylabel="Δn̂", title=f"(a) Spearman ρ = {st.get('spearman_R_dn', np.nan):.2f} (p = {st.get('p_spearman', np.nan):.2g})")
    ax[1].plot(2 * R, h, "o", ms=2.2, color=cfg.fig_colours[0], alpha=0.6)  # (b) h vs 2R
    lim = [0, np.nanmax(np.r_[2 * R, h, 1]) * 1.05]               # limits
    ax[1].plot(lim, lim, color=cfg.fig_ink[1], lw=0.8, ls="--", label="h_φ = 2R (sphere)")  # sphere: h = 2R
    ax[1].set(xlim=lim, ylim=lim, xlabel="2R̂ [µm]", ylabel="h_φ [µm]",  # labels
              title=f"(b) median h_φ/2R̂ {st.get('h_over_2R_median', np.nan):.2f}", aspect="equal")
    ax[1].legend(loc="upper left")
    data = [dn[g == i] for i in range(len(agg["sets"]))]         # Δn per field
    pos = [i for i, x in enumerate(data) if len(x)]              # fields with data
    if pos:                                                       # available
        ax[2].boxplot([data[i] for i in pos], positions=pos, widths=0.6, showfliers=False,  # (c) boxes per field
                      medianprops=dict(color=cfg.fig_colours[1]), boxprops=dict(color=cfg.fig_ink[1]),
                      whiskerprops=dict(color=cfg.fig_ink[1]), capprops=dict(color=cfg.fig_ink[1]))
    ax[2].set_xticks(range(len(agg["sets"])), agg["sets"], rotation=45, ha="right", fontsize=cfg.fig_font_pt - 2)  # names
    # title with Kruskal-Wallis
    ax[2].set(ylabel="Δn̂", title=f"(c) Δn̂ per field (KW p = {agg.get('tests_dn', {}).get('kruskal_p', np.nan):.2g})")
    fig.tight_layout()
    _save_fig(fig, d, "M5_structure", cfg)

def m9_radius_height(res, agg, cfg, d):
    """M9. F14 with the pooled population of all fields: R̂ against h_φ with their histograms, normal /
    lognormal / gamma fit truncated at R_min, and h_φ/2R̂ against R̂. Returns the shape fit (used by the general report)."""
    conf = np.concatenate([np.asarray(r["part"]["confirmed"], bool)[np.asarray(r["part"]["sel"], bool)] for r in res]
                          or [np.zeros(0, bool)])                 # confirmed, in the same order as in `aggregate`
    us = agg["R"].get("used_sel", np.ones(len(agg["R_um"]), bool))  # not χ² outliers
    bins = np.asarray(agg["R"]["bins_D_um"]) * 0.5 if "bins_D_um" in agg["R"] else None   # bins of M2
    return _radius_height_figure(agg["R_um"], agg["u_R_um"], agg["h_um"], agg["u_h_um"], conf, us, cfg, d, "M9_radius_height",
                                f"M9. Fitted radius R̂ against the phase height h_φ: {len(res)} fields pooled", bins_R=bins)

def m6_profile(res, agg, cfg, d):
    """M6. What is the typical radial profile of phase and amplitude of a sphere, and does it change between fields? φ(ρ)/φ(0)
    and |t|(ρ), ρ = r/R̂ (refocused patches): median of all with a 16-84 % band, mean per field, MEAN OF THE MEANS (each
    field weighs the same; error = spread between fields/√k) and the ideal projection √(1 − ρ²) (unfiltered)."""
    p = agg["profile"]                                             # aggregated profiles
    # panel with the mean of the means
    _profile_panel(p["phase"], p["amp"], p["group"], cfg, d, "M6_profile", "Radial profile: all fields")

# labels for M8 and for the report: (axis, name)
META_LABELS = dict(R=("R̄ [µm]", "mean radius"), s=("s [µm]", "intrinsic spread of R"), dn=("median Δn", "index contrast"),
                 h=("h̄_φ [µm]", "mean height"), dens=("particles / mm²", "particle density"))

def m8_meta_analysis(agg, cfg, d):
    """M8. STATISTICS OF THE STATISTICS: for each quantity, the value of each field ± u (95 % CI), the weighted mean
    (1/u²), the random effects (DerSimonian-Laird; band) and the mean of the means. Q, I² and τ tell whether the
    fields differ more than their uncertainty explains."""
    meta = agg.get("meta", {})                                    # meta-analysis
    ks = [k for k in ("R", "s", "dn", "h", "dens") if k in meta]  # available quantities
    if not ks:                                                    # none
        return
    nom = agg["sets"]                                             # names
    # one panel per quantity
    fig, ax = plt.subplots(1, len(ks), figsize=(cfg.fig_width_in * max(1, len(ks) / 3.2), 0.24 * len(nom) + 1.6), sharey=True, squeeze=False)
    ys = {n: i for i, n in enumerate(nom[::-1])}                  # vertical position of each field
    for a, k in zip(ax[0], ks):                                   # each quantity
        m = meta[k]                                               # its meta-analysis
        for n, y, u in zip(m["sets"], m["y"], m["u"]):            # each field
            a.errorbar(y, ys[n], xerr=1.96 * u, fmt="s", color=cfg.fig_colours[0], ms=3, lw=0.8)  # value ± 95 % CI
        # random-effects band
        a.axvspan(m["mu_RE"] - 1.96 * m["u_RE"], m["mu_RE"] + 1.96 * m["u_RE"], color=cfg.fig_colours[1], alpha=0.2, lw=0)
        a.axvline(m["mu_FE"], color=cfg.fig_ink[0], ls="--", lw=0.8)  # weighted mean
        a.axvline(m["pp"], color=cfg.fig_colours[2], ls="-.", lw=0.9)  # mean of the means
        # title with Q and I²
        a.set_title(f"{META_LABELS[k][1]}\nQ = {m['Q']:.1f} (dof {m['gl']}), I² = {100 * m['I2']:.0f} %", fontsize=cfg.fig_font_pt - 1)
        a.set_xlabel(META_LABELS[k][0])                             # axis
        a.grid(axis="y", visible=False)                           # no horizontal grid
    ax[0, 0].set_yticks(list(ys.values()), list(ys.keys()), fontsize=cfg.fig_font_pt - 1.5)  # names
    fig.legend(handles=[Line2D([], [], color=cfg.fig_colours[0], marker="s", ls="", label="field ± 95 % CI"),  # legend
                        Line2D([], [], color=cfg.fig_ink[0], ls="--", label="weighted mean (1/u²)"),
                        plt.Rectangle((0, 0), 1, 1, color=cfg.fig_colours[1], alpha=0.3, label="random effects ± 95 % CI"),
                        Line2D([], [], color=cfg.fig_colours[2], ls="-.", label="mean of the means")],
               loc="lower center", ncol=4, fontsize=cfg.fig_font_pt - 1.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Statistics of the statistics of each field", fontsize=cfg.fig_font_pt + 1)  # title
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save_fig(fig, d, "M8_meta_analysis", cfg)

def m0_reconstructions(res, cfg, d):
    """M0. Reconstructed amplitude and phase of ALL fields, side by side (two fields per row), with the accepted
    particles marked. Scales shared by all fields (0.5-99.5 percentiles of |t|; phase as in M1)."""
    k = len(res)                                                  # fields
    nr = int(np.ceil(k / 2))                                      # rows (two fields per row)
    # 4 columns: amplitude and phase of two fields
    fig, ax = plt.subplots(nr, 4, figsize=(cfg.fig_width_in, 1.95 * nr + 0.5), squeeze=False)
    A = np.concatenate([r["amp_mosaic"].ravel() for r in res if "amp_mosaic" in r] or [np.ones(1)])  # amplitudes of all
    la = np.percentile(A, [0.5, 99.5])                            # common amplitude scale
    cm, lf = _phase_cmap(np.concatenate([r["phase_mosaic"].ravel() for r in res]))  # common phase scale
    for i, r in enumerate(res):                                   # each field
        dm = r["dx_mosaic_um"]                                   # downsampled pixel
        ph = r["phase_mosaic"]                                    # phase
        am = r.get("amp_mosaic", np.abs(np.exp(1j * ph)))        # amplitude
        ext = [0, ph.shape[1] * dm, ph.shape[0] * dm, 0]          # extent [µm]
        p = r["part"]                                             # particles
        for c, (img, cmap, lim, t) in enumerate(((am, "cividis", la, "amplitude"), (ph, cm, lf, "phase"))):  # amplitude and phase
            a = ax[i // 2, 2 * (i % 2) + c]                       # panel
            h = a.imshow(img, cmap=cmap, vmin=lim[0], vmax=lim[1], extent=ext)  # image
            a.set_xticks([]); a.set_yticks([]); a.grid(False)     # no axes
            a.plot(p["x_um"], p["y_um"], "o", mfc="none", mec="w" if c == 0 else cfg.fig_ink[0], ms=3, mew=0.4)  # accepted
            a.plot([0.05 * ext[1], 0.05 * ext[1] + cfg.fig_bar_um], [0.93 * ext[2]] * 2, color="w", lw=1.8)  # scale bar
            a.set_title(f"{r['name']}: {t}", fontsize=cfg.fig_font_pt - 1.5)  # title
            if c == 0 and i == 0:                                 # keep the amplitude mappable
                h_amp = h
            if c == 1 and i == 0:                                 # and the phase one
                h_phase = h
    for a in ax.flat[2 * k:]:                                     # leftover panels
        a.set_axis_off()
    fig.tight_layout(rect=(0, 0, 0.9, 0.97))                      # leave room for the colour bars
    fig.colorbar(h_amp, cax=fig.add_axes([0.915, 0.55, 0.012, 0.35])).set_label("|t|")  # amplitude bar
    fig.colorbar(h_phase, cax=fig.add_axes([0.915, 0.1, 0.012, 0.35])).set_label("φ [rad]")  # phase bar
    fig.suptitle(f"Reconstructed amplitude and phase per field (bar {cfg.fig_bar_um:g} µm; circles = accepted)",
                 fontsize=cfg.fig_font_pt + 0.5)
    _save_fig(fig, d, "M0_reconstructions", cfg)

def m7_consistency(res, agg, cfg, d):
    """M7. Was any field calibrated or reconstructed differently? Geometry (h, NA), synthetic NA, gain K, median χ²_red
    of the fits and fraction of particles confirmed by the checkerboard, per field."""
    nom = agg["sets"]                                             # names
    x = np.arange(len(nom))                                       # positions
    def conf(r):
        """Fraction of particles confirmed by the checkerboard in field r."""  # no checkerboard: NaN
        a = r.get("checkerboard")                                      # its counts
        return a["n_match"] / max(min(a["n_A"], a["n_B"]), 1) if a else np.nan  # matches / smaller N
    # panels: h, NA, synthetic NA, K, median χ²_red and fraction confirmed by the checkerboard
    panels = [("LED height h [mm]", [r["geometry"]["h_mm"] for r in res]), ("objective NA", [r["geometry"]["na"] for r in res]),
               ("synthetic NA", [r["na_synth"] for r in res]), ("K [DN/e⁻]", [r["sensor"]["K"] for r in res]),
               ("median χ²_red (fits)", [np.nanmedian(r["part"]["chi2_red"][r["part"]["sel"]]) if r["part"]["sel"].any() else np.nan for r in res]),
               ("matched / accepted (checkerboard)", [conf(r) for r in res])]
    fig, ax = plt.subplots(2, 3, figsize=(cfg.fig_width_in, 4.2))  # 2 × 3 panels
    for a, (lab, y) in zip(ax.flat, panels):                     # each panel
        y = np.asarray(y, float)                                  # values
        a.plot(x, y, "o", color=cfg.fig_colours[0], ms=3.5)       # per field
        if np.isfinite(y).any():                                  # there are data
            a.axhline(np.nanmedian(y), color=cfg.fig_ink[1], lw=0.7, ls="--")  # reference median
        a.set_title(lab, fontsize=cfg.fig_font_pt)              # title
        a.set_xticks(x, nom, rotation=45, ha="right", fontsize=cfg.fig_font_pt - 2.5)  # names
    fig.tight_layout()
    _save_fig(fig, d, "M7_consistency", cfg)

def figures_multi(res, agg, cfg, d, base=None):
    """Multi-field figures in `d`: M0-M9 (M2 = F8 and M9 = F14 with the pooled population of all fields) and
    M10-M14 (what the fit fixes without using Δn̂; `base` = results folder, used to read each field's cache)."""
    apply_style(cfg)                                                   # shared style
    m0_reconstructions(res, cfg, d)                              # M0
    m1_mosaic(res, agg, cfg, d)                                  # M1
    # M2 = F8 with the pooled population
    f8_histograms(dict(statistics=agg), cfg, d, filename="M2_pooled_histograms", averages=agg.get("mean_of_means"))
    m3_regions(res, agg, cfg, d)                                 # M3
    m4_spatial(res, agg, cfg, d)                                 # M4
    m5_structure(res, agg, cfg, d)                               # M5
    m6_profile(res, agg, cfg, d)                                   # M6
    m7_consistency(res, agg, cfg, d)                             # M7
    m8_meta_analysis(agg, cfg, d)                                  # M8
    agg["R_shape"] = m9_radius_height(res, agg, cfg, d)            # M9 (and its shape fit, for the report)
    general_extra_figures(res, agg, cfg, d, base)                         # M10-M14 (an error here does not stop the run)
    return d

# ---------- figures M10-M14: what the fit measures WITHOUT using Δn̂ ----------
# The phase fixes only the product Δn·h. The sphere fit separates R and Δn by assuming h = 2R, but in these data the
# separation is weak (see `reclassify`: fixing Δn does not change χ²_red). Hence h_φ = λφ_peak/(2πΔn̂) is not an
# independent height: h_φ = 2R̂·φ_peak/φ_fit is an identity (M9). These figures use only what the data do fix:
#   φ_fit = 4πΔn̂R̂/λ      peak phase of the fitted sphere (the PRODUCT Δn·R, well determined);
#   φ_peak (§7)           raw peak phase of the radial profile, independent of the fit (filtered by the aperture: somewhat low);
#   I = ∫φ dA             integrated phase (from R_V: R_V³ = 3λI/(8π²Δn_h)), independent of the fitted shape;
#   a = √(3I/(2πφ_fit))   LATERAL radius from moments: for an ellipsoidal cap with semi-axes a (in plane) and c (height),
#                         I = (8π²/3λ)Δn·a²·c and φ0 = (4π/λ)Δn·c, so a² = 3I/(2πφ0) does NOT depend on Δn or c.
#                         With φ0 = φ_fit: a² = Δn_h·R_V³/(Δn̂·R̂). Limitation: I is integrated over the reconstructed
#                         field (phase of a filtered field, φ ~ 1-3 rad): it may be biased; best measured on synthetic data.
#   Δn_a = Δn̂R̂/a         contrast assuming height = 2a (sphere) but with the moment radius.
# They touch no cached stage: they read each field's `summary` and the `metrology` / `reclassification` caches.

def _cols_sel(res, agg):
    """Columns of the statistics particles ('isolated', flag 0), concatenated in the order of `aggregate`,
    and `used_sel` (not χ²_red outliers, §9)."""
    P = [r["part"] for r in res]                                  # accepted particles of each field
    entry_keys = ("R_um", "u_R_um", "dn", "u_dn", "peak_phase", "chi2_red", "R_V_um", "dz_um", "confirmed", "h_um")
    c = {k: np.concatenate([np.asarray(p[k])[np.asarray(p["sel"], bool)] for p in P]) if P else np.zeros(0) for k in entry_keys}
    c["region"] = np.concatenate([np.full(int(np.sum(p["sel"])), i) for i, p in enumerate(P)]) if P else np.zeros(0, int)
    us = np.asarray(agg["R"].get("used_sel", np.ones(len(c["R_um"]), bool)), bool)
    c["used_sel"] = us if len(us) == len(c["R_um"]) else np.ones(len(c["R_um"]), bool)
    c["confirmed"] = c["confirmed"].astype(bool)
    return c


def _cached_candidates(base, names):
    """All FITTED candidates of each field (including those rejected by `reclassify`), read from the
    `metrology` and `reclassification` caches in <base>/2_fields/<field>/cache. None if no cache is readable."""
    cols = {k: [] for k in ("R", "dn", "u_R", "u_dn", "category", "flag", "region")}
    for i, n in enumerate(names):
        dc = os.path.join(base, "2_fields", n, "cache")
        try:
            aj, _ = _read_stage(dc, "metrology")                 # R, Δn, u, flag of each candidate
            rc, _ = _read_stage(dc, "reclassification")            # final class of each candidate
        except (OSError, KeyError, ValueError) as e:
            print(f"  (M10: no cache for {n}: {e!r})", flush=True)
            continue
        R, dn = np.asarray(aj["R_um"], float), np.asarray(aj["dn"], float)
        ok = np.isfinite(R) & np.isfinite(dn)                     # only those that were fitted
        for k, v in (("R", R), ("dn", dn), ("u_R", np.asarray(aj["u_R_est_um"], float)), ("u_dn", np.asarray(aj["u_dn_est"], float)),
                     ("category", np.asarray(rc["category"]).astype(str)), ("flag", np.asarray(aj["flag"], int)),
                     ("region", np.full(len(R), i))):
            cols[k].append(v[ok])
    if not cols["R"]:
        return None
    return {k: np.concatenate(v) for k, v in cols.items()}

def _bootstrap_median(x, cfg):
    """Median and 95 % percentile bootstrap CI (fixed seed)."""
    x = np.asarray(x, float)[np.isfinite(x)]
    if len(x) < 3:
        return (float(np.median(x)) if len(x) else np.nan), np.array([np.nan, np.nan])
    b = np.median(x[np.random.default_rng(cfg.stat_seed).integers(0, len(x), (cfg.stat_n_bootstrap, len(x)))], 1)
    return float(np.median(x)), np.percentile(b, [2.5, 97.5])

def _spearman_txt(x, y):
    """Spearman 'ρ = … (p = …)' over the finite pairs (or '' if there are fewer than 3), and ρ."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return "", np.nan
    s = stats.spearmanr(x[m], y[m])
    return f"Spearman ρ = {s.statistic:.2f} (p = {s.pvalue:.2g})", float(s.statistic)

def _scatter_points(a, x, y, c, cfg):
    """Plots (x, y) with the M9 convention: confirmed in blue, unconfirmed in orange, χ² outliers hollow."""
    us, conf = c["used_sel"], c["confirmed"]
    for m, col, lab in ((us & conf, cfg.fig_colours[0], "confirmed (checkerboard)"), (us & ~conf, cfg.fig_colours[1], "not confirmed")):
        a.plot(x[m], y[m], "o", ms=3, color=col, mec="w", mew=0.3, label=f"{lab}: {int(np.sum(m & np.isfinite(x) & np.isfinite(y)))}")
    m = ~us
    if m.any():
        a.plot(x[m], y[m], "o", ms=3, mfc="none", mec=cfg.fig_ink[2], mew=0.6, label=f"χ² outlier: {int(m.sum())}")

def m10_R_dn(res, agg, cfg, d, base=None):
    """M10. What does the fit fix: R and Δn separately, or only their product? (a) Δn̂ vs R̂ (log-log) for ALL fitted
    candidates of all fields with their final class; curves of constant peak phase φ_fit = 4πΔn·R/λ (lines of slope −1:
    the direction of the degeneracy) and the acceptance window of `reclassify` (R ≥ R_min, Δn in cls_dn_fit_range,
    φ_fit ≥ cls_min_phase_rad). The cuts crop this plane: an R-Δn correlation among the accepted particles is partly
    imposed by the selection. (b) Relative uncertainty of Δn̂ vs that of R̂ (statistics particles): on the diagonal
    → the data fix the product Δn·R better than each factor (degeneracy); far from it → the edge does separate R from Δn."""
    lam, (c0, c1, c2), (t0, t1, t2) = cfg.lambda_um, cfg.fig_colours, cfg.fig_ink
    base = base or os.path.dirname(os.path.dirname(os.path.abspath(d)))
    cand = _cached_candidates(base, [r["name"] for r in res])
    if cand is None:                                              # no caches: only the statistics particles (from the summary)
        c = _cols_sel(res, agg)
        cand = dict(R=c["R_um"], dn=c["dn"], u_R=c["u_R_um"], u_dn=c["u_dn"], category=np.full(len(c["R_um"]), "isolated"),
                    flag=np.zeros(len(c["R_um"]), int), region=c["region"])
        warning = " (no caches: statistics particles only)"
    else:
        warning = ""
    R, dn, cl, band = cand["R"], cand["dn"], cand["category"], cand["flag"]
    in_stat_mask = (cl == "isolated") & (band == 0)
    Rlim, Dlim = cfg.met_R_bounds_um, cfg.met_dn_bounds
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 3.4), gridspec_kw=dict(width_ratios=(1.45, 1)))
    a = ax[0]
    Rg, Dg = np.meshgrid(np.geomspace(*Rlim, 300), np.geomspace(*Dlim, 300))       # acceptance window
    allowed = ((Rg >= cfg.cls_R_min_um) & (Dg >= cfg.cls_dn_fit_range[0]) & (Dg <= cfg.cls_dn_fit_range[1])
           & (4 * np.pi * Dg * Rg / lam >= cfg.cls_min_phase_rad)).astype(float)
    a.contourf(Rg, Dg, allowed, levels=[0.5, 1.5], colors=[c0], alpha=0.10)
    a.contour(Rg, Dg, allowed, levels=[0.5], colors=[c0], linewidths=0.6)
    rr = np.geomspace(*Rlim, 60)
    for phi in sorted({cfg.cls_min_phase_rad, 1.0, 2.0, 3.0, 4.0}):                 # iso-φ_fit: Δn = φλ/(4πR)
        a.plot(rr, phi * lam / (4 * np.pi * rr), color=t2, lw=0.6, ls="--", zorder=1)
        x_ = max(0.35, phi * lam / (4 * np.pi * Dlim[1] * 0.55))  # label where the line is already inside the plot
        a.text(x_, phi * lam / (4 * np.pi * x_), f"φ_fit={phi:g}", fontsize=cfg.fig_font_pt - 3, color=t1, ha="left", va="bottom")
    for dn_h in cfg.met_dn_hypotheses:                             # the hypothesis values of Δn
        a.axhline(dn_h, color=t1, lw=0.6, ls=":", zorder=1)
        a.text(Rlim[1] * 0.95, dn_h, f"Δn = {dn_h:g}", fontsize=cfg.fig_font_pt - 3, color=t1, ha="right", va="bottom")
    xc, yc = np.clip(R, *Rlim), np.clip(dn, *Dlim)                # at the bound: on the edge of the plot
    groups = [(in_stat_mask, c0, "o", 3.0, "in the statistics"),
              (np.isin(cl, ["isolated", "close"]) & ~in_stat_mask, t2, "o", 2.5, "accepted, excluded (close / flag ≠ 0)"),
              (cl == "dn_low", c1, "v", 3.0, f"dn_low (Δn̂ < {cfg.cls_dn_fit_range[0]:g})"),
              (cl == "strong", c2, "^", 3.0, f"strong (Δn̂ > {cfg.cls_dn_fit_range[1]:g})"),
              (cl == "small", t1, "s", 2.5, f"small (R̂ < {cfg.cls_R_min_um:g} µm)"),
              (cl == "not_sphere", t0, "x", 2.5, "not a sphere (low φ_fit / not converged)")]
    for m, col, mk, ms, lab in groups:
        if m.any():
            a.plot(xc[m], yc[m], mk, ms=ms, color=col, mew=0.6 if mk == "x" else 0.3, mec=col if mk == "x" else "w",
                   alpha=0.85, label=f"{lab}: {int(m.sum())}", zorder=3 if mk == "o" else 2)
    a.set(xscale="log", yscale="log", xlim=Rlim, ylim=Dlim, xlabel="R̂ [µm]", ylabel="Δn̂")
    a.set_xticks([0.5, 1, 2, 3, 5], ["0.5", "1", "2", "3", "5"])
    a.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2], ["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"])
    a.minorticks_off()
    txt_s, rho = _spearman_txt(R[in_stat_mask], dn[in_stat_mask])
    a.set_title(f"(a) all fitted candidates{warning}\nin the statistics: {txt_s}", fontsize=cfg.fig_font_pt - 0.5)
    a.legend(loc="lower left", fontsize=cfg.fig_font_pt - 3, handlelength=1.2)
    a.text(0.99, 0.99, "blue area: accepted by reclassify", transform=a.transAxes, ha="right", va="top",
           fontsize=cfg.fig_font_pt - 3, color=c0)
    b = ax[1]                                                     # (b) relative uncertainties
    with np.errstate(all="ignore"):
        uRr, udr = cand["u_R"][in_stat_mask] / R[in_stat_mask], cand["u_dn"][in_stat_mask] / dn[in_stat_mask]
    ok = np.isfinite(uRr) & np.isfinite(udr) & (uRr > 0) & (udr > 0)
    if ok.any():
        b.plot(uRr[ok], udr[ok], "o", ms=3, color=c0, mec="w", mew=0.3)
        lo_, hi_ = min(uRr[ok].min(), udr[ok].min()) * 0.7, max(uRr[ok].max(), udr[ok].max()) * 1.4
        b.plot([lo_, hi_], [lo_, hi_], color=t1, lw=0.8, ls="--", label="u(Δn)/Δn = u(R)/R")
        b.set(xscale="log", yscale="log", xlim=(lo_, hi_), ylim=(lo_, hi_))
        tk = [v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5) if lo_ <= v <= hi_]
        for on_axis in (b.xaxis, b.yaxis):
            on_axis.set_major_locator(matplotlib.ticker.FixedLocator(tk))
            on_axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
            on_axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        b.legend(loc="upper left", fontsize=cfg.fig_font_pt - 2.5)
    med_R, med_d = (float(np.median(v[ok])) if ok.any() else np.nan for v in (uRr, udr))
    b.set(xlabel="u(R̂)/R̂ (statistical, from the fit)", ylabel="u(Δn̂)/Δn̂",
          title=f"(b) medians: u(R)/R = {100 * med_R:.0f} %, u(Δn)/Δn = {100 * med_d:.0f} %", aspect="equal")
    b.title.set_fontsize(cfg.fig_font_pt - 0.5)
    fig.suptitle("M10. Does the fit separate R from Δn? (dashed lines: constant φ_fit = direction of the degeneracy)",
                 fontsize=cfg.fig_font_pt + 0.5)
    fig.tight_layout()
    _save_fig(fig, d, "M10_R_dn", cfg)
    counts_txt = ", ".join(f"{k} {int(np.sum(cl == k))}" for k in sorted(set(cl)))
    return [f"  M10: {len(R)} fitted candidates ({counts_txt}); in the statistics {int(in_stat_mask.sum())}: Spearman(R̂, Δn̂) = {rho:.2f}; "
            f"median u(R)/R = {100 * med_R:.1f} %, u(Δn)/Δn = {100 * med_d:.1f} %"]

# --- Measurements WITHOUT A FIT from the reconstructed field stored in the cache ---
# For each fitted candidate the reconstructed field is cropped (centre and refocus from the DETECTION, §7), the
# background is taken from a fixed outer ring, and the phase is unwrapped against its radial profile. Without using
# R̂ or Δn̂, the following are measured:
#   φ0       phase at the centre (peak)                     → OPD = λφ0/2π = Δn·h (optical path)
#   I        ∫φ dA up to a FIXED radius L                   (zeroth moment)
#   M2       ∫r²φ dA up to L                                (second moment)
#   R_g      = √(5/2 · M2/I)    second-moment radius: for an ellipsoidal cap (semi-axes a in the plane, c in
#            height) ⟨r²⟩ = (2/5)a² regardless of c and Δn; it is barely affected by the aperture filtering (which
#            does not change the spectrum near k = 0)
#   a_m      = √(3I/(2πφ0))     radius from peak + integral (uses the peak, which the aperture does lower)
#   a_m/R_g  Δn-free SHAPE index: cap (sphere/ellipsoid) 1; flat disk ≈ 1.10; Gaussian profile ≈ 0.77
# NOTHING is corrected: at the resolution of these data (λ/2NA_synth ≈ 0.6 µm) simulated spheres (projection + the
# synthetic aperture of the field, same measurement procedure) give a_m and R_g within ~±3 % of the true radius for
# R ≥ 1.9 µm, and φ0 within ~±5 % (oscillation from the aperture cutoff). R_g is NOT monotonic near 1.3-1.6 µm (the
# oscillating tails of the aperture weighted by r²), so below ~1.8 µm it must be read with care. The simulated curves
# are drawn as a reference ('perfect sphere') and their deviation is reported as a systematic. What remains
# degenerate all the same: the height c and Δn separately (only Δn·c is measured).
EXTRA_RADII_UM = (4.0, 5.0, 6.5)        # integration radii [µm]; the main one is the middle one
EXTRA_BACKGROUND_UM = (6.5, 8.5)              # background ring [µm] (fixed, outside the largest integration radius)
EXTRA_R_CAL_UM = np.arange(0.8, 6.01, 0.2)   # radii of the simulated spheres for the reference curves
EXTRA_DN_CAL = (0.022, 0.046)            # Δn of the simulated spheres (interpolated between both by the measured Δn)
EXTRA_FRAC_MAX = 0.03                    # maximum fraction of the disk covered by neighbours to enter the statistics

def _patch_moments(P, cy, cx, weight, dx):
    """(φ0, [(I, M2, covered_frac) per radius in EXTRA_RADII_UM], cy, cx) of a complex patch P centred near (cy, cx)
    [px], or None if there is no background. Background = complex median of the EXTRA_BACKGROUND_UM ring; phase
    unwrapped from the outside against the radial profile; centre readjusted ONCE to the phase centroid (no model fit)."""
    I_, J_ = np.indices(P.shape)
    w = weight > 0
    r = np.hypot(I_ - cy, J_ - cx) * dx
    ring_mask = (r > EXTRA_BACKGROUND_UM[0]) & (r <= EXTRA_BACKGROUND_UM[1]) & w
    if ring_mask.sum() < 20:
        return None
    q = P / (np.median(P[ring_mask].real) + 1j * np.median(P[ring_mask].imag))
    for it in range(2):
        psi = _unwrapped_phase(q, r / dx, w)
        if it == 0:                                               # recentring on the centroid of the positive phase
            m = (r <= EXTRA_RADII_UM[1]) & w & (psi > 0)
            s = psi[m].sum()
            if s > 0:
                cy, cx = (psi[m] * I_[m]).sum() / s, (psi[m] * J_[m]).sum() / s
                r = np.hypot(I_ - cy, J_ - cx) * dx
    c0 = (r <= max(0.3, 0.75 * dx)) & w
    phi0 = float(psi[c0].mean()) if c0.any() else np.nan
    out = []
    for L in EXTRA_RADII_UM:
        disk_m, tot = (r <= L) & w, max(int((r <= L).sum()), 1)
        out.append((float(psi[disk_m].sum() * dx ** 2), float((psi * r ** 2)[disk_m].sum() * dx ** 2), 1 - disk_m.sum() / tot))
    return phi0, out, cy, cx

def _patch_side(dx):
    """Side [px] (even) that contains the background ring."""
    return int(np.ceil((EXTRA_BACKGROUND_UM[1] + 1.0) / dx)) * 2

def _moment_radii(phi0, I, M2):
    """Model-free radii [µm] of a projected sphere: a_m = √(3I/2πφ0) and R_g = √(5·M2/2I), from the central phase φ0 [rad],
    I = ∫φ dA [rad·µm²] and M2 = ∫φ r² dA [rad·µm⁴]; both equal R for an ideal sphere."""
    with np.errstate(all="ignore"):
        return np.sqrt(3 * I / (2 * np.pi * phi0)), np.sqrt(2.5 * M2 / I)

def _candidate_moments(obj, rc, k, n, dil, dx, cfg):
    """`_patch_moments` of candidate k of the §7 table `rc`, refocused at its own Δz: (moments | None, i0, j0)."""
    yc, xc = rc["y_um"][k] / dx, rc["x_um"][k] / dx
    dz = float(np.nan_to_num(rc["dz_focus_um"][k])) if "dz_focus_um" in rc else 0.0
    P, weight, i0, j0, _ = _particle_patch(obj, rc["seg_labels"], k, yc, xc, n, dz, dil, dx, cfg)
    return _patch_moments(P, yc - i0, xc - j0, weight, dx), i0, j0

def _sphere_calibration(dx, na_synth, coverage, cfg):
    """Filtering/truncation reference curves: noise-free projection spheres with radii EXTRA_R_CAL_UM and Δn
    EXTRA_DN_CAL, filtered by the field's aperture and measured with `_patch_moments` at the main radius. Returns a
    dict per Δn with R, R_g, a_m and φ0/φ0_true."""
    n = _patch_side(dx)
    pup = _aperture_on_patch(n, dx, na_synth, coverage, cfg)
    kk, kr, yy, xx, nodes = _patch_grid(n, dx, cfg)
    c = n // 2
    out = {}
    for dn in EXTRA_DN_CAL:
        rows = []
        for R in EXTRA_R_CAL_UM:
            P = _sphere_field((c * dx, c * dx, R, dn, 1.0, 0.0, 0.0, 0.0, 0.0), kk, kr, pup, yy, xx, cfg, nodes)
            m = _patch_moments(P, float(c), float(c), np.ones(P.shape), dx)
            I, M2, _ = m[1][1]
            phi_v = 4 * np.pi * dn * R / cfg.lambda_um
            am, Rg = _moment_radii(m[0], I, M2)
            rows.append((R, Rg, am, m[0] / phi_v, cfg.lambda_um * m[0] / (4 * np.pi * am) / dn))
        a = np.array(rows, float)
        out[dn] = dict(R=a[:, 0], Rg=a[:, 1], am=a[:, 2], fphi=a[:, 3], fdn=a[:, 4], shape_hw=a[:, 2] / a[:, 1])
    return out

def _calibration_systematics(cal, R_lo=1.9, R_hi=4.6):
    """Range (min, max) of R_g/R, a_m/R, φ0/φ0_true, Δn_nofit/Δn and a_m/R_g of the simulated spheres with R in [R_lo, R_hi]."""
    out = {}
    for name, f in (("Rg", lambda c: c["Rg"] / c["R"]), ("am", lambda c: c["am"] / c["R"]), ("fphi", lambda c: c["fphi"]),
                     ("fdn", lambda c: c["fdn"]), ("shape_hw", lambda c: c["shape_hw"])):
        v = np.concatenate([f(c)[(c["R"] >= R_lo) & (c["R"] <= R_hi)] for c in cal.values()])
        v = v[np.isfinite(v)]
        out[name] = (float(v.min()), float(v.max())) if len(v) else (np.nan, np.nan)
    return out

def _measure_region(base, name, cfg):
    """Model-free measurements of all fitted candidates of one field (reads the reconstruction, reclassification
    and metrology caches). Returns a dict of columns or None."""
    dc = os.path.join(base, "2_fields", name, "cache")
    try:
        rec, _ = _read_stage(dc, "reconstruction")
        rc, _ = _read_stage(dc, "reclassification")
        aj, _ = _read_stage(dc, "metrology")
    except (OSError, KeyError, ValueError) as e:
        print(f"  (model-free: could not read the cache for {name}: {e!r})", flush=True)
        return None
    obj, dx, nas = rec["obj"], float(rec["dx_hr_um"]), float(rec["na_synth"])
    cob = rec.get("coverage_k")
    category = np.asarray(rc["category"]).astype(str)
    R_fit, dn_fit = np.asarray(aj["R_um"], float), np.asarray(aj["dn"], float)
    idx = np.flatnonzero(np.isfinite(R_fit) & np.isfinite(dn_fit) & (category != "not_sphere"))
    n = _patch_side(dx)
    dil = max(int(round(cfg.lambda_um / (2 * nas) / dx)), 1)
    cal = _sphere_calibration(dx, nas, cob, cfg)
    cols = {k: [] for k in ("k", "phi0", "I", "M2", "frac", "I_4", "M2_4", "I_65", "M2_65", "y_um", "x_um")}
    for k in idx:
        m, i0, j0 = _candidate_moments(obj, rc, k, n, dil, dx, cfg)
        if m is None:
            continue
        (I4, M24, _), (I5, M25, fr), (I6, M26, _) = m[1]
        for kk_, v in (("k", k), ("phi0", m[0]), ("I", I5), ("M2", M25), ("frac", fr), ("I_4", I4), ("M2_4", M24),
                       ("I_65", I6), ("M2_65", M26), ("y_um", (m[2] + i0) * dx), ("x_um", (m[3] + j0) * dx)):
            cols[kk_].append(v)
    if not cols["k"]:
        return None
    c = {kk_: np.asarray(v) for kk_, v in cols.items()}
    k = c["k"].astype(int)
    lam = cfg.lambda_um
    am_raw, Rg_raw = _moment_radii(c["phi0"], c["I"], c["M2"])
    c["Rg_4"], c["Rg_65"] = (_moment_radii(c["phi0"], c[f"I_{r}"], c[f"M2_{r}"])[1] for r in ("4", "65"))
    with np.errstate(all="ignore"):
        dn_nofit = lam * c["phi0"] / (4 * np.pi * am_raw)            # Δn assuming a sphere of radius a_m (no fit)
    c.update(Rg=Rg_raw, am=am_raw, dn_nofit=dn_nofit, opd_um=lam * c["phi0"] / (2 * np.pi),
             R_fit=R_fit[k], dn_fit=dn_fit[k], chi2=np.asarray(aj["chi2_red"], float)[k], category=category[k],
             flag=np.asarray(aj["flag"], int)[k], region=np.full(len(k), name, dtype=object),
             peak_phase_s7=np.asarray(rc["peak_phase"], float)[k])
    c["cal"] = cal
    c["dx_um"], c["na_synth"] = dx, nas
    return c

def measure_no_fit(res, agg, cfg, base):
    """`_measure_region` on each field + statistics mark (isolated, flag 0) and χ² outlier mark (from `aggregate`).
    Returns a dict of concatenated columns (or None)."""
    per_field = []
    us_all = np.asarray(agg["R"].get("used_sel", []), bool)
    pos = 0
    for r in res:
        c = _measure_region(base, r["name"], cfg)
        p = r["part"]
        sel_p = np.asarray(p["sel"], bool)
        ns = int(sel_p.sum())
        us_r = us_all[pos:pos + ns] if len(us_all) >= pos + ns else np.ones(ns, bool)
        pos += ns
        if c is None:
            continue
        dc = os.path.join(base, "2_fields", r["name"], "cache")
        try:
            rc, _ = _read_stage(dc, "reclassification")
            acc = _accepted_idx(rc)
        except (OSError, KeyError, ValueError):
            acc = np.zeros(0, int)
        ks = acc[sel_p] if len(acc) == len(sel_p) else np.zeros(0, int)   # statistics candidates, in order
        used_map = dict(zip(ks.tolist(), us_r.tolist()))
        c["in_stats"] = np.array([kk in used_map for kk in c["k"].astype(int)])
        c["used"] = np.array([used_map.get(kk, False) for kk in c["k"].astype(int)])
        per_field.append(c)
        print(f"  model-free: {r['name']}: {len(c['k'])} candidates measured", flush=True)
    if not per_field:
        return None
    entry_keys = [k for k in per_field[0] if k not in ("cal", "dx_um", "na_synth")]
    out = {k: np.concatenate([p[k] for p in per_field]) for k in entry_keys}
    out["cal"] = per_field[0]["cal"]
    out["ok"] = (np.isfinite(out["am"]) & np.isfinite(out["opd_um"]) & (out["frac"] <= EXTRA_FRAC_MAX) & (out["I"] > 0)
                 & (out["phi0"] > 0))
    out["sys"] = _calibration_systematics(out["cal"])
    return out

def _save_no_fit_csv(m, cfg, d_general):
    """3_general/no_fit.csv: one row per measured candidate (all fitted classes)."""
    os.makedirs(d_general, exist_ok=True)
    data_path = os.path.join(d_general, "no_fit.csv")
    cols = ("region", "k", "category", "in_stats", "used", "ok", "y_um", "x_um", "R_fit", "dn_fit", "chi2", "flag", "phi0",
            "opd_um", "Rg", "am", "dn_nofit", "Rg_4", "Rg_65", "frac", "peak_phase_s7")
    with open(data_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(m["k"])):
            w.writerow([m[c][i] if not isinstance(m[c][i], (float, np.floating)) else f"{m[c][i]:.5g}" for c in cols])
    return data_path

def _branch(m, threshold=None):
    """Branch of each candidate by its optical path per unit width OPD/(2a_m) (= Δn for a sphere): 'main'
    below the threshold (geometric mean of the hypothesis Δn values), 'high' above it."""
    threshold = threshold or float(np.sqrt(np.prod(EXTRA_DN_CAL)))
    with np.errstate(all="ignore"):
        return np.where(m["dn_nofit"] < threshold, "main", "high"), threshold

def _m11_range(v, log=False, k=3.0, pad=1.12):
    """AXIS range for the cloud `v`: values within [Q1 − k·IQR, Q3 + k·IQR] (in log if `log`), with a margin.
    For plotting only: the statistics in the figure are computed with all points."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v) & (v > 0)] if log else v[np.isfinite(v)]
    if len(v) < 5:
        return (np.nanmin(v), np.nanmax(v)) if len(v) else (np.nan, np.nan)
    w = np.log(v) if log else v
    q1, q3 = np.percentile(w, [25, 75])
    inside = w[(w >= q1 - k * (q3 - q1)) & (w <= q3 + k * (q3 - q1))]
    lo, hi = inside.min(), inside.max()
    if log:
        return float(np.exp(lo) / pad), float(np.exp(hi) * pad)
    return float(lo - (pad - 1) * (hi - lo)), float(hi + (pad - 1) * (hi - lo))

def _m11_at_edge(ax, x, y, xlim, ylim, color, log=False, label="off scale"):
    """Draws the points (x, y) outside xlim/ylim on the edge of the axes, with a hollow marker pointing outwards.
    Returns how many there are."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    outside = ok & ((x < xlim[0]) | (x > xlim[1]) | (y < ylim[0]) | (y > ylim[1]))
    n = int(outside.sum())
    if n:
        f = 1.06 if log else None
        def border(v, lim):
            if log:
                return np.clip(v, lim[0] * f, lim[1] / f)
            e = 0.03 * (lim[1] - lim[0])
            return np.clip(v, lim[0] + e, lim[1] - e)
        xb, yb = border(x[outside], xlim), border(y[outside], ylim)
        for xi, yi, x0, y0 in zip(xb, yb, x[outside], y[outside]):
            mk = "v" if y0 < ylim[0] else "^" if y0 > ylim[1] else "<" if x0 < xlim[0] else ">"
            ax.plot(xi, yi, mk, ms=4.5, mfc="none", mec=color, mew=0.9, clip_on=False)
        ax.plot([], [], "^", ms=4.5, mfc="none", mec=color, mew=0.9, label=f"{label}: {n}")
    return n

def m11_no_fit(m, cfg, d):
    """M11: what is measured WITHOUT the fit, statistics particles. (a) optical path OPD = λφ0/2π (phase of the
    field, no fit and no Δn) vs the fitted width R̂, log-log, with the Theil-Sen slope of the main branch
    (1 → height ∝ width, as for a sphere; 0 → fixed height) and the sphere lines OPD = 2Δn·R; (b) model-free radii
    a_m (peak + integral) and R_g (2nd moment) vs R̂, with what a perfect sphere filtered by the aperture would give
    (simulated curves): two measures that are not built from each other; (c) Δn assuming a sphere, without a fit
    (λφ0/4πa_m), vs the fitted Δn̂."""
    (c0, c1, c2), (_, t1, t2) = cfg.fig_colours, cfg.fig_ink
    s = m["in_stats"] & m["ok"] & m["used"]
    branch, threshold = _branch(m)
    opd, Rfit, Rg, am = m["opd_um"], m["R_fit"], m["Rg"], m["am"]
    sys_cal = m["sys"]
    fig, ax = plt.subplots(1, 3, figsize=(cfg.fig_width_in, 2.85))
    a = ax[0]
    for msk, col, lab in ((s & (branch == "main"), c0, "main branch"), (s & (branch == "high"), c1, "high branch")):
        a.plot(Rfit[msk], opd[msk], "o", ms=3, color=col, mec="w", mew=0.3, label=f"{lab}: {int(msk.sum())}")
    xx = np.geomspace(1.2, 5.5, 20)
    for dn_h, ls in zip(EXTRA_DN_CAL, (":", "-.")):
        a.plot(xx, 2 * dn_h * xx, color=t1, lw=0.8, ls=ls, label=f"sphere, Δn = {dn_h:g}")
    p = s & (branch == "main") & (Rfit > 0) & (opd > 0)
    txt, p_slope = "", (np.nan, np.nan, np.nan)
    if p.sum() >= 5:
        sl, ic, lo, hi = stats.theilslopes(np.log(opd[p]), np.log(Rfit[p]), alpha=0.95)
        p_slope = (sl, lo, hi)
        a.plot(xx, np.exp(ic) * xx ** sl, color=c2, lw=1.1, label="Theil-Sen (main)")
        txt = f"slope {sl:.2f} [{lo:.2f}, {hi:.2f}] (sphere: 1)"
    ya = _m11_range(opd[s], log=True, pad=1.25)
    xa = _m11_range(Rfit[s], log=True, pad=1.08)
    n_fa = 0
    if np.all(np.isfinite(ya + xa)):
        a.set(xlim=xa, ylim=ya)
        n_fa = _m11_at_edge(a, Rfit[s], opd[s], xa, ya, t1, log=True)
    a.set(xscale="log", yscale="log", xlabel="R̂ (width, from the fit) [µm]", ylabel="OPD = λφ0/2π, no fit [µm]")
    lo_x, hi_x = a.get_xlim()
    lo_y, hi_y = a.get_ylim()
    tx = [t for t in (1, 1.5, 2, 3, 4, 5, 6, 8) if lo_x <= t <= hi_x]
    ty = [t for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0) if lo_y <= t <= hi_y]
    a.set_xticks(tx, [f"{t:g}" for t in tx])
    a.set_yticks(ty, [f"{t:g}" for t in ty])
    a.minorticks_off()
    a.set_title(f"(a) optical path vs width\n{txt}", fontsize=cfg.fig_font_pt - 0.5)
    a.legend(loc="best", fontsize=cfg.fig_font_pt - 3.4, handlelength=1.4)
    b = ax[1]
    b.plot(Rfit[s], am[s], "o", ms=3, color=c0, mec="w", mew=0.3, label="a_m (peak + integral)")
    b.plot(Rfit[s], Rg[s], "^", ms=2.6, color=c1, alpha=0.7, mew=0, label="R_g (2nd moment)")
    lim = max(_m11_range(np.r_[Rfit[s], am[s], Rg[s]], pad=1.08)[1], 3.0)
    if not np.isfinite(lim):
        lim = max(np.nanmax(np.r_[Rfit[s], am[s], 1.0]) * 1.1, 3.0)
    n_fb = _m11_at_edge(b, np.r_[Rfit[s], Rfit[s]], np.r_[am[s], Rg[s]], (0, lim), (0, lim), t1)
    b.plot([0, lim], [0, lim], color=t1, lw=0.6, ls=":")
    c_ = m["cal"][EXTRA_DN_CAL[0]]
    b.plot(c_["R"], c_["am"], color=c0, lw=1.0, label="perfect sphere (simulated): a_m")
    b.plot(c_["R"], c_["Rg"], color=c1, lw=1.0, ls="--", label="perfect sphere: R_g")
    with np.errstate(all="ignore"):
        ma, ica = _bootstrap_median((am / Rfit)[s], cfg)
        mg, icg = _bootstrap_median((Rg / Rfit)[s & (Rfit >= 1.9)], cfg)
    b.set(xlim=(0, lim), ylim=(0, lim), aspect="equal", xlabel="R̂ (fit) [µm]", ylabel="model-free radius [µm]")
    b.set_title(f"(b) a_m/R̂ = {ma:.3f} [{ica[0]:.3f}, {ica[1]:.3f}]\nR_g/R̂ (R̂ ≥ 1.9) = {mg:.3f} [{icg[0]:.3f}, {icg[1]:.3f}]",
                fontsize=cfg.fig_font_pt - 0.5)
    b.legend(loc="upper left", fontsize=cfg.fig_font_pt - 3.4)
    g = ax[2]
    v1, v2 = m["dn_nofit"][s], m["dn_fit"][s]
    v1, v2 = v1[np.isfinite(v1)], v2[np.isfinite(v2)]
    rg = _m11_range(np.r_[v1, v2], pad=1.05) if len(v1) + len(v2) > 4 else (np.nan, np.nan)
    if np.all(np.isfinite(rg)):
        rg = (max(rg[0], 0.0), rg[1])
        bins = np.linspace(rg[0], rg[1], 36)
    else:
        bins = np.histogram_bin_edges(np.r_[v1, v2], 40) if len(v1) + len(v2) > 3 else 10
        rg = (bins[0], bins[-1]) if not np.isscalar(bins) else (np.nan, np.nan)
    def _out_of_range(v):
        n = int(((v < rg[0]) | (v > rg[1])).sum()) if np.all(np.isfinite(rg)) else 0
        return f"; {n} off scale" if n else ""
    g.hist(v2, bins, histtype="step", color=t1, lw=1.0, label=f"fitted Δn̂ (N = {len(v2)}{_out_of_range(v2)})")
    g.hist(v1, bins, color=c0, alpha=0.6, label=f"no fit: λφ0/(4πa_m) (N = {len(v1)}{_out_of_range(v1)})")
    med_p, ic_p = _bootstrap_median(m["dn_nofit"][s & (branch == "main")], cfg)
    for dn_h, ls in zip(EXTRA_DN_CAL, (":", "-.")):
        g.axvline(dn_h, color=t1, lw=0.8, ls=ls)
    g.axvline(threshold, color=t2, lw=0.6)
    med_t, ic_t = _bootstrap_median(v1, cfg)                     # median of ALL (that of one branch is circular: the cut picks it)
    med_f, ic_f = _bootstrap_median(v2, cfg)
    if np.isfinite(med_t):
        g.axvspan(ic_t[0], ic_t[1], color=c2, alpha=0.18, lw=0)
        g.axvline(med_t, color=c2, lw=1.0, label=f"model-free median (all) {med_t:.4f} [{ic_t[0]:.4f}, {ic_t[1]:.4f}]")
    g.set(xlabel="Δn (assuming a sphere)", ylabel="counts")
    if np.all(np.isfinite(rg)):
        g.set_xlim(rg)
    g.set_ylim(0, g.get_ylim()[1] * 1.8)          # room for the legend above the bars
    g.set_title(f"(c) contrast without and with a fit\nsimulated-sphere bias: ×[{sys_cal['fdn'][0]:.2f}, {sys_cal['fdn'][1]:.2f}]",
                fontsize=cfg.fig_font_pt - 0.5)
    g.legend(loc="best", fontsize=cfg.fig_font_pt - 3.4)
    fig.suptitle("M11. Measurements WITHOUT a fit (phase of the reconstructed field); curves: perfect sphere filtered by the aperture",
                 fontsize=cfg.fig_font_pt + 0.5)
    fig.tight_layout()
    _save_fig(fig, d, "M11_no_fit", cfg)
    sens = np.nanmedian((m["Rg_65"] / m["Rg_4"])[s & (Rfit >= 1.9)]) if s.any() else np.nan
    return [f"  M11: {int(s.sum())} particles (statistics, not outliers, clear disk): main branch "
            f"{int((s & (branch == 'main')).sum())}, high branch {int((s & (branch == 'high')).sum())} (cut Δn_nofit = {threshold:.3f})",
            f"       OPD ∝ R̂^p (main branch): p = {p_slope[0]:.2f} [{p_slope[1]:.2f}, {p_slope[2]:.2f}] (sphere or fixed-proportion shape: 1)",
            f"       a_m/R̂ = {ma:.3f} [{ica[0]:.3f}, {ica[1]:.3f}]; R_g/R̂ (R̂ ≥ 1.9) = {mg:.3f} [{icg[0]:.3f}, {icg[1]:.3f}]; "
            f"simulated sphere (R 1.9-4.6): a_m/R in [{sys_cal['am'][0]:.3f}, {sys_cal['am'][1]:.3f}], R_g/R in [{sys_cal['Rg'][0]:.3f}, {sys_cal['Rg'][1]:.3f}]",
            f"       Δn MEDIAN OF ALL: no fit {med_t:.4f} [{ic_t[0]:.4f}, {ic_t[1]:.4f}], fitted {med_f:.4f} "
            f"[{ic_f[0]:.4f}, {ic_f[1]:.4f}] (95 % CI, N = {len(v1)})",
            f"       model-free Δn (main branch) = {med_p:.4f} [{ic_p[0]:.4f}, {ic_p[1]:.4f}] (95 % CI); simulated-sphere bias "
            f"×[{sys_cal['fdn'][0]:.3f}, {sys_cal['fdn'][1]:.3f}]; R_g(6.5 µm)/R_g(4 µm) = {sens:.3f} (sensitivity to the integration radius)",
            f"       off scale in the figure (drawn at the edge, but INCLUDED in medians and slope): "
            f"(a) {n_fa}, (b) {n_fb} points; (c) model-free Δn {_out_of_range(v1)[2:] or 'none'}, Δn̂ {_out_of_range(v2)[2:] or 'none'}"]

def m13_checkerboard(res, agg, cfg, d, base):
    """M13. Reproducibility of R̂ between the two checkerboard halves (dark field split by parity; bright field in
    both). (a) histogram of ΔR = R̂_A − R̂_B with robust σ; σ_ΔR/√2 is the scatter of ONE measurement, to be compared
    with the statistical u of the fit; (b) ΔR vs R̂ (full); (c) ΔR/u_c (u_c includes the systematics common to both
    halves, so this pull comes out narrow if u_c is inflated)."""
    (c0, _, _), (t0, t1, _) = cfg.fig_colours, cfg.fig_ink
    dR, uc, Rm, u_est = [], [], [], []
    for r in res:
        dc = os.path.join(base, "2_fields", r["name"], "cache")
        try:
            aj_, _ = _read_stage(dc, "checkerboard")
            me, _ = _read_stage(dc, "metrology")
        except (OSError, KeyError, ValueError) as e:
            print(f"  (M13: no checkerboard for {r['name']}: {e!r})", flush=True)
            continue
        yx = np.asarray(aj_["yx_conf"], float).reshape(-1, 2)
        d_ = np.asarray(aj_["dR_um"], float)
        u_ = np.asarray(aj_["uc_um"], float)
        y0, x0 = np.asarray(me["y0_um"], float), np.asarray(me["x0_um"], float)
        ok = np.isfinite(y0)
        for j in range(len(d_)):
            dd = np.hypot(y0 - yx[j, 0], x0 - yx[j, 1])
            dd[~ok] = np.inf
            i = int(np.argmin(dd)) if len(dd) else -1
            dR.append(d_[j]); uc.append(u_[j])
            Rm.append(me["R_um"][i] if i >= 0 and dd[i] < 1.5 else np.nan)
            u_est.append(me["u_R_est_um"][i] if i >= 0 and dd[i] < 1.5 else np.nan)
    if not dR:
        return ["  M13: no checkerboard cache (multi_checkerboard = 'none'?)"]
    dR, uc, Rm, u_est = (np.asarray(v, float) for v in (dR, uc, Rm, u_est))
    ok = np.isfinite(dR) & np.isfinite(uc) & (np.abs(dR) < 3)
    sig = _mad(dR[ok]) if ok.sum() > 3 else np.nan
    fig, ax = plt.subplots(1, 3, figsize=(cfg.fig_width_in, 2.6))
    a = ax[0]
    a.hist(dR[ok], 40, color=c0, alpha=0.7)
    a.set(xlabel="ΔR̂ = R̂_A − R̂_B [µm]", ylabel="counts")
    a.set_title(f"(a) N = {int(ok.sum())}: σ_rob(ΔR) = {sig:.3f} µm\n→ one measurement: σ/√2 = {sig / np.sqrt(2):.3f} µm "
                f"(median u_est {np.nanmedian(u_est):.3f})", fontsize=cfg.fig_font_pt - 0.5)
    b = ax[1]
    b.plot(Rm[ok], dR[ok], "o", ms=2.6, color=c0, mec="w", mew=0.3)
    b.axhline(0, color=t1, lw=0.6)
    b.set(xlabel="R̂ [µm]", ylabel="ΔR̂ [µm]", title="(b) difference between halves vs R̂")
    b.title.set_fontsize(cfg.fig_font_pt - 0.5)
    g = ax[2]
    pull = dR[ok] / uc[ok]
    g.hist(pull, np.linspace(-5, 5, 41), color=c0, alpha=0.7, density=True, label="ΔR/u_c")
    xx = np.linspace(-5, 5, 200)
    g.plot(xx, stats.norm.pdf(xx), color=t0, lw=1.0, label="N(0, 1)")
    f2 = float(np.mean(np.abs(pull) < 2))
    g.set(xlabel="ΔR̂ / u_c", ylabel="density")
    g.set_title(f"(c) |ΔR/u_c| < 2: {100 * f2:.0f} % (expected 95 %)\nσ_rob = {_mad(pull):.2f}",
                fontsize=cfg.fig_font_pt - 0.5)
    g.legend(loc="upper right", fontsize=cfg.fig_font_pt - 3)
    fig.suptitle("M13. Is R̂ reproduced between the two checkerboard halves? (independent dark-field noise)",
                 fontsize=cfg.fig_font_pt + 0.5)
    fig.tight_layout()
    _save_fig(fig, d, "M13_checkerboard", cfg)
    return [f"  M13: checkerboard, {int(ok.sum())} pairs: σ_rob(ΔR̂) = {sig:.4f} µm → σ of one measurement ≈ {sig / np.sqrt(2):.4f} µm "
            f"(median statistical u of the fit {np.nanmedian(u_est):.4f} µm; the halves share the bright field, so "
            f"this is a lower bound); |ΔR/u_c| < 2 in {100 * f2:.1f} %, σ_rob(ΔR/u_c) = {_mad(pull):.2f}"]

def m14_all(m, cfg, d):
    """M14. All fitted candidates, measured WITHOUT a fit (including the rejected ones): (a) OPD vs a_m (log-log) by
    class, with sphere lines for several Δn: are the 'strong' ones compact objects with a long optical path (another
    family) or badly fitted spheres? (b) shape index a_m/R_g by group (only R_g ≥ 1.9 µm), with the band given by a
    perfect sphere filtered by the aperture (simulated); flat disk ≈ 1.10, Gaussian profile ≈ 0.77."""
    (c0, c1, c2), (t0, t1, t2) = cfg.fig_colours, cfg.fig_ink
    ok = m["ok"]
    branch, threshold = _branch(m)
    groups = [(ok & m["in_stats"] & (branch == "main"), c0, "o", "statistics, main branch"),
              (ok & m["in_stats"] & (branch == "high"), c1, "o", "statistics, high branch"),
              (ok & (m["category"] == "strong"), c2, "^", "strong (Δn̂ > 0.07)"),
              (ok & (m["category"] == "small"), t1, "s", "small (R̂ < 1.5)"),
              (ok & (m["category"] == "dn_low"), t0, "v", "dn_low"),
              (ok & ~m["in_stats"] & np.isin(m["category"], ["isolated", "close"]), t2, "o", "accepted, excluded")]
    fig, ax = plt.subplots(1, 2, figsize=(cfg.fig_width_in, 3.0), gridspec_kw=dict(width_ratios=(1.3, 1)))
    a = ax[0]
    for msk, col, mk, lab in groups:
        if msk.any():
            a.plot(m["am"][msk], m["opd_um"][msk], mk, ms=2.8, color=col, mec="w", mew=0.3, alpha=0.85,
                   label=f"{lab}: {int(msk.sum())}")
    xx = np.geomspace(0.5, 7, 20)
    for dn_h in (0.022, 0.046, 0.1, 0.2):
        a.plot(xx, 2 * dn_h * xx, color=t2, lw=0.6, ls="--")
        a.text(6.5, 2 * dn_h * 6.5, f"Δn {dn_h:g}", fontsize=cfg.fig_font_pt - 3.2, color=t1, ha="right", va="bottom")
    a.set(xscale="log", yscale="log", xlabel="model-free a_m [µm]", ylabel="OPD = λφ0/2π [µm]")
    a.set_xticks([0.5, 1, 2, 3, 5], ["0.5", "1", "2", "3", "5"])
    a.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1], ["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    a.minorticks_off()
    a.set_title("(a) all classes: optical path vs width (no fit)", fontsize=cfg.fig_font_pt - 0.5)
    a.legend(loc="upper left", fontsize=cfg.fig_font_pt - 3.4)
    b = ax[1]
    with np.errstate(all="ignore"):
        shape_hw = m["am"] / m["Rg"]
    is_large = m["Rg"] >= 1.9
    data, xlabels, cols_ = [], [], []
    for msk, col, mk, lab in groups[:4]:
        v = shape_hw[msk & is_large & np.isfinite(shape_hw)]
        if len(v) >= 3:
            data.append(v); xlabels.append(lab.replace("statistics, ", "") + f"\n(N={len(v)})"); cols_.append(col)
    lo, hi = m["sys"]["shape_hw"]
    b.axhspan(lo, hi, color=t2, alpha=0.18, lw=0)
    if data:
        bp = b.boxplot(data, vert=True, patch_artist=True, widths=0.55, showfliers=False)
        for p_, col in zip(bp["boxes"], cols_):
            p_.set(facecolor=col, alpha=0.45)
        for i, v in enumerate(data):
            b.plot(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, ".", ms=2, color=cols_[i], alpha=0.6)
        b.set_xticks(range(1, len(data) + 1), xlabels, fontsize=cfg.fig_font_pt - 3)
    for y, lab in ((1.095, "flat disk"), (0.775, "Gaussian")):
        b.axhline(y, color=t1, lw=0.7, ls=":")
        b.text(0.5, y, lab, fontsize=cfg.fig_font_pt - 3.2, color=t1, va="bottom")
    b.text(0.5, hi, "simulated sphere", fontsize=cfg.fig_font_pt - 3.2, color=t1, va="bottom")
    b.set(ylabel="a_m / R_g (shape, Δn-free)")
    b.set_title("(b) shape index by group (R_g ≥ 1.9 µm)", fontsize=cfg.fig_font_pt - 0.5)
    fig.suptitle("M14. All fitted candidates, measured without a fit: what are the rejected ones?", fontsize=cfg.fig_font_pt + 0.5)
    fig.tight_layout()
    _save_fig(fig, d, "M14_all", cfg)
    row = lambda f: "; ".join(f"{lab}: {f(msk)}" for msk, _, _, lab in groups if msk.any())
    return ["  M14 (model-free, by group):",
            "       median a_m [µm]: " + row(lambda k: f"{np.nanmedian(m['am'][k]):.2f} (N {int(k.sum())})"),
            "       median model-free Δn: " + row(lambda k: f"{np.nanmedian(m['dn_nofit'][k]):.4f}"),
            f"       median shape a_m/R_g (R_g ≥ 1.9; simulated sphere in [{lo:.3f}, {hi:.3f}]): "
            + row(lambda k: f"{np.nanmedian(shape_hw[k & is_large]):.3f}" if (k & is_large).any() else "—")]

def m12_quality(res, agg, cfg, d):
    """M12. Where does the thin-sphere model fail? (a) χ²_red vs the fitted peak phase φ_fit = 4πΔn̂R̂/λ (if it grows
    with φ_fit, the projection approximation fails: Rytov or Mie); (b) φ_peak/φ_fit vs φ_fit: the same number as
    h_φ/2R̂ in M9, labelled for what it is (measured peak over the unfiltered model peak: < 1 because of the
    aperture); (c) fitted defocus Δẑ vs R̂ (if it orders with size, the fit trades Δz for R)."""
    c = _cols_sel(res, agg)
    lam, (_, c1, _), (_, t1, t2) = cfg.lambda_um, cfg.fig_colours, cfg.fig_ink
    R, dn, fp, chi2, dz, us = c["R_um"], c["dn"], c["peak_phase"], c["chi2_red"], c["dz_um"], c["used_sel"]
    phi_fit = 4 * np.pi * dn * R / lam
    with np.errstate(all="ignore"):
        q = fp / phi_fit
        ident = float(np.nanmax(np.abs(c["h_um"] / (2 * R) - q))) if len(R) else np.nan   # = 0: h_φ/2R̂ ≡ φ_peak/φ_fit
    fig, ax = plt.subplots(1, 3, figsize=(cfg.fig_width_in, 2.6))
    a = ax[0]
    _scatter_points(a, phi_fit, chi2, c, cfg)
    a.set_yscale("log")
    t_a, _ = _spearman_txt(phi_fit[us], chi2[us])
    a.set(xlabel="φ_fit = 4πΔn̂R̂/λ [rad]", ylabel="χ²_red of the fit")
    a.set_title(f"(a) fit quality\n{t_a}", fontsize=cfg.fig_font_pt - 0.5)
    a.legend(loc="upper left", fontsize=cfg.fig_font_pt - 3.2)
    b = ax[1]
    _scatter_points(b, phi_fit, q, c, cfg)
    b.axhline(1, color=t1, lw=0.8, ls="--")
    med_q = float(np.nanmedian(q[us])) if us.any() else np.nan
    b.axhline(med_q, color=c1, lw=0.9)
    t_b, _ = _spearman_txt(phi_fit[us], q[us])
    b.set(xlabel="φ_fit [rad]", ylabel="φ_peak / φ_fit  (= h_φ/2R̂ in M9)")
    b.set_title(f"(b) measured / model peak: median {med_q:.2f}\n{t_b}", fontsize=cfg.fig_font_pt - 0.5)
    g = ax[2]
    _scatter_points(g, R, dz, c, cfg)
    g.axhline(0, color=t1, lw=0.6)
    g.axvspan(0, cfg.cls_R_min_um, color=t2, alpha=0.12, lw=0)
    t_c, _ = _spearman_txt(R[us], dz[us])
    g.set(xlim=(0, None), xlabel="R̂ [µm]", ylabel="Δẑ (§7 focus + residual) [µm]")
    g.set_title(f"(c) defocus vs size\n{t_c}", fontsize=cfg.fig_font_pt - 0.5)
    fig.suptitle("M12. Where does the thin-sphere model fail? (isolated, flag 0)", fontsize=cfg.fig_font_pt + 0.5)
    fig.tight_layout()
    _save_fig(fig, d, "M12_quality", cfg)
    return [f"  M12: χ²_red vs φ_fit: {t_a}; median φ_peak/φ_fit {med_q:.3f} ({t_b}); Δẑ vs R̂: {t_c}",
            f"  M9 identity: max |h_φ/2R̂ − φ_peak/φ_fit| = {ident:.1e} (0 = h_φ adds no information about the height)"]

def general_extra_figures(res, agg, cfg, d, base=None):
    """M10-M14 in `d` (and 3_general/no_fit.csv); returns the text summary (also stored in agg['general_figures_text']
    for the multi-field report). Each figure runs in its own try: an error here does not stop the run."""
    apply_style(cfg)
    base = base or os.path.dirname(os.path.dirname(os.path.abspath(d)))
    L = ["QUANTITIES THAT DO NOT USE Δn̂ (M10-M14; h_φ in M9 = 2R̂·φ_peak/φ_fit by construction):"]
    try:
        m = measure_no_fit(res, agg, cfg, base)
        if m is not None:
            L.append(f"  model-free: {len(m['k'])} candidates measured, {int(m['ok'].sum())} valid; table in "
                     f"{_save_no_fit_csv(m, cfg, os.path.dirname(os.path.abspath(d)))}")
    except Exception as e:
        traceback.print_exc()
        m = None
        L.append(f"  model-free measurements: could not be computed ({e!r})")
    tasks = [(m10_R_dn, (res, agg, cfg, d, base)), (m12_quality, (res, agg, cfg, d)), (m13_checkerboard, (res, agg, cfg, d, base))]
    if m is not None:
        tasks[1:1] = [(m11_no_fit, (m, cfg, d))]
        tasks.append((m14_all, (m, cfg, d)))
    for f, args in tasks:
        try:
            L += f(*args)
        except Exception as e:
            traceback.print_exc()
            L.append(f"  {f.__name__}: could not be made ({e!r})")
    text_report = "\n".join(L)
    agg["general_figures_text"] = text_report
    print(text_report, flush=True)
    return text_report

def redo_general_figures(cfg: Config, show_figs=True):
    """MODE 'general_figures': redoes M9-M14 from the results already saved in `cfg.results_dir` (each field's
    `summary` and its caches), without rereading images or reconstructing. Writes
    <RES>/3_general/report_general_figures.txt."""
    base = os.path.abspath(cfg.results_dir)
    dm = os.path.join(base, "2_fields")
    names = _fields_with_results(base)
    if not names:
        raise FileNotFoundError(f"no field results in {dm}: run first with LOCAL_MODE = 'multi'")
    print(f"== general figures from {len(names)} fields in {dm}: {', '.join(names)}", flush=True)
    res = [_read_obj(os.path.join(dm, n), "summary") for n in names]
    agg = aggregate(res, cfg)                                       # fast: statistics on the saved results only
    d = os.path.join(base, "3_general", "figs")
    cg = replace(cfg, tag="general")
    apply_style(cg)
    agg["R_shape"] = m9_radius_height(res, agg, cg, d)             # M9 with the current labels
    text_report = general_extra_figures(res, agg, cg, d, base)
    os.makedirs(os.path.join(base, "3_general"), exist_ok=True)
    Path(base, "3_general", "report_general_figures.txt").write_text(text_report, encoding="utf-8")
    if show_figs:
        for f in ("M9_radius_height", "M10_R_dn", "M11_no_fit", "M12_quality", "M13_checkerboard", "M14_all"):
            _show_png(os.path.join(d, f + ".png"), f"multi-field analysis — {f}")
    return dict(res=res, aggregated=agg, text_report=text_report, dir=d)

# ---------- report and tables ----------
def report_multi(res, agg, gate, timings):
    """Text summary of all fields (standard u, k = 1)."""
    L = [f"Fields: {len(res)} ({', '.join(agg['sets'])})"]      # fields
    e = agg["R"]                                                  # pooled R
    if "D_mean_um" in e:                                         # present
        j = agg.get("R_jer", {})                                  # hierarchical bootstrap
        # pooled-R line (particle and hierarchical bootstrap, spread, lognormal, ΔAIC, z)
        L.append(f"POOLED R: N = {e['N_used']} (χ² outliers {e['N_outlier']}), mean = {_pm(e['D_mean_um'] / 2, e['u_D_mean_um'] / 2)} µm "
                 f"(particle bootstrap ⊕ syst.)" + (f"; with hierarchical bootstrap (fields and particles) ⊕ syst. ± "
                 f"{j['u_D_mean_um'] / 2:.3f} µm, 95% CI [{j['CI_D_mean_um'][0] / 2:.3f}, {j['CI_D_mean_um'][1] / 2:.3f}]" if j else "")
                 + f"; intrinsic spread {e['D_disp_um'] / 2:.3f} µm; lognormal median {np.exp(e['logn_mu']) / 2:.3f} µm; "
                 f"ΔAIC(logn−norm) = {e['dAIC_logn_minus_normal']:.1f}; z vs D_nom = {e['z_nominal']:.1f}")
    pp = agg.get("mean_of_means", {})                     # mean of the means
    if pp:                                                        # present
        L.append("MEAN OF THE MEANS (each field weighs equally; ± between-field scatter/√k): " + "; ".join(  # line
            f"{c} = {_pm(v[0], v[1])} µm ({v[2]} fields)" for c, v in pp.items() if np.isfinite(v[0])))
    mt = agg.get("meta", {})                                      # statistics of the statistics
    if mt:                                                        # present
        L.append("STATISTICS OF THE STATISTICS (one entry per field; standard u):")  # title
        for k, m in mt.items():                                   # each quantity
            # its line
            L.append(f"  {META_LABELS[k][1]} ({len(m['y'])} fields): weighted mean {_pm(m['mu_FE'], m['u_FE'], 4)}; random effects "
                     f"{_pm(m['mu_RE'], m['u_RE'], 4)} (τ = {m['tau']:.4f}); mean of the means {_pm(m['pp'], m['u_pp'], 4)}; "
                     f"Q = {m['Q']:.1f} (dof {m['gl']}, p = {m['p_Q']:.3g}), I² = {100 * m['I2']:.0f} %")
    eh = agg["h"]                                                 # pooled h
    if "D_mean_um" in eh:                                        # present
        # line
        L.append(f"POOLED h_φ: N = {eh['N_used']}, mean = {_pm(eh['D_mean_um'], eh['u_D_mean_um'])} µm, spread {eh['D_disp_um']:.3f} µm")
    if agg.get("R_shape"):                                        # truncated shape fit (M9)
        L.append(distributions_text(agg["R_shape"]))
    if agg.get("general_figures_text"):                                    # M10-M14: quantities that do not use Δn̂
        L.append(agg["general_figures_text"])
    m = agg.get("R_homogeneity")                                 # homogeneity between fields
    if m:                                                         # present
        # line
        L.append(f"Between fields (R̄, statistics only): weighted mean {_pm(m['mu_FE'], m['u_FE'])} µm; Q = {m['Q']:.2f} (dof {m['gl']}, "
                 f"p = {m['p_Q']:.3g}), I² = {100 * m['I2']:.0f} %, τ = {m['tau']:.3f} µm; random effects {_pm(m['mu_RE'], m['u_RE'])} µm "
                 f"(⊕ common syst. ± {m['u_RE_total']:.3f})")
    t = agg.get("tests_R")                                        # distribution tests
    if t:                                                         # present
        # line
        L.append(f"Distribution of R across fields: Kruskal-Wallis H = {t['kruskal_H']:.2f} (p = {t['kruskal_p']:.3g}); Anderson-Darling "
                 f"k = {t['k']}: {t['AD_statistic']:.2f} (p ≈ {t['AD_p']:.3g}, clipped to [0.001, 0.25]); Δn: KW p = {agg['tests_dn']['kruskal_p']:.3g}")
    s = agg["spatial"]                                           # spatial
    # densities and X²
    L.append(f"Density (accepted / usable area): global {s['global_density_mm2']:.0f} ± {s['u_global_density_mm2']:.0f} mm⁻²; per field "
             + ", ".join(f"{n} {v:.0f}±{u:.0f}" for n, v, u in zip(agg["sets"], s["density_mm2"], s["u_density_mm2"]))
             + (f"; X² = {s['X2']:.1f} (dof {s['gl']}, p = {s['p_X2']:.3g}; dispersion index {s['dispersion_index']:.2f})" if s["gl"] > 0 else ""))
    # Clark-Evans
    L.append("Clark-Evans R_CE (1 = random): " + ", ".join(f"{n} {v:.2f}±{u:.2f}" for n, v, u in zip(agg["sets"], s["R_CE"], s["u_R_CE"])))
    st = agg.get("structure")                                    # structure
    if st:                                                        # present
        # line
        L.append(f"Structure: median Δn {st['dn_median']:.4f} [quartiles {st['dn_quartiles'][0]:.4f}, {st['dn_quartiles'][1]:.4f}] "
                 f"(± {agg['u_sys_dn']:.4f} syst.); median h_φ/2R̂ {st['h_over_2R_median']:.2f} [{st['h_over_2R_quartiles'][0]:.2f}, "
                 f"{st['h_over_2R_quartiles'][1]:.2f}]; Spearman(R, Δn) = {st['spearman_R_dn']:.2f} (p = {st['p_spearman']:.3g})")
    rp = [x for x in agg.get("repeated", []) if x[2] > max(3 * x[4], 2)]  # pairs with many more matches than by chance
    if rp:                                                        # present
        L.append("WARNING, possibly repeated fields (accepted particles at the same position, < 1 µm): " + ", ".join(  # warning
            f"{a}-{b} {n}/{m} (chance {z:.2f})" for a, b, n, m, z in rp) + " → check that the stage was moved")
    L.append("Per field:")                                       # per field
    for r, q in zip(res, agg["per_set"]):                         # each field
        e, gg, a = q["R"], r["geometry"], r.get("checkerboard")       # statistics, geometry and checkerboard
        # field line: N, R̄, Δn, geometry, checkerboard, classes, memory and time
        L.append(f"  {r['name']}: N = {q['N']}" + (f", R̄ = {_pm(e['D_mean_um'] / 2, e['u_D_mean_um'] / 2)} µm, spread {e['D_disp_um'] / 2:.3f}"
                                                     if "D_mean_um" in e else " (no statistics)")
                 + f", median Δn {q['dn_median']:.4f}; h {gg['h_mm']:.2f} mm, NA {gg['na']:.4f}, synth. NA {r['na_synth']:.3f}, LEDs {r['n_leds']}"
                 + (f"; checkerboard {a['n_match']}/{min(a['n_A'], a['n_B'])}" if a else "") + f"; classes {r['categories']}; {r['rss_mb']:.0f} MB, "
                 f"{sum(r['timings'].values()) / 60:.1f} min")
    if gate and "PASS" in gate:                                   # gate
        # line
        L.append(f"Synthetic gate {'PASS' if gate['PASS'] else 'FAIL'}: recall {gate['recall_measurable']:.2f}, precision {gate['precision']:.2f}, "
                 f"R bias {gate['bias_R_um']:+.3f} (u {gate['u_R_median_um']:.3f}) µm, Δn bias {gate['bias_dn']:+.4f}; failing: "
                 f"{[k for k, ok in gate['criteria'].items() if not ok] or 'none'}")
    # resources and timings
    L.append(f"Execution: {timings['n_proc']} processes × {timings['threads']} threads ({timings['cores']} cores, {timings['free_mem_gb']:.1f} GB "
             f"free, ~{timings['mem_set_gb']:.1f} GB per field estimated); total {timings['total_min']:.1f} min "
             f"(sum over the fields {timings['sum_sets_min']:.1f} min)")
    return "\n".join(L)                                           # text

def _write_csv(res, agg, d):
    """sets.csv (one row per field) and particles.csv (one row per accepted particle, with its field)."""
    os.makedirs(d, exist_ok=True)                                 # folder
    # columns of particles.csv
    entry_keys = ("y_um", "x_um", "R_um", "u_R_um", "u_R_tot_um", "dn", "u_dn", "h_um", "u_h_um", "chi2_red", "dz_um", "R_V_um",
              "R_V_alt_um", "D_eq_um", "peak_phase", "flag", "category", "sel", "confirmed")
    with open(os.path.join(d, "particles.csv"), "w", newline="", encoding="utf-8") as f:  # file
        w = csv.writer(f)                                         # writer
        w.writerow(("region",) + entry_keys)                          # header
        for r in res:                                             # each field
            p = r["part"]                                         # particles
            for i in range(len(p["R_um"])):                       # each particle
                w.writerow([r["name"]] + [p[k][i] for k in entry_keys])  # row
    s = agg["spatial"]                                           # spatial
    with open(os.path.join(d, "sets.csv"), "w", newline="", encoding="utf-8") as f:  # sets.csv
        w = csv.writer(f)                                         # writer
        # header
        w.writerow(("region", "data_path", "N_statistics", "R_mean_um", "u_R_mean_um", "R_disp_um", "dn_median", "h_over_2R",
                    "n_accepted_fit", "area_mm2", "density_mm2", "R_CE", "h_mm", "na", "na_synth", "K", "min"))
        for i, (r, q) in enumerate(zip(res, agg["per_set"])):     # one row per field
            e = q["R"]                                            # statistics
            w.writerow([r["name"], r["data_path"], q["N"], e.get("R_mean_um", ""), e.get("u_R_mean_um", ""),  # row
                        e["D_disp_um"] / 2 if "D_disp_um" in e else "", q["dn_median"], q["h_over_2R"], s["n"][i],
                        s["area_mm2"][i], s["density_mm2"][i], s["R_CE"][i], r["geometry"]["h_mm"], r["geometry"]["na"],
                        r["na_synth"], r["sensor"]["K"], sum(r["timings"].values()) / 60])

# ---------- driver ----------
def _dark_folders(sets, ref, cfg):
    """Dark-frame folders of ALL fields and of the shared reference (L format), to pool them in the calibration."""
    leg = dict(cfg.legacy_folders)                               # subfolder names
    # dark frames of each field
    ds = [os.path.join(r, leg["dark"]) for _, r in sets if os.path.isdir(os.path.join(r, leg["dark"]))]
    if ref and os.path.isdir(os.path.join(ref, cfg.dark_ref_folder)):  # shared reference with dark frames
        ds.append(os.path.join(ref, cfg.dark_ref_folder))      # its dark frames
    return ds                                                     # list

def dark_summary(folders, cfg):
    """Are the dark frames of all acquisitions the same? Median and robust spatial σ [DN] per folder and exposure time
    (one frame)."""
    out = []                                                      # output
    for d in folders:                                            # each folder
        for (t, _, _), p in sorted(_list_files(d, cfg, False).items()):  # each exposure time
            a = _read_tiff(p[0]).astype(float)                    # first frame
            # (folder, nominal time [ms], median, robust σ)
            out.append((os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d), round(t * 1e3 + cfg.dead_time_s * 1e3),
                        float(np.median(a)), float(_mad(a))))
    return out                                                    # list

def _task_calibration(t):
    """STAGE 1 (run once): sensor (dark offset O + G·t with the dark frames of all acquisitions, defects, PTC,
    linearity, LED brightness with the shared flat), fixed mask of the dust on the optics, geometry (E18) and pupil
    (astigmatism) with the calibration field, and validation of the forward model (held-out LEDs). Everything the
    fields share."""
    cfg = _cfg_from_dict(t["cfg"])                                  # Config from the parent
    print(f"== SHARED CALIBRATION ({t['threads']} threads): field {cfg.data_path}, flat {cfg.flat_path}", flush=True)  # header
    # full pipeline on the calibration field, with held-out LEDs
    r = run_pipeline(cfg, full_run=True, validation=("held_out",), gate=False)
    # dark frames of all acquisitions
    darks_by_t = dark_summary([os.path.join(cfg.data_path, dict(cfg.legacy_folders)["dark"])] + list(cfg.extra_darks), cfg)
    med = np.array([m for *_, m, _ in darks_by_t])                       # medians
    # calibration report with the dark-frame summary
    txt = ("SHARED CALIBRATION (valid for all fields)\n" + report_text(r)
           + f"\nDark frames: {len(darks_by_t)} frames in {len(set(c for c, *_ in darks_by_t))} folders; median per frame {np.min(med):.1f}-"
             f"{np.max(med):.1f} DN (scatter between acquisitions {np.std(med):.2f} DN; they are centred before the temporal variance); "
             f"{r['sensor'].n_darks} frames per exposure time")
    Path(cfg.results_dir, "report_calibration.txt").write_text(txt, encoding="utf-8")  # writes it
    # saved for stage 2
    _save_obj(dict(darks=[list(map(str, x)) for x in darks_by_t], text_report=txt), cfg.results_dir, "calibration")
    print(txt, flush=True)                                        # to the console

def run_multi(cfg: Config):
    """All fields of view in a folder, in THREE STAGES:
    (1) SHARED CALIBRATION, once, in one process with all cores → <RES>/1_calibration: sensor, dark frames, noise,
        camera, LED brightness, fixed dust, geometry and pupil (+ validation with held-out LEDs);
    (2) FULL ANALYSIS OF EACH FIELD with that calibration, in parallel → <RES>/2_fields/<field>: reconstruction,
        detection, classification, fit of each particle, checkerboard, statistics, histogram, profile, figures and report;
    (3) MULTI-FIELD ANALYSIS with the statistics of each field → <RES>/3_general: statistics of the statistics
        (weighted mean, random effects, Q, I², mean of the means) of R̄, spread, Δn, h and density, plus the pooled
        population, profiles, mosaics and tables. Re-running does not redo what has already finished (per-stage cache)."""
    t_ini = time.time()                                           # clock
    cfg, sets, ref, cal = _field_setup(cfg)                       # fields, shared reference and calibration field
    base, cal_path = cfg.results_dir, dict(sets)[cal]             # absolute results folder and path of the calibration field
    os.makedirs(base, exist_ok=True)                              # creates it
    # header
    print(f"== FPM {len(sets)} fields → {base}" + (f"\n   shared reference (flat): {ref}" if ref else "")
          + f"\n   calibration field (geometry and pupil): {cal}", flush=True)
    # --- process plan (memory per field ≈ base + inputs·pixels·bytes)
    set_sizes = {n: _set_size(data_path, cfg) for n, data_path in sets}         # size of each field
    n_ref = len(inventory(cal_path, cfg)[1]["reference"])       # flat images
    # estimated RAM per field [GB]
    mem_set = cfg.multi_mem_gb or max(cfg.multi_mem_base_gb + (e - n_ref) * px * cfg.multi_bytes_px / 1e9 for e, px in set_sizes.values())
    ncpu, free = _n_cores(), _free_memory_gb()                  # cores and free RAM
    n_proc = cfg.multi_processes or max(1, min(len(sets), ncpu, int(0.85 * free // mem_set)))  # parallel processes
    threads = max(1, ncpu // n_proc)                                 # threads per process
    # script for the child processes
    script = _worker_script(cfg, os.path.join(base, "fpm_worker.py")) if cfg.multi_subprocesses else None
    if script is None:                                            # no script
        n_proc, threads = 1, ncpu                                    # everything serial with all cores
        print("  no worker script: everything runs serially in this process", flush=True)  # notice
    # plan
    print(f"  {ncpu} cores, {free:.1f} GB free, ~{mem_set:.1f} GB per field → {n_proc} processes × {threads} threads", flush=True)
    # --- STAGE 1: shared calibration
    d_cal = os.path.join(base, "1_calibration")                   # calibration folder
    c_cal = _calibration_config(cfg, sets, ref, cal, ncpu)        # its Config
    done_rows = []                                                   # cumulative table
    def on_finish(t, succeeded):
        """As soon as a stage finishes: its report on the console, one line per completed field, an alert if there are
        no particles and (optionally) its key figures in the plots pane. That way an error shows up without waiting the ~3 h."""
        if t["run_mode"] == "gate":                                   # the gate prints nothing
            return
        if not succeeded:                                              # it failed
            print(f"\n  ✗ {t['name']} FAILED: see {os.path.join(base, 'logs', t['name'] + '.log')}\n", flush=True)  # notice
            return
        d_t = d_cal if t["run_mode"] == "calibration" else os.path.join(base, "2_fields", t["name"])  # task folder
        # its report
        rep_ = os.path.join(d_t, "report_calibration.txt" if t["run_mode"] == "calibration" else f"report_{t['name']}.txt")
        if os.path.exists(rep_):                                  # it exists
            print("\n" + "─" * 100 + "\n" + Path(rep_).read_text(encoding="utf-8") + "\n" + "─" * 100, flush=True)  # prints it
        if t["run_mode"] != "set":                                    # only fields continue
            return
        try:                                                      # tries to read the summary
            rs = _read_obj(d_t, "summary")                        # summary
            p, e = rs["part"], rs["statistics_R"]                # particles and statistics
            # adds a row: accepted, in statistics, R̄ ± u, density and classes
            done_rows.append((t["name"], len(p["R_um"]), int(np.sum(p["sel"])), e.get("R_mean_um", np.nan), e.get("u_R_mean_um", np.nan),
                           len(p["R_um"]) / max(rs["usable_area_um2"] * 1e-6, 1e-12), rs["categories"]))
            print(f"\n  RESULTS SO FAR ({len(done_rows)}/{len(sets)} fields):", flush=True)  # cumulative table
            for n_, na_, ns_, rm_, ur_, de_, cl_ in done_rows:       # each row
                print(f"    {n_:>6}: accepted {na_:4d}, in statistics {ns_:4d}, R̄ = " + (f"{rm_:.3f} ± {ur_:.3f} µm" if np.isfinite(rm_)
                      else "   —   ") + f", density {de_:6.0f} mm⁻²; classes {cl_}", flush=True)
            if len(p["R_um"]) == 0:                               # no particles
                # alert
                print(f"  ⚠ {t['name']}: 0 accepted particles → check its F6 (detection) before letting the rest run", flush=True)
        except Exception as e:                                    # no summary
            print(f"  (no summary for {t['name']}: {e!r})", flush=True)
        if cfg.multi_show_on_finish:                         # show figures
            for f in cfg.multi_figs_on_finish:                  # the configured ones
                _show_png(os.path.join(d_t, "figs", f + ".png"), f"{t['name']} — {f}")  # in the Spyder plots pane
    print("\n== STAGE 1: shared calibration", flush=True)          # header
    frozen_cal = bool(globals().get("FREEZE_CALIBRATION")) and all(
        os.path.exists(os.path.join(d_cal, "cache", f"{e}.{x}")) for e in ("sensor", "geometry") for x in ("json", "npz"))
    if frozen_cal:                                                 # new fields: the ALREADY saved calibration is used as is
        print(f"  FREEZE_CALIBRATION = True: using the shared calibration saved in {d_cal} without recomputing it (the dark "
              f"frames of the new fields do not enter it); fields already processed come from the cache", flush=True)
        ok = {"1_calibration": True}
    else:
        # runs the calibration (one process, all cores)
        ok = _run_tasks([dict(run_mode="calibration", name="1_calibration", cfg=_cfg_to_dict(c_cal), threads=ncpu, n=0)], 1, script, base,
                       on_finish, cfg.multi_echo_log)
    if not ok.get("1_calibration"):                               # it failed
        raise RuntimeError(f"the shared calibration failed: see {os.path.join(base, 'logs', '1_calibration.log')}")
    cache_cal = os.path.join(d_cal, "cache")                      # calibration cache
    # --- STAGE 2: each field
    val = ["checkerboard"] if cfg.multi_checkerboard in ("all", "first") else []  # checkerboard if applicable
    def run_task(i, n, data_path):
        """Stage-2 task for field n (path): its folder, threads, figure label and shared calibration."""
        # field Config: its path, its folder, threads and label
        c = replace(cfg, data_path=data_path, results_dir=os.path.join(base, "2_fields", n), met_n_threads=threads,
                    tile_threads=min(cfg.tile_threads, threads), fig_list=tuple(cfg.fig_list_sets), tag=n)
        # task: mode, name, Config, validation, threads, size and references to the shared calibration
        return dict(run_mode="set", name=n, cfg=_cfg_to_dict(c), validation=val if (cfg.multi_checkerboard == "all" or i == 0) else [],
                    threads=threads, n=set_sizes[n][0], sen_ref=cache_cal, geo_ref=cache_cal if cfg.multi_geometry == "shared" else None)
    tasks = [run_task(i, n, data_path) for i, (n, data_path) in enumerate(sets)]  # tasks
    # optional gate
    gate_t = [dict(run_mode="gate", name="synthetic_gate", cfg=_cfg_to_dict(replace(cfg, met_n_threads=threads)), threads=threads, n=0)] if cfg.multi_gate else []
    print(f"\n== STAGE 2: full analysis of {len(tasks)} fields with the shared calibration", flush=True)  # header
    # from the largest to the smallest (better load balancing)
    ok.update(_run_tasks(sorted(tasks, key=lambda t: -t["n"]) + gate_t, n_proc, script, base, on_finish, cfg.multi_echo_log))
    # summaries of those that finished successfully
    res = [_read_obj(os.path.join(base, "2_fields", t["name"]), "summary") for t in tasks if ok.get(t["name"])]
    if not res:                                                   # none
        raise RuntimeError(f"no field finished successfully: see {os.path.join(base, 'logs')}")
    gate = _read_obj(base, "gate") if gate_t and ok.get("synthetic_gate") else {}  # gate result
    # --- STAGE 3: multi-field analysis (statistics of the statistics)
    print("\n== STAGE 3: multi-field analysis", flush=True)           # header
    d = os.path.join(base, "3_general")                           # folder
    agg = aggregate(res, cfg)                                       # joint statistics
    figures_multi(res, agg, replace(cfg, tag="general"), os.path.join(d, "figs"), base)   # 'GENERAL' label on M0-M14
    _write_csv(res, agg, d)                                    # CSV
    _save_obj(agg, d, "aggregated")                              # aggregated results
    # timings and resources
    timings = dict(n_proc=n_proc, threads=threads, cores=ncpu, free_mem_gb=free, mem_set_gb=mem_set, total_min=(time.time() - t_ini) / 60,
                   sum_sets_min=sum(sum(r["timings"].values()) for r in res) / 60)
    text_report = report_multi(res, agg, gate, timings)                # multi-field report
    if EXCLUDED:                                                 # excluded fields
        text_report += "\nFIELDS EXCLUDED (not run): " + "; ".join(EXCLUDED)
    failed = [t["name"] for t in tasks if not ok.get(t["name"])]  # failed
    if failed:                                                  # any
        text_report += f"\nFIELDS THAT FAILED (left out of the multi-field analysis): {failed}"
    Path(d, "report_general.txt").write_text(text_report, encoding="utf-8")  # writes it
    return dict(sets=res, aggregated=agg, gate=gate, text_report=text_report, dir=d, base=base, calibration=d_cal)  # full result
# %% [markdown]
# ## 12c. Height sweep and sensitivity (χ² envelopes) — mode 'sweep'
# **What it does.** Uses the images already measured (no need to measure again) and the shared calibration of §12b. For each
# chosen field it reconstructs MANY times with a different assumed geometry and, in each reconstruction, measures two things:
# 1. **Held-out χ²** (the 10 % of the LEDs left out of the reconstruction, §6/§10): how closely the predicted image of an
#    LED the algorithm never saw matches the measured image. This is the calibration criterion: it uses neither particles
#    nor any sphere model.
# 2. **R̂, Δn̂, OPD and a_m of a FIXED set of particles** (the same in every point, taken from the §12b analysis): this shows
#    how much each number moves when the geometry is wrong, comparing particle by particle (pairs).
#
# **Levels (in this order, all fields per level; the run can be stopped at any time and what is done stays saved):**
# - `cal`: the shared-calibration geometry as is (reference point for everything else).
# - `profile`: height h FIXED at h_cal + Δh for each Δh in `rel_heights_mm`; E18 refits everything else (lateral shift,
#   rotation and NA) with that h. This is the χ² **profile** in h: what remains of χ²(h) after letting the other parameters
#   compensate as much as they can.
# - `sens`: one parameter at a time, WITHOUT refitting the rest (NA ± 0.002, rotation ± 0.5°, h ± 2 mm, x ± 0.5 mm, flat
#   pupil, transition LEDs included, EPRY stopping criterion): sensitivity of χ², R̂ and the OPD to each one.
# - `dna`: the same profile heights with the NA shifted by δNA from the value E18 gave: one χ²(h) curve per δNA. The
#   **envelope** (for each h, the lowest of the curves) is the profile in the NA as well; its minimum is the height
#   preferred by the data.
#
# **Outputs** in `<RES>/4_sweep/`: `sweep.csv` (one row per point), `sweep_report.txt`, figures `B1_envelopes`
# (χ² vs h, preferred height per field, R̂ and OPD vs h, compensating parameters) and `B2_sensitivity`, and one folder per
# field with one file per point (`points/<id>.json/.npz`). Running again SKIPS the points already done.
#
# **Why this way.** The held-out χ²_red is ≈ 5, not 1 (the image model is not perfect), so the Δχ² = 1 criterion is not
# used: the uncertainty of the preferred height comes from (i) a bootstrap over the held-out LEDs within each field and
# (ii) the scatter between fields. The set of held-out LEDs entering the metric is the SAME in every point of a field:
# LEDs that fall in the bright-/dark-field transition band in any of the points are removed (that band moves with h and
# would change the set). It does not touch any cached stage of §2-§12.
#
# **Functions.** `run_sweep` (mode 'sweep'), `_sweep_context`, `_sweep_region`, `_sweep_geo_h` (E18 with fixed h),
# `_sweep_point`, `_sweep_particles`, `_sweep_summary` (table, figures B1-B2 and report; mode 'sweep_figures' redoes only that).

# %%
_SWEEP_DEFAULTS = dict(
    regions=None,            # None = the calibration field and the following ones up to n_regions; or list ["med1", "med5", ...]
    n_regions=3,
    rel_heights_mm=(-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0),   # Δh relative to the calibrated h [mm]
    dna=(-0.003, -0.0015, 0.0015, 0.003),   # δNA of the extra envelope curves (in addition to δNA = 0)
    sensitivity=(            # (name, what, how much): one parameter at a time, without refitting the rest
        ("NA −0.002", "na", -0.002), ("NA +0.002", "na", 0.002),
        ("rotation −0.5°", "rot", -0.5), ("rotation +0.5°", "rot", 0.5),
        ("h −2 mm (no refit)", "h", -2.0), ("h +2 mm (no refit)", "h", 2.0),
        ("x −0.5 mm", "tx", -0.5), ("x +0.5 mm", "tx", 0.5),
        ("flat pupil (no astigmatism)", "pupil", 0),
        ("with transition LEDs", "cfg", dict(transition_na=1.0)),
        ("EPRY short (patience 4)", "cfg", dict(patience_it=4)),
        ("EPRY long (patience 20, max. 200 it)", "cfg", dict(patience_it=20, it_epry=200)),
        ("pupil ×0.8", "pupil_scale", 0.8), ("pupil ×1.2", "pupil_scale", 1.2),          # pupil uncertainty:
        ("astigmatism ×0.8", "astig_scale", 0.8), ("astigmatism ×1.2", "astig_scale", 1.2),   # ±20 % (all / astig. only)
        ("NA −0.003", "na", -0.003), ("NA −0.001", "na", -0.001), ("NA +0.001", "na", 0.001), ("NA +0.003", "na", 0.003),
    ),
    sweep_levels=("cal", "profile", "sens", "dna"),   # which levels to run and in what order ('profile_var': see profile_variants)
    profile_variants=(),      # level 'profile_var': the SAME profile in h with another Config, e.g. (("EPRY long", dict(patience_it=20,
                              # it_epry=200), ["med1"]),): (name, Config changes, fields or None = all). Shows whether the
                              # scatter between neighbouring reconstructions drops with another Config (compared in the report)
    max_part=40,              # fixed particles per field (isolated, flag 0, those with the lowest fit χ²)
    fit_spheres=True,              # fit the sphere at each point (R̂, Δn̂); False = only OPD and a_m (faster)
    crop_px=None,          # side [LR px] of a CENTRAL crop to run faster; None = full field
    metric="chi2r_fitted",   # 'chi2r_fitted' (gain and background free per LED) or 'chi2r' (model gain/background)
    transition_edge=0.97,    # held-out LEDs left out of the metric if edge·NA < sinθ < transition_na·NA in ANY point
    bootstrap=400,            # resamplings of the held-out LEDs for the uncertainty of the preferred height
    rel_width=0.01,           # width of the minimum: range of h with envelope ≤ (1 + rel_width)·minimum
    u_h_manual_mm=2.0,          # uncertainty of the hand-measured height (band in B1)
    folder_name="4_sweep",
    redo=False,            # True = also recompute the points already saved
)

def _sweep_params():
    """Sweep parameters: those of `_SWEEP_DEFAULTS` overridden by LOCAL_SWEEP (local configuration block)."""
    return {**_SWEEP_DEFAULTS, **(globals().get("LOCAL_SWEEP") or {})}

def _sweep_slug(x):
    """Text → file name (ASCII)."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(x).replace("−", "-")).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9+.\-]+", "_", s).strip("_")[:60]

def _sweep_specs(par):
    """List of points to compute (each a dict with id, level, type and what changes), in the order they are computed."""
    hs = sorted({float(x) for x in par["rel_heights_mm"]} | {0.0}, key=lambda x: (abs(x), x))   # from the centre outwards
    L = [dict(id="cal", sweep_level="cal", type_name="cal", case="shared calibration", dh=0.0, dna=0.0)]
    L += [dict(id=f"profile_h{dh:+06.2f}_na+0.0000", sweep_level="profile", type_name="profile", case=f"profile Δh = {dh:+.1f} mm", dh=dh, dna=0.0)
          for dh in hs]
    for name, category, value in par["sensitivity"]:
        L.append(dict(id=f"sens_{category}_{_sweep_slug(value)}", sweep_level="sens", type_name="sens", case=name, category=category, value=value,
                      dh=float(value) if category == "h" else 0.0, dna=float(value) if category == "na" else 0.0))
    L += [dict(id=f"profile_h{dh:+06.2f}_na{dna:+.4f}", sweep_level="dna", type_name="profile", case=f"profile Δh = {dh:+.1f} mm, δNA = {dna:+.4f}",
               dh=dh, dna=float(dna)) for dna in par["dna"] for dh in hs]
    for v in par.get("profile_variants") or ():
        name, changes = v[0], dict(v[1])
        regs = list(v[2]) if len(v) > 2 and v[2] else None
        L += [dict(id=f"profile_var_{_sweep_slug(name)}_h{dh:+06.2f}", sweep_level="profile_var", type_name="profile_var", variant=name,
                   case=f"{name}: profile Δh = {dh:+.1f} mm", dh=dh, dna=0.0, cfg=changes, regions=regs) for dh in hs]
    return L

def _sweep_context(cfg, par):
    """Fields, shared calibration (sensor and geometry) and folders. If the shared calibration is missing it runs it (stage 1
    of §12b, same Config: the cache ends up identical to that of a 'multi' run)."""
    cfg, sets, ref, cal = _field_setup(cfg)
    base, names = cfg.results_dir, [n for n, _ in sets]
    d_cal = os.path.join(base, "1_calibration")
    cache_cal = os.path.join(d_cal, "cache")
    ncpu = _n_cores()
    if not all(os.path.exists(os.path.join(cache_cal, f"{e}.json")) for e in ("sensor", "geometry")):
        print("== sweep: no saved shared calibration; running it now (stage 1 of 'multi')", flush=True)
        c_cal = _calibration_config(cfg, sets, ref, cal, ncpu)
        _task_calibration(dict(cfg=_cfg_to_dict(c_cal), threads=ncpu))
    if par["regions"]:
        not_found = [n for n in par["regions"] if n not in names]
        if not_found:
            raise ValueError(f"sweep: fields {not_found} not found; available: {names}")
        chosen = list(par["regions"])
    else:
        chosen = ([cal] + [n for n in names if n != cal])[:max(1, int(par["n_regions"]))]
    folder_name = par["folder_name"] + (f"_crop{int(par['crop_px'])}" if par["crop_px"] else "")
    return dict(cfg=cfg, sets=dict(sets), names=names, cal=cal, cache_cal=cache_cal, chosen=chosen, base=base,
                d=os.path.join(base, folder_name), ncpu=ncpu)

def _sweep_circles(stack, cfg, idx, geo0):
    """Centres of the bright-field circles (E18, `BrightfieldCircleInitializer`) measured ONCE with the calibrated geometry:
    (frame index within `idx`, NA_x, NA_y, weight) of the accepted ones and the NA of the circle radius. These are the data of
    the E18 physical fit; with them `_sweep_geo_h` redoes that fit with the height fixed."""
    H, W = stack.I.shape[1:]
    n = min(H, W)
    I, _ = _crop(stack, idx, geo0.image_orientation, (H - n) // 2, (W - n) // 2, n)
    lo = -cfg.tz_bound_mm[1] * 1e-3
    par = fpm.PlanarArrayCalibrationParameters(
        translation=(True, True, True), rotation=(False, False, True),
        translation_spec=fpm.CalibrationParameterSpec(lo, -lo, scale=cfg.calib_scale[0], finite_difference_step=cfg.calib_diff_step[0]),
        rotation_spec=fpm.CalibrationParameterSpec(geo0.rz_rad - np.radians(cfg.rot_bound_deg), geo0.rz_rad + np.radians(cfg.rot_bound_deg),
                                                   scale=cfg.calib_scale[1], finite_difference_step=cfg.calib_diff_step[1]))
    ini = fpm.BrightfieldCircleInitializer(par, options=fpm.BrightfieldCircleOptions(
        center_search_radius_na=cfg.search_center_na, pupil_radius_search_na=cfg.search_radius_na))
    ill, op = _illumination(cfg, geo0.t_m, geo0.rz_rad, stack.row[idx], stack.col[idx]), _optics(cfg, geo0.na)
    r = ini.initialize(I, op, ill, fpm.compile_model(op, ill, (n, n), (geo0.u * n, geo0.u * n)))
    obs = [o for o in r.observations if o.accepted and o.detected_na is not None]
    if len(obs) < 2:
        raise RuntimeError(f"E18: only {len(obs)} bright-field circles accepted")
    c = np.array([[o.frame_index, *np.asarray(o.detected_na, float), o.confidence] for o in obs], float)
    k, w, na = idx[c[:, 0].astype(int)], np.maximum(c[:, 3], 1e-6), float(r.diagnostics.fitted_pupil_radius_na)
    free, rms, _, _ = _fit_circle_pose(cfg, geo0, stack.row[k], stack.col[k], c[:, 1:3], w, na) if len(k) >= 3 else (geo0, np.nan, 0, 0)
    return dict(frame_idx=c[:, 0].astype(int), na_xy=c[:, 1:3], weight=w, na_circle_radius=na, rms_free=rms,
                h_free_mm=float(-free.t_m[2] * 1e3))

def _fit_circle_pose(cfg, geo0, row, col, na_xy, weight, na_radius, h_mm=None):
    """Pose of the LED array that best predicts the centres `na_xy` of the bright-field circles of the LEDs (row, col):
    (t_x, t_y, r_z) with the height FIXED at `h_mm`, or (t_x, t_y, h, r_z) if it is None. Least squares weighted by the
    confidence of each circle; the NA is that of the circle radius (independent of h). Returns (Geometry, rms residual
    [NA], converged, fitted parameters [mm, mm, (mm), deg from geo0])."""
    w, h0 = np.sqrt(weight / weight.mean()), -geo0.t_m[2] * 1e3
    def geo_of(x):
        return replace(geo0, na=na_radius, t_m=(x[0] * 1e-3, x[1] * 1e-3, -(x[2] if h_mm is None else h_mm) * 1e-3),
                       rz_rad=geo0.rz_rad + np.radians(x[-1]))
    def misfit(x):
        return cfg.lambda_um * _k_frames(cfg, geo_of(x), row, col)[0] - na_xy
    tx, ty = geo0.t_m[0] * 1e3, geo0.t_m[1] * 1e3
    if h_mm is None:
        x0, scale = np.array([tx, ty, h0, 0.0]), (0.5, 0.5, 2.0, 0.5)
    else:                                                         # the shift that keeps the angles scales with h
        x0, scale = np.array([tx * h_mm / h0, ty * h_mm / h0, 0.0]), (0.5, 0.5, 0.5)
    r = optimize.least_squares(lambda x: (misfit(x) * w[:, None]).ravel(), x0, x_scale=scale, diff_step=1e-4)
    return geo_of(r.x), float(np.sqrt(np.mean(np.sum(misfit(r.x) ** 2, 1)))), bool(r.success), r.x

def _sweep_geo_h(stack, cfg, idx, geo0, h_mm, circ):
    """E18 physical fit with the height FIXED at h_mm: the (tx, ty, rz) that best predict the circle centres `circ`
    (measured once, `_sweep_circles`). Returns (Geometry, diagnostics)."""
    row, col = stack.row[idx][circ["frame_idx"]], stack.col[idx][circ["frame_idx"]]
    geo, rms, converged, _ = _fit_circle_pose(cfg, geo0, row, col, circ["na_xy"], circ["weight"], circ["na_circle_radius"], h_mm)
    geo = replace(geo, diag=dict(calibration=[dict(h_fixed_mm=h_mm, rms_na=rms, n_circles=len(row))]))
    return geo, dict(rms_na=rms, na_e18=circ["na_circle_radius"], z_fixed=True, n_circles=int(len(row)), converged=converged,
                     rms_free=circ["rms_free"], h_free_mm=circ["h_free_mm"])

def _sweep_crop_ref(rc, r0, c0, nH, nW, u, dx_lr, margin_um):
    """Candidates of §7-§8 (full field) → frame of the central crop; returns (cropped rc, mask of those that stay inside)."""
    rc = dict(rc)
    rc["y_um"], rc["x_um"] = np.asarray(rc["y_um"]) - r0 * dx_lr, np.asarray(rc["x_um"]) - c0 * dx_lr
    for c in ("seg_labels", "artifact_mask"):
        rc[c] = np.ascontiguousarray(np.asarray(rc[c])[r0 * u:(r0 + nH) * u, c0 * u:(c0 + nW) * u])
    inside = ((rc["y_um"] > margin_um) & (rc["y_um"] < nH * dx_lr - margin_um) & (rc["x_um"] > margin_um)
              & (rc["x_um"] < nW * dx_lr - margin_um))
    return rc, inside

def _sweep_region(ctx, name, par, geom_key):
    """Loads one field for the sweep: Config, preprocessed stack (with the shared sensor), reference geometry, used/held-out
    partition and the fixed particles (from the §12b cache if it exists). Prepares its folder (and archives old points if
    the calibration, the crop or the other sweep settings changed)."""
    cfg, base = ctx["cfg"], ctx["base"]
    cr = replace(cfg, data_path=ctx["sets"][name], results_dir=os.path.join(ctx["d"], name), met_n_threads=ctx["ncpu"],
                 tile_threads=max(1, ctx["ncpu"]), tag=name)
    d = os.path.join(ctx["d"], name)
    meta = dict(geometry_key=geom_key, crop_px=par["crop_px"], max_part=par["max_part"], fit_spheres=bool(par["fit_spheres"]),
                seed=cfg.seed, frac_held_out=cfg.frac_held_out)
    pm = os.path.join(d, "meta.json")
    if os.path.exists(pm):
        old = _json_load(pm)
        if old != json.loads(json.dumps(meta)):
            dest = f"{d}_old_{time.strftime('%Y%m%d_%H%M%S')}"
            print(f"  WARNING: {name}: the calibration or the sweep configuration changed; old points moved to {dest}", flush=True)
            os.replace(d, dest)
    os.makedirs(os.path.join(d, "points"), exist_ok=True)
    _json_dump(meta, pm, indent=1, default=str)
    sen, _ = _read_stage(ctx["cache_cal"], "sensor")
    if cfg.multi_geometry == "shared" or name == ctx["cal"]:
        geo0, _ = _read_stage(ctx["cache_cal"], "geometry")
    else:
        pg = os.path.join(base, "2_fields", name, "cache")
        geo0 = _read_stage(pg, "geometry")[0] if os.path.exists(os.path.join(pg, "geometry.json")) else None
    t0 = time.time()
    stack = _load_stack(cr, sen)                                  # as in §12b with the shared sensor
    H, W = stack.I.shape[1:]
    r0 = c0 = 0
    nH, nW = H, W
    if par["crop_px"]:                                         # CENTRAL crop (the pose of each tile is measured from the centre)
        n = int(min(par["crop_px"], H, W))
        nH, nW = n - (H - n) % 2, n - (W - n) % 2
        r0, c0 = (H - nH) // 2, (W - nW) // 2
        stack = replace(stack, I=np.ascontiguousarray(stack.I[:, r0:r0 + nH, c0:c0 + nW]),
                       mask=np.ascontiguousarray(stack.mask[:, r0:r0 + nH, c0:c0 + nW]))
    if geo0 is None:
        print(f"  {name}: no saved geometry → running E18 now", flush=True)
        geo0 = prepare_geometry(stack, cr)
    us, ret = held_out_partition(stack, cr)
    R = dict(name=name, cr=cr, d=d, stack=stack, geo0=geo0, h0=float(-geo0.t_m[2] * 1e3), us=us, ret=ret, ref=None,
             crop=(r0, c0, nH, nW))
    pref = os.path.join(d, "reference_particles.json")
    if os.path.exists(pref):                                      # already chosen in a previous run
        R["ref"] = _read_obj(d, "reference_particles")
    else:
        dc = os.path.join(base, "2_fields", name, "cache")
        try:
            rc, _ = _read_stage(dc, "reclassification")
            aj, _ = _read_stage(dc, "metrology")
        except (OSError, KeyError, ValueError):
            rc = aj = None
        if rc is not None:
            R["ref"] = _sweep_choose(rc, aj, R, par, "§12b cache (2_fields)")
            _save_obj(R["ref"], d, "reference_particles")
    print(f"  {name}: {len(stack.row)} LEDs ({len(ret)} held out), {nH}×{nW} px, h_cal = {R['h0']:.2f} mm, NA_cal = "
          f"{geo0.na:.4f}; fixed particles: " + (f"{len(R['ref']['k'])} ({R['ref']['origin_kind']})" if R["ref"] else
          "chosen at the 'cal' point") + f"  [load {time.time() - t0:.0f} s]", flush=True)
    return R

def _sweep_choose(rc, aj, R, par, origin_kind):
    """Fixed particles: isolated, flag 0, finite R; the `max_part` with the lowest fit χ² (inside the crop, if any)."""
    r0, c0, nH, nW = R["crop"]
    if r0 or c0:                                                  # full-field cache → crop frame
        rc, inside = _sweep_crop_ref(rc, r0, c0, nH, nW, R["geo0"].u, R["stack"].dx_um, 10.0)
    else:
        inside = np.ones(len(rc["y_um"]), bool)
    category = np.asarray(rc["category"]).astype(str)
    ok = np.flatnonzero((category == "isolated") & (np.asarray(aj["flag"]) == 0) & np.isfinite(np.asarray(aj["R_um"], float)) & inside)
    ok = ok[np.argsort(np.asarray(aj["chi2_red"], float)[ok])][:int(par["max_part"])]
    ok = np.sort(ok)
    entry_keys = ("y_um", "x_um", "D_eq_um", "category", "dz_focus_um", "dn_eff", "peak_phase")
    rc_min = {c: np.asarray(rc[c]) for c in entry_keys if c in rc}
    rc_min.update(seg_labels=np.asarray(rc["seg_labels"]), artifact_mask=np.asarray(rc["artifact_mask"], bool))
    return dict(rc=rc_min, k=ok, origin_kind=origin_kind, R_um_ref=np.asarray(aj["R_um"], float)[ok], dn_ref=np.asarray(aj["dn"], float)[ok])

def _sweep_particles(rec, ref, cr, par):
    """Measurements of the fixed particles in one reconstruction: fit-free (φ0, OPD, ∫φ, a_m, R_g; as in M11) and, if
    `par['fit_spheres']`, the §8 sphere fit (R̂, Δn̂, χ²). One value per particle, in the order of ref['k']."""
    obj, dx, nas = rec["obj"], float(rec["dx_hr_um"]), float(rec["na_synth"])
    rc, ks = ref["rc"], np.asarray(ref["k"], int)
    n = _patch_side(dx)
    dil = max(int(round(cr.lambda_um / (2 * nas) / dx)), 1)
    cols = ("phi0", "I", "M2", "am", "Rg", "opd_um", "R_um", "dn", "chi2_red", "flag", "dz_um")
    out = {c: np.full(len(ks), np.nan) for c in cols}
    for j, k in enumerate(ks):
        m, *_ = _candidate_moments(obj, rc, k, n, dil, dx, cr)
        if m is None:
            continue
        I5, M25, _ = m[1][1]
        out["phi0"][j], out["I"][j], out["M2"][j] = m[0], I5, M25
    out["am"], out["Rg"] = _moment_radii(out["phi0"], out["I"], out["M2"])
    with np.errstate(all="ignore"):
        out["opd_um"] = cr.lambda_um * out["phi0"] / (2 * np.pi)
    if par["fit_spheres"] and len(ks):
        aj = fit_particles(obj, rc, dx, nas, cr, indices=ks, coverage=rec["coverage_k"])
        for c in ("R_um", "dn", "chi2_red", "flag", "dz_um"):
            out[c] = np.asarray(aj[c], float)[ks]
    return out

def _sweep_point(R, spec, par):
    """One sweep point: geometry (and Config) of the point → reconstruction with the used LEDs → prediction of ALL LEDs
    (χ²_red per LED) → measurements of the fixed particles. Returns the dict that is saved."""
    t0 = time.time()
    cr, geo0, stack = R["cr"], R["geo0"], R["stack"]
    geo, diag = geo0, {}
    if spec["type_name"] in ("profile", "profile_var"):
        if spec.get("cfg"):                                        # profile variant: another Config (e.g. longer EPRY)
            cr = replace(cr, **spec["cfg"])
        if R.get("circles") is None:                             # bright-field circle centres: once per field
            R["circles"] = _sweep_circles(stack, cr, R["us"], geo0)
            c_ = R["circles"]
            print(f"    {R['name']}: {len(c_['frame_idx'])} bright-field circles; free E18: h = {c_['h_free_mm']:.2f} mm, "
                  f"rms = {c_['rms_free']:.4f} NA; NA from the radius = {c_['na_circle_radius']:.4f}", flush=True)
        geo, diag = _sweep_geo_h(stack, cr, R["us"], geo0, R["h0"] + spec["dh"], R["circles"])
        geo = replace(geo, na=geo.na + spec["dna"])
    elif spec["type_name"] == "sens":
        c, v = spec["category"], spec["value"]
        if c == "na":
            geo = replace(geo0, na=geo0.na + v)
        elif c == "rot":
            geo = replace(geo0, rz_rad=geo0.rz_rad + np.radians(v))
        elif c == "h":
            geo = replace(geo0, t_m=(geo0.t_m[0], geo0.t_m[1], geo0.t_m[2] - v * 1e-3))
        elif c in ("tx", "ty"):
            t = list(geo0.t_m)
            t[0 if c == "tx" else 1] += v * 1e-3
            geo = replace(geo0, t_m=tuple(t))
        elif c == "pupil":
            geo = replace(geo0, aberr_um=(0.0, 0.0, 0.0))
        elif c == "pupil_scale":                                # the whole aberration (Δz_x, Δz_y, Δz_45) × v
            geo = replace(geo0, aberr_um=tuple(float(a) * v for a in geo0.aberr_um))
        elif c == "astig_scale":                                 # only the astigmatism × v; the mean defocus (Δz_x+Δz_y)/2 is kept
            ax, ay, a45 = geo0.aberr_um
            m, a = (ax + ay) / 2, (ax - ay) / 2 * v
            geo = replace(geo0, aberr_um=(m + a, m - a, a45 * v))
        elif c == "cfg":
            cr = replace(cr, **dict(v))
        else:
            raise ValueError(f"sensitivity: unknown category {c!r}")
    t1 = time.time()
    rec = reconstruct_dataset(stack, cr, leds=R["us"], geo=geo)
    t_rec = time.time() - t1
    pr = predict_leds(rec, stack, np.arange(len(stack.row)), cr)
    _, sin_k = _k_frames(cr, geo, stack.row, stack.col)
    if R["ref"] is None and spec["id"] == "cal":                   # no §12b cache: detect in this reconstruction
        print(f"    {R['name']}: detecting and fitting particles in the reference reconstruction…", flush=True)
        obj, dx, nas = rec["obj"], rec["dx_hr_um"], rec["na_synth"]
        cls = classify(obj, _detect(obj, dx, cr), dx, nas, cr)
        aj = fit_particles(obj, cls, dx, nas, cr, coverage=rec["coverage_k"])
        R["ref"] = _sweep_choose(reclassify(cls, aj, cr), aj, dict(R, crop=(0, 0) + tuple(stack.I.shape[1:])), par,
                               "detected in the sweep")
        _save_obj(R["ref"], R["d"], "reference_particles")
    part = _sweep_particles(rec, R["ref"], cr, par) if R["ref"] is not None and len(R["ref"]["k"]) else {}
    g = rec["geometry"]
    out = dict(id=spec["id"], region=R["name"], sweep_level=spec["sweep_level"], type_name=spec["type_name"], case=spec["case"], dh=spec["dh"],
               dna=spec["dna"], h_mm=float(g["physical"]["h_mm"]), na=float(geo.na), rot_deg=float(g["physical"]["rot_deg"]),
               tx_mm=float(g["physical"]["tx_mm"]), ty_mm=float(g["physical"]["ty_mm"]), aberr_um=list(geo.aberr_um),
               na_synth=float(rec["na_synth"]), transition_na=float(cr.transition_na), led=np.asarray(pr["idx"]),
               used_flag=np.asarray(pr["used_flag"], bool), held_out_led=np.isin(pr["idx"], R["ret"]), sin_theta=np.asarray(sin_k)[pr["idx"]],
               chi2r=np.asarray(pr["chi2r_model"], float), chi2r_fitted=np.asarray(pr["chi2r_fitted"], float),
               n_transition=int(len(rec["transition_leds"])), it_epry=[int(x) for x in rec["it_epry"]],
               conjugated=bool(rec["sign"]["conjugated_at_end"]), e18=diag, part=part, k_part=np.asarray(R["ref"]["k"]) if R["ref"] else np.zeros(0, int),
               t_rec_s=round(t_rec, 1), t_total_s=round(time.time() - t0, 1))
    return out

def run_sweep(cfg: Config, figures_only=False):
    """MODE 'sweep': computes the missing points (level by level, all fields in each level) and, after each level,
    redoes the table, figures B1-B2 and the report with whatever is available. `figures_only=True`: only that (mode
    'sweep_figures')."""
    par = _sweep_params()
    ctx = _sweep_context(cfg, par)
    os.makedirs(ctx["d"], exist_ok=True)
    if figures_only:
        return _sweep_summary(ctx, par)
    specs = _sweep_specs(par)
    geom_key = _json_load(os.path.join(ctx["cache_cal"], "geometry.json"))["cache_key"]
    def is_done(n, e):
        """The point is saved AND belongs to the current calibration (`_sweep_region` archives the others)."""
        pm = os.path.join(ctx["d"], n, "meta.json")
        return (not par["redo"] and os.path.exists(os.path.join(ctx["d"], n, "points", f"{e['id']}.json"))
                and os.path.exists(pm) and _json_load(pm).get("geometry_key") == geom_key)
    n_tot = sum(e["sweep_level"] in par["sweep_levels"] for e in specs) * len(ctx["chosen"])
    print(f"== SWEEP: fields {ctx['chosen']} (shared calibration: {ctx['cal']}); {n_tot} points in total; levels "
          f"{list(par['sweep_levels'])} → {ctx['d']}", flush=True)
    loaded, t_point, redone = {}, [], set()
    t_ini = time.time()
    for sweep_level in par["sweep_levels"]:
        va = lambda n, e: not e.get("regions") or n in e["regions"]    # variants restricted to some fields
        n_pending_total = sum(1 for n in ctx["chosen"] for e in specs if e["sweep_level"] == sweep_level and va(n, e) and not is_done(n, e))
        print(f"\n== level '{sweep_level}': {n_pending_total} points to compute", flush=True)
        for name in ctx["chosen"]:
            pending = [e for e in specs if e["sweep_level"] == sweep_level and va(name, e) and not is_done(name, e) and (name, e["id"]) not in redone]
            if not pending:
                continue
            if name not in loaded:
                try:
                    loaded[name] = _sweep_region(ctx, name, par, geom_key)
                except Exception as ex:
                    traceback.print_exc()
                    print(f"  ✗ {name}: could not be loaded ({ex!r}); skipped", flush=True)
                    loaded[name] = None
            R = loaded[name]
            if R is None:
                continue
            for e in pending:
                t0 = time.time()
                try:
                    out = _sweep_point(R, e, par)
                    _save_obj(out, os.path.join(R["d"], "points"), e["id"])
                    pe = Path(R["d"], "points", f"{e['id']}.error.txt")
                    if pe.exists():
                        pe.unlink()
                    redone.add((name, e["id"]))
                    t_point.append(time.time() - t0)
                    n_pending_total -= 1
                    m = _sweep_quick_metric(out, par, cfg)
                    print(f"  ✓ {name} {e['case']}: h = {out['h_mm']:.2f} mm, NA = {out['na']:.4f}, median χ²_ho = {m:.3f}, "
                          f"median R̂ = {np.nanmedian(out['part'].get('R_um', [np.nan])) if out['part'] else np.nan:.3f} µm  "
                          f"[{t_point[-1] / 60:.1f} min; {n_pending_total} left in this level ≈ "
                          f"{n_pending_total * np.median(t_point) / 3600:.1f} h]", flush=True)
                except Exception as ex:
                    traceback.print_exc()
                    Path(R["d"], "points", f"{e['id']}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    print(f"  ✗ {name} {e['case']}: failed ({ex!r}); continuing with the rest", flush=True)
                gc.collect()
        if t_point and sweep_level != par["sweep_levels"][-1]:                # partial summary (if interrupted, table and figures exist)
            try:
                _sweep_summary(ctx, par)
            except Exception as ex:
                traceback.print_exc()
                print(f"  (could not build the sweep summary: {ex!r})", flush=True)
    print(f"\n== SWEEP finished in {(time.time() - t_ini) / 3600:.2f} h → {ctx['d']}", flush=True)
    return _sweep_summary(ctx, par)

def _sweep_quick_metric(out, par, cfg):
    """Median of the metric over the held-out LEDs outside the transition band of THIS point (log only)."""
    s, na = np.asarray(out["sin_theta"]), out["na"]
    m = np.asarray(out["held_out_led"], bool) & ~((s > par["transition_edge"] * na) & (s < cfg.transition_na * na))
    v = np.asarray(out[par["metric"]])[m]
    return float(np.median(v)) if v.size else np.nan

# ---------- summary: table, envelopes, sensitivity and report ----------
_SWEEP_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")   # one per field
_SWEEP_MARKERS = "osD^vP*X"

def _sweep_field_styles(names):
    """Fixed colour and marker of each field in B1 and B2: ({field: colour}, {field: marker})."""
    return ({n: _SWEEP_COLOURS[i % len(_SWEEP_COLOURS)] for i, n in enumerate(names)},
            {n: _SWEEP_MARKERS[i % len(_SWEEP_MARKERS)] for i, n in enumerate(names)})

def _sweep_case_order(row_list, par):
    """Sensitivity cases already computed: first in the configured order, then any others saved by earlier runs."""
    done_cases = {x["case"] for x in row_list if x["sweep_level"] == "sens"}
    configured = [c[0] for c in par["sensitivity"] if c[0] in done_cases]
    return configured + sorted(done_cases - set(configured))

def _sweep_profile(row_list, name):
    """Rows of the height profile (δNA = 0) of field `name`, sorted by height."""
    return sorted([x for x in row_list if x["region"] == name and x["sweep_level"] == "profile"], key=lambda x: x["h_mm"])

def _sweep_fields(d):
    """Fields with saved points in the sweep folder `d` (folders archived after a recalibration are left out)."""
    return sorted((n for n in (os.listdir(d) if os.path.isdir(d) else [])
                   if "_old_" not in n and os.path.isdir(os.path.join(d, n, "points"))), key=_natural_order)

def _sweep_points(d, name):
    """{id: point} saved for field `name` in the sweep folder `d`; an unreadable file is reported and skipped."""
    dp, pts = os.path.join(d, name, "points"), {}
    for f in sorted(os.listdir(dp)):
        if f.endswith(".json"):
            try:
                pts[f[:-5]] = _read_obj(dp, f[:-5])
            except Exception as ex:
                print(f"  (could not read {os.path.join(dp, f)}: {ex!r})", flush=True)
    return pts

def _sweep_read(ctx):
    """{field: {id: point}} with everything saved in the sweep folder: ALL fields that have points (not only those
    chosen in this run, so that a partial run does not drop the others from the table and the figures)."""
    saved = _sweep_fields(ctx["d"])
    order = [n for n in ctx["names"] if n in saved] + [n for n in saved if n not in ctx["names"]]
    pts = {n: _sweep_points(ctx["d"], n) for n in order}
    return {n: p for n, p in pts.items() if p}

def _sweep_fixed_set(pts, par, cfg):
    """Held-out LEDs that enter the metric of a field: outside the transition band (edge·NA < sinθ < transition_na·NA)
    in EVERY saved point of the field with the same LED list ('cal', profile, sensitivity and variants). Returns
    (LED indices, bright-field mask in 'cal')."""
    ref = pts.get("cal") or next(iter(pts.values()))
    led = np.asarray(ref["led"])
    ok = np.asarray(ref["held_out_led"], bool).copy()
    for p in pts.values():
        if not np.array_equal(np.asarray(p["led"]), led):
            continue
        s, na = np.asarray(p["sin_theta"]), p["na"]
        ok &= ~((s > par["transition_edge"] * na) & (s < cfg.transition_na * na))
    bf = np.asarray(ref["sin_theta"]) < ref["na"]
    return led[ok], bf[ok]

def _sweep_value(p, fixed_leds, par, sub=None):
    """Metric values of point p on the fixed LEDs (or on a boolean subset `sub` of them); the caller takes the median."""
    pos = {int(k): j for j, k in enumerate(np.asarray(p["led"]))}
    j = np.array([pos[int(k)] for k in fixed_leds if int(k) in pos], int)
    v = np.asarray(p[par["metric"]], float)[j]
    if sub is not None:
        v = v[np.asarray(sub, bool)[:len(v)]]
    return v

def _sweep_pairs(p, base, col):
    """Particle-by-particle ratio col(p)/col(base) (same particles): median and bootstrap 16-84 % quantiles
    (400 resamples, fixed seed 1, independent of Config.stat_seed; used for the B1/B2 bands)."""
    a, b = np.asarray(p["part"].get(col, []), float), np.asarray(base["part"].get(col, []), float)
    if a.size == 0 or a.size != b.size:
        return np.nan, np.nan, np.nan, 0
    with np.errstate(all="ignore"):
        r = a / b
    r = r[np.isfinite(r) & (r > 0)]
    if r.size < 3:
        return np.nan, np.nan, np.nan, int(r.size)
    rng = np.random.default_rng(1)
    bs = np.median(r[rng.integers(0, r.size, (400, r.size))], 1)
    return float(np.median(r)), float(np.percentile(bs, 16)), float(np.percentile(bs, 84)), int(r.size)

def _sweep_minimum(h, y):
    """Height of the minimum of y(h): parabola through the minimum and up to 2 neighbours on each side (vertex between the
    two neighbours). Returns (h_min, y_min, at_edge)."""
    o = np.argsort(h)
    h, y = np.asarray(h, float)[o], np.asarray(y, float)[o]
    ok = np.isfinite(y)
    h, y = h[ok], y[ok]
    if len(h) < 3:
        return (float(h[np.argmin(y)]) if len(h) else np.nan), (float(np.min(y)) if len(y) else np.nan), True
    i = int(np.argmin(y))
    if i == 0 or i == len(h) - 1:
        return float(h[i]), float(y[i]), True
    s = slice(max(0, i - 2), min(len(h), i + 3))
    a, b, c = np.polyfit(h[s], y[s], 2)
    if a <= 0:
        return float(h[i]), float(y[i]), False
    hv = float(-b / (2 * a))
    if not h[i - 1] < hv < h[i + 1]:                              # vertex outside the interval between the neighbours: grid minimum
        return float(h[i]), float(y[i]), False
    return hv, float(np.polyval([a, b, c], hv)), False

def _sweep_width(h, y, frac):
    """Range of h (interpolated) where y ≤ (1 + frac)·min y."""
    o = np.argsort(h)
    h, y = np.asarray(h, float)[o], np.asarray(y, float)[o]
    if len(h) < 2 or not np.isfinite(y).any():
        return np.nan, np.nan
    lim = (1 + frac) * np.nanmin(y)
    i = int(np.nanargmin(y))
    lo = h[0]
    for j in range(i, 0, -1):
        if y[j - 1] > lim:
            lo = h[j - 1] + (lim - y[j - 1]) * (h[j] - h[j - 1]) / (y[j] - y[j - 1])
            break
    hi = h[-1]
    for j in range(i, len(h) - 1):
        if y[j + 1] > lim:
            hi = h[j] + (lim - y[j]) * (h[j + 1] - h[j]) / (y[j + 1] - y[j])
            break
    return float(lo), float(hi)

def _sweep_envelope(pts, leds, par, idx_boot=None):
    """Profile curves of a field: {δNA: (h, metric)} and the envelope (h, min over δNA). `idx_boot`: resampling of the
    fixed LEDs (positions) for the bootstrap."""
    curves = {}
    for p in pts.values():
        if p["type_name"] != "profile":
            continue
        v = _sweep_value(p, leds, par)
        if idx_boot is not None:
            v = v[idx_boot]
        if v.size:
            curves.setdefault(round(float(p["dna"]), 6), []).append((p["h_mm"], float(np.median(v))))
    curves = {k: tuple(np.array(x) for x in zip(*sorted(v))) for k, v in curves.items()}
    hs = sorted({round(h, 4) for h_, _ in curves.values() for h in h_})
    env = []
    for h in hs:
        vals = [y[np.isclose(hh, h, atol=1e-3)] for hh, y in curves.values()]
        vals = np.concatenate([v for v in vals if v.size]) if vals else np.zeros(0)
        env.append(np.min(vals) if vals.size else np.nan)
    return curves, (np.array(hs), np.array(env))

def _sweep_summary(ctx, par):
    """Table (sweep.csv), figures B1-B2 and report (sweep_report.txt) with all the saved points."""
    cfg = ctx["cfg"]
    all_points = _sweep_read(ctx)
    if not all_points:
        print("  sweep: no saved points yet", flush=True)
        return {}
    row_list, regions = [], {}
    for n, pts in all_points.items():
        leds, bf = _sweep_fixed_set(pts, par, cfg)
        base = pts.get("cal")
        v_cal = float(np.median(_sweep_value(base, leds, par))) if base is not None and leds.size else np.nan
        for pid, p in sorted(pts.items(), key=lambda kv: (kv[1]["sweep_level"], kv[1]["dna"], kv[1]["dh"])):
            v = _sweep_value(p, leds, par)
            used_mask = np.asarray(p["used_flag"], bool)
            f = dict(region=n, id=pid, sweep_level=p["sweep_level"], case=p["case"], dh_mm=p["dh"], dna=p["dna"], h_mm=p["h_mm"], na=p["na"],
                     rot_deg=p["rot_deg"], tx_mm=p["tx_mm"], ty_mm=p["ty_mm"], na_synth=p["na_synth"],
                     e18_rms_na=p["e18"].get("rms_na", np.nan) if p["e18"] else np.nan,
                     e18_z_fixed=p["e18"].get("z_fixed", "") if p["e18"] else "",
                     n_fixed_held_out=int(v.size), chi2_ret=float(np.median(v)) if v.size else np.nan,
                     chi2_ret_rel=float(np.median(v)) / v_cal if v.size and np.isfinite(v_cal) else np.nan,
                     chi2_ret_bf=float(np.median(v[bf[:v.size]])) if v.size and bf[:v.size].any() else np.nan,
                     chi2_ret_df=float(np.median(v[~bf[:v.size]])) if v.size and (~bf[:v.size]).any() else np.nan,
                     chi2_used=float(np.median(np.asarray(p[par["metric"]], float)[used_mask])) if used_mask.any() else np.nan,
                     n_transition=p["n_transition"], t_min=p["t_total_s"] / 60)
            for col, nom in (("R_um", "R"), ("dn", "dn"), ("opd_um", "opd"), ("am", "am")):
                x = np.asarray(p["part"].get(col, []), float) if p["part"] else np.zeros(0)
                f[f"{nom}_median"] = float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan
                med, lo, hi, nn = _sweep_pairs(p, base, col) if base is not None and p["part"] else (np.nan, np.nan, np.nan, 0)
                f[f"{nom}_rel"], f[f"{nom}_rel_lo"], f[f"{nom}_rel_hi"] = med, lo, hi
            f["inverted"] = bool(f["opd_median"] < 0)               # phase sign flipped: not comparable, kept out of every ratio
            if f["inverted"]:
                f.update({k: np.nan for k in f if k.startswith(("R_rel", "dn_rel", "opd_rel", "am_rel", "chi2_ret_rel"))})
            f["n_part"] = int(np.isfinite(np.asarray(p["part"].get("opd_um", []), float)).sum()) if p["part"] else 0
            row_list.append(f)
        # envelope, minimum and bootstrap over the held-out LEDs
        curves, (he, ye) = _sweep_envelope(pts, leds, par)
        hmin, ymin, border = _sweep_minimum(he, ye) if he.size else (np.nan, np.nan, True)
        boot = []
        if he.size >= 3 and leds.size >= 3:
            rng = np.random.default_rng(cfg.stat_seed)
            for _ in range(int(par["bootstrap"])):
                ib = rng.integers(0, leds.size, leds.size)
                _, (hb, yb) = _sweep_envelope(pts, leds, par, ib)
                boot.append(_sweep_minimum(hb, yb)[0])
        boot = np.array(boot, float)
        h0 = float(pts["cal"]["h_mm"]) if "cal" in pts else np.nan
        regions[n] = dict(curves=curves, env=(he, ye), h_min=hmin, y_min=ymin, border=border, h_cal=h0,
                           boot=boot, u_boot=float(np.std(boot)) if boot.size > 5 else np.nan,
                           ic=(float(np.percentile(boot, 16)), float(np.percentile(boot, 84))) if boot.size > 5 else (np.nan, np.nan),
                           width=_sweep_width(he, ye, par["rel_width"]) if he.size else (np.nan, np.nan), n_leds=int(leds.size),
                           n_bf=int(bf.sum()), v_cal=v_cal)
    # table
    os.makedirs(ctx["d"], exist_ok=True)
    csv_path = os.path.join(ctx["d"], "sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row_list[0]))
        w.writeheader()
        for f in row_list:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in f.items()})
    text_report = _sweep_text(regions, row_list, par, cfg)
    Path(ctx["d"], "sweep_report.txt").write_text(text_report, encoding="utf-8")
    cg = replace(cfg, tag="sweep")
    apply_style(cg)
    figs = os.path.join(ctx["d"], "figs")
    for name_f, fn in (("B1", _sweep_fig_envelopes), ("B2", _sweep_fig_sensitivity)):
        try:
            fn(regions, row_list, par, cg, figs)
        except Exception as ex:
            traceback.print_exc()
            print(f"  (could not make {name_f}: {ex!r})", flush=True)
    print(text_report, flush=True)
    print(f"  sweep: table {csv_path}; figures in {figs}", flush=True)
    return dict(regions=regions, row_list=row_list, text_report=text_report, dir=ctx["d"])

def _sweep_text(regions, row_list, par, cfg):
    """Text report of the sweep."""
    L = ["HEIGHT SWEEP AND SENSITIVITY", "=" * 60,
         f"Metric: median of {par['metric']} over the HELD-OUT LEDs (χ²_ho) outside the transition band in every point.",
         "Profile: h fixed, E18 refits (tx, ty, rotation, NA). Envelope: for each h, the lowest of the curves with NA shifted by δNA.",
         "u(h) of each field: bootstrap of the held-out LEDs (16-84 %). Between fields: mean ± std. dev. (and error of the mean).", ""]
    hs = []
    for n, r in regions.items():
        if r["env"][0].size < 3:
            L.append(f"{n}: h_cal (shared E18) = {r['h_cal']:.2f} mm; height profile not computed yet ({r['env'][0].size} heights); "
                     f"χ²_ho(cal) = {r['v_cal']:.3f} with {r['n_leds']} held out ({r['n_bf']} in bright field)")
            continue
        L.append(f"{n}: h_cal (shared E18) = {r['h_cal']:.2f} mm; height preferred by the data = {r['h_min']:.2f} mm "
                 f"[16-84 %: {r['ic'][0]:.2f}-{r['ic'][1]:.2f}]" + ("  ⚠ minimum at the EDGE of the range: widen rel_heights_mm" if r["border"] else "")
                 + f"; envelope ≤ {100 * par['rel_width']:.0f} % above the minimum over {r['width'][0]:.2f}-{r['width'][1]:.2f} mm; "
                 f"{r['n_leds']} held out in the metric ({r['n_bf']} in bright field); χ²_ho(cal) = {r['v_cal']:.3f}")
        fe = sorted([x for x in row_list if x["region"] == n and x["sweep_level"] == "profile" and np.isfinite(x["e18_rms_na"])], key=lambda x: x["h_mm"])
        if len(fe) >= 3:
            he18, _, b18 = _sweep_minimum(np.array([x["h_mm"] for x in fe]), np.array([x["e18_rms_na"] for x in fe]))
            L.append(f"    bright-field circles only (E18, fixed h): residual minimum at h = {he18:.2f} mm" + (" (at the edge)" if b18 else ""))
        if np.isfinite(r["h_min"]) and not r["border"]:
            hs.append(r["h_min"])
    if len(hs) >= 2:
        hs = np.array(hs)
        L.append(f"\nBetween fields ({len(hs)}): h = {hs.mean():.2f} ± {hs.std(ddof=1):.2f} mm (std. dev.), ± {hs.std(ddof=1) / np.sqrt(len(hs)):.2f} mm "
                 f"(error of the mean); by hand: {cfg.h_led_mm:.1f} ± {par['u_h_manual_mm']:.1f} mm")
    # R and OPD versus h in the profile (δNA = 0): power-law exponent
    L.append("\nHow the particle measurements change with the assumed height (profile δNA = 0, particle-by-particle ratios):")
    for n, r in regions.items():
        fs = [f for f in row_list if f["region"] == n and f["sweep_level"] == "profile" and np.isfinite(f.get("opd_rel", np.nan))]
        if len(fs) < 3:
            continue
        h = np.array([f["h_mm"] for f in fs])
        role_files = []
        for nom, et in (("R", "R̂ (fit)"), ("am", "a_m (fit-free)"), ("opd", "OPD (fit-free)"), ("dn", "Δn̂")):
            y = np.array([f[f"{nom}_rel"] for f in fs])
            ok = np.isfinite(y) & (y > 0)
            if ok.sum() >= 3:
                p = np.polyfit(np.log(h[ok] / r["h_cal"]), np.log(y[ok]), 1)[0]
                role_files.append(f"{et} ∝ h^{p:+.2f}")
        L.append(f"  {n}: " + ", ".join(role_files))
    var = sorted({f["case"].split(":")[0] for f in row_list if f["sweep_level"] == "profile_var"})
    if var:
        L.append("\nScatter between neighbouring reconstructions: normal profile vs variants (same heights; excluding those with the"
                 " phase sign flipped, OPD < 0). Std. dev. between points [%] and mean [%] relative to 'cal':")
        for n in regions:
            for v in var:
                fv = [f for f in row_list if f["region"] == n and f["sweep_level"] == "profile_var" and f["case"].startswith(v + ":")]
                if not fv:
                    continue
                dhs = {round(f["dh_mm"], 3) for f in fv}
                fn = [f for f in row_list if f["region"] == n and f["sweep_level"] == "profile" and round(f["dh_mm"], 3) in dhs]
                for et, group in (("normal", fn), (v, fv)):
                    ok = [f for f in group if not (np.isfinite(f["opd_median"]) and f["opd_median"] < 0)]
                    nflip = len(group) - len(ok)
                    def s_(k):
                        x = np.array([f[k] for f in ok], float)
                        x = x[np.isfinite(x)]
                        return (f"{100 * np.std(x, ddof=1):5.1f} / {100 * (np.mean(x) - 1):+5.1f}" if x.size >= 2 else "   -  ")
                    L.append(f"  {n} {et:<22s} n = {len(ok):2d} (+{nflip} flipped)   χ²_ho {s_('chi2_ret_rel')}   "
                             f"R̂ {s_('R_rel')}   a_m {s_('am_rel')}   OPD {s_('opd_rel')}")
    L.append("\nSensitivity (one parameter at a time, no refit; change relative to 'cal', median of pairs):")
    case_list = _sweep_case_order(row_list, par)
    for c in case_list:
        fs = [f for f in row_list if f["case"] == c]
        q = lambda k: np.nanmedian([f[k] for f in fs]) if fs else np.nan
        L.append(f"  {c:<42s} Δχ²_ho = {100 * (q('chi2_ret_rel') - 1):+6.1f} %   ΔR̂ = {100 * (q('R_rel') - 1):+6.2f} %   "
                 f"Δa_m = {100 * (q('am_rel') - 1):+6.2f} %   ΔOPD = {100 * (q('opd_rel') - 1):+6.2f} %   ({len(fs)} fields)")
    return "\n".join(L)

def _sweep_fig_envelopes(regions, row_list, par, cfg, d):
    """B1: (a) χ²_ho/χ²_ho(cal) vs h: δNA curves (thin), profile δNA = 0 and envelope; (b) preferred height per field;
    (c) R̂, a_m and OPD (pair ratios) vs h; (d) NA, (e) E18 circle residual and (f) lateral shift with h fixed."""
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    a, b, c, dd, e, f = ax.ravel()
    names = list(regions)
    col, mk = _sweep_field_styles(names)
    for n, r in regions.items():
        norm = r["v_cal"] if np.isfinite(r["v_cal"]) else np.nanmin(r["env"][1])
        for dna, (h, y) in sorted(r["curves"].items()):
            if dna != 0:
                a.plot(h, y / norm, "-", color=col[n], lw=0.6, alpha=0.35)
        if 0.0 in r["curves"]:
            h, y = r["curves"][0.0]
            a.plot(h, y / norm, "-", marker=mk[n], color=col[n], lw=1.0, ms=4, mfc="white", label=f"{n}: profile (δNA = 0)")
        he, ye = r["env"]
        if len(r["curves"]) > 1:
            a.plot(he, ye / norm, "-", color=col[n], lw=2.2, label=f"{n}: envelope in NA")
        if np.isfinite(r["h_min"]):
            a.plot([r["h_min"]], [r["y_min"] / norm], marker="v", color=col[n], ms=9, mec="white", ls="")
    a.axhline(1, color="#888", lw=0.6, ls=":")
    a.set(xlabel="assumed height h [mm]", ylabel="held-out χ²_red / value at the calibrated geometry",
          title="(a) held-out χ² versus assumed height")
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=7, loc="upper center")
    # (b) preferred height
    hs = []
    for i, (n, r) in enumerate(regions.items()):
        if not np.isfinite(r["h_min"]):
            continue
        lo, hi = r["ic"]
        err = [[max(r["h_min"] - lo, 0)], [max(hi - r["h_min"], 0)]] if np.isfinite(lo) else None
        b.errorbar([r["h_min"]], [i], xerr=err, marker=mk[n], color=col[n], ls="", ms=7, capsize=3,
                   mfc="white" if r["border"] else col[n], label=n + (" (minimum at the edge)" if r["border"] else ""))
        b.plot([r["h_cal"]], [i], marker="|", color="#444", ms=12)
        if not r["border"]:
            hs.append(r["h_min"])
    if len(hs) >= 2:
        m, s = np.mean(hs), np.std(hs, ddof=1)
        b.axvspan(m - s, m + s, color=cfg.fig_colours[0], alpha=0.12, lw=0, label=f"mean ± std. dev.: {m:.2f} ± {s:.2f} mm")
        b.axvline(m, color=cfg.fig_colours[0], lw=1)
    b.axvspan(cfg.h_led_mm - par["u_h_manual_mm"], cfg.h_led_mm + par["u_h_manual_mm"], color="#999", alpha=0.12, lw=0,
              label=f"by hand: {cfg.h_led_mm:.1f} ± {par['u_h_manual_mm']:.1f} mm")
    b.set_yticks(range(len(regions)), list(regions))
    b.set(xlabel="height preferred by the data [mm]", title="(b) envelope minimum (| = h of the E18 calibration)")
    if b.get_legend_handles_labels()[0]:
        b.legend(fontsize=7, loc="best")
    # (c) particles vs h (profile δNA = 0)
    for n in names:
        fs = _sweep_profile(row_list, n)
        if not fs:
            continue
        h = np.array([x["h_mm"] for x in fs])
        for nom, line, et in (("R", "-", "R̂"), ("am", "--", "a_m"), ("opd", ":", "OPD")):
            y = np.array([x[f"{nom}_rel"] for x in fs], float)
            if np.isfinite(y).sum() >= 2:
                c.plot(h, y, line, marker=mk[n], color=col[n], ms=4, mfc="white" if nom != "R" else col[n], lw=1,
                       label=f"{n}: {et}")
    c.axhline(1, color="#888", lw=0.6, ls=":")
    c.set(xlabel="assumed height h [mm]", ylabel="value / value at the calibrated geometry (median of pairs)",
          title="(c) R̂ (—), a_m (--) and OPD (···) of the same particles")
    if c.get_legend_handles_labels()[0]:
        c.legend(fontsize=6.5, ncol=2, loc="best")
    # (d)-(f) parameters that E18 refits with h fixed
    for n in names:
        fs = _sweep_profile(row_list, n)
        if not fs:
            continue
        h = np.array([x["h_mm"] for x in fs])
        dd.plot(h, [x["na"] for x in fs], "-", marker=mk[n], color=col[n], ms=4, label=f"{n}: E18 NA")
        e.plot(h, [1e3 * x["e18_rms_na"] for x in fs], "-", marker=mk[n], color=col[n], ms=4, label=n)
        f.plot(h, [x["tx_mm"] for x in fs], "-", marker=mk[n], color=col[n], ms=4, label=f"{n}: x")
        f.plot(h, [x["ty_mm"] for x in fs], "--", marker=mk[n], color=col[n], ms=4, mfc="white", label=f"{n}: y")
        # NA of the envelope: for each h, that of the lowest curve
        r = regions[n]
        if len(r["curves"]) > 1:
            best = []
            for hh in r["env"][0]:
                cand = [(float(y[np.isclose(hc, hh, atol=1e-3)][0]), dna) for dna, (hc, y) in r["curves"].items()
                        if np.isclose(hc, hh, atol=1e-3).any()]
                pe = [x for x in fs if np.isclose(x["h_mm"], hh, atol=1e-3)]
                if cand and pe:
                    best.append((hh, pe[0]["na"] + min(cand)[1]))
            if best:
                dd.plot(*zip(*best), ":", marker=mk[n], color=col[n], mfc="white", ms=5, label=f"{n}: envelope NA")
    dd.set(xlabel="assumed height h [mm]", ylabel="objective NA", title="(d) NA with h fixed")
    e.set(xlabel="assumed height h [mm]", ylabel="rms of the circle centres [10⁻³ NA]",
          title="(e) E18 residual (bright-field circles) with h fixed")
    f.set(xlabel="assumed height h [mm]", ylabel="lateral shift [mm]", title="(f) shift with h fixed (— x, -- y)")
    for x in (dd, e, f):
        if x.get_legend_handles_labels()[0]:
            x.legend(fontsize=6.5, loc="best")
    _save_fig(fig, d, "B1_envelopes", cfg)

def _sweep_fig_sensitivity(regions, row_list, par, cfg, d):
    """B2: change of χ²_ho, of R̂ (and a_m) and of the OPD relative to 'cal' for each perturbation (one parameter at a
    time); also h ± 2 mm WITH the E18 refit (from the profile), for comparison."""
    case_list = _sweep_case_order(row_list, par)
    extra = []
    for dh in (-2.0, 2.0):
        nom = f"h {dh:+.0f} mm (with E18 refit)".replace("-", "−")
        if any(x["sweep_level"] == "profile" and np.isclose(x["dh_mm"], dh) for x in row_list):
            extra.append((nom, dh))
    case_labels = case_list + [e_[0] for e_ in extra]
    if not case_labels:
        return
    def rows_of(et):
        for nom, dh in extra:
            if et == nom:
                return [x for x in row_list if x["sweep_level"] == "profile" and np.isclose(x["dh_mm"], dh)]
        return [x for x in row_list if x["case"] == et]
    names = list(regions)
    col, mk = _sweep_field_styles(names)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 0.42 * len(case_labels) + 1.8), sharey=True, constrained_layout=True)
    y = np.arange(len(case_labels))[::-1]
    for k, (cache_key, title_txt) in enumerate((("chi2_ret_rel", "Δχ²_red of the held-out LEDs [%]"), ("R_rel", "ΔR̂ (fit) [%]  ○ = Δa_m (fit-free)"),
                                          ("opd_rel", "ΔOPD (fit-free) [%]"))):
        a = ax[k]
        for i, et in enumerate(case_labels):
            fs = rows_of(et)
            vals = []
            for j, n in enumerate(names):
                fx = [x for x in fs if x["region"] == n]
                if not fx:
                    continue
                v = 100 * (fx[0][cache_key] - 1)
                if np.isfinite(v):
                    off = (j - (len(names) - 1) / 2) * 0.12
                    a.plot(v, y[i] + off, marker=mk[n], color=col[n], ls="", ms=5)
                    vals.append(v)
                    if cache_key == "R_rel" and np.isfinite(fx[0].get("am_rel", np.nan)):
                        a.plot(100 * (fx[0]["am_rel"] - 1), y[i] + off, marker="o", color=col[n], mfc="white", ls="", ms=4)
                    lo, hi = fx[0].get(cache_key.replace("_rel", "_rel_lo"), np.nan), fx[0].get(cache_key.replace("_rel", "_rel_hi"), np.nan)
                    if cache_key != "chi2_ret_rel" and np.isfinite(lo):
                        a.plot([100 * (lo - 1), 100 * (hi - 1)], [y[i] + off] * 2, "-", color=col[n], lw=1)
            if vals:
                a.plot([np.median(vals)] * 2, [y[i] - 0.35, y[i] + 0.35], "-", color="#222", lw=1.5)
        a.axvline(0, color="#888", lw=0.7)
        a.set(xlabel=title_txt)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(y, case_labels)
    h_, l_ = [], []
    for n in names:
        h_.append(Line2D([], [], marker=mk[n], color=col[n], ls="", ms=5))
        l_.append(n)
    h_.append(Line2D([], [], color="#222", lw=1.5))
    l_.append("median across fields")
    ax[2].legend(h_, l_, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Sensitivity: one parameter at a time relative to the shared calibration (bars: 16-84 % pair bootstrap)",
                 fontsize=cfg.fig_font_pt + 1)
    _save_fig(fig, d, "B2_sensitivity", cfg)

# %% [markdown]
# ## 12d. Paper figure: raw spectrum of bright-field images — mode 'fig1b'
# The spectrum of ONE raw bright-field image shows two circles of radius NA centred at ±k of the LED (Eckert 2018): the
# geometry calibration is built on this. Plots the axial LED and the most oblique bright-field LED of a field, with the
# circles predicted by the CALIBRATED geometry (white) and the centre from the NOMINAL geometry (×). Written to
# <RES>/figs_paper/.

# %%
def fig1b_raw_spectrum(cfg, region=None, zoom_na=None):
    """Figure 1(b): log|FFT| of raw bright-field images (axial and most oblique) with the pupil circles (radius NA)
    at ±k from the calibrated geometry and the centre from the nominal one. Uses the saved shared calibration (recomputes
    nothing)."""
    cfg, sets, _, cal = _field_setup(cfg)
    sets, base, name = dict(sets), cfg.results_dir, region or cal
    cache_cal = os.path.join(base, "1_calibration", "cache")
    sen, _ = _read_stage(cache_cal, "sensor")
    geo, _ = _read_stage(cache_cal, "geometry")
    cr = replace(cfg, data_path=sets[name])
    stack = _load_stack(cr, sen)
    H, W = stack.I.shape[1:]
    n = min(H, W)
    r0, c0 = (H - n) // 2, (W - n) // 2
    _, s = _k_frames(cr, geo, stack.row, stack.col)
    bf = np.flatnonzero(s < geo.na)
    js = [int(bf[np.argmin(s[bf])]), int(bf[np.argmax(s[bf])])]
    kx, ky = _k_object(cr, geo, stack.row, stack.col, False)
    nom = replace(geo, t_m=(0.0, 0.0, -cfg.h_led_mm * 1e-3), rz_rad=np.pi if geo.mirror else 0.0)
    kxn, kyn = _k_object(cr, nom, stack.row, stack.col, False)
    f = np.fft.fftshift(np.fft.fftfreq(n, stack.dx_um)) * cfg.lambda_um          # axis in NA units (λ·f)
    z = zoom_na or min(3.2 * geo.na, f[-1])
    apply_style(replace(cfg, tag=""))
    fig, ax = plt.subplots(1, len(js), figsize=(cfg.fig_width_in, 3.0))
    w2 = np.outer(np.hanning(n), np.hanning(n))
    L = []
    for j in js:                                                  # log|FFT| of each raw image (Hann window)
        I = stack.I[j, r0:r0 + n, c0:c0 + n].astype(float)
        F = np.abs(np.fft.fftshift(np.fft.fft2((I - I.mean()) * w2)))
        L.append(np.log10(F + F.max() * 1e-6))
    zone = np.abs(f) <= z
    vmin, vmax = np.percentile(np.concatenate([l[np.ix_(zone, zone)].ravel() for l in L]), [5, 99.7])  # same scale
    for a, j, l in zip(np.atleast_1d(ax), js, L):
        im = a.imshow(l, extent=[f[0], f[-1], f[-1], f[0]], cmap="cividis", vmin=vmin, vmax=vmax)
        for sg in (1, -1):
            cx, cy = sg * kx[j] * cfg.lambda_um, sg * ky[j] * cfg.lambda_um
            a.add_patch(plt.Circle((cx, cy), geo.na, fill=False, ec="w", lw=1.0))
            a.plot(cx, cy, "+", color="w", ms=6, mew=1.0)
            a.plot(sg * kxn[j] * cfg.lambda_um, sg * kyn[j] * cfg.lambda_um, "x", color="#eb6834", ms=5, mew=1.0)
        a.set(xlim=(-z, z), ylim=(z, -z), xlabel="NA$_x$ = λ f$_x$", ylabel="NA$_y$ = λ f$_y$",
              title=f"LED ({stack.row[j]}, {stack.col[j]}), sinθ = {s[j]:.3f}")
        a.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("log$_{10}$|FFT|")
    ax[0].legend(handles=[Line2D([], [], color="w", lw=1.0, marker="+", label="calibrated: circle of radius NA at ±k"),
                          Line2D([], [], color="#eb6834", ls="", marker="x", label="nominal centre")],
                 loc="lower left", fontsize=cfg.fig_font_pt - 2, facecolor="#333333", labelcolor="w", framealpha=0.8)
    d = os.path.join(base, "figs_paper")
    os.makedirs(d, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, f"fig1b_raw_spectrum.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"fig1b: field {name}, LEDs {[(int(stack.row[j]), int(stack.col[j])) for j in js]} → {d}", flush=True)
    return os.path.join(d, "fig1b_raw_spectrum.pdf")

# %% [markdown]
# ## 13. Independent simulator (the "truth" of the synthetic gate)

# **What it does.** `sim_generate` writes, in format L or P, a complete data set of a simulated sample with known truth:
# - *Object:* PA-12 spheres in DMSO (R ~ N(2.5, 0.3) µm, configurable Δn, optionally out of focus), extended dust and a
#   slow phase background. Thin object: t = A·e^{iφ}, with φ = k0·Δn·2√(R² − ρ²) (projection).

# - *Illumination:* EXACT spherical wave per pixel from each LED (not the plane wave of fpm-rs), finite-size LED (2×2
#   incoherent sub-sources), brightness ∝ cos^p θ with random scatter, stray light.

# - *Optics:* circular pupil with optional aberrations and integration over the pixel (sinc MTF);
#   I = |F⁻¹[P·F{E_j}]|² averaged over the sub-sources j (Goodman ch. 3-6; T14 Eq. 2).

# - *Camera* (EMVA): Poisson in electrons, gain K, read noise, offset with fixed pattern, dark current with hot
#   pixels and Mono12 saturation.

# - *Options:* missing LEDs, two exposure times per LED, several frames per LED.

# - Saves the truth in `truth.json` (spheres, LEDs, parameters) and `truth.npz` (HR object).

# Units: µm in the object, mm for the LEDs, 1/µm for frequencies; relative intensity (axial bright field = 1).

# **Independence.** It calls NOTHING from §2-§12 or from fpm-rs (only numpy/scipy and TIFF writing) and has its own `SimCfg`.
# Assumptions it shares with the reconstructor, which the gate therefore cannot detect: thin object (no Mie), hard
# circular pupil, brightness exactly cos^p, telecentric system, no LED nonlinearity or flicker; in addition, its
# dark-field stray light is weaker than the real one.
# `SIM_A2` = perturbed geometry (h 101.5 mm, shift ±1 mm, rotation 2°, NA 0.072, p 3.5, HR grid ×5) to test the
# self-calibration.

# %%
@dataclass
class SimCfg:
    """Parameters of the independent simulator (§13). Shares nothing with `Config`."""
    # --- geometry ---
    n_lr: int = 400; lam_um: float = 0.63; na: float = 0.07; h_mm: float = 98.0; pitch_mm: float = 6.0
    pix_cam_um: float = 3.2; M: float = 2.5; s_hr: int = 3            # dx_lr = pix_cam/M = 1.28 µm; dx_hr = dx_lr/s_hr
    tx_mm: float = 0.0; ty_mm: float = 0.0; rz_deg: float = 0.0     # grid pose: rotation rz about the optical axis and shift
    row_list: tuple = (10, 24); cols: tuple = (8, 22); on_axis: tuple = (17, 15)     # inclusive ranges of the LED grid
    led_size_mm: float = 0.5; led_sub: int = 2                          # finite LED: led_sub^2 incoherent sub-sources
    p_cos: float = 4.0; cv_brightness: float = 0.02                        # cos^p(theta) fall-off; random brightness CV per LED
    margin_px: int = 64; taper_px: int = 48                            # LR margin (avoids FFT edges; the pupil-edge LED needs >~55 px of coherence) and cos^2 taper
    defocus_um: float = 0.0; astig_waves: float = 0.0                   # pupil aberrations (optional)
    # --- object ---
    n_part: float = 1.50; n_medium: float = 1.478; dn: float = None     # PA-12 in DMSO; dn=None -> n_part-n_medium
    R_mean_um: float = 2.5; R_sd_um: float = 0.3; n_spheres: int = None  # None -> 40 per (200 px)^2
    n_extended_dust: int = 2; abs_ext_um: float = 0.02                    # large irregular dust; absorption (amplitude) per µm of thickness
    dz_sd_um: float = 0.0                                              # height of each sphere relative to the focal plane ~ N(0, dz_sd) [µm]
                                                                       # (thick suspension: not all spheres in focus); 0 = all in focus
    background_rms_rad: float = 0.1; background_corr_um: float = 40.0            # slow background phase
    # --- camera ---
    flux_e_ms: float = 410.0; stray_rel: float = 5e-5
    # 410 e-/ms -> bright field ~1800 DN at 17 ms (legacy reference set); relative stray light (its DF ~10 DN at 1025 ms)
    K: float = 0.26; s0_dn2: float = 4.35; offset_dn: float = 189.0
    G_dark_dn_s: float = 1.5; fpn_off_dn: float = 0.7; frac_cal: float = 0.0027; G_cal_dn_s: float = 30.0; sat: int = 4095
    t_ring_ms: tuple = (17, 112, 318, 1025); r_ring_steps: tuple = (1.5, 3.2, 5.0)  # time by distance to the axis [steps]
    rings_2t: tuple = (); factor_2t: float = 4.0                     # rings with a second time t*factor (HDR test)
    # --- export ---
    color: str = "r"; n_frames: int = 1; missing_sample: float = 0.0; missing_ref: float = 0.0
    crop_name: str = "recortada_400"; seed: int = 7
    @property
    def dx_lr(self): return self.pix_cam_um / self.M          # pixel in the sample plane [µm]
    @property
    def dn_eff(self): return self.n_part - self.n_medium if self.dn is None else self.dn   # effective Δn of the spheres

def sim_leds(c):
    """List (row, col) of the full grid, row-major order."""
    return [(f, k) for f in range(c.row_list[0], c.row_list[1] + 1) for k in range(c.cols[0], c.cols[1] + 1)]

def sim_pos_led_um(c, led):
    """(x, y) position of the LED in µm relative to the optical axis; x <-> columns, y <-> rows. Nominal grid centred on
    c.on_axis, rotated by rz about the axis and shifted by (tx, ty): r = R(rz)·r_nom + t."""
    x, y = (led[1] - c.on_axis[1]) * c.pitch_mm, (led[0] - c.on_axis[0]) * c.pitch_mm; a = np.radians(c.rz_deg)
    return (np.cos(a) * x - np.sin(a) * y + c.tx_mm) * 1e3, (np.sin(a) * x + np.cos(a) * y + c.ty_mm) * 1e3

def sim_sin_theta(c, led):
    """sin θ of LED `led` in the simulator (grid position, height h)."""
    x, y = sim_pos_led_um(c, led); return np.hypot(x, y) / np.sqrt(x * x + y * y + (c.h_mm * 1e3) ** 2)

def sim_t_ring(c, led):
    """Exposure time [ms] per ring by distance to the axis in LED steps (as in the legacy reference set: 17/112/318/1025)."""
    d = np.hypot(led[0] - c.on_axis[0], led[1] - c.on_axis[1])
    return c.t_ring_ms[int(np.searchsorted(c.r_ring_steps, d))]

# ----------------------------------------------------------------------------------------------- object
def sim_no_overlap(pts, r, p, rp, sep):
    """True if a new sphere (centre p, radius rp) does not overlap those already placed (pts: x, y, R) with gap sep."""
    return len(pts) == 0 or np.all(np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) > pts[:, 2] + rp + sep)

def sim_build_object(c, rng, nb):
    """Thin HR object (Nb x Nb, Nb=s*nb) with non-overlapping PA-12 spheres, extended dust and background phase.
    Coordinates: HR pixel Nb/2 = origin. Returns complex t, particle-only phase, label map and truth (dict)."""
    # HR factor, HR pixel [µm], HR side, half side of the field [µm]
    s, dxh = c.s_hr, c.dx_lr / c.s_hr; Nb = s * nb; L = Nb * dxh / 2.0
    k0 = 2 * np.pi / c.lam_um; ax = (np.arange(Nb) - Nb / 2) * dxh  # wavenumber and HR coordinates [µm] (origin at the centre)
    # phase, amplitude and labels of the object
    phi = np.zeros((Nb, Nb), np.float32); amp = np.ones((Nb, Nb), np.float32); etq = np.zeros((Nb, Nb), np.int16)
    disp = np.zeros((Nb, Nb), complex); rng_dz = np.random.default_rng(c.seed + 99)   # scattered field of defocused spheres
    pts = np.zeros((0, 3)); ext, esf = [], []
    def patch(x0, y0, rr):                                          # window of HR indices around (x0,y0), radius rr
        """Window of HR indices around (x0, y0) with radius rr [µm]."""
        i0, i1 = [int(np.clip(round(v / dxh + Nb / 2), 0, Nb)) for v in (y0 - rr, y0 + rr)]  # window rows
        j0, j1 = [int(np.clip(round(v / dxh + Nb / 2), 0, Nb)) for v in (x0 - rr, x0 + rr)]  # window columns
        return slice(i0, i1), slice(j0, j1)                       # window as slices
    for q in range(c.n_extended_dust):                                  # irregular dust: ellipsoid with perturbed radius
        for _ in range(500):                                      # up to 500 placement attempts
            R0 = rng.uniform(7, 12); p = rng.uniform(-L + 1.5 * R0, L - 1.5 * R0, 2)  # random size and position
            if sim_no_overlap(pts, 0, p, 1.5 * R0, 1.0): break     # no overlap: accepted
        # semi-axes and orientation of the ellipsoid
        a, b, cz, ang = R0 * rng.uniform(.8, 1.3), R0 * rng.uniform(.6, 1.0), R0 * rng.uniform(.6, 1.0), rng.uniform(0, np.pi)
        am, fm = rng.uniform(0, .08, 4), rng.uniform(0, 2 * np.pi, 4)  # amplitudes and phases of the edge perturbation
        # window and coordinates relative to the centre
        sy, sx = patch(p[0], p[1], 1.6 * max(a, b)); yy, xx = np.meshgrid(ax[sy] - p[1], ax[sx] - p[0], indexing="ij")
        u = xx * np.cos(ang) + yy * np.sin(ang); v = -xx * np.sin(ang) + yy * np.cos(ang)  # rotated coordinates
        # angle and perturbed radius (irregular edges)
        th = np.arctan2(v / b, u / a); pert = 1 + sum(am[m] * np.cos((m + 2) * th + fm[m]) for m in range(4))
        T = 2 * cz * np.sqrt(np.clip(1 - ((u / a) ** 2 + (v / b) ** 2) / pert ** 2, 0, None))  # thickness of the perturbed ellipsoid
        phi[sy, sx] += k0 * c.dn_eff * T; amp[sy, sx] *= np.exp(-c.abs_ext_um * T)  # phase k0·Δn·thickness and absorption
        etq[sy, sx] = np.where(T > 0, 1000 + q, etq[sy, sx])      # label 1000 + q
        # record the extended object and its truth
        pts = np.vstack([pts, [p[0], p[1], 1.5 * R0]]); ext.append(dict(x_um=p[0], y_um=p[1], a_um=a, b_um=b, c_um=cz, phi_max_rad=float(k0 * c.dn_eff * T.max())))
    # number of spheres (40 per 200×200 px)
    ne = c.n_spheres if c.n_spheres is not None else int(round(40 * (c.n_lr / 200) ** 2))
    for q in range(ne):                                              # spheres R~N(R_mean, R_sd), non-overlapping (gap 0.5 µm)
        R = max(rng.normal(c.R_mean_um, c.R_sd_um), 1.0)
        for _ in range(500):
            p = rng.uniform(-L + R, L - R, 2)                     # random position
            if sim_no_overlap(pts, 0, p, R, 0.5): break            # no overlap: accepted
        else: continue                                            # did not fit in 500 attempts: discarded
        sy, sx = patch(p[0], p[1], R + dxh)                      # window of the sphere
        sub = (np.arange(3) - 1) / 3.0 * dxh                         # 3x3 sub-samples per pixel (thickness average)
        yy = ax[sy][:, None, None, None] - p[1] + sub[None, :, None, None]; xx = ax[sx][None, None, :, None] - p[0] + sub[None, None, None, :]
        # thickness 2√(R² − ρ²) averaged over 3×3 sub-pixels
        T = (2 * np.sqrt(np.clip(R * R - yy ** 2 - xx ** 2, 0, None))).mean((1, 3))
        dz = float(rng_dz.normal(0, c.dz_sd_um)) if c.dz_sd_um > 0 else 0.0  # height relative to the focal plane
        if dz == 0.0:                                             # in focus
            phi[sy, sx] += k0 * c.dn_eff * T                       # projection phase k0·Δn·thickness
        else:                                                        # out-of-focus sphere: scattered field (e^{iφ} − 1) propagated by dz
            ry, rx = patch(p[0], p[1], R + 0.5 * abs(dz) + 6.0)      # (angular spectrum in the medium; same sign as the §8 model)
            u = np.zeros((ry.stop - ry.start, rx.stop - rx.start), complex)
            # scattered field of the in-focus sphere, e^{iφ} − 1
            u[sy.start - ry.start:sy.stop - ry.start, sx.start - rx.start:sx.stop - rx.start] = np.exp(1j * k0 * c.dn_eff * T) - 1
            fy, fx = (np.fft.fftfreq(m_, dxh) for m_ in u.shape)  # frequencies
            # kz − n/λ
            kz = np.sqrt(np.maximum((c.n_medium / c.lam_um) ** 2 - fy[:, None] ** 2 - fx[None] ** 2, 0)) - c.n_medium / c.lam_um
            disp[ry, rx] += np.fft.ifft2(np.fft.fft2(u) * np.exp(2j * np.pi * dz * kz))  # propagate by dz and add
        etq[sy, sx] = np.where(T > 0, q + 1, etq[sy, sx])         # label q + 1
        # record the sphere and its truth
        pts = np.vstack([pts, [p[0], p[1], R]]); esf.append(dict(id=q + 1, x_um=p[0], y_um=p[1], R_um=R, dn=c.dn_eff, dz_um=dz, phi_max_rad=float(k0 * c.dn_eff * 2 * R)))
    particle_phase = phi.copy()                                        # phase of the particles alone (no background)
    # slow background phase: smoothed noise with the requested rms
    fb = ndimage.gaussian_filter(rng.standard_normal((nb, nb)), c.background_corr_um / c.dx_lr); fb *= c.background_rms_rad / (fb.std() + 1e-12)
    phi += ndimage.zoom(fb, s, order=1)[:Nb, :Nb].astype(np.float32)         # slow background phase (interpolated to the HR grid)
    t = (amp * np.exp(1j * phi) * (1 + disp)).astype(np.complex64)
    return t, particle_phase, etq, dict(spheres=esf, extended_objs=ext)   # object, particle phase, labels and truth

# ----------------------------------------------------------------------------------------------- field/optics
def sim_context(c, nb):
    """Precomputes HR coordinates, apodisation window, pupil (with aberration) and pixel MTF for nb x nb LR pixels."""
    s, dxh, Nb = c.s_hr, c.dx_lr / c.s_hr, c.s_hr * nb            # HR factor, pixel and side
    ax = (np.arange(Nb) - Nb / 2) * dxh                           # HR coordinates [µm]
    # cosine² taper at the edges
    w1 = np.ones(Nb); r = c.taper_px * s; ramp = np.sin(np.linspace(0, np.pi / 2, r, endpoint=False) + np.pi / (2 * r)) ** 2
    w1[:r], w1[-r:] = ramp, ramp[::-1]                               # cos^2 taper at the edges (the field is not periodic)
    f = np.fft.fftfreq(nb, c.dx_lr); fy, fx = np.meshgrid(f, f, indexing="ij"); rho = c.lam_um * np.hypot(fy, fx)
    inside = rho < c.na                                           # inside the NA
    # pupil phase: exact defocus + astigmatism
    W = 2 * np.pi * (c.defocus_um / c.lam_um * (np.sqrt(np.clip(1 - rho ** 2, 0, None)) - 1)
                     + c.astig_waves * (rho / c.na) ** 2 * np.cos(2 * np.arctan2(fy, fx)))   # pupil phase [rad]
    P = (inside * np.exp(1j * W)).astype(np.complex64)
    mtf = np.sinc(fy * c.dx_lr) * np.sinc(fx * c.dx_lr)              # pixel integration (fill factor 1): sinc(f dx)
    ix = np.fft.fftfreq(nb, 1.0 / nb).astype(int) % Nb               # HR bins that fall in the LR band (|f| < 1/(2 dx_lr))
    return dict(nb=nb, Nb=Nb, ax=ax, w=np.outer(w1, w1).astype(np.float32), P=P, mtf=mtf, ix=np.ix_(ix, ix))

def sim_image_led(c, ctx, t, led, g=1.0):
    """LR intensity (nb x nb) of LED `led` with relative brightness g; t=None -> no object. Exact spherical wave per pixel."""
    # sizes, coordinates, height [µm] and wavenumber
    nb, Nb, ax = ctx["nb"], ctx["Nb"], ctx["ax"]; h = c.h_mm * 1e3; k0 = 2 * np.pi / c.lam_um
    x0, y0 = sim_pos_led_um(c, led); I = np.zeros((nb, nb))       # LED position [µm] and accumulated intensity
    q = (np.arange(c.led_sub) + .5) / c.led_sub - .5                 # sub-sources on a led_sub^2 grid over the LED
    for oy in q * c.led_size_mm * 1e3:
        for ox in q * c.led_size_mm * 1e3:                         # sub-sources in x
            # sub-source position and squared distances
            xs, ys = x0 + ox, y0 + oy; dx2 = (ax - xs) ** 2; dy2 = (ax - ys) ** 2
            # distance to each pixel and to the centre
            rho2 = dy2[:, None] + dx2[None, :]; R = np.sqrt(h * h + rho2); R0 = np.sqrt(h * h + xs * xs + ys * ys)
            phase = k0 * (rho2 - (xs * xs + ys * ys)) / (R + R0)      # k0 (R - R0) without catastrophic cancellation
            E = np.sqrt(g) * (h / R) ** (c.p_cos / 2) * np.exp(1j * phase) * ctx["w"]
            if t is not None: E = E * t                           # with sample: multiply by the transmission
            F = sfft.fft2(E.astype(np.complex64), workers=-1)[ctx["ix"]] * (nb * nb / (Nb * Nb))   # crop to the LR band
            U = sfft.ifft2(F * ctx["P"], workers=-1)                 # pupil filtering
            I += (U.real ** 2 + U.imag ** 2) / c.led_sub ** 2        # incoherent sum of sub-sources
    return sfft.ifft2(sfft.fft2(I) * ctx["mtf"]).real                # pixel integration

def sim_crop(c, I):
    """Crops the margin of the simulated image down to the n_lr-pixel field."""
    m = c.margin_px; return I[m:m + c.n_lr, m:m + c.n_lr]

# ----------------------------------------------------------------------------------------------- camera
def sim_camera(c, rng):
    """Fixed sensor maps: offset (O+FPN), dark current G [DN/s] with hot pixels."""
    # offset with fixed pattern and base dark current
    n = c.n_lr; O = c.offset_dn + c.fpn_off_dn * rng.standard_normal((n, n)); G = np.full((n, n), c.G_dark_dn_s)
    nh = int(round(c.frac_cal * n * n)); ij = rng.integers(0, n, (2, nh))  # number and positions of hot pixels
    G[ij[0], ij[1]] = c.G_cal_dn_s * rng.lognormal(0, 1.0, nh)    # their dark current (lognormal)
    return dict(O=O, G=G)

def sim_capture(c, cam, I, t_ms, rng):
    """One Mono12 frame (uint16) from the relative intensity I (None -> dark): Poisson in e-, gain K, read noise, clipping."""
    # expected electrons: signal + dark current
    mu_e = (0 if I is None else c.flux_e_ms * t_ms * np.clip(I, 0, None)) + cam["G"] * (t_ms * 1e-3) / c.K
    # Poisson × K + offset + read noise
    dn = c.K * rng.poisson(mu_e) + cam["O"] + np.sqrt(c.s0_dn2) * rng.standard_normal(mu_e.shape)
    return np.clip(np.round(dn), 0, c.sat).astype(np.uint16)      # rounding, clipping and Mono12

# ----------------------------------------------------------------------------------------------- export
def sim_led_folder(c, led, tms):
    """Subfolder of one LED/time in the simulator's P format."""
    return f"fila{led[0]}_col{led[1]}_color{c.color}/{int(tms)}ms"

def sim_generate(c, root, data_format="L", verbose=True):
    """Simulates and writes the set in `root` (format 'L' legacy, 'P' new protocol, or 'LP'). Returns the dict of times and truth."""
    t0 = time.time(); os.makedirs(root, exist_ok=True); n = c.n_lr  # clock, folder and side
    # generators: object, brightness, camera, frames
    rng_o, rng_g, rng_c, rng_f = [np.random.default_rng(c.seed + i) for i in range(4)]
    nb = n + 2 * c.margin_px; ctx = sim_context(c, nb); all_items = sim_leds(c)  # side with margin, optical context and LEDs
    obj, particle_phase, etq, truth_obj = sim_build_object(c, rng_o, nb)  # object
    gains = {l: float(1 + c.cv_brightness * rng_g.standard_normal()) for l in all_items}      # fixed order -> reproducible
    cam = sim_camera(c, rng_c)                                    # camera maps
    # missing LEDs, seeded
    falt = lambda fr, sem: {l for l in all_items if l != c.on_axis and np.random.default_rng(sem).random(len(all_items))[all_items.index(l)] < fr}
    f_sample, f_ref = falt(c.missing_sample, c.seed + 10), falt(c.missing_ref, c.seed + 11)  # missing in sample and in flat
    # times of each LED (two in the rings listed in rings_2t)
    timings = {l: [sim_t_ring(c, l)] + ([sim_t_ring(c, l) * c.factor_2t] if np.searchsorted(c.r_ring_steps, np.hypot(l[0] - c.on_axis[0], l[1] - c.on_axis[1])) in c.rings_2t else []) for l in all_items}
    # simulated captura.json
    # keys exactly as the acquisition software writes them (input-data format, kept in Spanish)
    info = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "roi": dict(offset_x=0, offset_y=0, width=n, height=n),
            "eje": list(c.on_axis), "colores": [c.color], "ganancia": 0,
            "exposiciones_ms": sorted({t for v in timings.values() for t in v}), "n_imagenes_min": c.n_frames,
            "plan": None, "simulado": True}
    def write_frames(subdir, led, tms, imgs, fmt):                          # imgs: list of frames of that LED/time
        """Writes the frames of one LED/time in the requested format (P or L)."""
        if fmt == "P":                                            # format P
            d = os.path.join(root + subdir, sim_led_folder(c, led, tms)); os.makedirs(d, exist_ok=True)  # LED/time folder
            for i, im in enumerate(imgs): _write_tiff(os.path.join(d, f"imagen_frame_{i}.tiff"), im)  # one file per frame
        else:
            # format L: folder {t}ms_recortada_400
            d = os.path.join(root, subdir, f"{int(tms)}ms_{c.crop_name}"); os.makedirs(d, exist_ok=True)
            _write_tiff(os.path.join(d, f"fila{led[0]}_col{led[1]}.tiff"), imgs[0])
    # L and P folder names
    nomL = dict(m="muestraconluz", r="luzsinmuestra", d="muestrasinluz"); nomP = dict(m="", r="-sinmuestra", d="-dark")
    par = lambda l: c.stray_rel * gains[l] * (1 - sim_sin_theta(c, l) ** 2) ** (c.p_cos / 2)   # stray light ~ cos^p
    for k, l in enumerate(all_items):                                     # only what is written is simulated
        Im = sim_crop(c, sim_image_led(c, ctx, obj, l, gains[l])) if l not in f_sample else None  # image with sample
        Ir = sim_crop(c, sim_image_led(c, ctx, None, l, gains[l])) if l not in f_ref else None  # image without sample (flat)
        Im = None if Im is None else Im + par(l); Ir = None if Ir is None else Ir + par(l)   # additive stray light
        for tms in timings[l]:                                    # each time
            for I, key, fa in ((Im, "m", 1), (Ir, "r", 1)):       # with and without sample
                if I is None: continue
                fr = [sim_capture(c, cam, I, tms, rng_f) for _ in range(c.n_frames)]  # N frames
                for fmt in data_format: write_frames(nomP[key] if fmt == "P" else nomL[key], l, tms, fr, fmt)  # write in each format
        if verbose and (k + 1) % 50 == 0: print(f"  {k + 1}/{len(all_items)} LEDs ({time.time() - t0:.0f} s)")  # progress
    for tms in info["exposiciones_ms"]:                              # darks: LEDs off, one set per time (and per flat in P)
        for fmt in data_format:
            if fmt == "P":                                        # format P
                for suf in ("-dark", "-sinmuestra-dark"):         # darks of the sample and of the flat
                    write_frames(suf, c.on_axis, tms, [sim_capture(c, cam, None, tms, rng_f) for _ in range(c.n_frames)], "P")
            else: write_frames(nomL["d"], c.on_axis, tms, [sim_capture(c, cam, None, tms, rng_f)], "L")
    if "P" in data_format:                                            # format P
        for suf in ("", "-dark", "-sinmuestra", "-sinmuestra-dark"):  # each folder
            # captura.json
            os.makedirs(root + suf, exist_ok=True); _json_dump(info, os.path.join(root + suf, "captura.json"), indent=1)
    s = c.s_hr; m = s * c.margin_px; sl = slice(m, m + s * n)       # true HR object cropped to the LR field (LR j <-> HR s*j)
    # truth.json: configuration, pixels, spheres, dust, LEDs and missing ones
    truth = dict(cfg=asdict(c), dx_lr_um=c.dx_lr, dx_hr_um=c.dx_lr / s, data_format=data_format, **truth_obj,
                  conventions="x<->columns, y<->rows, origin = LR pixel n/2 = HR s*n/2 (field centre); LR pixel j <-> HR index s*j of the npz",
                  leds={f"{l[0]},{l[1]}": dict(brightness=gains[l], sin_theta=float(sim_sin_theta(c, l)), t_ms=timings[l]) for l in all_items},
                  missing_leds_sample=sorted(f_sample), missing_leds_ref=sorted(f_ref), n_particles=len(truth_obj["spheres"]),
                  generation_time_s=time.time() - t0)
    # write truth.json
    _json_dump(truth, os.path.join(root, "truth.json"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o))
    # truth.npz: HR object, particle phase and labels
    np.savez_compressed(os.path.join(root, "truth.npz"), obj_hr=obj[sl, sl], particle_phase_hr=particle_phase[sl, sl], seg_labels_hr=etq[sl, sl], dx_hr_um=c.dx_lr / s)
    return truth                                                 # truth (also left on disk)

# ----------------------------------------------------------------------------------------------- consistency tests
def sim_verify(c=None, n=64):
    """Tests: (1) axial bright field without object = expected and uniform brightness; (2) off-axis bright-field LED = cos^p;
    (3) dark field without object ~ 0; (4) pure-phase pupil conserves energy (Parseval); (5) peak phase of a sphere = k0 dn 2R."""
    # small configuration, without brightness scatter, for the tests
    c = c or SimCfg(); c = SimCfg(**{**asdict(c), "n_lr": n, "cv_brightness": 0.0, "led_sub": 2}); nb = n + 2 * c.margin_px
    ctx = sim_context(c, nb); res = {}                           # optical context and results
    # (1) axial bright field: mean and uniformity
    I = sim_crop(c, sim_image_led(c, ctx, None, c.on_axis)); res["axial_mean"] = float(I.mean()); res["axial_uniformity_std"] = float(I.std() / I.mean())
    # (2) neighbouring LED: expected brightness cos^p
    l = (c.on_axis[0], c.on_axis[1] + 1); I = sim_crop(c, sim_image_led(c, ctx, None, l)); mirror_flag = (c.h_mm / np.sqrt(c.h_mm ** 2 + c.pitch_mm ** 2)) ** c.p_cos
    # ratio and uniformity
    res["BF_off_axis_ratio_to_expected"] = float(I.mean() / mirror_flag); res["BF_off_axis_std_rel"] = float(I.std() / I.mean())
    # (3) dark field without object: ≈ 0
    res["DF_max"] = float(sim_crop(c, sim_image_led(c, ctx, None, (c.on_axis[0] + 4, c.on_axis[1]))).max())
    # (4) random field
    rng = np.random.default_rng(0); F = sfft.fft2(rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb)))
    # pupil with and without aberration
    header = SimCfg(**{**asdict(c), "defocus_um": 5.0, "astig_waves": 0.2}); Pa, P0 = sim_context(header, nb)["P"], sim_context(c, nb)["P"]
    e = lambda P: np.sum(np.abs(sfft.ifft2(F * P)) ** 2)          # energy after the pupil
    res["pupil_energy_aberrated/ideal"] = float(e(Pa) / e(P0))   # ratio (Parseval)
    # (5) a single sphere
    cs = SimCfg(**{**asdict(c), "n_spheres": 1, "n_extended_dust": 0, "background_rms_rad": 0.0}); _, fp, _, v = sim_build_object(cs, np.random.default_rng(1), nb)
    res["peak_phase_sphere_ratio"] = float(fp.max() / v["spheres"][0]["phi_max_rad"])  # peak phase / k0 Δn 2R
    # acceptance criteria of the 5 tests
    ok = (abs(res["axial_mean"] - 1) < 5e-3 and res["axial_uniformity_std"] < 2e-3 and abs(res["BF_off_axis_ratio_to_expected"] - 1) < 1e-2 and res["BF_off_axis_std_rel"] < 2e-2
          and res["DF_max"] < 5e-3 and abs(res["pupil_energy_aberrated/ideal"] - 1) < 1e-6 and abs(res["peak_phase_sphere_ratio"] - 1) < 0.05)
    res["OK"] = bool(ok); return res                              # passed if all 5 pass



# Set A2 (mode 'simulate'): geometry perturbed relative to the reconstructor's nominal one and HR grid ×5 (≠ ×3 of the
# reconstruction), to test the self-calibration
SIM_A2 = dict(n_lr=200, n_spheres=40, h_mm=101.5, tx_mm=1.0, ty_mm=-1.0, rz_deg=2.0, na=0.072, p_cos=3.5, s_hr=5, seed=17)

def _show_png(png, title_txt):
    """Shows a saved PNG (with or without a tag prefix) in Spyder (plots pane); does nothing if it does not exist."""
    cand = glob.glob(os.path.join(os.path.dirname(png), "*" + os.path.basename(png)))  # the file may have a tag prefix
    png = cand[0] if cand else png                                # use the one found
    if os.path.exists(png) and matplotlib.get_backend().lower() != "agg":  # exists and there is a display
        img = plt.imread(png)                                     # read the PNG
        plt.figure(figsize=(11, 11 * img.shape[0] / img.shape[1]))  # figure of the right size
        plt.imshow(img); plt.axis("off"); plt.title(title_txt, fontsize=10)  # show
        plt.show()                                                # plots pane
        plt.close("all")                                       # Spyder has already copied it to the plots pane

def show_figures(base, names,
                    calibration=("F13_calibration", "F1_sensor", "F2_geometry", "F5_pupil", "F9_held_out"),
                    per_field=("F4_reconstruction", "F6_detection", "F12_fits", "F8_histograms", "F14_radius_height", "F11_region_profile"),
                    general=("M8_meta_analysis", "M0_reconstructions", "M2_pooled_histograms", "M9_radius_height", "M6_profile", "M3_regions", "M1_mosaic")):
    """Shows the saved figures in Spyder (plots pane), in stage order: shared calibration (once), each field
    (amplitude/phase reconstruction, detection, fits, histogram, profile) and the general analysis."""
    view = _show_png                                                # display function
    for f in calibration:                                         # calibration
        view(os.path.join(base, "1_calibration", "figs", f + ".png"), f"shared calibration — {f}")  # each figure
    for n in names:                                             # each field
        for f in per_field:                                    # its figures
            view(os.path.join(base, "2_fields", n, "figs", f + ".png"), f"{n} — {f}")
    for f in general:                                             # general analysis
        view(os.path.join(base, "3_general", "figs", f + ".png"), f"general analysis — {f}")  # its figures

# %% [markdown]
# ## 14. Paper analyses (mode `paper_extra`)

# %%
# =====================================================================================================================
# SHARED UTILITIES
# =====================================================================================================================
BLUE, ORANGE, GREEN, GREY, BLACK = "#2a6fdb", "#e8692a", "#1aa37a", "#8a8a8a", "#222222"
COLOUR_OF = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f77b4"}   # plot colour of each channel


def _style():
    """Matplotlib rcParams of the §14 figures (8 pt, 400 dpi, Type 42 fonts)."""
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 6.5, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans"})


def _save(fig, d, name):
    """Saves the figure as PDF and PNG and closes it."""
    os.makedirs(d, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"))
    plt.close(fig)
    print(f"    figure: {os.path.join(d, name)}.pdf/.png", flush=True)


def _write_text(p, text):
    """Writes `text` to path `p` in UTF-8."""
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def _field_colours(names):
    """A fixed colour per field (tab20, strong tones first)."""
    cm = plt.get_cmap("tab20")
    order = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    return {n: cm(order[i % 20]) for i, n in enumerate(names)}


def _context():
    """Pipeline Config, folders and the fields that have results."""
    cfg = replace(Config(), **LOCAL_SETTINGS)
    base = os.path.abspath(cfg.results_dir)
    cfg = replace(cfg, results_dir=base)
    dm = os.path.join(base, "2_fields")
    names = _fields_with_results(base)
    cal = cfg.multi_calibration if cfg.multi_calibration in names else (names[0] if names else "")   # field of the shared calibration
    if FIELDS:
        missing = [n for n in FIELDS if n not in names]
        if missing:
            raise ValueError(f"fields {missing} have no results in {dm}; available: {names}")
        names = list(FIELDS)
    if not names:
        raise FileNotFoundError(f"no results in {dm}: run the 'multi' mode first")
    out = os.path.join(base, "5_paper_extra")
    os.makedirs(out, exist_ok=True)
    return dict(cfg=cfg, base=base, dm=dm, names=names, out=out, cal=cal, ncores=_n_cores())


def _cache(ctx, name):
    """Cache folder of field `name` inside <RES>/2_fields."""
    return os.path.join(ctx["dm"], name, "cache")


def _selected(ctx, name):
    """Fits of the field and the indices of the particles that enter its statistics."""
    dc = _cache(ctx, name)
    fits, _ = _read_stage(dc, "metrology")
    stat, _ = _read_stage(dc, "statistics")
    sel = np.asarray(stat["sel"], bool)
    return fits, np.flatnonzero(sel & np.isfinite(np.asarray(fits["R_um"], float))
                                & np.isfinite(np.asarray(fits["dn"], float)))


def _boot_median(x, rng, n=N_BOOT):
    """Median and its 95 % bootstrap CI (NaN with fewer than 3 values)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, (np.nan, np.nan)
    b = np.median(rng.choice(x, (n, len(x))), axis=1)
    return float(np.median(x)), (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def _parabola_argmin(x, y):
    """Minimum of y(x) from a parabola through the 3 points around the lowest. Returns (x_min, hit_the_edge)."""
    i = int(np.nanargmin(y))
    if i == 0 or i == len(x) - 1:
        return float(x[i]), True
    a, b, c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    if a <= 0:
        return float(x[i]), False
    return float(np.clip(-b / (2 * a), x[i - 1], x[i + 1])), False


def _to_physical(d, mirrored):
    """fpm-rs frame → the "physical" frame of the pipeline reports.
    Not mirrored: rot = −rz. Mirrored: t → −t and rot = 180° − rz."""
    d = dict(d)
    if mirrored:
        d["tx_mm"], d["ty_mm"], d["rot_deg"] = -d["tx_mm"], -d["ty_mm"], 180.0 - d["rot_deg"]
    else:
        d["rot_deg"] = -d["rot_deg"]
    return d


def _free_geometry(cfg, geo0, row, col, na_xy, weight, na_radius):
    """`_fit_circle_pose` with the height free, as a dict in the fpm-rs frame (tx, ty, h [mm], rotation [deg])."""
    _, rms, converged, x = _fit_circle_pose(cfg, geo0, row, col, na_xy, weight, na_radius)
    return dict(tx_mm=float(x[0]), ty_mm=float(x[1]), h_mm=float(x[2]), rot_deg=float(np.degrees(geo0.rz_rad) + x[3]),
                rms_na=rms, ok=converged)


def _circles(cr, sensor, geo):
    """Reads the raw images of a field and measures its bright-field circles with the geometry `geo`.
    Returns (row, col) of the LED behind each circle and the dict from `_sweep_circles`."""
    stack = _load_stack(cr, sensor)
    idx = np.arange(len(stack.row))                               # all LEDs: nothing is validated here, and the held-out set
    circ = _sweep_circles(stack, cr, idx, geo)                    # contains one of the few bright-field LEDs
    row, col = stack.row[idx][circ["frame_idx"]], stack.col[idx][circ["frame_idx"]]
    return row, col, circ


# =====================================================================================================================
# TASK "pairs"
#   What it does: collects R̂, Δn̂, OPD = 2Δn̂R̂, χ²_red and Δz of every particle of every field.
#   Output:       pair plot coloured by field (with Spearman ρ) and the table as CSV.
# =====================================================================================================================
def task_pairs(ctx):
    """Task 'pairs': R̂, Δn̂, OPD, χ²_red and Δz of every particle of every field; pair plot P1 (Fig. S4(b)) and CSV."""
    print("\n== pairs: parameters of every sphere (all fields)", flush=True)
    rows = []
    for n in ctx["names"]:
        try:
            fits, idx = _selected(ctx, n)
        except (OSError, KeyError, ValueError) as e:
            print(f"  {n}: no cache ({e!r})", flush=True)
            continue
        R, dn = np.asarray(fits["R_um"], float)[idx], np.asarray(fits["dn"], float)[idx]
        c2 = np.asarray(fits["chi2_red"], float)[idx]
        dz = np.asarray(fits.get("dz_um", np.full(len(fits["R_um"]), np.nan)), float)[idx]
        for i in range(len(idx)):
            rows.append((n, int(idx[i]), R[i], dn[i], 2 * dn[i] * R[i], c2[i], dz[i]))
    if not rows:
        return ["pairs: no data"]
    field = np.array([r[0] for r in rows])
    X = np.array([r[2:] for r in rows], float)
    labels = ["R̂ [µm]", "Δn̂", "OPD = 2Δn̂R̂ [µm]", "χ²_red", "Δz [µm]"]
    use = [j for j in range(X.shape[1]) if np.isfinite(X[:, j]).sum() > 5 and np.nanstd(X[:, j]) > 0]
    X, labels = X[:, use], [labels[j] for j in use]

    with open(os.path.join(ctx["out"], "particle_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["region", "k", "R_um", "dn", "opd_um", "chi2_red", "dz_um"])
        for r in rows:
            w.writerow([r[0], r[1]] + [f"{v:.6g}" for v in r[2:]])

    _style()
    col = _field_colours(ctx["names"])
    p = X.shape[1]
    fig, ax = plt.subplots(p, p, figsize=(7.2, 7.2))
    for i in range(p):
        for j in range(p):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            if i == j:                                            # diagonal: histogram
                v = X[:, i][np.isfinite(X[:, i])]
                lo, hi = np.percentile(v, [1, 99])
                a.hist(v[(v >= lo) & (v <= hi)], 30, color=GREY, alpha=0.8)
                a.set_yticks([])
            else:                                                 # below the diagonal: scatter by field
                for n in ctx["names"]:
                    s = field == n
                    a.plot(X[s, j], X[s, i], "o", ms=2.2, mew=0, alpha=0.8, color=col[n], label=n)
                xl = np.nanpercentile(X[:, j], [1, 99])
                yl = np.nanpercentile(X[:, i], [1, 99])
                a.set_xlim(xl[0] - 0.05 * np.ptp(xl), xl[1] + 0.05 * np.ptp(xl))
                a.set_ylim(yl[0] - 0.05 * np.ptp(yl), yl[1] + 0.05 * np.ptp(yl))
                ok = np.isfinite(X[:, i]) & np.isfinite(X[:, j])
                rho = stats.spearmanr(X[ok, j], X[ok, i])[0] if ok.sum() > 5 else np.nan
                a.text(0.03, 0.97, f"ρ = {rho:+.2f}", transform=a.transAxes, va="top", fontsize=6.5)
            if i == p - 1:
                a.set_xlabel(labels[j])
            else:
                a.set_xticklabels([])
            if j == 0 and i > 0:
                a.set_ylabel(labels[i])
            elif j > 0:
                a.set_yticklabels([])
    h, l = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=2, markerscale=2,
               title=f"field of view (N = {len(field)} particles)")
    fig.suptitle("Per-particle fit parameters, all fields of view (Spearman ρ in each panel)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _save(fig, ctx["out"], "P1_particle_pairs")

    L = [f"PAIRS: {len(field)} particles in {len(set(field))} fields (table particle_pairs.csv). Spearman ρ:"]
    for i in range(p):
        for j in range(i):
            ok = np.isfinite(X[:, i]) & np.isfinite(X[:, j])
            r_, pv = stats.spearmanr(X[ok, j], X[ok, i])
            L.append(f"   {labels[j]} vs {labels[i]}: ρ = {r_:+.3f} (p = {pv:.2g})")
    return L


# =====================================================================================================================
# TASK "per_field_calibration"
#   What it does: in each field, measures its own bright-field circles and fits the geometry with the height FREE.
#                 Bootstrap over the circles → uncertainty and covariance of (tx, ty, h, rot).
#   Why:          if the calibration is reproducible, every field gives the same (the sample was only translated).
#   Output:       C1 (corner plot of the 5 parameters) and C2 (h against rotation). One .json per field in
#                 per_field_calibration/.
# =====================================================================================================================
def task_per_field_calibration(ctx):
    """Task 'per_field_calibration': free-height geometry fit in each field with bootstrap over circles; C1, C2 (Figs. 4(a), S2(a), S4(a))."""
    print("\n== per_field_calibration: free geometry in each field (bright-field circles + bootstrap)", flush=True)
    d = os.path.join(ctx["out"], "per_field_calibration")
    os.makedirs(d, exist_ok=True)
    bctx = _sweep_context(ctx["cfg"], dict(regions=list(ctx["names"]), n_regions=len(ctx["names"]),
                                            folder_name="5_paper_extra", crop_px=None))
    sen, _ = _read_stage(bctx["cache_cal"], "sensor")
    geo0, _ = _read_stage(bctx["cache_cal"], "geometry")
    mirrored = bool(geo0.mirror)
    cal = dict(tx_mm=geo0.t_m[0] * 1e3, ty_mm=geo0.t_m[1] * 1e3, h_mm=-geo0.t_m[2] * 1e3,
               rot_deg=float(np.degrees(geo0.rz_rad)), na=float(geo0.na))      # fpm-rs frame (as in the .json)
    rng = np.random.default_rng(SEED)
    res = {}
    for n in ctx["names"]:
        pj = os.path.join(d, f"{n}.json")
        if os.path.exists(pj) and not REDO:
            res[n] = _json_load(pj)
            print(f"  {n}: already done", flush=True)
            continue
        t0 = time.time()
        try:
            cr = replace(bctx["cfg"], data_path=bctx["sets"][n], met_n_threads=bctx["ncpu"], tile_threads=max(1, bctx["ncpu"]), tag=n)
            row, col, circ = _circles(cr, sen, geo0)
            fit = _free_geometry(cr, geo0, row, col, circ["na_xy"], circ["weight"], circ["na_circle_radius"])
            nc = len(row)
            B = []
            for _ in range(N_BOOT):
                i = rng.integers(0, nc, nc)
                if len(np.unique(i)) < 4:
                    continue
                b = _free_geometry(cr, geo0, row[i], col[i], circ["na_xy"][i], circ["weight"][i], circ["na_circle_radius"])
                B.append([b["tx_mm"], b["ty_mm"], b["h_mm"], b["rot_deg"]])
            B = np.array(B)
            res[n] = dict(fit, na=circ["na_circle_radius"], n_circles=int(nc), h_e18_mm=circ["h_free_mm"],
                          rms_e18_na=circ["rms_free"], boot=B.tolist(), cov=np.cov(B.T).tolist() if len(B) > 4 else None)
            _json_dump(res[n], pj, indent=1)
            print(f"  {n}: {nc} circles; h = {fit['h_mm']:.2f} mm (free E18 {circ['h_free_mm']:.2f}), rot = "
                  f"{fit['rot_deg']:+.2f}°, t = ({fit['tx_mm']:+.3f}, {fit['ty_mm']:+.3f}) mm, NA = {circ['na_circle_radius']:.4f}, "
                  f"rms = {fit['rms_na']:.2e}  [{time.time() - t0:.0f} s]", flush=True)
        except Exception as e:                                   # one failing field does not stop the others
            traceback.print_exc()
            _write_text(os.path.join(d, f"{n}.error.txt"), repr(e))
            print(f"  {n}: FAILED ({e!r}); moving on", flush=True)
    if not res:
        return ["PER-FIELD CALIBRATION: no field"]
    return _calibration_figures_and_text(ctx, res, cal, mirrored)


def _align_corner(ax):
    """Same x range in each column (diagonal included) and same y range in each row (off the diagonal)."""
    p = ax.shape[0]
    for j in range(p):
        lims = np.array([ax[i, j].get_xlim() for i in range(j, p)])
        for i in range(j, p):
            ax[i, j].set_xlim(lims[:, 0].min(), lims[:, 1].max())
    for i in range(1, p):
        lims = np.array([ax[i, j].get_ylim() for j in range(i)])
        for j in range(i):
            ax[i, j].set_ylim(lims[:, 0].min(), lims[:, 1].max())


def _ellipse(ax, mu, C, color, n_sigma=1.0):
    """Covariance ellipse of C (2×2) centred at mu."""
    if C is None or not np.all(np.isfinite(C)):
        return
    w, v = np.linalg.eigh(C)
    w = np.maximum(w, 0)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * n_sigma * np.sqrt(w[1]), 2 * n_sigma * np.sqrt(w[0]), angle=ang, fill=False,
                         lw=0.8, color=color))


def _calibration_figures_and_text(ctx, res, cal, mirrored=False):
    """C1 corner plot, C2 height-rotation plot and summary text of 'per_field_calibration'."""
    names = [n for n in ctx["names"] if n in res]
    if CALIBRATION_FRAME == "physical":
        sg = np.array([-1, -1, 1, -1] if mirrored else [1, 1, 1, -1], float)   # signs of (tx, ty, h, rot) on changing frame
        res = {n: dict(_to_physical(res[n], mirrored),
                       cov=(np.array(res[n]["cov"], float) * np.outer(sg, sg)).tolist() if res[n].get("cov") else None)
               for n in names}
        cal = _to_physical(cal, mirrored)
    has_ellipses = any(res[n]["cov"] is not None for n in names)
    nmin = min(res[n]["n_circles"] for n in names)
    note = "ellipses: 1σ bootstrap over circles" if has_ellipses else f"no error ellipses: only {nmin} bright-field circles per field"
    keys = ["h_mm", "rot_deg", "tx_mm", "ty_mm", "na"]
    labels = ["h [mm]", "rotation [°]", "t_x [mm]", "t_y [mm]", "NA"]
    V = np.array([[res[n][k] for k in keys] for n in names], float)
    # the bootstrap covariance is saved in the order (tx, ty, h, rot); reorder it to the order of `keys`: (h, rot, tx, ty)
    perm = [2, 3, 0, 1]
    C = {n: (np.array(res[n]["cov"], float)[np.ix_(perm, perm)] if res[n].get("cov") else None) for n in names}
    U = np.full_like(V, np.nan)                                   # bootstrap u of each parameter (NA has none)
    for i, n in enumerate(names):
        if C[n] is not None:
            U[i, :4] = np.sqrt(np.diag(C[n]))
    col = _field_colours(ctx["names"])
    _style()

    # --- C1: corner plot of the 5 parameters
    p = len(keys)
    fig, ax = plt.subplots(p, p, figsize=(7.2, 7.2))
    for i in range(p):
        for j in range(p):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            if i == j:
                y = np.arange(len(names))
                a.errorbar(V[:, i], y, xerr=U[:, i], fmt="none", ecolor=GREY, lw=0.8)
                for k_, n in enumerate(names):
                    a.plot(V[k_, i], k_, "o", ms=3.5, color=col[n])
                a.axvline(cal[keys[i]], color=BLACK, lw=0.8, ls="--")
                a.set_yticks(y, names if j == 0 else [""] * len(names), fontsize=6)
                a.invert_yaxis()
            else:
                for k_, n in enumerate(names):
                    a.plot(V[k_, j], V[k_, i], "o", ms=3.5, color=col[n], label=n)
                    if C[n] is not None and i < 4 and j < 4:
                        _ellipse(a, (V[k_, j], V[k_, i]), C[n][np.ix_([j, i], [j, i])], col[n])
                a.plot(cal[keys[j]], cal[keys[i]], "*", ms=8, color=BLACK, mew=0, label=f"shared calibration ({ctx['cal']})")
                ok = np.isfinite(V[:, i]) & np.isfinite(V[:, j])
                if ok.sum() > 3:
                    a.text(0.03, 0.97, f"r = {np.corrcoef(V[ok, j], V[ok, i])[0, 1]:+.2f}", transform=a.transAxes,
                           va="top", fontsize=6.5)
            if i == p - 1:
                a.set_xlabel(labels[j])
            else:
                a.set_xticklabels([])
            if j == 0 and i > 0:
                a.set_ylabel(labels[i])
            elif j > 0 and i != j:
                a.set_yticklabels([])
    _align_corner(ax)
    h, l = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=2, markerscale=1.2,
               title=f"free geometry fit per field\n({note})")
    fig.suptitle("Calibration parameters fitted independently in each field of view", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _save(fig, ctx["out"], "C1_calibration_corner")

    # --- C2: h against rotation (Figs. 4(a), S2(a))
    fig, a = plt.subplots(figsize=(3.4, 2.8))
    for k_, n in enumerate(names):
        a.plot(V[k_, 1], V[k_, 0], "o", ms=4, color=col[n], label=n)
        if C[n] is not None:
            _ellipse(a, (V[k_, 1], V[k_, 0]), C[n][np.ix_([1, 0], [1, 0])], col[n])
    a.plot(cal["rot_deg"], cal["h_mm"], "*", ms=10, color=BLACK, mew=0, label="shared calibration")
    a.set(xlabel="LED-array rotation [°]", ylabel="LED-array height h [mm]")
    a.legend(loc="best", ncol=2, fontsize=5.5)
    a.set_title("Free geometry fit per field" + (" (1σ bootstrap ellipses)" if has_ellipses else ""))
    fig.tight_layout()
    _save(fig, ctx["out"], "C2_h_rotation")

    # --- text: scatter between fields against the uncertainty within each field
    frame = "physical frame of the reports" if CALIBRATION_FRAME == "physical" else "fpm-rs internal frame"
    L = [f"PER-FIELD CALIBRATION ({frame}; {len(names)} fields; shared calibration: h = {cal['h_mm']:.2f} mm, "
         f"rot = {cal['rot_deg']:+.2f}°, t = ({cal['tx_mm']:+.3f}, {cal['ty_mm']:+.3f}) mm, NA = {cal['na']:.4f}):"]
    for i, n in enumerate(names):
        L.append(f"   {n}: " + ", ".join(f"{k} = {V[i, j]:.4g} ± {U[i, j]:.2g}" for j, k in enumerate(keys))
                 + f"; {res[n]['n_circles']} circles, rms {res[n]['rms_na']:.2e} (free E18 h {res[n]['h_e18_mm']:.2f})")
    for j, k in enumerate(keys):
        v, u = V[:, j], U[:, j]
        ok = np.isfinite(v)
        txt = f"   {k}: mean {np.mean(v[ok]):.4g}, sd between fields {np.std(v[ok], ddof=1):.3g}"
        okk = ok & np.isfinite(u) & (u > 0)
        if okk.sum() > 2:
            w = 1 / u[okk] ** 2
            mu = np.sum(w * v[okk]) / np.sum(w)
            Q = float(np.sum(w * (v[okk] - mu) ** 2))
            dof = int(okk.sum() - 1)
            L.append(txt + f"; median u within a field {np.median(u[okk]):.3g}; Q = {Q:.1f} (dof {dof}, "
                     f"p = {stats.chi2.sf(Q, dof):.2g}) → the scatter between fields is {np.sqrt(Q / dof):.1f}× the expected one")
        else:
            L.append(txt)
    return L


# =====================================================================================================================
# TASK "linked_fit"
#   What it does: fixes the same Δn for every particle (each value of DN_GRID) and refits everything else (R, centre,
#                 background...) of each one. The total cost as a function of Δn is the "parabola" of the linked
#                 fit; its minimum is the shared Δn, compared with the median of the Δn̂ fitted one by one.
#   Also:         the R̂(Δn) "valley" of each particle (the direction of the R-Δn degeneracy).
#   Output:       L1_linked_fit (per-point files in linked/<field>/). Reuses the saved reconstructions: fits only.
# =====================================================================================================================
def task_linked_fit(ctx):
    """Task 'linked_fit': total cost L(Δn) with one Δn shared by all particles (DN_GRID); L1 (Figs. 5(b,c), S4(e))."""
    print(f"\n== linked_fit: shared Δn at {len(DN_GRID)} values × {len(ctx['names'])} fields (fits only)", flush=True)
    d = os.path.join(ctx["out"], "linked")
    for n in ctx["names"]:
        dr = os.path.join(d, n)
        os.makedirs(dr, exist_ok=True)
        all_points = [dn for dn in DN_GRID if REDO or not os.path.exists(os.path.join(dr, f"dn_{dn:.4f}.npz"))]
        if not all_points and os.path.exists(os.path.join(dr, "free.npz")):
            print(f"  {n}: already done", flush=True)
            continue
        try:
            dc = _cache(ctx, n)
            fits, idx = _selected(ctx, n)
            rec, _ = _read_stage(dc, "reconstruction")
            cls, _ = _read_stage(dc, "classification")
        except (OSError, KeyError, ValueError) as e:
            print(f"  {n}: no cache ({e!r})", flush=True)
            continue
        if len(idx) == 0:
            print(f"  {n}: no particles in the statistics", flush=True)
            continue
        np.savez(os.path.join(dr, "free.npz"), idx=idx, R=np.asarray(fits["R_um"], float)[idx],
                 dn=np.asarray(fits["dn"], float)[idx], chi2=np.asarray(fits["chi2_red"], float)[idx])
        obj, dx, nas, cov = rec["obj"], rec["dx_hr_um"], rec["na_synth"], rec.get("coverage_k")
        for dn in all_points:
            t0 = time.time()
            c = replace(ctx["cfg"], met_dn_free=False, met_dn_fixed=float(dn), met_n_threads=ctx["ncores"])
            o = fit_particles(obj, cls, dx, nas, c, indices=idx, coverage=cov)
            np.savez(os.path.join(dr, f"dn_{dn:.4f}.npz"), idx=idx, R=np.asarray(o["R_um"], float)[idx],
                     chi2=np.asarray(o["chi2_red"], float)[idx], flag=np.asarray(o["flag"])[idx])
            print(f"  {n}: Δn = {dn:.3f} ({len(idx)} particles) [{time.time() - t0:.0f} s]", flush=True)
        del obj, rec, cls
    return _linked_fit_summary(ctx, d)


def _linked_fit_summary(ctx, d):
    """Minimum of L(Δn), its bootstrap interval and the per-particle R̂(Δn) valleys; figure L1 and text."""
    rng = np.random.default_rng(SEED)
    dns = np.array(DN_GRID, float)
    fields, Cn, Rr, FREE = [], [], [], []
    for n in ctx["names"]:
        dr = os.path.join(d, n)
        if not os.path.exists(os.path.join(dr, "free.npz")):
            continue
        if not all(os.path.exists(os.path.join(dr, f"dn_{x:.4f}.npz")) for x in dns):
            print(f"  {n}: incomplete profile, left out of the summary", flush=True)
            continue
        free = np.load(os.path.join(dr, "free.npz"))
        points = [np.load(os.path.join(dr, f"dn_{x:.4f}.npz")) for x in dns]
        c2 = np.stack([z["chi2"] for z in points], 1)                     # particles × Δn
        R = np.stack([z["R"] for z in points], 1)
        ok = np.all(np.isfinite(c2), 1) & np.isfinite(free["dn"]) & np.isfinite(free["R"])
        fields += [n] * int(ok.sum())
        Cn.append(c2[ok] / np.min(c2[ok], 1, keepdims=True))      # each particle relative to its own minimum
        Rr.append(R[ok])
        FREE.append(np.stack([free["R"][ok], free["dn"][ok]], 1))
    if not fields:
        return ["LINKED FIT: no complete profiles yet"]
    fields, Cn, Rr, FREE = np.array(fields), np.vstack(Cn), np.vstack(Rr), np.vstack(FREE)
    N = len(fields)
    profile = Cn.mean(0)                                          # linked cost: mean of χ²_i(Δn)/min_i
    dn_link, edge = _parabola_argmin(dns, profile)
    i0 = int(np.argmin(profile))
    at_min = lambda q: float(q[i0]) if edge else float(np.polyval(np.polyfit(dns[i0 - 1:i0 + 2], q[i0 - 1:i0 + 2], 2), dn_link))
    groups = [np.flatnonzero(fields == n) for n in np.unique(fields)]
    B, BL = [], []
    for _ in range(N_BOOT):                                       # fields with replacement, then particles within each
        i = np.concatenate([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))]
                            for j in rng.integers(0, len(groups), len(groups))])
        q = Cn[i].mean(0)
        B.append(_parabola_argmin(dns, q)[0])
        BL.append(at_min(q))
    ci_link = (float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5)))
    med_free, ci_free = _boot_median(FREE[:, 1], rng)
    dn_own = np.array([_parabola_argmin(dns, c)[0] for c in Cn])  # minimum of each particle's own profile

    # --- figure L1
    _style()
    col = _field_colours(ctx["names"])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    a = ax[0]
    for n in ctx["names"]:
        s = fields == n
        if s.sum() >= 3:
            a.plot(dns, Cn[s].mean(0), "-", lw=0.7, color=col[n], alpha=0.8)
    a.plot(dns, profile, "o-", color=BLACK, lw=1.4, ms=3, label=f"all fields (N = {N})")
    a.axvspan(*ci_link, color=BLACK, alpha=0.12, lw=0)
    a.axvline(dn_link, color=BLACK, lw=0.8, ls="--", label=f"shared Δn = {dn_link:.4f} [{ci_link[0]:.4f}, {ci_link[1]:.4f}]")
    a.axvline(med_free, color=GREEN, lw=1.0, label=f"median of individual Δn̂ = {med_free:.4f}")
    a.set(xlabel="shared Δn (fixed for all particles)", ylabel="mean χ²_i(Δn) / min_i χ²_i")
    if np.nanmax(profile) / np.nanmin(profile) > 5:
        a.set_yscale("log")
    a.set_title("(a) linked fit: total cost vs shared Δn")
    a.legend(loc="upper center", fontsize=5.5)
    b = ax[1]
    for c in Cn:
        b.plot(dns, c, color=GREY, lw=0.3, alpha=0.4)
    b.plot(dns, np.median(Cn, 0), color=BLUE, lw=1.3, label="median particle")
    b.set(xlabel="Δn (fixed)", ylabel="χ²_i(Δn) / min_i χ²_i", ylim=(0.99, min(np.nanpercentile(Cn, 95) * 1.05, 3)))
    b.set_title("(b) each particle's own cost profile")
    b.legend(loc="upper center")
    g = ax[2]
    x = dns[None, :] / FREE[:, 1:2]
    y = Rr / FREE[:, 0:1]
    for xi, yi in zip(x, y):
        g.plot(xi, yi, color=GREY, lw=0.3, alpha=0.4)
    xx = np.linspace(0.3, 3, 100)
    g.plot(xx, 1 / xx, color=ORANGE, lw=1.2, ls="--", label="constant optical path (R ∝ 1/Δn)")
    g.axhline(1, color=BLUE, lw=0.8, ls=":", label="R independent of Δn")
    bins = np.linspace(0.3, 3, 19)
    cx = 0.5 * (bins[1:] + bins[:-1])
    my = [np.nanmedian(y[(x >= lo) & (x < hi)]) if np.sum((x >= lo) & (x < hi)) > 5 else np.nan
          for lo, hi in zip(bins[:-1], bins[1:])]
    g.plot(cx, my, color=BLACK, lw=1.3, label="median")
    g.set(xscale="log", yscale="log", xlim=(0.3, 3), ylim=(0.3, 3), xlabel="Δn / Δn̂ (own free fit)",
          ylabel="R̂(Δn) / R̂ (own free fit)")
    for axis in (g.xaxis, g.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 1, 2, 3]))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.3", "0.5", "1", "2", "3"]))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    g.set_title("(c) the R–Δn valley of each particle")
    g.legend(loc="upper right", fontsize=5.5)
    fig.tight_layout()
    _save(fig, ctx["out"], "L1_linked_fit")

    # --- text
    rise = 100 * (np.nanmax(profile) / np.nanmin(profile) - 1)
    slope = np.nanmedian(np.log(y[:, -1] / y[:, 0]) / np.log(x[:, -1] / x[:, 0]))
    local = np.array([(np.interp(np.log(1.1), np.log(xi), np.log(yi)) - np.interp(np.log(0.9), np.log(xi), np.log(yi)))
                      / np.log(1.1 / 0.9) for xi, yi in zip(x, y) if xi[0] <= 0.9 and xi[-1] >= 1.1])   # ±10 % around its own Δn̂
    L = [f"LINKED FIT ({N} particles in {len(set(fields))} fields; Δn in {dns[0]:.3f}…{dns[-1]:.3f}):",
         f"   shared Δn (minimum of the total cost) = {dn_link:.4f} [{ci_link[0]:.4f}, {ci_link[1]:.4f}] (95 % bootstrap CI "
         f"over fields and particles){'  ⚠ at the EDGE of the grid: widen DN_GRID' if edge else ''}",
         f"   median of the Δn̂ fitted one by one = {med_free:.4f} [{ci_free[0]:.4f}, {ci_free[1]:.4f}]",
         f"   median of each particle's minimum on the grid = {np.median(dn_own):.4f}",
         f"   L at the minimum = {at_min(profile):.3f} [{np.percentile(BL, 2.5):.3f}, {np.percentile(BL, 97.5):.3f}]; at the ends of the "
         f"grid {profile[0]:.3f} (Δn = {dns[0]:.3f}) and {profile[-1]:.3f} (Δn = {dns[-1]:.3f}); 1 = one free contrast each",
         f"   local slope d ln R̂ / d ln Δn at ±10 % of each particle's own Δn̂ = {np.median(local):.2f} ({len(local)} particles)",
         f"   the total cost rises by at most {rise:.1f} % over the grid (flat profile ⇒ Δn poorly determined by the data)",
         f"   R̂(Δn) valley: median log-log slope d ln R̂ / d ln Δn = {slope:.2f} (−1: only the optical path is measured; "
         f"0: R independent of Δn)"]
    for n in ctx["names"]:
        s = fields == n
        if s.sum() >= 3:
            dl, ed = _parabola_argmin(dns, Cn[s].mean(0))
            L.append(f"   {n}: N = {int(s.sum())}, shared Δn = {dl:.4f}{' (edge)' if ed else ''}, median of individual Δn̂ "
                     f"= {np.median(FREE[s, 1]):.4f}")
    return L


# =====================================================================================================================
# TASK "colours"
#   What it does: runs the full pipeline on the same field measured in red, green and blue. Each colour is calibrated
#                 from scratch (E18 from the nominal values, pupil, sign) with its own λ.
#   What to expect: geometry and NA should not depend on colour; the pupil can (chromatic focus); R̂ of the same
#                 particle should agree and Δn̂ change a little (dispersion).
#   Output:       K1 (6-panel summary) and K2 (only R̂ of the same particles, for Fig. 6(c)).
# =====================================================================================================================
def _sensor_text(s):
    """Sensor note in English. Results saved by earlier versions carry Spanish labels ("común", "el propio falló");
    the Spanish strings below are data from those files and must stay as they are."""
    return (str(s).replace("común (el propio falló: ", "shared (own one failed: ").replace("común", "shared")
            .replace("propio", "own"))


def _run_colour(ctx, cr, checks, c):
    """Runs the pipeline on one colour with the sensor COLOURS_SENSOR asks for. Returns (result, sensor used)."""
    d_sen = os.path.join(ctx["base"], "1_calibration", "cache")

    def shared():
        if not os.path.exists(os.path.join(d_sen, "sensor.json")):
            raise FileNotFoundError(f"no shared-calibration sensor in {d_sen}")
        return _read_stage(d_sen, "sensor")                    # (Sensor, key), as in 'multi'

    if COLOURS_SENSOR == "shared":
        return run_pipeline(cr, full_run=True, validation=checks, gate=False, fixed_sensor=shared()), "shared (1_calibration)"
    try:
        return run_pipeline(cr, full_run=True, validation=checks, gate=False), "own"   # calibration from scratch + analysis
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as e:
        if COLOURS_SENSOR != "auto":
            raise
        print(f"  {c}: its own characterisation failed ({e!r}); repeating with the shared-calibration sensor", flush=True)
        r = run_pipeline(cr, full_run=True, validation=checks, gate=False, fixed_sensor=shared())
        return r, f"shared (own one failed: {type(e).__name__})"


def task_colours(ctx):
    """Task 'colours': full pipeline on one field in each colour, each with its own calibration; K1, K2 (Figs. 6(c), S4(d))."""
    d = os.path.join(ctx["out"], "colours")
    cols = [c for c, (folder, _) in COLOURS.items() if os.path.isdir(os.path.join(COLOURS_ROOT, folder))]
    print(f"\n== colours: {cols} in {COLOURS_ROOT} (background {COLOURS_BACKGROUND})", flush=True)
    if not cols:
        return [f"COLOURS: no subfolders {[f for f, _ in COLOURS.values()]} in {COLOURS_ROOT}"]
    if not os.path.isdir(COLOURS_BACKGROUND):
        return [f"COLOURS: the background folder {COLOURS_BACKGROUND} does not exist"]
    checks = ("held_out",) + (("checkerboard",) if COLOURS_CHECKERBOARD else ())
    res = {}
    for c in cols:
        folder, lam = COLOURS[c]
        dc = os.path.join(d, folder)
        pj = os.path.join(dc, "summary_colour.json")
        if os.path.exists(pj) and not REDO:
            res[c] = _json_load(pj)
            print(f"  {c}: already done", flush=True)
            continue
        os.makedirs(dc, exist_ok=True)
        t0 = time.time()
        try:
            cr = replace(ctx["cfg"], data_path=os.path.join(COLOURS_ROOT, folder), flat_path=COLOURS_BACKGROUND, results_dir=dc,
                         lambda_um=float(lam), pupil_aberr_um=None, tag=folder,
                         met_n_threads=ctx["ncores"], tile_threads=max(1, ctx["ncores"]))
            r, sensor_used = _run_colour(ctx, cr, checks, c)
            rec, g = r["reconstruction"], r["reconstruction"]["geometry"]
            geo, _ = _read_stage(os.path.join(dc, "cache"), "geometry")
            hist = [h for h in geo.diag.get("calibration", []) if "n_accepted" in h]
            fits, sel = r["metrology"], np.asarray(r["statistics"]["sel"], bool)
            idx = np.flatnonzero(sel & np.isfinite(np.asarray(fits["R_um"], float)))
            held = r.get("validation", {}).get("held_out", {})
            # free fit of the circles (the same as C1), starting from THIS colour's geometry.
            # It reads the raw images again: `run_pipeline` does not return the stack. Runs only once per colour.
            free = None
            try:
                row, col, circ = _circles(cr, r["sensor"], geo)
                fl = _free_geometry(cr, geo, row, col, circ["na_xy"], circ["weight"], circ["na_circle_radius"])
                free = dict(_to_physical(fl, geo.mirror), na=circ["na_circle_radius"], n_circles=int(len(row)), rms_na=fl["rms_na"])
            except Exception as e:
                print(f"  {c}: free circle fit failed ({e!r}); moving on", flush=True)
            H, W = np.asarray(rec["obj"]).shape[-2:]
            # keys of the per-colour summary, saved in summary_colour.json
            res[c] = dict(
                lambda_um=float(cr.lambda_um), na=float(g["na"]), h_mm=float(g["physical"]["h_mm"]),
                rot_deg=float(g["physical"]["rot_deg"]), tx_mm=float(g["physical"]["tx_mm"]), ty_mm=float(g["physical"]["ty_mm"]),
                mirror=bool(geo.mirror), image_orientation=list(geo.image_orientation), aberr_um=[float(x) for x in geo.aberr_um],
                e18_accepted=hist[-1]["n_accepted"] if hist else None, e18_rms_na=hist[-1]["rms_na"] if hist else None,
                free=free, chi2_ret=float(held.get("chi2r_held_out_fitted_median", np.nan)),
                field_side_um=[float(H * rec["dx_hr_um"]), float(W * rec["dx_hr_um"])],
                R=np.asarray(fits["R_um"], float)[idx].tolist(), dn=np.asarray(fits["dn"], float)[idx].tolist(),
                y=np.asarray(fits["y0_um"], float)[idx].tolist(), x=np.asarray(fits["x0_um"], float)[idx].tolist(),
                sensor=sensor_used, minutes=(time.time() - t0) / 60)
            _json_dump(res[c], pj, indent=1)
            print(f"  {c}: λ = {cr.lambda_um:.3f} µm, h = {res[c]['h_mm']:.2f} mm, rot = {res[c]['rot_deg']:+.2f}°, NA = "
                  f"{res[c]['na']:.4f}, {len(idx)} particles [{res[c]['minutes']:.0f} min]", flush=True)
            del r, rec
        except Exception as e:
            traceback.print_exc()
            _write_text(os.path.join(dc, "error.txt"), repr(e))
            print(f"  {c}: FAILED ({e!r}); moving on to the next colour", flush=True)
    if not res:
        return ["COLOURS: no colour finished"]
    return _colours_summary(ctx, res)


def _match(p1, p2, field_um, tol=2.0, search=30.0):
    """Matches the positions (µm) of the same particles reconstructed in two colours.

    Tries the 8 symmetries of the frame (in case a colour chose another orientation) plus a global shift.
    Returns the pairs (i, j) and the symmetry used."""
    if len(p1) == 0 or len(p2) == 0:
        return [], None
    cy, cx = field_um[0] / 2, field_um[1] / 2
    best = ([], None)
    for tr in range(2):
        for sy in (1, -1):
            for sx in (1, -1):
                q = p2[:, ::-1] if tr else p2.copy()
                q = np.stack([cy + sy * (q[:, 0] - cy), cx + sx * (q[:, 1] - cx)], 1)
                dd = (p1[:, None, :] - q[None, :, :]).reshape(-1, 2)
                dd = dd[np.all(np.abs(dd) < search, 1)]
                if len(dd) < 2:
                    continue
                Hh, ey, ex = np.histogram2d(dd[:, 0], dd[:, 1], bins=int(2 * search), range=[[-search, search]] * 2)
                iy, ix = np.unravel_index(np.argmax(Hh), Hh.shape)
                off = np.array([0.5 * (ey[iy] + ey[iy + 1]), 0.5 * (ex[ix] + ex[ix + 1])])
                near = dd[np.hypot(*(dd - off).T) < 2 * tol]
                if len(near):
                    off = np.median(near, 0)
                qq = q + off
                D = np.hypot(*(p1[:, None, :] - qq[None, :, :]).transpose(2, 0, 1))
                pairs = [(i, int(np.argmin(D[i]))) for i in range(len(p1))
                         if D[i].min() < tol and int(np.argmin(D[:, int(np.argmin(D[i]))])) == i]
                if len(pairs) > len(best[0]):
                    best = (pairs, dict(transposed=bool(tr), sy=sy, sx=sx, shift_um=off.tolist()))
    return best


def _colour_R_panel(a, matched, res, ref, label):
    """R̂ of the same particles: reference against each other colour. Returns the plotted range [min, max]."""
    lim = [np.inf, -np.inf]
    for c, pairs in matched.items():
        if pairs:
            i, j = np.array(pairs).T
            x_, y_ = np.array(res[ref]["R"])[i], np.array(res[c]["R"])[j]
            a.plot(x_, y_, "o", ms=3, color=COLOUR_OF.get(c, GREY), alpha=0.8, label=label(c, len(pairs)))
            lim = [min(lim[0], x_.min(), y_.min()), max(lim[1], x_.max(), y_.max())]
    return lim


def _colours_summary(ctx, res):
    """Matches particles between colours and summarises calibration and R̂ ratios; figures K1, K2 and text."""
    rng = np.random.default_rng(SEED)
    cols = sorted(res, key=lambda c: -res[c]["lambda_um"])          # from longest to shortest λ (red first)
    ref = "red" if "red" in res else cols[0]
    free_ok = lambda q: q.get("free") if (q.get("free") or {}).get("n_circles", 0) >= 4 else None   # noqa: E731
    lam = np.array([res[c]["lambda_um"] for c in cols])
    lams_txt = ", ".join(f"{c} {res[c]['lambda_um']:.3f}" for c in cols)

    L = [f"COLOURS ({', '.join(cols)}; assumed λ {lams_txt} µm; reference {ref}):",
         "   calibration from scratch in each colour (E18 from the nominal values; physical frame):"]
    for c in cols:
        q = res[c]
        fr = free_ok(q)                                             # < 4 circles: 4 undetermined parameters
        L.append(f"   {c}: sensor {_sensor_text(q.get('sensor', 'own'))}; mirrored {q.get('mirror')}, "
                 f"orientation {q.get('image_orientation')}")
        L.append(f"   {c}: NA = {q['na']:.4f}, h = {q['h_mm']:.2f} mm, rot = {q['rot_deg']:+.2f}°, t = ({q['tx_mm']:+.3f}, "
                 f"{q['ty_mm']:+.3f}) mm, pupil Δz = ({', '.join(f'{x:+.1f}' for x in q['aberr_um'])}) µm, E18 circles "
                 f"{q['e18_accepted']}, held-out χ² {q['chi2_ret']:.2f}, {len(q['R'])} particles"
                 + (f"; free circle fit: h = {fr['h_mm']:.2f} mm, rot = {fr['rot_deg']:+.2f}°, NA = {fr['na']:.4f} "
                    f"({fr['n_circles']} circles)" if fr else "; free circle fit: < 4 circles, undetermined"))
    if len({(str(res[c].get("mirror")), str(res[c].get("image_orientation"))) for c in cols}) > 1:
        L.append("   ⚠ the colours chose a different mirror or orientation: pupil and rotation are in different frames "
                 "(with a mirror the even phase of the pupil changes sign); compare them with care")

    # implied λ: with the same geometry and NA in every colour, h ∝ 1/λ and NA ∝ λ
    L.append("   implied λ (same geometry and NA in every colour; ≠ the assumed one ⇒ check λ or the calibration):")
    for c in cols:
        if c == ref:
            continue
        q, r0 = res[c], res[ref]
        txt = f"   {c}: from NA {q['lambda_um'] * r0['na'] / q['na']:.3f} µm"
        fr, fr0 = free_ok(q), free_ok(r0)
        if fr and fr0:
            txt += f", from h (free fit) {q['lambda_um'] * fr['h_mm'] / fr0['h_mm']:.3f} µm"
        L.append(txt + f" (assumed {q['lambda_um']:.3f})")

    # same particles in the different colours
    P = {c: np.stack([res[c]["y"], res[c]["x"]], 1) if len(res[c]["R"]) else np.zeros((0, 2)) for c in cols}
    matched = {}
    for c in cols:
        if c == ref:
            continue
        pairs, sym = _match(P[ref], P[c], res[ref]["field_side_um"])
        matched[c] = pairs
        if pairs:
            i, j = np.array(pairs).T
            rR = np.array(res[c]["R"])[j] / np.array(res[ref]["R"])[i]
            rN = np.array(res[c]["dn"])[j] / np.array(res[ref]["dn"])[i]
            mR, ciR = _boot_median(rR, rng)
            mN, ciN = _boot_median(rN, rng)
            L.append(f"   {c} against {ref}: {len(pairs)} matched particles (symmetry {sym}); R̂ {c}/{ref} median "
                     f"{mR:.3f} [{ciR[0]:.3f}, {ciR[1]:.3f}], scatter {_mad(rR):.3f}; "
                     f"Δn̂ {c}/{ref} median {mN:.3f} [{ciN[0]:.3f}, {ciN[1]:.3f}]")
        else:
            L.append(f"   {c} against {ref}: no matched particles")

    # --- K1: 6-panel summary
    _style()
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.6))

    def points(a, y, label):
        for c, yi in zip(cols, y):
            a.plot(res[c]["lambda_um"] * 1e3, yi, "o", ms=5, color=COLOUR_OF.get(c, GREY))
        a.set(xlabel="λ [nm]", ylabel=label)

    points(ax[0, 0], [res[c]["h_mm"] for c in cols], "h [mm] (E18)")
    frees = [free_ok(res[c]) for c in cols]
    if all(frees):
        for c, fr in zip(cols, frees):
            ax[0, 0].plot(res[c]["lambda_um"] * 1e3, fr["h_mm"], "s", ms=4, mfc="none", color=COLOUR_OF.get(c, GREY))
        ax[0, 0].plot([], [], "s", ms=4, mfc="none", color=GREY, label="free circle fit")
        ax[0, 0].plot([], [], "o", ms=5, color=GREY, label="E18 (as shared calibration)")
        ax[0, 0].legend(loc="best", fontsize=5.5)
    ax[0, 0].set_title("(a) LED-array height")
    points(ax[0, 1], [res[c]["rot_deg"] for c in cols], "rotation [°]")
    ax[0, 1].set_title("(b) rotation")
    points(ax[0, 2], [res[c]["na"] for c in cols], "NA (circle radius)")
    ax[0, 2].set_title("(c) objective NA")
    a = ax[1, 0]
    for k, (nm, mk) in enumerate((("Δz_x", "o"), ("Δz_y", "s"), ("Δz_45", "^"))):
        a.plot(lam * 1e3, [res[c]["aberr_um"][k] for c in cols], mk + "-", ms=4, color=[BLACK, GREY, BLUE][k], label=nm)
    a.set(xlabel="λ [nm]", ylabel="pupil defocus [µm]")
    a.legend(loc="best", fontsize=5.5)
    a.set_title("(d) pupil astigmatism")
    a = ax[1, 1]
    lim = _colour_R_panel(a, matched, res, ref, lambda c, n: f"{c} (N = {n})")
    if np.isfinite(lim[0]):
        a.plot(lim, lim, color=GREY, lw=0.6, ls=":")
        a.legend(loc="best", fontsize=5.5)
    a.set(xlabel=f"R̂ in {ref} [µm]", ylabel="R̂ in other colour [µm]")
    a.set_title("(e) same particles, R̂")
    a = ax[1, 2]
    for c in cols:
        m, ci = _boot_median(np.array(res[c]["dn"]), rng)
        if np.isfinite(m):
            a.errorbar(res[c]["lambda_um"] * 1e3, m, yerr=[[m - ci[0]], [ci[1] - m]], fmt="o", ms=5, capsize=2,
                       color=COLOUR_OF.get(c, GREY))
    a.set(xlabel="λ [nm]", ylabel="median Δn̂ (95 % CI)")
    a.set_title("(f) contrast vs wavelength")
    fig.tight_layout()
    _save(fig, ctx["out"], "K1_colours")

    # --- K2: panel (e) alone, for Fig. 6(c) of the paper
    if any(matched.values()):
        fig, a = plt.subplots(figsize=(2.4, 2.3))
        lim = _colour_R_panel(a, matched, res, ref, lambda c, n: f"{c}, {res[c]['lambda_um'] * 1e3:.0f} nm (N = {n})")
        a.plot(lim, lim, color=GREY, lw=0.6, ls=":")
        a.set(xlabel=f"R̂, {ref} {res[ref]['lambda_um'] * 1e3:.0f} nm [µm]", ylabel="R̂, other wavelength [µm]")
        a.legend(loc="upper left", fontsize=6)
        fig.tight_layout()
        _save(fig, ctx["out"], "K2_colours_R")
    return L


# =====================================================================================================================
# TASK "sweep_cost"
#   What it does: reads the points already saved by the sweep (<RES>/4_sweep; reconstructs nothing) and looks at the
#                 cost of the sphere model: χ²_i(point)/χ²_i(calibration) of each particle, summarised per point.
#   Output:       G1 (cost against the assumed height, Fig. 3(b)) and G2 (cost in each sensitivity case).
#   Two variants (SWEEP_COST_STATISTIC):
#     "median": median over particles; each field normalised by its typical cost; no inverted phase; curvature.
#     "mean":   mean over particles; relative to the calibration; minimum of each curve from a parabola.
# =====================================================================================================================
CASES_EN = {   # sensitivity cases as the sweep code labels them → label in the figure
    "flat pupil (no astigmatism)": "flat pupil (no astigmatism)", "pupil ×0.8": "pupil aberration ×0.8",
    "pupil ×1.2": "pupil aberration ×1.2", "astigmatism ×0.8": "astigmatism ×0.8", "astigmatism ×1.2": "astigmatism ×1.2",
    "rotation −0.5°": "rotation −0.5°", "rotation +0.5°": "rotation +0.5°", "x −0.5 mm": "shift x −0.5 mm",
    "x +0.5 mm": "shift x +0.5 mm", "h −2 mm (no refit)": "h −2 mm (no refit)", "h +2 mm (no refit)": "h +2 mm (no refit)",
    "with transition LEDs": "with transition LEDs", "EPRY short (patience 4)": "EPRY short",
    "EPRY long (patience 20, max. 200 it)": "EPRY long"}


def _relative_cost(p, c0):
    """χ²_i(point)/χ²_i(calibration) of each particle, summarised with SWEEP_COST_STATISTIC.
    None if the point has no comparable fits (other particles, or fewer than 3 valid)."""
    c = np.asarray((p.get("part") or {}).get("chi2_red", []), float)
    if c.shape != c0.shape:
        return None
    ok = np.isfinite(c) & np.isfinite(c0) & (c0 > 0)
    if ok.sum() < 3:
        return None
    r = c[ok] / c0[ok]
    return float(np.median(r) if SWEEP_COST_STATISTIC == "median" else np.mean(r))


def _inverted(p):
    """True if the point's reconstruction came out with inverted phase (negative median of the fit-free OPD)."""
    o = np.asarray((p.get("part") or {}).get("opd_um", []), float)
    return bool(o.size and np.nanmedian(o) < 0)


def task_sweep_cost(ctx):
    """Task 'sweep_cost': sphere-model cost at the saved sweep points (reconstructs nothing); G1 (Fig. 3(b)), G2 (Fig. S3)."""
    print(f"\n== sweep_cost: sphere-model cost at the saved points of the sweep ({SWEEP_COST_STATISTIC})", flush=True)
    if SWEEP_COST_STATISTIC not in ("median", "mean"):
        raise ValueError(f"SWEEP_COST_STATISTIC = {SWEEP_COST_STATISTIC!r}: must be 'median' or 'mean'")
    d = os.path.join(ctx["base"], "4_sweep")
    if not os.path.isdir(d):
        return [f"SWEEP COST: {d} does not exist (run the 'sweep' mode first)"]
    median = SWEEP_COST_STATISTIC == "median"
    profile, sens, dna, h_cal, inverted, npart = {}, {}, {}, {}, {}, {}
    for n in _sweep_fields(d):
        pts = _sweep_points(d, n)
        cal = pts.get("cal")
        c0 = np.asarray(((cal or {}).get("part") or {}).get("chi2_red", []), float)
        if cal is None or c0.size == 0:
            print(f"  {n}: no 'cal' point with particle fits; left out", flush=True)
            continue
        h_cal[n], npart[n] = float(cal["h_mm"]), int(np.isfinite(c0).sum())
        raw, inverted[n] = {}, []                    # raw: Δh → costs (repeated heights are averaged)
        for p in pts.values():
            level = p.get("sweep_level")
            in_profile = level == "profile" and abs(float(p.get("dna", 0.0))) < 1e-9
            if median:
                in_profile = in_profile or level == "cal"      # the 'cal' point enters the profile as Δh = 0
                if in_profile and _inverted(p):
                    inverted[n].append(float(p.get("dh", 0.0)))
                    continue
            v = _relative_cost(p, c0)
            if v is None:
                continue
            if in_profile:
                raw.setdefault(round(float(p.get("dh", 0.0)), 3), []).append(v)
            elif level == "sens" and not _inverted(p):
                sens.setdefault(p["case"], {})[n] = v
            elif level == "dna":
                dna.setdefault(n, []).append((float(p["dna"]), float(p.get("dh", 0.0)), v))
        if median:
            if len(raw) < 3:
                print(f"  {n}: fewer than 3 usable heights; left out of the profile", flush=True)
                continue
            x = np.array(sorted(raw))
            y = np.array([np.mean(raw[k]) for k in x])
            profile[n] = (x, y / np.median(y))           # normalised by the TYPICAL cost of the field
            print(f"  {n}: {len(x)} heights" + (f"; inverted phase at Δh = {inverted[n]} (left out)" if inverted[n] else ""),
                  flush=True)
        else:
            series = sorted([(0.0, 1.0)] + [(dh, v) for dh, vs in raw.items() for v in vs], key=lambda t: t[0])
            profile[n] = (np.array([t[0] for t in series]), np.array([t[1] for t in series]))
            print(f"  {n}: {len(series)} points of the height profile, {sum(n in c for c in sens.values())} sensitivity points",
                  flush=True)
    if not profile:
        return ["SWEEP COST: no field with particle fits in the sweep (sweep run with fit_spheres=False?)"]
    _style()
    colr = _field_colours(list(profile))
    L = (_cost_g1_median if median else _cost_g1_mean)(ctx, profile, h_cal, inverted, npart, colr)
    L += _cost_g2_and_dna(ctx, sens, dna, colr)
    return L


def _cost_g1_median(ctx, profile, h_cal, inverted, npart, colr):
    """Robust G1: cost / typical cost of the field, log scale, with the curvature of ln(cost) in each field."""
    L = ["SPHERE-MODEL COST ALONG THE SWEEP (at each height: median over particles of χ²_i(point)/χ²_i(calibration); "
         "each field normalised by its median over all heights; points with inverted phase left out; at each h, "
         "shift and rotation refitted to the circles):"]
    fig, a = plt.subplots(figsize=(3.4, 2.6))
    allh = {}
    for n, (x, y) in profile.items():
        a.plot(h_cal[n] + x, y, "-", lw=0.8, color=colr[n], alpha=0.85, label=n)
        for xi, yi in zip(x, y):
            allh.setdefault(xi, []).append(yi)
        ly = np.log(y)
        scatter = float(np.std(np.diff(ly)) / np.sqrt(2))              # noise between neighbouring reconstructions
        A = np.c_[x ** 2, x, np.ones_like(x)]                          # ln(cost) = curv·Δh² + b·Δh + c
        coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
        resid = ly - A @ coef
        cov = np.linalg.pinv(A.T @ A) * np.sum(resid ** 2) / max(len(x) - 3, 1)
        curv, ucurv = coef[0], np.sqrt(cov[0, 0])
        L.append(f"   {n}: {len(x)} heights; scatter between neighbouring reconstructions {100 * scatter:.0f} %; curvature of "
                 f"ln(cost) {curv * 36 * 100:+.1f} ± {ucurv * 36 * 100:.1f} % at Δh = ±6 mm "
                 f"({'significant' if abs(curv) > 2 * ucurv else 'not significant'})"
                 + (f"; inverted phase at Δh = {inverted[n]}" if inverted[n] else ""))
    nmin = min(3, len(profile))                      # heights shared by at least 3 fields (the fine steps belong to one)
    xs = np.array(sorted(x for x in allh if len(allh[x]) >= nmin))
    med = np.array([np.median(allh[x]) for x in xs])
    hc = np.median(list(h_cal.values()))
    a.plot(hc + xs, med, "o-", color=BLACK, lw=1.4, ms=3, label=f"median of fields (heights in ≥ {nmin} fields)")
    a.axvline(hc, color=GREY, lw=0.8, ls="--")
    a.set_yscale("log")
    tk = [t for t in (0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7) if a.get_ylim()[0] <= t <= a.get_ylim()[1]]
    a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(tk))
    a.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in tk]))
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set(xlabel="assumed LED-array height h [mm]", ylabel="sphere-fit cost / typical cost of the field")
    a.legend(loc="best", fontsize=5.5, ncol=2)
    fig.tight_layout()
    _save(fig, ctx["out"], "G1_cost_vs_h")
    total = sum(len(y) for _, y in profile.values())
    odd = [(n, float(h_cal[n] + xi), float(yi)) for n, (x, y) in profile.items() for xi, yi in zip(x, y) if yi > 2 or yi < 0.5]
    L.append(f"   reconstructions with a cost more than ×2 away from the typical one of their field: {len(odd)} of {total}"
             + (" (" + ", ".join(f"{n} h = {h:.1f} mm: ×{v:.2f}" for n, h, v in odd) + ")" if odd else ""))
    if len(xs):
        lmed = np.log(med)
        L.append(f"   median of the fields: between {100 * (med.min() - 1):+.0f} % and {100 * (med.max() - 1):+.0f} % of the "
                 f"typical value over Δh ∈ [{xs[0]:+.0f}, {xs[-1]:+.0f}] mm; point-to-point scatter "
                 f"{100 * np.std(np.diff(lmed)) / np.sqrt(2):.0f} %")
    return L


def _cost_g1_mean(ctx, profile, h_cal, inverted, npart, colr):
    """G1, 'mean' variant: cost / cost at the calibrated geometry, linear scale, minimum of each curve from a parabola."""
    L = [f"SPHERE-MODEL COST ALONG THE SWEEP ({len(profile)} fields; cost = mean over particles of "
         f"χ²_i(point)/χ²_i(calibration); geometry at each h: shift and rotation refitted to the circles):"]
    fig, a = plt.subplots(figsize=(3.4, 2.6))
    allh = {}
    for n, (x, y) in profile.items():
        a.plot(h_cal[n] + x, y, "-", lw=0.8, color=colr[n], alpha=0.85, label=n)
        for xi, yi in zip(x, y):
            allh.setdefault(round(xi, 3), []).append(yi)
        xm, edge = _parabola_argmin(x, y) if len(x) >= 3 else (np.nan, True)
        L.append(f"   {n}: minimum at Δh = {xm:+.2f} mm{' (edge of the sweep)' if edge else ''}; cost at the ends "
                 f"{y[0]:.3f} (Δh = {x[0]:+.0f}) and {y[-1]:.3f} (Δh = {x[-1]:+.0f}); N = {npart[n]} particles")
    xs = np.array(sorted(allh))
    med = np.array([np.median(allh[x]) for x in xs])
    hc = np.median(list(h_cal.values()))
    a.plot(hc + xs, med, "o-", color=BLACK, lw=1.4, ms=3, label="median of fields")
    a.axvline(hc, color=GREY, lw=0.8, ls="--")
    a.set(xlabel="assumed LED-array height h [mm]", ylabel="sphere-fit cost / cost at calibration")
    a.legend(loc="best", fontsize=5.5, ncol=2)
    fig.tight_layout()
    _save(fig, ctx["out"], "G1_cost_vs_h")
    xm, edge = _parabola_argmin(xs, med)
    L.append(f"   median of the fields: minimum at Δh = {xm:+.2f} mm{' (edge)' if edge else ''}; "
             f"rises by at most {100 * (med.max() - 1):.1f} % over Δh ∈ [{xs[0]:+.0f}, {xs[-1]:+.0f}] mm")
    return L


def _cost_g2_and_dna(ctx, sens, dna, colr):
    """G2 (one row per sensitivity case) and the text of the NA sweep. The same in both variants."""
    L = []
    if sens:
        cases = [c for c in CASES_EN if c in sens] + [c for c in sens if c not in CASES_EN]
        fig, a = plt.subplots(figsize=(3.6, 0.22 * len(cases) + 0.8))
        for k, c in enumerate(cases):
            v = [100 * (sens[c][n] - 1) for n in sens[c]]
            for n, vi in zip(sens[c], v):
                a.plot(vi, k, "o", ms=3.5, color=colr.get(n, GREY))
            a.plot([np.median(v)] * 2, [k - 0.3, k + 0.3], color=BLACK, lw=1.2)
            L.append(f"   {CASES_EN.get(c, c)}: cost {np.median(v):+.1f} % against the calibration (median; fields: "
                     + ", ".join(f"{n} {vi:+.1f}" for n, vi in zip(sens[c], v)) + ")")
        a.axvline(0, color=GREY, lw=0.6)
        a.set_yticks(range(len(cases)), [CASES_EN.get(c, c) for c in cases])
        a.invert_yaxis()
        a.set_xlabel("change of sphere-fit cost vs calibration [%]")
        fig.tight_layout()
        _save(fig, ctx["out"], "G2_cost_sensitivity")
    for n, lst in dna.items():
        lst.sort()
        L.append(f"   NA sweep {n}: " + ", ".join(f"δNA {x:+.4f}{f' (Δh {dh:+.0f})' if dh else ''}: {100 * (v - 1):+.1f} %"
                                              for x, dh, v in lst))
    return L


# =====================================================================================================================
# TASK "pupil_focus"
#   The question: does the focus of each field belong in the PUPIL rather than in the fit of each particle?
#
#   For a thin sample, defocusing the sample is the same as adding defocus to the pupil. The pupil was calibrated on med1
#   and is used in every field; if in another field the coverslip sat at another height, the fit of each particle makes
#   up for it by propagating AFTER the reconstruction (its Δz). That is only approximate: each LED is also shifted by
#   z·tanθ.
#
#   What it does: reconstructs the field with the ISOTROPIC part of the pupil defocus shifted by f·median(Δz)/n_medium
#                 (the pupil is in air, the particle in the medium) and refocuses and refits THE SAME particles.
#   How to read it: if the right sign brings the median Δz to ~0, whatever Δn̂ (and R̂) does is the focus bias.
#   Output:       Q1_pupil_focus. One .npz per field and shift in pupil_focus/<field>/.
# =====================================================================================================================
def _load_focus_point(path):
    """Reads one saved point of the pupil-focus task (0-d arrays back to Python scalars)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def task_pupil_focus(ctx):
    """Task 'pupil_focus': reconstructs with the pupil defocus shifted by f·median(Δz)/n_medium and refits the same particles; Q1."""
    print(f"\n== pupil_focus: reconstructions with the pupil shifted in focus, fields {list(FOCUS_FIELDS)}", flush=True)
    cfg = ctx["cfg"]
    par = {**_sweep_params(), "crop_px": None, "fit_spheres": True}          # full field: same coordinates as §12b
    bctx = dict(_sweep_context(cfg, par), d=os.path.join(ctx["out"], "pupil_focus"))   # own folder (4_sweep untouched)
    geo_key = _json_load(os.path.join(bctx["cache_cal"], "geometry.json"))["cache_key"]
    n_med = float(cfg.n_medium)
    cases = [0.0] + [float(f) for f in FOCUS_FRACTIONS if float(f) != 0.0]
    rows = []
    for name in FOCUS_FIELDS:
        if name not in ctx["names"] or name not in bctx["names"]:
            print(f"  {name}: not among the fields; skipped", flush=True)
            continue
        fits, ks = _selected(ctx, name)
        rc, _ = _read_stage(_cache(ctx, name), "reclassification")
        dz0 = float(np.nanmedian(np.asarray(fits["dz_um"], float)[ks]))
        dr = os.path.join(bctx["d"], name)
        os.makedirs(dr, exist_ok=True)
        path = {f: os.path.join(dr, f"point_{f:+.2f}.npz") for f in cases}
        print(f"  {name}: {len(ks)} particles in the statistics, median Δz = {dz0:+.1f} µm → pupil shifts "
              + ", ".join(f"{f * dz0 / n_med:+.1f}" for f in cases) + " µm", flush=True)
        # The field is loaded BEFORE the saved points are read: if the calibration changed, `_sweep_region` archives
        # the old folder, so old and new points are never mixed.
        R = None
        if REDO or not all(os.path.exists(p) for p in path.values()):
            R = _sweep_region(bctx, name, par, geo_key)
        res = {}
        for f in cases:
            s = f * dz0 / n_med
            if os.path.exists(path[f]) and not REDO:
                res[f] = _load_focus_point(path[f])
                print(f"    shift {s:+.1f} µm: already done", flush=True)
                continue
            res[f] = _focus_point(R, rc, fits, ks, dz0, f, s, path[f], par)
        rows.append(dict(name=name, dz0=dz0, res=res, fits=fits, ks=ks))
        del R
        gc.collect()
    if not rows:
        return ["PUPIL FOCUS: no field of FOCUS_FIELDS has results"]
    return _pupil_focus_summary(ctx, rows)


def _focus_point(R, rc, fits, ks, dz0, f, s, path, par):
    """One reconstruction with the pupil shifted by s µm: refocuses and refits the particles ks and saves the result."""
    t0 = time.time()
    cr = replace(R["cr"], cls_focus_dz_max_um=float(max(R["cr"].cls_focus_dz_max_um, 2 * abs(dz0) + 15.0)))
    ax, ay, a45 = (float(a) for a in R["geo0"].aberr_um)
    geo = replace(R["geo0"], aberr_um=(ax + s, ay + s, a45))
    print(f"    shift {s:+.1f} µm: pupil (Δz_x, Δz_y, Δz_45) = ({ax + s:.1f}, {ay + s:.1f}, {a45:.1f}) µm; "
          f"reconstructing…", flush=True)
    rec = reconstruct_dataset(R["stack"], cr, leds=R["us"], geo=geo)
    pred = predict_leds(rec, R["stack"], R["ret"], cr)
    obj, dx = rec["obj"], float(rec["dx_hr_um"])
    dzf = np.asarray(rc.get("dz_focus_um", np.zeros(len(rc["y_um"]))), float).copy()
    for k in ks:                                                # digital refocus in THIS reconstruction
        try:
            dzf[k] = refocus(obj, rc["y_um"][k] / dx, rc["x_um"][k] / dx, float(fits["R_um"][k]), dx, cr)
        except Exception as e:
            print(f"      (particle {k}: could not be refocused: {e!r})", flush=True)
    part = _sweep_particles(rec, dict(rc={**rc, "dz_focus_um": dzf}, k=ks), cr, par)
    # one point_*.npz file per pupil shift
    out = dict(f=f, pupil_shift_um=s, dz_median_pipeline=dz0, aberr_um=np.array(geo.aberr_um, float),
               chi2_ret=np.asarray(pred["chi2r_fitted"], float), dz_focus=dzf[ks], k=np.asarray(ks),
               conjugated=bool(rec["sign"]["conjugated_at_end"]), t_min=(time.time() - t0) / 60,
               **{f"p_{c}": np.asarray(v, float) for c, v in part.items()})
    np.savez(path, **out)
    print(f"    done in {out['t_min']:.1f} min: median Δz = {np.nanmedian(out['p_dz_um']):+.1f} µm, Δn̂ = "
          f"{np.nanmedian(out['p_dn']):.4f}, R̂ = {np.nanmedian(out['p_R_um']):.3f} µm", flush=True)
    del rec, obj, pred
    gc.collect()
    return out


def _pupil_focus_summary(ctx, rows):
    """Median Δz, Δn̂ and R̂ against the pupil shift; figure Q1 and text."""
    _style()
    rng = np.random.default_rng(SEED)
    L = ["FOCUS IN THE PUPIL (isotropic pupil defocus shifted by f·median(Δz)/n_medium; same particles, "
         "refocused and refitted in each reconstruction):"]
    fig, axs = plt.subplots(len(rows), 3, figsize=(7.0, 2.2 * len(rows)), squeeze=False)
    for i, row in enumerate(rows):
        res, fits, ks = row["res"], row["fits"], row["ks"]
        fs = sorted(res)
        L.append(f"  {row['name']}: {len(ks)} particles; in the pipeline median Δz = {row['dz0']:+.1f} µm, Δn̂ = "
                 f"{np.nanmedian(np.asarray(fits['dn'], float)[ks]):.4f}, R̂ = "
                 f"{np.nanmedian(np.asarray(fits['R_um'], float)[ks]):.3f} µm")
        base = res.get(0.0)
        for f in fs:
            p = res[f]
            ok = np.isfinite(p["p_R_um"]) & np.isfinite(p["p_dn"])
            at_bound = int(np.sum((np.nan_to_num(p["p_flag"]).astype(int) & 2) > 0))
            mz, ciz = _boot_median(p["p_dz_um"][ok], rng)
            md, cid = _boot_median(p["p_dn"][ok], rng)
            mr, cir = _boot_median(p["p_R_um"][ok], rng)
            inv = np.nanmedian(p["p_opd_um"]) < 0
            line = (f"    pupil {float(p['pupil_shift_um']):+6.1f} µm: Δz {mz:+6.1f} [{ciz[0]:+.1f}, {ciz[1]:+.1f}] µm | Δn̂ {md:.4f} "
                    f"[{cid[0]:.4f}, {cid[1]:.4f}] | R̂ {mr:.3f} [{cir[0]:.3f}, {cir[1]:.3f}] µm | sphere χ²_red "
                    f"{np.nanmedian(p['p_chi2_red']):.1f} | held-out χ² {np.nanmedian(p['chi2_ret']):.2f} | n {int(ok.sum())}"
                    f" ({at_bound} at the Δz bound){' | INVERTED PHASE' if inv else ''} | {float(p['t_min']):.0f} min")
            if base is not None and f != 0.0:
                both = ok & np.isfinite(base["p_R_um"]) & np.isfinite(base["p_dn"])
                if both.sum() >= 3:
                    dR, _ = _boot_median(100 * (p["p_R_um"][both] / base["p_R_um"][both] - 1), rng)
                    dd, cidd = _boot_median(p["p_dn"][both] - base["p_dn"][both], rng)
                    line += f"\n        pairs with shift 0 ({int(both.sum())}): ΔR̂ {dR:+.1f} %, ΔΔn̂ {dd:+.4f} [{cidd[0]:+.4f}, {cidd[1]:+.4f}]"
            L.append(line)
        closest = [(abs(np.nanmedian(res[f]["p_dz_um"])), f) for f in fs
                   if f != 0.0 and np.isfinite(np.nanmedian(res[f]["p_dz_um"]))]
        if closest:
            _, fbest = min(closest)
            L.append(f"    → the shift that brings Δz closest to 0 is {float(res[fbest]['pupil_shift_um']):+.1f} µm (f = {fbest:+.1f})")
        # one row per field: Δz, Δn̂ and R̂ of each particle against the pupil shift
        xs = [float(res[f]["pupil_shift_um"]) for f in fs]
        w = 0.12 * (max(xs) - min(xs) if len(xs) > 1 else 1.0)
        for j, (c, lab) in enumerate((("p_dz_um", "particle Δz [µm]"), ("p_dn", "Δn̂"), ("p_R_um", "R̂ [µm]"))):
            a = axs[i, j]
            for f, x in zip(fs, xs):
                v = np.asarray(res[f][c], float)
                v = v[np.isfinite(v)]
                a.plot(x + rng.uniform(-w / 3, w / 3, len(v)), v, "o", ms=2, color=BLUE, alpha=0.5, mew=0)
                if len(v):
                    a.plot([x - w / 2, x + w / 2], [np.median(v)] * 2, color=BLACK, lw=1.4)
            if c == "p_dz_um":
                a.axhline(0, color=GREY, lw=0.6)
            if c == "p_dn" and FOCUS_DN_REFERENCE is not None:
                a.axhline(FOCUS_DN_REFERENCE, color=ORANGE, lw=0.8, ls="--", label=f"linked fit, all fields ({FOCUS_DN_REFERENCE})")
                a.legend(loc="best")
            a.set(xlabel="shift of the pupil defocus [µm]" if i == len(rows) - 1 else "", ylabel=lab)
            a.set_xticks(xs)
            a.set_xticklabels([f"{x:+.1f}" for x in xs])
            if j == 0:
                a.set_title(row["name"], loc="left", fontsize=8)
    fig.tight_layout()
    _save(fig, ctx["out"], "Q1_pupil_focus")
    return L


# =====================================================================================================================
# TASK "transfer"
#   What it does: runs the whole 'multi' (without checkerboard) calibrating geometry and pupil on TRANSFER_FIELD instead
#                 of med1, and compares every particle with the original calibration.
#   Output:       T1_transfer. The new run goes to the sibling folder <RES>_calibrated_on_<field>.
# =====================================================================================================================
def task_transfer(ctx):
    """Task 'transfer': reruns 'multi' calibrated on TRANSFER_FIELD instead of med1 and compares the particles; T1."""
    field = TRANSFER_FIELD
    if field not in ctx["names"]:
        return [f"TRANSFER: {field} is not among the fields {ctx['names']}"]
    base_t = ctx["base"] + f"_calibrated_on_{field}"
    print(f"\n== transfer: full 'multi' calibrating on {field} → {base_t} (no checkerboard; long)", flush=True)
    cfg_t = replace(ctx["cfg"], multi_calibration=field, results_dir=base_t, multi_checkerboard="none")
    os.makedirs(base_t, exist_ok=True)
    try:
        run_multi(cfg_t)
    except Exception as e:
        traceback.print_exc()
        print(f"  the transfer 'multi' failed ({e!r}); comparing whatever there is", flush=True)
    return _transfer_summary(ctx, base_t, field)


def _transfer_summary(ctx, base_t, field):
    """Nearest-neighbour comparison of particles between the two calibrations (< 1.5 µm, not one-to-one); figure T1 and text."""
    rng = np.random.default_rng(SEED)
    ctx_t = dict(ctx, dm=os.path.join(base_t, "2_fields"))
    rows, pairs = [], []
    for n in ctx["names"]:
        try:
            a1, i1 = _selected(ctx, n)
            a2, i2 = _selected(ctx_t, n)
        except (OSError, KeyError, ValueError):
            continue
        y1, x1 = np.asarray(a1["y0_um"], float)[i1], np.asarray(a1["x0_um"], float)[i1]
        y2, x2 = np.asarray(a2["y0_um"], float)[i2], np.asarray(a2["x0_um"], float)[i2]
        R1, R2 = np.asarray(a1["R_um"], float)[i1], np.asarray(a2["R_um"], float)[i2]
        n1, n2 = np.asarray(a1["dn"], float)[i1], np.asarray(a2["dn"], float)[i2]
        for k in range(len(i1)):                                   # the same particle: the closest one, within 1.5 µm
            dd = np.hypot(y2 - y1[k], x2 - x1[k])
            if len(dd) and dd.min() < 1.5:
                j = int(np.argmin(dd))
                pairs.append((n, R1[k], R2[j], n1[k], n2[j]))
        rows.append((n, np.median(R1), np.median(R2), len(i1), len(i2)))
    if not rows:
        return ["TRANSFER: no results of the recalibrated run yet"]
    P = np.array([p[1:] for p in pairs], float) if pairs else np.zeros((0, 4))
    _style()
    col = _field_colours(ctx["names"])
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.6))
    a = ax[0]
    for n, m1, m2, _, _ in rows:
        a.plot(m1, m2, "o", ms=4, color=col[n], label=n)
    lim = [min(min(r[1], r[2]) for r in rows) * 0.95, max(max(r[1], r[2]) for r in rows) * 1.05]
    a.plot(lim, lim, color=GREY, lw=0.6, ls=":")
    a.set(xlabel=f"median R̂, calibrated on {ctx['cal']} [µm]", ylabel=f"median R̂, calibrated on {field} [µm]")
    a.set_title("(a) per field of view")
    a.legend(fontsize=5.5, ncol=2)
    b = ax[1]
    if len(P):
        dR = P[:, 1] - P[:, 0]
        b.hist(dR[np.abs(dR) < 1.5], 40, color=BLUE, alpha=0.7)
        b.set_title(f"(b) same particle, two calibrations (N = {len(P)})")
    b.set(xlabel=f"R̂({field} cal.) − R̂({ctx['cal']} cal.) [µm]", ylabel="counts")
    fig.tight_layout()
    _save(fig, ctx["out"], "T1_transfer")
    L = [f"TRANSFER (calibration on {field} against the original one):"]
    for n, m1, m2, k1, k2 in rows:
        L.append(f"   {n}: median R̂ {m1:.3f} → {m2:.3f} µm ({100 * (m2 / m1 - 1):+.1f} %), particles {k1} → {k2}")
    if len(P):
        dR, ddn = P[:, 1] - P[:, 0], P[:, 3] - P[:, 2]
        m, ci = _boot_median(dR, rng)
        L.append(f"   {len(P)} matched particles: median ΔR̂ {m:+.3f} µm [{ci[0]:+.3f}, {ci[1]:+.3f}], robust σ "
                 f"{_mad(dR):.3f} µm; median ΔΔn̂ {np.median(ddn):+.4f}")
    return L


TASK_FUNCTIONS = dict(pairs=task_pairs, per_field_calibration=task_per_field_calibration, linked_fit=task_linked_fit,
                      colours=task_colours, sweep_cost=task_sweep_cost, pupil_focus=task_pupil_focus,
                      transfer=task_transfer)


def run_paper_extra():
    """Mode 'paper_extra': runs the tasks in TASKS in order; one failing task does not stop the rest. Writes report_paper_extra.txt."""
    unknown = [t for t in TASKS if t not in TASK_FUNCTIONS]
    if unknown:
        raise ValueError(f"unknown tasks {unknown}; available: {list(TASK_FUNCTIONS)}")
    t_start = time.time()
    ctx = _context()
    print(f"== paper_extra: {len(ctx['names'])} fields ({', '.join(ctx['names'])}); output in {ctx['out']}\n"
          f"   script: {os.path.abspath(__file__) if '__file__' in globals() else 'interactive'}; tasks: {', '.join(TASKS)}", flush=True)
    text = []
    for t in TASKS:
        try:
            L = TASK_FUNCTIONS[t](ctx)
        except Exception as e:
            traceback.print_exc()
            L = [f"{t}: FAILED ({e!r})"]
            print(f"\n  ✗ {t} failed ({e!r}); moving on to the next one", flush=True)
        text += L + [""]
        # each task has its own report; the general one collects those of EVERY task ever run
        _write_text(os.path.join(ctx["out"], f"report_{t}.txt"), "\n".join(L))
        parts = []
        for x in TASK_FUNCTIONS:
            q = os.path.join(ctx["out"], f"report_{x}.txt")
            if os.path.exists(q):
                with open(q, encoding="utf-8") as f:
                    parts.append(f.read())
        _write_text(os.path.join(ctx["out"], "report_paper_extra.txt"), "\n\n".join(parts))
    print("\n" + "\n".join(text))
    print(f"\n== done in {(time.time() - t_start) / 60:.1f} min; report: {os.path.join(ctx['out'], 'report_paper_extra.txt')}")



# %% [markdown]
# ## Main execution
# The mode is chosen with the environment variable `FPM_MODE` (set from `LOCAL_MODE` in the configuration block at the
# top):
# - **`multi`** (default): every field in the data folder, with the three stages of §12b. If the folder is already a
#   single field, only that one is run.

# - `full_run`: a single field (`data_path`) with the full pipeline, the gate and the figures; report in
#   `<results_dir>/report.txt`.

# - `sweep` / `sweep_figures`: χ² envelopes over the height, and sensitivity (§12c).

# - `all`: `multi` and then `sweep` (to leave it running all day).

# - `general_figures`: redoes ONLY figures M9-M14 of the general analysis from the results already saved (seconds; see
#   LOCAL_MODE).

# - `multiexp`: compares a single exposure time per LED against HDR fusion on synthetic set B (§10 v).

# - `simulate`: checks the simulator and regenerates the synthetic sets A, B and A2 in `<results_dir>/sim`.

# - `fig1b`: Fig. 1(b) of the paper (§12d).

# - `paper_extra`: the paper analyses of §14 (tasks chosen in `TASKS`).

# - `set`, `calibration` and `gate`: used internally by the child processes of §12b (do not call them by hand).

# With the local configuration, F5 in Spyder is enough: it runs the mode set in `LOCAL_MODE` with the parameters of
# `LOCAL_SETTINGS` (both at the top of the file).

# %%
if __name__ == "__main__":
    run_mode = os.environ.get("FPM_MODE", "multi")                    # mode (default 'multi')
    if run_mode == "set":                                             # child process of §12b: one field
        _task_set(json.loads(os.environ["FPM_TASK"]))
    elif run_mode == "gate":                                          # child process of §12b: synthetic gate
        _task_gate(json.loads(os.environ["FPM_TASK"]))
    elif run_mode == "calibration":                                   # child process of §12b: shared calibration (stage 1)
        _task_calibration(json.loads(os.environ["FPM_TASK"]))
    elif run_mode == "selftest":                                      # forward-model checks of the simulator (seconds)
        check = sim_verify()
        print("\n".join(f"  {k}: {v}" for k, v in check.items()))
        print("SELFTEST", "PASSED" if check["OK"] else "FAILED", flush=True)
        sys.exit(0 if check["OK"] else 1)
    elif run_mode not in MODES:
        raise ValueError(f"unknown mode {run_mode!r}; available: {', '.join(MODES)}")
    else:
        cfg = replace(Config(), **LOCAL_SETTINGS)            # LOCAL CONFIGURATION block (top of the file)
        os.makedirs(cfg.results_dir, exist_ok=True)            # creates the results folder
        _json_dump(_provenance(cfg, run_mode), os.path.join(cfg.results_dir, f"provenance_{run_mode}.json"), indent=1, default=str)
        if run_mode == "multiexp":                                    # multi-exposure test
            me = multiexposure(cfg)                             # runs it
            # and saves the result
            _json_dump(me, os.path.join(cfg.results_dir, "multiexposure.json"), indent=1, default=float)
        elif run_mode == "simulate":                                   # simulator
            print("simulator self-check:", sim_verify())                  # checks it
            d = os.path.join(cfg.results_dir, "sim")           # folder of the synthetic sets
            # set A
            sim_generate(SimCfg(n_lr=cfg.val_sim_n_lr, n_spheres=cfg.val_sim_n_spheres, seed=cfg.val_sim_seed), os.path.join(d, "A"), "L")
            # set B
            sim_generate(SimCfg(n_lr=cfg.val_sim_n_lr, n_spheres=cfg.val_sim_n_spheres, n_frames=2, rings_2t=(0,), seed=cfg.val_simB_seed),
                        os.path.join(d, "B", "capture_sim"), "P")
            sim_generate(SimCfg(**SIM_A2), os.path.join(d, "A2"), "L")  # set A2
        elif run_mode == "general_figures":                           # only figures M9-M14, from saved results
            extra = redo_general_figures(cfg)
            print(f"\nFigures in {extra['dir']} (M9-M14) and no_fit.csv; "
                  f"summary in {os.path.join(os.path.dirname(extra['dir']), 'report_general_figures.txt')}")
        elif run_mode == "fig1b":                                     # Fig. 1(b) of the paper (§12d)
            fig1b_raw_spectrum(cfg)
        elif run_mode in ("sweep", "sweep_figures"):              # χ² envelopes and sensitivity (§12c)
            run_sweep(cfg, figures_only=(run_mode == "sweep_figures"))
        elif run_mode == "full_run":                                  # a single field (folder `data_path`)
            if not cfg.data_path:
                raise ValueError("full_run needs the folder of one field: pass it with --data or in the environment variable FPM_DATA")
            result_dict = run_pipeline(cfg)                               # full pipeline
            text_report = report_text(result_dict)                      # report
            print(text_report)                                          # to the console
            Path(cfg.results_dir, "report.txt").write_text(text_report, encoding="utf-8")  # and to a file
        elif run_mode == "all":                                      # 'multi' and then 'sweep' (to leave it running)
            t_all = time.time()
            try:
                multi = run_multi(cfg)                         # three stages of §12b
                print(multi["text_report"])
            except Exception as e:                                # the sweep is attempted anyway (calibrates only if needed)
                traceback.print_exc()
                print(f"\n  ✗ 'multi' failed ({e!r}); going on with the sweep anyway", flush=True)
            print(f"\n== 'multi' finished in {(time.time() - t_all) / 3600:.2f} h; now the SWEEP (§12c)", flush=True)
            run_sweep(cfg)
            print(f"\n== ALL finished in {(time.time() - t_all) / 3600:.2f} h.\n1) {os.path.join(cfg.results_dir, '1_calibration')}"
                  f"\n2) {os.path.join(cfg.results_dir, '2_fields')}\n3) {os.path.join(cfg.results_dir, '3_general')}"
                  f"\n4) sweep: {os.path.join(cfg.results_dir, _sweep_params()['folder_name'])} (sweep_report.txt, figs/B1 and B2)", flush=True)
        elif run_mode == "paper_extra":                                # extra analyses of the paper (§14)
            run_paper_extra()
        else:                                                     # 'multi': several fields (or one) in parallel
            multi = run_multi(cfg)                             # three stages of §12b
            print(multi["text_report"])                                 # general report
            # where everything ended up
            print(f"\n1) Shared calibration: {multi['calibration']} (report_calibration.txt, figs/F1 F2 F3 F5 F9 F13)"
                  f"\n2) Each field: {os.path.join(multi['base'], '2_fields')} (report_medN.txt and figs/medN_*.png of each one)"
                  f"\n3) General analysis: {multi['dir']} (report_general.txt, figs/M0-M14, sets.csv, particles.csv)")
            show_figures(multi["base"], [r["name"] for r in multi["sets"]],   # those of each field were already shown on finishing
                            per_field=("F8_histograms", "F14_radius_height", "F11_region_profile") if cfg.multi_show_on_finish else
                            ("F4_reconstruction", "F6_detection", "F12_fits", "F8_histograms", "F14_radius_height", "F11_region_profile"))

# %%

# ## Papers used by the code: what is taken from each one and where
# The abbreviations (B16, E18, …) are the ones used in the comments. Only what the code actually uses is listed. The
# reconstruction algorithms (Fpie, EPRY, E18 calibration, gradient descent) are implemented by fpm-rs: this file
# configures and calls them. They are in the project folder: Z13, T14, E18, B16 (and B15, which this code does not use).
#
# ### FPM reconstruction (§5)
# - **Z13** Zheng, Horstmeyer, Yang, *Wide-field, high-resolution Fourier ptychographic microscopy*, Nat. Photon. 7, 739
#   (2013). What is taken: the FPM principle (each LED shifts the object spectrum and the sub-apertures are stitched
#   together in Fourier space to form the synthetic aperture), which is what fpm-rs solves; and the per-tile pose shift
#   that corrects the curvature of the illumination. Where: `reconstruct_dataset`, `_tile_center_m` and `tile_shift`
#   (off: f = 0).
# - **T14** Tian, Li, Ramchandran, Waller, *Multiplexed coded illumination for Fourier Ptychography with an LED array
#   microscope*, Biomed. Opt. Express 5, 2376 (2014). What is taken: (i) the forward model of the intensity of each LED
#   (Eq. 2), which the simulator reproduces; (ii) the tiling of the field so that the plane-wave assumption holds in
#   each tile (§2.4); (iii) the background estimate of each dark-field image (Eqs. 4-5). Multiplexed illumination, the
#   main contribution of the paper, is NOT used (one LED is lit at a time). Where: `sim_image_led`, `_tiles` / `tile_px`
#   (off) and `_df_background` with `df_background='subtract'` (the default is 'epry').
# - **M17** Maiden, Johnson, Li, *Further improvements to the ptychographical iterative engine*, Optica 4, 736 (2017).
#   What is taken: the rPIE object update (regularised step). Where: `fpm.Fpie` in `_reconstruct_tile`, the first
#   `it_fpie` iterations, object only. That the Fpie of fpm-rs is the rPIE of M17 is stated by the code; to be confirmed
#   with the fpm-rs author.
# - **O14** Ou, Zheng, Yang, *Embedded pupil function recovery for Fourier ptychographic microscopy*, Opt. Express 22,
#   4960 (2014). What is taken: EPRY, the simultaneous recovery of object and pupil (Eqs. 3-4), with the pupil step α
#   normalised by |O|²max. Where: `fpm.Epry` in `_reconstruct_tile` (`it_epry`, `epry_pupil_step`). The uniform
#   dark-field background and the per-frame gains that EPRY also estimates are additions of fpm-rs, not of the paper.
# - **B16** Bian et al., *Fourier ptychographic reconstruction using Poisson maximum likelihood and truncated Wirtinger
#   gradient*, Sci. Rep. 6, 27384 (2016). What is taken: the Poisson likelihood cost function (Eq. 1) and the truncated
#   gradient (Eqs. 8-12), which at each iteration discards the measurements with outlying residuals (threshold α_h).
#   Where: `GradientDescent(loss_type="poisson_nll", poisson_truncation_threshold=gd_truncation)` in
#   `_reconstruct_tile`. **Off by default** (`use_gd=False`). fpm-rs applies the truncation per batch, not exactly as in
#   the paper.
# - **E18** Eckert, Phillips, Waller, *Efficient illumination angle self-calibration in Fourier ptychography*, Appl.
#   Opt. 57, 5434 (2018). What is taken: the self-calibration of the illumination angles (Eqs. 3-6). The spectrum of
#   each bright-field image shows a circle: its centre gives the k vector of the LED and its radius gives the NA. The k
#   vectors of all LEDs are used to fit the pose of the array (translation, height and rotation). Where:
#   `fpm.BrightfieldCircleInitializer` in `_calibrate`; it also decides the camera ↔ array orientation in
#   `prepare_geometry`.
# - **Y15** Yeh et al., *Experimental robustness of Fourier ptychography phase retrieval algorithms*, Opt. Express 23,
#   33214 (2015). What is taken: the amplitude weight of each frame, w = 4⟨I⟩/Var(I) (the variance of the amplitude √I
#   is Var(I)/4I). Where: `_weights` (§4). Used only by the B16 gradient descent, which is off.
# - **Dong et al.**, *Sparsely sampled Fourier ptychography*, Opt. Express 22, 5455 (2014). What is taken: the criterion
#   of minimum overlap between the pupils of neighbouring LEDs (≳ 35-40 %). Where: check `overlap_k` of
#   `consistency_checks` (`val_overlap_k_min`). The value comes from the original comment in the code: it should be
#   checked against the paper.
#
# ### Camera and exposure fusion (§3, §4)
# - **EMVA** EMVA 1288 Release 4.0 (2021), camera characterisation standard. What is taken: the linear noise model σ²_y
#   = σ0² + σ_q² + K(μ_y − μ_d) (Eq. 14), the temporal variance with flicker correction (Eq. 18), the range of the noise
#   curve (§6.6), linearity (§6.9, Eqs. 58-63) and the detection of defective pixels. Where: `characterize_sensor`. Own
#   additions (not from EMVA): with a single frame per LED, the variance is measured at frequencies outside the object
#   band, and the uncertainties of K and σ0² are inflated by √χ²_red.
# - **S93** Snyder, Hammoud, White, *Image recovery from data acquired with a charge-coupled-device camera*, JOSA A 10,
#   1014 (1993). What is taken: the camera noise model as Poisson (shot) + Gaussian (read), Var(y) = K·μ + σ0². Where:
#   `fuse` and the coefficients c1, c0 of `preprocess`.
# - **G10** Granados et al., *Optimal HDR reconstruction with linear digital cameras*, CVPR (2010). What is taken: the
#   inverse-variance fusion of exposures, with the variance evaluated at the estimate (not at the datum) and iterated.
#   Where: `fuse`. It has no effect on the 11-13 data: each LED has a single exposure time.
#
# ### Detection (§7)
# - **K23** Kirillov et al., *Segment Anything*, ICCV (2023). What is taken: only the idea of the "stability score" (§4,
#   App. B): a mask is reliable if it changes little when its threshold is moved by ±δ; here it is measured as the area
#   ratio |C(f+δ)|/|C(f−δ)|. The SAM model is not used. Where: `_masks` (v1, as a filter) and `detect_particles` (v2, as
#   a descriptor).
#
# ### Particle model (§8) and propagation
# - **M18** Müller, Schürmann, Girardo, Cojoc, Guck, *Accurate evaluation of size and refractive index for spherical
#   objects in quantitative phase imaging*, Opt. Express 26, 10729 (2018). What is taken: the PROJECTION model of the
#   phase of a sphere, φ(r) = (4π/λ)Δn√(R² − r²), valid for low-contrast spheres (the paper compares it with the Rytov
#   and Mie models, which are not used here). Where: `_sphere_field` (fit), R_V in `_fit_task`, `sim_build_object`.
# - **Goodman**, *Introduction to Fourier Optics*, 4th ed. What is taken: the angular-spectrum propagator, H =
#   exp[2πiΔz(k_z − n/λ)], and the paraxial defocus of the pupil, phase −πλΔz·q². Where: `_propagate`, `refocus`,
#   `_sphere_field`, the astigmatic pupil of `_model` and the simulator.
# - **R15** Rinehart et al., BOE (2015). The code cites it for fitting a residual defocus Δz, but **the citation is not
#   verified** (it was already marked as such): the paper must be confirmed or the reference removed.
#
# ### Statistics and validation (§9, §10, §12b)
# - **IH93** Iglewicz & Hoaglin, *How to Detect and Handle Outliers* (1993). What is taken: the modified z-score M =
#   0.6745(x − median)/MAD with cutoff 3.5. Where: `statistics`, applied to ln χ²_red.
# - **FRC between halves** (`_frc`, F10). The code cites **vHS05** van Heel & Schatz, J. Struct. Biol. 151, 250 (2005)
#   for the 1/7 threshold, but that fixed threshold (≈ 0.143) is from **Rosenthal & Henderson**, J. Mol. Biol. 333, 721
#   (2003); van Heel & Schatz criticise fixed thresholds and propose the ½-bit criterion. The citation must be corrected
#   (the computation does not change).
# - **DL86** DerSimonian & Laird, Control. Clin. Trials 7, 177 (1986): random-effects model, τ² = max(0, (Q − dof)/C).
#   Where: `_meta_analysis` (statistics of the statistics, M8).
# - **HT02** Higgins & Thompson, Stat. Med. 21, 1539 (2002): I² = (Q − dof)/Q, the fraction of the variation between
#   fields not explained by measurement error. Where: `_meta_analysis`.
# - **KW52** Kruskal & Wallis, JASA 47, 583 (1952) and **SS87** Scholz & Stephens, JASA 82, 918 (1987): non-parametric
#   tests that the distributions of R (and of Δn) are the same in every field (Kruskal-Wallis and k-sample
#   Anderson-Darling, via scipy). Where: `aggregate`.
# - **CE54** Clark & Evans, Ecology 35, 445 (1954) and **D78** Donnelly, in *Simulation Methods in Archaeology*
#   (Cambridge UP, 1978): index R_CE = d̄_nn/E[d̄_nn] (mean nearest-neighbour distance over its expectation) to tell
#   clustered, random and evenly spread particles apart, with Donnelly's edge correction for E and Var. Where:
#   `clark_evans`.
# - **DH97** Davison & Hinkley, *Bootstrap Methods and their Application* (1997) §3.8: two-level bootstrap (fields and,
#   within each one, particles). Where: `_hierarchical_bootstrap`.

