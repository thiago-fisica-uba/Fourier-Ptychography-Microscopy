"""Simulations of the Fourier ptychographic microscope (FPM) and of the particle sizing done with it.

One program with every simulated study of the project. The reconstruction is always fpm-rs (H. E. Grecco); where the
question is "what would the measurement chain return", the simulated images go through the very same functions as the
measured ones (``analysis/fpm_pipeline.py``: ``reconstruct_dataset``, ``classify``, ``fit_particles``).

    S1  forward model and reconstruction sanity: solvers, convergence, resolution
    S2  acquisition design: LED pitch, array height, grid size, point and 3 mm LEDs
    S3  camera noise: EMVA model, photon transfer, effect of each noise term on phase and radius
    S4  self-calibration of the LED-array geometry from the bright-field circles
    S5  the same spheres in red, green and blue
    S6  accuracy of the fitted radius: spheres of known radius through the whole chain
    S7  sensitivity of the radius to a wrong calibration (digital twin of the experiment)
    S8  projection approximation against a multi-slice beam-propagation sphere
    S9  which setting of the reconstruction biases the radius
    S10 how that bias depends on the size of the crop, the number of spheres and the iterations

Usage
    python fpm_simulations.py --list
    python fpm_simulations.py S1 S8 --size quick --out results
    python fpm_simulations.py S7 --size full --out results --shard 0/4     # one of four processes
    python fpm_simulations.py S7 --size full --out results --summary       # tables and figures from the saved units

S2 to S10 are made of units saved one by one: a run that stops goes on where it was. S1 has none and runs only in shard 0.

Units: micrometres at the sample, millimetres for the LED array, 1/um for spatial frequencies, radians for phases.
Coordinates: x runs along image columns and y along rows; the origin is the low-resolution pixel n/2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import fpm_rs as fpm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft as sfft
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import fpm_pipeline as pipe

# =====================================================================================================================
# 1. Constants
# =====================================================================================================================
# Step of each wrong-calibration case of S7; the measured study uses the same names and the same steps.
PERTURBATIONS: dict[str, float] = {
    "h": 2.0,  # height of the LED array [mm]
    "shift": 0.5,  # lateral shift of the array, applied to x and y together [mm]
    "rot": 0.5,  # rotation of the array about the optical axis [deg]
    "na": 0.002,  # numerical aperture of the objective
    "astig": 1.0 / 3.0,  # relative change of the astigmatism; the mean defocus of the pupil is kept
    "defocus": 20.0,  # mean defocus of the pupil [um]; the astigmatism is kept
}
EPRY_CASES: dict[str, int] = {"it30": 30, "it60": 60, "it200": 200}  # fixed number of EPRY iterations, no early stop
NULL_FRACTION = 0.05  # fraction of the LEDs left out at random in null1 and null2 (never a bright-field one)
S7_CASES: tuple[str, ...] = (
    "base",
    "repeat1",
    "null1",
    "null2",
    "h-",
    "h+",
    "shift-",
    "shift+",
    "rot-",
    "rot+",
    "na-",
    "na+",
    "astig-",
    "astig+",
    "defocus-",
    "defocus+",
    "no_astig",
    "no_pupil",
    "recalibrated",
    "mirrored",
    *EPRY_CASES,
    "half_A",
    "half_B",
)


@dataclass(frozen=True)
class Solver:
    """fpm-rs solver: ``fpie`` iterations of the object alone, then exactly ``epry`` iterations of EPRY (object, uniform
    dark-field backgrounds and, if ``recover_pupil``, the pupil). The pupil is kept at its calibrated value by default:
    switching its refinement off removes a bias of the radius that grows with the iterations (S9; its cause is not
    proven). No early stop: a rule that watches the cost stops at a
    different iteration in each reconstruction, and the radius depends on that iteration (S9)."""

    fpie: int = 30
    epry: int = 60
    pupil_step: float = 0.1
    recover_pupil: bool = False
    recover_gains: bool = False

    def __call__(
        self,
        intensity: np.ndarray,
        masks: np.ndarray,
        _weights: object,
        model: fpm.ImagePlaneModel,
        cfg: pipe.Config,
        name: str,
    ) -> dict:
        """Same arguments and result as ``_reconstruct_tile`` of the pipeline, to be passed as its ``solver``."""
        problem = fpm.ReconstructionProblem(intensity, model, masks=masks, name=name)
        with tempfile.TemporaryDirectory() as folder:
            result = fpm.Fpie(iterations=self.fpie).run(
                problem, callbacks=[fpm.CheckpointEvery(self.fpie, Path(folder))]
            )
            if self.epry:
                result = fpm.Epry(
                    iterations=self.fpie + self.epry,
                    pupil_step=self.pupil_step,
                    recover_pupil=self.recover_pupil,
                    recover_frame_gains=self.recover_gains,
                    gain_bounds=cfg.frame_gain_bounds,
                    recover_background=True,
                ).run(problem, resume_from=fpm.ReconstructionCheckpoint.load(max(Path(folder).iterdir())))
        gains, background = result.recovered_frame_gains, result.recovered_background
        n = len(intensity)
        return {
            "obj": result.object,
            "pupil": result.recovered_pupil,
            "frame_gains": np.ones(n) if gains is None else gains,
            "backgrounds": None if background is None else np.asarray(background).reshape(n, -1).mean(1),
            "cost_trace": result.trace,
            "it": self.fpie + self.epry,
            "it_epry": self.fpie + self.epry,
            "plateau": False,
            "truncated": None,
        }


SOLVER = Solver()  # used by every study that reconstructs, unless it varies the solver


# =====================================================================================================================
# 2. The simulated instrument and its scenes
# =====================================================================================================================
@dataclass(frozen=True)
class Twin:
    """The simulated experiment. Defaults: the red data set of the paper (calibration and camera characterisation)."""

    n_lr: int = 200  # side of the camera crop [px] (measured fields: 400)
    wavelength_um: float = 0.630
    na: float = 0.0724
    pixel_um: float = 1.28  # camera pixel at the sample
    h_mm: float = 97.3  # LED array to sample
    pitch_mm: float = 6.0
    grid: int = 21  # LEDs per side
    tx_mm: float = 0.05
    ty_mm: float = -0.10
    rot_deg: float = 0.75
    aberration_um: tuple[float, float, float] = (110.0, 36.0, -9.0)  # pupil defocus (dzx, dzy, dz45)
    n_medium: float = 1.478  # DMSO
    led_size_mm: float = 0.5  # emitting square, led_sub x led_sub incoherent points
    led_sub: int = 2
    led_scatter: float = 0.07  # relative spread of the LED brightness (flat fields of the data)
    stray: float = 5e-5  # uniform stray light relative to the axial bright field
    noise: tuple[str, ...] = ("shot", "read", "adc")  # camera effects: these and "pattern" (uncorrected fixed pattern)
    signal_dn_ms: float = 118.7  # axial bright field without sample [DN/ms]
    gain_dn_e: float = 0.286  # K [DN/e-]
    read_dn2: float = 3.63  # sigma0^2 [DN^2]
    offset_dn: float = 189.0
    full_scale_dn: float = 4095.0  # 12 bits
    prnu: float = 0.0016  # relative spread of the pixel gain
    dsnu_dn: float = 0.7  # spread of the pixel offset [DN]
    flat_field: str = "none"  # LEDs whose true brightness is divided out: "none", "bright field" or "all"
    exposures_ms: tuple[float, ...] = (18.0, 116.0, 396.0, 1025.0)
    exposure_rings: tuple[float, ...] = (1.2, 1.5, 2.5)  # distance to the axis [LED steps] where the exposure changes
    oversampling: int = 5  # simulated object pixel = pixel_um / oversampling
    margin_px: int = 64  # margin around the crop, so that the edges do not wrap [px]
    taper_px: int = 48  # width of the cos^2 taper inside that margin [px]


IDEAL = {
    "noise": (),
    "led_size_mm": 0.0,
    "led_sub": 1,
    "led_scatter": 0.0,
    "stray": 0.0,
}  # perfect images: point LEDs, no noise


@dataclass(frozen=True)
class Scene:
    """Isolated spheres on a slowly varying phase background. ``radii_um`` are dealt out in random order."""

    radii_um: tuple[float, ...]
    dn: float = 0.045
    dz_sd_um: float = 1.0  # spread of the sphere heights about the focal plane
    background_rad: float = 0.1  # rms of the background phase
    background_um: float = 40.0  # its correlation length
    gap_um: float = 14.0  # smallest edge-to-edge distance between spheres
    edge_um: float = 16.0  # smallest distance from a centre to the edge of the crop


def led_table(twin: Twin) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row, column, true (x, y) position [mm]) of every LED; the axis LED is (17, 15), as in the measurements."""
    half = twin.grid // 2
    row, col = (
        a.ravel() for a in np.meshgrid(17 + np.arange(-half, half + 1), 15 + np.arange(-half, half + 1), indexing="ij")
    )
    x, y, a = (col - 15) * twin.pitch_mm, (row - 17) * twin.pitch_mm, np.radians(twin.rot_deg)
    xy = np.stack([np.cos(a) * x - np.sin(a) * y + twin.tx_mm, np.sin(a) * x + np.cos(a) * y + twin.ty_mm], 1)
    return row, col, xy


def exposure_ms(twin: Twin, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Exposure of each LED [ms], set by its distance to the axis as in the acquisition program."""
    return np.asarray(twin.exposures_ms)[np.searchsorted(twin.exposure_rings, np.hypot(row - 17, col - 15))]


def sphere_scattering(
    radius_um: float,
    dn: float,
    dz_um: float,
    wavelength_um: float,
    n_medium: float,
    pixel_um: float,
    offset_px: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Relative scattered field t - 1 of one sphere in projection, exp(i 4 pi dn sqrt(R^2 - rho^2) / lambda) - 1, on a
    square patch, after propagating it ``dz_um`` in the medium. ``offset_px`` is the sub-pixel position of the centre."""
    half = int(np.ceil((radius_um + 0.5 * abs(dz_um) + 6.0) / pixel_um))
    sub = (np.arange(3) - 1) / 3.0  # 3 x 3 points per pixel
    y = (np.arange(-half, half + 1)[:, None] + sub - offset_px[0]) * pixel_um
    x = (np.arange(-half, half + 1)[:, None] + sub - offset_px[1]) * pixel_um
    chord = np.sqrt(np.clip(radius_um**2 - y[:, :, None, None] ** 2 - x[None, None] ** 2, 0.0, None))
    q = (np.exp(4j * np.pi * dn / wavelength_um * chord) - 1.0).mean((1, 3))
    if dz_um:
        f = np.fft.fftfreq(2 * half + 1, pixel_um)
        k = n_medium / wavelength_um
        kz = np.sqrt(np.maximum(k**2 - f[:, None] ** 2 - f[None] ** 2, 0.0)) - k
        q = np.fft.ifft2(np.fft.fft2(q) * np.exp(2j * np.pi * dz_um * kz))
    return q


def place_spheres(scene: Scene, field_um: float, rng: np.random.Generator) -> np.ndarray:
    """(n, 4) array x, y, R, dz [um]: random positions, no two spheres closer than ``scene.gap_um`` edge to edge."""
    half, placed = field_um / 2 - scene.edge_um, []
    for radius in rng.permutation(scene.radii_um):
        for _ in range(5000):
            x, y = rng.uniform(-half, half, 2)
            if all(np.hypot(x - p[0], y - p[1]) > radius + p[2] + scene.gap_um for p in placed):
                placed.append((x, y, radius, rng.normal(0.0, scene.dz_sd_um)))
                break
        else:
            raise ValueError(f"{len(scene.radii_um)} spheres do not fit in a {field_um:.0f} um field")
    return np.array(placed)


def build_object(twin: Twin, scene: Scene, spheres: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Complex transmission of the scene on the simulation grid (crop plus margins)."""
    n_lr = twin.n_lr + 2 * twin.margin_px
    n, pixel = n_lr * twin.oversampling, twin.pixel_um / twin.oversampling
    scattered = np.zeros((n, n), complex)
    for x, y, radius, dz, *own in spheres:
        dn = own[0] if own else scene.dn
        i, j = round(y / pixel), round(x / pixel)
        q = sphere_scattering(radius, dn, dz, twin.wavelength_um, twin.n_medium, pixel, (y / pixel - i, x / pixel - j))
        half = q.shape[0] // 2
        scattered[n // 2 + i - half : n // 2 + i + half + 1, n // 2 + j - half : n // 2 + j + half + 1] += q
    phase = ndimage.gaussian_filter(rng.standard_normal((n_lr, n_lr)), scene.background_um / twin.pixel_um)
    phase *= scene.background_rad / phase.std()
    return (1.0 + scattered) * np.exp(1j * ndimage.zoom(phase, twin.oversampling, order=1))


# =====================================================================================================================
# 3. Forward simulator independent of the reconstruction model
# =====================================================================================================================
def pupil_function(
    n: int, pixel_um: float, wavelength_um: float, na: float, aberration_um: Sequence[float]
) -> np.ndarray:
    """Pupil on the FFT grid of an n x n image: disc of radius NA/lambda with the phase
    exp(-i pi lambda (dzx fx^2 + dzy fy^2 + 2 dz45 fx fy)), the parametrisation of the calibration."""
    f = np.fft.fftfreq(n, pixel_um)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    dzx, dzy, dz45 = aberration_um
    return (wavelength_um * np.hypot(fy, fx) < na) * np.exp(
        -1j * np.pi * wavelength_um * (dzx * fx**2 + dzy * fy**2 + 2 * dz45 * fx * fy)
    )


def exact_images(twin: Twin, obj: np.ndarray) -> np.ndarray:
    """Noise-free images (L, n_lr, n_lr) of ``obj`` for every LED, relative to the axial bright field without sample.

    Each point of the emitting square sends an exact spherical wave, evaluated pixel by pixel (fpm-rs assumes one plane
    wave per LED), the points add incoherently and the camera pixel integrates the intensity (sinc MTF). Same physics as
    ``sim_image_led`` of the pipeline, §13, plus the 45 degree astigmatism; the tests compare both."""
    n_lr, s = twin.n_lr + 2 * twin.margin_px, twin.oversampling
    n, pixel = n_lr * s, twin.pixel_um / s
    axis = (np.arange(n) - n / 2) * pixel
    taper = np.ones(n)
    ramp = np.sin((np.arange(twin.taper_px * s) + 0.5) * np.pi / (2 * twin.taper_px * s)) ** 2
    taper[: len(ramp)], taper[-len(ramp) :] = ramp, ramp[::-1]
    tapered = (obj * np.outer(taper, taper)).astype(np.complex64)
    pupil = pupil_function(n_lr, twin.pixel_um, twin.wavelength_um, twin.na, twin.aberration_um).astype(np.complex64)
    band = np.fft.fftfreq(n_lr, 1.0 / n_lr).astype(int) % n  # high-resolution bins inside the camera band
    f = np.fft.fftfreq(n_lr, twin.pixel_um)
    mtf = np.outer(np.sinc(f * twin.pixel_um), np.sinc(f * twin.pixel_um))
    k, h = 2 * np.pi / twin.wavelength_um, twin.h_mm * 1e3
    points = ((np.arange(twin.led_sub) + 0.5) / twin.led_sub - 0.5) * twin.led_size_mm * 1e3
    crop = slice(twin.margin_px, twin.margin_px + twin.n_lr)
    _, _, xy = led_table(twin)
    images = np.empty((len(xy), twin.n_lr, twin.n_lr), np.float32)
    for j, (x_led, y_led) in enumerate(xy * 1e3):
        total = np.zeros((n_lr, n_lr))
        for ys in y_led + points:
            for xs in x_led + points:
                lateral2 = (axis[:, None] - ys) ** 2 + (axis[None] - xs) ** 2
                distance = np.sqrt(h**2 + lateral2)
                centre2 = xs**2 + ys**2
                phase = k * (lateral2 - centre2) / (distance + np.sqrt(h**2 + centre2))  # k (r - r_centre)
                wave = np.exp(1j * phase.astype(np.float32)) * ((h / distance) ** 2).astype(np.float32) * tapered
                spectrum = sfft.fft(sfft.fft(wave, axis=1)[:, band], axis=0)[band] * (pupil / s**2)
                total += np.abs(sfft.ifft2(spectrum)) ** 2
        images[j] = sfft.ifft2(sfft.fft2(total / twin.led_sub**2) * mtf).real[crop, crop]
    return images


def camera_frames(
    twin: Twin, relative: np.ndarray, t_ms: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """(offset-subtracted frames [DN], saturated pixels) of the relative intensities ``relative`` (EMVA 1288 model):
    Poisson electrons times the gain K, Gaussian read noise, rounding and clipping to 12 bits. ``twin.noise`` selects the
    effects; "pattern" adds a fixed gain and offset pattern that is left uncorrected."""
    signal = np.clip(relative, 0, None) * twin.signal_dn_ms * np.asarray(t_ms)[:, None, None]
    offset = np.full(signal.shape[1:], twin.offset_dn)
    if "pattern" in twin.noise:
        signal = signal * (1 + twin.prnu * rng.standard_normal(offset.shape))
        offset = offset + twin.dsnu_dn * rng.standard_normal(offset.shape)
    frames = twin.gain_dn_e * rng.poisson(signal / twin.gain_dn_e) if "shot" in twin.noise else signal
    frames = frames + offset
    if "read" in twin.noise:
        frames = frames + np.sqrt(twin.read_dn2) * rng.standard_normal(signal.shape)
    if "adc" not in twin.noise:
        return frames - twin.offset_dn, np.zeros(signal.shape, bool)
    frames = np.clip(np.round(frames), 0, twin.full_scale_dn)
    return frames - twin.offset_dn, frames >= twin.full_scale_dn


def fall_off(twin: Twin) -> np.ndarray:
    """Brightness of each LED at the sample relative to the axis: cos^4 of its angle, as measured with flat fields."""
    _, _, xy = led_table(twin)
    return (twin.h_mm**2 / (twin.h_mm**2 + (xy**2).sum(1))) ** 2


def acquire(twin: Twin, images: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Measured version of noise-free ``images`` as the pipeline has it after its preprocessing: LEDs of unequal
    brightness, stray light, camera; then divided by exposure and nominal LED brightness."""
    row, col, _ = led_table(twin)
    t_ms = exposure_ms(twin, row, col)
    brightness = 1.0 + twin.led_scatter * np.clip(rng.standard_normal(len(row)), -2.5, 2.5)
    relative = (images + twin.stray * fall_off(twin)[:, None, None]) * brightness[:, None, None]
    frames, saturated = camera_frames(twin, relative, t_ms, rng)
    known = {"none": False, "bright field": bright_field(twin), "all": True}[twin.flat_field]
    scale = twin.signal_dn_ms * t_ms * fall_off(twin) * np.where(known, brightness, 1.0)
    return {"intensity": (frames / scale[:, None, None]).astype(np.float32), "valid": ~saturated}


# =====================================================================================================================
# 4. Bridge to the real-data program: same reconstruction and same estimator
# =====================================================================================================================
def pipeline_config(twin: Twin) -> pipe.Config:
    """Configuration of the real-data program for this instrument, single-threaded (parallelism is by shards)."""
    return pipe.Config(
        lambda_um=twin.wavelength_um,
        na_obj=twin.na,
        led_pitch_mm=twin.pitch_mm,
        h_led_mm=twin.h_mm,
        n_medium=twin.n_medium,
        pixel_cam_um=twin.pixel_um * 2.5,
        magnification=2.5,
        image_orientation=(False, False),
        mirror=True,
        tile_threads=1,
        met_n_threads=1,
    )


def pipeline_stack(twin: Twin, data: dict[str, np.ndarray]) -> pipe.Stack:
    """The simulated acquisition as the ``Stack`` that ``preprocess`` returns for measured images."""
    row, col, _ = led_table(twin)
    t_s = exposure_ms(twin, row, col) * 1e-3
    rate = twin.signal_dn_ms * 1e3 * fall_off(twin)
    ones = np.ones(len(row))
    return pipe.Stack(
        I=data["intensity"],
        mask=data["valid"].astype(np.uint8),
        row=row,
        col=col,
        t_s=t_s,
        a_dn_s=rate,
        c1=twin.gain_dn_e / (rate * t_s),
        c0=(twin.read_dn2 + 1 / 12) / (rate * t_s) ** 2,
        weight=ones,
        background=0 * ones,
        sensor=None,
        dx_um=twin.pixel_um,
    )


def assumed_geometry(twin: Twin, cfg: pipe.Config) -> pipe.Geometry:
    """Calibration that the reconstruction assumes, from the pose, NA and pupil in ``twin``.

    fpm-rs takes k = -p/|p| for a source at p, opposite to exp(i k r) with k = -p/|p| acting on the object from the LED
    side; the pipeline absorbs it by turning the array by 180 degrees (``mirror``), hence -t and rot + pi."""
    row, col, _ = led_table(twin)
    u = pipe._factor_hr(cfg, twin.na * cfg.hr_na_margin, row, col, twin.n_lr)
    return pipe.Geometry(
        na=twin.na,
        t_m=(-twin.tx_mm * 1e-3, -twin.ty_mm * 1e-3, -twin.h_mm * 1e-3),
        rz_rad=float(np.pi + np.radians(twin.rot_deg)),
        image_orientation=(False, False),
        mirror=True,
        u=u,
        diag={},
        aberr_um=tuple(twin.aberration_um),
    )


def bright_field(twin: Twin) -> np.ndarray:
    """LEDs whose direct beam enters the objective."""
    _, _, xy = led_table(twin)
    r2 = (xy**2).sum(1)
    return np.sqrt(r2 / (r2 + twin.h_mm**2)) < twin.na


SPHERE_COLUMNS = ("R_um", "dn", "u_R_um", "u_R_total_um", "chi2", "a_m_um", "opd_free_um", "dz_um", "accepted")


def measure_spheres(rec: dict, spheres: np.ndarray, twin: Twin, cfg: pipe.Config) -> dict[str, np.ndarray]:
    """Detection, digital refocusing, sphere fit and fit-free radius of the pipeline on a reconstruction, matched to the
    true positions (NaN where a sphere is lost). ``accepted``: isolated, converged and inside the acceptance window."""
    obj, dx, na_synth = rec["obj"], float(rec["dx_hr_um"]), float(rec["na_synth"])
    candidates = pipe.classify(obj, pipe.detect_particles(obj, dx, cfg), dx, na_synth, cfg)
    fits = pipe.fit_particles(obj, candidates, dx, na_synth, cfg, coverage=rec["coverage_k"])
    final = pipe.reclassify(candidates, fits, cfg)
    out = {c: np.full(len(spheres), np.nan) for c in SPHERE_COLUMNS}
    side = pipe._patch_side(dx)
    dilation = max(round(twin.wavelength_um / (2 * na_synth) / dx), 1)
    centre = twin.n_lr / 2 * twin.pixel_um
    for i, (x, y, *_) in enumerate(spheres):
        distance = np.hypot(candidates["y_um"] - centre - y, candidates["x_um"] - centre - x)
        if not len(distance) or distance.min() > 2.0:
            continue
        k = int(np.argmin(distance))
        moments, *_ = pipe._candidate_moments(obj, final, k, side, dilation, dx, cfg)
        if moments is not None:
            _, (integral, second, _), _ = moments[1]
            out["a_m_um"][i] = pipe._moment_radii(moments[0], integral, second)[0]
            out["opd_free_um"][i] = twin.wavelength_um * moments[0] / (2 * np.pi)
        out["R_um"][i], out["dn"][i], out["u_R_um"][i] = fits["R_um"][k], fits["dn"][k], fits["u_R_est_um"][k]
        out["u_R_total_um"][i], out["chi2"][i], out["dz_um"][i] = (
            fits["u_R_um"][k],
            fits["chi2_red"][k],
            fits["dz_um"][k],
        )
        out["accepted"][i] = float(final["category"][k] == "isolated" and fits["flag"][k] == 0)
    return out


# =====================================================================================================================
# 5. Resumable units: one (study, seed, case) per file
# =====================================================================================================================
@dataclass(frozen=True)
class Options:
    """Command-line options that every study receives."""

    out: Path
    size: str = "quick"
    seed: int = 0
    shard: tuple[int, int] = (0, 1)
    summary: bool = False
    cases: tuple[str, ...] = ()  # S7: only these cases are computed (all if empty); the summary uses every stored one
    n_lr: int | None = None  # S6, S7, S10: side of the simulated crop [px] instead of the one of ``size``
    contrast: float | None = None  # S7: index contrast of the spheres instead of the one of Scene

    def folder(self, study: str) -> Path:
        """Results folder of a study and its options (created on demand)."""
        crop = f"_{self.n_lr}px" if self.n_lr and study in RADIUS_STUDIES else ""
        contrast = f"_dn{self.contrast:g}" if self.contrast and study == "S7" and self.contrast != Scene.dn else ""
        d = self.out / f"{study}_{self.size}{crop}{contrast}"
        d.mkdir(parents=True, exist_ok=True)
        return d


RADIUS_STUDIES = ("S6", "S7", "S10")  # the studies that accept --n-lr


def fingerprint(*parts: object) -> str:
    """Short hash of the settings that define a stored result."""
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=asdict).encode()).hexdigest()[:12]


def save_unit(path: Path, key: str, arrays: dict[str, np.ndarray], **info: object) -> None:
    """Writes one unit atomically, so that an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez_compressed(tmp, _info=json.dumps(dict(info, key=key)), **arrays)
    os.replace(tmp, path)


def load_unit(path: Path, key: str) -> dict | None:
    """A stored unit (arrays plus ``info``), or None if it does not exist. A unit computed with other settings is an
    error: mixing them would corrupt the statistics silently."""
    if not path.exists():
        return None
    with np.load(path) as z:
        unit = {k: z[k] for k in z.files if k != "_info"}
        unit["info"] = json.loads(str(z["_info"]))
    if unit["info"]["key"] != key:
        raise ValueError(f"{path} was computed with other settings; use another --out or delete it")
    return unit


def shard_of(units: Sequence, shard: tuple[int, int]) -> Sequence:
    """Contiguous block i of n of a list of units: units of the same seed, which share their images, stay together."""
    i, n = shard
    return units[i * len(units) // n : (i + 1) * len(units) // n]


def run_units(study: str, units: Sequence[tuple[Path, str, Callable[[], dict]]], opt: Options) -> None:
    """Computes the missing units of this shard; ``units`` holds (file, key, function returning arrays and info)."""
    todo = [u for u in shard_of(units, opt.shard) if load_unit(u[0], u[1]) is None]
    print(
        f"{study}: {len(todo)} units to compute in shard {opt.shard[0]}/{opt.shard[1]} ({len(units)} in all)",
        flush=True,
    )
    for i, (path, key, compute) in enumerate(todo, 1):
        start, cpu = time.time(), time.process_time()
        result = compute()
        info = result.pop("info")
        save_unit(path, key, result, **info, cpu_seconds=round(time.process_time() - cpu, 1))
        print(
            f"  [{i}/{len(todo)}] {path.stem}: {time.time() - start:.0f} s, CPU {time.process_time() - cpu:.0f} s",
            flush=True,
        )


def finish_units(study: str, units: Sequence[tuple[Path, str, Callable[[], dict]]], opt: Options) -> bool:
    """Computes the units unless only the summary was asked for; True if the summary has to be made now (never by one
    shard of several, which cannot know whether the others have finished)."""
    if not opt.summary:
        run_units(study, units, opt)
    return opt.summary or opt.shard[1] == 1


def reconstruct(
    stack: pipe.Stack,
    geo: pipe.Geometry,
    cfg: pipe.Config,
    spheres: np.ndarray,
    leds: np.ndarray | None = None,
    solver: Solver = SOLVER,
) -> dict:
    """``reconstruct_dataset`` of the pipeline. ``inverted`` tells whether the phase at the true sphere positions came out
    negative, that is, whether the reconstruction converged to the conjugate object; nothing is corrected."""
    rec = pipe.reconstruct_dataset(stack, cfg, leds=leds, geo=geo, solver=solver)
    n, dx = rec["obj"].shape[0], float(rec["dx_hr_um"])
    axis, phase = (np.arange(n) - n / 2) * dx, []
    for x, y, radius, *_ in spheres:
        rho = np.hypot(axis[:, None] - y, axis[None] - x)
        ring = rec["obj"][(rho > 2 * radius) & (rho < 3 * radius)]
        phase.append(np.angle(rec["obj"][rho < 0.6 * radius].mean() / ring.mean()))
    rec["inverted"] = bool(np.median(phase) < 0)
    return rec


def unit_info(rec: dict, **extra: object) -> dict[str, object]:
    """Diagnostics of a reconstruction stored with its unit."""
    return dict(
        iterations=int(rec["it_epry"][0]),
        objective=float(rec["history"][0][-1][1]),
        na_synth=float(rec["na_synth"]),
        inverted=rec["inverted"],
        **extra,
    )


def reconstruct_and_measure(
    stack: pipe.Stack,
    geo: pipe.Geometry,
    cfg: pipe.Config,
    spheres: np.ndarray,
    twin: Twin,
    leds: np.ndarray | None = None,
    solver: Solver = SOLVER,
) -> dict:
    """One full reconstruction with the assumed geometry and the measurement of its spheres, as unit arrays."""
    rec = reconstruct(stack, geo, cfg, spheres, leds, solver)
    return dict(measure_spheres(rec, spheres, twin, cfg), spheres=spheres, info=unit_info(rec))


# =====================================================================================================================
# 6. Statistics, tables and figures
# =====================================================================================================================
BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7F7F7F"
STYLE = {
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
}


def new_figure(rows: int, cols: int, height: float, width: float = 7.0, **kw) -> tuple[plt.Figure, np.ndarray]:
    """Figure in the common style with a 2-D array of axes, lettered (a), (b), ... when there is more than one."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False, **kw)
    if axes.size > 1:
        for letter, ax in zip("abcdefghijkl", axes.ravel()):
            ax.set_title(f"({letter})", loc="left", fontweight="bold")
    return fig, axes


def save_figure(fig: plt.Figure, folder: Path, name: str) -> None:
    """Saves a figure as PNG and PDF."""
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figure {folder / name}.png", flush=True)


def write_csv(folder: Path, name: str, rows: Sequence[dict]) -> None:
    """Writes a list of dictionaries with the same keys as CSV, floats with six significant digits."""
    if not rows:
        print(f"  table  {name}.csv not written: nothing to put in it yet", flush=True)
        return
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"  table  {folder / name}.csv ({len(rows)} rows)", flush=True)


def bootstrap_median(groups: Iterable[np.ndarray], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Median of the pooled finite values and its 95 % interval, resampling fields (groups) and then spheres."""
    groups = [g[np.isfinite(g)] for g in map(np.asarray, groups)]
    groups = [g for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = [
        np.median(
            np.concatenate([rng.choice(groups[i], len(groups[i])) for i in rng.integers(0, len(groups), len(groups))])
        )
        for _ in range(n_boot)
    ]
    return (float(np.median(np.concatenate(groups))), *map(float, np.percentile(draws, [2.5, 97.5])))


def robust_sigma(values: np.ndarray) -> float:
    """1.4826 x the median absolute deviation of the finite values (the standard deviation, if they are normal)."""
    x = values[np.isfinite(values)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


# =====================================================================================================================
# 7. S6 and S7: accuracy and sensitivity of the radius
# =====================================================================================================================
def derived(unit: dict) -> dict[str, np.ndarray]:
    """Quantities compared between reconstructions, NaN for the spheres that the acceptance rules reject."""
    keep = np.where(unit["accepted"] == 1, 1.0, np.nan)
    radius, dn = unit["R_um"] * keep, unit["dn"] * keep
    return {"R": radius, "dn": dn, "2dnR": 2 * dn * radius, "R3dn": radius**3 * dn, "a_m": unit["a_m_um"] * keep}


def cached_images(
    twin: Twin, scene: Scene, seed: int, folder: Path, contrasts: tuple[float, ...] = ()
) -> tuple[np.ndarray, np.ndarray]:
    """(spheres, noise-free exact images) of a field, simulated once and then read from ``folder``/images."""
    key = fingerprint(twin, scene, seed, *([contrasts] if contrasts else []))
    path = folder / "images" / f"seed{seed:02d}.npz"
    unit = load_unit(path, key)
    if unit is None:
        rng = np.random.default_rng([20261113, seed])
        spheres = with_contrasts(place_spheres(scene, twin.n_lr * twin.pixel_um, rng), contrasts)
        unit = {"spheres": spheres, "images": exact_images(twin, build_object(twin, scene, spheres, rng))}
        save_unit(path, key, unit)
    return unit["spheres"], unit["images"]


# The measured spheres form two groups: most have dn near 0.020 and some near 0.042 (field 2 of the red data).
TWO_CONTRASTS = (0.020, 0.042)


def with_contrasts(spheres: np.ndarray, contrasts: tuple[float, ...]) -> np.ndarray:
    """The spheres with their own contrast as fifth column: those of equal radius take the values of ``contrasts`` in
    turn, so that every radius has every contrast. Unchanged if ``contrasts`` is empty (all have the one of the scene)."""
    if not contrasts:
        return spheres
    order = [int(np.sum(spheres[:i, 2] == radius)) for i, radius in enumerate(spheres[:, 2])]
    return np.column_stack([spheres, np.asarray(contrasts)[np.array(order) % len(contrasts)]])


def simulated_field(
    twin: Twin, scene: Scene, seed: int, contrasts: tuple[float, ...] = ()
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Spheres and measured images of one field; the same seed always gives the same field."""
    rng = np.random.default_rng([20261113, seed])
    spheres = with_contrasts(place_spheres(scene, twin.n_lr * twin.pixel_um, rng), contrasts)
    return spheres, acquire(twin, exact_images(twin, build_object(twin, scene, spheres, rng)), rng)


def study_s6(opt: Options) -> None:
    """S6. How accurate are the fitted radius, contrast and optical path, and is the uncertainty of the fit honest?

    Varied: true radius 1.5-3.5 um, each with the two contrasts of the measured spheres (TWO_CONTRASTS), in independent
    fields; every field is measured twice, with the full experiment (finite LEDs of unequal brightness, stray light,
    camera noise) and with ideal images (point LEDs, no noise). The calibration assumed is the true one.
    Expected: errors of R below 1 %, larger for small spheres of low contrast, where radius and contrast are hard to
    separate and only their product is well determined.
    Limits: the spheres obey the projection approximation (S8 tests it); a 200 px crop rounds the illumination angles to
    0.0025 NA, twice the step of the measured 400 px fields; no neighbours, dust or shape errors."""
    full = opt.size == "full"
    twin = Twin(n_lr=opt.n_lr or (200 if full else 96))
    radii = np.linspace(1.5, 3.5, 5 if full else 3)
    contrasts = (TWO_CONTRASTS[0], TWO_CONTRASTS[1]) * (2 if full else 1)
    scene = Scene(radii_um=tuple(np.repeat(radii, len(contrasts))), gap_um=14.0 if full else 10.0)
    ideal = replace(twin, **IDEAL)
    folder, units = opt.folder("S6"), []
    for case, t in (("experiment", twin), ("ideal", ideal)):
        for seed in range(opt.seed, opt.seed + (8 if full else 1)):

            def compute(t: Twin = t, seed: int = seed) -> dict:
                spheres, data = simulated_field(t, scene, seed, contrasts)
                cfg = pipeline_config(t)
                return reconstruct_and_measure(pipeline_stack(t, data), assumed_geometry(t, cfg), cfg, spheres, t)

            key = fingerprint(t, scene, seed, SOLVER, contrasts)
            units.append((folder / "units" / f"seed{seed:02d}_{case}.npz", key, compute))
    if finish_units("S6", units, opt):
        summarise_s6(folder, units)


ERROR_LABELS = {"R": "radius", "dn": "contrast Δn", "2dnR": "optical path 2ΔnR", "a_m": "fit-free radius a$_m$"}


def relative_errors(
    radius: np.ndarray, dn: np.ndarray, free: np.ndarray, true: np.ndarray, dn_true: np.ndarray
) -> dict:
    """Errors [%] of the fitted radius, contrast and optical path and of the fit-free radius."""
    return {
        "R": 100 * (radius / true - 1),
        "dn": 100 * (dn / dn_true - 1),
        "2dnR": 100 * (dn * radius / (dn_true * true) - 1),
        "a_m": 100 * (free / true - 1),
    }


def summarise_s6(folder: Path, units: Sequence[tuple]) -> None:
    """Tables (one row per sphere, one per contrast and radius) and figure of S6 from the stored units."""
    spheres, table = [], []
    for path, key, _ in units:
        unit = load_unit(path, key)
        if unit is None:
            continue
        seed, case = path.stem.split("_")
        for i, (x, y, radius, dz, dn) in enumerate(unit["spheres"]):
            truth = {"x_um": x, "y_um": y, "R_true_um": radius, "dz_true_um": dz, "dn_true": dn}
            spheres.append({"case": case, "seed": seed, **truth, **{c: float(unit[c][i]) for c in SPHERE_COLUMNS}})
    write_csv(folder, "S6_spheres", spheres)
    if not spheres:
        return
    data = {k: np.array([s[k] for s in spheres]) for k in spheres[0]}
    errors = relative_errors(data["R_um"], data["dn"], data["a_m_um"], data["R_true_um"], data["dn_true"])
    cases = [c for c in ("experiment", "ideal") if c in data["case"]]
    for case in cases:
        for dn in TWO_CONTRASTS:
            for radius in np.unique(data["R_true_um"]):
                here = (data["case"] == case) & (data["dn_true"] == dn) & (data["R_true_um"] == radius)
                m = here & np.isfinite(data["R_um"])
                row = {"case": case, "dn_true": dn, "R_true_um": radius, "n_spheres": int(here.sum())}
                row |= {"n_found": int(m.sum()), "n_accepted": int(np.nansum(data["accepted"][m]))}
                for name, error in errors.items():
                    q = np.percentile(error[m], [16, 50, 84]) if m.any() else [np.nan] * 3
                    row |= {f"{name}_bias_pct": q[1], f"{name}_p16_pct": q[0], f"{name}_p84_pct": q[2]}
                row["chi2_median"] = float(np.median(data["chi2"][m])) if m.any() else np.nan
                for name in ("u_R_um", "u_R_total_um"):
                    z = np.abs(data["R_um"][m] - radius) / data[name][m]
                    row |= {f"within_1u_{name}": float((z < 1).mean()) if m.any() else np.nan}
                    row |= {f"within_2u_{name}": float((z < 2).mean()) if m.any() else np.nan}
                table.append(row)
    write_csv(folder, "S6_accuracy", table)
    fields = []  # one row per field: its spheres are not independent of each other
    for case, dn, seed in ((c, d, s) for c in cases for d in TWO_CONTRASTS for s in np.unique(data["seed"])):
        m = (data["case"] == case) & (data["dn_true"] == dn) & (data["seed"] == seed) & np.isfinite(data["R_um"])
        if m.any():
            row = {"case": case, "dn_true": dn, "seed": seed, "spheres": int(m.sum())}
            fields.append(row | {f"{name}_bias_pct": float(np.median(error[m])) for name, error in errors.items()})
    write_csv(folder, "S6_fields", fields)
    fig, axes = new_figure(2, 2, 4.8, sharex=True)
    for ax, (name, label) in zip(axes.ravel(), ERROR_LABELS.items()):
        ax.axhline(0, color=GREY, lw=0.6)
        for k, (case, dn) in enumerate((c, d) for c in cases for d in TWO_CONTRASTS):
            rows = [r for r in table if r["case"] == case and r["dn_true"] == dn and r["n_found"]]
            x = [r["R_true_um"] + 0.025 * (k - 1.5) for r in rows]
            mid, low, high = (np.array([r[f"{name}_{c}_pct"] for r in rows]) for c in ("bias", "p16", "p84"))
            style = {"color": (BLUE, ORANGE)[TWO_CONTRASTS.index(dn)], "mfc": None if case == "experiment" else "white"}
            text = f"Δn = {dn:.3f}, {case} images"
            ax.errorbar(
                x,
                mid,
                [mid - low, high - mid],
                fmt="o" if case == "experiment" else "s",
                capsize=2,
                label=text,
                **style,
            )
        ax.set_ylabel(f"error of the {label} [%]")
    for ax in axes[1]:
        ax.set_xlabel("true radius [µm]")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    save_figure(fig, folder, "S6_accuracy")


def assumed_calibration(twin: Twin, case: str) -> Twin:
    """Calibration assumed in an S7 case: the true one with a single parameter moved by its step in PERTURBATIONS.

    ``shift`` moves x and y together; ``astig`` scales (dzx - dzy)/2 and dz45 and keeps the mean defocus; ``defocus``
    adds to dzx and dzy and keeps the astigmatism. h, shift and rot are applied to the pose without refitting anything."""
    dzx, dzy, dz45 = twin.aberration_um
    mean, half = (dzx + dzy) / 2, (dzx - dzy) / 2
    if case == "no_astig":
        return replace(twin, aberration_um=(mean, mean, 0.0))
    if case == "no_pupil":
        return replace(twin, aberration_um=(0.0, 0.0, 0.0))
    if case[-1] not in "+-":
        return twin
    name, sign = case[:-1], 1 if case[-1] == "+" else -1
    step = sign * PERTURBATIONS[name]
    if name == "h":
        return replace(twin, h_mm=twin.h_mm + step)
    if name == "shift":
        return replace(twin, tx_mm=twin.tx_mm + step, ty_mm=twin.ty_mm + step)
    if name == "rot":
        return replace(twin, rot_deg=twin.rot_deg + step)
    if name == "na":
        return replace(twin, na=twin.na + step)
    if name == "astig":
        return replace(twin, aberration_um=(mean + half * (1 + step), mean - half * (1 + step), dz45 * (1 + step)))
    return replace(twin, aberration_um=(dzx + step, dzy + step, dz45))


HELD_OUT_CASES = ("base", "recalibrated", "mirrored")  # S7 cases that also report the chi2 of left-out LEDs
HALF_CASES = ("half_A", "half_B")  # S7 cases that use half of the dark-field LEDs: even and odd row + column


def leds_used(twin: Twin) -> np.ndarray:
    """LEDs that a reconstruction with the calibration in ``twin`` uses: all but those at the edge of the bright field."""
    cfg = pipeline_config(twin)
    row, col, _ = led_table(twin)
    sine = pipe._k_frames(cfg, assumed_geometry(twin, cfg), row, col)[1]
    return np.flatnonzero((sine <= twin.na) | (sine >= cfg.transition_na * twin.na))


def leds_of_case(twin: Twin, case: str, seed: int) -> np.ndarray:
    """LEDs used in an S7 case: those of the true calibration in every case, so that a wrong parameter does not also change
    the data; without a random NULL_FRACTION of dark-field ones in the null cases; in half_A and half_B, as in
    ``checkerboard_halves`` of the pipeline, the bright field and the dark-field LEDs with even or odd row + column."""
    used, bright = leds_used(twin), bright_field(twin)
    if case.startswith("null"):
        n_out = round(NULL_FRACTION * twin.grid**2)
        rng = np.random.default_rng([20261113, seed, int(case[4:])])
        used = np.setdiff1d(used, rng.choice(np.flatnonzero(~bright), n_out, replace=False))
    if case in HALF_CASES:
        row, col, _ = led_table(twin)
        used = used[(bright | ((row + col) % 2 == HALF_CASES.index(case)))[used]]
    return used


def study_s7(opt: Options) -> None:
    """S7. How much does a wrong calibration parameter change the measured radius? Digital twin of the experiment.

    The images of each field are simulated once with the true parameters and reconstructed once per case, assuming one
    wrong parameter (PERTURBATIONS), another number of EPRY iterations, 5 % of the LEDs left out (null1, null2) or
    nothing changed (repeat1). Every case is compared with ``base`` sphere by sphere, and uses the same LEDs, those that
    the true calibration selects. ``half_A`` and ``half_B`` repeat the checkerboard validation of the pipeline, all the
    bright field with half of the dark field each, and are compared with each other in S7_halves.csv.
    --contrast gives the spheres another index contrast; its results go to a folder of their own.
    ``mirrored`` repeats a mistake made in the first analysis of the data: the camera image is reflected with respect to
    the LED array, and pose and pupil are calibrated again in that wrong orientation; ``recalibrated`` is its control, the
    same calibration in the right orientation. For both and for ``base`` the chi2 of LEDs left out of the reconstruction
    is reported too (S7_orientation.csv).
    Expected: repeat1 and the nulls give the scatter that a change must exceed to be real; the ± pairs give opposite
    changes where the response is linear; recalibrated stays close to base, mirrored returns a wrong pupil
    and fits the spheres badly; the two halves agree if the measurement does not depend on the LEDs chosen. The number of
    iterations is fixed (SOLVER), so that a wrong parameter cannot act by moving a stopping point; it60 has the settings of ``base``
    and is, like repeat1, an identical repeat (column identical_to_base of S7_effects.csv).
    Limits: a 200 px crop rounds the Fourier shifts to 1/(200 x 1.28 um) = 0.0025 NA, twice the 0.0012 NA of a measured
    400 px field, so small angular errors (h, shift, rot) act in coarser steps; --n-lr 400 removes the difference at
    about four times the cost. The true pupil is purely quadratic and the spheres obey the projection approximation."""
    full = opt.size == "full"
    twin = Twin(n_lr=opt.n_lr or (200 if full else 128))
    n_spheres = round(20 * (twin.n_lr / 200) ** 2) if full else 6
    folder, units, scenes, true_leds = opt.folder("S7"), [], {}, leds_used(twin)
    for seed in range(opt.seed, opt.seed + (8 if full else 1)):
        radii = np.random.default_rng([20261113, seed, 0]).normal(2.5, 0.3, n_spheres)
        scenes[seed] = Scene(
            radii_um=tuple(np.round(np.clip(radii, 1.6, 3.6), 3)),
            dn=opt.contrast or Scene.dn,
            gap_um=14.0 if full else 12.0,
        )
        for case in S7_CASES if opt.summary or not opt.cases else opt.cases:

            def compute(seed: int = seed, case: str = case) -> dict:
                return compute_s7(twin, scenes[seed], seed, case, folder)

            assumed = assumed_calibration(twin, case)
            parts = [twin, scenes[seed], seed, case, assumed, solver_of_case(case), NULL_FRACTION]
            if not np.array_equal(leds_used(assumed), true_leds):
                parts.append("LEDs of the true calibration")  # units computed before the LEDs were fixed are not valid
            key = fingerprint(*parts)
            units.append((folder / "units" / f"seed{seed:02d}_{case}.npz", key, compute))
    if finish_units("S7", units, opt) and not opt.cases:
        summarise_s7(folder, units, twin)


def solver_of_case(case: str) -> Solver:
    """Solver of an S7 case: the common one, or the one with another number of EPRY iterations."""
    return replace(SOLVER, epry=EPRY_CASES[case]) if case in EPRY_CASES else SOLVER


def compute_s7(twin: Twin, scene: Scene, seed: int, case: str, folder: Path) -> dict:
    """One unit of S7. The images of the field are simulated the first time they are needed and then read from disk."""
    spheres, images = cached_images(twin, scene, seed, folder)
    data = acquire(twin, images, np.random.default_rng([20261113, seed, 1]))
    cfg = pipeline_config(twin)
    geo = replace(assumed_geometry(assumed_calibration(twin, case), cfg), u=assumed_geometry(twin, cfg).u)
    stack, extra = pipeline_stack(twin, data), {}
    if case == "mirrored":
        spheres = spheres * (-1, 1, 1, 1) - (twin.pixel_um, 0, 0, 0)  # pixel j goes to n - 1 - j
        stack = replace(stack, I=stack.I[:, :, ::-1].copy(), mask=stack.mask[:, :, ::-1].copy())
    if case in ("mirrored", "recalibrated"):
        geo = recalibrated(stack, cfg, twin, geo.u)
        extra = {"aberration_um": list(geo.aberr_um), "rot_deg": float(np.degrees(geo.rz_rad)) - 180.0, "na": geo.na}
    unit = reconstruct_and_measure(stack, geo, cfg, spheres, twin, leds_of_case(twin, case, seed), solver_of_case(case))
    if case in HELD_OUT_CASES:
        extra["heldout_chi2"] = held_out_chi2(stack, geo, cfg, twin, seed)
    unit["info"] |= extra
    return unit


def recalibrated(stack: pipe.Stack, cfg: pipe.Config, twin: Twin, u: int) -> pipe.Geometry:
    """Pose, NA and pupil fitted to the images by the calibration of the pipeline, starting from the nominal values."""
    nominal = replace(cfg, na_obj=0.070, h_led_mm=98.0)
    leds = np.arange(len(stack.row))
    geo = pipe._calibrate(stack, nominal, np.flatnonzero(bright_field(twin)), (False, False), True, np.pi, u)
    return replace(geo, aberr_um=pipe.calibrate_pupil(stack, nominal, leds, geo)[0])


def held_out_chi2(stack: pipe.Stack, geo: pipe.Geometry, cfg: pipe.Config, twin: Twin, seed: int) -> float:
    """Median reduced chi2 of the images of dark-field LEDs left out of a reconstruction (10 %) and predicted by it."""
    row, col, _ = led_table(twin)
    sine = pipe._k_frames(cfg, geo, row, col)[1]
    candidates = np.flatnonzero(sine > cfg.transition_na * geo.na)
    out = np.random.default_rng([20261113, seed, 9]).choice(candidates, round(0.1 * len(row)), replace=False)
    rec = pipe.reconstruct_dataset(stack, cfg, leds=np.setdiff1d(leds_used(twin), out), geo=geo, solver=SOLVER)
    return float(np.median(pipe.predict_leds(rec, stack, out, cfg)["chi2r_fitted"]))


S7_QUANTITIES = {
    "R": "radius R",
    "dn": "contrast Δn",
    "2dnR": "optical path 2ΔnR",
    "R3dn": "R³Δn",
    "a_m": "fit-free radius a$_m$",
}
S7_STEP_UNITS = {"h": "mm", "shift": "mm", "rot": "deg", "na": "1", "astig": "1", "defocus": "um"}


def summarise_s7(folder: Path, units: Sequence[tuple], twin: Twin) -> None:
    """Paired changes, sensitivity coefficients and figures of S7 from the stored units."""
    stored = {path.stem: load_unit(path, key) for path, key, _ in units}
    seeds = sorted({name.split("_", 1)[0] for name, unit in stored.items() if unit is not None})
    seeds = [s for s in seeds if stored.get(f"{s}_base") is not None]
    if not seeds:
        print("  S7: no field with its base case yet")
        return
    values = {
        (s, c): derived(stored[f"{s}_{c}"]) for s in seeds for c in S7_CASES if stored.get(f"{s}_{c}") is not None
    }
    spheres, effects, slopes = [], [], []
    for seed, case in values:
        unit = stored[f"{seed}_{case}"]
        spheres += [
            dict(
                seed=seed,
                case=case,
                sphere=i,
                R_true_um=float(unit["spheres"][i, 2]),
                dz_true_um=float(unit["spheres"][i, 3]),
                iterations=unit["info"]["iterations"],
                inverted=unit["info"]["inverted"],
                **{c: float(unit[c][i]) for c in SPHERE_COLUMNS},
            )
            for i in range(len(unit["spheres"]))
        ]
    for case in S7_CASES[1:]:
        with_case = [s for s in seeds if (s, case) in values]
        if not with_case:
            continue
        row = {
            "case": case,
            "identical_to_base": case == "repeat1" or EPRY_CASES.get(case) == SOLVER.epry,
            "fields": len(with_case),
            "fields_inverted": sum(stored[f"{s}_{case}"]["info"]["inverted"] for s in with_case),
            "iterations_median": float(np.median([stored[f"{s}_{case}"]["info"]["iterations"] for s in with_case])),
            "spheres_total": sum(len(values[s, case]["R"]) for s in with_case),
            "spheres_accepted_in_base": int(sum(np.isfinite(values[s, "base"]["R"]).sum() for s in with_case)),
            "spheres_paired": int(
                sum(np.isfinite(values[s, case]["R"] / values[s, "base"]["R"]).sum() for s in with_case)
            ),
        }
        for q in S7_QUANTITIES:
            change = [100 * (values[s, case][q] / values[s, "base"][q] - 1) for s in with_case]
            mid, low, high = bootstrap_median(change)
            row |= {
                f"{q}_pct": mid,
                f"{q}_low": low,
                f"{q}_high": high,
                f"{q}_scatter": robust_sigma(np.concatenate(change)),
            }
        effects.append(row)
    for name, step in PERTURBATIONS.items():
        pairs = [s for s in seeds if (s, f"{name}+") in values and (s, f"{name}-") in values]
        for q in S7_QUANTITIES:
            slope = [np.log(values[s, f"{name}+"][q] / values[s, f"{name}-"][q]) / (2 * step) for s in pairs]
            mid, low, high = bootstrap_median(slope)
            slopes.append(
                {
                    "parameter": name,
                    "step": step,
                    "unit": S7_STEP_UNITS[name],
                    "quantity": q,
                    "dln_dparameter": mid,
                    "low": low,
                    "high": high,
                }
            )
    halves = []
    both = [s for s in seeds if all((s, c) in values for c in HALF_CASES)]
    for q in S7_QUANTITIES if both else ():
        ratio = [100 * (values[s, "half_A"][q] / values[s, "half_B"][q] - 1) for s in both]
        mid, low, high = bootstrap_median(ratio)
        paired = int(np.isfinite(np.concatenate(ratio)).sum())
        scatter = robust_sigma(np.concatenate(ratio))
        row = {
            "quantity": q,
            "fields": len(both),
            "spheres_paired": paired,
            "A_over_B_pct": mid,
            "low": low,
            "high": high,
        }
        halves.append(row | {"scatter": scatter})
    orientation = []
    for (seed, case), v in values.items():
        info = stored[f"{seed}_{case}"]["info"]
        if case in HELD_OUT_CASES:
            assumed = info.get("aberration_um", twin.aberration_um)
            orientation.append(
                {
                    "seed": seed,
                    "case": case,
                    "dzx_um": float(assumed[0]),
                    "dzy_um": float(assumed[1]),
                    "dz45_um": float(assumed[2]),
                    "R_change_pct": float(np.nanmedian(100 * (v["R"] / values[seed, "base"]["R"] - 1))),
                    "dn_median": float(np.nanmedian(v["dn"])),
                    "chi2_fit_median": float(np.nanmedian(stored[f"{seed}_{case}"]["chi2"])),
                    "spheres_accepted": int(np.nansum(stored[f"{seed}_{case}"]["accepted"])),
                    "heldout_chi2": info["heldout_chi2"],
                }
            )
    write_csv(folder, "S7_spheres", spheres)
    write_csv(folder, "S7_orientation", orientation)
    write_csv(folder, "S7_effects", effects)
    write_csv(folder, "S7_sensitivity", slopes)
    if halves:
        write_csv(folder, "S7_halves", halves)
    if effects:
        figure_s7(folder, effects)


def figure_s7(folder: Path, effects: Sequence[dict]) -> None:
    """Paired change of the radius and of the optical path in every case of S7, with 95 % intervals."""
    fig, axes = new_figure(1, 3, 4.2, sharey=True)
    y = np.arange(len(effects))[::-1]
    null = [r["R_scatter"] for r in effects if r["case"].startswith("null")]
    for ax, q in zip(axes[0], ("R", "2dnR", "R3dn")):
        mid, low, high = (np.array([r[f"{q}{s}"] for r in effects]) for s in ("_pct", "_low", "_high"))
        ax.axvline(0, color=GREY, lw=0.6)
        ax.errorbar(mid, y, xerr=[mid - low, high - mid], fmt="o", color=BLUE, capsize=2)
        ax.set_xlabel(f"change of {S7_QUANTITIES[q]} [%]")
    if null:
        axes[0, 0].axvspan(-np.mean(null), np.mean(null), color=GREY, alpha=0.2, lw=0)
    axes[0, 0].set_yticks(y, [r["case"] + (" (= base)" if r["identical_to_base"] else "") for r in effects])
    save_figure(fig, folder, "S7_effects")


# =====================================================================================================================
# 8. S1 and S2: reconstruction sanity and acquisition design
# =====================================================================================================================
def compiled_model(twin: Twin, u: int | None = None) -> tuple[fpm.ImagePlaneModel, int]:
    """fpm-rs model of the instrument (one plane wave per LED, integer Fourier shifts) and its oversampling factor
    (``u``, or the smallest that holds the synthetic aperture)."""
    row, col, _ = led_table(twin)
    cfg = pipeline_config(twin)
    geo = assumed_geometry(twin, cfg)
    return pipe._model(cfg, replace(geo, u=u or geo.u), row, col, twin.n_lr)


def on_reconstruction_grid(
    twin: Twin, scene: Scene, spheres: np.ndarray, u: int, rng: np.random.Generator
) -> np.ndarray:
    """The scene sampled on the grid of the reconstruction (no margins), i.e. the truth to compare a result with."""
    return np.ascontiguousarray(build_object(replace(twin, oversampling=u, margin_px=0), scene, spheres, rng), complex)


def led_disc(diameter_mm: float, points: int) -> np.ndarray:
    """(points, 2) positions that sample the disc of an extended LED uniformly (sunflower spiral); one point = centre."""
    if points == 1:
        return np.zeros((1, 2))
    i = np.arange(points)
    r, a = diameter_mm / 2 * np.sqrt((i + 0.5) / points), np.pi * (3 - np.sqrt(5)) * i
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def plane_wave_images(twin: Twin, obj: np.ndarray, diameter_mm: float = 0.0, points: int = 1) -> np.ndarray:
    """Noise-free images from fpm-rs; an extended LED is the incoherent mean over the points of its disc."""
    total = 0.0
    for dx, dy in led_disc(diameter_mm, points):
        shifted = replace(twin, tx_mm=twin.tx_mm + dx, ty_mm=twin.ty_mm + dy)
        total = total + fpm.simulate(compiled_model(shifted, len(obj) // twin.n_lr)[0], obj).measurements.array
    return total / points


def disc_overlap(distance: float | np.ndarray, radius: float) -> np.ndarray:
    """Common area of two discs of equal radius, relative to one disc, for the distance between their centres."""
    x = np.clip(np.asarray(distance, float) / (2 * radius), 0.0, 1.0)
    return 2 / np.pi * (np.arccos(x) - x * np.sqrt(1 - x**2))


def covered_support(twin: Twin, n: int, pixel_um: float) -> np.ndarray:
    """Spatial frequencies of an n x n grid that the pupil of some LED covers (transition LEDs excluded)."""
    cfg = pipeline_config(twin)
    row, col, xy = led_table(twin)
    sine = np.hypot(*xy.T) / np.sqrt((xy**2).sum(1) + twin.h_mm**2)
    used = (sine < twin.na) | (sine > cfg.transition_na * twin.na)
    return pipe.coverage_k(cfg, assumed_geometry(twin, cfg), row[used], col[used], (n, n), pixel_um)[0]


def coverage(twin: Twin) -> dict[str, float]:
    """Fourier coverage of an acquisition: overlap of the pupils of the axial LED and its neighbour, synthetic NA along
    the array axes, and fraction of the disc of that NA that some pupil covers."""
    edge = twin.grid // 2 * twin.pitch_mm
    na_axis = twin.na + edge / np.hypot(edge, twin.h_mm)
    n, pixel = 512, twin.wavelength_um / (2.2 * na_axis)
    f = np.fft.fftfreq(n, pixel)
    disc = twin.wavelength_um * np.hypot(f[:, None], f[None]) <= na_axis
    return {
        "overlap": float(disc_overlap(twin.pitch_mm / np.hypot(twin.pitch_mm, twin.h_mm), twin.na)),
        "na_axis": na_axis,
        "covered": float(covered_support(twin, n, pixel)[disc].mean()),
    }


def field_error(truth: np.ndarray, field: np.ndarray, support: np.ndarray | None = None) -> float:
    """Relative rms error of a complex field after removing the global phase (fpm-rs metric), over the spatial
    frequencies of ``support`` if it is given: what lies outside was never measured."""
    if support is not None:
        truth, field = (np.fft.ifft2(np.fft.fft2(a) * support) for a in (truth, field))
    return fpm.metrics.compare_complex_fields(*(np.ascontiguousarray(a, complex) for a in (truth, field)))[
        "complex_nrmse"
    ]


def ring_correlation(a: np.ndarray, b: np.ndarray, pixel_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Fourier ring correlation of two complex fields: (frequency [1/um], correlation per ring of one frequency step)."""
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    n = a.shape[0]
    index = np.fft.fftfreq(n, 1.0 / n)
    ring = np.round(np.hypot(index[:, None], index[None])).astype(int).ravel()

    def ring_sum(v: np.ndarray) -> np.ndarray:
        return np.bincount(ring, v.ravel())[1 : n // 2]

    correlation = ring_sum((fa * np.conj(fb)).real) / np.sqrt(ring_sum(np.abs(fa) ** 2) * ring_sum(np.abs(fb) ** 2))
    return np.arange(1, n // 2) / (n * pixel_um), correlation


def solvers(iterations: int) -> dict[str, object]:
    """The three fpm-rs solvers compared in S1. The truncated Poisson gradient (Bian et al. 2016) replaces the
    hand-written TPWFP of the first simulations."""
    return {
        "Fpie": fpm.Fpie(iterations=iterations),
        "Epry": fpm.Epry(iterations=iterations),
        "Poisson gradient": fpm.GradientDescent(
            iterations=iterations,
            loss_type="poisson_nll",
            poisson_truncation_threshold=25.0,
            object_step=0.5,
            parallel_workers=1,
        ),
    }


def study_s1(opt: Options) -> None:
    """S1. Do the forward model and the solvers of fpm-rs recover a known object, how fast, and to which resolution?

    Varied: solver and number of iterations, with ideal data and with the camera noise of the experiment; then the size
    of the LED array. Object: spheres on a weak random phase texture that fills all spatial frequencies.
    Expected: the error, over the spatial frequencies that some LED covers, falls and levels off, higher with noise; the ring correlation with the truth stays near 1 up to
    the synthetic NA along the array axes and drops beyond it, at a frequency NA_syn / wavelength.
    Limits: fpm-rs generates and inverts the data, so this only tests the inversion; S6 uses an independent simulator."""
    if opt.shard[0] or opt.summary:
        return
    full = opt.size == "full"
    twin = replace(Twin(n_lr=128 if full else 64, grid=21 if full else 9), **IDEAL)
    marks = (1, 2, 5, 10, 20, 50, 100, 200) if full else (1, 5, 20)
    folder, rng = opt.folder("S1"), np.random.default_rng([opt.seed, 1])
    scene = Scene(radii_um=(1.5, 2.0, 2.5, 3.0) if full else (2.0, 2.5), dz_sd_um=0.0, gap_um=8.0, edge_um=12.0)
    spheres = place_spheres(scene, twin.n_lr * twin.pixel_um, rng)

    def textured_object(t: Twin, u: int) -> np.ndarray:
        texture = np.random.default_rng([opt.seed, 2]).normal(0.0, 0.2, (u * t.n_lr,) * 2)
        return on_reconstruction_grid(t, scene, spheres, u, np.random.default_rng([opt.seed, 3])) * np.exp(1j * texture)

    rows, curves = [], []
    model, u = compiled_model(twin)
    truth = textured_object(twin, u)
    images, support = plane_wave_images(twin, truth), covered_support(twin, len(truth), twin.pixel_um / u)
    noisy = acquire(replace(twin, noise=("shot", "read", "adc")), images * fall_off(twin)[:, None, None], rng)[
        "intensity"
    ]
    for data_name, data in (("ideal", images), ("camera noise", np.clip(noisy, 0, None).astype(float))):
        problem = fpm.ReconstructionProblem(np.ascontiguousarray(data), model)
        for name in solvers(1):
            with tempfile.TemporaryDirectory() as d:
                checkpoint = None
                for n in marks:
                    result = solvers(n)[name].run(
                        problem, resume_from=checkpoint, callbacks=[fpm.CheckpointEvery(n, Path(d))]
                    )
                    checkpoint = fpm.ReconstructionCheckpoint.load(max(Path(d).iterdir()))
                    rows.append(
                        {
                            "data": data_name,
                            "solver": name,
                            "iterations": n,
                            "field_error": field_error(truth, result.object, support),
                            "objective": result.final_objective,
                        }
                    )
    write_csv(folder, "S1_convergence", rows)
    for grid in (5, 9, 13, 17, 21) if full else (5, 9):
        t = replace(twin, grid=grid)
        model, u = compiled_model(t)
        truth = textured_object(t, u)
        result = fpm.Fpie(iterations=marks[-1]).run(fpm.ReconstructionProblem(plane_wave_images(t, truth), model))
        frequency, correlation = ring_correlation(result.object, truth, t.pixel_um / u)
        na = coverage(t)["na_axis"]
        cut = frequency[np.flatnonzero(correlation > 0.5)[-1]] * t.wavelength_um
        curves.append((grid, frequency * t.wavelength_um, correlation, na, cut))
    write_csv(
        folder,
        "S1_resolution",
        [
            {
                "grid": g,
                "na_synthetic_axis": na,
                "na_at_correlation_half": cut,
                "half_pitch_um": twin.wavelength_um / (2 * na),
            }
            for g, _, _, na, cut in curves
        ],
    )
    fig, axes = new_figure(1, 3, 2.5)
    for name, colour in zip(solvers(1), (BLUE, ORANGE, GREEN)):
        for data_name, style in (("ideal", "-"), ("camera noise", "--")):
            sel = [r for r in rows if r["solver"] == name and r["data"] == data_name]
            axes[0, 0].plot(
                [r["iterations"] for r in sel],
                [r["field_error"] for r in sel],
                style,
                marker="o",
                color=colour,
                label=name if style == "-" else None,
            )
    axes[0, 0].set(xscale="log", yscale="log", xlabel="iterations", ylabel="error in the covered frequencies")
    axes[0, 0].legend(title="— ideal   - - noise", title_fontsize=7)
    for (grid, na_axis, correlation, na, cut), colour in zip(curves, plt.cm.viridis(np.linspace(0, 0.85, len(curves)))):
        axes[0, 1].plot(na_axis, correlation, color=colour, label=f"{grid} × {grid}")
        axes[0, 1].axvline(na, color=colour, lw=0.6, ls=":")
        axes[0, 2].plot(na, cut, "o", color=colour)
    axes[0, 1].set(xlabel="spatial frequency × λ (NA)", ylabel="ring correlation with the truth", ylim=(-0.1, 1.05))
    axes[0, 1].legend()
    span = [0, max(c[3] for c in curves) * 1.1]
    axes[0, 2].plot(span, span, color=GREY, lw=0.6)
    axes[0, 2].set(xlabel="synthetic NA along the axes", ylabel="NA where the correlation falls to 0.5", xlim=span)
    save_figure(fig, folder, "S1_sanity")


SWEEPS: dict[str, dict[str, tuple]] = {  # S2: values of each design parameter around the experiment
    "pitch_mm": {"quick": (4.0, 6.0, 10.0), "full": (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0)},
    "h_mm": {"quick": (60.0, 97.3, 160.0), "full": (40.0, 55.0, 70.0, 85.0, 97.3, 115.0, 140.0, 180.0, 240.0)},
    "grid": {"quick": (7, 13), "full": (5, 9, 13, 17, 21, 25, 31)},
}


def study_s2(opt: Options) -> None:
    """S2. Which LED pitch, array height and array size does the measurement need, and what does a 3 mm LED cost?

    Varied, one at a time around the experiment: pitch, LED-sample height and LEDs per side, each with point LEDs and
    with LEDs that emit from a 3 mm disc while the reconstruction assumes points. Every point of the three sweeps goes
    through the same function. Reported: pupil overlap, synthetic NA, covered fraction of Fourier space, error of the
    complex field and error of the fitted radius.
    Expected: large pitch or small height leaves gaps (overlap near 0) and the error grows; small pitch or large height
    keeps the overlap but loses synthetic NA. A wide LED was expected to hurt most at small height, where it blurs each
    pupil most; the quick run shows the opposite for the radius, whose bias (too small) grows with the height.
    Limits: noise-free, plane-wave images on the Fourier grid of the reconstruction, so absolute errors are optimistic."""
    full = opt.size == "full"
    base = replace(Twin(n_lr=128 if full else 96, grid=21 if full else 13), **IDEAL)
    scene = Scene(
        radii_um=(2.0, 2.3, 2.5, 2.7, 3.0, 2.5) if full else (2.2, 2.5, 2.8),
        dz_sd_um=0.0,
        background_rad=0.01,
        gap_um=10.0,
    )
    folder, units = opt.folder("S2"), []
    for name, values in SWEEPS.items():
        for value in values[opt.size]:
            for led_mm, points in ((0.0, 1), (3.0, 7)):
                twin = replace(base, **{name: value})

                def compute(twin: Twin = twin, led_mm: float = led_mm, points: int = points) -> dict:
                    return compute_s2(twin, scene, led_mm, points, opt.seed)

                units.append(
                    (
                        folder / "units" / f"{name}_{value:g}_led{led_mm:g}.npz",
                        fingerprint(twin, scene, led_mm, points, opt.seed),
                        compute,
                    )
                )
    if finish_units("S2", units, opt):
        summarise_s2(folder, units)


def oversampling_for_wide_leds(twin: Twin, diameter_mm: float = 3.0) -> int:
    """Smallest oversampling whose Fourier grid holds the crops of the pipeline and those of the edge of every wide LED."""
    cfg = pipeline_config(twin)
    x = twin.pitch_mm * (twin.grid - 1) / 2 + diameter_mm / 2 + max(abs(twin.tx_mm), abs(twin.ty_mm))  # furthest point
    x *= np.sqrt(2) * np.cos(np.pi / 4 - min(abs(np.radians(twin.rot_deg)), np.pi / 4))  # corner of the turned array
    shift_px = x / np.hypot(x, twin.h_mm) / twin.wavelength_um * twin.n_lr * twin.pixel_um
    side = twin.n_lr + 2 * shift_px + cfg.hr_margin_px
    return max(assumed_geometry(twin, cfg).u, int(np.ceil(side / twin.n_lr)))


def compute_s2(twin: Twin, scene: Scene, led_mm: float, points: int, seed: int) -> dict:
    """One acquisition design: images, reconstruction and errors against the truth."""
    rng = np.random.default_rng([seed, 4])
    spheres = place_spheres(scene, twin.n_lr * twin.pixel_um, rng)
    cfg = pipeline_config(twin)
    u = oversampling_for_wide_leds(twin)
    truth = on_reconstruction_grid(twin, scene, spheres, u, rng)
    data = {
        "intensity": plane_wave_images(twin, truth, led_mm, points).astype(np.float32),
        "valid": np.ones((twin.grid**2, twin.n_lr, twin.n_lr), bool),
    }
    geo = replace(assumed_geometry(twin, cfg), u=u)
    rec = reconstruct(pipeline_stack(twin, data), geo, cfg, spheres)
    return dict(
        measure_spheres(rec, spheres, twin, cfg),
        spheres=spheres,
        info=unit_info(rec, field_error=field_error(truth, rec["obj"]), **coverage(twin)),
    )


def summarise_s2(folder: Path, units: Sequence[tuple]) -> None:
    """Table and figure of the three design sweeps."""
    rows = []
    for path, key, _ in units:
        unit = load_unit(path, key)
        if unit is None:
            print(f"  missing unit {path.name}")
            continue
        name, value, led = path.stem.rsplit("_", 2)
        error = 100 * (unit["R_um"] / unit["spheres"][:, 2] - 1)
        found = np.isfinite(error)
        rows.append(
            dict(
                parameter=name,
                value=float(value),
                led_mm=float(led[3:]),
                **{k: unit["info"][k] for k in ("overlap", "na_axis", "covered", "field_error")},
                spheres_found=int(found.sum()),
                R_error_median_pct=float(np.median(error[found])) if found.any() else np.nan,
                R_error_max_pct=float(np.abs(error[found]).max()) if found.any() else np.nan,
            )
        )
    if not rows:
        return
    write_csv(folder, "S2_design", rows)
    fig, axes = new_figure(3, 3, 5.6, sharex="col", sharey="row")
    for column, (name, label) in enumerate(
        (("pitch_mm", "LED pitch [mm]"), ("h_mm", "array to sample [mm]"), ("grid", "LEDs per side"))
    ):
        ax = axes[:, column]
        for led_mm, colour, text in ((0.0, BLUE, "point LED"), (3.0, ORANGE, "3 mm LED")):
            sel = [r for r in rows if r["parameter"] == name and r["led_mm"] == led_mm]
            x = [r["value"] for r in sel]
            if led_mm == 0.0:
                for key, c, t in (
                    ("overlap", GREY, "pupil overlap"),
                    ("covered", GREEN, "covered fraction"),
                    ("na_axis", PURPLE, "synthetic NA"),
                ):
                    ax[0].plot(x, [r[key] for r in sel], "o-", color=c, label=t)
            ax[1].plot(x, [r["field_error"] for r in sel], "o-", color=colour, label=text)
            ax[2].plot(x, [r["R_error_median_pct"] for r in sel], "o-", color=colour)
        ax[2].axhline(0, color=GREY, lw=0.6)
        ax[2].set_xlabel(label)
        for a in ax:
            a.axvline(getattr(Twin(), name), color=GREY, lw=0.6, ls=":")
    axes[0, 0].set_ylabel("Fourier coverage")
    axes[1, 0].set_ylabel("relative error of the field")
    axes[2, 0].set_ylabel("error of the radius [%]")
    axes[2, 0].set_yscale("symlog", linthresh=5)
    axes[0, 0].legend()
    axes[1, 0].legend()
    save_figure(fig, folder, "S2_design")


# =====================================================================================================================
# 9. S3 and S4: camera noise and geometry calibration
# =====================================================================================================================
NOISE_SCENARIOS: dict[str, dict] = {  # S3: what is switched on in the images; exposure multiplies every exposure time
    "ideal": {},
    "shot": {"noise": ("shot",)},
    "read + ADC": {"noise": ("read", "adc")},
    "fixed pattern": {"noise": ("pattern",)},
    "camera": {"noise": ("shot", "read", "adc")},
    "camera, exposure / 10": {"noise": ("shot", "read", "adc"), "exposure": 0.1},
    "camera, exposure / 100": {"noise": ("shot", "read", "adc"), "exposure": 0.01},
    "unequal LEDs": {"led_scatter": 0.07},
    "stray light": {"stray": 5e-5},
}


def photon_transfer(
    twin: Twin, frames_at: Callable[[float, int], np.ndarray], levels_dn: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Photon-transfer curve from pairs of flat frames: (signal [DN], temporal variance [DN^2], K, sigma0^2). The variance
    is half that of the difference of the pair, which cancels any fixed pattern; the line is weighted by its statistics."""
    signal, variance = [], []
    for level in levels_dn:
        a, b = frames_at(level, 0), frames_at(level, 1)
        signal.append((a.mean() + b.mean()) / 2)
        variance.append((a - b).var() / 2)
    signal, variance = np.array(signal), np.array(variance)
    gain, read = np.polyfit(signal, variance, 1, w=1 / (twin.read_dn2 + twin.gain_dn_e * levels_dn))
    return signal, variance, float(gain), float(read)


def study_s3(opt: Options) -> None:
    """S3. Is the camera model consistent, and how much does each noise term change the phase and the radius?

    (a) Photon transfer: pairs of synthetic flat frames, from this file and from the camera model of fpm-rs, must return
    the gain K and the read noise (plus 1/12 DN^2 of rounding) that were put in. (b) One field of spheres whose noise-free
    images are reused with one noise term at a time (NOISE_SCENARIOS), with several realisations.
    Expected: K within about 1 %; at the exposures of the experiment the background phase and the radius are those of
    ideal images, whose small residual errors come from the reconstruction itself; noise shows when the exposure is cut.
    Limits: stationary, uncorrelated noise; no hot pixels and no residual dark-frame error."""
    full = opt.size == "full"
    folder, twin = opt.folder("S3"), Twin(n_lr=200 if full else 96)
    levels = np.geomspace(5.0, 2800.0, 14)
    side = 400 if full else 200

    def own(level: float, repeat: int) -> np.ndarray:
        rng = np.random.default_rng([opt.seed, 5, int(1000 * level), repeat])
        return camera_frames(twin, np.full((1, side, side), level / twin.signal_dn_ms), np.ones(1), rng)[0][0]

    def library(level: float, repeat: int) -> np.ndarray:
        model = fpm.compile_model(
            pipe._optics(pipeline_config(twin), twin.na),
            pipe._illumination(
                pipeline_config(twin), (0.0, 0.0, -twin.h_mm * 1e-3), 0.0, np.array([17]), np.array([15])
            ),
            (side, side),
        )
        camera = fpm.CameraModel(
            photons_per_pixel=level / twin.gain_dn_e,
            gain_counts_per_electron=twin.gain_dn_e,
            offset_counts=twin.offset_dn,
            read_noise_electrons=np.sqrt(twin.read_dn2) / twin.gain_dn_e,
            shot_noise=True,
            bit_depth=12,
        )
        blank = fpm.SyntheticObject.constant(model.reconstruction_shape)
        return (
            fpm.simulate(model, blank, camera=camera, seed=int(1000 * level) + repeat).measurements.array[0]
            - twin.offset_dn
        )

    transfer = {"this file": photon_transfer(twin, own, levels), "fpm-rs": photon_transfer(twin, library, levels)}
    write_csv(
        folder,
        "S3_photon_transfer",
        [
            {
                "generator": k,
                "K_true": twin.gain_dn_e,
                "K_fit": v[2],
                "sigma0_2_true": twin.read_dn2 + 1 / 12,
                "sigma0_2_fit": v[3],
            }
            for k, v in transfer.items()
        ],
    )
    scene = Scene(
        radii_um=(2.0, 2.25, 2.5, 2.75, 3.0) * (3 if full else 1), dz_sd_um=0.0, background_rad=1e-6, gap_um=10.0
    )
    units = []
    for scenario, changes in NOISE_SCENARIOS.items():
        exposure = changes.get("exposure", 1.0)
        settings = {
            **IDEAL,
            **{k: v for k, v in changes.items() if k != "exposure"},
            "signal_dn_ms": twin.signal_dn_ms * exposure,
        }
        for repeat in range((3 if full else 1) if scenario != "ideal" else 1):
            seen = replace(twin, **settings)

            def compute(seen: Twin = seen, repeat: int = repeat) -> dict:
                return compute_s3(replace(twin, **IDEAL), seen, scene, opt.seed, repeat, folder)

            slug = "".join(c if c.isalnum() else "-" for c in scenario)
            units.append(
                (
                    folder / "units" / f"{slug}_{repeat}.npz",
                    fingerprint(seen, scene, opt.seed, repeat, SOLVER),
                    compute,
                )
            )
    if finish_units("S3", units, opt):
        summarise_s3(folder, units, transfer, twin)


def compute_s3(clean: Twin, seen: Twin, scene: Scene, seed: int, repeat: int, folder: Path) -> dict:
    """One noise realisation of one scenario: background phase noise and spheres."""
    spheres, images = cached_images(clean, scene, seed, folder)
    data = acquire(seen, images, np.random.default_rng([seed, 6, repeat]))
    cfg = pipeline_config(seen)
    rec = reconstruct(pipeline_stack(seen, data), assumed_geometry(seen, cfg), cfg, spheres)
    axis = np.arange(rec["obj"].shape[0]) * rec["dx_hr_um"] - seen.n_lr / 2 * seen.pixel_um
    away = np.ones(rec["obj"].shape, bool)
    for x, y, radius, _ in spheres:
        away &= np.hypot(axis[:, None] - y, axis[None] - x) > radius + 5.0
    return dict(
        measure_spheres(rec, spheres, seen, cfg),
        spheres=spheres,
        info=unit_info(rec, phase_noise_rad=float(np.angle(rec["obj"][away]).std())),
    )


def summarise_s3(folder: Path, units: Sequence[tuple], transfer: dict[str, tuple], twin: Twin) -> None:
    """Tables and figure of S3."""
    rows, slugs = [], {"".join(c if c.isalnum() else "-" for c in name): name for name in NOISE_SCENARIOS}
    for slug, name in slugs.items():
        stored = [
            u
            for path, key, _ in units
            if path.stem.rsplit("_", 1)[0] == slug and (u := load_unit(path, key)) is not None
        ]
        if stored:
            error = np.concatenate([100 * (u["R_um"] / u["spheres"][:, 2] - 1) for u in stored])
            rows.append(
                {
                    "scenario": name,
                    "realisations": len(stored),
                    "phase_noise_mrad": float(np.mean([1e3 * u["info"]["phase_noise_rad"] for u in stored])),
                    "R_error_median_pct": float(np.nanmedian(error)),
                    "R_error_sigma_pct": robust_sigma(error),
                    "spheres": int(np.isfinite(error).sum()),
                }
            )
    if not rows:
        return
    write_csv(folder, "S3_scenarios", rows)
    fig, axes = new_figure(1, 3, 2.7, gridspec_kw={"width_ratios": (1.1, 1, 1)})
    for (name, (signal, variance, gain, read)), marker, colour in zip(transfer.items(), "os", (BLUE, ORANGE)):
        axes[0, 0].plot(signal, variance, marker, mfc="none", color=colour, label=f"{name}: K = {gain:.4f}")
    grid = np.geomspace(3, 3000, 50)
    axes[0, 0].plot(
        grid, twin.read_dn2 + 1 / 12 + twin.gain_dn_e * grid, color=GREY, lw=0.8, label=f"input: K = {twin.gain_dn_e}"
    )
    axes[0, 0].set(xscale="log", yscale="log", xlabel="signal [DN]", ylabel="temporal variance [DN²]")
    axes[0, 0].legend()
    y = np.arange(len(rows))[::-1]
    axes[0, 1].plot([r["phase_noise_mrad"] for r in rows], y, "o", color=BLUE)
    axes[0, 1].set(xlabel="rms phase of the background [mrad]", xscale="log")
    axes[0, 1].set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    axes[0, 1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0, 1].set_yticks(y, [r["scenario"] for r in rows])
    axes[0, 2].axvline(0, color=GREY, lw=0.6)
    axes[0, 2].errorbar(
        [r["R_error_median_pct"] for r in rows],
        y,
        xerr=[r["R_error_sigma_pct"] for r in rows],
        fmt="o",
        color=BLUE,
        capsize=2,
    )
    axes[0, 2].set_xlabel("error of the radius [%]")
    axes[0, 2].set_yticks(y, [])
    save_figure(fig, folder, "S3_noise")


def study_s4(opt: Options) -> None:
    """S4. How well do the bright-field circles fix the pose of the LED array and the NA?

    The array is misplaced by a random pose and the NA of the objective varies around 0.0724. The calibration of the
    real-data program recovers them twice: with the pose that the initialiser of fpm-rs returns ("initialiser") and with
    its refinement by a least-squares fit to the centres of the circles that it found ("refit", what the program uses).
    Varied: LED pitch, which sets how many LEDs are in bright field, and camera noise.
    Expected: the initialiser moves the rotation only part of the way from its starting value and the refit nearly all of
    it; the height is weakly determined with five LEDs. The NA is the radius of the circles in both; S4_errors.csv gives
    its bias.
    Limits: ideal planar array with exact pitch; pitch and height are degenerate, only their ratio is measured."""
    full = opt.size == "full"
    folder, units = opt.folder("S4"), []
    for pitch in (6.0, 4.0, 3.0) if full else (6.0, 3.0):
        for draw in range(opt.seed, opt.seed + (10 if full else 2)):
            for noise in ((), ("shot", "read", "adc")):

                def compute(pitch: float = pitch, draw: int = draw, noise: tuple = noise) -> dict:
                    return compute_s4(pitch, draw, noise, 400 if full else 200)

                name = f"pitch{pitch:g}_draw{draw:02d}_{'noise' if noise else 'ideal'}"
                units.append(
                    (
                        folder / "units" / f"{name}.npz",
                        fingerprint("S4, free NA, refit", pitch, draw, noise, 400 if full else 200),
                        compute,
                    )
                )
    if finish_units("S4", units, opt):
        summarise_s4(folder, units)


POSE = ("h_mm", "tx_mm", "ty_mm", "rot_deg", "na")


def compute_s4(pitch: float, draw: int, noise: tuple[str, ...], n_lr: int) -> dict:
    """One calibration: true pose, recovered pose and number of accepted circles. Only bright-field LEDs are simulated."""
    rng = np.random.default_rng([20261113, 7, draw])
    pose = {
        "h_mm": 97.3 + rng.uniform(-2, 2),
        "tx_mm": rng.uniform(-0.4, 0.4),
        "ty_mm": rng.uniform(-0.4, 0.4),
        "rot_deg": rng.uniform(-1.5, 1.5),
        "na": rng.uniform(0.070, 0.075),
    }
    grid = 2 * int(1 + 0.0724 * 97.3 / pitch) + 1
    twin = replace(Twin(n_lr=n_lr, grid=grid, pitch_mm=pitch, oversampling=2, **pose), noise=noise)
    radii = tuple(rng.normal(2.5, 0.3, 60 if n_lr == 400 else 18))
    scene = Scene(radii_um=radii, gap_um=8.0)
    spheres = place_spheres(scene, n_lr * twin.pixel_um, rng)
    data = acquire(twin, exact_images(twin, build_object(twin, scene, spheres, rng)), rng)
    nominal = replace(pipeline_config(twin), na_obj=0.07, h_led_mm=98.0)
    stack = pipeline_stack(twin, data)
    leds = np.flatnonzero(bright_field(twin))
    found = {
        name: pipe._calibrate(stack, replace(nominal, calib_refit_circles=refit), leds, (False, False), True, np.pi, 2)
        for name, refit in (("initialiser", False), ("refit", True))
    }
    circles = int(found["refit"].diag["calibration"][-1]["n_accepted"])
    return {
        "true": np.array([pose[k] for k in POSE]),
        **{name: pose_of(geo) for name, geo in found.items()},
        "info": {"bright_field_leds": len(leds), "circles": circles},
    }


def pose_of(geo: pipe.Geometry) -> np.ndarray:
    """Physical pose and NA of a mirrored geometry of the pipeline, in the order of POSE (inverse of assumed_geometry)."""
    tx, ty, tz = (1e3 * t for t in geo.t_m)
    return np.array([-tz, -tx, -ty, np.degrees(geo.rz_rad - np.pi), geo.na])


def summarise_s4(folder: Path, units: Sequence[tuple]) -> None:
    """Tables and figure of S4."""
    rows, table = [], []
    for path, key, _ in units:
        unit = load_unit(path, key)
        if unit is not None:
            pitch, draw, images = path.stem.split("_")
            row = {"pitch_mm": float(pitch[5:]), "draw": draw, "images": images}
            row |= {k: unit["info"][k] for k in ("bright_field_leds", "circles")}
            row |= {f"{k}_{w}": float(unit[w][i]) for i, k in enumerate(POSE) for w in ("true", "initialiser", "refit")}
            rows.append(row)
    write_csv(folder, "S4_calibrations", rows)
    if not rows:
        return
    for pitch in sorted({r["pitch_mm"] for r in rows}, reverse=True):
        for images in ("ideal", "noise"):
            sel = [r for r in rows if r["pitch_mm"] == pitch and r["images"] == images]
            for method in ("initialiser", "refit") if sel else ():
                row = {"pitch_mm": pitch, "images": images, "method": method, "n": len(sel)}
                row["bright_field_leds"] = float(np.median([r["bright_field_leds"] for r in sel]))
                for k in POSE:
                    error = np.array([r[f"{k}_{method}"] - r[f"{k}_true"] for r in sel])
                    row |= {
                        f"{k}_bias": float(error.mean()),
                        f"{k}_sd": float(error.std(ddof=1)) if len(sel) > 1 else np.nan,
                    }
                    row[f"{k}_rms_error"] = float(np.sqrt(np.mean(error**2)))
                table.append(row)
    write_csv(folder, "S4_errors", table)
    fig, axes = new_figure(2, 3, 4.4)
    noisy = [r for r in rows if r["images"] == "noise"]
    text = {"initialiser": "initialiser of fpm-rs", "refit": "refitted to the circles"}
    for method, colour, marker in (("initialiser", ORANGE, "o"), ("refit", BLUE, "s")):
        few = [r for r in noisy if r["pitch_mm"] == 6.0]
        sel = [r for r in table if r["images"] == "noise" and r["method"] == method]
        leds = [r["bright_field_leds"] for r in sel]
        true, got = ([r[f"rot_deg_{w}"] for r in few] for w in ("true", method))
        axes[0, 0].plot(true, got, marker, color=colour, label=text[method])
        for ax, k in zip(axes.ravel()[2:5], ("rot_deg", "h_mm", "tx_mm")):
            ax.plot(leds, [r[f"{k}_rms_error"] for r in sel], marker + "-", color=colour)
    axes[0, 1].plot([r["na_true"] for r in noisy], [r["na_refit"] for r in noisy], "s", color=BLUE, mfc="none")
    axes[1, 2].errorbar(leds, [r["na_bias"] for r in sel], [r["na_sd"] for r in sel], fmt="s", color=BLUE, capsize=2)
    axes[1, 2].axhline(0, color=GREY, lw=0.6)
    for ax, span in ((axes[0, 0], (-1.6, 1.6)), (axes[0, 1], (0.0695, 0.0755))):
        ax.plot(span, span, color=GREY, lw=0.6)
    axes[0, 0].set(xlabel="true rotation [deg], 5 LEDs", ylabel="recovered rotation [deg]")
    axes[0, 1].set(xlabel="true NA", ylabel="NA from the circle radius")
    for ax, label in zip(axes.ravel()[2:5], ("rotation [deg]", "height [mm]", "shift [mm]")):
        ax.margins(y=0.15)
        ax.set(xlabel="bright-field LEDs", ylabel=f"rms error of the {label}", ylim=(0, None))
    axes[1, 2].set(xlabel="bright-field LEDs", ylabel="bias of the NA (bar: sd)")
    axes[0, 0].legend()
    save_figure(fig, folder, "S4_calibration")


# =====================================================================================================================
# 10. S5 and S8: colours and projection approximation
# =====================================================================================================================
COLOURS: dict[str, tuple[float, float]] = {"red": (0.630, 0.0410), "green": (0.525, 0.0425), "blue": (0.470, 0.0440)}
# wavelength [um] and contrast assumed for each colour. Only the red value is measured; the increase towards the blue is a
# declared input of the simulation, chosen to check that the fit returns it, not a dispersion measurement.


def study_s5(opt: Options) -> None:
    """S5. Do the three colours return the same radius for the same spheres, and is a multi-wavelength height needed?

    Varied: wavelength, with a contrast of its own in each colour (COLOURS). Same spheres, instrument and camera.
    Expected: equal radii within the scatter of S6 and optical path 2 dn R proportional to dn of the colour.
    Multi-wavelength phase unwrapping is left out on purpose. The phase of a sphere, 4 pi dn R / lambda, reaches pi only at
    R = lambda / (4 dn) = 3.8, 3.1 and 2.7 um in red, green and blue, and beyond that the fit of the complex field does not
    need an unwrapped phase; a beat wavelength of 3.1 um (red-green) would only multiply the phase noise. The first
    simulations illuminated with that beat wavelength as if it were a real source, which has no physical counterpart.
    Limits: no chromatic change of focus, magnification or pupil."""
    full = opt.size == "full"
    folder, units = opt.folder("S5"), []
    radii = tuple(np.linspace(1.75, 3.5, 8)) * 2 if full else (2.0, 2.5, 3.0, 3.5)
    for seed in range(opt.seed, opt.seed + (4 if full else 1)):
        for colour, (wavelength, dn) in COLOURS.items():
            twin = Twin(n_lr=200 if full else 112, wavelength_um=wavelength)
            scene = Scene(radii_um=radii, dn=dn, gap_um=14.0 if full else 12.0)

            def compute(twin: Twin = twin, scene: Scene = scene, seed: int = seed) -> dict:
                spheres, data = simulated_field(twin, scene, seed)
                cfg = pipeline_config(twin)
                return reconstruct_and_measure(
                    pipeline_stack(twin, data), assumed_geometry(twin, cfg), cfg, spheres, twin
                )

            units.append((folder / "units" / f"seed{seed:02d}_{colour}.npz", fingerprint(twin, scene, seed), compute))
    if finish_units("S5", units, opt):
        summarise_s5(folder, units)


def summarise_s5(folder: Path, units: Sequence[tuple]) -> None:
    """Tables and figure of S5."""
    stored = {path.stem: u for path, key, _ in units if (u := load_unit(path, key)) is not None}
    seeds = sorted(
        {name.split("_")[0] for name in stored if all(f"{name.split('_')[0]}_{c}" in stored for c in COLOURS)}
    )
    if not seeds:
        print("  S5: no field with its three colours yet")
        return
    truth = np.concatenate([stored[f"{s}_red"]["spheres"][:, 2] for s in seeds])
    fits = {
        c: {k: np.concatenate([derived(stored[f"{s}_{c}"])[k] for s in seeds]) for k in ("R", "dn", "2dnR")}
        for c in COLOURS
    }
    rows = []
    for colour, (wavelength, dn) in COLOURS.items():
        f = fits[colour]
        rows.append(
            {
                "colour": colour,
                "wavelength_um": wavelength,
                "dn_input": dn,
                "dn_fitted": float(np.nanmedian(f["dn"])),
                "spheres": int(np.isfinite(f["R"]).sum()),
                "R_error_median_pct": float(100 * np.nanmedian(f["R"] / truth - 1)),
                "R_ratio_to_red": float(np.nanmedian(f["R"] / fits["red"]["R"])),
                "R_ratio_scatter": robust_sigma(f["R"] / fits["red"]["R"]),
                "path_ratio_to_red": float(np.nanmedian(f["2dnR"] / fits["red"]["2dnR"])),
                "path_ratio_expected": dn / COLOURS["red"][1],
                "R_where_phase_is_pi_um": wavelength / (4 * dn),
            }
        )
    write_csv(folder, "S5_colours", rows)
    fig, axes = new_figure(1, 3, 2.5)
    for (colour, (wavelength, dn)), c in zip(COLOURS.items(), (ORANGE, GREEN, BLUE)):
        f = fits[colour]
        axes[0, 0].plot(truth, f["R"], "o", mfc="none", color=c, label=f"{colour}, {1e3 * wavelength:.0f} nm")
        axes[0, 1].plot(truth, f["2dnR"], "o", mfc="none", color=c)
        axes[0, 1].plot(np.sort(truth), 2 * dn * np.sort(truth), color=c, lw=0.7)
        axes[0, 2].plot(truth, 2 * np.pi * f["2dnR"] / wavelength, "o", mfc="none", color=c)
    axes[0, 0].plot(np.sort(truth), np.sort(truth), color=GREY, lw=0.7)
    axes[0, 2].axhline(np.pi, color=GREY, lw=0.7)
    for ax, label in zip(axes[0], ("fitted radius [µm]", "optical path 2ΔnR [µm]", "peak phase of the sphere [rad]")):
        ax.set(xlabel="true radius [µm]", ylabel=label)
    axes[0, 0].legend()
    save_figure(fig, folder, "S5_colours")


def exit_fields(
    spheres: np.ndarray, twin: Twin, n: int, pixel_um: float, tilts: Iterable[tuple[int, int]], slice_um: float | None
) -> Iterator[np.ndarray]:
    """Fields behind weak spheres (x, y, R, dz, dn; dz unused) centred on the plane z = 0, one for each incident plane
    wave, given by its FFT indices (row, column).

    ``slice_um`` None: projection, the wave times exp(i k0 dn thickness). Otherwise multi-slice beam propagation in the
    multi-layer Born form: in each slice of that thickness the wave scattered by the slice, (exp(i k0 dn dz) - 1) times
    the field, is added with the factor k / kz of its own direction, and the sum travels to the next slice exactly. The
    exit field is propagated back to z = 0, where the microscope is focused."""
    axis, index, f = (np.arange(n) - n / 2) * pixel_um, np.arange(n), np.fft.fftfreq(n, pixel_um)
    rho = [np.hypot(axis[:, None] - y, axis[None] - x) for x, y, *_ in spheres]
    k0, k = 2 * np.pi / twin.wavelength_um, twin.n_medium / twin.wavelength_um
    waves = (np.exp(2j * np.pi * (a * index[:, None] + b * index[None]) / n).astype(np.complex64) for a, b in tilts)
    if slice_um is None:
        path = sum(2 * s[4] * np.sqrt(np.clip(s[2] ** 2 - r**2, 0, None)) for s, r in zip(spheres, rho))
        yield from (wave * np.exp(1j * k0 * path).astype(np.complex64) for wave in waves)
        return
    kz = np.sqrt(np.maximum(k**2 - f[:, None] ** 2 - f[None] ** 2, 0.0))
    obliquity = np.divide(k, kz, out=np.zeros_like(kz), where=kz > 0.1 * k).astype(np.float32)
    half = int(np.ceil(spheres[:, 2].max() / slice_um))
    to_centre = np.exp(-2j * np.pi * half * slice_um * (kz - k)).astype(np.complex64)
    half_step = np.exp(1j * np.pi * slice_um * (kz - k)).astype(np.complex64)
    screens = []
    for z in (np.arange(-half, half) + 0.5) * slice_um:
        contrast = np.zeros((n, n))
        for sphere, r in zip(spheres, rho):
            rim = np.sqrt(
                max(sphere[2] ** 2 - z**2, 0.0)
            )  # radius of this slice of the sphere, with smooth edge pixels
            contrast += sphere[4] * np.clip((rim - r) / pixel_um + 0.5, 0, 1) * (rim > 0)
        screens.append((np.exp(1j * k0 * slice_um * contrast) - 1).astype(np.complex64))
    for wave in waves:
        spectrum = sfft.fft2(wave) * to_centre  # start in front of the largest sphere
        for screen in screens:
            spectrum *= half_step
            spectrum = (spectrum + obliquity * sfft.fft2(sfft.ifft2(spectrum) * screen)) * half_step
        yield sfft.ifft2(spectrum * to_centre)


def tilted_images(twin: Twin, spheres: np.ndarray, slice_um: float | None) -> np.ndarray:
    """Noise-free images of the spheres for every LED, with the tilts on the Fourier grid of the reconstruction. The
    object is sampled twice as finely as in the reconstruction, which the steep waves of the outer LEDs need."""
    model, u = compiled_model(twin)
    n, side = 2 * u * twin.n_lr, twin.n_lr
    pupil = pupil_function(side, twin.pixel_um, twin.wavelength_um, twin.na, twin.aberration_um) / (2 * u) ** 2
    band = np.ix_(*[np.fft.fftfreq(side, 1.0 / side).astype(int) % n] * 2)
    crops = pipe._json(model)["crop_indices"]["crops"]
    tilts = [tuple(-(crop[k] + side // 2 - u * side // 2) for k in ("start_row", "start_col")) for crop in crops]
    fields = exit_fields(spheres, twin, n, twin.pixel_um / (2 * u), tilts, slice_um)
    return np.array([np.abs(sfft.ifft2(sfft.fft2(field)[band] * pupil)) ** 2 for field in fields], np.float32)


def study_s8(opt: Options) -> None:
    """S8. How wrong is the projection approximation, a sphere as a thin phase screen, for these particles?

    The images of a few spheres are computed for every LED angle twice: with the thin-sphere model and with a multi-slice
    beam-propagation model that follows the oblique wave through the volume of the sphere. Both go through the same
    reconstruction and the same thin-sphere fit, so their difference is the error of the approximation alone.
    Expected: small at normal incidence and growing with the angle, because an oblique wave
    crosses the sphere along a tilted chord while the thin model assumes one object for all angles.
    Limits: scalar and forward-only (no polarisation, no back-reflection); it gives the size of the effect and is not a
    Mie calculation. For a weak sphere it reproduces the analytic first Born field (see the tests)."""
    full = opt.size == "full"
    twin = replace(Twin(n_lr=96 if full else 80, grid=21 if full else 7), **IDEAL)
    scene = Scene(
        radii_um=(1.7, 1.7, 2.3, 2.3, 3.0, 3.0) if full else (2.0, 2.0, 2.8, 2.8),
        dz_sd_um=0.0,
        gap_um=10.0,
        edge_um=14.0,
    )
    folder, units = opt.folder("S8"), []
    for seed in range(opt.seed, opt.seed + (3 if full else 1)):
        for name, slice_um in (("thin", None), ("multislice", 0.25 if full else 0.5)):

            def compute(seed: int = seed, slice_um: float | None = slice_um) -> dict:
                rng = np.random.default_rng([20261113, 8, seed])
                spheres = with_contrasts(place_spheres(scene, twin.n_lr * twin.pixel_um, rng), TWO_CONTRASTS)
                images = tilted_images(twin, spheres, slice_um)
                cfg = pipeline_config(twin)
                data = {"intensity": images, "valid": np.ones(images.shape, bool)}
                return reconstruct_and_measure(
                    pipeline_stack(twin, data), assumed_geometry(twin, cfg), cfg, spheres, twin
                )

            units.append(
                (
                    folder / "units" / f"seed{seed:02d}_{name}.npz",
                    fingerprint(twin, scene, seed, slice_um, TWO_CONTRASTS),
                    compute,
                )
            )
    if finish_units("S8", units, opt):
        summarise_s8(folder, units)


def summarise_s8(folder: Path, units: Sequence[tuple]) -> None:
    """Table and figure of S8."""
    rows = []
    for path, key, _ in units:
        unit = load_unit(path, key)
        if unit is not None:
            seed, model = path.stem.split("_")
            true, dn = unit["spheres"][:, 2], unit["spheres"][:, 4]
            errors = relative_errors(unit["R_um"], unit["dn"], unit["a_m_um"], true, dn)
            for i in range(len(true)):
                row = {"model": model, "seed": seed, "R_true_um": float(true[i]), "dn_true": float(dn[i])}
                row |= {f"{q}_error_pct": float(e[i]) for q, e in errors.items()} | {"chi2": float(unit["chi2"][i])}
                rows.append(row)
    write_csv(folder, "S8_projection", rows)
    if not rows:
        return
    fig, axes = new_figure(1, 4, 2.6, sharex=True)
    for ax, (q, label) in zip(axes[0], ERROR_LABELS.items()):
        ax.axhline(0, color=GREY, lw=0.6)
        for model, filled in (("thin", False), ("multislice", True)):
            for dn, colour, shift in zip(TWO_CONTRASTS, (BLUE, ORANGE), (-0.03, 0.03)):
                sel = [r for r in rows if r["model"] == model and r["dn_true"] == dn]
                x, y = [r["R_true_um"] + shift for r in sel], [r[f"{q}_error_pct"] for r in sel]
                text = f"{'multi-slice' if filled else 'thin sphere'}, Δn = {dn:.3f}"
                ax.plot(x, y, "o", color=colour, mfc=colour if filled else "none", label=text)
        ax.set(xlabel="true radius [µm]", ylabel=f"error of the {label} [%]")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    save_figure(fig, folder, "S8_projection")


# =====================================================================================================================
# 11. S9: which setting of the reconstruction biases the radius
# =====================================================================================================================
REFINED = Solver(recover_pupil=True)  # EPRY as it is usually run
SOLVER_VARIANTS: dict[str, tuple[Solver, dict, float]] = {  # S9: solver, changes of the instrument, pupil error [um]
    "Fpie only": (replace(SOLVER, epry=0), {}, 0.0),
    "fixed pupil, 10 it": (replace(SOLVER, epry=10), {}, 0.0),
    "fixed pupil, 60 it": (SOLVER, {}, 0.0),
    "refined pupil, 10 it": (replace(REFINED, epry=10), {}, 0.0),
    "refined pupil, 20 it": (replace(REFINED, epry=20), {}, 0.0),
    "refined pupil, 30 it": (replace(REFINED, epry=30), {}, 0.0),
    "refined pupil, 60 it": (REFINED, {}, 0.0),
    "refined pupil, 100 it": (replace(REFINED, epry=100), {}, 0.0),
    "refined pupil, step 0.03": (replace(REFINED, pupil_step=0.03), {}, 0.0),
    "refined pupil, step 0.01": (replace(REFINED, pupil_step=0.01), {}, 0.0),
    "fixed pupil, frame gains": (replace(SOLVER, recover_gains=True), {}, 0.0),
    "refined pupil, frame gains": (replace(REFINED, recover_gains=True), {}, 0.0),
    "fixed pupil, BF flat field": (SOLVER, {"flat_field": "bright field"}, 0.0),
    "fixed pupil, full flat field": (SOLVER, {"flat_field": "all"}, 0.0),
    "refined pupil, BF flat field": (REFINED, {"flat_field": "bright field"}, 0.0),
    "refined pupil, full flat field": (REFINED, {"flat_field": "all"}, 0.0),
    "fixed pupil 10 µm wrong": (SOLVER, {}, 10.0),
    "refined pupil 10 µm wrong": (REFINED, {}, 10.0),
}


def study_s9(opt: Options) -> None:
    """S9. Which setting of the reconstruction biases the radius, and which one does not?

    Same images and true calibration in every unit; spheres of the two measured contrasts, reported apart. Varied: Fpie
    alone; EPRY with 10 to 100 iterations; its pupil step; the pupil kept at its calibrated value; gains per frame
    recovered; true brightness of the bright-field LEDs, or of all of them, divided out. Two variants start from a pupil
    whose defocus along x is wrong by 10 um, since a fixed pupil keeps its error and a refined one could correct it.
    Expected: with the refined pupil the errors depend on the number of iterations; with the fixed pupil they do not.
    Established: switching the refinement off removes the bias. Not established: why the refinement causes it. Dividing
    out the true LED brightness does not cure it, so unequal LEDs are not the main reason.
    Limits: the other variants assume the true pupil; larger errors of it are in S7."""
    full = opt.size == "full"
    twin = Twin(n_lr=200 if full else 96)
    radii = np.repeat(np.linspace(1.9, 2.9, 5 if full else 3), 4 if full else 2)
    scene = Scene(radii_um=tuple(np.round(radii, 3)), gap_um=14.0 if full else 10.0)
    folder, units = opt.folder("S9"), []
    for seed in range(opt.seed, opt.seed + (4 if full else 1)):
        for i, (solver, changes, error) in enumerate(SOLVER_VARIANTS.values()):
            dzx, dzy, dz45 = twin.aberration_um
            assumed = replace(twin, aberration_um=(dzx + error, dzy, dz45))

            def compute(
                seed: int = seed, solver: Solver = solver, changes: dict = changes, assumed: Twin = assumed
            ) -> dict:
                spheres, images = cached_images(twin, scene, seed, folder, TWO_CONTRASTS)
                data = acquire(replace(twin, **changes), images, np.random.default_rng([20261113, seed, 1]))
                cfg = pipeline_config(twin)
                stack = pipeline_stack(twin, data)
                return reconstruct_and_measure(stack, assumed_geometry(assumed, cfg), cfg, spheres, twin, solver=solver)

            key = fingerprint(twin, scene, seed, solver, changes, error, TWO_CONTRASTS)
            units.append((folder / "units" / f"seed{seed:02d}_variant{i:02d}.npz", key, compute))
    if finish_units("S9", units, opt):
        summarise_s9(folder, units)


def summarise_s9(folder: Path, units: Sequence[tuple]) -> None:
    """Table and figure of S9: bias and scatter of radius, contrast and optical path, and chi2, for each contrast."""
    rows = []
    for i, name in enumerate(SOLVER_VARIANTS):
        stored = [u for path, key, _ in units if path.stem.endswith(f"variant{i:02d}") and (u := load_unit(path, key))]
        if not stored:
            continue
        true, dn_true = (np.concatenate([u["spheres"][:, k] for u in stored]) for k in (2, 4))
        radius, dn, free, chi2 = (np.concatenate([u[c] for u in stored]) for c in ("R_um", "dn", "a_m_um", "chi2"))
        errors = relative_errors(radius, dn, free, true, dn_true)
        for contrast in TWO_CONTRASTS:
            m = (dn_true == contrast) & np.isfinite(radius)
            row = {"variant": name, "dn_true": contrast, "spheres": int(m.sum())}
            for q, e in errors.items():
                row |= {
                    f"{q}_bias_pct": float(np.median(e[m])) if m.any() else np.nan,
                    f"{q}_scatter_pct": robust_sigma(e[m]),
                }
            rows.append(row | {"chi2_median": float(np.median(chi2[m])) if m.any() else np.nan})
    write_csv(folder, "S9_solver", rows)
    if not rows:
        return
    names = list(dict.fromkeys(r["variant"] for r in rows))
    fig, axes = new_figure(1, 4, 4.2, sharey=True)
    for contrast, colour, shift in zip(TWO_CONTRASTS, (BLUE, ORANGE), (0.14, -0.14)):
        sel = [r for r in rows if r["dn_true"] == contrast]
        y = [len(names) - 1 - names.index(r["variant"]) + shift for r in sel]
        for ax, q in zip(axes[0], ("R", "dn", "2dnR")):
            bias, scatter = ([r[f"{q}_{k}_pct"] for r in sel] for k in ("bias", "scatter"))
            ax.errorbar(bias, y, xerr=scatter, fmt="o", color=colour, capsize=2, label=f"Δn = {contrast:.3f}")
        axes[0, 3].plot([r["chi2_median"] for r in sel], y, "o", color=colour)
    for ax, q in zip(axes[0], ("R", "dn", "2dnR")):
        ax.axvline(0, color=GREY, lw=0.6)
        ax.set_xlabel(f"error of {q.replace('dn', 'Δn')} [%]")
    axes[0, 3].set(xscale="log", xlabel="χ² of the sphere fit")
    axes[0, 3].set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0, 3].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0, 0].set_yticks(range(len(names)), names[::-1])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save_figure(fig, folder, "S9_solver")


# =====================================================================================================================
# 12. S10: what sets the size of the bias caused by the refined pupil
# =====================================================================================================================
def study_s10(opt: Options) -> None:
    """S10. How does the bias of the refined pupil depend on the size of the crop, the number of spheres and the iterations?

    One field is simulated and its images are cropped around the centre, so that the same spheres, with the same noise,
    are reconstructed from fields of different size. Varied: side of the crop, iterations of EPRY with the refined pupil
    (10, 60, 200; the fixed pupil is the reference), and number of spheres (a second field with six).
    Expected: no bias with the fixed pupil. fpm-rs divides each update of the pupil by the largest |O|^2, the undiffracted
    light, which grows with the area of the crop, so the bias of the refined pupil was predicted to shrink in a larger
    crop. The full run contradicts that prediction: compare the same spheres in S10_same_spheres.csv.
    Limits: one field of each kind; crops share few spheres, and a larger crop also holds more of them."""
    full = opt.size == "full"
    twin = Twin(n_lr=opt.n_lr or (200 if full else 96))
    scale = (twin.n_lr / 200) ** 2
    dense = Scene(
        radii_um=tuple(np.repeat(np.linspace(1.9, 2.9, 5), 2 * round(2 * scale)) if full else (2.0, 2.0, 2.8, 2.8))
    )
    sparse = replace(dense, radii_um=(1.9, 1.9, 2.4, 2.4, 2.9, 2.9) if full else (2.4, 2.4))
    sides = [2 * round(f * twin.n_lr / 2) for f in (0.5, 0.7, 1.0)] if full else [64, 96]
    refined = {n: replace(REFINED, epry=n) for n in ((10, 60, 200) if full else (10, 30))}
    folder, units = opt.folder("S10"), []
    runs = [
        ("dense", dense, side, name, solver) for side in sides for name, solver in {**refined, "fixed": SOLVER}.items()
    ]
    runs += [("sparse", sparse, twin.n_lr, name, solver) for name, solver in ((60, REFINED), ("fixed", SOLVER))]
    for kind, scene, side, name, solver in runs:

        def compute(kind: str = kind, scene: Scene = scene, side: int = side, solver: Solver = solver) -> dict:
            spheres, images = cached_images(twin, scene, opt.seed, folder / kind, TWO_CONTRASTS)
            data = acquire(twin, images, np.random.default_rng([20261113, opt.seed, 1]))
            cut = (twin.n_lr - side) // 2
            data = {k: np.ascontiguousarray(v[:, cut : cut + side, cut : cut + side]) for k, v in data.items()}
            seen = replace(twin, n_lr=side)
            inside = np.abs(spheres[:, :2]).max(1) < side * twin.pixel_um / 2 - 9.0
            cfg = pipeline_config(seen)
            stack = pipeline_stack(seen, data)
            return reconstruct_and_measure(
                stack, assumed_geometry(seen, cfg), cfg, spheres[inside], seen, solver=solver
            )

        key = fingerprint(twin, scene, opt.seed, side, solver, TWO_CONTRASTS)
        units.append((folder / "units" / f"{kind}_{side}px_{name}.npz", key, compute))
    if finish_units("S10", units, opt):
        summarise_s10(folder, units)


def same_spheres_s10(stored: dict[str, dict]) -> list[dict]:
    """Radius errors of the spheres that two crops of the dense field share, sphere by sphere, for each solver."""
    units = {
        (int(side[:-2]), solver): u
        for name, u in stored.items()
        for kind, side, solver in [name.split("_")]
        if kind == "dense"
    }
    sides, solvers = sorted({k[0] for k in units}), list(dict.fromkeys(k[1] for k in units))
    rows = []
    for i, small in enumerate(sides):
        for large in sides[i + 1 :]:
            for solver in solvers:
                if (small, solver) not in units or (large, solver) not in units:
                    continue
                errors = []
                for unit in (units[small, solver], units[large, solver]):
                    e = 100 * (unit["R_um"] / unit["spheres"][:, 2] - 1)
                    errors.append({tuple(s[:2]): (s[4], x) for s, x in zip(unit["spheres"], e) if np.isfinite(x)})
                for contrast in TWO_CONTRASTS:
                    shared = [k for k, (dn, _) in errors[0].items() if dn == contrast and k in errors[1]]
                    if not shared:
                        continue
                    e_small, e_large = (np.array([e[k][1] for k in shared]) for e in errors)
                    rows.append(
                        {
                            "side_small_px": small,
                            "side_large_px": large,
                            "epry": solver,
                            "dn_true": contrast,
                            "spheres": len(shared),
                            "R_bias_small_pct": float(np.median(e_small)),
                            "R_bias_large_pct": float(np.median(e_large)),
                            "small_minus_large_median_pct": float(np.median(e_small - e_large)),
                            "small_minus_large_min_pct": float(np.min(e_small - e_large)),
                            "small_minus_large_max_pct": float(np.max(e_small - e_large)),
                        }
                    )
    return rows


def summarise_s10(folder: Path, units: Sequence[tuple]) -> None:
    """Tables and figure of S10: errors for each contrast in each crop, and for the spheres shared by two crops."""
    stored = {path.stem: unit for path, key, _ in units if (unit := load_unit(path, key)) is not None}
    dense = [u["spheres"] for name, u in stored.items() if name.startswith("dense")]
    if not dense:
        print("  S10: no unit of the dense field yet")
        return
    central = {tuple(s[:2]) for s in min(dense, key=len)}
    rows = []
    for name, unit in stored.items():
        kind, side, solver = name.split("_")
        true, dn_true = unit["spheres"][:, 2], unit["spheres"][:, 4]
        errors = relative_errors(unit["R_um"], unit["dn"], unit["a_m_um"], true, dn_true)
        in_all = np.array([tuple(s[:2]) in central for s in unit["spheres"]])
        for contrast in TWO_CONTRASTS:
            m = (dn_true == contrast) & np.isfinite(unit["R_um"])
            row = {
                "field": kind,
                "side_px": int(side[:-2]),
                "epry": solver,
                "dn_true": contrast,
                "spheres": int(m.sum()),
            }
            for q in ("R", "dn", "2dnR"):
                row |= {f"{q}_bias_pct": float(np.median(errors[q][m])) if m.any() else np.nan}
            row["R_scatter_pct"] = robust_sigma(errors["R"][m])
            row["R_bias_central_pct"] = float(np.median(errors["R"][m & in_all])) if (m & in_all).any() else np.nan
            rows.append(row | {"chi2_median": float(np.median(unit["chi2"][m])) if m.any() else np.nan})
    write_csv(folder, "S10_crop", rows)
    write_csv(folder, "S10_same_spheres", same_spheres_s10(stored))
    fig, axes = new_figure(1, 2, 2.8, sharey=True)
    sides = sorted({r["side_px"] for r in rows})
    colours = plt.cm.viridis(np.linspace(0, 0.8, len(sides)))
    for ax, contrast in zip(axes[0], TWO_CONTRASTS):
        ax.axhline(0, color=GREY, lw=0.6)
        for side, colour in zip(sides, colours):
            sel = [r for r in rows if r["side_px"] == side and r["dn_true"] == contrast and r["field"] == "dense"]
            line = sorted((int(r["epry"]), r["R_bias_pct"], r["spheres"]) for r in sel if r["epry"] != "fixed")
            ax.plot([p[0] for p in line], [p[1] for p in line], "o-", color=colour, label=f"{side} px, refined pupil")
            ax.plot(
                [SOLVER.epry] * len(sel),
                [r["R_bias_pct"] if r["epry"] == "fixed" else np.nan for r in sel],
                "x",
                color=colour,
            )
        few = [r for r in rows if r["field"] == "sparse" and r["dn_true"] == contrast and r["epry"] != "fixed"]
        ax.plot(
            [int(r["epry"]) for r in few],
            [r["R_bias_pct"] for r in few],
            "D",
            mfc="none",
            color=ORANGE,
            label="few spheres",
        )
        ax.text(0.03, 0.95, f"Δn = {contrast:.3f}", transform=ax.transAxes, va="top")
        ax.set(xlabel="EPRY iterations", ylabel="error of the radius [%]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="k", marker="x", ls=""))
    fig.legend(handles, [*labels, "same crops, fixed pupil"], loc="outside upper center", ncol=5)
    save_figure(fig, folder, "S10_crop")


# =====================================================================================================================
# 13. Command line
# =====================================================================================================================
STUDIES: dict[str, Callable[[Options], None]] = {
    "S1": study_s1,
    "S2": study_s2,
    "S3": study_s3,
    "S4": study_s4,
    "S5": study_s5,
    "S6": study_s6,
    "S7": study_s7,
    "S8": study_s8,
    "S9": study_s9,
    "S10": study_s10,
}


def parse_shard(text: str) -> tuple[int, int]:
    """'i/n' with 0 <= i < n."""
    i, n = (int(v) for v in text.split("/"))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError("shard must be i/n with 0 <= i < n")
    return i, n


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Simulations of the Fourier ptychographic microscope.")
    parser.add_argument("studies", nargs="*", metavar="STUDY", help=f"{', '.join(STUDIES)} or all")
    parser.add_argument("--list", action="store_true", help="list the studies and exit")
    parser.add_argument("--size", choices=("quick", "full"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("simulation_results"))
    parser.add_argument("--seed", type=int, default=0, help="seed of the first simulated field")
    parser.add_argument(
        "--shard", type=parse_shard, default=(0, 1), metavar="i/n", help="compute only block i of n of the units"
    )
    parser.add_argument("--summary", action="store_true", help="only tables and figures from the saved units")
    parser.add_argument(
        "--cases", nargs="+", choices=S7_CASES, default=(), metavar="CASE", help="compute only these cases of S7"
    )
    parser.add_argument("--n-lr", type=int, help="side of the simulated crop in S6, S7 and S10 [px]")
    parser.add_argument("--contrast", type=float, help=f"index contrast of the spheres in S7 (default {Scene.dn})")
    args = parser.parse_args(argv)
    if args.list:
        for name, study in STUDIES.items():
            print(f"{name}  {study.__doc__.splitlines()[0][4:].strip()}")
        return 0
    names = list(STUDIES) if args.studies in ([], ["all"]) else args.studies
    unknown = [n for n in names if n not in STUDIES]
    if unknown:
        parser.error(f"unknown study {', '.join(unknown)}; choose from {', '.join(STUDIES)}")
    if args.contrast is not None and args.contrast <= 0:
        parser.error("--contrast must be positive")
    opt = Options(args.out, args.size, args.seed, args.shard, args.summary, tuple(args.cases), args.n_lr, args.contrast)
    for name in names:
        start = time.time()
        print(f"== {name} ({args.size})", flush=True)
        STUDIES[name](opt)
        print(f"== {name} done in {time.time() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
