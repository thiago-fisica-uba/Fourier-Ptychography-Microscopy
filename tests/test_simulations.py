"""Fast checks of simulations/fpm_simulations.py: physics of the forward model, conventions, statistics and command line."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "simulations" / "fpm_simulations.py"
sys.path.insert(0, str(SCRIPT.parent))
import fpm_simulations as sim

SMALL = replace(sim.Twin(n_lr=64, grid=5, margin_px=64, taper_px=48, oversampling=4), **sim.IDEAL)


def test_peak_phase_of_a_sphere():
    q = sim.sphere_scattering(2.5, 0.041, 0.0, 0.63, 1.478, 0.1)
    centre = q.shape[0] // 2
    assert np.angle(1 + q[centre, centre]) == pytest.approx(4 * np.pi * 0.041 * 2.5 / 0.63, rel=2e-3)
    assert abs(q[0, 0]) == 0


def test_propagation_and_pupil_conserve_energy():
    focused = sim.sphere_scattering(2.5, 0.041, 0.0, 0.63, 1.478, 0.2)
    defocused = sim.sphere_scattering(2.5, 0.041, 8.0, 0.63, 1.478, 0.2)
    assert np.sum(np.abs(defocused) ** 2) == pytest.approx(np.sum(np.abs(focused) ** 2), rel=1e-6)
    aberrated = sim.pupil_function(64, 1.28, 0.63, 0.0724, (110, 36, -9))
    flat = sim.pupil_function(64, 1.28, 0.63, 0.0724, (0, 0, 0))
    assert np.allclose(np.abs(aberrated), np.abs(flat))


@pytest.mark.parametrize("tilt", [(0, 0), (-18, 10)])
def test_multislice_equals_the_analytic_born_field_of_a_weak_sphere(tilt):
    """First Born: i k0 dn (k / kz) times the 3-D Fourier transform of the ball at the scattering vector."""
    twin, n, pixel, radius, dn = sim.Twin(), 192, 0.15, 1.5, 1e-4
    field = next(sim.exit_fields(np.array([[0.0, 0.0, radius, 0.0, dn]]), twin, n, pixel, [tilt], 0.1))
    rows, cols = np.indices((n, n))
    incident = np.exp(2j * np.pi * (tilt[0] * rows + tilt[1] * cols) / n)
    f, k = np.fft.fftfreq(n, pixel), twin.n_medium / twin.wavelength_um
    kz = np.sqrt(k**2 - f[:, None] ** 2 - f[None] ** 2 + 0j).real
    fy, fx = tilt[0] / (n * pixel), tilt[1] / (n * pixel)
    q = (
        2
        * np.pi
        * radius
        * np.sqrt((f[:, None] - fy) ** 2 + (f[None] - fx) ** 2 + (kz - np.sqrt(k**2 - fx**2 - fy**2)) ** 2)
    )
    q = np.maximum(q, 1e-6)
    ball = 4 * np.pi * radius**3 * (np.sin(q) - q * np.cos(q)) / q**3
    seen = np.hypot(f[:, None], f[None]) < 0.115  # the waves that enter the objective
    phase = np.exp(-2j * np.pi * (f[:, None] + f[None]) * n * pixel / 2) * np.exp(1j * np.pi * (tilt[0] + tilt[1]))
    born = 1j * 2 * np.pi / twin.wavelength_um * dn * (k / np.maximum(kz, 1e-9)) * ball * phase / pixel**2
    computed = np.fft.fft2(field - incident)
    assert np.abs(computed - born)[seen].max() < 0.03 * np.abs(born)[seen].max()


def test_multislice_keeps_the_energy_flux():
    twin = sim.Twin()
    field = next(sim.exit_fields(np.array([[0.0, 0.0, 2.5, 0.0, 0.041]]), twin, 96, 0.3, [(0, 0)], 0.25))
    f, k = np.fft.fftfreq(96, 0.3), twin.n_medium / twin.wavelength_um
    kz = np.sqrt(np.maximum(k**2 - f[:, None] ** 2 - f[None] ** 2, 0))
    assert np.sum(kz * np.abs(np.fft.fft2(field)) ** 2) / (k * 96**4) == pytest.approx(1.0, abs=0.01)


def test_overlap_formula_against_counting():
    axis = np.linspace(-1.5, 2.5, 2001)
    x, y = np.meshgrid(axis, axis)
    for distance in (0.0, 0.4, 1.0, 1.7, 2.3):
        common = ((x**2 + y**2 < 1) & ((x - distance) ** 2 + y**2 < 1)).sum() / (x**2 + y**2 < 1).sum()
        assert sim.disc_overlap(distance, 1.0) == pytest.approx(common, abs=2e-3)


def test_photon_transfer_returns_gain_and_read_noise():
    twin = sim.Twin()

    def frames(level: float, repeat: int) -> np.ndarray:
        rng = np.random.default_rng([int(level), repeat])
        return sim.camera_frames(twin, np.full((1, 300, 300), level / twin.signal_dn_ms), np.ones(1), rng)[0][0]

    _, _, gain, read = sim.photon_transfer(twin, frames, np.geomspace(5, 2800, 12))
    assert gain == pytest.approx(twin.gain_dn_e, rel=0.02)
    assert read == pytest.approx(twin.read_dn2 + 1 / 12, rel=0.06)


def test_exact_images_equal_the_simulator_of_the_pipeline():
    twin = replace(
        SMALL, grid=3, led_size_mm=0.5, led_sub=2, aberration_um=(0.0, 0.0, 0.0), rot_deg=2.0, oversampling=3
    )
    scene = sim.Scene(radii_um=(2.5,), dz_sd_um=0.0, background_rad=1e-9, edge_um=30.0)
    obj = sim.build_object(twin, scene, np.array([[4.0, -6.0, 2.5, 0.0]]), np.random.default_rng(0))
    cfg = sim.pipe.SimCfg(
        n_lr=64, lam_um=0.63, na=twin.na, h_mm=twin.h_mm, tx_mm=twin.tx_mm, ty_mm=twin.ty_mm, rz_deg=2.0, s_hr=3
    )
    context = sim.pipe.sim_context(cfg, 64 + 2 * 64)
    images = sim.exact_images(twin, obj)
    row, col, _ = sim.led_table(twin)
    for j in (1, 4, 8):
        reference = sim.pipe.sim_crop(cfg, sim.pipe.sim_image_led(cfg, context, obj, (row[j], col[j])))
        assert np.abs(images[j] - reference).max() < 2e-3 * max(reference.max(), 1e-2)


def test_sign_conventions_of_simulator_and_reconstruction_agree():
    """A lateral shift, a rotation, an astigmatic pupil and an asymmetric object: any flipped sign breaks the match."""
    twin = replace(SMALL, n_lr=192, margin_px=0, tx_mm=1.0, ty_mm=0.4, rot_deg=3.0)
    scene = sim.Scene(radii_um=(2.5,), dz_sd_um=0.0, background_rad=1e-9)
    spheres = np.array([[10.0, -20.0, 2.5, 0.0], [-15.0, 5.0, 3.0, 0.0], [20.0, 25.0, 2.0, 0.0]])
    truth = sim.on_reconstruction_grid(twin, scene, spheres, sim.compiled_model(twin)[1], np.random.default_rng(0))
    library = sim.plane_wave_images(twin, truth)
    exact = sim.exact_images(
        replace(twin, n_lr=64, margin_px=64, oversampling=4),
        sim.build_object(
            replace(twin, n_lr=64, margin_px=64, oversampling=4), scene, spheres, np.random.default_rng(0)
        ),
    )
    row, col, _ = sim.led_table(twin)
    for led in ((17, 15), (19, 15), (18, 17), (16, 17)):
        j = int(np.flatnonzero((row == led[0]) & (col == led[1]))[0])
        assert np.corrcoef(library[j][80:112, 80:112].ravel(), exact[j][16:48, 16:48].ravel())[0, 1] > 0.98


@pytest.mark.parametrize("mirror", [True, False])
def test_calibration_recovers_a_known_rotation(mirror):
    """Regression: the initialiser of fpm-rs alone returns about half of the rotation, and its sign was once inverted."""
    twin = replace(
        sim.Twin(n_lr=200, grid=3, oversampling=2), tx_mm=0.1, ty_mm=0.0, rot_deg=2.0, led_sub=1, led_size_mm=0.0
    )
    rng = np.random.default_rng(5)
    scene = sim.Scene(radii_um=tuple(rng.normal(2.5, 0.3, 18)), gap_um=8.0)
    spheres = sim.place_spheres(scene, twin.n_lr * twin.pixel_um, rng)
    data = sim.acquire(twin, sim.exact_images(twin, sim.build_object(twin, scene, spheres, rng)), rng)
    cfg = replace(sim.pipeline_config(twin), na_obj=0.07, h_led_mm=98.0)
    leds = np.flatnonzero(sim.bright_field(twin))
    start = np.pi if mirror else 0.0
    geo = sim.pipe._calibrate(sim.pipeline_stack(twin, data), cfg, leds, (False, False), mirror, start, 2)
    assert np.degrees(geo.rz_rad - start) == pytest.approx(2.0, abs=0.3)
    assert abs(geo.t_m[0]) * 1e3 == pytest.approx(0.1, abs=0.15)
    assert geo.na == pytest.approx(twin.na, abs=0.002)


def test_radius_recovered_from_ideal_images():
    twin = replace(sim.Twin(n_lr=96, grid=13), **sim.IDEAL)
    spheres = np.array(
        [
            [-30.0, -25.0, 2.0, 0.0],
            [25.0, -28.0, 2.5, 0.0],
            [0.0, 5.0, 3.0, 0.0],
            [-28.0, 30.0, 2.25, 0.0],
            [30.0, 27.0, 2.75, 0.0],
        ]
    )
    scene = sim.Scene(radii_um=tuple(spheres[:, 2]), background_rad=1e-6)
    _, u = sim.compiled_model(twin)
    truth = sim.on_reconstruction_grid(twin, scene, spheres, u, np.random.default_rng(0))
    data = {"intensity": sim.plane_wave_images(twin, truth).astype(np.float32), "valid": np.ones((169, 96, 96), bool)}
    cfg = sim.pipeline_config(twin)
    unit = sim.reconstruct_and_measure(
        sim.pipeline_stack(twin, data), sim.assumed_geometry(twin, cfg), cfg, spheres, twin
    )
    assert not unit["info"]["inverted"]
    assert np.all(np.abs(unit["R_um"] / spheres[:, 2] - 1) < 0.02)
    assert np.all(np.abs(unit["dn"] / scene.dn - 1) < 0.05)


def test_wrong_calibrations_change_one_parameter():
    twin = sim.Twin()
    assert sim.assumed_calibration(twin, "h+").h_mm == pytest.approx(twin.h_mm + 2.0)
    assert sim.assumed_calibration(twin, "na-").na == pytest.approx(twin.na - 0.002)
    dzx, dzy, dz45 = sim.assumed_calibration(twin, "astig+").aberration_um
    assert (
        (dzx + dzy) / 2 == pytest.approx(73.0)
        and (dzx - dzy) / 2 == pytest.approx(37.0 * 4 / 3)
        and dz45 == pytest.approx(-12.0)
    )
    assert sim.assumed_calibration(twin, "no_astig").aberration_um == pytest.approx((73.0, 73.0, 0.0))
    for case in ("base", "repeat1", "null1", "it30"):
        assert sim.assumed_calibration(twin, case) == twin
    used = sim.leds_of_case(twin, "null1", 0)
    assert len(used) == len(sim.leds_used(twin)) - 22 and set(np.flatnonzero(sim.bright_field(twin))) <= set(used)
    assert not np.array_equal(used, sim.leds_of_case(twin, "null2", 0))


def test_shards_cover_every_unit_once():
    units = list(range(23))
    assert [u for i in range(4) for u in sim.shard_of(units, (i, 4))] == units


def test_units_and_summary_round_trip(tmp_path):
    """Invented S7 units with a known effect: the summary must return it, and other settings must be refused."""
    spheres, rng, units = np.array([[0.0, 0.0, r, 0.0] for r in np.linspace(2, 3, 12)]), np.random.default_rng(0), []
    for seed in range(3):
        for case in sim.S7_CASES:
            change = {"h+": 1.02, "h-": 1 / 1.02}.get(case, 1.0)
            path = tmp_path / "units" / f"seed{seed:02d}_{case}.npz"
            unit = {c: np.ones(12) for c in sim.SPHERE_COLUMNS} | {
                "R_um": spheres[:, 2] * change * rng.normal(1, 1e-4, 12),
                "spheres": spheres,
            }
            sim.save_unit(path, "key", unit, iterations=50, inverted=False, heldout_chi2=1.0)
            units.append((path, "key", None))
    units += [
        (tmp_path / "units" / f"seed07_{case}.npz", "key", None) for case in sim.S7_CASES
    ]  # a field never computed
    sim.summarise_s7(tmp_path, units, sim.Twin())
    lines = (tmp_path / "S7_effects.csv").read_text().splitlines()
    row = dict(zip(lines[0].split(","), next(v for v in lines if v.startswith("h+,")).split(",")))
    assert float(row["R_pct"]) == pytest.approx(2.0, abs=0.05) and int(row["spheres_paired"]) == 36
    slope = next(
        v for v in (tmp_path / "S7_sensitivity.csv").read_text().splitlines() if v.startswith("h,") and ",R," in v
    )
    assert float(slope.split(",")[4]) == pytest.approx(np.log(1.02) / 2, rel=0.02)
    assert (tmp_path / "S7_effects.png").exists()
    with pytest.raises(ValueError, match="other settings"):
        sim.load_unit(units[0][0], "another key")


def test_command_line_lists_the_studies():
    text = subprocess.run([sys.executable, str(SCRIPT), "--list"], capture_output=True, text=True, check=True).stdout
    assert [line.split()[0] for line in text.splitlines()] == list(sim.STUDIES)


def test_crops_are_compared_on_the_same_spheres():
    small = {"spheres": np.array([[0.0, 0, 2, 0, 0.02], [5, 0, 2, 0, 0.02]]), "R_um": np.array([2.2, np.nan])}
    large = {"spheres": np.array([[9.0, 9, 2, 0, 0.02], [5, 0, 2, 0, 0.02], [0, 0, 2, 0, 0.02]])}
    large["R_um"] = np.array([4.0, 2.1, 2.1])
    rows = sim.same_spheres_s10({"dense_100px_60": small, "dense_200px_60": large, "sparse_200px_60": large})
    assert len(rows) == 1 and rows[0]["spheres"] == 1  # one is only in the large crop, one was not found in the small
    assert rows[0]["small_minus_large_median_pct"] == pytest.approx(5.0)


def test_every_s7_case_uses_the_leds_of_the_true_calibration():
    twin = sim.Twin(n_lr=200)
    used = set(sim.leds_used(twin))
    assert len(used) == 437
    assert set(sim.leds_used(sim.assumed_calibration(twin, "shift-"))) != used  # it would let in a transition LED
    leds = {case: set(sim.leds_of_case(twin, case, 0)) for case in sim.S7_CASES}
    assert all(leds[c] == used for c in leds if not c.startswith(("null", "half")))
    bright = set(np.flatnonzero(sim.bright_field(twin)))
    assert all(chosen <= used and bright <= chosen for chosen in leds.values())
    assert leds["half_A"] | leds["half_B"] == used and leds["half_A"] & leds["half_B"] == bright
