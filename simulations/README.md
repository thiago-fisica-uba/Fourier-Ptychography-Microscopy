# Simulations

One program, `fpm_simulations.py`, with every simulation of the project. The reconstruction is always
[fpm-rs](https://pypi.org/project/fpm-rs/) (H. E. Grecco). From S2 on, the simulated images go through the functions of the
real-data program (`../analysis/fpm_pipeline.py`): same reconstruction, same detection, same sphere fit.
`PROVENANCE.md` says which older study each one replaces.

## Run

Python 3.12 or later, with `fpm-rs==0.2.0b3`, `numpy`, `scipy`, `matplotlib`, `tifffile` and `psutil`.

```
python fpm_simulations.py --list
python fpm_simulations.py S1 S4 --size quick --out results         # a check that everything runs
python fpm_simulations.py S7 --size full --out results --shard 0/4 # one of four processes
python fpm_simulations.py S7 --size full --out results --summary   # tables and figures from what is saved
python -m pytest ../tests/test_simulations.py                      # fast checks of the physics and of the code
```

- Results go to `<out>/<study>_<size>/`: CSV tables, PNG and PDF figures and, for S2-S10, one small file per unit in
  `units/`. A run that stops goes on where it was. Units made with other settings are refused, not mixed; a change of
  `fpm_pipeline.py` is not detected, so delete the units that depend on it.
- `--shard i/n` splits the units among processes. No shard writes the summary; ask for it at the end with `--summary`.
- `--cases recalibrated mirrored` computes only those cases of S7.
- `--seed` changes the simulated fields. `--n-lr 400` simulates S6, S7 and S10 with the crop size of the measurements.
- The solver settings are the constant `SOLVER` at the top of the file: 30 Fpie iterations, then 60 of EPRY with the pupil
  kept at its calibrated value and no early stop. S9 is the reason.
- Use one thread per process: `OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

`quick` checks that the code works; its numbers come from one small field and are not results.

## Figures

**S1_sanity.** A known object is imaged and reconstructed with fpm-rs. (a) Error of the field, over the frequencies that
some LED covers, against iterations for three solvers. (b) Correlation between reconstruction and truth at each spatial
frequency for several array sizes; dotted lines mark the synthetic NA. (c) NA where that correlation falls to 0.5.
Expected: errors that fall with the iterations, and points near the diagonal in (c).

**S2_design.** LED pitch, array height and number of LEDs, varied one at a time around the experiment (dotted lines). Rows:
Fourier coverage, error of the reconstructed field, error of the fitted radius; colours: point LEDs and LEDs 3 mm wide
reconstructed as points. Expected: errors grow when neighbouring pupils stop overlapping, and resolution is lost when the
array covers a small angle.

**S3_noise.** (a) Photon transfer of synthetic flat frames from this program and from the camera model of fpm-rs; the line
is what was put in. (b) Phase of the background and (c) error of the radius (median and robust scatter) with one
imperfection of the images at a time. Expected: points on the line in (a); in (b) and (c), no effect of the noise at the
exposures used, and a clear one when they are cut by 100.

**S4_calibration.** Pose of the LED array and NA recovered from the bright-field circles, for arrays misplaced at random.
(a) Recovered against true rotation with the five bright-field LEDs of the experiment: pose returned by the initialiser of
fpm-rs, and the same after a least-squares fit to the circles, which is what the real-data program uses. (b) NA from the
circle radius against the true one. (c)-(e) Error of rotation, height and shift, and (f) bias of the NA, against the number
of bright-field LEDs. Expected: the refitted rotation on the diagonal; an NA slightly too large. More bright-field LEDs do
not improve the calibration here: with noise the initialiser finds only four circles whatever the pitch (column `circles`
of `S4_calibrations.csv`), and the height comes out up to 1 mm too small with the finer pitches.

**S5_colours.** The same spheres in red, green and blue. (a) Fitted against true radius. (b) Optical path; lines are the
input. (c) Peak phase; the line is π. Expected: one radius for all colours and an optical path that follows the contrast
given to each colour.

**S6_accuracy.** Error of the fitted radius, contrast and optical path and of the fit-free radius for spheres of known size
and of the two contrasts found in the measurements (median and 16-84 % range), with the images of the experiment and, if
those units were computed, with ideal images. `S6_fields.csv` gives one row per field: the errors of the spheres of one
field are not independent, so the number of fields limits what can be said about a bias. Expected: errors of the radius of the order of 1 %, several times the statistical uncertainty
of the fit. That uncertainty is the precision of one fit and must not be quoted as the accuracy of the radius:
`S6_accuracy.csv` gives how often the true radius lies within it and within the total uncertainty of the pipeline. The
error of the projection approximation (S8) comes on top.

**S7_effects.** Change of the radius, the optical path and R³Δn when the reconstruction assumes one wrong parameter,
sphere by sphere against the correct calibration (median and 95 % interval). `repeat1` and `it60` are identical repeats of
the base case; `mirrored` is the reconstruction with the camera image reflected and the pupil calibrated in that wrong
orientation, and `recalibrated` its control in the right one. Grey band: scatter when 5 % of the LEDs are left out.
Expected: only changes beyond the band are effects of the parameter. `S7_sensitivity.csv` has d ln R / d parameter.
Every case uses the LEDs that the true calibration selects. `S7_effects.csv` also gives the number of spheres, of those
accepted in `base` and of those accepted in both, so spheres lost in a case are visible. `half_A` and `half_B` repeat the
checkerboard validation (all the bright field, half of the dark field each); `S7_halves.csv` has the paired ratio A/B.
`--contrast 0.022` repeats the study for weaker spheres in a folder of its own (`S7_full_dn0.022`).

**S8_projection.** Error of the four quantities when the images come from a thin-sphere model (open symbols) and from a
multi-slice model that follows the light through the volume (filled symbols). Both are fitted with the thin-sphere model.
Expected: open symbols near zero; the distance to the filled ones is the error of the projection approximation.

**S9_solver.** Error of R, Δn and 2ΔnR, and χ² of the sphere fit, for different settings of the reconstruction of the same
images with the correct calibration (median and robust scatter), for the two contrasts. Expected: a trustworthy setting has
errors near zero that do not depend on the number of iterations. Switching off the refinement of the pupil removes a bias
that grows with the iterations; why the refinement causes it is not established.

**S10_crop.** Does the bias caused by the refined pupil depend on the size of the reconstructed field? One simulated
field, its images cropped around the centre to 100, 140 and 200 px, so that the same spheres with the same noise are
reconstructed from fields of different size. Error of the radius against the number of EPRY iterations, one panel for
each contrast; crosses are the same crops with the fixed pupil, diamonds a second field with only six spheres.
`S10_same_spheres.csv` compares two crops sphere by sphere, which is the fair comparison, because each crop holds
different spheres. Expected: crosses near zero and a bias that grows with the iterations. The bias was also predicted to
shrink in a larger crop, because fpm-rs divides the pupil update by max |O|², which grows with the area; the full run
contradicts this (the same spheres have a larger bias at 200 px than at 140 px). The study therefore does not explain
how the bias depends on the field, and its size must not be extrapolated to the 400 px fields of the measurements.

## Limits common to all

Spheres are perfect, isolated and homogeneous. Light is scalar. The pupil has only defocus and astigmatism. There is no
dust, vibration or drift. The LED array is planar with an exact pitch. The emitting size of the real LEDs is not known;
S3-S7, S9 and S10 take 0.5 mm and S2 shows the effect of 3 mm.
