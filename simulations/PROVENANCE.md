# Where every simulated study comes from

`fpm_simulations.py` replaces two earlier sources:

- **A**: `simulaciones_fpm.py` (5,109 lines, Spanish), a first merge with the studies E1-E9.
- **B**: `Vol_Final.ipynb` (108 cells, 6,471 lines of code), the notebooks from which most of A was made.

The hand-written forward model, TPWFP solver and particle analysis of both were replaced by fpm-rs and by the functions of
the real-data program (`analysis/fpm_pipeline.py`), so simulated and measured particles go through the same estimator.

## Inventory

| Study in the sources | A | B (cells) | New file | What changed, or why it was dropped |
|---|---|---|---|---|
| Base chain: sample, geometry, images, TPWFP, metrics | E1 | 2-13, 94-103 | S1 | fpm-rs `simulate`, `Fpie`, `Epry` and truncated-Poisson `GradientDescent` instead of the hand-written solver |
| Several colours, same sample | E1 | 13, 105 | S5 | Physical colours only, noise and full chain; paired radii |
| Synthetic wavelengths used as illumination | removed in A | 5, 105 | dropped | No source emits the beat wavelength; the values were also wrong (2.4 µm instead of 3.3 µm for red-green) |
| LED pitch sweep, point LEDs | E3a | 14-23 | S2 | One sweep function for pitch, height and grid size |
| LED pitch sweep, 3 mm LEDs | E3b | 24-34 | S2 | Same function; the LED disc is an incoherent mean of shifted arrays |
| Array height sweep, point and 3 mm LEDs | E4 | 35-52 | S2 | Same function (four copies in B) |
| Grid size, with and without noise | E2 | 61-90, 104-107 | S2 (grid), S3 (noise) | Two factors separated; white noise of 3 % of the peak replaced by the measured camera |
| Second objective, 2.0x / 0.10 | E2 | 61-90 | dropped | Not the objective of the experiment |
| Best iteration chosen with the truth, stopping at the residual elbow | E1-E9 | 61-90 | S1 (error against iterations), S9 and S7 (radius against iterations) | Choosing the iterate with the truth is impossible with data; a fixed number is used, justified in S9 |
| Height from the phase by colour, radius methods, TV denoising, roughness | E5 | 53-60 | S5, S6 | The complex-field fit and the fit-free radius of the paper replace the seven alternative estimators, which the paper does not use |
| Error split into reconstruction, detection and shape | E5 | 59 | dropped | S6 measures the total error of the real estimator; the centre is fitted there |
| Ellipsoid model of the particle | E1-E9 | 93-103 | dropped | The paper fits spheres |
| Softened pupil to imitate the LED size | E6 | 58 | dropped | The LED size enters the images (S2, S6, S7); the softened pupil is not used by the reconstruction |
| Camera statistics from dark and flat frames | E7 | - | S3a | Only the check on synthetic frames; the measured characterisation belongs to `fpm_pipeline.py`, section 3 |
| Noise scenarios and exposure sweep | E8 | - | S3b | Measured K, noise and exposures; effect on phase and radius through the real chain |
| Self-calibration of the LED positions (Eckert et al. 2018) | E9 | 91-92 | S4 | The calibration actually used (rigid pose and NA from the bright-field circles); the per-LED search is not part of the work |
| Injected position errors | E9 | 6, 92 | S7 | One parameter at a time, with the steps of the measured study, and the radius as outcome |
| - | - | - | S6, S7, S8, S9, S10 | New: accuracy and sensitivity of the radius, projection approximation, bias caused by the solver settings |

## Corrections kept from A

Its header lists the errors it corrected in B. They remain corrected here:

1. lateral scale of the object and of its Fourier grid come from the same calibrated pixel (1.28 µm);
2. all colours see the same sample;
3. no synthetic wavelengths as illumination;
4. the conjugate ambiguity is resolved in each reconstruction, not from one colour for all;
5. the offset subtracted is the offset that was added;
6. the medium is DMSO everywhere, with index 1.478 as in the real-data program;
7. no optimum is quoted from a parabola without a minimum (S2 shows the curves and quotes none).

## Problems found in the sources

Still present in A (and in B):

- Particles are placed at random without any exclusion, and grouped ones 1.5-1.9 radii apart, so spheres interpenetrate.
- With integer Fourier shifts (`k_subpixel=False`, the default of E1-E8) the centre of each pupil is truncated with
  `floor` instead of rounded, a mean error of half a Fourier pixel in the same direction for all LEDs.
- Absorption of 0.05 per µm, which PA-12 does not have; the particles were detected through it (dips of the magnitude).
- One index contrast for all particles, where the measured spheres form two groups, at 0.022 and 0.040.
- The same model generates and inverts the images, so the errors of the model never appear. S6 and S7 use an independent
  simulator with spherical waves, finite LEDs and pixel integration.
- Most tables quote the iterate with the smallest error against the truth, which flatters the result.

Only in B:

- the lateral scales of object and Fourier grid differ by a factor of about 2 (corrected in A);
- the last iteration was skipped (`range(1, iterations)`), and Bian et al. 2015 is cited with the reference of the 2016
  paper.
