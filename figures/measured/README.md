# Figures of the measured data

Written by `analysis/paper_figures.py` (final figures) and `analysis/fpm_pipeline.py` (the rest). Red LEDs, 630 nm; lengths with the nominal pixel of 1.28 µm.

## Final figures

### What is measured

![What is measured](fig1_measurement.png)

(a) Microscope and calibrated parameters. (b) Reconstructed phase of one field of view; blue circles: spheres used in the statistics; scale bar 100 µm. (c)–(f) One typical particle of each contrast group: measured phase, phase of the fitted sphere seen through the synthetic aperture, difference (same grey scale, scale bars 4 µm) and azimuthal mean. Dotted lines: fitted radius.

### Effect of the calibration error

![Effect of the calibration error](fig2_parameters.png)

Error of (a) the fitted radius and (b) the index contrast caused by the scatter of each parameter among eleven independent calibrations; bars: 95 % intervals. (c, d) Change of the median radius and contrast of each field reconstructed with its own calibration instead of that of field 1; dashes: change expected from (a, b).

### Effect of wrong choices

![Effect of wrong choices](fig3_choices.png)

(a) Change of radius and contrast with the camera image mirrored, the pupil not calibrated, the astigmatism ignored, and the pupil refined during the reconstruction; bars: 95 % intervals. (b) Error with the mirrored camera divided by the error with the correct one, for the fit of the bright-field circles and for the images of 44 LEDs left out of the reconstruction.

### Precision and accuracy

![Precision and accuracy](fig4_precision.png)

Difference in (a) radius and (b) contrast of the same particle between two reconstructions made with complementary halves of the dark-field LEDs; line and band: median and robust standard deviation. (c) Radius from the integrated phase, without a fit, against the fitted radius. (d) Error of the fitted radius of simulated spheres.

### The particles

![The particles](fig5_population.png)

(a) Radius and index contrast of every sphere. (b) Radius by field of view; bars: medians.

### Number of iterations

![Number of iterations](figS_iterations.png)

Change of (a) the median radius and (b) the χ² of the LEDs left out, with the number of iterations, for the pupil kept at its calibrated value or refined.

### Two colours

![Two colours](figS_colours.png)

The same spheres measured in red (630 nm) and in green (525 nm) light: (a) radius, (b) index contrast. Filled: green field with its own calibration; open: green field with the array height found in red. Line: equality.

## Calibration of the instrument (field 1)

### Camera

![Camera](calibration_camera.png)

(a) Mean dark signal against exposure time. (b) Variance against mean signal of dark and flat frames, with the fitted noise model. (c) Its residuals. (d) Signal against expected signal of the flat frames.

### Flat field and dark frames

![Flat field and dark frames](calibration_flat.png)

(a) Bright-field flat; contours: pixels masked because of dust on the optics. (b) Median dark level of every acquisition.

### LED array

![LED array](calibration_geometry.png)

(a) Spectrum of the reconstruction and pupil disc of every LED. (b) Displacement of each LED from its nominal to its calibrated position, enlarged ten times.

### Pupil

![Pupil](calibration_pupil.png)

(a) Phase of the calibrated pupil. (b) Its Zernike coefficients (Noll order).

### Convergence

![Convergence](calibration_convergence.png)

Cost of the reconstruction against the iteration number, with all the LEDs and without those left out.

### LEDs left out

![LEDs left out](calibration_left_out.png)

(a) Measured image of an LED not used in the reconstruction, (b) its prediction, (c) one against the other pixel by pixel, (d) reduced χ² of every LED against its distance to the axis.

## All fields together

### Reconstructions

![Reconstructions](general_reconstructions.png)

Amplitude and phase of the eleven fields. Circles: accepted particles. Scale bars 50 µm.

### Detected particles

![Detected particles](general_mosaic.png)

Phase of each field with every candidate: in the statistics (blue), accepted but outside the statistics (grey circles) and not described by a sphere (crosses).

### Histograms

![Histograms](general_histograms.png)

(a) Fitted radius and (b) height from the peak phase of all the spheres, with normal and log-normal fits.

### Radius by field

![Radius by field](general_by_field.png)

(a) Mean radius of each field with its 95 % interval; ticks: particles; bands: combined means. (b) Cumulative distributions.

### Contrast

![Contrast](general_contrast.png)

(a) Contrast against radius. (b) Height from the peak phase against diameter. (c) Contrast by field.

### Mean radial profile

![Mean radial profile](general_profile.png)

(a) Normalised phase and (b) amplitude against distance over radius; dashed line: ideal sphere without the effect of the aperture.

### Radius and height

![Radius and height](general_radius_height.png)

(a) Height from the peak phase against radius, with their histograms. (b) Measured over fitted peak phase. Both use the fitted contrast, so points near the diagonal are expected by construction.

### Radius and contrast of all candidates

![Radius and contrast of all candidates](general_radius_contrast.png)

(a) Every fitted candidate; shaded area: accepted range; dashed lines: constant peak phase. (b) Statistical uncertainties of the fit.

### Quantities without a fit

![Quantities without a fit](general_without_fit.png)

(a) Optical path from the peak phase against radius. (b) Radii from the integrated phase and from its second moment against the fitted radius; lines: perfect sphere seen through the aperture. (c) Contrast with and without a fit.

### Fit quality

![Fit quality](general_fit_quality.png)

(a) Reduced χ² against peak phase. (b) Measured over fitted peak phase. (c) Fitted defocus against radius.

### Two halves of the LEDs, all candidates

![Two halves of the LEDs, all candidates](general_halves.png)

(a) Difference of the radius fitted in the two halves for every candidate detected in both, (b) against radius, (c) divided by its combined uncertainty.

### Spatial distribution

![Spatial distribution](general_spatial.png)

(a) Particles per mm², (b) nearest-neighbour index of Clark and Evans, (c) fraction of particles closer than 2 µm to another.

### Consistency between fields

![Consistency between fields](general_consistency.png)

Shared calibration values, median fit χ² and fraction of particles found in both halves, by field.

### Statistics of each field

![Statistics of each field](general_meta.png)

Mean and 95 % interval of five quantities in each field, with their combined values.

## Each field of view

For each field: reconstructed amplitude and phase with an enlarged region; candidates by class; measured and fitted radial phase of up to 24 particles.

| Field | Reconstruction | Detection | Fits |
|---|---|---|---|
| 1 | [reconstruction](fields/field01_reconstruction.png) | [detection](fields/field01_detection.png) | [fits](fields/field01_fits.png) |
| 2 | [reconstruction](fields/field02_reconstruction.png) | [detection](fields/field02_detection.png) | [fits](fields/field02_fits.png) |
| 3 | [reconstruction](fields/field03_reconstruction.png) | [detection](fields/field03_detection.png) | [fits](fields/field03_fits.png) |
| 4 | [reconstruction](fields/field04_reconstruction.png) | [detection](fields/field04_detection.png) | [fits](fields/field04_fits.png) |
| 5 | [reconstruction](fields/field05_reconstruction.png) | [detection](fields/field05_detection.png) | [fits](fields/field05_fits.png) |
| 6 | [reconstruction](fields/field06_reconstruction.png) | [detection](fields/field06_detection.png) | [fits](fields/field06_fits.png) |
| 7 | [reconstruction](fields/field07_reconstruction.png) | [detection](fields/field07_detection.png) | [fits](fields/field07_fits.png) |
| 8 | [reconstruction](fields/field08_reconstruction.png) | [detection](fields/field08_detection.png) | [fits](fields/field08_fits.png) |
| 9 | [reconstruction](fields/field09_reconstruction.png) | [detection](fields/field09_detection.png) | [fits](fields/field09_fits.png) |
| 10 | [reconstruction](fields/field10_reconstruction.png) | [detection](fields/field10_detection.png) | [fits](fields/field10_fits.png) |
| 11 | [reconstruction](fields/field11_reconstruction.png) | [detection](fields/field11_detection.png) | [fits](fields/field11_fits.png) |

## Two colours

### Red and green, calibration and particles

![Red and green, calibration and particles](colours_K1_colours.png)

One field measured with red (630 nm) and green (525 nm) LEDs, each calibrated on its own: calibration values, radius and contrast of the particles found in both.

### Red and green, radius

![Red and green, radius](colours_K2_colours_R.png)

Radius of the same particles in green against red.

