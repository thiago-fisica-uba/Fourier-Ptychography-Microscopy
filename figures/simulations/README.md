# Figures of the simulations

Written by `simulations/fpm_simulations.py`. Each caption says what is drawn, what to look at and what is expected.

### S1_sanity

![S1_sanity](S1_sanity.png)

A known object is imaged and reconstructed with fpm-rs. (a) Error of the field, over the frequencies that some LED covers, against iterations for three solvers. (b) Correlation between reconstruction and truth at each spatial frequency for several array sizes; dotted lines mark the synthetic NA. (c) NA where that correlation falls to 0.5. Expected: errors that fall with the iterations, and points near the diagonal in (c).

### S2_design

![S2_design](S2_design.png)

LED pitch, array height and number of LEDs, varied one at a time around the experiment (dotted lines). Rows: Fourier coverage, error of the reconstructed field, error of the fitted radius; colours: point LEDs and LEDs 3 mm wide reconstructed as points. Expected: errors grow when neighbouring pupils stop overlapping, and resolution is lost when the array covers a small angle. Small run (`--size quick`): it checks the method, the numbers are not final.

### S3_noise

![S3_noise](S3_noise.png)

(a) Photon transfer of synthetic flat frames from this program and from the camera model of fpm-rs; the line is what was put in. (b) Phase of the background and (c) error of the radius (median and robust scatter) with one imperfection of the images at a time. Expected: points on the line in (a); in (b) and (c), no effect of the noise at the exposures used, and a clear one when they are cut by 100. Small run (`--size quick`): it checks the method, the numbers are not final.

### S4_calibration

![S4_calibration](S4_calibration.png)

Pose of the LED array and NA recovered from the bright-field circles, for arrays misplaced at random. (a) Recovered against true rotation with the five bright-field LEDs of the experiment: pose returned by the initialiser of fpm-rs, and the same after a least-squares fit to the circles, which is what the real-data program uses. (b) NA from the circle radius against the true one. (c)-(e) Error of rotation, height and shift, and (f) bias of the NA, against the number of bright-field LEDs. Expected: the refitted rotation on the diagonal; an NA slightly too large. More bright-field LEDs do not improve the calibration here: with noise the initialiser finds only four circles whatever the pitch (column `circles` of `S4_calibrations.csv`), and the height comes out up to 1 mm too small with the finer pitches.

### S5_colours

![S5_colours](S5_colours.png)

The same spheres in red, green and blue. (a) Fitted against true radius. (b) Optical path; lines are the input. (c) Peak phase; the line is π. Expected: one radius for all colours and an optical path that follows the contrast given to each colour. Small run (`--size quick`): it checks the method, the numbers are not final.

### S6_accuracy

![S6_accuracy](S6_accuracy.png)

Error of the fitted radius, contrast and optical path and of the fit-free radius for spheres of known size and of the two contrasts found in the measurements (median and 16-84 % range), with the images of the experiment and, if those units were computed, with ideal images. `S6_fields.csv` gives one row per field: the errors of the spheres of one field are not independent, so the number of fields limits what can be said about a bias. Expected: errors of the radius of the order of 1 %, several times the statistical uncertainty of the fit. That uncertainty is the precision of one fit and must not be quoted as the accuracy of the radius: `S6_accuracy.csv` gives how often the true radius lies within it and within the total uncertainty of the pipeline. The error of the projection approximation (S8) comes on top.

### S7_effects

![S7_effects](S7_effects.png)

Change of the radius, the optical path and R³Δn when the reconstruction assumes one wrong parameter, sphere by sphere against the correct calibration (median and 95 % interval). `repeat1` and `it60` are identical repeats of the base case; `mirrored` is the reconstruction with the camera image reflected and the pupil calibrated in that wrong orientation, and `recalibrated` its control in the right one. Grey band: scatter when 5 % of the LEDs are left out. Expected: only changes beyond the band are effects of the parameter. `S7_sensitivity.csv` has d ln R / d parameter. Every case uses the LEDs that the true calibration selects. `S7_effects.csv` also gives the number of spheres, of those accepted in `base` and of those accepted in both, so spheres lost in a case are visible. `half_A` and `half_B` repeat the checkerboard validation (all the bright field, half of the dark field each); `S7_halves.csv` has the paired ratio A/B. `--contrast 0.022` repeats the study for weaker spheres in a folder of its own (`S7_full_dn0.022`).

### S8_projection

![S8_projection](S8_projection.png)

Error of the four quantities when the images come from a thin-sphere model (open symbols) and from a multi-slice model that follows the light through the volume (filled symbols). Both are fitted with the thin-sphere model. Expected: open symbols near zero; the distance to the filled ones is the error of the projection approximation.

### S9_solver

![S9_solver](S9_solver.png)

Error of R, Δn and 2ΔnR, and χ² of the sphere fit, for different settings of the reconstruction of the same images with the correct calibration (median and robust scatter), for the two contrasts. Expected: a trustworthy setting has errors near zero that do not depend on the number of iterations. Switching off the refinement of the pupil removes a bias that grows with the iterations; why the refinement causes it is not established. Small run (`--size quick`): it checks the method, the numbers are not final.

### S10_crop

![S10_crop](S10_crop.png)

Does the bias caused by the refined pupil depend on the size of the reconstructed field? One simulated field, its images cropped around the centre to 100, 140 and 200 px, so that the same spheres with the same noise are reconstructed from fields of different size. Error of the radius against the number of EPRY iterations, one panel for each contrast; crosses are the same crops with the fixed pupil, diamonds a second field with only six spheres. `S10_same_spheres.csv` compares two crops sphere by sphere, which is the fair comparison, because each crop holds different spheres. Expected: crosses near zero and a bias that grows with the iterations. The bias was also predicted to shrink in a larger crop, because fpm-rs divides the pupil update by max |O|², which grows with the area; the full run contradicts this (the same spheres have a larger bias at 200 px than at 140 px). The study therefore does not explain how the bias depends on the field, and its size must not be extrapolated to the 400 px fields of the measurements.

### S7_effects, contrast 0.022

![S7_effects, contrast 0.022](S7_full_dn0p022.png)

Same as S7_effects for spheres with the contrast of most measured particles.

