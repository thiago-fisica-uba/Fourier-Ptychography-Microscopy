# Fourier-Ptychography-Microscopy
Raw images, analysis code and simulations that measure how calibration errors of an LED-array Fourier ptychographic
microscope change the fitted radius and refractive-index contrast of polymer microspheres.

The sample is polyamide-12 particles in DMSO, imaged with a 2.5×/0.07 objective and 21 × 21 LEDs in eleven fields of view.

- **Measured data:** the code calibrates the LED array and the pupil from the images themselves, reconstructs amplitude and
  phase with [fpm-rs](https://github.com/hgrecco/fpm-rs) and fits a sphere to every particle. It then repeats the
  reconstruction with one wrong calibration parameter at a time and compares each particle with itself.
- **Simulations:** a second program does the same with simulated images of spheres of known size and contrast.

Laboratorio de Electrónica Cuántica, Departamento de Física, FCEN, Universidad de Buenos Aires.

## Contents

| Folder | What it holds |
|---|---|
| `analysis/` | Measured data. `fpm_pipeline.py`: calibration, reconstruction, detection and sphere fit. `radius_budget.py`: change of radius and contrast with each parameter, other checks of the calibration. `paper_figures.py`: final figures and tables. |
| `simulations/` | `fpm_simulations.py`: ten simulated studies (S1–S10), with its own README. |
| `data/` | Raw images, one `.tar.xz` per field of view. |
| `results/` | Tables (`.csv`, `.json`) and text reports written by the programs. |
| `figures/` | Every figure with a caption: [measured data](figures/measured/README.md), [simulations](figures/simulations/README.md). |
| `tests/` | Tests of both programs with synthetic images. |

## Reproduce

Python 3.12 or later. About 16 GB of memory are enough for two fields at a time.

```
pip install -r requirements.txt
bash reproduce.sh            # unpacks the data and runs everything, step by step
```

`reproduce.sh` holds the exact commands and the time of each step on one core. All programs save each finished piece, so a
run that stops goes on where it was. To check the installation without the data:

```
python -m pytest tests -q
python simulations/fpm_simulations.py S1 --size quick --out results_check
```

Reconstructions made on another computer or with another number of threads differ in the last digits.

## Data

16-bit TIFF, 400 × 400 pixels, cropped from the centre of the camera. In each set, `muestraconluz` has the images of the
sample, one per LED, and `muestrasinluz` the dark frames; `fondoconluz` and `fondosinluz` are the same without sample. The
subfolder gives the exposure time (`18ms…`, `116ms…`, `396ms…`, `1025ms…`) and the file name the row and column of the LED
(`fila17_col15.tiff`: row 17, column 15).

| Archive | Content |
|---|---|
| `red_med1` … `red_med11` | Eleven fields of view of one sample, red LEDs (630 nm) |
| `red_flat` | Images without sample |
| `colours_rojo`, `colours_verde` | One field in red and in green (525 nm) |

Instrument: Zeiss N-Achroplan 2.5×/0.07; Imperx Cheetah CXP-C9440 camera (3.2 µm pixels); LED panel with 6 mm pitch,
about 97 mm below the sample; LEDs in rows 7–27 and columns 5–25.
