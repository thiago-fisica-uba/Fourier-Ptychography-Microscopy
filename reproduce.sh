#!/usr/bin/env bash
# Runs everything from the raw images. Each step skips what is already computed, so it can be stopped and started again.
# Times: one core of a 2026 cloud machine. Two processes at a time fit in 16 GB of memory.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
RES=${1:-results_run}; SIM=$RES/simulations
DATA="unpacked/11-13 muchas mediciones"

# 1. Raw images
(cd data && sha256sum -c --quiet SHA256SUMS)
mkdir -p "$DATA" "unpacked/11-13 colores"
for f in data/red_*.tar.xz; do tar xJf "$f" -C "$DATA" --skip-old-files; done
for f in data/colours_*.tar.xz; do tar xJf "$f" -C "unpacked/11-13 colores" --skip-old-files; done

# 2. Measured data: shared calibration, eleven fields, two halves of the LEDs, statistics and general figures   (about 5 h)
python analysis/fpm_pipeline.py --mode multi --data "$DATA" --results "$RES"

# 3. Calibration repeated in every field (45 min) and orientation of the camera (2 h)
python analysis/radius_budget.py calibrate   --data "$DATA" --results "$RES"
python analysis/radius_budget.py orientation --data "$DATA" --results "$RES"

# 4. Change of radius and contrast with each parameter (about 10 min per reconstruction).
#    Several copies of these commands can run at once, also on several computers that share the results folder.
python analysis/radius_budget.py run --data "$DATA" --results "$RES" --fields med2 med4 med6 --cases \
    h+ h- shift+ shift- rot+ rot- na+ na- astig+ astig- defocus+ defocus- null1 no_astig no_pupil mirrored refined   # 9 h
python analysis/radius_budget.py run --data "$DATA" --results "$RES" --fields med2 med6 --cases tiles tiles_refined   # 40 min
python analysis/radius_budget.py run --data "$DATA" --results "$RES" --fields med2 --cases repeat1 null2              # 20 min
python analysis/radius_budget.py run --data "$DATA" --results "$RES" --cases base half_A half_B own_pose own_pupil   # 3 h
python analysis/radius_budget.py iterations --data "$DATA" --results "$RES" --fields med2                         # 1 h

# 5. One field in red and green (1 h), and the green one again with the array height found in red (15 min)
FPM_COLOURS="unpacked/11-13 colores" FPM_COLOURS_BACKGROUND="$DATA/fondo(rojo)" \
    python analysis/fpm_pipeline.py --mode paper_extra --tasks colours --data "$DATA" --results "$RES"

FPM_COLOURS="unpacked/11-13 colores" python analysis/radius_budget.py green --data "$DATA" --results "$RES"

# 6. Simulations (S7 is the longest: 23 cases of about 2 min in each of 4 to 8 fields). See simulations/README.md
python simulations/fpm_simulations.py S4 S6 S7 S8 S10 --size full --out "$SIM"
python simulations/fpm_simulations.py S7 --size full --contrast 0.022 --out "$SIM"
python simulations/fpm_simulations.py S1 S2 S3 S5 S9 --size quick --out "$SIM"

# 7. Final figures and every number, from what is saved (1 min)
python analysis/radius_budget.py summary --data "$DATA" --results "$RES"
python analysis/paper_figures.py --data "$DATA" --results "$RES" --simulations "$SIM"
echo "Figures and numbers in $RES/7_final"
