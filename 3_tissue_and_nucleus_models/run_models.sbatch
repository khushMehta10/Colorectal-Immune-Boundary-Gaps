#!/bin/bash
#SBATCH -J models
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 08:00:00
#SBATCH -o models_%A_%a.log
# Tissue and nucleus models (run_models.py), then the stain-normalized tissue pass
# (run_stain_normalized_tissue_model.py), for the usable slides (results/quality_control/usable_slides.txt).
# Usage (from the repository root), N tasks sharing the slides:  sbatch --array=0-(N-1) 3_tissue_and_nucleus_models/run_models.sbatch
# Task k processes every N-th slide starting at line k + 1. Without Slurm,
# `bash 3_tissue_and_nucleus_models/run_models.sbatch` processes every slide.
# Finished steps are skipped, so a task can be resubmitted. Each slide gets up to 2 tries of at most 2 hours for
# run_models.py (a slide normally takes less than 35 minutes).
# Uses the Python environment of environment/tiatoolbox_requirements.txt (python on PATH, or set TIA_PYTHON).
PY=${TIA_PYTHON:-python}
N=${SLURM_ARRAY_TASK_COUNT:-1}
K=${SLURM_ARRAY_TASK_ID:-0}
LIST=$($PY -c "import config; print(config.USABLE_SLIDES)")
awk -v n="$N" -v k="$K" '(NR - 1) % n == k' "$LIST" | while read -r S; do
  echo "== $S $(date +%T)"
  for TRY in 1 2; do
    timeout --kill-after=60 2h $PY 3_tissue_and_nucleus_models/run_models.py "$S" < /dev/null && break
    echo "FAILED run_models.py $S (try $TRY)"
  done
  $PY 3_tissue_and_nucleus_models/run_stain_normalized_tissue_model.py "$S" < /dev/null || echo "FAILED stain-normalized pass $S"
done
echo "== done $(date +%T)"
