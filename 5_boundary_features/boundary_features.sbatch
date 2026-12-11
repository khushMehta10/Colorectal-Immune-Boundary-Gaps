#!/bin/bash
#SBATCH -J boundary_features
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH -t 08:00:00
#SBATCH -o boundary_features_%A_%a.log
# Boundary features for every mapped slide (compute_boundary_features.py), CPU only.
# Usage (from the repository root):
#   sbatch --array=0-2 5_boundary_features/boundary_features.sbatch run     (3 tasks share the slides)
#   sbatch -c 4 --mem=32G 5_boundary_features/boundary_features.sbatch merge    (after every run task has finished)
#   (without Slurm: bash 5_boundary_features/boundary_features.sbatch run, then ... merge)
# A run task skips slides it already finished, so an interrupted task can be resubmitted.
# Uses the Python environment of environment/tiatoolbox_requirements.txt (python on PATH, or set TIA_PYTHON).
PY=${TIA_PYTHON:-python}
case "${1:-}" in
  run)
    $PY 5_boundary_features/compute_boundary_features.py run "${SLURM_CPUS_PER_TASK:-8}" \
        "${SLURM_ARRAY_TASK_ID:-0}" "${SLURM_ARRAY_TASK_COUNT:-1}" ;;
  merge)
    $PY 5_boundary_features/compute_boundary_features.py merge ;;
  *)
    echo "usage: boundary_features.sbatch run|merge" >&2; exit 2 ;;
esac
