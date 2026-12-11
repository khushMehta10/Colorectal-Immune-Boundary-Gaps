#!/bin/bash
#SBATCH -J histoqc
#SBATCH -c 24
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -o histoqc_%j.log
# HistoQC with the tuned configuration (histoqc_config.ini) on every calibrated slide, then the mask summary and the
# per-slide QC decisions. Run select_calibrated_slides.py first.
# Usage (from the repository root): sbatch 2_quality_control/run_histoqc.sbatch    (or: bash 2_quality_control/run_histoqc.sbatch)
# Uses the Python environment of environment/histoqc_requirements.txt (python on PATH, or set HISTOQC_PYTHON).
set -euo pipefail
PY=${HISTOQC_PYTHON:-python}
read -r CFG OUT LIST < <($PY -c "import config; print(config.HISTOQC_CONFIG, config.HISTOQC_OUT, config.CALIBRATED_SLIDES)")
NPROC=${SLURM_CPUS_PER_TASK:-8}
$PY -m histoqc -c "$CFG" -n "$NPROC" -o "$OUT" $(cat "$LIST")
$PY 2_quality_control/summarize_histoqc_masks.py
$PY 2_quality_control/make_qc_decisions.py
