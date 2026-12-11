#!/bin/bash
#SBATCH -J tissue_maps
#SBATCH -c 32
#SBATCH --mem=240G
#SBATCH -t 08:00:00
#SBATCH -o tissue_maps_%j.log
# Tissue map, boundaries, tables and figures (map_tissue_and_boundaries.py) for every usable slide with model outputs,
# N slides at a time (default 14), then the summary table (summarize_slides.py). CPU only.
# Usage (from the repository root): sbatch 4_tissue_map_and_boundaries/map_slides.sbatch [N_AT_ONCE]
#   (or: bash 4_tissue_map_and_boundaries/map_slides.sbatch [N_AT_ONCE])
# Memory: the largest slides (about 950 mm2 of slide area) peak at about 13 GB, so 14 at once fit in 240 GB.
# A slide is skipped once results/segmentation/logs/postprocess.log has an "ok" line for it (written after all its
# outputs and figures), so the job can be resubmitted. Per-slide output goes to logs/postprocess_slides/<slide>.log.
# Uses the Python environment of environment/tiatoolbox_requirements.txt (python on PATH, or set TIA_PYTHON).
PY=${TIA_PYTHON:-python}
N=${1:-14}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
LIST=$($PY -c "import config; print(config.USABLE_SLIDES)")
SEG=$($PY -c "import config; print(config.SEGMENTATION)")
SL=$SEG/logs/postprocess_slides
mkdir -p "$SL"
while read -r S; do
  [ -d "$SEG/model_outputs/nuclei/$S.zarr" ] || continue
  grep -q -P "\t$S\tok\t" "$SEG/logs/postprocess.log" 2>/dev/null && continue
  ( /usr/bin/time -f "%e %M" -o "$SL/$S.time" $PY 4_tissue_map_and_boundaries/map_tissue_and_boundaries.py "$S" \
      > "$SL/$S.log" 2>&1 < /dev/null
    rc=$?; read -r SEC KB < <(tail -1 "$SL/$S.time"); rm -f "$SL/$S.time"
    if [ $rc -eq 0 ]; then STATUS=ok; else STATUS=FAILED; fi
    echo -e "$(date '+%F %T')\t$S\t$STATUS\t${SEC%.*}s\t$((KB / 1048576)) GB" ) >> "$SEG/logs/postprocess.log" &
  while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do sleep 2; done
done < "$LIST"
wait
$PY 4_tissue_map_and_boundaries/summarize_slides.py
echo "== done $(date +%T)"
