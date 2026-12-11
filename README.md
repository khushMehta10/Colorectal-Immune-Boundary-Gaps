# Colorectal Immune Boundary Gaps

Measures how evenly lymphocytes line the tumor-stroma boundary in H&E whole-slide images of colon adenocarcinoma
(TCGA-COAD). Slides go through quality control, a tissue classifier and a nucleus detector, a tissue map with two
boundaries (the outer tumor front and the gland-level interface), and finally per-slide lymphocyte coverage and gap
features along each boundary. No outcome analysis is included.

**Author:** Khush Mehta

## Repository layout

```
config.py                       shared paths
cohort/                         GDC manifest of the diagnostic slides
1_download/                     slide download
2_quality_control/              HistoQC and QC decisions
3_tissue_and_nucleus_models/    tissue classifier and nucleus detector (GPU)
4_tissue_map_and_boundaries/    tissue map, boundaries, QuPath GeoJSON and figures
5_boundary_features/            boundary features and tests
environment/                    pinned requirements
```

## Setup

```bash
python3.10 -m venv envs/histoqc
envs/histoqc/bin/pip install -r environment/histoqc_requirements.txt
python3.11 -m venv envs/tiatoolbox
envs/tiatoolbox/bin/pip install -r environment/tiatoolbox_requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
export HISTOQC_PYTHON=envs/histoqc/bin/python TIA_PYTHON=envs/tiatoolbox/bin/python
```

Stage 3 needs an NVIDIA GPU. The batch scripts are written for Slurm (add your partition and account to `sbatch`) and
also run with `bash`. Run every command from the repository root. Slides are read from `$DATA_ROOT/slides` and results
are written to `$RESULTS_ROOT` (defaults: `data/` and `results/`).

## Data

Open-access TCGA-COAD diagnostic slides from the NCI Genomic Data Commons, listed in
`cohort/gdc_manifest_tcga_coad_diagnostic_slides.tsv` (about 284 GB). Stage 1 saves each one as
`$DATA_ROOT/slides/<filename>.svs`.

## Cohort and exclusions

- Slides without a pixel size in their metadata (low-resolution exports) are excluded.
- The other slides get a QC decision from HistoQC (rules in `2_quality_control/make_qc_decisions.py`); four slides were
  checked by eye (`2_quality_control/manual_qc_decisions.tsv`).
- PASS and REVIEW slides continue to stages 3 to 5. Every slide is processed separately, including the slides of
  patients with more than one.

## Running

Start each stage after the previous one has finished.

```bash
bash 1_download/download_slides.sh                                  # 1. download
$HISTOQC_PYTHON 2_quality_control/select_calibrated_slides.py       # 2. quality control
sbatch 2_quality_control/run_histoqc.sbatch
sbatch --array=0-3 3_tissue_and_nucleus_models/run_models.sbatch    # 3. models
sbatch 4_tissue_map_and_boundaries/map_slides.sbatch                # 4. tissue map and boundaries
JOB=$(sbatch --parsable --array=0-2 5_boundary_features/boundary_features.sbatch run)     # 5. features
sbatch --dependency=afterok:$JOB -c 4 --mem=32G 5_boundary_features/boundary_features.sbatch merge
$TIA_PYTHON -m pytest 5_boundary_features                           # tests
```

Features are computed at 18 settings (both boundaries, 20, 100 or 200 µm segments, 50, 100 or 200 µm stromal bands).
`$RESULTS_ROOT/boundary_features/features_primary.tsv` holds the primary setting: outer front, 100 µm segments,
200 µm band and a threshold at the cohort 25th percentile of segment density. Each script's docstring describes its
rules and outputs.

## References

- TCGA-COAD: Cancer Genome Atlas Network, *Nature* 2012. https://doi.org/10.1038/nature11252
- Genomic Data Commons: Grossman RL et al., *N Engl J Med* 2016. https://doi.org/10.1056/NEJMp1607591
- HistoQC: Janowczyk A et al., *JCO Clin Cancer Inform* 2019. https://doi.org/10.1200/CCI.18.00157
- Kather-100K tissue classifier: Kather JN et al., *PLoS Med* 2019. https://doi.org/10.1371/journal.pmed.1002730;
  dataset: https://doi.org/10.5281/zenodo.1214456
- KongNet nucleus detector: Lv J et al., arXiv 2025. https://arxiv.org/abs/2510.23559
- CoNIC: Graham S et al., *Med Image Anal* 2024. https://doi.org/10.1016/j.media.2023.103047
- TIAToolbox: Pocock J et al., *Communications Medicine* 2022. https://doi.org/10.1038/s43856-022-00186-5
- Macenko stain normalization: Macenko M et al., *IEEE ISBI* 2009. https://doi.org/10.1109/ISBI.2009.5193250
- OpenSlide: Goode A et al., *J Pathol Inform* 2013. https://doi.org/10.4103/2153-3539.119005
- QuPath: Bankhead P et al., *Sci Rep* 2017. https://doi.org/10.1038/s41598-017-17204-5

Cited for the primary setting in `5_boundary_features/compute_boundary_features.py`:

- Galon J et al., *Science* 2006. https://doi.org/10.1126/science.1129139
- Pagès F et al., *Lancet* 2018. https://doi.org/10.1016/S0140-6736(18)30789-X
- Klintrup K et al., *Eur J Cancer* 2005. https://doi.org/10.1016/j.ejca.2005.07.017
- Xu H et al., *J Pathol Clin Res* 2022. https://doi.org/10.1002/cjp2.273
- Koh H et al., *Cancer Immunol Immunother* 2026. https://doi.org/10.1007/s00262-026-04409-9
- Altman DG et al., *J Natl Cancer Inst* 1994. https://doi.org/10.1093/jnci/86.11.829
