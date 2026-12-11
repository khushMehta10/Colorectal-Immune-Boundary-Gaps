"""Paths and folder layout shared by every stage of the pipeline.

Input slides are read from DATA_ROOT/slides (DATA_ROOT defaults to data/ inside the repository; set the DATA_ROOT
environment variable to use another location). Every result is written under RESULTS_ROOT (default: results/ inside
the repository, or the RESULTS_ROOT environment variable):

results/
  quality_control/
    calibrated_slides.txt   slides with a physical pixel size (input to HistoQC)
    histoqc/                HistoQC output; <slide>.svs/<slide>.svs_mask_use.png is the usable-tissue mask
    review/                 mask overlays, contact sheets and artifact_fractions.tsv
    qc_decisions.tsv        PASS / REVIEW / FAIL / EXCLUDE for every slide in the manifest
    usable_slides.txt       PASS and REVIEW slides: the slides processed by stages 3 to 5
  segmentation/
    model_outputs/          tissue_tiles/, tissue_tiles_macenko/ and nuclei/<slide>.zarr (stage 3)
    tissue_maps/            <slide>_classmap.png: tissue classes on a 4 um grid
    boundary_lines/         <slide>_paths.json: boundary polylines in micrometers
    qupath_geojson/         <slide>.geojson: tissue outlines, boundaries and lymphocytes in level-0 pixels
    nuclei_csv/             <slide>_nuclei.csv.gz: every nucleus, level-0 x/y and class
    tables/                 summary_table.tsv (one row per slide) and per_slide/<slide>.json
    figures/<slide>/        overview.jpg and close-up images
    logs/                   inference/<slide>.json (timings, versions, counts) and postprocess.log
  boundary_features/        per-segment tables and per-slide feature summaries (stage 5)
"""

import glob
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data"))
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", REPO_ROOT / "results"))

SLIDE_DIR = DATA_ROOT / "slides"
MANIFEST = REPO_ROOT / "cohort" / "gdc_manifest_tcga_coad_diagnostic_slides.tsv"

QC_DIR = RESULTS_ROOT / "quality_control"
HISTOQC_OUT = QC_DIR / "histoqc"
QC_REVIEW = QC_DIR / "review"
CALIBRATED_SLIDES = QC_DIR / "calibrated_slides.txt"
QC_DECISIONS = QC_DIR / "qc_decisions.tsv"
USABLE_SLIDES = QC_DIR / "usable_slides.txt"
MANUAL_QC_DECISIONS = REPO_ROOT / "2_quality_control" / "manual_qc_decisions.tsv"
HISTOQC_CONFIG = REPO_ROOT / "2_quality_control" / "histoqc_config.ini"

SEGMENTATION = RESULTS_ROOT / "segmentation"
FEATURES = RESULTS_ROOT / "boundary_features"


class Layout:
    """Folders of the segmentation results (stages 3 and 4)."""

    def __init__(self, out=SEGMENTATION):
        out = Path(out)
        self.root = out
        self.figures = out / "figures"
        self.tables = out / "tables"
        self.per_slide = out / "tables" / "per_slide"
        self.qupath = out / "qupath_geojson"
        self.nuclei_csv = out / "nuclei_csv"
        self.boundaries = out / "boundary_lines"
        self.maps = out / "tissue_maps"
        self.tiles = out / "model_outputs" / "tissue_tiles"
        self.tiles_norm = out / "model_outputs" / "tissue_tiles_macenko"
        self.nuclei = out / "model_outputs" / "nuclei"
        self.tmp = out / "model_outputs" / "_tmp"
        self.logs = out / "logs"
        self.inference_logs = out / "logs" / "inference"

    def slide_figures(self, name):
        """Figure folder of one slide, named by its 23-character barcode (e.g. TCGA-AA-A02H-01Z-00-DX1)."""
        return self.figures / name[:23]

    def make(self):
        for d in (
            self.figures,
            self.tables,
            self.per_slide,
            self.qupath,
            self.nuclei_csv,
            self.boundaries,
            self.maps,
            self.tiles,
            self.tiles_norm,
            self.nuclei,
            self.logs,
            self.inference_logs,
        ):
            d.mkdir(parents=True, exist_ok=True)
        return self


def find_slide(prefix):
    """The one .svs file in SLIDE_DIR whose name starts with `prefix`.

    Pass the full slide name or at least the 23-character barcode: seven patients have more than one diagnostic slide,
    so a 12-character patient ID can match several files. Exits with an error unless exactly one file matches.
    """
    hits = sorted(glob.glob(str(SLIDE_DIR / f"{prefix}*.svs")))
    if len(hits) != 1:
        sys.exit(f"find_slide({prefix!r}): expected exactly 1 slide, found {len(hits)}: {[Path(h).name for h in hits]}")
    return Path(hits[0])


def find_qc_mask(slide_filename):
    """HistoQC usable-tissue mask of a slide (HISTOQC_OUT/<slide>.svs/<slide>.svs_mask_use.png)."""
    path = HISTOQC_OUT / slide_filename / f"{slide_filename}_mask_use.png"
    if not path.exists():
        sys.exit(f"find_qc_mask({slide_filename!r}): {path} not found")
    return path
