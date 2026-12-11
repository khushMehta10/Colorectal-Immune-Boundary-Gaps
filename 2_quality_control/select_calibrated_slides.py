"""List the downloaded slides that have a physical pixel size, the input to HistoQC.

Usage (from the repository root): python 2_quality_control/select_calibrated_slides.py

A slide without a pixel size in its metadata (OpenSlide property openslide.mpp-x) is not a calibrated whole-slide scan:
in this cohort these are low-resolution exports (about 10,000 pixels wide, two pyramid levels, no objective power).
Boundary lengths and densities cannot be expressed in micrometers on them, so they are left out of HistoQC and
receive the decision EXCLUDE in make_qc_decisions.py.
Writes results/quality_control/calibrated_slides.txt (one slide path per line) and prints the excluded slides.
"""

import csv
import sys
from pathlib import Path

import openslide

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

config.QC_DIR.mkdir(parents=True, exist_ok=True)
calibrated, excluded = [], []
for row in csv.DictReader(open(config.MANIFEST), delimiter="\t"):
    path = config.SLIDE_DIR / row["filename"]
    if openslide.PROPERTY_NAME_MPP_X in openslide.OpenSlide(str(path)).properties:
        calibrated.append(str(path))
    else:
        excluded.append(row["filename"])
config.CALIBRATED_SLIDES.write_text("".join(f"{p}\n" for p in calibrated))
print(f"{len(calibrated)} calibrated slides -> {config.CALIBRATED_SLIDES}")
print(f"{len(excluded)} slides without a pixel size (excluded):")
for f in excluded:
    print(" ", f)
