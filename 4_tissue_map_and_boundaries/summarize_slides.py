"""One-row-per-slide summary table of the tissue maps and boundaries.

Usage (from the repository root): python 4_tissue_map_and_boundaries/summarize_slides.py [OUT_DIR]
OUT_DIR defaults to results/segmentation. Reads tables/per_slide/<slide>.json (map_tissue_and_boundaries.py) and
results/quality_control/qc_decisions.tsv; writes tables/summary_table.tsv with the 23-character slide barcode (seven
patients have more than one slide), the 12-character patient ID and the slide's QC decision.
"""

import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import QC_DECISIONS, SEGMENTATION, Layout  # noqa: E402

L = Layout(sys.argv[1] if len(sys.argv) > 1 else SEGMENTATION).make()
qc = {r["slide"][: -len(".svs")]: r["decision"] for r in csv.DictReader(open(QC_DECISIONS), delimiter="\t")}
cols = [
    "slide",
    "patient",
    "qc_decision",
    "tissue_mm2",
    "tumor_mm2",
    "stroma_mm2",
    "muscle_mm2",
    "normal_mucosa_mm2",
    "lumen_debris_mm2",
    "other_mm2",
    "excluded_mm2",
    "front_mm",
    "front_pieces",
    "front_longest_mm",
    "front_muscle_mm",
    "boundary_mm",
    "boundary_pieces",
    "longest_piece_mm",
    "lumen_islands_removed",
    "n_nuclei",
    "lymphocytes",
    "lymph_in_tumor",
    "lymph_in_stroma",
    "lymph_in_other",
]
rows = []
for f in sorted(glob.glob(str(L.per_slide / "*.json"))):
    s = json.load(open(f))
    s["lymphocytes"] = s["nuclei_by_class"]["Lymphocyte"]
    s["qc_decision"] = qc.get(s["slide"], "")
    s["patient"] = s["slide"][:12]
    s["slide"] = s["slide"][:23]
    s["excluded_mm2"] = s["excluded_mm2"]["total"]
    rows.append("\t".join(str(s.get(c, "")) for c in cols))
(L.tables / "summary_table.tsv").write_text("\t".join(cols) + "\n" + "\n".join(rows) + "\n")
print(f"{len(rows)} slides -> {L.tables / 'summary_table.tsv'}")
