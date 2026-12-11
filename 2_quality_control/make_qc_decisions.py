"""Per-slide quality-control decision for every slide in the manifest, from the HistoQC run and the manual decisions.

Usage (from the repository root): python 2_quality_control/make_qc_decisions.py
Inputs: results/quality_control/histoqc/results.tsv, results/quality_control/review/artifact_fractions.tsv
(summarize_histoqc_masks.py), results/quality_control/calibrated_slides.txt, the manifest and
2_quality_control/manual_qc_decisions.tsv.

Rules:
  usable_mm2  usable-mask pixels converted to mm^2 with the slide's pixel size and the HistoQC work magnification
  PASS        usable_frac >= 0.50 and usable_mm2 >= 20 and pen_frac < 0.10
  FAIL        usable_frac < 0.30 or usable_mm2 < 10 or pen_frac >= 0.25
  REVIEW      every other slide processed by HistoQC
  EXCLUDE     slides without a pixel size (select_calibrated_slides.py) or without HistoQC output
Manual decisions (slide_prefix: the 23-character slide barcode, decision, note) take precedence over the rules and are
marked "manual" in `source`.
Writes results/quality_control/qc_decisions.tsv and usable_slides.txt (PASS and REVIEW slide names, without .svs),
the slides processed by stages 3 to 5.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

WORK_MAG = 1.25  # HistoQC image_work_size of the masks (histoqc_config.ini)

res = {}
with open(config.HISTOQC_OUT / "results.tsv") as f:
    for line in f:
        if line.startswith("#dataset:"):
            hdr = line.rstrip("\n")[len("#dataset:") :].split("\t")
            continue
        if line.startswith("#") or not line.strip():
            continue
        d = dict(zip(hdr, line.rstrip("\n").split("\t")))
        res[d["filename"]] = d

frac = {r["slide"]: r for r in csv.DictReader(open(config.QC_REVIEW / "artifact_fractions.tsv"), delimiter="\t")}
calibrated = {Path(p).name for p in config.CALIBRATED_SLIDES.read_text().split()}
over = {r["slide_prefix"]: r for r in csv.DictReader(open(config.MANUAL_QC_DECISIONS), delimiter="\t")}

rows = []
for m in csv.DictReader(open(config.MANIFEST), delimiter="\t"):
    fn = m["filename"]
    row = {
        "slide": fn,
        "patient": fn[:12],
        "base_mag": "",
        "mpp": "",
        "usable_frac": "",
        "usable_mm2": "",
        "pen_frac": "",
        "dark_frac": "",
        "flat_frac": "",
        "decision": "",
        "reason": "",
        "source": "rule",
    }
    if fn not in calibrated:
        row["decision"], row["reason"] = "EXCLUDE", "no pixel size in the slide metadata (low-resolution export)"
    elif fn in res and fn in frac:
        r, q = res[fn], frac[fn]
        mpp = float(r["mpp_x"])
        ds = float(r["base_mag"]) / WORK_MAG
        px_mm = mpp * ds / 1000.0
        uf, pen = float(q["usable_frac"]), float(q["pen_markings_frac"])
        mm2 = int(q["usable_px"]) * px_mm * px_mm
        row.update(
            base_mag=r["base_mag"],
            mpp=f"{mpp:.3f}",
            usable_frac=f"{uf:.3f}",
            usable_mm2=f"{mm2:.1f}",
            pen_frac=f"{pen:.3f}",
            dark_frac=q["dark_frac"],
            flat_frac=q["flat_frac"],
        )
        if uf < 0.30 or mm2 < 10 or pen >= 0.25:
            row["decision"], row["reason"] = "FAIL", "insufficient usable tissue or pen-obscured"
        elif uf >= 0.50 and mm2 >= 20 and pen < 0.10:
            row["decision"], row["reason"] = "PASS", ""
        else:
            row["decision"], row["reason"] = "REVIEW", "borderline usable area or pen fraction"
    else:
        row["decision"], row["reason"] = "EXCLUDE", "not processed by HistoQC"
    for pref, o in over.items():
        if fn.startswith(pref):
            row["decision"], row["reason"], row["source"] = o["decision"], o["note"], "manual"
    rows.append(row)

with open(config.QC_DECISIONS, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
usable = [r["slide"][: -len(".svs")] for r in rows if r["decision"] in ("PASS", "REVIEW")]
config.USABLE_SLIDES.write_text("".join(f"{s}\n" for s in usable))
counts = Counter(r["decision"] for r in rows)
print(", ".join(f"{k} {counts[k]}" for k in ("PASS", "REVIEW", "FAIL", "EXCLUDE")), f"-> {config.QC_DECISIONS}")
print(f"{len(usable)} usable slides -> {config.USABLE_SLIDES}")
