"""Boundary features (boundary_features.py) for every mapped slide, at 18 segment-length / band-width combinations.

Usage (from the repository root):
  python 5_boundary_features/compute_boundary_features.py run [N_PROCESSES] [TASK_ID TASK_COUNT]
  python 5_boundary_features/compute_boundary_features.py merge
Slurm: 5_boundary_features/boundary_features.sbatch (job array for run, then merge).
Output folder: results/boundary_features.

run: for every usable slide with a QuPath GeoJSON (map_tissue_and_boundaries.py); with TASK_ID and TASK_COUNT, only
every TASK_COUNT-th of those slides, starting at TASK_ID (0-based)
  1. writes the inputs of boundary_features.py to inputs/<full slide name>/ (coordinates in full-resolution pixels):
       outer_front.geojson    LineStrings, the primary boundary        (QuPath class "Outer front"; an outline facing
                                                                        stroma all the way round is a closed loop)
       gland_level.geojson    LineStrings, the secondary boundary      (class "Gland boundary"; some are closed loops)
       stroma.geojson         stromal Polygons                         (class "Stroma": excludes tumor, lumen/debris,
                                                                        muscle, normal mucosa, artifacts)
       cells.csv              x_px, y_px, classification for KongNet "Lymphocyte" nuclei only (plasma cells not counted)
       mpp.json               the slide's pixel size in um
  2. calls calculate() once per (boundary, segment length, band width) in COMBINATIONS and saves the per-segment table
     to segments/<slide>_<boundary>_seg<S>_band<B>.csv.gz, and
  3. turns that table into summaries at fixed thresholds (THRESHOLDS) with summary_at(), which repeats the arithmetic
     at the end of calculate() with the same runs() function. It is checked against calculate()'s own summary at
     CALC_THRESHOLD; a mismatch marks the combination FAILED. A boundary without an evaluable segment (for example a
     slide without an outer front) is logged as not_evaluable, which is a result, not an error; any other error is
     logged as FAILED.
  Per-slide outputs go to per_slide/<slide>.tsv and <slide>.log.tsv; a slide whose log has no FAILED line is skipped
  on a rerun, so an interrupted run can be resubmitted.
  In segments/ and per_slide/, <slide> is the 23-character slide barcode.
merge: summary.tsv (all slides x combinations x fixed thresholds), run_log.tsv, density_percentiles.tsv (pooled
  evaluable-segment lymphocyte densities per combination), summary_cohort.tsv (features at cohort-percentile
  thresholds: the 25th and 50th percentile of the pooled evaluable-segment densities of that combination, set without
  outcome data) and features_primary.tsv (one row per slide: the PRIMARY setting, plus the module's default setting
  for reference).
"""

import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import boundary_features as BF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SEG = config.Layout(config.SEGMENTATION)

BOUNDARIES = {"outer_front": "Outer front", "gland_level": "Gland boundary"}
# (boundary, segment length um, stromal band width um): every combination of 20 / 100 / 200 um segments and
# 50 / 100 / 200 um bands on both boundaries
COMBINATIONS = [(bd, s, b) for bd in BOUNDARIES for s in (20.0, 100.0, 200.0) for b in (50.0, 100.0, 200.0)]
THRESHOLDS = [500.0, 1000.0, 2000.0, 3000.0, 4000.0]
COHORT_PCT = [25, 50]
CALC_THRESHOLD = 2000.0  # threshold passed to calculate(); its summary is the consistency check
# messages of the ValueErrors that boundary_features.calculate() raises when a boundary has nothing to evaluate
NOT_EVALUABLE = (
    "No usable boundary segments",
    "Empty stromal polygons",
    "No valid stromal bands",
    "No evaluable boundary",
)
# Primary setting: outer front (invasive margin: Immunoscore, Klintrup-Makinen, Xu 2022, Koh 2026), 200 um stromal band
# (Immunoscore margin of a few hundred um; Xu 2022 about 200 um), 100 um segments (20 um segments hold about 2
# lymphocytes each, too few to estimate a density), threshold = cohort 25th percentile (Immunoscore percentile
# approach; no outcome-optimized cut-off, Altman 1994). Main feature: normalized largest gap.
PRIMARY = dict(boundary="outer_front", segment_um=100.0, band_um=200.0, threshold_rule="cohort_p25")
MODULE_DEFAULT = dict(boundary="outer_front", segment_um=20.0, band_um=50.0, threshold=2000.0)
FEATURES = [
    "evaluable_boundary_um",
    "coverage_percent",
    "largest_gap_um",
    "normalized_largest_gap",
    "gap_count",
    "gap_frequency_per_mm",
    "transitions_per_mm",
    "density_cv",
    "total_assigned_lymphocytes",
    "n_evaluable_segments",
]


def write_inputs(name, out):
    d = out / "inputs" / name
    d.mkdir(parents=True, exist_ok=True)
    gj = json.load(open(SEG.qupath / f"{name}.geojson"))
    feats = gj["features"] if isinstance(gj, dict) else gj

    def cls(f):
        p = f.get("properties", {})
        return (p.get("classification") or {}).get("name") or p.get("name")

    for key, label in {**BOUNDARIES, "stroma": "Stroma"}.items():
        fc = {"type": "FeatureCollection", "features": [f for f in feats if cls(f) == label]}
        json.dump(fc, open(d / f"{key}.geojson", "w"))
    c = pd.read_csv(glob.glob(str(SEG.nuclei_csv / f"{name}*"))[0])
    c = c[c["class"] == "Lymphocyte"].rename(
        columns={"x_level0": "x_px", "y_level0": "y_px", "class": "classification"}
    )
    c[["x_px", "y_px", "classification"]].to_csv(d / "cells.csv", index=False)
    mpp = json.load(open(SEG.boundaries / f"{name}_paths.json"))["mpp"]
    return d, float(mpp)


def summary_at(detail, threshold):
    """The summary arithmetic at the end of calculate(), at another threshold (same segments and densities)."""
    rows = detail.to_dict("records")
    total_length = covered_length = longest = gap_count = transitions = 0.0
    densities = []
    for comp in sorted(set(r["component_id"] for r in rows)):
        run = []

        def flush(run):
            nonlocal total_length, covered_length, longest, gap_count, transitions
            if not run:
                return
            lengths = np.array([r["length_um"] for r in run])
            flags = np.array([r["density_mm2"] >= threshold for r in run], dtype=bool)
            n, l, t = BF.runs(flags, lengths)
            gap_count += n
            longest = max(longest, l)
            transitions += t
            total_length += lengths.sum()
            covered_length += lengths[flags].sum()

        for r in (r for r in rows if r["component_id"] == comp):
            if not r["valid"]:
                flush(run)
                run = []
            else:
                run.append(r)
                densities.append(r["density_mm2"])
        flush(run)
    dens = np.array(densities)
    return dict(
        evaluable_boundary_um=total_length,
        coverage_percent=100 * covered_length / total_length,
        largest_gap_um=longest,
        normalized_largest_gap=longest / total_length,
        gap_count=int(gap_count),
        gap_frequency_per_mm=gap_count / (total_length / 1000),
        transitions_per_mm=transitions / (total_length / 1000),
        density_cv=float(np.std(dens) / np.mean(dens)) if np.mean(dens) > 0 else np.nan,
        total_assigned_lymphocytes=int(detail["lymphocyte_count"].sum()),
        n_evaluable_segments=int(detail["valid"].sum()),
    )


def seg_file(out, slide23, boundary, seg_um, band_um):
    return out / "segments" / f"{slide23}_{boundary}_seg{int(seg_um)}_band{int(band_um)}.csv.gz"


def job(args):
    name, boundary, seg_um, band_um, out = args
    t = time.time()
    d = out / "inputs" / name
    key = (name[:23], boundary, seg_um, band_um)
    try:
        mpp = json.load(open(d / "mpp.json"))["mpp"]
        lines = BF.geometries(d / f"{boundary}.geojson", "line", mpp)
        stroma = BF.geometries(d / "stroma.geojson", "polygon", mpp)
        cells = pd.read_csv(d / "cells.csv")
        cells["x_um"], cells["y_um"] = cells.x_px * mpp, cells.y_px * mpp
        summ, detail = BF.calculate(lines, stroma, cells, seg_um, band_um, CALC_THRESHOLD)
        check = summary_at(detail, CALC_THRESHOLD)
        for k, v in summ.items():
            if not np.isclose(v, check[k], equal_nan=True):
                raise RuntimeError(f"summary_at disagrees with calculate() on {k}: {check[k]} vs {v}")
        detail.to_csv(seg_file(out, name[:23], boundary, seg_um, band_um), index=False)
        rows = [
            dict(
                slide=name[:23],
                boundary=boundary,
                segment_um=seg_um,
                band_um=band_um,
                threshold=thr,
                **summary_at(detail, thr),
            )
            for thr in THRESHOLDS
        ]
        return name, rows, (*key, "ok", round(time.time() - t, 1), "")
    except ValueError as e:
        if not str(e).startswith(NOT_EVALUABLE):
            return name, [], (*key, "FAILED", round(time.time() - t, 1), repr(e)[:300])
        return name, [], (*key, "not_evaluable", round(time.time() - t, 1), str(e)[:200])
    except Exception as e:  # noqa: BLE001  (logged; one bad slide must not stop the batch)
        return name, [], (*key, "FAILED", round(time.time() - t, 1), repr(e)[:300])


LOG_COLS = ["slide", "boundary", "segment_um", "band_um", "status", "seconds", "error"]


def run(out, nproc, task_id=0, task_count=1):
    for sub in ("segments", "per_slide", "inputs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    usable = config.USABLE_SLIDES.read_text().split()
    names = [n for n in usable if (SEG.qupath / f"{n}.geojson").exists()][task_id::task_count]

    def done(n):
        f = out / "per_slide" / f"{n[:23]}.log.tsv"
        return f.exists() and "FAILED" not in f.read_text()

    remaining = [n for n in names if not done(n)]
    print(
        f"{len(names)} slides, {len(names) - len(remaining)} already done, {len(remaining)} to run, "
        f"{len(COMBINATIONS)} combinations each",
        flush=True,
    )
    for n in remaining:
        if not (out / "inputs" / n / "mpp.json").exists():
            d, mpp = write_inputs(n, out)
            json.dump({"slide": n, "mpp": mpp}, open(d / "mpp.json", "w"))
    # rough cost: gland-level at 20 um segments is the slowest, then everything scales with boundary length
    blen = {n: json.load(open(SEG.per_slide / f"{n}.json")) for n in remaining}
    cost = lambda j: (
        blen[j[0]]["boundary_mm"] * (0.18 if j[2] == 20 else 0.06)
        if j[1] == "gland_level"
        else blen[j[0]]["front_mm"] * (0.25 if j[2] == 20 else 0.14) * (1 + j[3] / 100)
    )
    jobs = sorted([(n, b, s, bw, out) for n in remaining for b, s, bw in COMBINATIONS], key=cost, reverse=True)
    pending = {n: len(COMBINATIONS) for n in remaining}
    rows, logs = {n: [] for n in remaining}, {n: [] for n in remaining}
    with Pool(nproc) as pool:
        for n, r, lg in pool.imap_unordered(job, jobs):
            rows[n] += r
            logs[n].append(lg)
            print("\t".join(map(str, lg)), flush=True)
            pending[n] -= 1
            if pending[n] == 0:  # slide complete: write its files and free memory
                pd.DataFrame(
                    rows.pop(n), columns=["slide", "boundary", "segment_um", "band_um", "threshold"] + FEATURES
                ).to_csv(out / "per_slide" / f"{n[:23]}.tsv", sep="\t", index=False)
                pd.DataFrame(logs.pop(n), columns=LOG_COLS).to_csv(
                    out / "per_slide" / f"{n[:23]}.log.tsv", sep="\t", index=False
                )
    print("run finished", flush=True)


def merge(out):
    per = sorted((out / "per_slide").glob("*.log.tsv"))
    log = pd.concat([pd.read_csv(f, sep="\t") for f in per], ignore_index=True)
    log.to_csv(out / "run_log.tsv", sep="\t", index=False)
    summ = pd.concat([pd.read_csv(str(f).replace(".log.tsv", ".tsv"), sep="\t") for f in per], ignore_index=True)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False)
    ok = log[log.status == "ok"]
    # pooled densities per combination -> percentiles and cohort thresholds
    pct = [5, 10, 25, 50, 75, 90, 95]
    prow, cohort_rows = [], []
    for (b, s, bw), g in ok.groupby(["boundary", "segment_um", "band_um"]):
        tables = {r.slide: pd.read_csv(seg_file(out, r.slide, b, s, bw)) for r in g.itertuples()}
        dens = np.concatenate([t.loc[t.valid, "density_mm2"].to_numpy() for t in tables.values()])
        cnt = np.concatenate([t.loc[t.valid, "lymphocyte_count"].to_numpy() for t in tables.values()])
        q = {p: float(np.percentile(dens, p)) for p in pct}
        prow.append(
            dict(
                boundary=b,
                segment_um=s,
                band_um=bw,
                n_slides=len(tables),
                n_segments=len(dens),
                mean_lymphocytes_per_segment=float(cnt.mean()),
                zero_fraction=float(np.mean(dens == 0)),
                **{f"p{p}": v for p, v in q.items()},
            )
        )
        for p in COHORT_PCT:
            thr = float(np.percentile(dens, p))
            for sl, t in tables.items():
                cohort_rows.append(
                    dict(
                        slide=sl,
                        boundary=b,
                        segment_um=s,
                        band_um=bw,
                        threshold_rule=f"cohort_p{p}",
                        threshold=thr,
                        **summary_at(t, thr),
                    )
                )
    pd.DataFrame(prow).to_csv(out / "density_percentiles.tsv", sep="\t", index=False)
    cohort = pd.DataFrame(cohort_rows)
    cohort.to_csv(out / "summary_cohort.tsv", sep="\t", index=False)
    # one row per slide: primary setting + the module's default setting for reference, with slide metadata
    meta = pd.read_csv(SEG.tables / "summary_table.tsv", sep="\t")[
        ["slide", "patient", "qc_decision", "front_mm", "boundary_mm"]
    ]
    P = PRIMARY
    prim = cohort[
        (cohort.boundary == P["boundary"])
        & (cohort.segment_um == P["segment_um"])
        & (cohort.band_um == P["band_um"])
        & (cohort.threshold_rule == P["threshold_rule"])
    ]
    prim = prim[["slide", "threshold"] + FEATURES].rename(columns={"threshold": "primary_threshold_per_mm2"})
    H = MODULE_DEFAULT
    dflt = summ[
        (summ.boundary == H["boundary"])
        & (summ.segment_um == H["segment_um"])
        & (summ.band_um == H["band_um"])
        & (summ.threshold == H["threshold"])
    ][["slide"] + FEATURES]
    dflt = dflt.rename(columns={c: f"default_{c}" for c in FEATURES})
    st = log[(log.boundary == P["boundary"]) & (log.segment_um == P["segment_um"]) & (log.band_um == P["band_um"])]
    feats = (
        meta.merge(st[["slide", "status"]].rename(columns={"status": "primary_status"}), on="slide", how="left")
        .merge(prim, on="slide", how="left")
        .merge(dflt, on="slide", how="left")
    )
    feats.to_csv(out / "features_primary.tsv", sep="\t", index=False)
    n = len(feats)
    print(
        f"merged {len(per)} slides; combinations: {dict(log.status.value_counts())}; features_primary.tsv: {n} rows, "
        f"{int((feats.primary_status == 'ok').sum())} with the primary feature",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        nproc = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
        task = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
        run(config.FEATURES, nproc, *task)
    elif len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(config.FEATURES)
    else:
        raise SystemExit(__doc__)
