#!/usr/bin/env python3
"""Lymphocyte coverage and gap features along tumor-stroma boundaries.

Each boundary (a polyline; a closed loop is treated as a line that starts and ends at the same point) is split into
segments of segment_um. The stromal band of a segment is its buffer of band_um (flat end caps, both sides of the line)
intersected with the stromal polygons. A segment is evaluable when its band covers at least min_area_fraction x segment
length x band_um. Each lymphocyte inside an evaluable band is assigned to the one nearest segment whose band contains
it; segment density = assigned lymphocytes / band area (per mm^2). A segment is covered when its density is >=
threshold; a gap is a run of consecutive uncovered evaluable segments on one boundary. Non-evaluable segments break
runs, and separate boundaries are never joined.
Features: evaluable boundary length, coverage percent, largest gap, normalized largest gap (largest gap / evaluable
boundary length), gap count and frequency, coverage transitions per mm, and the coefficient of variation of segment
densities.

Command line: boundary and stroma GeoJSON and a cells CSV (x_px, y_px, classification), all in full-resolution slide
pixels, with the slide's pixel size in um. Writes <prefix>_summary.csv and <prefix>_segments.csv.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import substring, transform, unary_union


def geometries(path, kind, um_per_px):
    """Geometries of a GeoJSON file in micrometers: lines (kind "line") or valid polygons (any other kind)."""
    with open(path, encoding="utf8") as f:
        data = json.load(f)
    features = data["features"] if data.get("type") == "FeatureCollection" else [data]
    out = []
    for feat in features:
        g = shape(feat["geometry"] if "geometry" in feat else feat)
        g = transform(lambda x, y, z=None: (np.asarray(x) * um_per_px, np.asarray(y) * um_per_px), g)
        if kind == "line":
            if isinstance(g, LineString):
                out.append(g)
            elif isinstance(g, MultiLineString):
                out.extend(g.geoms)
            else:
                raise ValueError("Boundary GeoJSON must contain LineStrings, not tumor polygons")
        else:
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty:
                out.append(g)
    return out


def runs(flags, lengths):
    """Number of uncovered runs, length of the longest one and number of covered/uncovered transitions (not circular)."""
    if len(flags) == 0:
        return (0, 0.0, 0)
    gaps = []
    current = 0.0
    for flag, length in zip(flags, lengths):
        if not flag:
            current += length
        elif current:
            gaps.append(current)
            current = 0.0
    if current:
        gaps.append(current)
    return len(gaps), max(gaps, default=0.0), int(np.count_nonzero(flags[1:] != flags[:-1]))


def calculate(boundaries, stroma, cells, segment_um=20.0, band_um=50.0, threshold=2000.0, min_area_fraction=0.5):
    """Per-segment table and boundary summary (see module docstring). Lengths and areas in um, densities per mm^2.

    boundaries: list of LineStrings; stroma: list of polygons; cells: DataFrame with x_um, y_um (lymphocytes only).
    Raises ValueError when there is no boundary segment, no stroma, no evaluable band or no evaluable boundary.
    """
    segments = []
    for component_id, line in enumerate(boundaries):
        if line.length <= 0:
            continue
        n = int(np.ceil(line.length / segment_um))
        for j in range(n):
            seg = substring(line, j * segment_um, min((j + 1) * segment_um, line.length))
            if seg.geom_type != "LineString" or seg.length <= 0:
                continue
            segments.append((component_id, j, seg))
    if not segments:
        raise ValueError("No usable boundary segments")
    stroma_union = unary_union(stroma)
    if stroma_union.is_empty:
        raise ValueError("Empty stromal polygons")
    # stromal band of each segment; the flat-capped buffer spans both sides of the line (2 x length x band_um), and the
    # segment is evaluable when the stromal part covers at least min_area_fraction x length x band_um
    rows = []
    eligible = []
    for comp, j, seg in segments:
        band = seg.buffer(band_um, cap_style=2).intersection(stroma_union)
        area = band.area
        valid = area >= min_area_fraction * seg.length * band_um
        rows.append(
            dict(
                component_id=comp,
                segment_index=j,
                length_um=seg.length,
                band_area_um2=area,
                valid=valid,
                geometry=seg,
                band=band,
            )
        )
        if valid:
            eligible.append(len(rows) - 1)
    if not eligible:
        raise ValueError("No valid stromal bands; inspect coordinate units and stroma geometry")
    # candidate segments are found by their midpoints; the exact distance to the segment line decides the assignment
    mids = np.array(
        [
            [
                rows[i]["geometry"].interpolate(0.5, normalized=True).x,
                rows[i]["geometry"].interpolate(0.5, normalized=True).y,
            ]
            for i in eligible
        ]
    )
    tree = cKDTree(mids)
    counts = np.zeros(len(rows), dtype=int)
    for x, y in cells[["x_um", "y_um"]].itertuples(index=False, name=None):
        pt = Point(x, y)
        # search radius around the midpoints: band width + segment length, enough to reach every band containing the cell
        candidates = tree.query_ball_point([x, y], band_um + segment_um)
        best = None
        for ci in candidates:
            idx = eligible[ci]
            r = rows[idx]
            if not r["band"].covers(pt):
                continue
            dist = r["geometry"].distance(pt)
            if best is None or (dist, idx) < (best[0], best[1]):
                best = (dist, idx)
        if best is not None:
            counts[best[1]] += 1
    for i, r in enumerate(rows):
        r["lymphocyte_count"] = int(counts[i])
        r["density_mm2"] = counts[i] / (r["band_area_um2"] / 1e6) if r["valid"] else np.nan
        r["covered"] = bool(r["density_mm2"] >= threshold) if r["valid"] else None
    total_length = covered_length = longest = gap_count = transitions = 0.0
    densities = []
    # non-evaluable segments break a run: a gap never bridges excluded tissue
    for comp in sorted(set(r["component_id"] for r in rows)):
        group = [r for r in rows if r["component_id"] == comp]
        run = []

        def flush(run):
            nonlocal total_length, covered_length, longest, gap_count, transitions
            if not run:
                return
            lengths = np.array([r["length_um"] for r in run])
            flags = np.array([r["covered"] for r in run], dtype=bool)
            n, l, t = runs(flags, lengths)
            gap_count += n
            longest = max(longest, l)
            transitions += t
            total_length += lengths.sum()
            covered_length += lengths[flags].sum()

        for r in group:
            if not r["valid"]:
                flush(run)
                run = []
            else:
                run.append(r)
                densities.append(r["density_mm2"])
        flush(run)
    if total_length <= 0:
        raise ValueError("No evaluable boundary")
    dens = np.array(densities)
    summary = dict(
        evaluable_boundary_um=total_length,
        coverage_percent=100 * covered_length / total_length,
        largest_gap_um=longest,
        normalized_largest_gap=longest / total_length,
        gap_count=int(gap_count),
        gap_frequency_per_mm=gap_count / (total_length / 1000),
        transitions_per_mm=transitions / (total_length / 1000),
        density_cv=float(np.std(dens) / np.mean(dens)) if np.mean(dens) > 0 else np.nan,
        total_assigned_lymphocytes=int(counts.sum()),
        n_evaluable_segments=int(sum(r["valid"] for r in rows)),
    )
    detail = pd.DataFrame([{k: v for k, v in r.items() if k not in ("geometry", "band")} for r in rows])
    return summary, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--boundaries", required=True, help="GeoJSON LineStrings in full-resolution pixels")
    p.add_argument("--stroma", required=True, help="GeoJSON stromal polygons in full-resolution pixels")
    p.add_argument("--cells", required=True, help="CSV with x_px, y_px, classification")
    p.add_argument("--um-per-pixel", type=float, required=True)
    p.add_argument("--segment-um", type=float, default=20.0)
    p.add_argument("--band-um", type=float, default=50.0)
    p.add_argument("--threshold", type=float, default=2000.0, help="coverage threshold in lymphocytes/mm^2")
    p.add_argument("--output-prefix", default="results")
    a = p.parse_args()
    if min(a.um_per_pixel, a.segment_um, a.band_um) <= 0:
        p.error("pixel size, segment and band must be positive")
    boundaries = geometries(a.boundaries, "line", a.um_per_pixel)
    stroma = geometries(a.stroma, "polygon", a.um_per_pixel)
    cells = pd.read_csv(a.cells)
    required = {"x_px", "y_px", "classification"}
    if not required.issubset(cells.columns):
        raise ValueError(f"Cells CSV requires {required}")
    cells = cells[cells.classification.astype(str).str.lower().isin(["lymphocyte", "lymphocyte-like"])].copy()
    cells["x_um"] = cells.x_px * a.um_per_pixel
    cells["y_um"] = cells.y_px * a.um_per_pixel
    summary, detail = calculate(boundaries, stroma, cells, a.segment_um, a.band_um, a.threshold)
    pd.DataFrame([summary]).to_csv(a.output_prefix + "_summary.csv", index=False)
    detail.to_csv(a.output_prefix + "_segments.csv", index=False)
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
