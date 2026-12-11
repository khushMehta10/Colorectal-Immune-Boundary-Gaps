"""Tissue map, tumor-stroma boundaries, QuPath annotations, tables and review images for one slide.

Usage (from the repository root): python 4_tissue_map_and_boundaries/map_tissue_and_boundaries.py SLIDE_PREFIX [OUT_DIR]
OUT_DIR defaults to results/segmentation. Needs model_outputs/tissue_tiles/, tissue_tiles_macenko/ and
nuclei/<slide>.zarr (run_models.py, run_stain_normalized_tissue_model.py) and the HistoQC usable-tissue mask.

Tissue map (4 um grid). Labels: 0 glass/lumen space, 1 tumor epithelium, 2 stroma, 3 other tissue (fat, mucus, ...),
4 smooth muscle, 5 normal mucosa (epithelium outside tumor), 6 lumen contents / necrosis / exudate,
7 excluded artifact (fold, ink, blur).
  tissue    not white glass (optical density) AND inside the HistoQC mask, minus artifacts (artifact_detection.py) and
            uncolored marker ink: dark, smooth and colorless at 28 um AND absorbing blue clearly more than the slide's
            own tissue (region mean blue/green optical density >= slide tissue median + ink_bg_excess_min). H&E absorbs
            little blue; gray, black and teal ink absorb blue and green about equally. Without the blue check, dense,
            in-focus tumor on darkly stained slides is removed as ink.
  epithel.  smoothed epithelial-nucleus density >= density of all other nuclei, above a minimum
  tumor     epithelium inside the tumor zone: Kather tiles with p(TUM) >= 0.5, widened by 56 um; the widening does not
            reach into tiles where p(NORM) >= 0.5
  normal    epithelium outside the tumor zone where p(NORM) >= 0.25. Other epithelium outside the zone (for example
            viable cells inside necrosis) stays "other tissue".
  muscle    non-epithelial tissue where the Kather model calls muscle on raw colors OR p(MUS) >= 0.6 on Macenko
            stain-normalized colors (raw colors call most smooth muscle "stroma", see run_stain_normalized_tissue_model.py)
  debris    non-epithelial tissue in Kather DEB tiles, or neutrophil-rich inside TUM tiles (neutrophils >= 15% of
            non-epithelial nuclei and >= 300/mm2: exudate on gland surfaces). In STR/LYM tiles a mixed infiltrate
            with neutrophils is inflamed stroma and stays stroma.
  stroma    remaining non-epithelial tissue in STR/LYM tiles, or in TUM tiles with stromal nuclei
  lumen     stroma islands lying inside a hole of the epithelium mask (an enclosed space), <= 25,000 um2, where
            stroma fills less than half of that enclosed space (the rest is glass or non-stromal material: the island
            floats in a gland lumen), OR with almost no fibroblast-type nuclei (< 1000/mm2, exact count, islands
            >= 1500 um2), OR neutrophil-rich / Kather-debris. These become label 6, not stroma. A stroma pocket
            between packed glands fills its enclosed space and is kept.
            No rule uses lymphocyte density on its own: lymphocytes enter only through the total density of
            non-epithelial (or stromal-type) nuclei, and Kather LYM tiles count as stromal tiles.
Boundaries
  outer_front (primary) the outline of the tumor mass: tumor plus extracellular mucin pools within 200 um of it
            (mucinous carcinoma), closed by 100 um (glands less than about 200 um apart merge), holes filled, large
            glass areas cut out, pieces >= 0.1 mm2. Each outline point is classified by what lies within 48 um
            outside it (smoothed over 80 um along the line): stroma, muscle, normal mucosa, debris, other tissue,
            excluded artifact, or glass/lumen (tissue edge, gut lumen). Runs facing stroma and >= 200 um long are the
            primary front (an outline that faces stroma all the way round is a closed loop); runs facing muscle are
            kept separately (tumor-muscle front).
  gland_level (secondary) every tumor edge pixel within 8 um of stroma, thinned and split into lines >= 100 um (some
            are closed loops)
Outputs (folder names in config.py)
  tissue_maps/<slide>_classmap.png, boundary_lines/<slide>_paths.json (um), qupath_geojson/<slide>.geojson,
  tables/per_slide/<slide>.json, nuclei_csv/<slide>_nuclei.csv.gz,
  figures/<slide>/overview.jpg, closeup_front_<k>.jpg, closeup_gland_<k>.jpg
"""

import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import openslide
import zarr
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import disk, skeletonize

import artifact_detection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEGMENTATION, Layout, find_qc_mask, find_slide  # noqa: E402

PARAMS = {
    "grid_um": 4.0,
    "model_um": 0.5,
    "tile_um": 112.0,
    "tile_stride_um": 56.0,
    "tissue_od_min": 0.06,
    "ink_od_min": 0.35,
    "ink_sd_max": 0.06,
    "ink_spread_max": 0.55,
    "ink_min_um2": 2000.0,
    "ink_widen_um": 20.0,
    "ink_bg_excess_min": 0.04,  # ink region must absorb blue more than the slide's tissue (see docstring)
    "nuc_sigma_um": 12.0,
    "epi_min_per_mm2": 3000.0,
    "stroma_sigma_um": 24.0,
    "stroma_nuc_min_per_mm2": 800.0,
    "connective_min_per_mm2": 600.0,
    "stroma_tiles": ["STR", "LYM"],
    "tumor_prob_min": 0.5,
    "tumor_zone_widen_um": 56.0,
    "min_region_um2": 400.0,
    "contact_tol_um": 8.0,
    "min_boundary_um": 100.0,
    "norm_exclude_prob": 0.5,  # tumor-zone widening stops at tiles with p(NORM) >= this
    "norm_label_prob_min": 0.25,  # epithelium outside the tumor zone is "normal mucosa" only if p(NORM) >= this
    "muscle_norm_prob_min": 0.6,  # Macenko-pass p(MUS) that turns non-epithelial tissue into muscle
    "neut_frac_min": 0.15,
    "neut_min_per_mm2": 300.0,  # neutrophil-rich tissue -> debris/exudate
    "lumen_max_um2": 25000.0,
    "lumen_close_um": 12.0,
    "lumen_in_hole_min": 0.9,
    "lumen_hole_fill_max": 0.5,
    "lumen_con_max_per_mm2": 1000.0,
    "lumen_con_test_min_um2": 1500.0,
    "lumen_deb_prob_min": 0.3,
    "bulk_close_um": 100.0,
    "bulk_min_um2": 100000.0,
    "bulk_glass_cut_um2": 50000.0,
    "mucin_near_tumor_um": 200.0,
    "front_band_um": 48.0,
    "front_smooth_um": 80.0,
    "front_min_um": 200.0,
    **{k: v for k, v in artifact_detection.ART_PARAMS.items()},
}
KATHER = ["BACK", "NORM", "DEB", "TUM", "ADI", "MUC", "MUS", "STR", "LYM"]
NUC = {0: "Neutrophil", 1: "Epithelial", 2: "Lymphocyte", 3: "Plasma", 4: "Eosinophil", 5: "Connective"}
NUC_COLOR = {0: (255, 140, 0), 1: (220, 30, 30), 2: (0, 200, 255), 3: (200, 0, 200), 4: (255, 220, 0), 5: (40, 170, 40)}
LABELS = {
    0: "glass/lumen space",
    1: "tumor",
    2: "stroma",
    3: "other tissue",
    4: "smooth muscle",
    5: "normal mucosa",
    6: "lumen contents/debris",
    7: "excluded artifact",
}
LABEL_RGB = np.array(
    [
        [255, 255, 255],
        [215, 48, 39],
        [77, 175, 74],
        [175, 175, 175],
        [247, 129, 191],
        [152, 78, 163],
        [166, 106, 40],
        [35, 35, 35],
    ],
    np.uint8,
)
FACES = ["stroma", "muscle", "normal mucosa", "debris", "other tissue", "excluded", "glass/edge"]
FACE_COLOR = {"stroma": (0, 90, 255), "muscle": (230, 0, 200)}


# ----------------------------------------------------------------------------------------------- helpers
def load(prefix, out):
    slide_path = find_slide(prefix)
    name = slide_path.stem
    osl = openslide.OpenSlide(str(slide_path))
    mpp = float(osl.properties[openslide.PROPERTY_NAME_MPP_X])
    L = Layout(out)
    kz = zarr.open(L.nuclei / f"{name}.zarr", mode="r")
    nuc = np.stack([np.asarray(kz["x"], float), np.asarray(kz["y"], float), np.asarray(kz["classes"], int)], 1)
    tz = []
    for d in (L.tiles, L.tiles_norm):
        z = zarr.open(d / f"{name}.zarr", mode="r")
        tz.append((np.asarray(z["coordinates"]), np.asarray(z["probabilities"], float)))
    qc = np.asarray(Image.open(find_qc_mask(slide_path.name)).convert("L")) > 127
    return name, osl, mpp, nuc, tz[0], tz[1], qc


def read_grid_rgb(osl, mpp, G, shape):
    lvl = max(i for i, d in enumerate(osl.level_downsamples) if d * mpp <= G * 1.05)
    img = osl.read_region((0, 0), lvl, osl.level_dimensions[lvl]).convert("RGB")
    return np.asarray(img.resize((shape[1], shape[0]), Image.BILINEAR))


def class_prob_map(tiles, shape, p):
    """Average the overlapping 112 um tile predictions into 56 um cells, then interpolate to the grid."""
    coords, probs = tiles
    cell_px = p["tile_stride_um"] / p["model_um"]
    ci, cj = (coords[:, 1] / cell_px).astype(int), (coords[:, 0] / cell_px).astype(int)
    nH, nW = ci.max() + 3, cj.max() + 3
    acc, cnt = np.zeros((nH, nW, len(KATHER))), np.zeros((nH, nW))
    span = int(round(p["tile_um"] / p["tile_stride_um"]))
    for di in range(span):
        for dj in range(span):
            np.add.at(acc, (ci + di, cj + dj), probs)
            np.add.at(cnt, (ci + di, cj + dj), 1)
    prob = np.zeros_like(acc)
    prob[..., 0] = 1.0
    has = cnt > 0
    prob[has] = acc[has] / cnt[has][:, None]
    f = p["tile_stride_um"] / p["grid_um"]
    up = cv2.resize(
        prob.astype(np.float32), (int(np.ceil(nW * f)), int(np.ceil(nH * f))), interpolation=cv2.INTER_LINEAR
    )
    out = np.zeros(shape + (len(KATHER),), np.float32)
    h, w = min(shape[0], up.shape[0]), min(shape[1], up.shape[1])
    out[:h, :w] = up[:h, :w]
    out[h:, :, 0] = 1.0
    out[:, w:, 0] = 1.0
    return out


def count_grid(nuc, keep, shape, G, model_um):
    sel = nuc[keep]
    r = np.clip((sel[:, 1] * model_um / G).astype(int), 0, shape[0] - 1)
    c = np.clip((sel[:, 0] * model_um / G).astype(int), 0, shape[1] - 1)
    return np.bincount(r * shape[1] + c, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32)


def density(nuc, keep, shape, G, model_um, sigma_um):
    """Smoothed nuclei count on the grid, in nuclei per mm^2."""
    return ndimage.gaussian_filter(count_grid(nuc, keep, shape, G, model_um), sigma_um / G) / (G * G) * 1e6


def clean(mask, min_px):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    out = keep[lab]
    holes = ndimage.binary_fill_holes(out) & ~out
    hl, hn = ndimage.label(holes)
    if hn:
        hs = np.bincount(hl.ravel())
        small = hs < min_px
        small[0] = False
        out |= small[hl]
    return out


def keep_large(mask, min_px):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sz = np.bincount(lab.ravel())
    k = sz >= min_px
    k[0] = False
    return k[lab]


def trace_paths(skel):
    """Split a 1-px skeleton at junctions and return ordered pixel paths [(rows, cols, closed)]."""
    nb = ndimage.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - skel
    skel = skel & ~(skel & (nb >= 3))
    lab, n = ndimage.label(skel, structure=np.ones((3, 3)))
    objs = ndimage.find_objects(lab)
    paths = []
    steps = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for k, sl in enumerate(objs, start=1):
        sub = lab[sl] == k
        pix = set(zip(*np.nonzero(sub)))
        deg = {q: sum((q[0] + a, q[1] + b) in pix for a, b in steps) for q in pix}
        while pix:
            ends = [q for q in pix if deg[q] <= 1]
            cur = ends[0] if ends else next(iter(pix))
            closed = not ends
            path = [cur]
            pix.discard(cur)
            while True:
                nxt = next(((cur[0] + a, cur[1] + b) for a, b in steps if (cur[0] + a, cur[1] + b) in pix), None)
                if nxt is None:
                    break
                path.append(nxt)
                pix.discard(nxt)
                cur = nxt
            arr = np.array(path) + [sl[0].start, sl[1].start]
            closed = closed and len(path) > 2 and max(abs(arr[0] - arr[-1])) <= 1
            paths.append((arr[:, 0], arr[:, 1], closed))
    return paths


def path_len_um(r, c, G, closed):
    d = np.hypot(np.diff(r), np.diff(c)).sum()
    if closed:
        d += np.hypot(r[0] - r[-1], c[0] - c[-1])
    return float(d * G)


def polygons(mask, to_l0):
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    feats = []
    if hier is None:
        return feats
    hier = hier[0]
    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or len(c) < 3:
            continue
        rings = [c[:, 0, :]]
        j = hier[i][2]
        while j != -1:
            if len(cnts[j]) >= 3:
                rings.append(cnts[j][:, 0, :])
            j = hier[j][0]
        feats.append([[[float(x * to_l0), float(y * to_l0)] for x, y in np.vstack([r, r[:1]])] for r in rings])
    return feats


def font(sz):
    for f in (
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(f).exists():
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def ellipse(r_px):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))


# ----------------------------------------------------------------------------------------------- tissue-map steps
def lumen_pockets(S, T_all, tissue0, cnt, prob, p, G):
    """Stroma islands inside gland lumens (see module docstring). Returns (mask, n_removed, n_candidates)."""
    Ec = cv2.morphologyEx(T_all.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(int(round(p["lumen_close_um"] / G)))) > 0
    hole = ndimage.binary_fill_holes(Ec) & ~Ec
    ls, ns = ndimage.label(S)
    out = np.zeros_like(S)
    if ns == 0:
        return out, 0, 0
    area = np.bincount(ls.ravel(), minlength=ns + 1).astype(float)
    in_hole = np.bincount(ls.ravel(), weights=hole.ravel(), minlength=ns + 1) / np.maximum(area, 1)
    cand = (in_hole >= p["lumen_in_hole_min"]) & (area * G * G <= p["lumen_max_um2"])
    cand[0] = False
    if not cand.any():
        return out, 0, 0
    # how much of the enclosed space (the hole) is stroma: pockets between glands are mostly stroma; debris floating
    # in a lumen shares its hole with glass and non-stromal material
    hl, nh = ndimage.label(hole)
    hole_area = np.bincount(hl.ravel(), minlength=nh + 1).astype(float)
    hole_stroma = np.bincount(hl.ravel(), weights=S.ravel(), minlength=nh + 1)
    hole_fill = hole_stroma / np.maximum(hole_area, 1)
    hole_fill[0] = 1.0
    hole_of = np.zeros(ns + 1, int)
    sel = (ls > 0) & (hl > 0)
    pairs = np.unique(np.stack([ls[sel], hl[sel]], 1), axis=0)
    hole_of[pairs[:, 0]] = pairs[:, 1]  # islands are inside one hole (in_hole >= 0.9)
    island_fill = hole_fill[hole_of]
    per = {k: np.bincount(ls.ravel(), weights=cnt[k].ravel(), minlength=ns + 1) for k in cnt}
    a_mm2 = area * G * G / 1e6
    con_d = per[5] / np.maximum(a_mm2, 1e-9)
    nonepi = per[0] + per[2] + per[3] + per[4] + per[5]
    neut_f = per[0] / np.maximum(nonepi, 1)
    deb = np.bincount(ls.ravel(), weights=prob[..., KATHER.index("DEB")].ravel(), minlength=ns + 1) / np.maximum(
        area, 1
    )
    is_lumen = cand & (
        (island_fill < p["lumen_hole_fill_max"])
        | ((area * G * G >= p["lumen_con_test_min_um2"]) & (con_d < p["lumen_con_max_per_mm2"]))
        | (neut_f >= p["neut_frac_min"])
        | (deb >= p["lumen_deb_prob_min"])
    )
    is_lumen[0] = False
    return is_lumen[ls], int(is_lumen.sum()), int(cand.sum())


def outer_front(T, label, tissue0, p, G, mucin=None):
    """Outline of the tumor mass, each point classified by what lies just outside it.
    `mucin` (optional): extracellular mucin pools next to tumor, counted as part of the tumor mass (mucinous carcinoma).
    Returns (runs, bulk) where runs = [{'faces', 'closed', 'rows', 'cols', 'length_um'}]."""
    r = int(round(p["bulk_close_um"] / G))
    seed = T | mucin if mucin is not None else T
    bulk = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(r)) > 0
    bulk = ndimage.binary_fill_holes(bulk)
    glass = ~tissue0
    glass_big = keep_large(
        cv2.morphologyEx(glass.astype(np.uint8), cv2.MORPH_OPEN, ellipse(3)) > 0, int(p["bulk_glass_cut_um2"] / G / G)
    )
    bulk &= ~glass_big | seed
    bulk = keep_large(bulk, int(p["bulk_min_um2"] / G / G))
    cnts, _ = cv2.findContours(bulk.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return [], bulk
    # class of every pixel just outside the bulk -> nearest outline pixel
    edge = bulk & ~ndimage.binary_erosion(bulk, structure=np.ones((3, 3)))
    band_px = int(round(p["front_band_um"] / G))
    dist, (ir, ic) = ndimage.distance_transform_edt(~edge, return_indices=True)
    band = ~bulk & (dist <= band_px)
    face_of_label = {0: 6, 1: 4, 2: 0, 3: 4, 4: 1, 5: 2, 6: 3, 7: 5}  # tumor bits outside the bulk -> "other"
    lab_face = np.vectorize(face_of_label.get)(np.arange(8))
    br, bc = np.nonzero(band)
    hist = np.zeros(edge.shape + (len(FACES),), np.float32)
    np.add.at(hist, (ir[br, bc], ic[br, bc], lab_face[label[br, bc]]), 1)
    win = max(1, int(round(p["front_smooth_um"] / G / 2)))
    runs = []
    for c in cnts:
        pts = c[:, 0, :]  # (x, y), ordered, 8-connected
        if len(pts) < 3:
            continue
        rr, cc = pts[:, 1], pts[:, 0]
        h = hist[rr, cc]  # n x faces
        k = np.ones(2 * win + 1, np.float32)
        hs = np.stack(
            [np.convolve(np.concatenate([h[-win:, j], h[:, j], h[:win, j]]), k, "valid") for j in range(len(FACES))], 1
        )
        cls = np.where(hs.sum(1) > 0, hs.argmax(1), FACES.index("glass/edge"))
        # split into runs (closed contour: rotate so it starts at a change)
        change = np.nonzero(cls != np.roll(cls, 1))[0]
        if len(change) == 0:
            seg_bounds = [(0, len(cls))]
            closed_all = True
        else:
            s0 = change[0]
            cls = np.roll(cls, -s0)
            rr, cc = np.roll(rr, -s0), np.roll(cc, -s0)
            ch = np.nonzero(cls != np.roll(cls, 1))[0]
            seg_bounds = list(zip(ch, list(ch[1:]) + [len(cls)]))
            closed_all = False
        for a, b in seg_bounds:
            r_, c_ = rr[a:b], cc[a:b]
            runs.append(
                {
                    "faces": FACES[cls[a]],
                    "closed": closed_all,
                    "rows": r_,
                    "cols": c_,
                    "length_um": path_len_um(r_, c_, G, closed_all),
                }
            )
    return runs, bulk


# ----------------------------------------------------------------------------------------------- main
def main(prefix, out):
    p = PARAMS
    G = p["grid_um"]
    name, osl, mpp, nuc, tiles, tiles_n, qc = load(prefix, out)
    L = Layout(out).make()
    figdir = L.slide_figures(name)
    figdir.mkdir(parents=True, exist_ok=True)
    W, H = osl.dimensions
    shape = (int(np.ceil(H * mpp / G)), int(np.ceil(W * mpp / G)))
    to_l0 = G / mpp
    m2l0 = p["model_um"] / mpp
    px_mm2 = G * G / 1e6
    min_px = int(p["min_region_um2"] / G / G)

    # ---- tissue, marker ink, artifacts
    rgb = read_grid_rgb(osl, mpp, G, shape)
    od3 = -np.log10((rgb.astype(np.float32) + 1) / 256)
    od = od3.mean(2)
    spread = ndimage.uniform_filter((od3.max(2) - od3.min(2)) / np.maximum(od, 1e-3), 7)
    qc_g = cv2.resize(qc.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    mu = ndimage.uniform_filter(od, 7)
    sd = np.sqrt(np.clip(ndimage.uniform_filter(od * od, 7) - mu * mu, 0, None))
    ink = ndimage.binary_opening(
        (mu > p["ink_od_min"]) & (sd < p["ink_sd_max"]) & (spread < p["ink_spread_max"]), iterations=2
    )
    ink = keep_large(ink, int(p["ink_min_um2"] / G / G))
    tissue0 = ndimage.median_filter(od > p["tissue_od_min"], 3) & qc_g
    bg = od3[..., 2] / np.maximum(od3[..., 1], 1e-3)
    bg_ref = float(np.median(bg[tissue0])) if tissue0.any() else 0.0
    il, n_ink = ndimage.label(ink)
    if n_ink:
        keep_ink = np.asarray(ndimage.mean(bg, il, np.arange(1, n_ink + 1))) >= bg_ref + p["ink_bg_excess_min"]
        ink = np.concatenate([[False], keep_ink])[il]
    ink_info = {
        "tissue_blue_green_od_median": round(bg_ref, 4),
        "ink_regions_found": int(n_ink),
        "ink_regions_kept": int(ink.any() and ndimage.label(ink)[1]),
    }
    ink = ndimage.binary_dilation(ndimage.binary_closing(ink, iterations=3), structure=disk(int(p["ink_widen_um"] / G)))
    fold, blur, rel_sharp, art_info = artifact_detection.detect(osl, mpp, rgb, tissue0 & ~ink, G, p)
    art_info.update(ink_info)
    excluded = tissue0 & (ink | fold | blur)
    tissue = tissue0 & ~excluded

    # ---- model outputs on the grid
    prob = class_prob_map(tiles, shape, p)
    cls = prob.argmax(2)
    prob_n = class_prob_map(tiles_n, shape, p)
    E = density(nuc, nuc[:, 2] == 1, shape, G, p["model_um"], p["nuc_sigma_um"])
    N = density(nuc, nuc[:, 2] != 1, shape, G, p["model_um"], p["nuc_sigma_um"])
    SN = density(nuc, np.isin(nuc[:, 2], [2, 3, 4, 5]), shape, G, p["model_um"], p["stroma_sigma_um"])
    NEU = density(nuc, nuc[:, 2] == 0, shape, G, p["model_um"], p["stroma_sigma_um"])
    CD = density(nuc, nuc[:, 2] == 5, shape, G, p["model_um"], p["stroma_sigma_um"])
    cnt = {k: count_grid(nuc, nuc[:, 2] == k, shape, G, p["model_um"]) for k in NUC}

    # ---- epithelium: tumor vs normal mucosa
    epi = tissue & (E >= N) & (E >= p["epi_min_per_mm2"])
    zone = ndimage.binary_dilation(
        prob[..., KATHER.index("TUM")] >= p["tumor_prob_min"], structure=disk(int(p["tumor_zone_widen_um"] / G))
    )
    zone &= ~(prob[..., KATHER.index("NORM")] >= p["norm_exclude_prob"])
    T = clean(epi & zone, min_px)
    # normal mucosa only where the tissue model sees some normal mucosa; other non-tumor-zone epithelium (e.g. viable
    # cells inside necrosis, Kather DEB tiles) stays "other tissue"
    NM = clean(epi & ~zone & ~T & (prob[..., KATHER.index("NORM")] >= p["norm_label_prob_min"]), min_px)

    # ---- non-epithelial tissue: muscle, debris/exudate, stroma
    nonepi = tissue & ~epi & ~T
    muscle = nonepi & ((cls == KATHER.index("MUS")) | (prob_n[..., KATHER.index("MUS")] >= p["muscle_norm_prob_min"]))
    stromal_tile = np.isin(cls, [KATHER.index(k) for k in p["stroma_tiles"]])
    tum_tile = cls == KATHER.index("TUM")
    # neutrophil-rich -> exudate, only inside tumor tiles (gland-surface exudate). In STR/LYM tiles a mixed inflammatory
    # infiltrate is inflamed stroma and stays stroma.
    neut_rich = (NEU >= p["neut_frac_min"] * (SN + NEU)) & (NEU >= p["neut_min_per_mm2"]) & tum_tile
    debris = nonepi & ~muscle & ((cls == KATHER.index("DEB")) | neut_rich)
    S = (
        nonepi
        & ~muscle
        & ~debris
        & (
            stromal_tile
            | (tum_tile & (SN >= p["stroma_nuc_min_per_mm2"]) & (SN >= NEU) & (CD >= p["connective_min_per_mm2"]))
        )
    )
    S = clean(S, min_px) & ~T & ~NM & ~muscle & ~debris & tissue
    lumen, n_lumen, n_lumen_cand = lumen_pockets(S, T | NM, tissue0, cnt, prob, p, G)
    S &= ~lumen
    other = tissue & ~T & ~S & ~NM & ~muscle & ~debris & ~lumen

    label = np.zeros(shape, np.uint8)
    label[other] = 3
    label[muscle & tissue] = 4
    label[(debris | lumen) & tissue] = 6
    label[NM] = 5
    label[S] = 2
    label[T] = 1
    label[excluded] = 7

    # ---- boundaries
    edge = T & ~ndimage.binary_erosion(T, structure=np.ones((3, 3)))
    near_s = ndimage.binary_dilation(S, structure=disk(int(round(p["contact_tol_um"] / G))))
    gpaths = [
        (r, c, cl)
        for r, c, cl in trace_paths(skeletonize(edge & near_s))
        if path_len_um(r, c, G, cl) >= p["min_boundary_um"]
    ]
    # extracellular mucin pools (Kather MUC, not stroma/muscle/epithelium) within 200 um of tumor belong to the tumor
    # mass of a mucinous carcinoma; without them the outline breaks into loops around cell groups floating in mucin
    # (pale mucin often falls below the tissue OD threshold, so it is taken from the Kather MUC call itself, not from label 3)
    muc = (cls == KATHER.index("MUC")) & np.isin(label, [0, 3, 6])
    ml, mn = ndimage.label(muc)
    near_t = cv2.dilate(T.astype(np.uint8), ellipse(int(round(p["mucin_near_tumor_um"] / G)))) > 0
    keep_m = np.zeros(mn + 1, bool)
    keep_m[np.unique(ml[muc & near_t])] = True
    keep_m[0] = False
    mucin_mass = keep_m[ml]
    runs, bulk = outer_front(T, label, tissue0, p, G, mucin_mass)
    for q in runs:
        long_ = q["length_um"] >= p["front_min_um"]
        q["kind"] = (
            "front"
            if q["faces"] == "stroma" and long_
            else "front_muscle" if q["faces"] == "muscle" and long_ else "other"
        )
    front = [q for q in runs if q["kind"] == "front"]
    front_mus = [q for q in runs if q["kind"] == "front_muscle"]
    front_rest = [q for q in runs if q["kind"] == "other"]

    # ---- outputs
    Image.fromarray(label).save(L.maps / f"{name}_classmap.png")

    def xy_um(r, c):
        return [[round(float(x * G), 1), round(float(y * G), 1)] for y, x in zip(r, c)]

    bjson = {
        "slide": name,
        "mpp": mpp,
        "grid_um": G,
        "params": p,
        "labels": LABELS,
        "outer_front": [
            {
                "faces": q["faces"],
                "closed": q["closed"],
                "length_um": round(q["length_um"], 1),
                "xy_um": xy_um(q["rows"], q["cols"]),
            }
            for q in front
        ],
        "outer_front_muscle": [
            {
                "faces": q["faces"],
                "closed": q["closed"],
                "length_um": round(q["length_um"], 1),
                "xy_um": xy_um(q["rows"], q["cols"]),
            }
            for q in front_mus
        ],
        "outer_outline_other": [
            {
                "faces": q["faces"],
                "closed": q["closed"],
                "length_um": round(q["length_um"], 1),
                "xy_um": xy_um(q["rows"], q["cols"]),
            }
            for q in front_rest
        ],
        "gland_level": [
            {"closed": bool(cl), "length_um": round(path_len_um(r, c, G, cl), 1), "xy_um": xy_um(r, c)}
            for r, c, cl in gpaths
        ],
    }
    json.dump(bjson, open(L.boundaries / f"{name}_paths.json", "w"))

    with gzip.open(L.nuclei_csv / f"{name}_nuclei.csv.gz", "wt") as f:
        f.write("x_level0,y_level0,class\n")
        for x, y, c in nuc:
            f.write(f"{x * m2l0:.1f},{y * m2l0:.1f},{NUC[int(c)]}\n")

    feats = []
    for lv, cname in (
        (1, "Tumor"),
        (2, "Stroma"),
        (4, "Muscle"),
        (5, "Normal mucosa"),
        (6, "Lumen/debris"),
        (7, "Excluded artifact"),
    ):
        col = [int(v) for v in LABEL_RGB[lv]]
        for rings in polygons(label == lv, to_l0):
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": rings},
                    "properties": {"objectType": "annotation", "classification": {"name": cname, "color": col}},
                }
            )

    def line_feat(r, c, closed, cname, col, nm):
        xy = [[float((x + 0.5) * to_l0), float((y + 0.5) * to_l0)] for y, x in zip(r, c)]
        if closed:
            xy.append(xy[0])
        return {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": xy},
            "properties": {"objectType": "annotation", "name": nm, "classification": {"name": cname, "color": col}},
        }

    for q in front:
        feats.append(
            line_feat(
                q["rows"], q["cols"], q["closed"], "Outer front", list(FACE_COLOR["stroma"]), f"{q['length_um']:.0f} um"
            )
        )
    for q in front_mus:
        feats.append(
            line_feat(
                q["rows"],
                q["cols"],
                q["closed"],
                "Outer front (muscle)",
                list(FACE_COLOR["muscle"]),
                f"{q['length_um']:.0f} um",
            )
        )
    for r, c, cl in gpaths:
        feats.append(line_feat(r, c, cl, "Gland boundary", [255, 200, 0], f"{path_len_um(r, c, G, cl):.0f} um"))
    lym = nuc[nuc[:, 2] == 2]
    if len(lym):
        feats.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "MultiPoint",
                    "coordinates": [[round(float(x * m2l0), 1), round(float(y * m2l0), 1)] for x, y in lym[:, :2]],
                },
                "properties": {
                    "objectType": "annotation",
                    "classification": {"name": "Lymphocyte", "color": [0, 200, 255]},
                },
            }
        )
    json.dump({"type": "FeatureCollection", "features": feats}, open(L.qupath / f"{name}.geojson", "w"))

    lr = np.clip((lym[:, 1] * p["model_um"] / G).astype(int), 0, shape[0] - 1)
    lc = np.clip((lym[:, 0] * p["model_um"] / G).astype(int), 0, shape[1] - 1)
    lab_at = label[lr, lc]
    face_mm = {f: round(sum(q["length_um"] for q in runs if q["faces"] == f) / 1000, 2) for f in FACES}
    summ = {
        "slide": name,
        "mpp": mpp,
        "tissue_mm2": round(float(tissue.sum() * px_mm2), 2),
        "tumor_mm2": round(float(T.sum() * px_mm2), 2),
        "stroma_mm2": round(float(S.sum() * px_mm2), 2),
        "muscle_mm2": round(float((label == 4).sum() * px_mm2), 2),
        "normal_mucosa_mm2": round(float(NM.sum() * px_mm2), 2),
        "lumen_debris_mm2": round(float((label == 6).sum() * px_mm2), 2),
        "other_mm2": round(float((label == 3).sum() * px_mm2), 2),
        "excluded_mm2": {
            "ink": round(float((ink & tissue0).sum() * px_mm2), 2),
            "fold_or_colored_ink": round(float((fold & tissue0).sum() * px_mm2), 2),
            "blur": round(float((blur & tissue0).sum() * px_mm2), 2),
            "total": round(float(excluded.sum() * px_mm2), 2),
        },
        "artifact_info": art_info,
        "lumen_islands_removed": n_lumen,
        "lumen_island_candidates": n_lumen_cand,
        "lumen_islands_removed_mm2": round(float(lumen.sum() * px_mm2), 3),
        "tumor_mass_mm2": round(float(bulk.sum() * px_mm2), 2),
        "mucin_in_tumor_mass_mm2": round(float(mucin_mass.sum() * px_mm2), 2),
        "front_mm": round(sum(q["length_um"] for q in front) / 1000, 2),
        "front_pieces": len(front),
        "front_longest_mm": round(max([q["length_um"] for q in front], default=0) / 1000, 2),
        "front_muscle_mm": round(sum(q["length_um"] for q in front_mus) / 1000, 2),
        "front_muscle_pieces": len(front_mus),
        "outline_mm_by_neighbor": face_mm,
        "boundary_mm": round(sum(path_len_um(r, c, G, cl) for r, c, cl in gpaths) / 1000, 2),
        "boundary_pieces": len(gpaths),
        "longest_piece_mm": round(max([path_len_um(r, c, G, cl) for r, c, cl in gpaths], default=0) / 1000, 2),
        "epithelium_not_tumor_pct": round(float(100 * NM.sum() / max((T | NM).sum(), 1)), 1),
        "n_nuclei": int(len(nuc)),
        "nuclei_by_class": {NUC[k]: int((nuc[:, 2] == k).sum()) for k in NUC},
        "lymph_in_tumor": int((lab_at == 1).sum()),
        "lymph_in_stroma": int((lab_at == 2).sum()),
        "lymph_in_other": int(np.isin(lab_at, [3, 4, 5, 6]).sum()),
        "lymph_outside_tissue": int(np.isin(lab_at, [0, 7]).sum()),
        "kather_tiles_by_class": {k: int((tiles[1].argmax(1) == i).sum()) for i, k in enumerate(KATHER)},
        "kather_macenko_tiles_by_class": {k: int((tiles_n[1].argmax(1) == i).sum()) for i, k in enumerate(KATHER)},
        "params": p,
    }
    json.dump(summ, open(L.per_slide / f"{name}.json", "w"), indent=1)

    figures(name, osl, mpp, rgb, label, tissue, nuc, gpaths, runs, front, front_mus, summ, figdir, p)
    print(
        json.dumps(
            {
                k: v
                for k, v in summ.items()
                if k not in ("params", "kather_tiles_by_class", "kather_macenko_tiles_by_class")
            }
        )
    )


# ----------------------------------------------------------------------------------------------- figures
def figures(name, osl, mpp, rgb, label, tissue, nuc, gpaths, runs, front, front_mus, summ, figdir, p):
    G = p["grid_um"]
    shape = label.shape
    to_l0 = G / mpp
    m2l0 = p["model_um"] / mpp
    short = name[:12]
    anyt = label > 0
    rows, cols = np.nonzero(anyt) if anyt.any() else (np.array([0, shape[0] - 1]), np.array([0, shape[1] - 1]))
    mg = int(500 / G)
    br0, br1 = max(rows.min() - mg, 0), min(rows.max() + mg, shape[0] - 1) + 1
    bc0, bc1 = max(cols.min() - mg, 0), min(cols.max() + mg, shape[1] - 1) + 1
    bh, bw = br1 - br0, bc1 - bc0
    scale = min(1.0, 1100 / max(bh, bw))
    sw, sh = max(1, int(bw * scale)), max(1, int(bh * scale))
    crop = (slice(br0, br1), slice(bc0, bc1))
    a = rgb[crop].astype(np.float32)

    def classes_img(lab):
        ov = a * 0.35 + 255 * 0.65
        for lv in range(1, 8):
            m = lab[crop] == lv
            ov[m] = a[m] * 0.4 + LABEL_RGB[lv] * 0.6
        return Image.fromarray(ov.clip(0, 255).astype(np.uint8)).resize((sw, sh), Image.LANCZOS)

    def draw_line(im, r, c, col, width):
        pts = [(float((x - bc0) * scale), float((y - br0) * scale)) for y, x in zip(r[::2], c[::2])]
        if len(pts) > 1:
            ImageDraw.Draw(im).line(pts, fill=col, width=width)

    he = Image.fromarray(rgb[crop]).resize((sw, sh), Image.LANCZOS)
    cls_im = classes_img(label)
    bnd = Image.fromarray((a * 0.3 + 255 * 0.7).clip(0, 255).astype(np.uint8)).resize((sw, sh), Image.LANCZOS)
    for r, c, cl in gpaths:
        draw_line(bnd, r, c, (230, 170, 0), 1)
    for q in runs:
        if q["kind"] == "other":
            draw_line(bnd, q["rows"], q["cols"], (150, 150, 150), 1)
    for q in front_mus:
        draw_line(bnd, q["rows"], q["cols"], FACE_COLOR["muscle"], 3)
    for q in front:
        draw_line(bnd, q["rows"], q["cols"], FACE_COLOR["stroma"], 3)
    Ld = density(nuc, nuc[:, 2] == 2, shape, G, p["model_um"], 40.0)
    gray = np.repeat(rgb[crop].mean(2, keepdims=True), 3, 2) * 0.25 + 255 * 0.75
    li = (
        np.clip(Ld[crop] / max(np.percentile(Ld[tissue], 99), 1), 0, 1)[..., None]
        if tissue.any()
        else np.zeros((bh, bw, 1))
    )
    lmi = Image.fromarray((gray * (1 - li) + np.array([0, 60, 200]) * li).clip(0, 255).astype(np.uint8)).resize(
        (sw, sh), Image.LANCZOS
    )
    for q in front:
        draw_line(lmi, q["rows"], q["cols"], (255, 120, 0), 3)
    panels = [
        (he, "H&E"),
        (cls_im, "tissue classes (legend below)"),
        (
            bnd,
            "blue = outer tumor–stroma front (primary)   magenta = tumor–muscle front   "
            "gray = outline facing other tissue/glass   yellow = gland-level boundary (secondary)",
        ),
        (lmi, "blue = lymphocyte density   orange = outer tumor–stroma front"),
    ]
    pad, top, legend_h = 12, 64, 40
    grid2 = sw / sh >= 1.2
    if grid2:  # wide tissue: 2 x 2
        Wc, Hc = 2 * sw + 3 * pad, 2 * (sh + 34) + top + legend_h
        pos = [(pad, top), (2 * pad + sw, top), (pad, top + sh + 34), (2 * pad + sw, top + sh + 34)]
    else:
        Wc, Hc = 4 * sw + 5 * pad, sh + top + legend_h + 10
        pos = [(pad + i * (sw + pad), top) for i in range(4)]
    canvas = Image.new("RGB", (max(Wc, 1400), Hc), "white")
    dc = ImageDraw.Draw(canvas)
    title = (
        f"{short}   tumor {summ['tumor_mm2']} mm²   stroma {summ['stroma_mm2']} mm²   muscle {summ['muscle_mm2']} mm²   "
        f"outer front {summ['front_mm']} mm in {summ['front_pieces']} pieces (longest {summ['front_longest_mm']} mm)   "
        f"gland-level {summ['boundary_mm']} mm in {summ['boundary_pieces']} pieces"
    )
    tsize = 20
    while tsize > 10 and dc.textlength(title, font=font(tsize)) > canvas.width - 2 * pad:
        tsize -= 1
    dc.text((pad, 8), title, fill="black", font=font(tsize))
    for (im, cap), (x, y) in zip(panels, pos):
        canvas.paste(im, (x, y))
        cs = 13
        while cs > 8 and dc.textlength(cap, font=font(cs)) > sw:
            cs -= 1
        dc.text((x, y - 22), cap, fill=(60, 60, 60), font=font(cs))
    lx, ly = pad, Hc - legend_h + 8
    for lv in range(1, 8):
        dc.rectangle((lx, ly, lx + 16, ly + 16), fill=tuple(int(v) for v in LABEL_RGB[lv]), outline=(90, 90, 90))
        dc.text((lx + 22, ly), LABELS[lv], fill="black", font=font(14))
        lx += 34 + dc.textlength(LABELS[lv], font=font(14))
    canvas.save(figdir / "overview.jpg", quality=88)

    # close-ups: 2 on the primary front, 2 on gland-level boundaries
    rng = np.random.default_rng(0)

    def picks_from(paths, n, avoid):
        out = []
        for r, c in sorted(paths, key=lambda q: -len(q[0]))[:12]:
            i = rng.integers(len(r))
            pt = (r[i], c[i])
            if all(np.hypot(pt[0] - q[0], pt[1] - q[1]) * G > 1500 for q in out + avoid):
                out.append(pt)
            if len(out) == n:
                break
        return out

    fp = picks_from([(q["rows"], q["cols"]) for q in front], 2, [])
    gp = picks_from([(r, c) for r, c, cl in gpaths], 2, fp)
    for f in figdir.glob("closeup_*.jpg"):
        f.unlink()
    crop_um, out_um = 400.0, 0.5
    side0 = int(crop_um / mpp)
    lvl = osl.get_best_level_for_downsample(out_um / mpp)
    ds = osl.level_downsamples[lvl]
    npx = int(crop_um / out_um)
    for kind, pts in (("front", fp), ("gland", gp)):
        for k, (gr, gc) in enumerate(pts, start=1):
            x0, y0 = int(gc * to_l0 - side0 / 2), int(gr * to_l0 - side0 / 2)
            raw = (
                osl.read_region((x0, y0), lvl, (int(side0 / ds), int(side0 / ds)))
                .convert("RGB")
                .resize((npx, npx), Image.LANCZOS)
            )
            ann = raw.copy()
            da = ImageDraw.Draw(ann)
            f = npx / side0
            r0, c0 = int(gr - crop_um / G / 2) - 1, int(gc - crop_um / G / 2) - 1
            r1, c1 = r0 + int(crop_um / G) + 3, c0 + int(crop_um / G) + 3
            for lv in (1, 2, 4, 5, 6, 7):
                sub = np.zeros((r1 - r0, c1 - c0), np.uint8)
                rr0, cc0 = max(r0, 0), max(c0, 0)
                rr1, cc1 = min(r1, shape[0]), min(c1, shape[1])
                sub[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = label[rr0:rr1, cc0:cc1] == lv
                cs, _ = cv2.findContours(sub, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                col = tuple(int(v) for v in (LABEL_RGB[lv] if lv != 1 else (230, 0, 0)))
                for cc in cs:
                    pts2 = [(((x + c0) * to_l0 - x0) * f, ((y + r0) * to_l0 - y0) * f) for x, y in cc[:, 0, :]]
                    if len(pts2) > 2:
                        da.line(pts2 + pts2[:1], fill=col, width=2)

            def draw_path(r, c, col, w):
                sel = (np.abs(r - gr) * G < crop_um) & (np.abs(c - gc) * G < crop_um)
                if sel.sum() > 1:
                    idx = np.nonzero(sel)[0]
                    for seg in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
                        pts2 = [(((c[i] + 0.5) * to_l0 - x0) * f, ((r[i] + 0.5) * to_l0 - y0) * f) for i in seg]
                        if len(pts2) > 1:
                            da.line(pts2, fill=col, width=w)

            for r, c, cl in gpaths:
                draw_path(r, c, (255, 200, 0), 4)
            for q in front_mus:
                draw_path(q["rows"], q["cols"], FACE_COLOR["muscle"], 6)
            for q in front:
                draw_path(q["rows"], q["cols"], FACE_COLOR["stroma"], 6)
            nx, ny = nuc[:, 0] * m2l0, nuc[:, 1] * m2l0
            sel = (nx >= x0) & (nx < x0 + side0) & (ny >= y0) & (ny < y0 + side0)
            for x, y, cc in nuc[sel]:
                px, py = (x * m2l0 - x0) * f, (y * m2l0 - y0) * f
                if cc == 2:
                    da.ellipse((px - 5, py - 5, px + 5, py + 5), outline=NUC_COLOR[2], width=2)
                else:
                    da.ellipse((px - 2, py - 2, px + 2, py + 2), fill=NUC_COLOR[int(cc)])
            canvas = Image.new("RGB", (2 * npx + 30, npx + 70), "white")
            canvas.paste(raw, (10, 60))
            canvas.paste(ann, (npx + 20, 60))
            dz = ImageDraw.Draw(canvas)
            what = "outer tumor–stroma front" if kind == "front" else "gland-level boundary"
            dz.text(
                (10, 8),
                f"{short}  close-up on the {what} (400 µm)   level-0 x={x0 + side0 // 2}, y={y0 + side0 // 2}",
                fill="black",
                font=font(18),
            )
            dz.text(
                (npx + 20, 30),
                "outlines: red tumor, green stroma, pink muscle, purple normal mucosa, brown lumen/debris, "
                "black excluded artifact\n"
                "lines: blue = outer front, magenta = tumor–muscle front, yellow = gland-level; cyan ring = lymphocyte",
                fill=(60, 60, 60),
                font=font(12),
            )
            canvas.save(figdir / f"closeup_{kind}_{k}.jpg", quality=90)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else SEGMENTATION)
