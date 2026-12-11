"""Artifacts left inside the HistoQC usable-tissue mask: tissue folds, marker ink and out-of-focus areas.

HistoQC's own blur module is switched off in histoqc_config.ini (it removed in-focus tissue along every tissue edge and
most of the tissue on slides scanned at 20x). These two detectors replace it inside the tissue mask, on the 4 um grid.

fold   (fold / smear / colored ink) a region clearly darker than the tissue around it: 20 um mean optical density
       exceeds the median tissue OD within about 400 um by fold_od_excess. Compared with the local surroundings, not
       the whole slide. A dark region (>= artifact_min_area_um2) is kept only if it ALSO
         - is soft (sharpness ratio below fold_soft_max: folds are double-thickness and out of focus) AND not
           nucleus-dense (red OD / green OD below fold_nuclear_rg_max; dense hyperchromatic tumor scores 0.67-0.69,
           folds 0.50-0.63 on the slides checked), or
         - is extremely dark (mean excess > fold_very_dark), or
         - has a color H&E cannot produce: red OD > green OD (green/blue/black marker) or red OD < 0.3 x green OD
           (red marker; this also catches dense hemorrhage, which is neither tumor nor stroma).
       On the slides checked by eye this keeps folds, knife lines and green, red and black ink, and drops dense, dark
       papillary tumor.
blur   ratio of fine-detail to coarse-detail image energy (squared Laplacian at about 2 um/px vs. at about 6 um/px),
       averaged over 64 um and divided by the slide's own tissue median. Pale or smooth tissue has little fine AND
       little coarse detail, so its ratio stays normal; an out-of-focus area loses fine detail first, so its ratio
       drops. The threshold is deliberately strict (blur_ratio_max 0.35, regions >= blur_min_area_um2): at 0.55 it
       flagged mostly sharp tumor and muscle. It is a safety net for badly out-of-focus areas, not a fine focus check.
Masks are opened (noise removal), kept as regions above the minimum area, then widened by artifact_widen_um.
"""

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import disk

ART_PARAMS = {
    "fold_od_excess": 0.30,
    "fold_local_um": 400.0,
    "fold_soft_max": 0.62,
    "fold_nuclear_rg_max": 0.65,
    "fold_very_dark": 0.60,
    "ink_red_over_green": 1.0,
    "ink_red_under_green": 0.30,
    "blur_ratio_max": 0.35,
    "blur_min_area_um2": 20000.0,
    "blur_window_um": 64.0,
    "blur_coarse_sigma_um": 3.0,
    "artifact_min_area_um2": 10000.0,
    "artifact_widen_um": 12.0,
}


def sharpness_ratio_grid(osl, mpp, shape, G=4.0, p=ART_PARAMS):
    """Fine / coarse Laplacian energy on the G um grid (not normalized to the slide median)."""
    lvl = max(i for i, ds in enumerate(osl.level_downsamples) if ds * mpp <= 1.05)  # ~1 um level (0 if none)
    ds = osl.level_downsamples[lvl]
    um = ds * mpp
    f2 = max(1, int(round(2.0 / um)))
    res = um * f2  # ~2 um/px working resolution
    W, H = osl.level_dimensions[lvl]
    fine = np.zeros(shape, np.float64)
    coarse = np.zeros(shape, np.float64)
    cnt = np.zeros(shape, np.float64)
    step = 4096
    sig = p["blur_coarse_sigma_um"] / res
    for y in range(0, H, step):
        for x in range(0, W, step):
            w, h = min(step, W - x), min(step, H - y)
            g = np.asarray(osl.read_region((int(x * ds), int(y * ds)), lvl, (w, h)).convert("L"), np.float32)
            g = cv2.resize(g, (max(1, w // f2), max(1, h // f2)), interpolation=cv2.INTER_AREA)
            e1 = cv2.Laplacian(g, cv2.CV_32F, ksize=3) ** 2
            e2 = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), sig), cv2.CV_32F, ksize=3) ** 2 * (sig * sig) ** 2
            gy = np.clip(((y * um + (np.arange(g.shape[0]) + 0.5) * res) / G).astype(int), 0, shape[0] - 1)
            gx = np.clip(((x * um + (np.arange(g.shape[1]) + 0.5) * res) / G).astype(int), 0, shape[1] - 1)
            idx = (gy[:, None] * shape[1] + gx[None, :]).ravel()
            fine.ravel()[:] += np.bincount(idx, weights=e1.ravel(), minlength=fine.size)
            coarse.ravel()[:] += np.bincount(idx, weights=e2.ravel(), minlength=coarse.size)
            cnt.ravel()[:] += np.bincount(idx, minlength=cnt.size)
    return fine / np.maximum(cnt, 1), coarse / np.maximum(cnt, 1)


def _keep_large(m, min_px):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sz = np.bincount(lab.ravel())
    keep = sz >= min_px
    keep[0] = False
    return keep[lab]


def detect(osl, mpp, rgb, tissue, G=4.0, p=ART_PARAMS):
    """Returns (fold, blur, rel_sharpness, info): boolean masks on the grid restricted to `tissue`."""
    od3 = -np.log10((rgb.astype(np.float32) + 1) / 256)
    od = od3.mean(2)
    od_s = ndimage.uniform_filter(od, 5)  # 20 um
    # local tissue reference: median of tissue OD in ~400 um windows, computed on a 16 um grid
    k = 4
    sm = od_s[::k, ::k].copy()
    tm = tissue[::k, ::k]
    med_all = float(np.median(od_s[tissue])) if tissue.any() else 0.0
    sm[~tm] = med_all
    ref = ndimage.median_filter(sm, size=int(p["fold_local_um"] / (G * k)) | 1)
    ref = cv2.resize(ref, (tissue.shape[1], tissue.shape[0]), interpolation=cv2.INTER_LINEAR)
    excess = od_s - ref
    fine, coarse = sharpness_ratio_grid(osl, mpp, tissue.shape, G, p)
    w = int(p["blur_window_um"] / G)
    num_f = ndimage.uniform_filter(np.where(tissue, fine, 0), w)
    num_c = ndimage.uniform_filter(np.where(tissue, coarse, 0), w)
    ratio = num_f / np.maximum(num_c, 1e-6)
    rmed = float(np.median(ratio[tissue])) if tissue.any() else 1.0
    rel = ratio / max(rmed, 1e-6)
    wid = disk(max(1, int(p["artifact_widen_um"] / G)))
    # dark candidates -> keep a region only if soft, extremely dark, or not H&E-colored
    dark = _keep_large(
        ndimage.binary_opening(tissue & (excess > p["fold_od_excess"]), iterations=2),
        int(p["artifact_min_area_um2"] / G / G),
    )
    fold = np.zeros_like(tissue)
    n_dark = n_kept = 0
    dl, n_regions = ndimage.label(dark)
    if n_regions:
        idx = np.arange(1, n_regions + 1)
        m_rel = ndimage.mean(rel, dl, idx)
        m_ex = ndimage.mean(excess, dl, idx)
        m_r = ndimage.mean(od3[..., 0], dl, idx)
        m_g = ndimage.mean(od3[..., 1], dl, idx)
        rg = np.asarray(m_r) / np.maximum(np.asarray(m_g), 1e-3)
        keep = (
            ((np.asarray(m_rel) < p["fold_soft_max"]) & (rg < p["fold_nuclear_rg_max"]))
            | (np.asarray(m_ex) > p["fold_very_dark"])
            | (rg > p["ink_red_over_green"])
            | (rg < p["ink_red_under_green"])
        )
        n_dark, n_kept = int(n_regions), int(keep.sum())
        lut = np.concatenate([[False], keep])
        fold = lut[dl]
    fold = ndimage.binary_dilation(fold, structure=wid) & tissue
    blur = _keep_large(
        ndimage.binary_opening(tissue & (rel < p["blur_ratio_max"]), iterations=2), int(p["blur_min_area_um2"] / G / G)
    )
    blur = ndimage.binary_dilation(blur, structure=wid) & tissue
    info = {
        "sharpness_ratio_slide_median": round(rmed, 4),
        "od_tissue_median": round(med_all, 3),
        "dark_regions_found": n_dark,
        "dark_regions_kept_as_fold_or_ink": n_kept,
    }
    return fold, blur, rel.astype(np.float32), info
