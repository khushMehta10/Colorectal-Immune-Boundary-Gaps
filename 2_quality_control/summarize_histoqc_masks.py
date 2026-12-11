"""Summarize the HistoQC masks: per-artifact area fractions, color-coded overlays and review contact sheets.

Usage (from the repository root): python 2_quality_control/summarize_histoqc_masks.py [HISTOQC_OUT] [REVIEW_DIR]
Defaults: results/quality_control/histoqc and results/quality_control/review.

Every HistoQC per-module mask (<slide>_<module>.png) marks the pixels that module REMOVED;
<slide>_mask_use.png is the final usable-tissue mask. Fractions are reported relative to
"tissue" = mask_use OR any artifact-removed pixel (everything that was not background).
Writes REVIEW_DIR/artifact_fractions.tsv (input to make_qc_decisions.py), overlays/<slide>.jpg (thumbnail and
overlay side by side), sheet_<n>.jpg (3 x 3 overlays) and legend.png.
"""

import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# module -> (label, RGB); drawn in this order, later colors win
LAYERS = [
    ("small_remove", "small fragment", (150, 150, 150)),
    ("flat", "flat/bubble", (0, 200, 220)),
    ("dark", "dark/fold", (230, 0, 0)),
    ("pen_markings", "pen", (0, 90, 255)),
]
VIEW_W = 900


def load_mask(path, shape):
    if not os.path.exists(path):
        return np.zeros(shape, bool)
    m = Image.open(path).convert("L")
    if m.size != (shape[1], shape[0]):
        m = m.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(m) > 127


def main(qc_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(qc_dir, "*.svs"))):
        name = os.path.basename(d)
        p = lambda k: os.path.join(d, f"{name}_{k}.png")
        if not os.path.exists(p("mask_use")):
            continue
        use = np.asarray(Image.open(p("mask_use")).convert("L")) > 127
        masks = {k: load_mask(p(k), use.shape) for k, _, _ in LAYERS}
        tissue = use.copy()
        for m in masks.values():
            tissue |= m
        n_t = max(int(tissue.sum()), 1)
        row = {
            "slide": name,
            "patient": name[:12],
            "tissue_px": int(tissue.sum()),
            "usable_px": int(use.sum()),
            "usable_frac": round(use.sum() / n_t, 4),
        }
        for k, _, _ in LAYERS:
            row[f"{k}_frac"] = round(masks[k].sum() / n_t, 4)
        rows.append(row)

        thumb = Image.open(p("thumb")).convert("RGB").resize((use.shape[1], use.shape[0]))
        a = np.asarray(thumb).astype(np.float32)
        out = a.copy()
        for k, _, col in LAYERS:
            m = masks[k]
            out[m] = 0.45 * a[m] + 0.55 * np.array(col)
        out[~tissue] = 0.35 * a[~tissue] + 0.65 * 255  # wash out background
        # outline of the final usable mask in green
        edge = use & ~(np.roll(use, 1, 0) & np.roll(use, -1, 0) & np.roll(use, 1, 1) & np.roll(use, -1, 1))
        edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
        out[edge] = (0, 170, 0)
        ov = Image.fromarray(out.clip(0, 255).astype(np.uint8))
        h = int(ov.height * VIEW_W / ov.width)
        thumb_v = thumb.resize((VIEW_W, h), Image.LANCZOS)
        ov_v = ov.resize((VIEW_W, h), Image.LANCZOS)
        pair = Image.new("RGB", (VIEW_W * 2 + 10, h + 30), "white")
        pair.paste(thumb_v, (0, 30))
        pair.paste(ov_v, (VIEW_W + 10, 30))
        txt = f"{name[:23]}  usable={row['usable_frac']:.2f}  " + "  ".join(
            f"{lab}={row[k + '_frac']:.3f}" for k, lab, _ in LAYERS if row[k + "_frac"] >= 0.005
        )
        ImageDraw.Draw(pair).text((5, 8), txt, fill="black")
        pair.save(os.path.join(out_dir, "overlays", name[:23] + ".jpg"), quality=85)

    with open(os.path.join(out_dir, "artifact_fractions.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # contact sheets: 3x3 overlay-only tiles for fast review
    ovs = sorted(glob.glob(os.path.join(out_dir, "overlays", "*.jpg")))
    tw, n = 600, 9
    for i in range(0, len(ovs), n):
        tiles = []
        for fpath in ovs[i : i + n]:
            im = Image.open(fpath)
            im = im.crop((VIEW_W + 10, 0, im.width, im.height))
            t = im.resize((tw, int(im.height * tw / im.width)))
            canvas = Image.new("RGB", (tw, tw), "white")
            canvas.paste(t, (0, 0))
            ImageDraw.Draw(canvas).text((5, 5), os.path.basename(fpath)[:12], fill="black")
            tiles.append(canvas)
        sheet = Image.new("RGB", (tw * 3, tw * ((len(tiles) + 2) // 3)), "white")
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % 3) * tw, (j // 3) * tw))
        sheet.save(os.path.join(out_dir, f"sheet_{i // n + 1:02d}.jpg"), quality=80)

    # legend
    leg = Image.new("RGB", (260, 22 * (len(LAYERS) + 2)), "white")
    dr = ImageDraw.Draw(leg)
    for j, (_, lab, col) in enumerate(LAYERS + [("", "usable-mask outline", (0, 170, 0))]):
        dr.rectangle((5, 5 + 22 * j, 20, 20 + 22 * j), fill=col)
        dr.text((28, 7 + 22 * j), lab, fill="black")
    leg.save(os.path.join(out_dir, "legend.png"))
    print(f"{len(rows)} slides -> {out_dir}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else str(config.HISTOQC_OUT),
        sys.argv[2] if len(sys.argv) > 2 else str(config.QC_REVIEW),
    )
