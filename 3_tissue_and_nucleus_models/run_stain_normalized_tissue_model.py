"""Second tissue-classifier pass on Macenko stain-normalized tiles, used only to find smooth muscle. GPU.

Usage (from the repository root): python 3_tissue_and_nucleus_models/run_stain_normalized_tissue_model.py SLIDE_PREFIX [OUT_DIR]
OUT_DIR defaults to results/segmentation. Needs model_outputs/tissue_tiles/<slide>.zarr from run_models.py.

Why: the Kather-100K training images were Macenko stain-normalized, while run_models.py applies the model to the
slide's raw colors. On raw colors the model calls most smooth muscle "stroma" (for example the whole muscularis propria
of TCGA-CA-5796); on normalized colors it recognizes most of that muscle, but it also calls some pale, edematous stroma
"mucus". The tissue map (map_tissue_and_boundaries.py) therefore takes every decision from the raw-color pass and uses
this pass for one question only: is this stroma smooth muscle?

Method: the same tiles as the raw-color pass (its stored coordinates: 224 px at 0.5 um/px). One Macenko stain matrix
per slide, fitted on 200 randomly chosen tissue tiles (seed 0), mapped to the standard Macenko reference (HE_REF,
MAXC_REF below); the same transform is applied to every tile of the slide.
Output: model_outputs/tissue_tiles_macenko/<slide>.zarr with the same arrays as the raw-color pass (coordinates,
probabilities, predictions) and the fitted stain matrix in its attributes; logs/inference/<slide>_macenko.json.
A slide whose output already exists is skipped.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import openslide
import torch
import zarr
from PIL import Image
from tiatoolbox.models.architecture import get_pretrained_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEGMENTATION, Layout, find_slide  # noqa: E402

HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MAXC_REF = np.array([1.9705, 1.0308])


def macenko_fit(rgb_pixels, alpha=1, beta=0.15):
    od = -np.log((rgb_pixels.astype(np.float64) + 1) / 256)
    od = od[(od > beta).all(1)]
    _, V = np.linalg.eigh(np.cov(od.T))
    V = V[:, [1, 2]]
    V[:, V[0] < 0] *= -1
    th = od @ V
    phi = np.arctan2(th[:, 1], th[:, 0])
    mn, mx = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = V @ np.array([np.cos(mn), np.sin(mn)])
    v2 = V @ np.array([np.cos(mx), np.sin(mx)])
    HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    C = np.linalg.lstsq(HE, od.T, rcond=None)[0]
    return HE, np.percentile(C, 99, axis=1)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, path, mpp, coords):
        self.path, self.mpp, self.coords = path, mpp, coords
        self.osl = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.osl is None:
            self.osl = openslide.OpenSlide(self.path)
        x0, y0, x1, y1 = self.coords[i]
        f = 0.5 / self.mpp
        reg = self.osl.read_region(
            (int(round(x0 * f)), int(round(y0 * f))), 0, (int(round((x1 - x0) * f)), int(round((y1 - y0) * f)))
        ).convert("RGB")
        return torch.from_numpy(np.asarray(reg.resize((224, 224), Image.BILINEAR)).copy())


def main(prefix, out):
    L = Layout(out).make()
    slide = find_slide(prefix)
    name = slide.stem
    dst = L.tiles_norm / f"{name}.zarr"
    if dst.exists():
        print(prefix, "exists, skipped")
        return
    t0 = time.time()
    first = zarr.open(L.tiles / f"{name}.zarr", mode="r")
    coords = np.asarray(first["coordinates"])
    raw_pred = np.asarray(first["predictions"])
    mpp = float(openslide.OpenSlide(str(slide)).properties[openslide.PROPERTY_NAME_MPP_X])
    ds = Tiles(str(slide), mpp, coords)
    rng = np.random.default_rng(0)
    tissue_idx = np.nonzero(raw_pred != 0)[0]  # raw-color pass: not background
    pick = rng.choice(tissue_idx, min(200, len(tissue_idx)), replace=False)
    pix = np.concatenate([ds[i].numpy()[::4, ::4].reshape(-1, 3) for i in pick])
    HE, maxc = macenko_fit(pix)
    dev = "cuda"
    pinv = torch.tensor(np.linalg.pinv(HE), dtype=torch.float32, device=dev)  # 2x3
    scale = torch.tensor(MAXC_REF / maxc, dtype=torch.float32, device=dev)
    href = torch.tensor(HE_REF, dtype=torch.float32, device=dev)  # 3x2
    model, _ = get_pretrained_model("resnet50-kather100k")
    model = model.to(dev).eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=14, shuffle=False)
    probs = []
    with torch.inference_mode():
        for b in dl:
            x = b.to(dev, dtype=torch.float32)  # N,224,224,3 in 0..255
            od = -torch.log((x + 1) / 256)
            c = od @ pinv.T * scale  # N,224,224,2
            y = (256 * torch.exp(-(c @ href.T)) - 1).clamp(0, 255) / 255.0  # model expects 0-1
            probs.append(model(y.permute(0, 3, 1, 2).contiguous()).cpu().numpy())
    probs = np.concatenate(probs).astype(np.float32)
    tmp = L.tiles_norm / f"{name}.zarr.part"
    z = zarr.open_group(str(tmp), mode="w")
    z["coordinates"] = coords
    z["probabilities"] = probs
    z["predictions"] = probs.argmax(1).astype(np.uint8)
    z.attrs.update(
        {
            "stain_matrix_HE": HE.tolist(),
            "max_conc": maxc.tolist(),
            "ref_HE": HE_REF.tolist(),
            "ref_max_conc": MAXC_REF.tolist(),
            "fit_tiles": int(len(pick)),
            "model": "resnet50-kather100k",
            "note": "same tiles as tissue_tiles/<slide>.zarr",
        }
    )
    tmp.rename(dst)
    log = {
        "slide": name,
        "macenko_s": round(time.time() - t0, 1),
        "n_tiles": int(len(coords)),
        "stain_matrix_HE": HE.round(4).tolist(),
        "max_conc": maxc.round(3).tolist(),
        "changed_argmax_pct": round(float(100 * (probs.argmax(1) != raw_pred).mean()), 2),
    }
    json.dump(log, open(L.inference_logs / f"{name}_macenko.json", "w"), indent=1)
    print(json.dumps(log), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else SEGMENTATION)
