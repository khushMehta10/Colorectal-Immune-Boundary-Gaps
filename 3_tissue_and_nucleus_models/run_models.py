"""Tissue classes (Kather-100K ResNet50) and nuclei (KongNet, CoNIC classes) for one slide. GPU.

Usage (from the repository root): python 3_tissue_and_nucleus_models/run_models.py SLIDE_PREFIX [OUT_DIR]
OUT_DIR defaults to results/segmentation. Both models run only inside the HistoQC usable-tissue mask.
Outputs (coordinates at 0.5 um/px, the model resolution; multiply by 0.5 / slide mpp for level-0 pixels):
  model_outputs/tissue_tiles/<slide>.zarr   tile coordinates, 9-class probabilities, argmax predictions
                                            (224 px tiles = 112 um, stride 112 px = 56 um: each point covered by 4 tiles)
  model_outputs/nuclei/<slide>.zarr         nucleus x, y, class (0 Neutrophil, 1 Epithelial, 2 Lymphocyte, 3 Plasma,
                                            4 Eosinophil, 5 Connective)
  logs/inference/<slide>.json               timings, versions, counts
A model whose output already exists is skipped.
Memory: job_memory.patch() makes TIAToolbox measure memory against the Slurm job limit, so it moves its whole-slide
output canvas to disk instead of exceeding the job's memory on large slides (see job_memory.py).
"""

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tiatoolbox
import torch
import zarr
from tiatoolbox.models import NucleusDetector, PatchPredictor

import job_memory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEGMENTATION, Layout, find_qc_mask, find_slide  # noqa: E402

job_mem = job_memory.patch()

prefix = sys.argv[1]
L = Layout(sys.argv[2] if len(sys.argv) > 2 else SEGMENTATION).make()
slide = find_slide(prefix)
mask = find_qc_mask(slide.name)
name = slide.stem

log = {
    "slide": slide.name,
    "mask": str(mask),
    "tiatoolbox": tiatoolbox.__version__,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "job_memory": job_mem,
}
print("job memory seen by TIAToolbox:", job_mem, flush=True)
common = dict(masks=[mask], patch_mode=False, device="cuda", overwrite=True, output_type="zarr", num_workers=8)
# per-slide scratch folder: with overwrite=True TIAToolbox clears save_dir, so jobs running in parallel must not share it
tmp = L.tmp / name

if not (L.tiles / f"{name}.zarr").exists():
    t = time.time()
    PatchPredictor(model="resnet50-kather100k", batch_size=128).run(
        [slide], save_dir=tmp / "tiles", stride_shape=(112, 112), return_probabilities=True, **common
    )
    (tmp / "tiles" / f"{name}.zarr").rename(L.tiles / f"{name}.zarr")
    log["kather_s"] = round(time.time() - t, 1)
    print(f"tissue model finished in {log['kather_s']} s", flush=True)

if not (L.nuclei / f"{name}.zarr").exists():
    t = time.time()
    # memory_threshold=40: move the output canvas to disk at 40 % of the job's memory (TIAToolbox default: 80). The
    # check runs only after each row is merged and a merge can briefly double the canvas, so at 80 % the largest slides
    # exceeded a 128 GB job limit. Where the canvas is held does not change the result.
    NucleusDetector(model="KongNet_CoNIC_1", batch_size=32).run(
        [slide], save_dir=tmp / "nuclei", memory_threshold=40, **common
    )
    (tmp / "nuclei" / f"{name}.zarr").rename(L.nuclei / f"{name}.zarr")
    log["kongnet_s"] = round(time.time() - t, 1)
    print(f"nucleus model finished in {log['kongnet_s']} s", flush=True)

k = zarr.open(L.nuclei / f"{name}.zarr", mode="r")
log["n_nuclei"] = int(np.asarray(k["classes"]).size)
log["n_by_class"] = {int(c): int(n) for c, n in zip(*np.unique(np.asarray(k["classes"]), return_counts=True))}
p = zarr.open(L.tiles / f"{name}.zarr", mode="r")
log["n_tiles"] = int(np.asarray(p["predictions"]).size)
json.dump(log, open(L.inference_logs / f"{name}.json", "w"), indent=1)
shutil.rmtree(tmp, ignore_errors=True)
print(json.dumps(log), flush=True)
