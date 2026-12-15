"""
generate.py: generate the images of one block of experiments.

Usage
    python scripts/generate.py configs/signals.yaml [--only RUN_ID ...] [--n 20] [--batch 4]

A block file lists runs; a run is one guidance policy with one sampler, number of steps and prompt set (the format is
described in configs/README.md). The model is loaded once and the runs are done in the order of the file.

Outputs of a run, under $WTG_OUT (see wtg/paths.py)
    runs/<id>/<j>_s<s>.png       one lossless 512 x 512 image per prompt j and sample s
    runs/<id>/chunks/*.npz       logs of each batch; a batch whose log exists is skipped, so an interrupted block
                                 continues where it stopped, and a run can be extended from 500 to 1,000 prompts
    results/<id>/gen.json        configuration, U-Net evaluations per image, seconds per image, library versions
    results/<id>/gen.npz         per image: j, s, nfe, guidance weight and signals at every step
    results/<id>/sheet.jpg       contact sheet of the first 32 images, for a quick look
"""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # make the wtg package importable from anywhere
from wtg import data, paths, policies                            # noqa: E402
from wtg.sampler import sample                                   # noqa: E402
from wtg.sd import MODEL_ID, SD15                                # noqa: E402


def load_block(path):
    """Read a block file and fill in the defaults of every run."""
    block = yaml.safe_load(open(path, encoding="utf8"))
    return [{**block.get("defaults", {}), **run} for run in block["runs"]]


def versions():
    """Hardware and library versions, stored with every run."""
    import diffusers
    import transformers
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "torch": torch.__version__,
            "diffusers": diffusers.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "model": MODEL_ID}


def save_png(array, path):
    """Write one image; compression level 1 is about three times faster than the default and equally lossless."""
    Image.fromarray(array).save(path, compress_level=1)


def generate(sd, run, pool, batch_default):
    """Generate (or complete) one run."""
    out = paths.RUNS / run["id"]
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    if "prompts" in run:                                                  # an explicit list of prompt numbers j
        text = {r["j"]: r for r in data.load(run["split"])}
        rows = [text[j] for j in run["prompts"]]
    else:
        rows = data.load(run["split"], run["n"], run.get("start", 0))
    batch = run.get("batch", batch_default)
    policy = policies.make(run["policy"])
    samples = run.get("samples", [0])                                     # sample indices s: several seeds per prompt
    todo = [(s, rows[k:k + batch]) for s in samples for k in range(0, len(rows), batch)]
    t_run, new = time.time(), 0
    for s, part in todo:
        log = out / "chunks" / f"{part[0]['j']:05d}_{len(part)}_s{s}.npz"
        if log.exists():                                                  # this batch was finished earlier
            continue
        j = np.array([r["j"] for r in part])
        t0 = time.time()
        emb = sd.encode([r["prompt"] for r in part])
        noise = sd.noise([data.seed(k, s) for k in j])                    # the same noise for every policy
        z, info = sample(sd, emb, noise, policy, run["steps"], run.get("scheduler", "ddim"), items=j)
        images = sd.decode(z)
        seconds = time.time() - t0                                        # encoding + denoising + decoding
        jobs = [pool.submit(save_png, im, out / f"{k:05d}_s{s}.png") for k, im in zip(j, images)]
        extra = {a: getattr(policy, a) for a in ("onset", "end") if hasattr(policy, a)}      # adaptive policies only
        for job in jobs:
            job.result()                                                  # re-raises an error of the writer threads
        # The log is written last: its existence means that the whole batch is on disk.
        np.savez(log, j=j, s=np.full(len(j), s), nfe=info["nfe"], weights=info["weights"].astype(np.float32),
                 signals=info["signals"], timesteps=info["timesteps"], seconds=seconds, **extra)
        new += len(j)
    collect(run, out)
    print(f"{run['id']}: {new} new images in {time.time() - t_run:.0f} s", flush=True)


def collect(run, out):
    """Merge the batch logs of a run into results/<id>/ and draw the contact sheet."""
    res = paths.RESULTS / run["id"]
    res.mkdir(parents=True, exist_ok=True)
    logs = [np.load(f) for f in sorted((out / "chunks").glob("*.npz"), key=lambda f: (f.stem.split("_s")[1], f.stem))]
    keys = [k for k in logs[0].files if k not in ("timesteps", "seconds")]
    merged = {k: np.concatenate([g[k] for g in logs]) for k in keys}
    np.savez_compressed(res / "gen.npz", timesteps=logs[0]["timesteps"], **merged)
    per_image = np.concatenate([np.full(len(g["j"]), g["seconds"] / len(g["j"])) for g in logs])
    info = {**run, "n_images": len(merged["j"]), "nfe_mean": float(merged["nfe"].mean()),
            "nfe_std": float(merged["nfe"].std()), "seconds_per_image_median": float(np.median(per_image)),
            "seconds_per_image_last100": float(per_image[-100:].mean()), "env": versions()}
    json.dump(info, open(res / "gen.json", "w"), indent=2)
    files = [out / f"{a:05d}_s{b}.png" for a, b in zip(merged["j"][:32], merged["s"][:32])]
    sheet = Image.new("RGB", (8 * 192, (len(files) + 7) // 8 * 192), "white")
    for k, f in enumerate(files):
        sheet.paste(Image.open(f).resize((192, 192), Image.LANCZOS), (k % 8 * 192, k // 8 * 192))
    sheet.save(res / "sheet.jpg", quality=88)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the images of one block of experiments.")
    ap.add_argument("block", help="block file, e.g. configs/signals.yaml")
    ap.add_argument("--only", nargs="+", help="run ids to do (default: all runs of the block)")
    ap.add_argument("--n", type=int, help="override the number of prompts (smoke tests)")
    ap.add_argument("--batch", type=int, default=4, help="images per batch, unless the run sets its own")
    ap.add_argument("--compile", action="store_true", help="compile the U-Net with torch.compile")
    a = ap.parse_args()
    runs = [r for r in load_block(a.block) if not a.only or r["id"] in a.only]
    if a.n:
        runs = [{**r, "n": a.n} for r in runs]
    sd = SD15(compile_unet=a.compile)
    with ThreadPoolExecutor(4) as pool:                                   # PNG writers; the GPU does not wait for them
        for r in runs:
            generate(sd, r, pool, a.batch)
    print("BLOCK_DONE", a.block, flush=True)
