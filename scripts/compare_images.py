"""
compare_images.py: how far is the image of a policy from the one that constant CFG makes from the same prompt and the same
initial noise, and how far is it from the one without guidance?

Together the two distances show what a policy keeps of the unguided image. If guidance starts late, the layout is already fixed
and the image stays close to the unguided one; if guidance covers the first steps, the image is close to the one of constant CFG
although later steps are not guided. The distance is LPIPS (Zhang et al., CVPR 2018), averaged over the prompts; two images of
constant CFG with different seeds give the scale ("other seed", from the diversity runs). Uses existing images only.

Which runs are compared
    --steps 25     runs with the same number of steps: they differ only in where the image was guided
    --budget 50    runs with the same number of U-Net evaluations: the images of the main table

Usage : python scripts/compare_images.py configs/test_main.yaml [configs/other.yaml ...] [--steps 25 | --budget 50] [--n 500]
Output: results/distance_N25.json or results/distance_B50.json: per run the mean and the standard error of both distances
        results/<id>/distance_N25.npz (or _B50): the values per prompt (j, cfg, none)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import metrics, paths                                   # noqa: E402
from wtg.data import load_block                                  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def images(run, s=0):
    """Files of a run for sample s: prompt number -> path."""
    return {int(f.name[:5]): f for f in sorted((paths.RUNS / run).glob(f"*_s{s}.png"))}


def distances(files, reference, js):
    """LPIPS between two sets of images, one value per prompt number in js (nan where one of the images is missing)."""
    d = np.full(len(js), np.nan)
    both = [k for k, j in enumerate(js) if j in files and j in reference]
    if both:
        d[both] = metrics.lpips_diversity([[reference[js[k]], files[js[k]]] for k in both], DEVICE)
    return d


def summary(d):
    """Number of prompts, mean and standard error of a set of distances; None if there are none."""
    d = d[np.isfinite(d)]
    return {"n": len(d), "mean": float(d.mean()), "se": float(d.std(ddof=1) / len(d) ** 0.5)} if len(d) > 1 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LPIPS distance to the images of constant CFG and to the unguided images.")
    ap.add_argument("blocks", nargs="+")
    ap.add_argument("--steps", type=int, default=25, help="compare the runs with this number of sampling steps")
    ap.add_argument("--budget", type=int, help="compare the runs with this number of U-Net evaluations per image instead")
    ap.add_argument("--n", type=int, default=500, help="number of prompts")
    a = ap.parse_args()
    every = list({r["id"]: r for b in a.blocks for r in load_block(b)}.values())
    specs = [r for r in every if (r["budget"] == a.budget if a.budget else r["steps"] == a.steps)]
    name = f"distance_B{a.budget}" if a.budget else f"distance_N{a.steps}"

    cfg = next(r for r in specs if r["family"] == "cfg")                 # the two references have the same number of steps
    none = next((r for r in every if r["family"] == "none" and r["steps"] == cfg["steps"]), None)
    to_cfg, to_none = images(cfg["id"]), images(none["id"]) if none else {}
    js = sorted(to_cfg)[:a.n]
    out = {"cfg": cfg["id"], "none": none["id"] if to_none else None, "distance": {}}
    runs = [(r["id"], images(r["id"])) for r in specs] + [("other seed", images(cfg["id"], s=1))]
    for run, files in runs:
        if not files:                                                    # not generated yet
            continue
        d = {"cfg": np.full(len(js), np.nan) if run == cfg["id"] else distances(files, to_cfg, js),
             "none": np.full(len(js), np.nan) if none and run == none["id"] else distances(files, to_none, js)}
        if run != "other seed":
            np.savez(paths.RESULTS / run / f"{name}.npz", j=np.array(js), **d)
        out["distance"][run] = {k: summary(v) for k, v in d.items()}
        print(f"{run:40s}", *(f"to {k}: {v['mean']:.3f} +- {v['se']:.3f} (n = {v['n']})" for k, v in out["distance"][run].items() if v), flush=True)
    json.dump(out, open(paths.RESULTS / f"{name}.json", "w"), indent=1)
