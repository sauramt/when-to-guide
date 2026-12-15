"""
compare_images.py: how far is the image of a policy from the one constant CFG makes from the same prompt and noise?

If a policy leaves the image almost unchanged, the steps it does not guide do not matter much for the content. The
distance is LPIPS (Zhang et al., CVPR 2018) between the two images, averaged over the prompts; two images of constant
CFG with different seeds give the scale ("other seed", from the diversity runs). All runs have the same number of steps,
so the only difference is where the image was guided. Uses existing images only.

Usage : python scripts/compare_images.py configs/test_main.yaml [--steps 25] [--n 500]
Output: results/<id>/to_cfg.npz (j, lpips) and results/to_cfg.json (means and standard errors)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LPIPS distance to the image of constant CFG from the same noise.")
    ap.add_argument("block")
    ap.add_argument("--steps", type=int, default=25, help="compare the runs with this number of sampling steps")
    ap.add_argument("--n", type=int, default=500, help="number of prompts")
    a = ap.parse_args()
    specs = [r for r in load_block(a.block) if r["steps"] == a.steps]
    ref = next(r["id"] for r in specs if r["family"] == "cfg")
    reference = images(ref)
    pairs = {r["id"]: images(r["id"]) for r in specs if r["id"] != ref}
    pairs["other seed"] = images(ref, s=1)                               # scale: the same policy and prompt, other noise
    out = {"reference": ref, "distance": {}}
    for name, files in pairs.items():
        js = [j for j in sorted(files) if j in reference][:a.n]
        if not js:
            continue
        d = metrics.lpips_diversity([[reference[j], files[j]] for j in js], DEVICE)
        if name != "other seed":
            np.savez(paths.RESULTS / name / "to_cfg.npz", j=np.array(js), lpips=d)
        out["distance"][name] = {"n": len(js), "mean": float(d.mean()), "se": float(d.std(ddof=1) / len(d) ** 0.5)}
        print(f"{name:40s} n = {len(js):4d}  LPIPS to {ref}: {d.mean():.3f} +- {out['distance'][name]['se']:.3f}", flush=True)
    json.dump(out, open(paths.RESULTS / "to_cfg.json", "w"), indent=1)
