"""
evaluate.py: score the generated images of one or more blocks of experiments.

Usage
    python scripts/evaluate.py configs/val_gamma.yaml [configs/other.yaml ...]

For every run of the blocks whose images exist (scripts/generate.py), it computes what is still missing:
    results/<id>/scores.npz      per image: j, s, clip, pick, hps (wtg/metrics.py)
    cache/inception/<id>.npz     Inception features of the images, for KID and FID
    results/<id>/kid.npz         per image: j and its contribution h to the KID, for paired standard errors
                                 (kid_first.npz: the same for the first 500 prompts of longer runs)
    results/<id>/metrics.json    means and standard errors, KID, FID (from 1,000 images), LPIPS diversity (runs with
                                 several samples per prompt), U-Net evaluations per image
The features of the 5,000 real COCO images are computed once (cache/inception/coco_val2017.npy). If the real images are
not there, KID and FID are left empty and filled in by a later call. Images scored before are never scored again.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import data, metrics, paths                             # noqa: E402
from wtg.data import load_block                                  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PER_IMAGE = ("clip", "pick", "hps")
FEATURES = paths.CACHE / "inception"
FIRST = 500                                                               # KID is also stored for the first 500 prompts


def stored(path, keys):
    """Arrays of an NPZ file, or empty arrays if it does not exist yet."""
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in keys}
    return {k: np.zeros(0) for k in keys}


def missing(run, prompts):
    """Images of a run that have no scores yet: (j, s) pairs, files and prompts."""
    with np.load(paths.RESULTS / run["id"] / "gen.npz") as g:
        pairs = list(zip(g["j"].tolist(), g["s"].tolist()))
    old = stored(paths.RESULTS / run["id"] / "scores.npz", ("j", "s"))
    done = set(zip(old["j"].astype(int).tolist(), old["s"].astype(int).tolist()))
    todo = [p for p in pairs if p not in done]
    files = [paths.RUNS / run["id"] / f"{j:05d}_s{s}.png" for j, s in todo]
    return todo, files, [prompts[j] for j, _ in todo]


def append(path, new):
    """Add rows to the arrays of an NPZ file, keeping them sorted by sample and prompt."""
    old = stored(path, new.keys())
    both = {k: np.concatenate([old[k], new[k]]) if len(old[k]) else new[k] for k in new}
    order = np.lexsort((both["j"], both["s"]))                            # last key is the primary one: s, then j
    np.savez(path, **{k: v[order] for k, v in both.items()})


def real_features(scorers):
    """Inception features of the real images, shape (5000, 2048); None while the images are not downloaded."""
    cache = FEATURES / "coco_val2017.npy"
    if not cache.exists():
        files = sorted((paths.COCO / "val2017").glob("*.jpg"))
        if len(files) != 5000:
            print(f"real images not complete ({len(files)} of 5000): KID and FID are skipped for now", flush=True)
            return None
        f = metrics.score_files({"inception": scorers["inception"]}, files, [""] * len(files), DEVICE, square=True)
        np.save(cache, f["inception"])
    return np.load(cache)


def summarise(run, kid, real_stats):
    """Means, standard errors and set-level metrics of one run -> results/<id>/metrics.json."""
    res = paths.RESULTS / run["id"]
    sc = stored(res / "scores.npz", ("j", "s") + PER_IMAGE)
    ft = stored(FEATURES / f"{run['id']}.npz", ("j", "s", "f"))
    first = sc["s"] == 0                                                  # one image per prompt for the main metrics
    with np.load(res / "gen.npz") as g:
        nfe = float(g["nfe"][g["s"] == 0].mean())
    out = {"id": run["id"], "n": int(first.sum()), "nfe": nfe}
    for k in PER_IMAGE:
        v = sc[k][first]
        out[k], out[k + "_se"] = float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5)
    out["kid"] = out["fid"] = None
    if kid is not None:
        keep = ft["s"] == 0
        f = ft["f"][keep]
        out["kid"], h = kid.terms(f)
        out["kid_se"] = float(h.std(ddof=1) / len(h) ** 0.5)
        js = ft["j"][keep].astype(int)                                     # sorted by prompt number
        np.savez(res / "kid.npz", j=js, h=h)                              # for paired comparisons between policies
        if len(f) > FIRST:                                                # the same prompts as the runs that stop there
            out["kid_first"], h = kid.terms(f[:FIRST])
            np.savez(res / "kid_first.npz", j=js[:FIRST], h=h)
        if len(f) >= 1000:                                                # FID is too biased below that
            out["fid"] = metrics.fid(f, *real_stats)
    samples = sorted(set(sc["s"].astype(int).tolist()))
    if len(samples) > 1:                                                  # diversity runs: several seeds per prompt
        js = sorted(set(sc["j"][sc["s"] == samples[-1]].astype(int).tolist()))
        groups = [[paths.RUNS / run["id"] / f"{j:05d}_s{s}.png" for s in samples] for j in js]
        div = metrics.lpips_diversity(groups, DEVICE)
        np.savez(res / "diversity.npz", j=np.array(js), lpips=div)
        out["lpips"], out["lpips_se"] = float(div.mean()), float(div.std(ddof=1) / len(div) ** 0.5)
    json.dump(out, open(res / "metrics.json", "w"), indent=2)
    print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in out.items()
                    if not k.endswith("_se")), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score the generated images of blocks of experiments.")
    ap.add_argument("blocks", nargs="+", help="block files, e.g. configs/val_gamma.yaml")
    a = ap.parse_args()
    FEATURES.mkdir(parents=True, exist_ok=True)
    runs = {r["id"]: r for b in a.blocks for r in load_block(b)}          # a run may appear in several blocks
    runs = [r for r in runs.values() if (paths.RESULTS / r["id"] / "gen.npz").exists()]
    prompts = {r["j"]: r["prompt"] for split in data.SPLITS for r in data.load(split)}
    work = {r["id"]: missing(r, prompts) for r in runs}
    n_new = sum(len(w[0]) for w in work.values())
    need_real = not (FEATURES / "coco_val2017.npy").exists()
    scorers = {}
    if n_new or need_real:                                                # load the four networks only if needed
        names = metrics.SCORERS if n_new else ("inception",)
        scorers = {k: metrics.SCORERS[k](DEVICE) for k in names}
    t0 = time.time()
    for run in runs:
        pairs, files, texts = work[run["id"]]
        if pairs:
            got = metrics.score_files(scorers, files, texts, DEVICE)
            j, s = np.array(pairs).T
            append(FEATURES / f"{run['id']}.npz", {"j": j, "s": s, "f": got["inception"]})
            append(paths.RESULTS / run["id"] / "scores.npz", {"j": j, "s": s, **{k: got[k] for k in PER_IMAGE}})
    print(f"scored {n_new} images in {time.time() - t0:.0f} s", flush=True)
    real = real_features(scorers)
    kid = metrics.KID(real, DEVICE) if real is not None else None
    stats = (real.mean(0).astype(np.float64), np.cov(real.astype(np.float64), rowvar=False)) if real is not None else None
    for run in runs:
        summarise(run, kid, stats)
    print("EVAL_DONE", flush=True)
