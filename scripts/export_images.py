"""
export_images.py: copy the example images of every test run to results/examples/, as JPEG files.

The generated images stay on the computer that made them (several GB). The figures and the slides need the same few
prompts of every policy, so only those are copied:
    PROMPTS   chosen by their text alone, before any test image existed
    late      the first four prompts, in the order of their numbers, that IB-CFG (family ib_late) never guides; they show what
              its rule does to the prompts that it leaves without guidance (list in results/examples/late.json)
The examples are the same for every policy and are not selected for how the images look.

Usage: python scripts/export_images.py configs/test_main.yaml [configs/other.yaml ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402

PROMPTS = [205, 210, 216, 219, 201, 203, 207, 213, 217, 227, 233, 237]    # the first four are the figure of the report


def never_guided(runs, n=4):
    """The first n prompts that IB-CFG with the late switch-on leaves without guidance."""
    for run in runs:
        info = paths.RESULTS / run["id"] / "gen.npz"
        if run.get("family") == "ib_late" and info.exists():
            with np.load(info) as g:
                return sorted(g["j"][(g["s"] == 0) & (g["onset"] < 0)].tolist())[:n]
    return []


if __name__ == "__main__":
    runs = {r["id"]: r for b in sys.argv[1:] for r in load_block(b)}.values()
    late, copied = never_guided(runs), 0
    (paths.RESULTS / "examples").mkdir(parents=True, exist_ok=True)
    if late:
        json.dump(late, open(paths.RESULTS / "examples" / "late.json", "w"))
    for run in runs:
        for j in [*PROMPTS, *late]:
            source = paths.RUNS / run["id"] / f"{j:05d}_s0.png"
            target = paths.RESULTS / "examples" / run["id"] / f"{j:05d}.jpg"
            if source.exists() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.open(source).save(target, quality=93)
                copied += 1
    print(f"{copied} images copied to {paths.RESULTS / 'examples'}; never guided by IB-CFG: {late}")
