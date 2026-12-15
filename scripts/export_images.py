"""
export_images.py: copy the example images of every test run to results/examples/, as JPEG files.

The generated images stay on the computer that made them (several GB). The figures and the slides need the same few
prompts of every policy, so only those are copied. The prompts were chosen by their text alone, before any test image
existed, and they are the same for every policy: the examples are not selected for a result.

Usage: python scripts/export_images.py configs/test_main.yaml [configs/other.yaml ...]
"""

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402

PROMPTS = [205, 210, 216, 219, 201, 203, 207, 213, 217, 227, 233, 237]    # the first four are the figure of the report

if __name__ == "__main__":
    copied = 0
    for run in {r["id"]: r for b in sys.argv[1:] for r in load_block(b)}.values():
        for j in PROMPTS:
            source = paths.RUNS / run["id"] / f"{j:05d}_s0.png"
            target = paths.RESULTS / "examples" / run["id"] / f"{j:05d}.jpg"
            if source.exists() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.open(source).save(target, quality=93)
                copied += 1
    print(f"{copied} images copied to {paths.RESULTS / 'examples'}")
