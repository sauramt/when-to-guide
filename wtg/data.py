"""
data.py: prompts, their split into validation and test, and the seeds.

Prompts are captions of the COCO 2017 validation set (Lin et al., ECCV 2014; annotations under CC BY 4.0). Every image
has about five captions; we keep the one with the lowest annotation id, so there is one prompt per image. The images
are shuffled once with a fixed seed and numbered j = 0, 1, 2, ...:
    val    j =   0 ..  199    tuning only: guidance weights, thresholds, stop rules
    test   j = 200 .. 1199    reported numbers only
    spare  j = 1200 ...       examples for the demo, never used in an experiment
The split is stored in configs/prompts.json, so the experiments do not depend on the COCO download.

`load_block` reads an experiment block (configs/README.md).

The seed of image j is j, whatever the policy: every policy starts from the same noise, and comparisons are paired.
Extra seeds for the diversity metric are j + 10000 * s.
"""

import json
import random

import yaml

from . import paths

SPLITS = {"val": (0, 200), "test": (200, 1200), "spare": (1200, 1300)}
FILE = paths.CONFIGS / "prompts.json"


def build():
    """Create configs/prompts.json from the COCO annotation file (needed once, the result is in the repository)."""
    ann = json.load(open(paths.COCO / "annotations" / "captions_val2017.json", encoding="utf8"))["annotations"]
    first = {}                                                            # image id -> its caption with the lowest id
    for a in sorted(ann, key=lambda a: a["id"]):
        first.setdefault(a["image_id"], a)
    ids = sorted(first)                                                   # fixed order before the seeded shuffle
    random.Random(0).shuffle(ids)
    last = max(hi for _, hi in SPLITS.values())
    rows = [{"j": j, "image_id": k, "caption_id": first[k]["id"], "prompt": " ".join(first[k]["caption"].split())}
            for j, k in enumerate(ids[:last])]                            # split() + join removes stray newlines
    FILE.write_text(json.dumps(rows, indent=0, ensure_ascii=False) + "\n", encoding="utf8")
    return rows


def load(split, n=None, start=0):
    """Prompts of a split as a list of dictionaries (j, image_id, caption_id, prompt): entries start .. start + n - 1."""
    rows = json.load(open(FILE, encoding="utf8"))
    lo, hi = SPLITS[split]
    rows = [r for r in rows if lo <= r["j"] < hi]
    return rows[start:None if n is None else start + n]


def load_block(path):
    """Read a block file and fill in the defaults of every run."""
    block = yaml.safe_load(open(path, encoding="utf8"))
    return [{**block.get("defaults", {}), **run} for run in block["runs"]]


def seed(j, s=0):
    """Seed of image j; s > 0 gives the additional samples of the same prompt."""
    return j + 10_000 * s


if __name__ == "__main__":
    rows = build()
    print(f"{len(rows)} prompts -> {FILE}")
    for r in rows[:5]:
        print(r)
