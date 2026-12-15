"""
paths.py: every folder the code reads or writes, in one place.

Two environment variables move the large files out of the repository:
    WTG_DATA   datasets                      (default: <repo>/data)
    WTG_OUT    images, metrics and figures   (default: <repo>/outputs)
Inside WTG_OUT:
    runs/<run id>/        generated images (PNG) and per-image generation logs; several GB, never committed
    results/<run id>/     metrics of the run (JSON, CSV), per-step signals (NPZ) and a contact sheet
    cache/                features of the real COCO images (computed once)
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]                                 # the folder that contains wtg/
DATA = Path(os.environ.get("WTG_DATA", REPO / "data")).expanduser()
OUT = Path(os.environ.get("WTG_OUT", REPO / "outputs")).expanduser()

COCO = DATA / "coco2017"                                                  # annotations/ and val2017/
RUNS = OUT / "runs"
RESULTS = OUT / "results"
CACHE = OUT / "cache"
CONFIGS = REPO / "configs"                                                # frozen experiment configurations
