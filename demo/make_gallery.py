"""
make_gallery.py: static version of the demo, one HTML file that opens without Python, GPU or network.

It shows the images of configs/demo.yaml (the example prompts of demo/app.py) for a budget chosen on the page, one
column per policy, with the number of steps and the U-Net evaluations of every image. It is the fallback if the live
demo cannot run.

Usage
    bash scripts/run_blocks.sh configs/demo.yaml      generate the images
    python demo/make_gallery.py                       write demo/gallery.html
"""

import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wtg import data, paths                                      # noqa: E402
from wtg.data import load_block                                  # noqa: E402

NAMES = {"cfg": "Constant CFG", "early": "Early window", "middle": "Middle window", "late": "Late window",
         "interval": "Published interval", "ib_cheap": "IB-CFG, reduced cost (ours)", "early_p": "Early window, tuned length",
         "stop": "Shift stop (ours)", "none": "No guidance"}
COLOURS = {"cfg": "#257de0", "early": "#f47230", "middle": "#00b894", "late": "#f2a600", "interval": "#ee7fac", "ib_cheap": "#6a4ce2", "early_p": "#b04a12",
           "stop": "#008a17", "none": "#666666"}
SIZE, QUALITY = 320, 82                                                   # pixels and JPEG quality of the embedded images

STYLE = """
body { font: 16px/1.4 system-ui, "Segoe UI", sans-serif; color: #191919; background: #fff; margin: 24px; }
h1 { font-size: 26px; margin: 0 0 4px; } p { margin: 0 0 14px; color: #666; }
button { font: inherit; padding: 6px 16px; margin-right: 8px; border: 1px solid #c2c2c2; border-radius: 6px; background: #fff; cursor: pointer; }
button[aria-pressed=true] { background: #257de0; color: #fff; border-color: #257de0; }
.prompt { font-weight: 600; margin: 22px 0 6px; }
.row { display: grid; gap: 10px; } figure { margin: 0; } img { width: 100%; display: block; border-radius: 4px; }
figcaption { font-size: 13px; color: #666; padding-top: 5px; border-top: 4px solid var(--c); } figcaption b { color: #191919; display: block; }
[hidden] { display: none !important; }
"""
SCRIPT = """
function show(b) {
  document.querySelectorAll('[data-budget]').forEach(e => e.hidden = e.dataset.budget !== b);
  document.querySelectorAll('button').forEach(e => e.setAttribute('aria-pressed', e.value === b));
}
show('50');
"""


def picture(path):
    """An image as a JPEG data URL."""
    buffer = io.BytesIO()
    Image.open(path).resize((SIZE, SIZE), Image.LANCZOS).save(buffer, "JPEG", quality=QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


if __name__ == "__main__":
    runs = load_block(paths.CONFIGS / "demo.yaml")
    runs = [r for r in runs if (paths.RESULTS / r["id"] / "gen.npz").exists()]
    cost = {}                                                             # (run, prompt) -> U-Net evaluations of that image
    for r in runs:
        with np.load(paths.RESULTS / r["id"] / "gen.npz") as g:
            cost |= {(r["id"], int(j)): int(c) for j, c in zip(g["j"], g["nfe"])}
    text = {p["j"]: p["prompt"] for p in data.load("spare")}
    budgets = sorted({r["budget"] for r in runs if r["family"] != "none"})
    body = []
    for b in budgets:
        shown = [r for r in runs if r["budget"] == b or r["family"] == "none"]
        shown.sort(key=lambda r: list(NAMES).index(r["family"]))
        for j in runs[0]["prompts"]:
            cells = "".join(
                f'<figure><img src="{picture(paths.RUNS / r["id"] / f"{j:05d}_s0.png")}" alt="{html.escape(NAMES[r["family"]] + ": " + text[j])}">'
                f'<figcaption style="--c:{COLOURS[r["family"]]}"><b>{NAMES[r["family"]]}</b>{cost[(r["id"], j)]} evaluations, {r["steps"]} steps</figcaption></figure>'
                for r in shown)
            body.append(f'<section data-budget="{b}"><div class="prompt">{html.escape(text[j])}</div>'
                        f'<div class="row" style="grid-template-columns:repeat({len(shown)},1fr)">{cells}</div></section>')
    buttons = "".join(f'<button value="{b}" onclick="show(this.value)">{b} U-Net evaluations per image</button>' for b in budgets)
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>When to Guide: gallery</title><style>{STYLE}</style></head><body>'
            f"<h1>When to Guide: cheaper classifier-free guidance in Stable Diffusion</h1>"
            f"<p>Same prompt and same initial noise in every row. Every policy has the same budget of U-Net evaluations (the image without guidance uses 25). "
            f"The prompts were chosen by their text only, before any image was generated.</p>{buttons}{''.join(body)}<script>{SCRIPT}</script></body></html>")
    out = ROOT / "demo" / "gallery.html"
    out.write_text(page, encoding="utf8")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", json.dumps({"runs": len(runs), "prompts": len(runs[0]["prompts"])}))
