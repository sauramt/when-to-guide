"""
make_blind_test.py: one HTML file for a blind comparison of two policies by people, without server or installation.

All scores of this project are automatic. This page asks the question directly: which of two images is better for this
prompt? Every pair shows the same prompt and the same initial noise with constant CFG and with another policy at the same
number of U-Net evaluations. The side of each policy and the order of the pairs are random for every visitor, the page
never names a policy, and the prompts are drawn at random from the test prompts, not chosen by looking at images.
At the end the page saves the votes as votes_<random number>.json; scripts/blind_votes.py counts them.

Usage
    python demo/make_blind_test.py [--n 20]          writes demo/blind_test.html (needs the images of configs/test_main.yaml)
"""

import argparse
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

# (budget, family compared with constant CFG): half of the steps at equal cost, the rule that decides per image, the small budget
COMPARISONS = ((50, "early"), (50, "ib_late"), (20, "early_p"))
SIZE, QUALITY, SEED = 448, 88, 8                                          # pixels and JPEG quality; seed of the choice of prompts

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which image is better?</title>
<style>
  body { font: 17px/1.45 system-ui, "Segoe UI", sans-serif; color: #191919; background: #fff; margin: 0 auto; padding: 20px; max-width: 960px; }
  h1 { font-size: 24px; margin: 0 0 6px; } p { margin: 0 0 12px; } .soft { color: #666; }
  #prompt { font-size: 21px; font-weight: 600; min-height: 60px; margin: 12px 0; }
  .pair { display: flex; gap: 16px; } .pair button { flex: 1; padding: 0; border: 3px solid transparent; border-radius: 8px; background: none; cursor: pointer; }
  .pair button:hover, .pair button:focus-visible { border-color: #257de0; outline: none; } .pair img { width: 100%; display: block; border-radius: 5px; }
  .row { display: flex; gap: 12px; margin-top: 14px; } .row button { flex: 1; font: inherit; padding: 12px; border: 1px solid #c2c2c2; border-radius: 8px; background: #fff; cursor: pointer; }
  .row button:hover { border-color: #257de0; } progress { width: 100%; height: 8px; } [hidden] { display: none !important; }
</style></head><body>
<h1>Which image is better for this text?</h1>
<p class="soft">Think of the image you would keep. If you see no real difference, say so. Keys: 1 = left, 2 = no difference, 3 = right, Backspace = undo.</p>
<progress id="bar" value="0" max="1"></progress>
<main id="vote">
  <div id="prompt"></div>
  <div class="pair"><button id="left" aria-label="The left image is better"><img id="a" alt="left image"></button>
                    <button id="right" aria-label="The right image is better"><img id="b" alt="right image"></button></div>
  <div class="row"><button id="l">Left is better</button><button id="n">No difference</button><button id="r">Right is better</button></div>
</main>
<main id="done" hidden><p>Thank you. Please save your votes and send the file to the person who gave you this page.</p>
  <div class="row"><button id="save">Save my votes</button></div></main>
<script>
const PAIRS = __PAIRS__;                                             // prompt, image of constant CFG, image of the other policy
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const k = Math.floor(Math.random() * (i + 1)); [a[i], a[k]] = [a[k], a[i]]; } return a; };
const order = shuffle([...PAIRS.keys()]), swap = order.map(() => Math.random() < 0.5), votes = [];
const $ = id => document.getElementById(id);
function show() {
  const i = votes.length; $("bar").value = i / order.length;
  $("vote").hidden = i >= order.length; $("done").hidden = i < order.length;
  if (i >= order.length) return;
  const p = PAIRS[order[i]]; $("prompt").textContent = p.prompt;
  $("a").src = swap[i] ? p.other : p.cfg; $("b").src = swap[i] ? p.cfg : p.other;
}
function vote(side) {                                                // side: -1 left, 0 no difference, 1 right
  const i = votes.length; if (i >= order.length) return;
  const p = PAIRS[order[i]];
  votes.push({budget: p.budget, family: p.family, j: p.j, other_wins: side === 0 ? 0 : ((side === 1) !== swap[i] ? 1 : -1)});
  show();
}
$("left").onclick = $("l").onclick = () => vote(-1); $("right").onclick = $("r").onclick = () => vote(1); $("n").onclick = () => vote(0);
document.onkeydown = e => { if (e.key === "1") vote(-1); if (e.key === "2") vote(0); if (e.key === "3") vote(1);
                            if (e.key === "Backspace" && votes.length) { e.preventDefault(); votes.pop(); show(); } };
$("save").onclick = () => {
  const name = "votes_" + Math.random().toString(36).slice(2, 8) + ".json", a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(votes)], {type: "application/json"})); a.download = name; a.click();
};
show();
</script></body></html>
"""


def embed(path):
    """An image as a data URL, reduced in size."""
    buffer = io.BytesIO()
    Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS).save(buffer, "JPEG", quality=QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write the blind comparison page.")
    ap.add_argument("--n", type=int, default=20, help="pairs per comparison")
    a = ap.parse_args()
    runs = {(r["budget"], r["family"]): r["id"] for r in load_block(paths.CONFIGS / "test_main.yaml")}
    text = {r["j"]: r["prompt"] for r in data.load("test")}
    pairs, rng = [], np.random.default_rng(SEED)
    for budget, family in COMPARISONS:
        if (budget, family) not in runs:                                  # e.g. early_p equals early and has no run of its own
            print(f"no run of {family} at {budget} evaluations: skipped")
            continue
        folders = [paths.RUNS / runs[budget, f] for f in ("cfg", family)]
        ready = sorted(j for j in text if all((d / f"{j:05d}_s0.png").exists() for d in folders))
        for j in rng.choice(ready, size=min(a.n, len(ready)), replace=False).tolist():
            cfg, other = (embed(d / f"{j:05d}_s0.png") for d in folders)
            pairs.append({"budget": budget, "family": family, "j": j, "prompt": text[j], "cfg": cfg, "other": other})
        print(f"{family} against constant CFG at {budget} evaluations: {min(a.n, len(ready))} pairs")
    out = ROOT / "demo" / "blind_test.html"
    out.write_text(PAGE.replace("__PAIRS__", json.dumps(pairs).replace("</", "<\\/")), encoding="utf8", newline="\n")
    print(f"{out}: {len(pairs)} pairs, {out.stat().st_size / 1e6:.1f} MB")
