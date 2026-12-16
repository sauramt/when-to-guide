"""
make_blind_test.py: a web page on which people compare two policies without knowing which is which.

All scores of this project are automatic. This page asks people directly: which of two images is better for this text?
Every pair shows the same prompt and the same initial noise, once with constant CFG and once with another policy at the
same number of U-Net evaluations. Most pairs belong to the early window at 20 evaluations, where the two preference models
of this project disagree (PickScore sees no difference, HPSv2.1 a clear gain).

Design
    pairs     The prompts of every comparison are drawn at random from the first PROMPTS test prompts and not chosen by looking at
              the quality of the images. Every person sees a part of them, in random order and with random sides. The page
              never names a policy. A prompt whose images should not be shown to volunteers is listed in UNSUITABLE.
    checks    CHECKS pairs have an obvious answer (one image belongs to another prompt); they show who clicked at random.
    votes     At the end the page shows a code of about 80 characters that contains all votes. People copy it into a chat
              message, so the page needs no server and works on a phone. It records the votes and the median time per pair, and
              nothing about the person or the device.
    analysis  scripts/blind_votes.py reads the codes.

Usage
    python demo/make_blind_test.py              writes demo/blind_test.html, one file with all images inside
    python demo/make_blind_test.py --files DIR  writes DIR/index.html and one image file per pair, for web hosting
Both write the list of pairs, which is needed to read the codes, to results/blind_test.json. The two images of a pair are one
JPEG, side by side (constant CFG on the left); the page shows its halves as A and B.
"""

import argparse
import base64
import hashlib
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

# (budget, policy compared with constant CFG at this budget, prompts, pairs that one person sees)
COMPARISONS = ((20, "early", 60, 24), (50, "early", 30, 12), (50, "late", 30, 12))
CHECKS = 3                                                                # pairs with an obvious answer; everybody sees all of them
SIZE, QUALITY, SEED = 448, 86, 8                                          # pixels and JPEG quality; seed of the choice of prompts
PROMPTS = 500                                                             # draw from these only, so that the page does not change when more images exist
UNSUITABLE = (324, 660)                                                   # prompts replaced by the next random ones: 324 looks like an accident, 660 names a real person

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which image is better?</title>
<meta name="claude:search" content="A blind comparison of computer-generated images. Two images appear for one short text and the visitor chooses the better one, or says that there is no difference. At the end the page shows a code with the answers to copy and send.">
<style>
  :root { color-scheme: light; --ink: #191919; --soft: #5c5c5c; --line: #c9c9c9; --go: #1f5fae; }
  * { box-sizing: border-box; min-width: 0; } [hidden] { display: none !important; }
  html { background: #fff; } body { margin: 0 auto; max-width: 900px; padding: 14px 16px 20px; color: var(--ink); font: 16px/1.5 system-ui, "Segoe UI", sans-serif; }
  h1 { font-size: 30px; line-height: 1.1; margin: 6vh 0 14px; } p { margin: 0 0 12px; max-width: 62ch; }
  button { font: inherit; color: inherit; background: none; border: 1px solid var(--line); border-radius: 8px; min-height: 48px; padding: 10px 14px; cursor: pointer; }
  button:hover { border-color: var(--go); } button:focus-visible { outline: 3px solid var(--go); outline-offset: 2px; }
  .go { background: var(--go); border-color: var(--go); color: #fff; font-weight: 600; min-width: 200px; }
  .plain { border: 0; color: var(--soft); text-decoration: underline; padding-left: 0; } .plain:disabled { opacity: 0.35; cursor: default; }
  .both { display: flex; flex-wrap: wrap; gap: 12px; } progress { display: block; width: 100%; height: 6px; accent-color: var(--go); }
  #prompt { font-size: 19px; font-weight: 600; line-height: 1.3; margin: 10px 0; min-height: 50px; }
  .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; } .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 10px; }
  .pair button { position: relative; padding: 0; border: 0; min-height: 0; } .pair img { display: block; width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 6px; background: #eee; }
  .pair span { position: absolute; left: 8px; top: 8px; background: #191919; color: #fff; border-radius: 5px; padding: 0 9px; font-weight: 600; }
  #code { width: 100%; font: 15px/1.4 ui-monospace, Consolas, monospace; padding: 10px; border: 1px solid var(--line); border-radius: 8px; background: #fff; color: inherit; resize: none; }
  @media (max-width: 620px) and (orientation: portrait) { .pair { grid-template-columns: 1fr; gap: 8px; justify-items: center; } .pair img { width: auto; height: 33vh; } }
</style></head><body>
<main id="intro">
  <h1>Which image is better?</h1>
  <p>You will see <b id="total"></b> pairs of images that a computer made from a short text. For every pair, choose the image you would keep for this text. If you see no real difference, say so.</p>
  <p>It takes about 5 minutes, and you can stop at any time. Only your choices and your typical time per pair are recorded: no name and nothing about you or your device.</p>
  <p><button class="go" id="start">Start</button></p>
</main>
<main id="vote" hidden>
  <progress id="bar" value="0" max="1" aria-label="progress"></progress>
  <div id="prompt"></div>
  <div class="pair"><button id="imga" aria-label="Image A is better"><img id="a" alt="image A"><span>A</span></button>
                    <button id="imgb" aria-label="Image B is better"><img id="b" alt="image B"><span>B</span></button></div>
  <div class="row"><button id="left">A is better</button><button id="none">No difference</button><button id="right">B is better</button></div>
  <button id="back" class="plain">Undo</button> <button id="stop" class="plain">Stop here and get my code</button>
</main>
<main id="done" hidden>
  <h1>Thank you</h1>
  <p>Please send this code to the person who gave you the test. It contains your <b id="count"></b> choices and your typical time per pair, nothing else.</p>
  <p><textarea id="code" rows="4" readonly aria-label="your code"></textarea></p>
  <p class="both"><button class="go" id="copy">Copy the code</button><button id="again">Start again for another person</button></p>
</main>
<script>
const PAIRS = __PAIRS__, SHOWN = __SHOWN__, VERSION = __VERSION__;       // pair: [prompt, group, image]: left half constant CFG, right half the other policy; pairs to show per group
const $ = id => document.getElementById(id), KEY = "blind-" + VERSION;
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const k = Math.floor(Math.random() * (i + 1)); [a[i], a[k]] = [a[k], a[i]]; } return a; };
const fresh = () => {                                                     // a new person: random pairs of every group, random order and sides
  const groups = {}; PAIRS.forEach((p, i) => (groups[p[1]] = groups[p[1]] || []).push(i));
  const order = shuffle(Object.entries(groups).flatMap(([k, g]) => shuffle(g).slice(0, SHOWN[k])));
  return {order, swap: order.map(() => Math.random() < 0.5), votes: [], times: [], id: [0, 0, 0].map(() => Math.floor(Math.random() * 256)), stopped: false, started: false};
};
let s, since = 0;
try { s = JSON.parse(localStorage.getItem(KEY)); } catch (e) { }          // continue after a reload of the page
if (!s || !s.order) s = fresh();
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) { } };

function code() {                                                         // version, person, median time, 2 bits per pair, check sum
  const bytes = new Uint8Array(6 + Math.ceil(PAIRS.length / 4)), t = [...s.times].sort((x, y) => x - y);
  bytes.set([VERSION, ...s.id, Math.min(255, Math.round(10 * (t[t.length >> 1] || 0)))]);
  s.votes.forEach((v, i) => { const p = s.order[i]; bytes[5 + (p >> 2)] |= (v + 2) << (2 * (p & 3)); });   // 0 not seen, 1 constant CFG, 2 same, 3 other
  bytes[bytes.length - 1] = bytes.reduce((x, y) => x + y, 0) & 255;
  return "wtg" + [...bytes].map(b => b.toString(16).padStart(2, "0")).join("");
}
function show() {
  const i = s.votes.length, end = s.stopped || i >= s.order.length;
  $("intro").hidden = s.started; $("vote").hidden = !s.started || end; $("done").hidden = !s.started || !end;
  $("total").textContent = s.order.length; $("bar").value = i / s.order.length; $("back").disabled = !i;
  if (end) { $("count").textContent = i; $("code").value = code(); $("copy").textContent = "Copy the code"; return; }
  const p = PAIRS[s.order[i]], half = ["0 0", "100% 0"];                    // which half of the picture stands on which side
  $("prompt").textContent = p[0]; $("a").src = $("b").src = p[2];
  $("a").style.objectPosition = half[+s.swap[i]]; $("b").style.objectPosition = half[1 - s.swap[i]];
  if (i + 1 < s.order.length) new Image().src = PAIRS[s.order[i + 1]][2];  // load the next pair in advance
  since = performance.now();
}
function vote(side) {                                                     // side: -1 = A, 0 = no difference, 1 = B
  const i = s.votes.length; if (!s.started || s.stopped || i >= s.order.length) return;
  s.votes.push(side === 0 ? 0 : (side === 1) !== s.swap[i] ? 1 : -1);      // 1 = the other policy, -1 = constant CFG
  s.times.push((performance.now() - since) / 1000); save(); show();
}
$("start").onclick = () => { s.started = true; save(); show(); };
$("imga").onclick = $("left").onclick = () => vote(-1); $("imgb").onclick = $("right").onclick = () => vote(1); $("none").onclick = () => vote(0);
$("back").onclick = () => { s.votes.pop(); s.times.pop(); save(); show(); };
$("stop").onclick = () => { s.stopped = true; save(); show(); };
$("again").onclick = () => { s = fresh(); save(); show(); };
$("copy").onclick = async () => {
  $("code").select();
  try { await navigator.clipboard.writeText($("code").value); $("copy").textContent = "Copied"; }
  catch (e) { $("copy").textContent = document.execCommand("copy") ? "Copied" : "Please copy the code by hand"; }
};
document.onkeydown = e => { if (e.key === "1") vote(-1); if (e.key === "2") vote(0); if (e.key === "3") vote(1); };
show();
</script></body></html>
"""


def side_by_side(left, right):
    """Two images as one JPEG, reduced in size. SIZE is a multiple of 16, so no JPEG block contains pixels of both images."""
    picture = Image.new("RGB", (2 * SIZE, SIZE))
    for k, path in enumerate((left, right)):
        picture.paste(Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS), (k * SIZE, 0))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=QUALITY)
    return buffer.getvalue()


def choose_pairs():
    """The pairs of the page: (entry for results/blind_test.json, prompt, file of constant CFG, file of the other policy)."""
    runs = {(r["budget"], r["family"]): r["id"] for r in load_block(paths.CONFIGS / "test_main.yaml")}
    text = {r["j"]: r["prompt"] for r in data.load("test", PROMPTS)}
    image = lambda budget, family, j: paths.RUNS / runs[budget, family] / f"{j:05d}_s0.png"
    ready = sorted(j for j in text if all(image(b, f, j).exists() for b, g, *_ in COMPARISONS for f in ("cfg", g)))
    need = sum(pool for *_, pool, _ in COMPARISONS) + 2 * CHECKS
    assert len(ready) >= need + len(UNSUITABLE), f"only {len(ready)} prompts have all images, {need} are needed"
    order = np.random.default_rng(SEED).permutation(ready).tolist()       # every prompt is used once
    spare = (j for j in order[need:] if j not in UNSUITABLE)
    drawn = iter([next(spare) if j in UNSUITABLE else j for j in order[:need]])                            # all other prompts keep their place
    pairs = [({"budget": b, "family": f, "j": j}, text[j], image(b, "cfg", j), image(b, f, j))
             for b, f, pool, _ in COMPARISONS for j in (next(drawn) for _ in range(pool))]
    for _ in range(CHECKS):                                               # check: the second image belongs to another prompt
        j, wrong = next(drawn), next(drawn)
        pairs.append(({"budget": 50, "family": "check", "j": j, "wrong": wrong}, text[j], image(50, "cfg", j), image(50, "cfg", wrong)))
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write the page of the blind comparison.")
    ap.add_argument("--files", type=Path, help="folder for a version with separate image files")
    a = ap.parse_args()
    pairs = choose_pairs()
    listed = [p[0] for p in pairs]
    version = hashlib.sha256(json.dumps(listed).encode()).digest()[0]     # the codes of another page are recognised by this number
    if a.files:
        a.files.mkdir(parents=True, exist_ok=True)

    def source(k, left, right):
        """What the page loads for a pair: the picture itself, or the name of its file."""
        picture = side_by_side(left, right)
        if not a.files:
            return "data:image/jpeg;base64," + base64.b64encode(picture).decode()
        (a.files / f"{k:03d}.jpg").write_bytes(picture)
        return f"{k:03d}.jpg"

    key = lambda entry: (entry["budget"], entry["family"])
    group = {g: m for m, g in enumerate(dict.fromkeys(map(key, listed)))}                  # groups by number: the page does not name a policy
    shown = [n for *_, n in COMPARISONS] + [CHECKS]
    entries = [[prompt, group[key(entry)], source(k, cfg, other)] for k, (entry, prompt, cfg, other) in enumerate(pairs)]
    page = PAGE.replace("__PAIRS__", json.dumps(entries).replace("</", "<\\/")).replace("__SHOWN__", str(shown)).replace("__VERSION__", str(version))
    out = a.files / "index.html" if a.files else ROOT / "demo" / "blind_test.html"
    out.write_text(page, encoding="utf8", newline="\n")
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "blind_test.json").write_text(json.dumps({"version": version, "shown": shown, "pairs": listed}, indent=1), encoding="utf8", newline="\n")
    print(f"{out}: {len(pairs)} pairs, of which a person sees {sum(shown)}, version {version}, {out.stat().st_size / 1e6:.1f} MB")
