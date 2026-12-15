"""
blind_votes.py: count the votes of the blind comparison (demo/make_blind_test.py) and compare them with PickScore.

For every comparison it prints how often people preferred the other policy to constant CFG, with a 95 % confidence interval
from a bootstrap over prompts (the votes on one prompt are not independent). It also prints how often PickScore, the
automatic preference score of this project, agrees with the votes that were not "no difference".

Usage : python scripts/blind_votes.py votes/*.json
Output: results/blind_votes.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402


def score(run, k="pick"):
    """Score of every prompt of a run: prompt number -> value."""
    with np.load(paths.RESULTS / run / "scores.npz") as s:
        return dict(zip(s["j"].tolist(), s[k].tolist()))


def count(votes, pick_cfg, pick_other, draws=10_000):
    """Summary of the votes of one comparison. A vote is +1 (other policy), 0 (no difference) or -1 (constant CFG)."""
    prompts = sorted({v["j"] for v in votes})
    per_prompt = [np.array([v["other_wins"] for v in votes if v["j"] == j]) for j in prompts]
    x = np.concatenate(per_prompt)
    total, size = np.array([p.sum() for p in per_prompt]), np.array([len(p) for p in per_prompt])
    sample = np.random.default_rng(0).integers(len(prompts), size=(draws, len(prompts)))
    balance = total[sample].sum(1) / size[sample].sum(1)
    agree = [np.sign(pick_other[j] - pick_cfg[j]) == w for j, p in zip(prompts, per_prompt) for w in p if w != 0]
    return {"votes": len(x), "prompts": len(prompts), "other": float((x == 1).mean()), "same": float((x == 0).mean()), "cfg": float((x == -1).mean()),
            "balance": float(x.mean()), "low": float(np.quantile(balance, 0.025)), "high": float(np.quantile(balance, 0.975)),
            "pickscore_agrees": float(np.mean(agree)) if agree else None, "decided": len(agree)}


if __name__ == "__main__":
    files = sys.argv[1:]
    votes = [v for f in files for v in json.load(open(f, encoding="utf8"))]
    runs = {(r["budget"], r["family"]): r["id"] for r in load_block(paths.CONFIGS / "test_main.yaml")}
    out = {"voters": len(files), "comparisons": {}}
    for budget, family in sorted({(v["budget"], v["family"]) for v in votes}):
        part = [v for v in votes if (v["budget"], v["family"]) == (budget, family)]
        r = count(part, score(runs[budget, "cfg"]), score(runs[budget, family]))
        out["comparisons"][f"{family}:{budget}"] = r
        print(f"{family:8s} against constant CFG at {budget} evaluations, {len(files)} people, {r['votes']} votes: better {r['other']:.0%}, "
              f"no difference {r['same']:.0%}, worse {r['cfg']:.0%}; better minus worse {r['balance']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]"
              + (f"; PickScore agrees with {r['pickscore_agrees']:.0%} of {r['decided']} decided votes" if r["decided"] else ""))
    json.dump(out, open(paths.RESULTS / "blind_votes.json", "w"), indent=1)
