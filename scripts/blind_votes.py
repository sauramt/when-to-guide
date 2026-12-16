"""
blind_votes.py: read the codes of the blind comparison (demo/make_blind_test.py), count the votes and compare them with the scores.

Input  : text files that contain the codes, for example the chat messages pasted one after the other (other text is ignored),
         and results/blind_test.json, the list of pairs of the page
Usage  : python scripts/blind_votes.py votes.txt [more files]
Output : results/blind_votes.json

Rules, fixed before the first vote
    - A code that arrives twice counts once (every person has a random number); codes of another version of the page are refused.
    - People who miss two or more of the three checks, whose answer is obvious, are left out.
    - Main number per comparison: share of votes for the other policy minus share for constant CFG; "no difference" counts as 0.
      Its 95 % interval comes from a bootstrap that draws people and prompts anew, because neither the votes of one person nor
      the votes on one prompt are independent.
    - Against the two preference models, PickScore and HPSv2.1: the share of votes for the other policy among the votes for one of
      the images, next to the share that each model expects for the same pairs; and how many of these votes went to the image
      with the higher score (chance: 50 %).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402

MISSES = 2                                                                # with this many missed checks a person is left out


def decode(text, page):
    """Codes in a text -> {person: (votes, median seconds per vote)}. A vote: +1 other policy, 0 no difference, -1 constant CFG."""
    people, refused, n = {}, 0, len(page["pairs"])
    size = 6 + -(-n // 4)                                                 # bytes of a code: see the function code() of the page
    for m in re.finditer(r"wtg\s*([0-9a-f]+)", text, re.I):
        raw = bytes.fromhex(m.group(1)[:2 * size]) if len(m.group(1)) >= 2 * size else b""
        if len(raw) != size or raw[0] != page["version"] or sum(raw[:-1]) & 255 != raw[-1]:
            refused += 1
            continue
        value = [(raw[5 + (i >> 2)] >> (2 * (i & 3))) & 3 for i in range(n)]                              # 0 = not seen
        people[raw[1:4].hex()] = ({i: v - 2 for i, v in enumerate(value) if v}, raw[4] / 10)
    return people, refused


def score(run, k="pick"):
    """Score of every prompt of a run: prompt number -> value."""
    with np.load(paths.RESULTS / run / "scores.npz") as s:
        return dict(zip(s["j"].tolist(), s[k].tolist()))


def interval(x, person, prompt, draws=10_000, seed=0):
    """95 % interval of the mean of x from a bootstrap over people and prompts (both are drawn with replacement)."""
    rng = np.random.default_rng(seed)
    person, prompt = (np.unique(v, return_inverse=True)[1] for v in (person, prompt))
    P, Q = person.max() + 1, prompt.max() + 1
    w = rng.multinomial(P, np.full(P, 1 / P), size=draws)[:, person] * rng.multinomial(Q, np.full(Q, 1 / Q), size=draws)[:, prompt]
    total = w.sum(1)
    return np.quantile((w * x).sum(1)[total > 0] / total[total > 0], (0.025, 0.975)).tolist()


if __name__ == "__main__":
    page = json.load(open(paths.RESULTS / "blind_test.json", encoding="utf8"))
    text = "\n".join(open(f, encoding="utf8", errors="replace").read() for f in sys.argv[1:])
    people, refused = decode(text, page)
    checks = [i for i, p in enumerate(page["pairs"]) if p["family"] == "check"]
    # The right answer of a check is the image of constant CFG (-1). People who stop early may not have seen all checks: those count as passed.
    missed = {who: sum(votes.get(i, -1) != -1 for i in checks) for who, (votes, _) in people.items()}
    kept = {who: v for who, v in people.items() if missed[who] < MISSES}
    out = {"people": len(people), "kept": len(kept), "refused_codes": refused, "missed_checks": missed,
           "median_seconds": {who: t for who, (_, t) in people.items()}, "comparisons": {}}
    print(f"{len(people)} people, {len(people) - len(kept)} left out because of the checks, {refused} codes refused")
    runs = {(r["budget"], r["family"]): r["id"] for r in load_block(paths.CONFIGS / "test_main.yaml")}
    for budget, family in dict.fromkeys((p["budget"], p["family"]) for p in page["pairs"] if p["family"] != "check"):
        rows = [(who, p["j"], votes[i]) for who, (votes, _) in kept.items() for i, p in enumerate(page["pairs"])
                if i in votes and (p["budget"], p["family"]) == (budget, family)]
        if not rows:
            continue
        who, j, x = (np.array(c) for c in zip(*rows))
        decided = x != 0
        lo, hi = interval(x, who, j)
        r = {"votes": len(x), "prompts": len(set(j.tolist())), "other": float((x == 1).mean()), "same": float((x == 0).mean()),
             "cfg": float((x == -1).mean()), "balance": float(x.mean()), "low": lo, "high": hi, "decided": int(decided.sum())}
        if decided.any():
            r |= {"share": float((x[decided] == 1).mean()), "share_interval": interval((x[decided] == 1).astype(float), who[decided], j[decided])}
            for k in ("pick", "hps"):                                     # both scores are logits of a choice between two images
                cfg, other = score(runs[budget, "cfg"], k), score(runs[budget, family], k)
                d = np.array([other[n] - cfg[n] for n in j[decided].tolist()])
                right = (np.sign(d) == x[decided]).astype(float)
                r |= {f"{k}_expects": float((1 / (1 + np.exp(-d))).mean()), f"{k}_agrees": float(right.mean()),
                      f"{k}_agrees_interval": interval(right, who[decided], j[decided])}
        out["comparisons"][f"{family}:{budget}"] = r
        print(f"{family:8s} against constant CFG at {budget} evaluations, {r['votes']} votes on {r['prompts']} prompts: better {r['other']:.0%}, "
              f"no difference {r['same']:.0%}, worse {r['cfg']:.0%}; better minus worse {r['balance']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
              + (f"; of {r['decided']} decided votes {r['share']:.0%} for the other policy (PickScore expects {r['pick_expects']:.0%}, HPSv2.1 {r['hps_expects']:.0%}); "
                 f"same choice as PickScore {r['pick_agrees']:.0%}, HPSv2.1 {r['hps_agrees']:.0%}" if decided.any() else ""))
    json.dump(out, open(paths.RESULTS / "blind_votes.json", "w"), indent=1)
