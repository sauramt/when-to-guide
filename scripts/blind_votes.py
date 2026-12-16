"""
blind_votes.py: read the codes of the blind comparison (demo/make_blind_test.py), count the votes and compare them with PickScore.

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
    - PickScore agreement: share of the votes for one of the images that went to the image with the higher PickScore (chance: 50 %).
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
        cfg, other = score(runs[budget, "cfg"]), score(runs[budget, family])
        decided = x != 0
        agree = np.array([np.sign(other[k] - cfg[k]) == v for k, v in zip(j[decided].tolist(), x[decided])], dtype=float)
        lo, hi = interval(x, who, j)
        r = {"votes": len(x), "prompts": len(set(j.tolist())), "other": float((x == 1).mean()), "same": float((x == 0).mean()),
             "cfg": float((x == -1).mean()), "balance": float(x.mean()), "low": lo, "high": hi, "decided": int(decided.sum())}
        if len(agree):
            r |= {"pickscore_agrees": float(agree.mean()), "pickscore_interval": interval(agree, who[decided], j[decided])}
        out["comparisons"][f"{family}:{budget}"] = r
        print(f"{family:8s} against constant CFG at {budget} evaluations, {r['votes']} votes on {r['prompts']} prompts: better {r['other']:.0%}, "
              f"no difference {r['same']:.0%}, worse {r['cfg']:.0%}; better minus worse {r['balance']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
              + (f"; PickScore agrees with {r['pickscore_agrees']:.0%} of {r['decided']} decided votes" if len(agree) else ""))
    json.dump(out, open(paths.RESULTS / "blind_votes.json", "w"), indent=1)
