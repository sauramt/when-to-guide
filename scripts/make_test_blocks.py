"""
make_test_blocks.py: write the configurations of the test experiments from the choices made on the validation prompts.

No test setting is typed by hand: the guidance weight of every family and the settings of the IB variants are read from
results/selection.json (scripts/select_settings.py), and the number of steps N follows from the compute budget.

Equal budgets of B U-Net evaluations per image
    constant CFG       2 N = B                    N = 10, 19, 25        for B = 20, 38, 50
    fixed windows      N + guided steps = B       N = 13, 25, 33        (half of the steps guided)
    adaptive policies  the largest N whose mean cost on the validation prompts, rescaled to N steps, is at most B

Output
    configs/test_main.yaml      first 500 test prompts: every policy at the three budgets, references and the control
    configs/test_extended.yaml  the B = 50 policies on all 1,000 test prompts, three more seeds per prompt on 100
                                prompts (diversity), and DPM-Solver++ at B = 20
Usage: python scripts/make_test_blocks.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths                                            # noqa: E402

BUDGETS = (50, 20, 38)                                                    # in this order: the main table comes first
STEPS = {"cfg": {20: 10, 38: 19, 50: 25}, "window": {20: 13, 38: 25, 50: 33}}
WINDOWS = ("early", "middle", "late")


def tag(policy):
    """Short name of a policy for the run id, e.g. early_g11 or ib7_k2_time361_g11."""
    g = f"_g{policy['gamma']:g}" if "gamma" in policy else ""
    if policy["policy"] == "window":
        p = "" if policy["p"] == 0.5 else f"_p{policy['p']:g}"
        return policy["pos"] + p + g
    if policy["policy"] == "timestep_window":
        return f"tw{policy['t_on']:g}-{policy['t_off']:g}" + g
    if policy["policy"] == "ib":
        parts = [f"ib{policy['log_beta']:g}" if policy.get("log_beta") is not None else "ibon"]
        if policy.get("k", 1) != 1:
            parts.append(f"k{policy['k']}")
        if policy.get("stop"):
            parts.append(f"{policy['stop'][0]}{policy['stop'][1]:g}")
        return "_".join(parts) + g
    return policy["policy"] + g


def run(family, budget, steps, policy, **extra):
    """One entry of a block; family and budget are used by the tables and figures."""
    sampler = "_dpm" if extra.get("scheduler") == "dpm" else ""
    return {"id": f"test{sampler}_N{steps}_{tag(policy)}", "family": family, "budget": budget, "steps": steps,
            "policy": policy, **extra}


def adaptive_steps(chosen, budget):
    """Largest N with an expected cost of at most `budget`, from the cost of the same policy on validation prompts."""
    info = json.load(open(paths.RESULTS / chosen / "gen.json"))
    ratio = info["nfe_mean"] / info["steps"]                              # U-Net evaluations per step, between 1 and 2
    return int(np.floor(budget / ratio + 1e-9))


def write(name, header, defaults, runs):
    """Write a block file, one run per line, with a comment on its origin."""
    seen, lines = set(), []
    for r in runs:
        key = (r["id"], tuple(r.get("samples", [0])))
        if key not in seen:                                               # the same setting can serve two purposes
            seen.add(key)
            lines.append("  - " + yaml.safe_dump(r, default_flow_style=True, sort_keys=False, width=10_000).strip())
    text = "".join(f"# {h}\n" for h in header) + "# Written by scripts/make_test_blocks.py from results/selection.json: do not edit by hand.\n"
    text += "defaults: " + yaml.safe_dump(defaults, default_flow_style=True, sort_keys=False).strip() + "\nruns:\n" + "\n".join(lines) + "\n"
    (paths.CONFIGS / name).write_text(text, encoding="utf8", newline="\n")
    cost = sum(r.get("n", defaults.get("n", 0)) * len(r.get("samples", [0])) * r["budget"] for r in runs)
    print(f"{name}: {len(lines)} runs, about {cost / 1e3:.0f}k U-Net evaluations")


if __name__ == "__main__":
    sel = json.load(open(paths.RESULTS / "selection.json"))
    setting = {f: next(c["policy"] for c in s["candidates"] if c["run"] == s["chosen"]) for f, s in sel.items()}
    cheap_run = sel["ib_cheap"]["chosen"]
    policy = {"cfg": setting["cfg"], **{w: setting[w] for w in WINDOWS}, "ib_cheap": setting["ib_cheap"]}

    def at(family, budget, **extra):
        """The policy of a family at a budget."""
        steps = (STEPS["cfg"][budget] if family == "cfg" else STEPS["window"][budget] if family in WINDOWS
                 else adaptive_steps(cheap_run, budget))
        return run(family, budget, steps, policy[family], **extra)

    default = {"policy": "cfg", "gamma": 7.5}                              # what most users of SD 1.5 run
    ib = run("ib", 50, 25, setting["ib"])
    main50 = [at("cfg", 50), *(at(w, 50) for w in WINDOWS), at("ib_cheap", 50), ib, run("default", 50, 25, default)]
    main = [*main50]
    for b in BUDGETS[1:]:
        main += [at("cfg", b), *(at(w, b) for w in WINDOWS), at("ib_cheap", b)]
    main += [run("none", 25, 25, {"policy": "none"}), run("none", 50, 50, {"policy": "none"})]
    shuffled = {"policy": "given_onset", "gamma": setting["ib"]["gamma"], "source": ib["id"], "shuffle": True}
    main.append({**run("ib_shuffled", 50, 25, shuffled), "id": ib["id"] + "_shuffled"})
    write("test_main.yaml", ["Test experiments on the first 500 test prompts (j = 200 .. 699)."],
          {"split": "test", "n": 500, "scheduler": "ddim"}, main)

    extended = [{**r, "n": 1000} for r in main50]                          # same ids: the first 500 images are reused
    extended += [{**r, "n": 100, "samples": [1, 2, 3]} for r in main50 if r["family"] != "default"]
    extended += [at(f, 20, scheduler="dpm", n=500) for f in ("cfg", *WINDOWS, "ib_cheap")]
    write("test_extended.yaml", ["Test experiments, second stage: all 1,000 test prompts at 50 U-Net evaluations per image, three more",
                                 "seeds per prompt on the first 100 test prompts (diversity), and DPM-Solver++(2M) at 20 evaluations."],
          {"split": "test", "scheduler": "ddim"}, extended)
