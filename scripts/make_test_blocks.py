"""
make_test_blocks.py: write the configurations of the test experiments from the choices made on the validation prompts.

No test setting is typed by hand: the guidance weight of every family and the settings of the IB variants are read from
results/selection.json (scripts/select_settings.py), and the number of steps N follows from the compute budget.

Equal budgets of B = 20, 38 and 50 U-Net evaluations per image
    fixed policies     the largest N whose cost N + guided steps is at most B, for example
                           constant CFG          N = 10, 19, 25
                           half of the steps     N = 13, 25, 33
    adaptive policies  the N whose expected cost is closest to B. The cost is measured on validation prompts for several N
                       (configs/val_cost.yaml), because these policies guide a larger share of the steps when N is small

Output
    configs/test_main.yaml      first 500 test prompts: every policy at the three budgets, references and the control
    configs/test_steps.yaml     constant CFG with as many steps as the half windows have (N = 13 and 33; N = 25 is in test_main)
    configs/test_extended.yaml  the policies at B = 20 and 50 on all 1,000 test prompts
    configs/test_tradeoff.yaml  other guidance weights at B = 50: the trade-off between realism and preference
    configs/test_dpm.yaml       every policy at B = 20 with DPM-Solver++(2M)
    configs/test_schedules.yaml linear and cosine weight schedules at B = 50
    configs/test_small.yaml     constant CFG and the early windows at B = 12, with both samplers
    configs/test_weights.yaml   constant CFG and the early window with the same guidance weight, at every budget
    configs/test_saving.yaml    25 steps with the usual weight, guidance only in the first 25, 50 or 75 % of the steps: what is saved
    configs/test_diversity.yaml three more seeds for the first 100 test prompts at B = 50
    configs/timing.yaml         policies to time on an idle GPU (scripts/benchmark.py)
    configs/demo.yaml           the example prompts of the demo at B = 20 and 50, for the static gallery
    configs/selected.yaml       the chosen setting of every family and its cost; the demo reads it
Usage: python scripts/make_test_blocks.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths, policies                                  # noqa: E402
from wtg.data import load_block                                  # noqa: E402

BUDGETS = (50, 20, 38)                                                    # in this order: the main table comes first
EXAMPLES = [1256, 1259, 1269, 1276, 1252, 1265, 1213, 1231, 1286, 1293]   # prompts of the demo, as in demo/app.py
FIXED = ("cfg", "early", "middle", "late", "interval")                    # families whose schedule is known in advance
OURS = ("early_p", "stop", "ib_cheap")                                    # cheaper variants; early_p = early window of tuned length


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
        if policy.get("stat", "D") != "D":                                # statistic other than the published one
            parts.append(policy["stat"])
        if policy.get("pooled"):
            parts.append("pooled")
        if policy.get("patience", 1) != 1:
            parts.append(f"p{policy['patience']}")
        if policy.get("k", 1) != 1:
            parts.append(f"k{policy['k']}")
        if policy.get("stop"):
            parts.append(f"{policy['stop'][0]}{policy['stop'][1]:g}")
        return "_".join(parts) + g
    return policy["policy"] + g


def run(family, budget, steps, policy, prefix="test", **extra):
    """One entry of a block; family and budget are used by the tables and figures."""
    sampler = "_dpm" if extra.get("scheduler") == "dpm" else ""
    return {"id": f"{prefix}{sampler}_N{steps}_{tag(policy)}", "family": family, "budget": budget, "steps": steps,
            "policy": policy, **extra}


def timesteps(N, scheduler):
    """Timesteps of the two samplers as diffusers computes them for SD 1.5 (checked against it in the unit tests)."""
    if scheduler == "ddim":                                               # "leading" spacing with an offset of 1
        return (np.arange(N) * (1000 // N))[::-1] + 1
    return np.linspace(0, 999, N + 1).round()[::-1][:-1].astype(int)      # DPM-Solver++: "linspace" spacing


def fixed_cost(policy, N, scheduler):
    """U-Net evaluations per image of a fixed policy with N steps."""
    schedule = policies.make(policy)
    schedule.start(1, timesteps(N, scheduler))
    return N + sum(int(schedule.needs_uncond(i)[0]) for i in range(N))


def fixed_steps(policy, budget, scheduler):
    """Largest N for which a fixed policy costs at most `budget` U-Net evaluations per image."""
    return max(N for N in range(5, budget + 1) if fixed_cost(policy, N, scheduler) <= budget)


def measured_cost(policy, chosen, scheduler="ddim"):
    """Mean cost of an adaptive policy on validation prompts, {N: U-Net evaluations per image}: the run that was chosen, and
    the runs of configs/val_cost.yaml with other numbers of steps."""
    runs = [r for r in load_block(paths.CONFIGS / "val_cost.yaml") if r["policy"] == policy and r["scheduler"] == scheduler]
    files = [paths.RESULTS / r["id"] / "gen.json" for r in runs] + ([paths.RESULTS / chosen / "gen.json"] if scheduler == "ddim" else [])
    info = [json.load(open(f)) for f in files if f.exists()]
    return {i["steps"]: round(i["nfe_mean"], 2) for i in sorted(info, key=lambda i: i["steps"])}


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
    size = lambda r: r.get("n", defaults.get("n", len(defaults.get("prompts", []))))
    cost = sum(size(r) * len(r.get("samples", defaults.get("samples", [0]))) * r["budget"] for r in runs)
    print(f"{name}: {len(lines)} runs, about {cost / 1e3:.0f}k U-Net evaluations")


def cost_per_step(chosen):
    """U-Net evaluations per sampling step of a validation run: 1 without guidance, 2 with guidance at every step."""
    info = json.load(open(paths.RESULTS / chosen / "gen.json"))
    return round(info["nfe_mean"] / info["steps"], 3)


if __name__ == "__main__":
    sel = json.load(open(paths.RESULTS / "selection.json"))
    setting = {f: next(c["policy"] for c in s["candidates"] if c["run"] == s["chosen"]) for f, s in sel.items()}

    def key(family, budget):
        """Name of the choice that holds at a budget: the small budget has its own for some families (<family>_b20)."""
        return f"{family}_b{budget}" if f"{family}_b{budget}" in setting else family

    def at(family, budget, **extra):
        """The policy of a family at a budget."""
        policy, chosen = setting[key(family, budget)], sel[key(family, budget)]["chosen"]
        sampler = extra.get("scheduler", "ddim")
        steps = (fixed_steps(policy, budget, sampler) if policy["policy"] != "ib"
                 else policies.affordable_steps(measured_cost(policy, chosen, sampler), budget))
        return run(family, budget, steps, policy, **extra)

    def families(budget):
        """All families at a budget; the early window of tuned length only where it differs from the one with p = 0.5."""
        same = "early_p" in setting and setting[key("early_p", budget)] == setting[key("early", budget)]
        return [f for f in (*FIXED, *OURS) if f in setting and not (f == "early_p" and same)]

    ours = [f for f in families(50) if f in OURS]
    tiny = [f for f in families(12) if f in ("cfg", "early", "early_p")] if "cfg_b12" in setting else []          # tested at 12 evaluations

    default = {"policy": "cfg", "gamma": 7.5}                              # what most users of SD 1.5 run
    ib = run("ib", 50, 25, setting["ib"])
    main50 = [*(at(f, 50) for f in FIXED), *(at(f, 50) for f in ours), ib, run("default", 50, 25, default)]
    main = [*main50]
    for b in BUDGETS[1:]:
        main += [at(f, b) for f in families(b)]
    if setting[key("cfg", 20)] != default:                                # constant CFG with another weight at the small budget
        main.append(run("default", 20, 10, default))
    main += [run("none", 25, 25, {"policy": "none"}), run("none", 50, 50, {"policy": "none"})]
    # Control for the value of adapting to the prompt (scripts/adaptivity.py): IB-CFG at log beta* = 7, where the switch-on steps are
    # spread over the trajectory, and the same switch-on steps given to other prompts. With thresholds that most prompts pass at
    # the first step there would be almost nothing to shuffle.
    late = ib if setting["ib_gamma"] == setting["ib"] else run("ib_late", 50, 25, setting["ib_gamma"])
    shuffled = {"policy": "given_onset", "gamma": late["policy"]["gamma"], "source": late["id"], "shuffle": True}
    main += [late, {**run("ib_shuffled", 50, 25, shuffled), "id": late["id"] + "_shuffled"}]
    write("test_main.yaml", ["Test experiments on the first 500 test prompts (j = 200 .. 699)."],
          {"split": "test", "n": 500, "scheduler": "ddim"}, main)

    pairs = [(b, at("early", b)["steps"]) for b in BUDGETS]
    if "early_p" in families(20):                                         # the same question for the tuned window at the small budget
        pairs.append((20, at("early_p", 20)["steps"]))
    have = {at("cfg", b)["id"] for b in BUDGETS}                          # some of these runs are constant CFG at another budget
    longer = [r for r in (run("cfg", 2 * N, N, setting[key("cfg", b)]) for b, N in pairs) if r["id"] not in have]
    write("test_steps.yaml", ["Constant CFG with the number of steps of the half windows, at a higher cost. Compared with constant CFG at the budget it gives",
                              "the value of the extra steps, and compared with the windows the price of guiding only half of them."],
          {"split": "test", "n": 500, "scheduler": "ddim"}, longer)

    # HPSv2.1 grows with the guidance weight over the whole tested range, and the early window has a larger weight than constant CFG. To
    # separate the window from the weight, constant CFG also gets the weight of the window, and the window the one of constant CFG.
    crossed = []
    for b, sampler in ((50, "ddim"), (38, "ddim"), (20, "ddim"), (12, "ddim"), (20, "dpm")):
        if key("cfg", b) == "cfg" and b == 12:                            # the small budget has not been tuned yet
            continue
        extra = {"scheduler": sampler} if sampler != "ddim" else {}
        policy = {f: setting[key(f, b)] for f in ("cfg", "early")}
        for f, g in (("cfg", policy["early"]["gamma"]), ("early", setting["cfg"]["gamma"])):
            if g != policy[f]["gamma"] and not (f == "early" and sampler == "dpm"):
                new = {**policy[f], "gamma": g}
                crossed.append(run({"cfg": "cfg_strong", "early": "early_weak"}[f], b, fixed_steps(new, b, sampler), new, **extra))
    write("test_weights.yaml", ["Is an early window better because of its extra steps or because of its larger weight? Constant CFG with the weight of",
                                "the window (cfg_strong) and the window with the weight of constant CFG (early_weak), at every budget."],
          {"split": "test", "n": 500, "scheduler": "ddim"}, crossed)
    unguided = [r for r in main if (r["family"], r["budget"]) == ("none", 50)]
    small = [r for r in main if r["budget"] == 20]
    write("test_extended.yaml", ["Test experiments at 20 and 50 U-Net evaluations per image on all 1,000 test prompts. The run ids are those of",
                                 "test_main.yaml, so its 500 images per policy are reused and 500 are added."],
          {"split": "test", "n": 1000, "scheduler": "ddim"},
          small + main50 + ([late] if late["id"] != ib["id"] else []) + unguided + [r for r in crossed if r["family"] == "cfg_strong" and r["budget"] in (20, 50) and "scheduler" not in r])
    other = {"cfg": (5, 11, 14), "early": (5, 7.5), "interval": (5, 7.5, 11), "middle": (7.5,)}             # next to the chosen weight
    write("test_tradeoff.yaml", ["Guidance weights next to the chosen ones, at 50 U-Net evaluations per image: they trace the trade-off between the",
                                 "distance to real images (KID) and the preference and alignment scores. Not used for any choice."],
          {"split": "test", "n": 500, "scheduler": "ddim"},
          [run(f, 50, fixed_steps(setting[f], 50, "ddim"), {**setting[f], "gamma": g}) for f, weights in other.items() for g in weights
           if g != setting[f]["gamma"]])
    write("test_dpm.yaml", ["Robustness check: the policies at 20 U-Net evaluations per image with DPM-Solver++(2M) instead of DDIM."],
          {"split": "test", "n": 500}, [at(f, 20, scheduler="dpm") for f in families(20)])
    write("test_schedules.yaml", ["Increasing guidance weights (Muse, MDT, Wang et al.) with the same mean weight as the tuned constant CFG."],
          {"split": "test", "n": 500, "scheduler": "ddim"},
          [run(f, 50, 25, {"policy": f, "gamma": setting["cfg"]["gamma"]}) for f in ("linear", "cosine")])
    if tiny:
        rows = [at(f, 12) for f in tiny]                                  # and constant CFG with as many steps as the windows, for the decomposition
        rows += [run("cfg", 2 * N, N, setting["cfg_b12"]) for N in sorted({r["steps"] for r in rows if r["family"] != "cfg"})]
        if setting["cfg_b12"] != default:                                 # what most users of SD 1.5 run
            rows.append(run("default", 12, 6, default))
        write("test_small.yaml", ["A very small budget of 12 U-Net evaluations per image, where additional steps are worth most. DDIM and DPM-Solver++(2M)."],
              {"split": "test", "n": 500, "scheduler": "ddim"}, rows + [at(f, 12, scheduler="dpm") for f in tiny])
    usual = setting["cfg"]["gamma"]
    shares = [{"policy": "window", "pos": "early", "gamma": usual, "p": p} for p in (0.25, 0.5, 0.75)]
    write("test_saving.yaml", ["What a user saves by dropping guidance at the end and changing nothing else: 25 steps with the weight of constant CFG."],
          {"split": "test", "n": 500, "scheduler": "ddim"}, [run(f"first{100 * s['p']:.0f}", fixed_cost(s, 25, "ddim"), 25, s) for s in shares])
    write("test_diversity.yaml", ["Three more seeds per prompt for the diversity metric (LPIPS between the images of one prompt)."],
          {"split": "test", "n": 100, "samples": [1, 2, 3], "scheduler": "ddim"}, [r for r in main50 if r["family"] != "default"])

    timing = [run("none", 25, 25, {"policy": "none"}), at("cfg", 50), at("early", 38), at("early", 50), ib, *(at(f, 50) for f in ours)]
    write("timing.yaml", ["Policies to time on an idle GPU: python scripts/benchmark.py configs/timing.yaml"], {"split": "val"}, timing)

    demo = [at(f, b, prefix="demo") for b in (12, 20, 50) for f in (tiny if b == 12 else families(b))]
    demo.append(run("none", 25, 25, {"policy": "none"}, prefix="demo"))
    write("demo.yaml", ["Images of the static gallery (demo/make_gallery.py): the example prompts of demo/app.py."],
          {"split": "spare", "prompts": EXAMPLES, "scheduler": "ddim"}, demo)

    # The chosen settings, for the demo and for readers of the repository.
    table = {f: {"policy": setting[f], "cost_per_step": cost_per_step(sel[f]["chosen"])} for f in (*FIXED, "ib", *ours)}
    table |= {f: {"policy": setting[f], "cost_per_step": cost_per_step(sel[f]["chosen"])} for f in setting if f.endswith(("_b20", "_b12"))}
    for f in table:
        if setting[f].get("stop"):                                        # the share of guided steps depends on N: several measurements
            table[f] = {"policy": setting[f], "cost": measured_cost(setting[f], sel[f]["chosen"])}
    table["none"] = {"policy": {"policy": "none"}, "cost_per_step": 1.0}
    text = "# Settings chosen on the validation prompts (scripts/select_settings.py); cost_per_step = U-Net evaluations per step;\n"
    text += "# cost = U-Net evaluations per image for several numbers of steps, for the policies that stop by themselves.\n"
    text += "".join(f"{f}: {yaml.safe_dump(v, default_flow_style=True, sort_keys=False, width=10_000).strip()}\n" for f, v in table.items())
    (paths.CONFIGS / "selected.yaml").write_text(text, encoding="utf8", newline="\n")
    print(text)
