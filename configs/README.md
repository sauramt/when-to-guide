# Experiment configurations

One YAML file per block of experiments; `scripts/generate.py configs/<block>.yaml` runs it.

```yaml
defaults: {split: val, n: 200, scheduler: ddim}      # merged into every run
runs:
  - id: val_N25_early_g11                            # name of the output folders
    steps: 25                                        # sampling steps N
    policy: {policy: window, gamma: 11, pos: early, p: 0.5}
```

| Key | Meaning |
|---|---|
| `split`, `n`, `start` | prompts `start` to `start + n - 1` of `val` (200 prompts, tuning) or `test` (1,000 prompts, reported numbers) |
| `prompts` | explicit list of prompt numbers j, instead of `n` and `start` |
| `steps`, `scheduler` | number of sampling steps N; `ddim` (default) or `dpm` (DPM-Solver++(2M)) |
| `samples` | sample indices per prompt, default `[0]`; `[0, 1, 2, 3]` for the diversity metric |
| `batch` | images per batch; only matters for `pooled` policies |
| `policy` | one of the policies below |

| `policy` | Parameters | Unit cost (U-Net evaluations per image) |
|---|---|---|
| `none` | – (`observe: true` also evaluates the unconditional branch, only to log the signals) | N |
| `cfg` | `gamma` | 2N |
| `linear`, `cosine` | `gamma` = mean weight | 2N − 1 |
| `window` | `gamma`, `pos` (`early`, `middle`, `late`), `p` = guided fraction of the steps | N(1 + p) |
| `timestep_window` | `gamma`, `t_on`, `t_off`: guided where `t_off < t <= t_on` | N + guided steps |
| `ib` | `gamma`, `log_beta` (onset threshold, `null` = on from the start), `k` (probe every k-th step), `stop` (`[time, t]`, `[shift, r]`, `[shiftabs, c]`, `[norm, r]` or `[cos, c]`, see `wtg/policies.py`), `pooled`, `patience`, `stat` (`D` as published, or `G`) | measured per image |
| `given_onset` | `gamma`, `source` (a finished `ib` run), `shuffle` (give every prompt the switch-on step of another one) | N + guided steps |

`prompts.json` holds the prompts (COCO 2017 validation captions, CC BY 4.0) with their split; it is built by `python -m wtg.data`.
## The blocks

The blocks that start with `val_` and `signals.yaml` use the 200 validation prompts only. Their results choose the settings (`selection.yaml` holds the rule, `selected.yaml` the
chosen values), from which `scripts/make_test_blocks.py` writes the test blocks. In total about 10,400 images on validation prompts and 46,700 on test prompts; a run that belongs to two blocks is generated once.

| Block | Prompts × runs | Purpose |
|---|---|---|
| `signals`, `signals_seeds` | 200 × 2, 100 × 3 seeds | both predictions logged at every step: switch-on step of IB-CFG for any threshold, guidance shift |
| `val_gamma`, `val_gamma_edge`, `val_interval_gamma`, `val_ib_gamma` | 100 × 25 | guidance weight of every policy at 50 evaluations |
| `val_early`, `val_ib_beta`, `val_ib_cheap` | 200 × 17 | length of the early window, threshold of IB-CFG, probing and stop rule |
| `val_low_budget`, `val_small_budget` | 200 × 17 | constant CFG and the early window at 20 and 12 evaluations |
| `val_cost` | 64 × 10 | mean cost of the adaptive policies, so that they get the right number of steps |
| `test_main` | 500 × 29 | every policy at 50, 38 and 20 evaluations, images without guidance, IB-CFG with shuffled decisions |
| `test_extended` | 1,000 × 20 | the policies of the main table and of the small budget with all test prompts |
| `test_small` | 500 × 9 | 12 evaluations, two samplers |
| `test_weights`, `test_steps` | 500 × 11 | early window against constant CFG with the same weight; effect of more steps alone |
| `test_saving` | 500 × 3 | 25 steps, guidance only in the first 75, 50 and 25 % |
| `test_dpm` | 500 × 8 | DPM-Solver++(2M) instead of DDIM |
| `test_tradeoff`, `test_schedules`, `test_diversity` | 500 × 10, 100 × 3 seeds × 9 | weights against realism, linear and cosine schedules, diversity |
| `demo`, `timing` | 10 × 20, – | prepared examples of the demo, seconds per image |
