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
The blocks that start with `val_` tune parameters on the validation prompts only; `selected.yaml` records the chosen values.
