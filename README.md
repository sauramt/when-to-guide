# When to Guide: Cutting the Cost of Classifier-Free Guidance in Stable Diffusion

Final project, Generative AI for Image Synthesis (539100), NYCU, Fall 2026, Group 8.

Classifier-free guidance (CFG) runs the U-Net twice at every denoising step, with and without the prompt, so it doubles
the cost of every Stable Diffusion image. Recent work agrees that guidance is not needed at every step but disagrees on
**where** it is needed: only early, only in a middle interval, or only after a critical stage late in sampling. Each
claim was tested on different models and metrics, and the most recent method still pays for both passes at every step.
This project compares these choices on one model (Stable Diffusion 1.5) **at equal compute**, ports the NeurIPS 2026
method IB-CFG to it, and makes that method cheaper. Nothing is trained.

**Status (16 December, 16:30): all settings are chosen on the validation prompts, the test runs are on their way** (they end on 17 December). The numbers of the
report will come from 1,000 test prompts.

## Test results so far (500 test prompts, 50 U-Net evaluations per image)

| Policy | Steps | Weight | PickScore against constant CFG | KID (×10⁻³, lower is better) |
|---|---|---|---|---|
| constant CFG | 25 | 7.5 | reference (21.47) | 3.35 |
| early window, first 75 % | 28 | 11 | +0.01 [−0.03, +0.04] | 4.10 |
| shift stop (ours): stops for every image | 30 | 11 | −0.04 [−0.08, +0.01] | 4.88 |
| early window, first half | 33 | 11 | −0.07 [−0.11, −0.03] | 4.75 |
| IB-CFG, log β* = 10 (the threshold of the paper for SD3) | 25 | 14 | −0.16 [−0.21, −0.10] | 3.98 |
| IB-CFG, reduced cost (ours) | 30 | 14 | −0.18 [−0.24, −0.12] | 3.79 |
| published interval | 29 | 11 | −0.22 [−0.29, −0.16] | 3.04 |
| middle window | 33 | 14 | −0.32 [−0.38, −0.25] | 3.50 |
| IB-CFG, log β* = 7 | 25 | 14 | −0.39 [−0.46, −0.32] | 3.22 |
| late window | 33 | 14 | −0.71 [−0.78, −0.63] | 6.48 |

- No policy beats constant CFG at this budget. Guiding the first 75 % of the steps is level with it; the later guidance starts, the more is lost.
- IB-CFG, which decides for every image when guidance starts, is worse than constant CFG at both thresholds. Our cheaper version skips evaluations that it does not need, but the steps bought with them do not help.
- The decision of IB-CFG does not fit the image. We gave its switch-on steps (log β* = 7) to other prompts at random and the images were as good: difference +0.01 [−0.07, +0.09]. How much is lost depends on how late guidance starts
  (right plot below), not on which image gets which step.
- IB-CFG does bring the images closer to real photos than constant CFG with the same weight 14 (KID 3.98 against 5.63), which agrees with the FID gains of its paper. Constant CFG with the usual weight 7.5 reaches 3.35 and has the better PickScore.
- A stop that is decided for every image (shift stop) is no better than a fixed window of the same cost.
- The *guidance shift* (explained below) predicts the test scores of the seven fixed schedules with an error of 0.09 PickScore; with the mean weight the error is 0.24, as large as the spread of the scores.

![IB-CFG: its statistic, the step at which it switches guidance on, and the loss by switch-on step](docs/figures/signals.png)

**With 20 evaluations per image the picture changes,** because every additional step is worth more: the early window with 13 steps is level with constant CFG with 10 steps
in PickScore (+0.04 [−0.01, +0.08]), but worse in CLIP score (−0.33) and KID (+1.34). The middle and the late window lose at this budget as well (−0.25 and −0.54).
In HPSv2.1 the early window is better (+0.54 [+0.38, +0.71]), but **this gain probably comes from its larger guidance weight** (11 instead of 7.5), not from the window: on the
validation prompts constant CFG with weight 11 has an even higher HPSv2.1 (by 0.28) and the same PickScore. The test runs with equal weights are on their way, and so is a blind test with people.

## Results on the validation prompts

They serve to choose the settings (100 to 200 prompts). All policies at the same cost of 50 U-Net evaluations per image, each with its chosen guidance weight; PickScore predicts human
preference, differences are paired, with 95 % confidence intervals.

| Policy | Steps | Weight | PickScore against constant CFG |
|---|---|---|---|
| constant CFG | 25 | 7.5 | reference (21.76) |
| early window (first half) | 33 | 11 | −0.08 [−0.19, +0.02] |
| published interval | 29 | 11 | −0.22 [−0.35, −0.11] |
| middle window | 33 | 14 | −0.32 [−0.46, −0.19] |
| IB-CFG, log β* = 7 | 25 | 14 | −0.51 [−0.69, −0.34] |
| late window | 33 | 14 | −0.84 [−1.00, −0.68] |

The chosen weight has the highest PickScore among those whose CLIP score is at most 0.5 below constant CFG. No weight of IB-CFG passes this limit, so
the one with the highest CLIP score is shown; with weight 11 its difference is −0.47 [−0.65, −0.30].

With the weights fixed, 200 prompts for the length of the window and the threshold of IB-CFG: guiding the first 75 % of the steps −0.01 [−0.06, +0.05], our stop rule
for every image −0.03 [−0.09, +0.03], IB-CFG at its best threshold (log β* = 10, which starts at the first step for most images) −0.15 [−0.25, −0.06].

1. **The beginning matters most.** Guiding only the first half of the steps comes close to guiding all of them; guiding only the last half loses the prompt.

   ![PickScore and CLIP score of every policy for four guidance weights](docs/figures/gamma.png)

2. **One measured quantity explains most of the order.** The *guidance shift* S adds up how far guidance moves the image at every step. Against the mean guidance
   weight the policies lie on different curves; against S the fixed schedules with weights up to 14 fall close to one (rank correlation with PickScore 0.95 on
   the 17 runs of the fit). IB-CFG lies below it, because it guides some images from the first step and others never. **Limit:** with weight 20 the middle and
   late windows score 0.27 and 0.51 below the curve, so a strong push late does not replace guidance at the beginning. Over all 32 runs
   the rank correlation is 0.78 (0.42 for the mean weight).

   ![Scores against the mean weight and against the guidance shift](docs/figures/shift.png)

3. **The switch-on rule of IB-CFG is noisy on this model.** Its statistic is dominated by a term without guidance information, and with the same prompt and
   another initial noise guidance starts at another step (the prompt explains about 40 % of the variance of the switch-on step). See the first two plots of the figure above.

## Report

`report/` holds the LaTeX source in the style of the NeurIPS conference (single column, at most 8 pages) and the current `draft.pdf`; red text marks what is still
open. To edit it, change `GenAI_Final_WhenToGuide_Group8.tex`. The numbers, tables and plots in it are written by `scripts/make_tables.py` and `make_figures.py`.
`bash report/build.sh pdf` compiles it, or upload the folder to Overleaf. The names and student numbers of the authors are in `report/authors.tex`, which is not in
this public repository.

## Policies

`gamma` is the guidance weight of the guided prediction `eps(0) + gamma (eps(y) - eps(0))`. A step with `gamma = 1` needs
one U-Net evaluation, any other step needs two. The cost of an image is the number of U-Net evaluations it used.

| Id | Policy | Where guidance is on | Cost with N steps |
|---|---|---|---|
| P0 | no guidance | nowhere | N |
| P1 | constant CFG | every step | 2N |
| P2, P3 | linear / cosine increasing weight, same mean weight as P1 | every step but the first | 2N − 1 |
| W | fixed window covering a fraction p of the steps (early = Step AG) | early, middle or late block | N(1 + p) |
| interval | the interval published for SDXL (Kynkäänniemi et al.), which has the noise schedule of SD 1.5 | noise level 0.28 < σ ≤ 5.42, i.e. 72 < t ≤ 812 | about 1.75N |
| P5 | IB-CFG (Gao et al., NeurIPS 2026) | from the first step where `D = (‖eps(y)‖² − ‖eps(0)‖²) / n` crosses `exp(−log β*)` | 2N |
| P6 | IB-probe (ours): the unconditional pass is run only every k-th step before the switch-on | as P5, with a delay below k steps | measured |
| P7 | IB-window (ours): P6 plus a stop rule | from the switch-on to the stop | measured |
| stop | shift stop (ours): no waiting, guidance ends when its direct shift of the image, `abs(σ' − σ) ‖eps(y) − eps(0)‖`, has become small | from the first step to the stop | N + guided steps |
| control | IB-CFG with the switch-on steps shuffled between prompts | same steps and cost as P5, other images | 2N |
| P8 | IB-calibrated (ours): fixed window set by the typical IB switch-on and stop on validation prompts | fixed timestep window | N + guided steps |

All policies share the sampler, the prompts and the initial noise of every image, so comparisons are paired. Policies are
compared at equal budgets of 12, 20, 38 and 50 U-Net evaluations per image by changing the number of steps N, and each family
uses the guidance weight that is best for it on separate validation prompts. [`configs/README.md`](configs/README.md) lists every block of experiments.

## Install

```bash
git clone https://github.com/sauramt/when-to-guide.git && cd when-to-guide
python -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python scripts/download_assets.py        # COCO 2017 val + model weights, about 11 GB
```

An NVIDIA GPU with about 4 GB of free memory is enough for sampling (fp16, batches of 4) and 8 GB for the metrics.
`WTG_DATA` and `WTG_OUT` move the datasets and the outputs to other folders (`wtg/paths.py`).

## Run

```bash
python -m pytest -q tests                              # policies and sampler, CPU only, no download
python scripts/check_correctness.py                    # our sampler against the diffusers pipeline
bash scripts/run_blocks.sh configs/signals.yaml        # generate + score one block of experiments
python scripts/replay.py                               # switch-on and switch-off steps from the logged signals
python scripts/select_settings.py                      # guidance weight and settings of every policy (validation prompts)
python scripts/make_test_blocks.py                     # write the test blocks from the selected settings
bash scripts/run_blocks.sh configs/test_*.yaml
python scripts/make_tables.py && python scripts/make_figures.py
```

An interrupted block continues where it stopped when the same command is run again. The blocks and their format are
described in [`configs/README.md`](configs/README.md).

## Demo

```bash
python demo/app.py                  # web page on http://localhost:7860, needs the GPU
python demo/app.py --selftest       # generate one image per mode without opening the page
python demo/app.py --fake           # try the interface without Stable Diffusion
```

The page generates the same prompt from the same initial noise with several policies side by side, either with the same number
of steps or with the same number of U-Net evaluations. Below every image it shows which steps were guided and what the image
cost. `python demo/make_gallery.py` writes a static page with prepared examples (`demo/gallery.html`) that opens without Python.

`python demo/make_blind_test.py` writes `demo/blind_test.html`, a page for a blind comparison by people: random prompts, two
images from the same noise, random sides. It ends with a short code that contains the votes; `python scripts/blind_votes.py votes.txt`
reads the codes, counts the votes and checks how often PickScore agrees with them.

## Layout

```
wtg/        policies.py (what to guide), sampler.py (denoising loop with a variable batch and cost counting),
            sd.py (Stable Diffusion 1.5), data.py (COCO prompts, splits, seeds), metrics.py, paths.py
configs/    experiment blocks and the prompt split
scripts/    download_assets.py, check_correctness.py        setup and test against the diffusers pipeline
            generate.py, evaluate.py, run_blocks.sh         images and scores of a block
            replay.py, select_settings.py, make_test_blocks.py   analysis and choice of the settings on validation prompts
            guidance_shift.py, adaptivity.py                what explains the scores; whether IB-CFG adapts to the prompt
            make_tables.py, make_figures.py, benchmark.py   tables, figures and timings
            export_images.py, compare_images.py             example images; distance to the image of constant CFG
demo/       app.py (interactive page), make_gallery.py (static page), make_blind_test.py (votes of people)
report/     LaTeX source of the report in the NeurIPS style, draft.pdf, build.sh
tests/      unit tests with a dummy U-Net
```

## Data and metrics

Prompts are COCO 2017 validation captions (one per image, CC BY 4.0): 200 for tuning and 1,000 for the reported numbers.
Metrics: CLIP score (ViT-L/14), PickScore v1, HPSv2.1, KID and FID against the 5,000 real validation images, LPIPS
diversity, U-Net evaluations and seconds per image. Differences between policies are reported with paired bootstrap
confidence intervals.

## References

- J. Ho and T. Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598), NeurIPS 2021 Workshop on Deep Generative Models.
- J. Gao et al., [Opening the Black Box of Classifier-Free Guidance via Information Bottleneck](https://arxiv.org/abs/2610.13369) (IB-CFG), NeurIPS 2026.
- T. Kynkäänniemi et al., [Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models](https://arxiv.org/abs/2404.07724), NeurIPS 2024.
- A. Castillo et al., [Adaptive Guidance: Training-free Acceleration of Conditional Diffusion Models](https://arxiv.org/abs/2312.12487), AAAI 2025.
- H. Zhang et al., [How Much To Guide: Revisiting Adaptive Guidance in Classifier-Free Guidance Text-to-Vision Diffusion Models](https://arxiv.org/abs/2506.08351) (Step AG), arXiv 2025.
- X. Wang et al., [Analysis of Classifier-Free Guidance Weight Schedulers](https://arxiv.org/abs/2404.13040), TMLR 2024.
- R. Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), CVPR 2022.
