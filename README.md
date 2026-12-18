# When to Guide: Cutting the Cost of Classifier-Free Guidance in Stable Diffusion

Final project, Generative AI for Image Synthesis (539100), NYCU, Fall 2026, Group 8.

Classifier-free guidance (CFG) runs the U-Net twice at every denoising step, with and without the prompt, so it doubles
the cost of every Stable Diffusion image. Recent work agrees that guidance is not needed at every step but disagrees on
**where** it is needed: only early, only in a middle interval, or only after a critical stage late in sampling. Each
claim was tested on different models and metrics, and the most recent method still pays for both passes at every step.
This project compares these choices on one model (Stable Diffusion 1.5) **at equal compute**, ports the NeurIPS 2026
method IB-CFG to it, and makes that method cheaper. Nothing is trained.

<!-- results -->
## Results (1,000 test prompts, 50 U-Net evaluations per image)

| Policy | Steps | Weight | PickScore against constant CFG | HPSv2.1 | KID (×10⁻³, lower is better) |
|---|---|---|---|---|---|
| constant CFG | 25 | 7.5 | reference (21.49) | 25.69 | 3.44 |
| early window, first 75 % | 28 | 11 | −0.00 [−0.03, +0.02] | 26.03 | 4.46 |
| shift stop (ours): a stop for every image | 30 | 11 | −0.04 [−0.07, −0.01] | 25.86 | 4.84 |
| early window, first half | 33 | 11 | −0.08 [−0.11, −0.05] | 25.71 | 4.92 |
| IB-CFG, log β* = 10 (the threshold of the paper for SD3) | 25 | 14 | −0.16 [−0.20, −0.12] | 25.73 | 3.83 |
| IB-CFG, reduced cost (ours) | 30 | 14 | −0.18 [−0.23, −0.14] | 25.56 | 3.72 |
| published interval | 29 | 11 | −0.23 [−0.28, −0.19] | 25.19 | 2.90 |
| middle window | 33 | 14 | −0.30 [−0.35, −0.26] | 25.16 | 3.09 |
| IB-CFG, log β* = 7 | 25 | 14 | −0.39 [−0.44, −0.34] | 24.72 | 2.81 |
| late window | 33 | 14 | −0.71 [−0.76, −0.66] | 23.71 | 5.56 |
| no guidance | 50 | 1 | −1.86 [−1.93, −1.80] | 19.12 | 17.77 |

PickScore predicts which of two images people prefer; the differences are paired, with 95 % confidence intervals. Every policy has the guidance weight that was best for it on separate validation prompts.

- **With 50 evaluations per image no policy beats constant CFG**. Guiding the first 75 % of the steps comes closest; the later guidance starts, the more is lost.
- **Faster with the same 25 steps:** guiding only the first 75, 50 or 25 % of them saves 12, 24 and 38 % of the evaluations and changes PickScore by −0.04 [−0.05, −0.03], −0.16 [−0.18, −0.13] and −0.68 [−0.73, −0.62].
- **20 evaluations:** +0.03 [−0.00, +0.06] for the first half and +0.04 [+0.01, +0.07] for 75 % against constant CFG with weight 7.5; +0.00 [−0.03, +0.04] and +0.01 [−0.01, +0.04] against constant CFG with the same weight 11. The shift stop (ours) is ahead also at the same weight (+0.03 [+0.01, +0.06]), but spends 20.7 evaluations instead of 20.
- **Very few evaluations:** with 12 per image (6 steps of constant CFG) the early windows win, because additional steps are then worth more than guidance at the end: +0.13 [+0.07, +0.19] for the first half, +0.15 [+0.10, +0.20] for 75 %.
- **IB-CFG** decides for every image when guidance starts. It is worse than constant CFG at both thresholds, and its decision does not fit the image: with its switch-on steps given to other prompts at random the images are as good (+0.01 [−0.07, +0.09]). Our cheaper version skips evaluations that it does not need, but the steps bought with them do not help.
- With the same weight 14, IB-CFG is closer to real photos than constant CFG (KID 3.98 against 5.63), as its paper reports for FID. Constant CFG with the usual weight 7.5 reaches 3.35 and has the better PickScore.
- **One measured quantity explains the order.** The *guidance shift* S adds up how far guidance moves the image at every step. Fitted on the validation prompts, the curve "PickScore against S" predicts the 16 fixed schedules of the test stage with an error of 0.10; with the mean guidance weight the error is 0.23. It fails for extreme weights late in the trajectory and for IB-CFG.
- **DPM-Solver++** instead of DDIM (20 evaluations): −0.11 for the early window, −0.37 for the interval, −0.34 for the middle and −0.56 for the late window: with this sampler nothing beats constant CFG with weight 7.5 at 20 evaluations; at 12 the window of 75 % wins again (+0.11 [+0.06, +0.16]).

Some test runs are still on their way; their lines appear here when they are finished.

![Difference to constant CFG for every budget](docs/figures/budgets.png)

![Scores against the mean weight and against the guidance shift; shift per step](docs/figures/shift.png)

![IB-CFG: its statistic, the step at which it switches guidance on, and the loss by switch-on step](docs/figures/signals.png)

<!-- /results -->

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
Sentences between `%[KEY` and `%]KEY` depend on results that are still arriving and are rewritten until 21 December; a sentence that you edit is kept.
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
