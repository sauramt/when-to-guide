"""
check_correctness.py: our sampler must reproduce the reference implementation before any experiment is run.

The images of wtg/sampler.py with constant guidance are compared with those of diffusers' StableDiffusionPipeline from
the same initial noise, for both samplers.
1. The test: networks and latents in fp32 (with the reduced-precision TF32 mode of NVIDIA GPUs switched off), at most 2 of 255
   grey levels apart. Measured: 1 level for both samplers.
2. For information, fp16: 25 steps of sampling amplify rounding, so single pixels at edges can differ a lot. The differences are
   reported for latents in fp16 and for the setting of the experiments (fp16 networks, fp32 latents, batches of 4, channels-last
   inputs), next to the difference that the pipeline shows against itself when only the batch size changes.
   The first version of this script asked for 2 grey levels in fp16 as well. That limit was dropped after it failed, because the
   pipeline does not meet it against itself either.
3. A window that covers the whole trajectory, and the adaptive policy without rules, must give exactly the latents of
   constant guidance.
The script also reports the peak GPU memory of fp16 sampling and stores the per-step signals of four prompts.

Usage: python scripts/check_correctness.py        (writes $WTG_OUT/results/correctness.json)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import paths, policies                                  # noqa: E402
from wtg.sampler import sample                                   # noqa: E402
from wtg.sd import MODEL_ID, SD15                                # noqa: E402

# Four captions in the style of COCO (objects, an animal, food, people), so the check needs no dataset.
PROMPTS = ["A red double-decker bus driving down a city street.",
           "A cat sleeping on a laptop keyboard.",
           "A bowl of ramen with chopsticks on a wooden table.",
           "Two people riding horses on a beach at sunset."]
STEPS, GAMMA = 25, 7.5


def reference(sd, noise, name, batch):
    """Images of PROMPTS from the diffusers pipeline, built on the networks that are already loaded."""
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline(vae=sd.vae, text_encoder=sd.text_encoder, tokenizer=sd.tokenizer, unet=sd.unet,
                                   scheduler=sd.scheduler(name, STEPS), safety_checker=None, feature_extractor=None,
                                   requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    out = [pipe(prompt=PROMPTS[i:i + batch], latents=noise[i:i + batch].to(sd.dtype), num_inference_steps=STEPS,
                guidance_scale=GAMMA, output_type="np").images for i in range(0, len(PROMPTS), batch)]
    return (np.concatenate(out) * 255).round().astype(np.uint8)           # float in [0, 1] -> uint8


def ours(sd, noise, name, batch, latent_dtype, channels_last=True):
    """The same images from our loop with the constant-guidance policy."""
    emb = sd.encode(PROMPTS)
    out = [sd.decode(sample(sd, emb[i:i + batch], noise[i:i + batch], policies.constant(GAMMA), STEPS, name,
                            latent_dtype=latent_dtype, channels_last=channels_last)[0]) for i in range(0, len(PROMPTS), batch)]
    return np.concatenate(out)


def difference(a, b):
    """Maximum and mean absolute difference of two sets of uint8 images, in grey levels."""
    d = np.abs(a.astype(int) - b.astype(int))
    return {"max": int(d.max()), "mean": round(float(d.mean()), 4)}


if __name__ == "__main__":
    report = {"model": MODEL_ID, "prompts": PROMPTS, "steps": STEPS, "gamma": GAMMA}
    # 1a. fp32. By default cuDNN runs fp32 convolutions in TF32, whose mantissa is as short as that of fp16.
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    sd = SD15(dtype=torch.float32)
    noise = sd.noise([0] * len(PROMPTS))                                  # seed 0 for every prompt
    for name in ("ddim", "dpm"):
        report[f"strict_fp32_{name}"] = difference(ours(sd, noise, name, 1, torch.float32), reference(sd, noise, name, 1))
    del sd
    torch.cuda.empty_cache()
    torch.backends.cudnn.allow_tf32 = tf32
    # 1b. fp16, with fp16 latents and one image at a time.
    sd = SD15()
    for name in ("ddim", "dpm"):
        report[f"strict_fp16_{name}"] = difference(ours(sd, noise, name, 1, torch.float16, channels_last=False),
                                                     reference(sd, noise, name, 1))
    # 2. The setting of the experiments, and the pipeline against itself with another batch size.
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    for name in ("ddim", "dpm"):
        ref4 = reference(sd, noise, name, 4)
        report[f"experiments_{name}_ours_vs_pipeline"] = difference(ours(sd, noise, name, 4, torch.float32), ref4)
        report[f"reference_{name}_pipeline_batch1_vs_batch4"] = difference(reference(sd, noise, name, 1), ref4)
    # 3. Policies that must coincide with constant guidance, bit by bit.
    emb = sd.encode(PROMPTS)
    z1, i1 = sample(sd, emb, noise, policies.constant(GAMMA), STEPS)
    for label, policy in (("window_p1", policies.window(GAMMA, "early", 1.0)),
                          ("adaptive_no_rules", policies.AdaptivePolicy(GAMMA))):
        z2, i2 = sample(sd, emb, noise, policy, STEPS)
        report[f"{label}_vs_constant"] = {"latents_equal": bool(torch.equal(z1, z2)),
                                          "nfe_equal": bool((i1["nfe"] == i2["nfe"]).all())}
    if torch.cuda.is_available():
        report["peak_gpu_memory_gb_batch4"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    # Signals of the guided and of the unguided trajectory, to compare with a run in another precision or on a CPU.
    _, i0 = sample(sd, emb, noise, policies.constant(1.0, observe=True), STEPS)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths.RESULTS / "correctness_signals.npz", cfg=i1["signals"], cond=i0["signals"],
                        timesteps=i0["timesteps"])
    report["passed"] = bool(
        all(v["max"] <= 2 for k, v in report.items() if k.startswith("strict_fp32"))
        and all(v["latents_equal"] and v["nfe_equal"] for k, v in report.items() if k.endswith("_vs_constant")))
    json.dump(report, open(paths.RESULTS / "correctness.json", "w"), indent=2)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
