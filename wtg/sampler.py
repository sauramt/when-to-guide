"""
sampler.py: the denoising loop, which runs only the U-Net passes that the guidance policy asks for.

At every step the U-Net is called once on a batch that contains
    all B conditional inputs (x_t, y)  +  the unconditional inputs (x_t, "") of the images that need them, 0 to B rows,
so that images of the same batch can follow different guidance decisions, and the cost is counted per image:
    C = number of U-Net rows evaluated for the image = N + number of steps with the unconditional branch.

The update from x_t to x_{t'} is done by the diffusers scheduler (DDIM, eta = 0, or DPM-Solver++(2M)); the guided noise
prediction and the latents are kept in float32, while the U-Net itself runs in fp16 on a GPU.
"""

import numpy as np
import torch

from .policies import SIGNALS                        # order of the last axis of the logged signal array


def measure(eps_y, eps_0):
    """Per-image signals from the two predictions, each of shape (M, 4, 64, 64), float32. Returns (M, 5).

    D      = (|eps_y|^2 - |eps_0|^2) / n, computed as <eps_y - eps_0, eps_y + eps_0> / n to avoid cancellation
    cos    = cosine similarity of the two predictions
    G      = |eps_y - eps_0|^2 / n
    norm_y = |eps_y|^2 / n,  norm_0 = |eps_0|^2 / n
    """
    a, b = eps_y.flatten(1), eps_0.flatten(1)                            # (M, n)
    d = a - b
    ny, n0 = a.pow(2).mean(1), b.pow(2).mean(1)
    cos = (a * b).mean(1) / (ny * n0).sqrt()
    return torch.stack([(d * (a + b)).mean(1), cos, d.pow(2).mean(1), ny, n0], dim=1)


@torch.no_grad()
def sample(sd, emb, noise, policy, steps, scheduler="ddim", log=True, latent_dtype=torch.float32, items=None,
           on_step=None, channels_last=True):
    """Denoise a batch of images with one guidance policy.

    sd         SD15 object (wtg/sd.py)
    emb        (B, 77, 768) text embeddings of the prompts
    noise      (B, 4, 64, 64) initial noise x_T
    policy     a policy of wtg/policies.py (its state is reset here)
    steps      number of sampling steps N
    scheduler  "ddim" or "dpm"
    items      (B,) prompt numbers j, needed only by policies with a setting per prompt
    log        also record the signals of fixed schedules (adaptive policies always measure them)
    on_step    optional function (i, x_t, guided prediction, info) called at every step before the update; the demo
               uses it to draw previews while the images are being generated
    channels_last  memory format of the U-Net input on a GPU; the diffusers pipeline uses the default format (False),
               which selects other convolution kernels and therefore rounds differently in fp16
    Returns (latents, info): the final latents x_0 and a dictionary with
        nfe      (B,)        U-Net evaluations per image
        weights  (B, N)      guidance weight used at every step
        signals  (B, N, 5)   the signals of `measure`; NaN where the unconditional branch was not evaluated, except
                             norm_y, which is known at every step
    """
    B = len(noise)
    sched = sd.scheduler(scheduler, steps)
    timesteps = sched.timesteps.cpu().numpy()                             # e.g. 961, 921, ..., 1 for DDIM with N = 25
    policy.start(B, timesteps, items)
    x = noise.to(sd.device, latent_dtype) * sched.init_noise_sigma        # init_noise_sigma = 1 for both samplers
    nfe = np.zeros(B, int)
    weights = np.ones((B, steps))
    signals = np.full((B, steps, len(SIGNALS)), np.nan, dtype=np.float32)
    channels_last = channels_last and sd.device.type == "cuda"
    info = {"nfe": nfe, "weights": weights, "signals": signals, "timesteps": timesteps}       # filled in place below
    for i, t in enumerate(sched.timesteps):
        rows = np.flatnonzero(policy.needs_uncond(i))                     # images that need the second branch
        M = len(rows)
        # U-Net batch: B conditional rows, then M unconditional rows.
        x_in = x if M == 0 else torch.cat([x, x if M == B else x[rows]])
        e_in = emb if M == 0 else torch.cat([emb, sd.empty.expand(M, -1, -1)])
        x_in = sched.scale_model_input(x_in, t).to(sd.dtype)              # identity for both samplers
        if channels_last:
            x_in = x_in.contiguous(memory_format=torch.channels_last)
        eps = sd.unet(x_in, t, encoder_hidden_states=e_in, return_dict=False)[0].to(latent_dtype)
        eps_y, eps_0 = eps[:B], eps[B:]
        nfe += 1
        nfe[rows] += 1
        guided = eps_y                                                   # gamma = 1: the conditional prediction
        if M > 0:
            ey = eps_y if M == B else eps_y[rows]
            sig = None
            if log or policy.adaptive:
                s = measure(ey.float(), eps_0.float()).cpu().numpy()      # the decision is taken on the CPU
                signals[rows, i] = s
                sig = {k: s[:, j] for j, k in enumerate(SIGNALS)}
            w = policy.weights(i, rows, sig)
            weights[rows, i] = w
            w = torch.as_tensor(w, device=sd.device, dtype=latent_dtype).view(-1, 1, 1, 1)
            mix = eps_0 + w * (ey - eps_0)                                # classifier-free guidance
            if M == B:
                guided = mix
            else:
                guided = eps_y.clone()
                guided[rows] = mix
        if log and M < B:                                                # norm of the conditional branch, always known
            rest = np.setdiff1d(np.arange(B), rows)
            signals[rest, i, 3] = eps_y[rest].float().flatten(1).pow(2).mean(1).cpu().numpy()
        if on_step is not None:
            on_step(i, x, guided, info)
        x = sched.step(guided, t, x, return_dict=False)[0].to(latent_dtype)       # x_t -> x_{t'}
    return x, info
