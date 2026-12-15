"""
sd.py: the parts of Stable Diffusion 1.5 that the sampler needs, without the diffusers pipeline around them.

Stable Diffusion 1.5 (Rombach et al., CVPR 2022) is a latent diffusion model with three networks:
    text encoder  CLIP ViT-L/14, prompt -> (77, 768) token embeddings
    U-Net         noise prediction eps_theta(x_t, t, y) on latents of shape (4, 64, 64), about 860 M parameters
    VAE decoder   latent (4, 64, 64) -> image (3, 512, 512)
Classifier-free guidance needs two U-Net evaluations per step: one with the prompt y and one with the empty prompt.
This module loads the networks and wraps the operations around the denoising loop (wtg/sampler.py): encoding the
prompts, drawing the initial noise from a seed, building the noise schedule, and decoding the final latent.

The weights are the fp16 files of the official mirror "stable-diffusion-v1-5/stable-diffusion-v1-5".
"""

import numpy as np
import torch

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LATENT = (4, 64, 64)                          # latent shape of a 512 x 512 image (the VAE downsamples by 8)
N_DIM = int(np.prod(LATENT))                  # n = 16,384 latent dimensions, the normaliser of the IB statistic


class SD15:
    """Stable Diffusion 1.5 on one device (fp16 on a GPU, fp32 on a CPU, where fp16 is slow or unsupported)."""

    def __init__(self, device=None, dtype=None, channels_last=True, compile_unet=False):
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", variant="fp16",
                                                          dtype=self.dtype)
        self.vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", variant="fp16", torch_dtype=self.dtype)
        self.unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", variant="fp16",
                                                         torch_dtype=self.dtype)
        for net in (self.text_encoder, self.vae, self.unet):
            net.eval().requires_grad_(False).to(self.device)              # inference only, nothing is trained
        if channels_last and self.device.type == "cuda":
            # NHWC memory layout: the convolutions of the U-Net and of the VAE run faster on recent NVIDIA GPUs.
            self.unet.to(memory_format=torch.channels_last)
            self.vae.to(memory_format=torch.channels_last)
        if compile_unet:
            self.unet.compile(dynamic=False)                              # one compiled graph per batch size
        self.empty = self.encode([""])                                    # (1, 77, 768): the unconditional input

    @torch.no_grad()
    def encode(self, prompts):
        """CLIP text embeddings (B, 77, 768) of a list of prompts, padded or truncated to 77 tokens."""
        ids = self.tokenizer(list(prompts), padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(self.device)
        return self.text_encoder(ids)[0]                                  # last hidden state (as in the SD pipeline)

    def noise(self, seeds):
        """Initial noise x_T ~ N(0, I), shape (B, 4, 64, 64), one independent CPU generator per image.

        An image therefore starts from the same noise for every policy, batch size and machine, which makes all the
        comparisons between policies paired.
        """
        return torch.stack([torch.randn(LATENT, generator=torch.Generator("cpu").manual_seed(int(s)))
                            for s in seeds]).to(self.device)              # float32

    def scheduler(self, name, steps):
        """A fresh diffusers noise scheduler with `steps` sampling steps (both use SD 1.5's noise schedule).

        "ddim"  DDIM, deterministic (eta = 0), Song et al., ICLR 2021: the main sampler
        "dpm"   DPM-Solver++(2M), Lu et al., 2022: second-order multistep solver, the robustness check
        """
        from diffusers import DDIMScheduler, DPMSolverMultistepScheduler
        cls = {"ddim": DDIMScheduler, "dpm": DPMSolverMultistepScheduler}[name]
        sched = cls.from_pretrained(MODEL_ID, subfolder="scheduler")      # beta schedule from the model repository
        sched.set_timesteps(steps, device=self.device)
        return sched

    @torch.no_grad()
    def decode(self, latents, batch=4):
        """Decode latents to uint8 images, shape (B, 512, 512, 3), on the CPU."""
        out = []
        for z in latents.split(batch):
            x = self.vae.decode(z.to(self.dtype) / self.vae.config.scaling_factor).sample      # about [-1, 1]
            x = (x.float() / 2 + 0.5).clamp(0, 1)                                              # [0, 1]
            out.append((x * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu())            # NCHW -> NHWC
        return torch.cat(out).numpy()
