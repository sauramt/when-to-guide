"""
wtg ("when to guide"): where in the denoising trajectory does classifier-free guidance earn its cost?

Modules
    paths      folders (datasets, outputs), overridable with environment variables
    data       COCO 2017 prompts, validation / test split, seeds
    sd         Stable Diffusion 1.5 components: text encoding, initial noise, decoding
    policies   guidance policies: constant, scheduled, windows, IB-CFG and its compute-saving variants
    sampler    the denoising loop, with a variable batch that only runs the U-Net passes a policy asks for
    metrics    CLIP score, PickScore, HPSv2.1, KID, FID, LPIPS diversity, paired bootstrap
"""
