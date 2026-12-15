"""
metrics.py: how good are the generated images? All models are used as published, nothing is trained here.

Per image (higher is better)
    clip   CLIP score, 100 * cos(image, prompt) with CLIP ViT-L/14 (Radford et al., 2021; Hessel et al., 2021):
           prompt alignment
    pick   PickScore v1 (Kirstain et al., "Pick-a-Pic", NeurIPS 2023): CLIP ViT-H/14 fine-tuned on human choices
           between two images for a prompt
    hps    HPSv2.1 (Wu et al., 2023), times 100: another human-preference model, the one used by the IB-CFG paper
Per set of images (lower is better), against the 5,000 real images of COCO 2017 val
    KID    squared MMD between Inception features with the cubic polynomial kernel (Binkowski et al., ICLR 2018). The
           estimator is unbiased, so it can be used with 500 or 1,000 images. Reported times 1000.
    FID    Frechet distance between Gaussian fits of the same features (Heusel et al., 2017). Biased upwards for
           small sets: comparable only between sets of the same size in this project, never with other papers.
Diversity (higher is more diverse)
    mean LPIPS distance (Zhang et al., CVPR 2018, AlexNet) between the images of one prompt with different seeds

Statistics: every policy uses the same prompts and the same initial noise, so differences between policies are paired
by image; `paired_ci` gives the bootstrap confidence interval of a mean paired difference.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLIP_ID = "openai/clip-vit-large-patch14"
PICK_ID = "yuvalkirstain/PickScore_v1"
PICK_PROCESSOR_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
HPS_ID, HPS_FILE = "xswu/HPSv2", "HPS_v2.1_compressed.pt"
# Mean and standard deviation of the CLIP image normalisation, the same for the three CLIP-based models.
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)


# ----------------------------------------------------------------------------------------------
# Image preprocessing (runs in the worker processes of a DataLoader)
# ----------------------------------------------------------------------------------------------
def to_square(im, size=512):
    """Centre-crop to a square and resize (real COCO photos; generated images are 512 x 512 already)."""
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


class ImageFiles(torch.utils.data.Dataset):
    """Image files -> (index, CLIP input (3, 224, 224), Inception input uint8 (3, 299, 299)).

    Both inputs use PIL's antialiased bicubic resize: it is what the CLIP processors do, and for Inception it avoids
    the aliasing that makes FID implementations disagree (Parmar et al., CVPR 2022).
    """

    def __init__(self, files, square=False):
        self.files, self.square = list(files), square

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):
        im = Image.open(self.files[k]).convert("RGB")
        if self.square:
            im = to_square(im)
        a = torch.from_numpy(np.array(im.resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255
        b = torch.from_numpy(np.array(im.resize((299, 299), Image.BICUBIC))).permute(2, 0, 1)
        return k, (a - MEAN) / STD, b


# ----------------------------------------------------------------------------------------------
# Scorers: callables (clip_input, inception_input, prompts) -> array with one row per image
# ----------------------------------------------------------------------------------------------
class ClipScore:
    """100 * cos(image, text) with a Hugging Face CLIP model; also PickScore, which is a fine-tuned CLIP."""

    def __init__(self, device, model_id=CLIP_ID, processor_id=None, learned_scale=False):
        from transformers import AutoTokenizer, CLIPModel
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(model_id, dtype=self.dtype).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(processor_id or model_id)
        # PickScore multiplies the cosine by its learned temperature (close to 100) instead of by 100.
        self.scale = self.model.logit_scale.exp().item() if learned_scale else 100.0

    def __call__(self, x, _, prompts):
        ids = self.tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        text = F.normalize(self.model.get_text_features(input_ids=ids.input_ids, attention_mask=ids.attention_mask).float(), dim=-1)
        image = F.normalize(self.model.get_image_features(pixel_values=x.to(self.device, self.dtype)).float(), dim=-1)
        return (self.scale * (image * text).sum(-1)).cpu().numpy()


def pick_score(device):
    return ClipScore(device, PICK_ID, PICK_PROCESSOR_ID, learned_scale=True)


class HPSv2:
    """HPSv2.1: 100 * cos(image, text) with the fine-tuned CLIP ViT-H/14 released by its authors.

    The checkpoint is loaded into open_clip's ViT-H-14, the architecture it was trained with, so the authors' package
    (which pins old library versions) is not needed.
    """

    def __init__(self, device):
        import open_clip
        from huggingface_hub import hf_hub_download
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = open_clip.create_model("ViT-H-14", pretrained=None,
                                            precision="fp16" if self.dtype == torch.float16 else "fp32")
        state = torch.load(hf_hub_download(HPS_ID, HPS_FILE), map_location="cpu", weights_only=False)["state_dict"]
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-H-14")

    def __call__(self, x, _, prompts):
        image = self.model.encode_image(x.to(self.device, self.dtype), normalize=True).float()
        text = self.model.encode_text(self.tokenizer(prompts).to(self.device), normalize=True).float()
        return (100 * (image * text).sum(-1)).cpu().numpy()


class Inception:
    """2048-dimensional pool features of the Inception-v3 network of the original FID code (torch-fidelity port)."""

    def __init__(self, device):
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        self.device = device
        self.net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(device).eval()

    def __call__(self, _, u8, prompts):
        return self.net(u8.to(self.device))[0].float().cpu().numpy()          # (B, 2048)


SCORERS = {"clip": ClipScore, "pick": pick_score, "hps": HPSv2, "inception": Inception}


@torch.no_grad()
def score_files(scorers, files, prompts, device, square=False, batch=32, workers=8):
    """Run the given scorers {name: callable} over image files. Returns {name: array}, rows in the order of files."""
    loader = torch.utils.data.DataLoader(ImageFiles(files, square), batch_size=batch, num_workers=workers)
    out = {name: [] for name in scorers}
    for k, x, u8 in loader:                                                   # the loader keeps the order
        text = [prompts[i] for i in k.tolist()]
        for name, scorer in scorers.items():
            out[name].append(scorer(x, u8, text))
    return {name: np.concatenate(v) for name, v in out.items()}


# ----------------------------------------------------------------------------------------------
# Distances between sets of images
# ----------------------------------------------------------------------------------------------
def _kernel(x, y):
    """Cubic polynomial kernel of KID, k(a, b) = (a.b / d + 1)^3 with d = 2048."""
    return (x @ y.T / x.shape[1] + 1) ** 3


class KID:
    """Unbiased MMD^2 between generated features and a fixed set of real features, times 1000.

    For generated x_1..x_n and real r_1..r_m:
        MMD^2 = mean_{i != j} k(x_i, x_j) + mean_{i != j} k(r_i, r_j) - 2 mean_{i, j} k(x_i, r_j)
    `influence` returns the first-order (Hajek) contribution of every generated image,
        h_i = 2 * (mean_{j != i} k(x_i, x_j) - mean_j k(x_i, r_j)),
    whose mean differs from MMD^2 only by terms that do not depend on the policy through single images. The standard
    error of a KID difference between two policies is the standard error of the paired differences of h_i.
    """

    def __init__(self, real, device="cpu"):
        self.device = device
        self.real = torch.as_tensor(real, dtype=torch.float64, device=device)
        m, total = len(self.real), 0.0
        for block in self.real.split(1000):                                   # k(r_i, r_j) in blocks to save memory
            total += _kernel(block, self.real).sum().item()
        diagonal = ((self.real.pow(2).sum(1) / self.real.shape[1] + 1) ** 3).sum().item()
        self.rr = (total - diagonal) / (m * (m - 1))

    def __call__(self, fake):
        return self.terms(fake)[0]

    def influence(self, fake):
        return self.terms(fake)[1]

    def terms(self, fake):
        """Both at once: the KID value and the contribution h_i of every generated image."""
        x = torch.as_tensor(fake, dtype=torch.float64, device=self.device)
        n = len(x)
        kxx = _kernel(x, x)
        row = (kxx.sum(1) - kxx.diagonal()) / (n - 1)                         # mean_{j != i} k(x_i, x_j)
        cross = _kernel(x, self.real).mean(1)                                 # mean_j k(x_i, r_j)
        value = row.mean() + self.rr - 2 * cross.mean()
        return 1e3 * value.item(), (2e3 * (row - cross)).cpu().numpy()


def fid(fake, real_mean, real_cov):
    """Frechet distance |m1 - m2|^2 + tr(C1 + C2 - 2 (C1 C2)^(1/2)) between Gaussian fits of two feature sets."""
    from scipy import linalg
    x = np.asarray(fake, dtype=np.float64)
    m, c = x.mean(0), np.cov(x, rowvar=False)
    # tr (C1 C2)^(1/2) = sum of the square roots of the eigenvalues of C1 C2, which are real and non-negative.
    ev = linalg.eigvals(c @ real_cov).real
    return float(((m - real_mean) ** 2).sum() + np.trace(c) + np.trace(real_cov) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


# ----------------------------------------------------------------------------------------------
# Paired statistics
# ----------------------------------------------------------------------------------------------
def paired_ci(a, b, level=0.95, n_boot=10_000, seed=0):
    """Mean of a - b over images and its percentile-bootstrap confidence interval (images resampled in pairs)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)


@torch.no_grad()
def lpips_diversity(groups, device, size=256):
    """Mean LPIPS (AlexNet) over the pairs of images of each group (same prompt, different seeds), one value per group."""
    import lpips
    net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    values = []
    for files in groups:
        x = torch.stack([torch.from_numpy(np.array(Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC)))
                         for f in files]).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1           # LPIPS wants [-1, 1]
        i, j = torch.triu_indices(len(x), len(x), 1)                          # all pairs i < j
        values.append(net(x[i], x[j]).mean().item())
    return np.array(values)
