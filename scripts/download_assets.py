"""
download_assets.py: fetch everything the experiments need that is not in this repository.

What it downloads
    COCO 2017 (images.cocodataset.org)      -> $WTG_DATA/coco2017/
        captions_val2017.json   prompts (one caption per image, see wtg/data.py), annotations CC BY 4.0
        val2017/*.jpg           the 5,000 real images, reference set of KID and FID
    Hugging Face Hub                        -> the usual ~/.cache/huggingface
        stable-diffusion-v1-5/stable-diffusion-v1-5   fp16 weights of SD 1.5 (official mirror)
        openai/clip-vit-large-patch14                 CLIP score
        yuvalkirstain/PickScore_v1                    PickScore (human-preference model)
        laion/CLIP-ViT-H-14-laion2B-s32B-b79K         only the processor files PickScore uses
        xswu/HPSv2 : HPS_v2.1_compressed.pt           HPSv2.1 (second human-preference model)

Every download resumes after an interruption, and a finished one is skipped, so the script can be run again.

Usage
    python scripts/download_assets.py                 # everything (about 11 GB)
    python scripts/download_assets.py --only coco     # or: sd clip pick hps
"""

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # make the wtg package importable from anywhere
from wtg import paths                                             # noqa: E402  (needs the line above)

# (url, name of the local file, what to extract from the archive)
COCO = [
    ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", "annotations_trainval2017.zip",
     ["annotations/captions_val2017.json"]),
    ("http://images.cocodataset.org/zips/val2017.zip", "val2017.zip", None),      # None = the whole archive
]


def fetch(url, dst, tries=50):
    """Download url to dst with HTTP range requests, so a dropped connection continues where it stopped. A connection
    that delivers less than 3 MB in a minute is replaced by a new one: some become very slow without ever timing out."""
    total = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
    for attempt in range(tries):
        have = dst.stat().st_size if dst.exists() else 0
        if have >= total:                                          # complete (also when it was complete on entry)
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})     # only the missing tail
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "ab") as f:
                last, got = time.time(), 0
                while chunk := r.read(1 << 18):                    # 256 KiB at a time
                    f.write(chunk)
                    got += len(chunk)
                    if time.time() - last > 60:                    # one progress line per minute
                        print(f"  {dst.name}: {f.tell() / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                        if got < 3e6:
                            break
                        last, got = time.time(), 0
        except OSError as e:                                       # timeouts and resets: wait, then resume
            print(f"  {dst.name}: {e!r}, resuming (attempt {attempt + 1})", flush=True)
            time.sleep(5)
    raise RuntimeError(f"could not download {url}")


def coco():
    """COCO 2017 validation captions and images."""
    root = paths.COCO
    root.mkdir(parents=True, exist_ok=True)
    for url, name, members in COCO:
        done = root / f".{name}.done"                              # marker written after a successful extraction
        if done.exists():
            print(f"{name}: already there")
            continue
        fetch(url, root / name)
        with zipfile.ZipFile(root / name) as z:
            z.extractall(root, members)                            # val2017/ or annotations/captions_val2017.json
        (root / name).unlink()                                     # the archive is no longer needed
        done.touch()
        print(f"{name}: extracted to {root}", flush=True)
    n = len(list((root / "val2017").glob("*.jpg")))
    assert n == 5000, f"expected 5000 validation images, found {n}"


def hub(repo, patterns):
    """Download the files of a Hugging Face repository that match the patterns into the shared cache."""
    from huggingface_hub import snapshot_download
    print(repo, "->", snapshot_download(repo, allow_patterns=patterns), flush=True)


TASKS = {
    "coco": coco,
    "sd": lambda: hub("stable-diffusion-v1-5/stable-diffusion-v1-5",
                      ["model_index.json", "*/config.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
                       "unet/diffusion_pytorch_model.fp16.safetensors", "vae/diffusion_pytorch_model.fp16.safetensors",
                       "text_encoder/model.fp16.safetensors"]),
    "clip": lambda: hub("openai/clip-vit-large-patch14", ["*.json", "*.txt", "model.safetensors"]),
    "pick": lambda: (hub("yuvalkirstain/PickScore_v1", ["config.json", "model.safetensors"]),
                     hub("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", ["preprocessor_config.json", "tokenizer*", "vocab.json",
                                                                   "merges.txt", "special_tokens_map.json"])),
    "hps": lambda: hub("xswu/HPSv2", ["HPS_v2.1_compressed.pt"]),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download the datasets and model weights used by the experiments.")
    ap.add_argument("--only", nargs="+", choices=list(TASKS), default=list(TASKS), help="subset of the downloads")
    for name in ap.parse_args().only:
        print(f"== {name}", flush=True)
        TASKS[name]()
    print("ASSETS_DONE")
