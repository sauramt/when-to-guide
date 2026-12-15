"""
benchmark.py: seconds per image and peak GPU memory of the guidance policies, on an otherwise idle GPU.

Usage
    python scripts/benchmark.py configs/timing.yaml          (writes $WTG_OUT/results/timing.json)

For every run of the file and for batches of 1 and 4 images: a warm-up batch, then `--repeats` timed batches of
different prompts. The time covers denoising and VAE decoding (text encoding and file writing are the same for every
policy and are left out). The U-Net is not compiled, so the numbers are those of plain PyTorch.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import versions                                    # noqa: E402  (scripts/ is on the path of the script)
from wtg import data, paths, policies                            # noqa: E402
from wtg.data import load_block                                  # noqa: E402
from wtg.sampler import sample                                   # noqa: E402
from wtg.sd import SD15                                          # noqa: E402


def timed(sd, run, rows):
    """Denoise and decode one batch; returns the elapsed seconds and the U-Net evaluations per image."""
    emb, noise = sd.encode([r["prompt"] for r in rows]), sd.noise([data.seed(r["j"]) for r in rows])
    torch.cuda.synchronize()                                              # the clock starts on an empty GPU queue
    t0 = time.perf_counter()
    z, info = sample(sd, emb, noise, policies.make(run["policy"]), run["steps"], run.get("scheduler", "ddim"), log=False)
    sd.decode(z)                                                          # returns on the CPU, so the GPU has finished
    return time.perf_counter() - t0, info["nfe"].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Time the guidance policies.")
    ap.add_argument("block", help="block file with the configurations to time")
    ap.add_argument("--repeats", type=int, default=8, help="timed batches per configuration and batch size")
    a = ap.parse_args()
    sd, out = SD15(), {"env": versions(), "runs": []}
    for run in load_block(a.block):
        row = {"id": run["id"], "steps": run["steps"], "policy": run["policy"]}
        for batch in (1, 4):
            rows = data.load("val", batch * (a.repeats + 1))
            parts = [rows[k:k + batch] for k in range(0, len(rows), batch)]
            timed(sd, run, parts[0])                                      # warm-up: kernels, clocks, memory pools
            torch.cuda.reset_peak_memory_stats()
            t, c = zip(*(timed(sd, run, p) for p in parts[1:]))
            row[f"batch{batch}"] = {"seconds_per_image": float(np.mean(t) / batch), "std": float(np.std(t) / batch),
                                    "nfe": float(np.mean(c)), "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        out["runs"].append(row)
        print(run["id"], json.dumps({k: {m: round(x, 3) for m, x in v.items()} for k, v in row.items() if k.startswith("batch")}), flush=True)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(paths.RESULTS / "timing.json", "w"), indent=2)
    print("BENCHMARK_DONE")
