"""
app.py: interactive demo. One prompt, several guidance policies side by side, and what each of them costs.

Usage
    python demo/app.py                  then open http://127.0.0.1:7860 (the page is only reachable from this computer)
    python demo/app.py --selftest       no web page: one run in each mode, images and figures go to $WTG_OUT/demo/
    python demo/app.py --fake           the interface without Stable Diffusion (random images), to work on the layout

Two ways to compare
    same steps      every policy uses the same number of steps N, so cheaper policies finish with fewer U-Net
                    evaluations. All images are generated in one batch and previews appear while they are denoised.
    same compute    every policy gets the same budget of U-Net evaluations, so policies that skip the unconditional pass
                    can afford more steps. The images are generated one after the other.

The settings of the policies are those chosen on the validation prompts (configs/selected.yaml).
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                            # figures are drawn off screen
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import yaml                                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import data, paths, policies                            # noqa: E402
from wtg.sampler import SIGNALS, sample                          # noqa: E402

SELECTED = yaml.safe_load(open(paths.CONFIGS / "selected.yaml", encoding="utf8"))
# name on the page -> (entry of selected.yaml, colour of the family in all our figures)
POLICIES = {
    "Constant CFG": ("cfg", "#257de0"),
    "Early window": ("early", "#f47230"),
    "Early window, 75 %": ("early_p", "#b04a12"),
    "Middle window": ("middle", "#00b894"),
    "Late window": ("late", "#f2a600"),
    "Published interval": ("interval", "#ee7fac"),
    "IB-CFG (published)": ("ib", "#6a4ce2"),
    "IB-CFG, reduced cost (ours)": ("ib_cheap", "#6a4ce2"),
    "Shift stop (ours)": ("stop", "#008a17"),
    "No guidance": ("none", "#666666"),
}
POLICIES = {name: v for name, v in POLICIES.items() if v[0] in SELECTED}          # only what has been tuned
DEFAULT = ["Constant CFG", "Early window", "Late window", "IB-CFG, reduced cost (ours)"]
SLOTS = 4                                                        # images per row
# Example prompts: captions of the spare split (no experiment uses them), chosen by their text only, for variety.
EXAMPLES = [1256, 1259, 1269, 1276, 1252, 1265, 1213, 1231, 1286, 1293]
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"


class FakeSD:
    """Stand-in for SD15 without weights: smooth random images, for work on the interface."""

    device, dtype = torch.device("cpu"), torch.float32

    def __init__(self):
        from diffusers import DDIMScheduler
        self.make = lambda: DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                          clip_sample=False, set_alpha_to_one=False, steps_offset=1)
        self.empty = torch.zeros(1, 77, 768)

    def encode(self, prompts):
        return torch.ones(len(prompts), 77, 768)

    def noise(self, seeds):
        return torch.stack([torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(int(s))) for s in seeds])

    def scheduler(self, name, steps):
        s = self.make()
        s.set_timesteps(steps)
        return s

    def unet(self, x, t, encoder_hidden_states, return_dict=False):
        time.sleep(0.02)
        k = 1 + 2e-3 * encoder_hidden_states[:, :1, :1, None] * (1 - t.item() / 1200)
        return (x * k.view(-1, 1, 1, 1),)

    def decode(self, z):
        x = torch.nn.functional.avg_pool2d(z[:, :3], 9, 1, 4)
        x = torch.nn.functional.interpolate(x, scale_factor=8, mode="bilinear")
        return ((x - x.amin()) / (x.amax() - x.amin()) * 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


# ----------------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------------
def n_steps(spec, budget):
    """Number of steps a policy can afford with a budget of U-Net evaluations, from its cost on validation prompts."""
    if "cost" in spec:
        return policies.affordable_steps(spec["cost"], budget)
    return int(np.floor(budget / spec["cost_per_step"] + 1e-9))


def chosen(name, budget=None):
    """Entry of selected.yaml behind a name of the page; small budgets have their own settings for some policies."""
    key = POLICIES[name][0]
    tuned_at = "" if budget is None or budget > 28 else "_b20" if budget > 15 else "_b12"       # the closest budget with its own tuning
    return SELECTED.get(key + tuned_at, SELECTED[key])


def build(name, gamma, budget=None):
    """The policy object behind a name of the page; gamma = None keeps the weight chosen on the validation prompts."""
    spec = dict(chosen(name, budget)["policy"])
    if gamma is not None and "gamma" in spec:
        spec["gamma"] = gamma
    return policies.make(spec)


class Preview:
    """Cheap picture of the image that the current latent is heading to.

    The predicted clean latent x0 = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t) has 4 channels at 64 x 64; a linear map
    to RGB is good enough for a preview and costs nothing next to the VAE. The map is fitted once by least squares on
    an image that the model has generated itself.
    """

    def __init__(self, sd):
        self.abar = sd.scheduler("ddim", 10).alphas_cumprod
        emb = sd.encode(["a colourful fruit market on a sunny street", "a mountain lake under a blue sky"])
        z, _ = sample(sd, emb, sd.noise([1, 2]), policies.constant(7.5), 12, log=False)       # also warms up the GPU
        rgb = torch.from_numpy(sd.decode(z)).permute(0, 3, 1, 2).float() / 255
        y = torch.nn.functional.avg_pool2d(rgb, 8).permute(0, 2, 3, 1).reshape(-1, 3)          # 64 x 64 targets
        a = torch.cat([z.float().cpu().permute(0, 2, 3, 1).reshape(-1, 4), torch.ones(len(y), 1)], 1)
        self.map = torch.linalg.lstsq(a, y).solution                                           # (5, 3): 4 channels + offset

    def __call__(self, x, eps, t):
        ab = self.abar[int(t)].item()
        x0 = ((x - (1 - ab) ** 0.5 * eps) / ab ** 0.5).float().cpu().permute(0, 2, 3, 1)
        rgb = (x0 @ self.map[:4] + self.map[4]).clamp(0, 1)
        rgb = torch.nn.functional.interpolate(rgb.permute(0, 3, 1, 2), scale_factor=8, mode="bilinear")
        return (rgb.permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()


def run_jobs(sd, preview, prompt, seed, names, mode, steps, budget, gamma, every=3):
    """Generate one image per policy. Yields (images, results) after every `every` steps and at the end.

    results[name] = {"nfe", "steps", "weights", "signals", "timesteps", "seconds", "done"}
    """
    same_steps = mode == "same steps"
    if same_steps:                                                        # one batch, one policy per image
        jobs = [(list(names), steps)]
    else:                                                                 # one image after the other, each with its own N
        jobs = [([n], n_steps(chosen(n, budget), budget)) for n in names]
    images, results = {n: None for n in names}, {}
    emb1, noise1 = sd.encode([prompt]), sd.noise([seed])                  # the same noise for every policy
    for group, N in jobs:
        B, out = len(group), queue.Queue()
        parts = policies.PerImage([build(n, gamma, None if same_steps else budget) for n in group])

        def on_step(i, x, eps, info):
            if i % every == 0 and i < N - 1:
                out.put((preview(x, eps, info["timesteps"][i]), {k: np.copy(info[k]) for k in ("nfe", "weights", "signals")}, i + 1))

        def work():                                                       # the sampler runs in a thread, the page follows it
            try:
                t0 = time.perf_counter()
                z, info = sample(sd, emb1.expand(B, -1, -1), noise1.expand(B, -1, -1, -1), parts, N, on_step=on_step)
                out.put((sd.decode(z), info, N, time.perf_counter() - t0))
            except Exception as e:                                        # shown on the page instead of hanging it
                out.put(e)

        threading.Thread(target=work, daemon=True).start()
        timesteps = sd.scheduler("ddim", N).timesteps.cpu().numpy()
        while True:
            msg = out.get()
            if isinstance(msg, Exception):
                raise msg
            pics, info, i = msg[:3]
            done = len(msg) == 4
            for b, n in enumerate(group):
                images[n] = pics[b]
                results[n] = {"nfe": int(info["nfe"][b]), "steps": N, "at": i, "weights": info["weights"][b].copy(),
                              "signals": info["signals"][b].copy(), "timesteps": timesteps, "done": done,
                              # in one batch the time is shared in proportion to the U-Net evaluations
                              "seconds": msg[3] * info["nfe"][b] / info["nfe"].sum() if done else None}
            yield dict(images), dict(results)
            if done:
                break


# ----------------------------------------------------------------------------------------------
# What the page shows
# ----------------------------------------------------------------------------------------------
def caption(name, r, reference):
    """Title of an image: policy, steps, U-Net evaluations, saving against constant CFG with the same steps."""
    if r is None:
        return f"### {name}\n…"
    text = f"### {name}\n**{r['nfe']} U-Net evaluations** in {r['steps']} steps"
    if r["done"]:
        text += f" · {r['seconds']:.1f} s"
        if reference and reference != r["nfe"]:
            text += f" \u00b7 {100 * (r['nfe'] / reference - 1):+.0f}\u00a0%"
    return text


def figure(results):
    """Top: the steps at which each policy evaluates one or two branches. Bottom: the guidance gain D of the IB rule."""
    plt.rcParams.update({"font.size": 12, "font.family": "sans-serif", "axes.edgecolor": "#c2c2c2", "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    names = list(results)
    signals = [n for n in names if POLICIES[n][0] in ("ib", "ib_cheap") and np.isfinite(results[n]["signals"][:, 0]).any()]
    rows = 2 if signals else 1
    fig, ax = plt.subplots(rows, 1, figsize=(11, 0.55 * len(names) + 1.0 + 2.4 * (rows - 1)), constrained_layout=True, squeeze=False,
                           height_ratios=[0.55 * len(names) + 0.6] + [2.4] * (rows - 1), sharex=True)
    a = ax[0, 0]
    for y, n in enumerate(names):
        r, colour = results[n], POLICIES[n][1]
        edges = np.r_[r["timesteps"], 0][: r["at"] + 1]                    # step i covers the timesteps t_i .. t_{i+1}
        for i in range(len(edges) - 1):
            guided = r["weights"][i] != 1
            probed = not guided and np.isfinite(r["signals"][i, 0])       # both branches evaluated only to measure D
            a.barh(y, edges[i + 1] - edges[i] + 3, left=edges[i], height=0.62, lw=0, color=colour if guided else "#d9d9d9")
            if probed:
                a.plot(edges[i] - 8, y, marker="|", ms=9, mew=2, color=colour)
        a.text(-12, y, f"{r['nfe']} evaluations", va="center", ha="left", fontsize=12)
    a.set(yticks=range(len(names)), xlim=(1000, -165), ylim=(len(names) - 0.5, -0.5))
    a.set_yticklabels(names, color=INK)
    a.set_title("guided steps in colour, conditional pass only in grey, | = unconditional pass used only to measure", fontsize=11, loc="left", color=SOFT)
    if signals:
        b = ax[1, 0]
        for n in signals:
            r = results[n]
            spec = SELECTED[POLICIES[n][0]]["policy"]
            D = r["signals"][:, SIGNALS.index("D")]
            ok = np.isfinite(D)
            b.plot(r["timesteps"][ok], 1e3 * D[ok], marker="o", ms=5, lw=2, color=POLICIES[n][1], alpha=1 if POLICIES[n][0] == "ib_cheap" else 0.5, label=n)
            if spec.get("log_beta") is not None:
                b.plot([1000, 0], [1e3 * np.exp(-spec["log_beta"])] * 2, color=SOFT, lw=1.5, dashes=(6, 4))
                b.text(-12, 1e3 * np.exp(-spec["log_beta"]), "threshold", va="center", ha="left", fontsize=11, color=SOFT)
        b.axhline(0, color="#c2c2c2", lw=1)
        b.set(ylabel="D (×10⁻³)", xlabel="diffusion timestep t (noise on the left, image on the right)")
        b.grid(color=GRID, lw=0.8)
        b.legend(frameon=False, fontsize=11)
    else:
        a.set_xlabel("diffusion timestep t (noise on the left, image on the right)")
    for x in ax[:, 0]:
        x.spines[["top", "right", "left"]].set_visible(False)
        x.tick_params(length=0)
    return fig


# The page always uses the light theme, whatever the browser prefers: the figures have a white background.
LIGHT = """() => { const u = new URL(window.location);
    if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.href = u.href; } }"""


def example_prompts():
    """The example captions, in the order of EXAMPLES."""
    text = {r["j"]: r["prompt"] for r in data.load("spare")}
    return [text[j] for j in EXAMPLES]


def page(sd, preview, autorun=False):
    """Build the Gradio interface. autorun: generate the default example as soon as the page opens."""
    import gradio as gr
    examples = example_prompts()
    lock = threading.Lock()                                               # one generation at a time

    def click(prompt, seed, names, mode, steps, budget, own_gamma, gamma, progress=gr.Progress()):
        names = [n for n in POLICIES if n in names][:SLOTS]
        if not names or not prompt.strip():
            raise gr.Error("Write a prompt and choose at least one policy.")
        with lock:
            fig = None
            for images, results in run_jobs(sd, preview, prompt, int(seed), names, mode, int(steps), int(budget), None if own_gamma else gamma):
                finished = all(n in results and results[n]["done"] for n in names)
                ref = results.get("Constant CFG", {}).get("nfe") if mode == "same steps" else None
                if finished:
                    fig = figure(results)
                cells = []
                for k in range(SLOTS):
                    n = names[k] if k < len(names) else None
                    cells += [gr.update(value=images[n], visible=True), gr.update(value=caption(n, results.get(n), ref), visible=True)] if n else \
                             [gr.update(visible=False), gr.update(visible=False)]
                yield [*cells, gr.update(value=fig) if fig is not None else gr.update()]
        plt.close("all")

    css = ".gradio-container {max-width: 1500px !important} h3 {margin: 4px 0 0 0 !important}"
    with gr.Blocks(title="When to Guide", css=css, js=LIGHT, theme=gr.themes.Default(primary_hue="blue", text_size="lg")) as app:
        gr.Markdown("# When to Guide: cheaper classifier-free guidance in Stable Diffusion\nSame prompt, same initial noise; only the steps "
                    "that use guidance change. A guided step needs two U-Net evaluations, any other step needs one.")
        with gr.Row():
            prompt = gr.Textbox(value=examples[0], label="Prompt", scale=6)
            seed = gr.Number(value=0, precision=0, label="Seed", scale=1)
            go = gr.Button("Generate", variant="primary", scale=1)
        with gr.Row():
            names = gr.CheckboxGroup(list(POLICIES), value=DEFAULT, label=f"Policies (up to {SLOTS})", scale=4)
            mode = gr.Radio(["same steps", "same compute"], value="same steps", label="Compare with the", scale=2)
        with gr.Row():
            steps = gr.Slider(10, 50, value=25, step=1, label="Steps N (same steps)")
            budget = gr.Slider(12, 80, value=50, step=2, label="U-Net evaluations per image (same compute)")
            own = gr.Checkbox(value=True, label="Each policy at its best guidance weight")
            gamma = gr.Slider(1.5, 16, value=7.5, step=0.5, label="Guidance weight for all (if the box is off)")
        cells = []
        with gr.Row():
            for k in range(SLOTS):
                with gr.Column(min_width=240):
                    cells += [gr.Image(show_label=False, height=340, interactive=False, show_download_button=False), gr.Markdown()]
        plot = gr.Plot(show_label=False)
        gr.Examples([[p] for p in examples], inputs=[prompt], label="Example prompts (not used in any experiment)")
        for event in (go.click, prompt.submit, *([app.load] if autorun else [])):
            event(click, [prompt, seed, names, mode, steps, budget, own, gamma], [*cells, plot])
    return app


def selftest(sd, preview):
    """One run per mode without the web page; the files show what the page would show."""
    from PIL import Image
    out = paths.OUT / "demo"
    out.mkdir(parents=True, exist_ok=True)
    prompt = example_prompts()[0]
    for mode in ("same steps", "same compute"):
        t0 = time.perf_counter()
        for images, results in run_jobs(sd, preview, prompt, 0, DEFAULT, mode, 25, 50, None):
            pass                                                          # previews are drawn but not shown
        tag = mode.replace(" ", "_")
        Image.fromarray(np.concatenate([images[n] for n in DEFAULT], 1)).save(out / f"selftest_{tag}.jpg", quality=90)
        figure(results).savefig(out / f"selftest_{tag}.png", dpi=100)
        print(mode, f"{time.perf_counter() - t0:.1f} s", {n: (r["nfe"], r["steps"], round(r["seconds"], 2)) for n, r in results.items()}, flush=True)
    if sd.device.type == "cuda":
        print("peak GPU memory:", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GB")
    print("SELFTEST_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Demo of guidance policies for Stable Diffusion 1.5.")
    ap.add_argument("--selftest", action="store_true", help="run once without the web page")
    ap.add_argument("--fake", action="store_true", help="interface only, without Stable Diffusion")
    ap.add_argument("--autorun", action="store_true", help="generate the default example when the page opens")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.fake:
        model = FakeSD()
    else:
        from wtg.sd import SD15
        model = SD15()
    pre = Preview(model)
    if a.selftest:
        selftest(model, pre)
    else:
        page(model, pre, a.autorun).queue(max_size=4).launch(server_name="127.0.0.1", server_port=a.port, share=False, show_api=False)
