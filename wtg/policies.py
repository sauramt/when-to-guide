"""
policies.py: guidance policies, i.e. which denoising steps use classifier-free guidance (CFG), and how much.

Notation (course deck 06 p. 66; step i = 0 is pure noise, i = N - 1 is the last step, timestep t_i decreases)
    eps_i(y)   U-Net noise prediction with the prompt y             (the conditional branch, always evaluated)
    eps_i(0)   U-Net noise prediction with the empty prompt         (the unconditional branch, costs a second pass)
    guided     eps_i = eps_i(0) + gamma_i * (eps_i(y) - eps_i(0))
gamma_i = 1 is the conditional prediction alone, so the second pass is not needed: a policy saves compute exactly where
gamma_i = 1 is known before the U-Net is called. The cost of an image is C = sum_i (1 + u_i) U-Net evaluations, where
u_i = 1 if the unconditional branch was evaluated at step i.

A policy answers two questions for every image of a batch, at every step:
    needs_uncond(i)         before the U-Net call: which images need the unconditional branch?
    weights(i, rows, sig)   after it: the guidance weight of those images, possibly decided from the per-step signals
Signals of an image at a step where both branches are known (n = 16,384 latent dimensions):
    D = (|eps(y)|^2 - |eps(0)|^2) / n       the guidance-gain statistic of IB-CFG
    cos = <eps(y), eps(0)> / (|eps(y)| |eps(0)|)   the similarity used by Adaptive Guidance
    G = |eps(y) - eps(0)|^2 / n             squared size of the guidance direction

Policies
    Schedule        a weight per step fixed in advance: no guidance (P0), constant CFG (P1), increasing schedules
                    (P2 linear, P3 cosine), early / middle / late windows (W), windows in timestep space (P8)
    AdaptivePolicy  guidance switches on when D crosses a threshold (IB-CFG, Gao et al., NeurIPS 2026: P5), optionally
                    probing the unconditional branch only every k-th step before that (P6) and switching guidance off
                    again with a stop rule (P7). With no onset rule and a cosine stop it is Adaptive Guidance.
    GivenOnset      the switch-on step of every image is read from a finished run, optionally shuffled between the
                    prompts: a control for whether IB-CFG picks the right step for the right prompt
    PerImage        a different policy for every image of the batch (the demo)
"""

import math

import numpy as np

from . import paths

SIGNALS = ("D", "cos", "G", "norm_y", "norm_0")     # order of the last axis of the signal arrays stored with every run


# ----------------------------------------------------------------------------------------------
# Fixed schedules
# ----------------------------------------------------------------------------------------------
class Schedule:
    """A guidance weight per step, the same for every image and known before sampling starts."""

    adaptive = False                          # no decision depends on the predictions, so nothing has to be measured

    def __init__(self, weights, observe=False):
        self.fn = weights                     # function (N, timesteps) -> array of N weights
        self.observe = observe                # evaluate both branches at every step, only to log the signals

    def start(self, batch, timesteps, items=None):
        """Prepare for one batch: `timesteps` is the decreasing array t_0 > t_1 > ... of the sampler, `items` the
        prompt numbers j of the images (only GivenOnset uses them)."""
        self.batch = batch
        self.w = np.asarray(self.fn(len(timesteps), np.asarray(timesteps)), dtype=float)
        assert self.w.shape == (len(timesteps),)

    def needs_uncond(self, i):
        # gamma = 1 needs the conditional branch only
        return np.full(self.batch, self.observe or self.w[i] != 1.0)

    def weights(self, i, rows, sig):
        return np.full(len(rows), self.w[i])


def constant(gamma, observe=False):
    """P0 (gamma = 1, no guidance) and P1 (constant CFG)."""
    return Schedule(lambda N, t: np.full(N, gamma), observe)


def linear(gamma):
    """P2: gamma_i - 1 grows linearly from 0, with the same mean over the steps as constant CFG.

    Muse-style schedule (deck 06 p. 72), normalised like Wang et al. (TMLR 2024), who divide every schedule by its
    area. Their guidance weight is our gamma - 1, hence the normalisation acts on gamma - 1.
    """
    return Schedule(lambda N, t: 1 + 2 * (gamma - 1) * np.arange(N) / (N - 1))


def cosine(gamma):
    """P3: gamma_i - 1 grows as 1 - cos(pi x), x in [0, 1], with the same mean as constant CFG (MDT's power-cosine
    schedule with s = 1, the normalised "cosine" of Wang et al.)."""
    return Schedule(lambda N, t: 1 + (gamma - 1) * (1 - np.cos(np.pi * np.arange(N) / (N - 1))))


def n_guided(N, p):
    """Number of guided steps of a window that covers the fraction p of N steps: p * N rounded half up."""
    return int(math.floor(p * N + 0.5))


def window(gamma, pos, p):
    """W(pos, p): weight gamma on one block of consecutive steps that covers a fraction p of the trajectory, gamma = 1
    elsewhere. pos = "early" (from pure noise), "middle" (centred) or "late" (up to the last step). Cost N (1 + p)."""
    def weights(N, t):
        g = n_guided(N, p)
        first = {"early": 0, "middle": (N - g) // 2, "late": N - g}[pos]
        w = np.ones(N)
        w[first:first + g] = gamma
        return w
    return Schedule(weights)


def timestep_window(gamma, t_on, t_off):
    """P8: weight gamma on the steps with t_off < t <= t_on, gamma = 1 elsewhere. Storing the window as timesteps
    (equivalently, noise levels) lets it be calibrated at one number of steps and used at another."""
    return Schedule(lambda N, t: np.where((t <= t_on) & (t > t_off), gamma, 1.0))


# ----------------------------------------------------------------------------------------------
# Adaptive policies
# ----------------------------------------------------------------------------------------------
def affordable_steps(cost, budget):
    """Number of steps of an adaptive policy for a budget of U-Net evaluations per image: the N whose expected cost is closest to it.

    cost maps numbers of steps to the mean cost measured with them, e.g. {10: 18.6, 12: 22.1, 29: 48.2}. Between two of them the
    cost is interpolated; outside, the cost per step of the nearest one is used.
    """
    n, c = (np.array(v, dtype=float) for v in zip(*sorted((int(k), v) for k, v in cost.items())))
    n, c = np.r_[0, n, 4 * n[-1]], np.r_[0, c, 4 * c[-1]]
    steps = np.arange(1, budget + 1)                                      # a step costs at least one evaluation
    return int(steps[np.argmin(np.abs(np.interp(steps, n, c) - budget))])


def noise_levels(timesteps):
    """sigma_t = sqrt((1 - abar_t) / abar_t) of SD 1.5 at every sampling step and after the last one (DDIM ends at t = 0)."""
    beta = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2           # the "scaled linear" schedule of SD 1.5 and SDXL
    abar = np.cumprod(1 - beta)
    sigma = np.sqrt((1 - abar) / abar)
    return np.r_[sigma[timesteps], sigma[0]]


class AdaptivePolicy:
    """Guidance whose start, and optionally whose end, is decided per image from the two predictions.

    Every image is in one of three states: waiting (gamma = 1, not guided yet), on (gamma), off (stopped for good).

    Onset, the rule of IB-CFG (Algorithm 1 of Gao et al.): switch on at the first step with D_i >= exp(-log_beta).
        log_beta = None    on from the first step (no onset rule)
        k                  while waiting, the unconditional branch is evaluated only at the steps i = 0, k, 2k, ...
                           k = 1 is the published algorithm, which pays for both branches at every step
        pooled             use the mean of D over the batch for all its images (the batch-level rule of the paper)
        patience           number of consecutive measured steps above the threshold needed to switch on (1 = published)
        stat               "D" (published) or "G": both have the same expectation for an ideal model, but G has no
                           cross term with the unconditional prediction, so it is far less noisy for a single image
    Stop rule, checked at every guided step from the two predictions that guidance needs anyway, so it is free. The
    step at which it fires is still guided; from the next step on only the conditional branch is evaluated.
        ("cos", c)     stop when cos_i >= c                              (Adaptive Guidance, Castillo et al., AAAI 2025)
        ("norm", r)    stop when G_i < r * max_{j <= i} G_j              (guidance direction has shrunk)
        ("time", t)    no guidance at timesteps <= t                     (fixed late stop, known in advance)
        ("shift", r)   stop when s_i < r * max_{j <= i} s_j              (ours: guidance no longer moves the image much)
        ("shiftabs", c)  stop when N s_i < c                             (the same with an absolute limit)
    Here s_i = |sigma_{i+1} - sigma_i| sqrt(G_i) is the direct shift of the image by guidance at step i, per latent
    dimension and per unit of gamma - 1: a DDIM step is z' = z + (sigma' - sigma) eps with z = x_t / sqrt(abar_t). The
    step sizes are known in advance and shrink as 1 / N, so N s_i does not depend on the number of steps.
    """

    adaptive = True

    def __init__(self, gamma, log_beta=None, k=1, stop=None, pooled=False, patience=1, stat="D"):
        assert stat in ("D", "G")
        self.gamma, self.k, self.stop, self.pooled, self.patience, self.stat = gamma, int(k), stop, pooled, int(patience), stat
        self.threshold = -np.inf if log_beta is None else math.exp(-log_beta)        # 1 / beta*

    def start(self, batch, timesteps, items=None):
        self.t = np.asarray(timesteps)
        self.batch = batch
        self.on = np.zeros(batch, bool)                    # guidance has been switched on
        self.off = np.zeros(batch, bool)                   # guidance has been switched off for good
        self.streak = np.zeros(batch, int)                 # consecutive measured steps with D above the threshold
        self.v_max = np.zeros(batch)                       # running maximum of G or of the shift over the guided steps
        self.step_size = np.abs(np.diff(noise_levels(self.t)))         # |sigma_{i+1} - sigma_i|
        self.onset = np.full(batch, -1)                    # first guided step (-1 = never guided), for the logs
        self.end = np.full(batch, len(self.t))             # first step after guidance was stopped (N = never stopped)

    def _late(self, i):
        """True when the fixed late stop applies to step i: then nothing is measured or guided any more."""
        return self.stop is not None and self.stop[0] == "time" and self.t[i] <= self.stop[1]

    def needs_uncond(self, i):
        if self._late(i):
            self.end = np.minimum(self.end, i)             # the first such step ends the guided interval
            return np.zeros(self.batch, bool)
        probe = i % self.k == 0                            # waiting images are measured at every k-th step only
        return ~self.off & (self.on | probe)

    def weights(self, i, rows, sig):
        """rows: indices of the images whose unconditional branch was evaluated; sig: their signals at step i."""
        waiting = ~self.on[rows]
        if waiting.any():
            D = sig[self.stat]
            if self.pooled:
                D = np.full(len(rows), D.mean())           # one decision for the whole batch
            above = D >= self.threshold
            self.streak[rows] = np.where(above, self.streak[rows] + 1, 0)
            new = rows[waiting & (self.streak[rows] >= self.patience)]
            self.on[new] = True
            self.onset[new] = i                            # both branches are known here: guide from this very step
        w = np.where(self.on[rows], self.gamma, 1.0)
        if self.stop is not None and self.stop[0] != "time":
            kind, value = self.stop
            if kind == "cos":
                fire = sig["cos"] >= value
            else:
                v = sig["G"] if kind == "norm" else self.step_size[i] * np.sqrt(sig["G"])
                self.v_max[rows] = np.where(self.on[rows], np.maximum(self.v_max[rows], v), 0.0)
                fire = v * len(self.t) < value if kind == "shiftabs" else v < value * self.v_max[rows]
            stopped = rows[self.on[rows] & fire]
            self.off[stopped] = True                       # takes effect at the next step
            self.end[stopped] = i + 1
        return w


class GivenOnset:
    """Weight gamma from a given switch-on step of each image to the end, gamma = 1 before it.

    The steps are those recorded by a finished run of an adaptive policy (results/<source>/gen.npz). With `shuffle`,
    every image gets the step of another, randomly chosen image: the distribution of the steps and the total compute
    stay the same, and only the match between prompt and switch-on step is destroyed. If quality does not change, the
    per-prompt decision of the source policy carries no information.
    """

    adaptive = False

    def __init__(self, gamma, source, shuffle=False, seed=0, block=500):
        self.gamma = gamma
        with np.load(paths.RESULTS / source / "gen.npz") as g:
            first = g["s"] == 0                                           # extra seeds of the source run are not used
            order = np.argsort(g["j"][first])
            j, onset, N = g["j"][first][order], g["onset"][first][order], g["weights"].shape[1]
        onset = np.where(onset < 0, N, onset)                             # never switched on: no guided step
        if shuffle:                                                       # within blocks of 500 prompts, so a run that is
            for b in range(0, len(onset), block):                         # extended later keeps its first assignment
                onset[b:b + block] = np.random.default_rng(seed + b).permutation(onset[b:b + block])
        self.table = dict(zip(j.tolist(), onset.tolist()))                # prompt number -> switch-on step

    def start(self, batch, timesteps, items=None):
        self.batch = batch
        self.onset = np.array([self.table[int(j)] for j in items])

    def needs_uncond(self, i):
        return i >= self.onset

    def weights(self, i, rows, sig):
        return np.full(len(rows), float(self.gamma))


class PerImage:
    """A different policy for every image of the batch, so the demo can show several policies side by side in one run."""

    adaptive = True                                                       # measure the signals: some part may need them

    def __init__(self, parts):
        self.parts = list(parts)

    def start(self, batch, timesteps, items=None):
        assert batch == len(self.parts)
        for part in self.parts:
            part.start(1, timesteps, items)

    def needs_uncond(self, i):
        return np.concatenate([part.needs_uncond(i) for part in self.parts])

    def weights(self, i, rows, sig):
        one = np.array([0])                                               # every part sees a batch of one image
        return np.array([self.parts[b].weights(i, one, {k: v[m:m + 1] for k, v in sig.items()})[0]
                         for m, b in enumerate(rows)])


# ----------------------------------------------------------------------------------------------
# Construction from a configuration
# ----------------------------------------------------------------------------------------------
def make(spec):
    """Build a policy from a dictionary such as {"policy": "window", "gamma": 11, "pos": "early", "p": 0.5}.

    The dictionaries are the entries of configs/*.yaml; keys that a policy does not know raise an error.
    """
    spec = dict(spec)
    name = spec.pop("policy")
    if "stop" in spec and spec["stop"] is not None:
        spec["stop"] = (spec["stop"][0], float(spec["stop"][1]))          # YAML lists -> (kind, value)
    builders = {
        "none": lambda observe=False: constant(1.0, observe),             # P0
        "cfg": lambda gamma: constant(gamma),                             # P1
        "linear": linear,                                                 # P2
        "cosine": cosine,                                                 # P3
        "window": window,                                                 # W(pos, p)
        "timestep_window": timestep_window,                               # P8
        "ib": AdaptivePolicy,                                             # P5, P6, P7 and Adaptive Guidance
        "given_onset": GivenOnset,                                        # control experiment for P5
    }
    return builders[name](**spec)
