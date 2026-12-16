"""
test_policies.py: unit tests of the guidance policies and of the sampling loop, on the CPU and without any download.

A dummy U-Net replaces Stable Diffusion. It returns predictions whose statistics are known at every step, so the
switch-on and switch-off steps of the adaptive policies, the cost counter and the guidance formula can be checked by
hand. Run: python -m pytest -q tests
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wtg import policies                                          # noqa: E402
from wtg.sampler import sample                                   # noqa: E402


class DummyScheduler:
    """x_{i+1} = x_i + guided prediction, so the final latent is the sum of the guided predictions."""
    init_noise_sigma = 1.0

    def __init__(self, steps):
        self.timesteps = torch.arange(steps - 1, -1, -1) * (1000 // steps) + 1       # "leading" spacing of DDIM

    def scale_model_input(self, x, t):
        return x

    def step(self, eps, t, x, return_dict=False):
        return (x + eps,)


class DummySD:
    """Stand-in for SD15. Conditional rows carry the embedding value c > 0, unconditional rows the value 0.

    The prediction of image b at step i is constant over the latent: a[b][i] with the prompt and 1 without it, hence
        D = a^2 - 1,   G = (a - 1)^2,   cos = 1   (parallel predictions).
    """
    device = torch.device("cpu")
    dtype = torch.float32
    empty = torch.zeros(1, 77, 768)

    def __init__(self, a):
        self.a, self.calls = np.asarray(a, float), []

    def scheduler(self, name, steps):
        self.ts = DummyScheduler(steps).timesteps.tolist()
        return DummyScheduler(steps)

    def unet(self, x, t, encoder_hidden_states, return_dict=False):
        i = self.ts.index(int(t))
        who = encoder_hidden_states[:, 0, 0]                              # b + 1 for image b, 0 for the empty prompt
        self.calls.append(len(x))
        value = torch.tensor([1.0 if w == 0 else self.a[int(w) - 1, i] for w in who])
        return (value.view(-1, 1, 1, 1).expand(-1, 4, 64, 64).clone(),)


def run(policy, a):
    """Sample len(a) images with the dummy model; returns (final latent values, info, U-Net batch sizes)."""
    B, N = np.asarray(a).shape
    sd = DummySD(a)
    emb = torch.stack([torch.full((77, 768), b + 1.0) for b in range(B)])
    z, info = sample(sd, emb, torch.zeros(B, 4, 64, 64), policy, N)
    return z[:, 0, 0, 0].numpy(), info, sd.calls


def test_constant_guidance_formula_and_cost():
    """Constant CFG applies eps(0) + gamma (eps(y) - eps(0)) and costs 2N evaluations."""
    a = np.full((2, 10), 1.5)
    z, info, calls = run(policies.constant(7.5), a)
    assert np.allclose(z, 10 * (1 + 7.5 * 0.5))                          # sum of eps_0 + gamma (eps_y - eps_0)
    assert (info["nfe"] == 20).all() and calls == [4] * 10               # both branches at every step
    z, info, calls = run(policies.constant(1.0), a)
    assert np.allclose(z, 10 * 1.5) and (info["nfe"] == 10).all() and calls == [2] * 10


@pytest.mark.parametrize("N,p,g", [(13, 0.5, 7), (25, 0.5, 13), (33, 0.5, 17), (25, 0.3, 8), (25, 0.7, 18), (38, 0.3, 11)])
def test_window_size_and_position(N, p, g):
    """A window guides round(p N) steps at the right place, and only those cost two evaluations."""
    assert policies.n_guided(N, p) == g
    for pos, first in (("early", 0), ("middle", (N - g) // 2), ("late", N - g)):
        _, info, _ = run(policies.window(11, pos, p), np.full((1, N), 1.2))
        on = np.flatnonzero(info["weights"][0] != 1)
        assert on[0] == first and len(on) == g and on[-1] == first + g - 1         # one block of g steps
        assert info["nfe"][0] == N + g


def test_schedules_have_the_same_mean_weight():
    """Linear and cosine schedules keep the mean weight of constant CFG."""
    for make in (policies.linear, policies.cosine):
        _, info, _ = run(make(7.5), np.full((1, 25), 1.2))
        w = info["weights"][0]
        assert w[0] == 1 and math.isclose(w.mean(), 7.5) and math.isclose(w.max(), 14)
        assert info["nfe"][0] == 49                                       # the first step has weight 1


def signal_steps(onsets, N, low=1.0, high=1.5):
    """a[b, i] = low before the onset of image b and high from it on: D = 0, then D = 1.25."""
    return np.array([[high if i >= o else low for i in range(N)] for o in onsets])


def test_ib_cfg_as_published():
    """IB-CFG switches on at the first step where D reaches exp(-log beta*) and evaluates both branches always."""
    a = signal_steps([0, 4, 7, 99], 10)                                   # the last image never crosses the threshold
    _, info, calls = run(policies.AdaptivePolicy(7.5, log_beta=0), a)     # threshold exp(0) = 1 < 1.25
    assert (info["nfe"] == 20).all() and calls == [8] * 10                # both branches at every step
    for b, o in enumerate([0, 4, 7, 10]):
        assert (info["weights"][b, :o] == 1).all() and (info["weights"][b, o:] == 7.5).all()


@pytest.mark.parametrize("k", [2, 3, 4])
def test_probing_every_kth_step(k):
    """With probing, the unconditional branch is evaluated at every k-th step until guidance is on."""
    N, onsets = 25, [0, 4, 7, 99]
    policy = policies.AdaptivePolicy(7.5, log_beta=0, k=k)
    _, info, _ = run(policy, signal_steps(onsets, N))
    for b, o in enumerate(onsets):
        first = math.ceil(o / k) * k                                      # first probed step at or after the true onset
        if first < N:
            assert policy.onset[b] == first
            assert info["nfe"][b] == N + first // k + (N - first)         # probes before the onset + guided steps
        else:
            assert policy.onset[b] == -1 and info["nfe"][b] == N + math.ceil(N / k)


def test_stop_rules():
    """Guidance ends where the cosine, norm and time rules say, and stays off."""
    N = 12
    a = np.full((1, N), 1.5)
    a[0, 8:] = 1.2                                                        # G falls from 0.25 to 0.04 at step 8
    policy = policies.AdaptivePolicy(7.5, stop=("norm", 0.5))
    _, info, _ = run(policy, a)
    assert policy.end[0] == 9 and info["nfe"][0] == N + 9                 # step 8 fires and is still guided
    assert (info["weights"][0, :9] == 7.5).all() and (info["weights"][0, 9:] == 1).all()
    policy = policies.AdaptivePolicy(7.5, stop=("cos", 0.99))             # parallel predictions: cos = 1 at step 0
    _, info, _ = run(policy, a)
    assert policy.end[0] == 1 and info["nfe"][0] == N + 1
    t = DummyScheduler(N).timesteps.numpy()
    policy = policies.AdaptivePolicy(7.5, stop=("time", float(t[-3])))    # no guidance in the last three steps
    _, info, _ = run(policy, a)
    assert policy.end[0] == N - 3 and info["nfe"][0] == N + N - 3


def test_shift_stop_rule():
    """s_i = |sigma_{i+1} - sigma_i| sqrt(G_i): guidance stops after the first step whose shift is below the limit."""
    t = np.arange(961, 0, -40)                                            # the 25 DDIM steps of SD 1.5
    N, rows = len(t), np.arange(3)
    sigma = policies.noise_levels(t)
    abar = np.cumprod(1 - np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2)
    assert len(sigma) == N + 1 and np.allclose(sigma[:-1] ** 2, (1 - abar[t]) / abar[t]) and sigma[-1] < sigma[-2]
    G = np.stack([np.full(N, 1e-4), np.full(N, 4e-4), np.linspace(1e-4, 9e-4, N)])          # two constant gaps and a growing one
    shift = np.abs(np.diff(sigma)) * np.sqrt(G)
    for kind, value in (("shift", 0.2), ("shiftabs", 0.1)):
        policy = policies.AdaptivePolicy(7.5, stop=(kind, value))
        policy.start(3, t)
        for i in range(N):
            on = rows[policy.needs_uncond(i)]
            if len(on):
                policy.weights(i, on, {"D": np.ones(len(on)), "cos": np.zeros(len(on)), "G": G[on, i]})
        limit = value * np.maximum.accumulate(shift, 1) if kind == "shift" else np.full_like(shift, value / N)
        assert policy.end.tolist() == [int(np.argmax(shift[b] < limit[b])) + 1 for b in range(3)]
        assert (policy.end[0] == policy.end[1]) == (kind == "shift")      # only the relative rule ignores the size of G
        assert policy.end[2] > policy.end[0]                              # a growing gap keeps guidance on for longer


def test_patience_and_pooling():
    """Several crossings in a row, and one decision for a batch of images."""
    a = np.array([[1.5, 1.0, 1.5, 1.5, 1.5, 1.5]])                        # above, below, above, above, ...
    policy = policies.AdaptivePolicy(7.5, log_beta=0, patience=2)
    run(policy, a)
    assert policy.onset[0] == 3                                           # two consecutive crossings: steps 2 and 3
    a = np.array([[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0]])            # D = 3 and 0 at step 2: the mean is 1.5
    policy = policies.AdaptivePolicy(7.5, log_beta=0, pooled=True)
    run(policy, a)
    assert (policy.onset == 2).all()                                      # both images switch on together


def test_timestep_window_transfers_across_step_counts():
    """A window in timestep space covers the same noise levels for every N."""
    for N in (13, 25, 33):
        _, info, _ = run(policies.timestep_window(11, 700, 200), np.full((1, N), 1.2))
        t = info["timesteps"]
        assert ((info["weights"][0] == 11) == ((t <= 700) & (t > 200))).all()


def test_make_from_configuration():
    """Policies can be built from the dictionaries of the configuration files."""
    p = policies.make({"policy": "ib", "gamma": 11, "log_beta": 6.5, "k": 2, "stop": ["norm", 0.5]})
    assert p.k == 2 and p.stop == ("norm", 0.5) and math.isclose(p.threshold, math.exp(-6.5))
    with pytest.raises(TypeError):
        policies.make({"policy": "cfg", "gamma": 7.5, "unknown": 1})


def test_given_onset_control(tmp_path, monkeypatch):
    """The shuffled control permutes the switch-on steps between prompts within blocks of 500."""
    monkeypatch.setattr(policies.paths, "RESULTS", tmp_path)              # a fake finished run with known onsets
    (tmp_path / "src").mkdir()
    onset = np.array([0, 3, -1, 5])
    np.savez(tmp_path / "src" / "gen.npz", j=np.array([10, 11, 12, 13]), s=np.zeros(4, int), onset=onset, weights=np.ones((4, 8)))
    policy = policies.GivenOnset(7.5, "src")
    policy.start(2, np.arange(8)[::-1], items=np.array([11, 12]))
    assert policy.onset.tolist() == [3, 8]                                # -1 (never) becomes N = 8
    assert policy.needs_uncond(2).tolist() == [False, False] and policy.needs_uncond(3).tolist() == [True, False]
    shuffled = policies.GivenOnset(7.5, "src", shuffle=True, seed=1)
    assert sorted(shuffled.table.values()) == [0, 3, 5, 8]                # the same steps, given to other prompts
    # a source run that is extended later (more prompts, extra seeds) must not change the steps of the first block
    rng = np.random.default_rng(0)
    for n in (6, 12):
        steps = np.random.default_rng(5).integers(0, 8, 12)[:n]
        np.savez(tmp_path / "src" / "gen.npz", j=np.r_[np.arange(n), np.arange(3)], s=np.r_[np.zeros(n, int), np.ones(3, int)],
                 onset=np.r_[steps, rng.integers(0, 8, 3)], weights=np.ones((n + 3, 8)))
        table = policies.GivenOnset(7.5, "src", shuffle=True, block=6).table
        assert sorted(table.values()) == sorted(steps.tolist())
        first = [table[j] for j in range(6)] if n == 6 else first
    assert [table[j] for j in range(6)] == first


def test_one_policy_per_image_and_step_callback():
    """The demo can give every image of a batch its own policy and follow the steps."""
    N = 10
    a = np.array([[1.5] * N, [1.5] * N, [1.0] * 4 + [1.5] * 6])
    parts = [policies.constant(7.5), policies.window(7.5, "early", 0.5), policies.AdaptivePolicy(7.5, log_beta=0, k=2)]
    z_all, info, _ = run(policies.PerImage(parts), a)
    for b, part in enumerate(parts):                                      # same result as three separate runs
        z, one, _ = run(part, a[b:b + 1])
        assert np.allclose(z_all[b], z[0]) and info["nfe"][b] == one["nfe"][0]
        assert (info["weights"][b] == one["weights"][0]).all()
    seen = []
    sd = DummySD(a[:1])
    emb = torch.full((1, 77, 768), 1.0)
    sample(sd, emb, torch.zeros(1, 4, 64, 64), policies.constant(7.5), N, on_step=lambda i, x, eps, info: seen.append((i, int(info["nfe"][0]))))
    assert seen == [(i, 2 * (i + 1)) for i in range(N)]                   # called once per step, after counting the cost


def test_timesteps_and_budgets_of_the_test_blocks():
    """scripts/make_test_blocks.py computes N from the timesteps of the samplers: they must be those of diffusers."""
    import sys
    from pathlib import Path
    from diffusers import DDIMScheduler, DPMSolverMultistepScheduler
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import make_test_blocks as M
    kw = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    ddim = DDIMScheduler(**kw, clip_sample=False, set_alpha_to_one=False, steps_offset=1)
    dpm = DPMSolverMultistepScheduler(**kw)
    for N in range(8, 51):
        for name, sched in (("ddim", ddim), ("dpm", dpm)):
            sched.set_timesteps(N)
            assert np.array_equal(sched.timesteps.numpy(), M.timesteps(N, name)), (name, N)
    cfg, early = {"policy": "cfg", "gamma": 7.5}, {"policy": "window", "gamma": 11, "pos": "early", "p": 0.5}
    assert [M.fixed_steps(cfg, b, "ddim") for b in (20, 38, 50)] == [10, 19, 25]
    assert [M.fixed_steps(early, b, "ddim") for b in (20, 38, 50)] == [13, 25, 33]
    interval = {"policy": "timestep_window", "gamma": 11, "t_on": 812, "t_off": 72}
    assert [M.fixed_steps(interval, b, "ddim") for b in (20, 38, 50)] == [11, 21, 29]


def test_affordable_steps_of_adaptive_policies():
    """The share of guided steps depends on N: the steps for a budget come from the measured costs, not from one cost per step."""
    cost = {12: 22.1, 29: 48.2}                                           # 1.84 evaluations per step at N = 12, 1.66 at N = 29
    assert policies.affordable_steps(cost, 22) == 12 and policies.affordable_steps(cost, 48) == 29
    assert policies.affordable_steps(cost, 20) == 11                      # below the first one: 11 x 1.84 = 20.3
    assert policies.affordable_steps(cost, 50) == 30                      # above the last one: 30 x 1.66 = 49.9
    assert policies.affordable_steps({"12": 22.1, "29": 48.2}, 37) == 22  # between them: 22.1 + 10 x 1.535 = 37.5
    assert policies.affordable_steps({10: 20.0}, 20) == 10


def test_switch_on_statistic():
    """stat="G" decides on |eps(y) - eps(0)|^2 / n instead of the difference of the squared norms."""
    policy = policies.AdaptivePolicy(7.5, log_beta=0, stat="G")           # threshold exp(0) = 1
    policy.start(2, np.arange(10)[::-1])
    rows = np.array([0, 1])
    sig = {"D": np.array([5.0, 0.0]), "cos": np.zeros(2), "G": np.array([0.2, 1.5])}
    assert policy.weights(0, rows, sig).tolist() == [1.0, 7.5]            # only the second image has G >= 1
    assert policy.onset.tolist() == [-1, 0]
