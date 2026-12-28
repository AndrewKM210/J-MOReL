"""Unit tests verifying core J-MOReL mathematical invariants and optimizations.

Runs locally on CPU with zero MuJoCo / gym dependency:
  pytest tests/test_jmorel.py -v
"""

import random
import types
import numpy as np
import pytest
import torch
import torch.nn as nn

from algorithms.morel import MOReL
from algorithms.npg import NPG
from baselines.mlp_baseline import MLPBaseline
from envs.gym_env import EnvSpec
from policies.gaussian_mlp import MLP
from reward_functions import gym_halfcheetah, gym_hopper, gym_walker
from train_morel import load_checkpoint, save_checkpoint
from utils.batched_ensemble import BatchedEnsemble
from utils.logger import Log
from utils.scaling import jacobian_scale, scale_obs


def swish(x):
    return x * torch.sigmoid(x)


class _DummyDynamicsNN(nn.Module):
    """Minimal DynamicsNN layout matching dynamics-ensembles-rl (deterministic or probabilistic)."""

    def __init__(self, s_dim, a_dim, hidden=(32, 32), probabilistic=True, activation="swish", seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.probabilistic = probabilistic
        self.transform_out = True
        self.activation_fn = swish if activation == "swish" else torch.relu
        out_dim = 2 * s_dim if probabilistic else s_dim

        dims = [s_dim + a_dim, *hidden, out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.s_shift = torch.randn(s_dim) * 0.2
        self.s_scale = torch.rand(s_dim) + 0.5
        self.a_shift = torch.randn(a_dim) * 0.1
        self.a_scale = torch.rand(a_dim) + 0.5
        self.out_shift = torch.randn(s_dim) * 0.05
        self.out_scale = torch.rand(s_dim) + 0.2
        self.mask = torch.ones(s_dim)

    def forward(self, s, a):
        s_in = (s - self.s_shift) / (self.s_scale + 1e-8)
        a_in = (a - self.a_shift) / (self.a_scale + 1e-8)
        h = torch.cat([s_in, a_in], dim=-1)
        for layer in self.layers[:-1]:
            h = self.activation_fn(layer(h))
        out = self.layers[-1](h)
        if self.probabilistic:
            mean = out[..., : self.s_dim]
            logvar = out[..., self.s_dim :]
            mean = (mean * (self.out_scale + 1e-8) + self.out_shift) * self.mask + s
            return mean, torch.exp(logvar)
        mean = (out * (self.out_scale + 1e-8) + self.out_shift) * self.mask + s
        return mean


class _DummyModel:
    def __init__(self, nn_module, device="cpu"):
        self.nn = nn_module
        self.device = torch.device(device)

    def forward(self, s, a):
        return self.nn(s, a)

    def predict_batched(self, s, a, batch_size=256):
        with torch.no_grad():
            s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
            a_t = torch.as_tensor(a, dtype=torch.float32, device=self.device)
            out = self.nn(s_t, a_t)
            if isinstance(out, tuple):
                out = out[0]
            return out.cpu().numpy()


# ---------------------------------------------------------------------------
# 1. Jacobian scaling tests
# ---------------------------------------------------------------------------
def test_jacobian_scale_recovers_physical_sensitivity_without_labels():
    """On a linear system f(s,a) = diag(g) @ s, jacobian_scale must recover 1/|g| exactly."""
    gains = torch.tensor([1.0, 1.0, 1.0, 50.0, 50.0, 100.0], dtype=torch.float32)

    class _LinearNN(nn.Module):
        def forward(self, s, a):
            return s * gains, torch.zeros_like(s)

    models = [_DummyModel(_LinearNN()) for _ in range(3)]
    rng = np.random.default_rng(42)
    s = rng.standard_normal((128, 6)).astype(np.float32)
    a = rng.standard_normal((128, 2)).astype(np.float32)

    c = jacobian_scale(models, s, a)
    expected = 1.0 / np.sqrt(gains.numpy() ** 2 + 1e-8)
    np.testing.assert_allclose(c, expected, rtol=1e-5, atol=1e-6)
    # Position weights (~1.0) vs velocity weights (0.02, 0.01) discovered with zero labels
    assert c[0] / c[3] == pytest.approx(50.0, rel=1e-4)
    assert c[0] / c[5] == pytest.approx(100.0, rel=1e-4)


def test_jacobian_scale_matches_autograd_jacobian_on_nonlinear_mlp():
    """Verify vmap(jacrev) matches explicit torch.autograd.functional.jacobian."""
    models = [_DummyModel(_DummyDynamicsNN(6, 3, probabilistic=True, seed=i)) for i in range(2)]
    rng = np.random.default_rng(7)
    s = rng.standard_normal((16, 6)).astype(np.float32)
    a = rng.standard_normal((16, 3)).astype(np.float32)

    c_fast = jacobian_scale(models, s, a)

    # Brute-force reference via autograd.functional.jacobian
    diags = []
    for m in models:
        for i in range(len(s)):
            si = torch.tensor(s[i], dtype=torch.float32)
            ai = torch.tensor(a[i], dtype=torch.float32)
            J = torch.autograd.functional.jacobian(
                lambda x: m.nn(x.unsqueeze(0), ai.unsqueeze(0))[0].squeeze(0), si
            )
            diags.append((J**2).sum(dim=-1).detach().numpy())
    c_ref = 1.0 / np.sqrt(np.mean(diags, axis=0) + 1e-8)
    np.testing.assert_allclose(c_fast, c_ref, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. BatchedEnsemble parity tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("probabilistic", [True, False])
@pytest.mark.parametrize("activation", ["swish", "relu"])
def test_batched_ensemble_matches_sequential_models(probabilistic, activation):
    s_dim, a_dim, M, B = 11, 3, 4, 32
    models = [
        _DummyModel(_DummyDynamicsNN(s_dim, a_dim, probabilistic=probabilistic, activation=activation, seed=i))
        for i in range(M)
    ]
    batched = BatchedEnsemble.try_build(models, device="cpu")
    assert batched is not None

    torch.manual_seed(99)
    s_shared = torch.randn(B, s_dim)
    a_shared = torch.randn(B, a_dim)
    out_shared = batched.predict_means_shared(s_shared, a_shared)
    for i, m in enumerate(models):
        ref = m.forward(s_shared, a_shared)
        if isinstance(ref, tuple):
            ref = ref[0]
        torch.testing.assert_close(out_shared[i], ref, rtol=1e-5, atol=1e-5)

    s_pm = torch.randn(M, B, s_dim)
    a_pm = torch.randn(M, B, a_dim)
    out_pm = batched.predict_means_per_model(s_pm, a_pm)
    for i, m in enumerate(models):
        ref = m.forward(s_pm[i], a_pm[i])
        if isinstance(ref, tuple):
            ref = ref[0]
        torch.testing.assert_close(out_pm[i], ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. NPG precomputed HVP parity test
# ---------------------------------------------------------------------------
def test_npg_build_hvp_eval_matches_direct_hvp():
    spec = EnvSpec(obs_dim=8, act_dim=3, horizon=100)
    policy = MLP(spec, hidden_sizes=(32, 32), seed=123)
    baseline = MLPBaseline(spec, hidden_sizes=(32, 32))
    agent = NPG(env=None, policy=policy, baseline=baseline, damping=1e-3, seed=123)

    torch.manual_seed(5)
    obs = torch.randn(64, 8)
    act = torch.randn(64, 3)
    hvp_fn = agent.build_Hvp_eval([obs, act], regu_coef=1e-3, device="cpu")
    n_params = policy.get_param_values().numel()

    for trial in range(3):
        v = torch.randn(n_params)
        fast = hvp_fn(v)
        ref = agent.HVP(obs, act, v, regu_coef=1e-3, device="cpu")
        torch.testing.assert_close(fast, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. MOReL truncation penalty & terminated=False GAE default test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("terminate_on_trunc", [False, True])
def test_morel_penalize_trajectories_truncation_and_terminated_flag(terminate_on_trunc):
    s_dim, a_dim = 4, 2
    # Model 0 advances s[0] by +1 each step (consistent with path sp);
    # Model 1 matches Model 0 for s[0] < 6.0 and diverges by +10.0 once s[0] >= 6.0.
    class _SplitModel:
        def __init__(self, shift):
            self.shift = shift
            self.device = torch.device("cpu")

        def predict_batched(self, s, a, batch_size=256):
            out = s.copy()
            out[:, 0] += 1.0
            high = s[:, 0] >= 6.0
            out[high] += self.shift
            return out

    ensemble = [_SplitModel(0.0), _SplitModel(10.0)]
    logger = Log()
    morel = MOReL(
        agent=None,
        ensemble=ensemble,
        penalty=-50.0,
        logger=logger,
        device="cpu",
        terminate_on_trunc=terminate_on_trunc,
    )
    morel.threshold = 1.0

    # s[t, 0] = t -> first violation at transition t = 6 -> truncated length T = 7
    obs = np.zeros((15, s_dim), dtype=np.float32)
    obs[:, 0] = np.arange(15, dtype=np.float32)
    path = {
        "observations": obs,
        "actions": np.zeros((15, a_dim), dtype=np.float32),
        "rewards": np.ones(15, dtype=np.float32),
        "terminated": False,
    }
    out = morel.penalize_trajectories([path], [0])
    assert out[0]["observations"].shape[0] == 7
    assert out[0]["rewards"][-1] == pytest.approx(1.0 - 50.0)
    assert out[0]["terminated"] is terminate_on_trunc


# ---------------------------------------------------------------------------
# 5. Checkpoint save / resume bit-exact parity test
# ---------------------------------------------------------------------------
def test_checkpoint_save_and_load_exact_parity(tmp_path):
    spec = EnvSpec(obs_dim=6, act_dim=2, horizon=50)
    policy = MLP(spec, hidden_sizes=(16, 16), seed=123)
    baseline = MLPBaseline(spec, hidden_sizes=(16, 16), reg_coef=1e-3)
    agent = types.SimpleNamespace(policy=policy, baseline=baseline, running_score=42.5, seed=777)
    morel = MOReL(agent=agent, ensemble=[], penalty=-30.0, logger=Log(), device="cpu")
    obs_scale = (np.arange(6, dtype=np.float32), np.ones(6, dtype=np.float32) * 2.0)
    disc_scale = np.linspace(0.1, 1.0, 6)
    morel.set_scalers(obs_scale, disc_scale)
    morel.threshold = 0.1234

    logger = Log()
    logger.log("train_score", 100.0)
    logger.step()

    random.seed(11)
    np.random.seed(22)
    torch.manual_seed(33)
    save_checkpoint(str(tmp_path), 49, agent, morel, logger, [10.0, 20.0], done=False)

    # Record expected next RNG draws immediately after save
    exp_py = random.random()
    exp_np = float(np.random.rand())
    exp_th = float(torch.rand(1).item())
    exp_params = policy.get_param_values().detach().clone()

    # Mutate everything
    policy.set_param_values(exp_params + 1.0)
    morel.threshold = -999.0
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    next_iter, evals, done = load_checkpoint(str(tmp_path / "checkpoint.pt"), agent, morel, logger, "cpu")
    assert next_iter == 50
    assert evals == [10.0, 20.0]
    assert done is False
    assert morel.threshold == pytest.approx(0.1234)
    torch.testing.assert_close(policy.get_param_values(), exp_params)
    assert random.random() == exp_py
    assert float(np.random.rand()) == exp_np
    assert float(torch.rand(1).item()) == exp_th


# ---------------------------------------------------------------------------
# 6. Vectorized reward & termination functions tests
# ---------------------------------------------------------------------------
def test_reward_and_termination_functions():
    # HalfCheetah: reward = vel_x - 0.1 * ||a||^2, never terminates
    hc_paths = {
        "next_observations": np.zeros((2, 10, 17), dtype=np.float32),
        "actions": np.ones((2, 10, 6), dtype=np.float32) * 0.5,
    }
    hc_paths["next_observations"][:, :, 8] = 4.0
    hc_out = gym_halfcheetah.reward_fn(hc_paths)
    expected_r = 4.0 - 0.1 * (6 * 0.25)
    np.testing.assert_allclose(hc_out["rewards"], expected_r, rtol=1e-5)

    # Hopper: terminates when height <= 0.7 or |angle| >= 0.2
    hop_obs = np.zeros((10, 11), dtype=np.float32)
    hop_obs[:, 0] = 1.2  # healthy height
    hop_obs[4, 0] = 0.5  # falls at step 4 -> length 5
    hop_path = {
        "observations": hop_obs,
        "actions": np.zeros((10, 3), dtype=np.float32),
        "rewards": np.ones(10, dtype=np.float32),
    }
    out_hop = gym_hopper.termination_fn([hop_path])
    assert out_hop[0]["terminated"] is True
    assert out_hop[0]["observations"].shape[0] == 5

    # Walker2d: terminates when height <= 0.8 or >= 2.0 or |angle| >= 1.0
    w_obs = np.zeros((10, 17), dtype=np.float32)
    w_obs[:, 0] = 1.25
    w_obs[6, 1] = 1.5  # angle violation at step 6 -> length 7
    w_path = {
        "observations": w_obs,
        "actions": np.zeros((10, 6), dtype=np.float32),
        "rewards": np.ones(10, dtype=np.float32),
    }
    out_w = gym_walker.termination_fn([w_path])
    assert out_w[0]["terminated"] is True
    assert out_w[0]["observations"].shape[0] == 7


def test_scale_obs_znorm_and_mask():
    obs = np.array([[2.0, 10.0], [4.0, 20.0]], dtype=np.float32)
    mean = np.array([3.0, 15.0], dtype=np.float32)
    mad = np.array([1.0, 5.0], dtype=np.float32)
    np.testing.assert_allclose(scale_obs(obs, (mean, mad)), [[-1.0, -1.0], [1.0, 1.0]])
    mask = np.array([1.0, 0.02], dtype=np.float32)
    np.testing.assert_allclose(scale_obs(obs, mask), [[2.0, 0.2], [4.0, 0.4]])
