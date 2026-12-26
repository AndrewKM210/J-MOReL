"""Convert msc_thesis ProbabilisticWorldModel pickles to dynamics-ensembles-rl / J-MOReL format.

Handles both scaled (`_v02av02.pickle`) and unscaled (`_unscaled.pickle`) ensembles:
for scaled ensembles, dividing `s_shift`, `s_scale`, `out_shift`, `out_scale` by `obs_mask`
yields a mathematically identical unscaled-input ensemble (up to the 1e-8 normalization epsilon)
without modifying any linear layer weights or retraining.

Requires only PyTorch, NumPy, and `dynamics-ensembles-rl` (no gym, mujoco_py, or d4rl).
"""

import argparse
import io
import os
import pickle
import sys
import types
import numpy as np
import torch


class _StubBase:
    """Generic placeholder to unpickle legacy msc_thesis classes without importing mjrl/gym."""

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _StubModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


def _stub_swish(x):
    return x * torch.sigmoid(x)


class _LegacyCPUUnpickler(pickle.Unpickler):
    """Safely unpickle CUDA-saved msc_thesis pickles on CPU without mjrl/gym/scipy."""

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        if module == "mjrl.algos.mbrl.probabilistic_nn":
            if name == "ProbabilisticWorldModel":
                return type("LegacyProbabilisticWorldModel", (_StubBase,), {})
            if name == "ProbabilisticNN":
                return type("LegacyProbabilisticNN", (_StubModule,), {})
            if name == "swish":
                return _stub_swish
        return super().find_class(module, name)


def _to_cpu_tensor(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float()
    return torch.tensor(x, dtype=torch.float32)


def _to_cpu_bool_tensor(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().bool()
    return torch.tensor(x, dtype=torch.bool)


def _legacy_forward_unscaled(old_nn, s_np, a_np, obs_mask):
    """Reference forward pass of the legacy scaled model evaluated in unscaled space."""
    s = torch.tensor(s_np * obs_mask, dtype=torch.float32)
    a = torch.tensor(a_np, dtype=torch.float32)
    s_shift = _to_cpu_tensor(old_nn.s_shift)
    s_scale = _to_cpu_tensor(old_nn.s_scale)
    a_shift = _to_cpu_tensor(old_nn.a_shift)
    a_scale = _to_cpu_tensor(old_nn.a_scale)
    out_shift = _to_cpu_tensor(old_nn.out_shift)
    out_scale = _to_cpu_tensor(old_nn.out_scale)
    mask = _to_cpu_bool_tensor(old_nn.mask)

    with torch.no_grad():
        s_in = (s - s_shift) / (s_scale + 1e-8)
        a_in = (a - a_shift) / (a_scale + 1e-8)
        out = torch.cat([s_in, a_in], dim=-1)
        for i in range(len(old_nn.layers) - 1):
            out = old_nn.layers[i](out)
            out = old_nn.nonlinearity(out)
        out = old_nn.layers[-1](out)
        mean = out[..., : old_nn.out_dim // 2]
        mean = mean * (out_scale + 1e-8) + out_shift
        mean = mean * mask + s
    return mean.numpy() / obs_mask


def convert_ensemble(input_path, output_path, device="cpu", verify_dataset=None, tol=1e-4):
    from models.probabilistic_model import ProbabilisticModel

    with open(input_path, "rb") as f:
        loaded = _LegacyCPUUnpickler(f).load()

    assert isinstance(loaded, tuple) and len(loaded) == 2, (
        f"Expected (models, metadata) tuple in {input_path}, got {type(loaded)}"
    )
    old_models, old_meta = loaded
    obs_mask = np.array(old_meta.get("obs_mask", np.ones(old_models[0].state_dim)), dtype=np.float64)
    obs_mask_t = torch.tensor(obs_mask, dtype=torch.float32)

    new_models = []
    for idx, old_m in enumerate(old_models):
        old_nn = old_m.nn
        s_dim = int(old_nn.state_dim)
        a_dim = int(old_nn.act_dim)
        hidden_size = tuple(old_nn.hidden_size)
        act_name = "swish" if getattr(old_nn, "nonlinearity", None) is _stub_swish else "relu"

        new_m = ProbabilisticModel(
            s_dim=s_dim,
            a_dim=a_dim,
            hidden_size=hidden_size,
            activation_fn=act_name,
            seed=int(old_meta.get("base_seed", 123)) + idx,
            device=device,
            probabilistic=True,
            id=int(getattr(old_m, "id", idx)),
        )

        # Copy all learned linear layers and logvar bounds exactly
        with torch.no_grad():
            assert len(new_m.nn.layers) == len(old_nn.layers), (
                f"Layer count mismatch: {len(new_m.nn.layers)} vs {len(old_nn.layers)}"
            )
            for new_layer, old_layer in zip(new_m.nn.layers, old_nn.layers):
                new_layer.weight.copy_(old_layer.weight.detach().cpu())
                new_layer.bias.copy_(old_layer.bias.detach().cpu())
            new_m.nn.max_logvar.copy_(old_nn.max_logvar.detach().cpu())
            new_m.nn.min_logvar.copy_(old_nn.min_logvar.detach().cpu())
            if hasattr(old_nn, "inputs_mu"):
                new_m.nn.inputs_mu.copy_(old_nn.inputs_mu.detach().cpu())
            if hasattr(old_nn, "inputs_sigma"):
                new_m.nn.inputs_sigma.copy_(old_nn.inputs_sigma.detach().cpu())

        # Unscale state input/output transforms by obs_mask (exact linear identity)
        new_m.nn.s_shift = _to_cpu_tensor(old_nn.s_shift) / obs_mask_t
        new_m.nn.s_scale = _to_cpu_tensor(old_nn.s_scale) / obs_mask_t
        new_m.nn.a_shift = _to_cpu_tensor(old_nn.a_shift)
        new_m.nn.a_scale = _to_cpu_tensor(old_nn.a_scale)
        new_m.nn.out_shift = _to_cpu_tensor(old_nn.out_shift) / obs_mask_t
        new_m.nn.out_scale = _to_cpu_tensor(old_nn.out_scale) / obs_mask_t
        new_m.nn.mask = _to_cpu_bool_tensor(old_nn.mask)
        new_m.nn.transform_out = True
        new_m.nn.eval()

        # Preserve holdout indices on CPU (clone to drop oversized parent Storage from randperm slices!)
        holdout_idx = getattr(old_m, "holdout_idx", None)
        if isinstance(holdout_idx, torch.Tensor):
            holdout_idx = holdout_idx.detach().cpu().clone()
        new_m.set_holdout_idx(holdout_idx)
        new_m.to(device)
        new_models.append(new_m)

    # Verify numerical equivalence across all ensemble members
    if verify_dataset is not None:
        with open(verify_dataset, "rb") as f:
            ds_paths, _ = pickle.load(f)
        s_test = np.concatenate([p["observations"][:-1] for p in ds_paths])[:2048]
        a_test = np.concatenate([p["actions"][:-1] for p in ds_paths])[:2048]
    else:
        rng = np.random.default_rng(0)
        s_test = rng.normal(0.0, 1.0, size=(512, new_models[0].nn.s_dim)).astype(np.float32)
        a_test = rng.uniform(-1.0, 1.0, size=(512, new_models[0].nn.a_dim)).astype(np.float32)

    max_diff_all = 0.0
    for idx, (old_m, new_m) in enumerate(zip(old_models, new_models)):
        pred_ref = _legacy_forward_unscaled(old_m.nn, s_test, a_test, obs_mask)
        pred_new = new_m.predict_batched(s_test, a_test, batch_size=512)
        diff = float(np.max(np.abs(pred_ref - pred_new)))
        max_diff_all = max(max_diff_all, diff)
        assert diff < tol, f"Model {idx} conversion mismatch: max_abs_diff={diff:.3e} >= {tol}"

    # Build clean metadata (no obs_mask, since converted models operate in unscaled space)
    new_meta = {k: v for k, v in old_meta.items() if k != "obs_mask"}
    new_meta["converted_from"] = os.path.basename(input_path)
    new_meta["converted_from_obs_mask"] = obs_mask.tolist()
    new_meta["probabilistic"] = True
    new_meta["ensemble_size"] = len(new_models)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump((new_models, new_meta), f)

    print(
        f"Converted {input_path} -> {output_path} "
        f"({len(new_models)} models, dim={new_models[0].nn.s_dim}, max_abs_diff={max_diff_all:.3e})"
    )
    return max_diff_all


def main():
    parser = argparse.ArgumentParser(description="Convert msc_thesis ensemble pickle to J-MOReL format.")
    parser.add_argument("--input", "-i", required=True, help="Path to msc_thesis pmodel_*.pickle")
    parser.add_argument("--output", "-o", required=True, help="Output path for converted .pkl")
    parser.add_argument(
        "--dynamics_ensembles_path",
        default=None,
        help="Optional path to dynamics-ensembles-rl repo if not pip-installed",
    )
    parser.add_argument(
        "--verify_dataset",
        default=None,
        help="Optional unscaled dataset pickle to verify predictions on real transitions",
    )
    parser.add_argument("--device", default="cpu", help="Target device stored on converted models (default: cpu)")
    args = parser.parse_args()

    if args.dynamics_ensembles_path:
        sys.path.insert(0, os.path.abspath(args.dynamics_ensembles_path))

    convert_ensemble(args.input, args.output, device=args.device, verify_dataset=args.verify_dataset)


if __name__ == "__main__":
    main()
