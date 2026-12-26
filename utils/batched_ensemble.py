import torch
import torch.nn.functional as F


class BatchedEnsemble:
    """Stacked batched-matmul evaluator for homogeneous dynamics-ensembles-rl MLPs.

    Runs all M ensemble members in parallel with `torch.bmm`, precomputes input
    reciprocal scales, uses fused `F.silu` for swish, and slices only the mean
    head on probabilistic models to avoid unused logvar/softplus/exp ops.
    """

    def __init__(self, models, device):
        self.models = list(models)
        self.num_models = len(self.models)
        self.device = torch.device(device)
        self.s_dim = int(self.models[0].nn.s_dim)
        self.a_dim = int(self.models[0].nn.a_dim)
        self.transform_out = bool(self.models[0].nn.transform_out)

        act = self.models[0].nn.activation_fn
        act_name = getattr(act, "__name__", "")
        if act_name == "swish":
            self.act_fn = F.silu
        elif act is torch.relu or act_name == "relu":
            self.act_fn = F.relu
        else:
            self.act_fn = act

        num_layers = len(self.models[0].nn.layers)
        self.weights = []
        self.biases = []
        for layer_idx in range(num_layers):
            is_last = layer_idx == num_layers - 1
            ws = []
            bs = []
            for m in self.models:
                layer = m.nn.layers[layer_idx]
                w = layer.weight.detach()  # (out, in)
                b = layer.bias.detach()    # (out,)
                if is_last and w.shape[0] == 2 * self.s_dim:
                    w = w[: self.s_dim]
                    b = b[: self.s_dim]
                ws.append(w.t().contiguous())
                bs.append(b)
            self.weights.append(torch.stack(ws, dim=0).to(self.device))
            self.biases.append(torch.stack(bs, dim=0).unsqueeze(1).to(self.device))

        def _stack_attr(name, dtype=torch.float32):
            tensors = []
            for m in self.models:
                val = getattr(m.nn, name)
                t = val.detach() if isinstance(val, torch.Tensor) else torch.as_tensor(val)
                tensors.append(t.to(device=self.device, dtype=dtype))
            return torch.stack(tensors, dim=0).unsqueeze(1)  # (M, 1, dim)

        self.s_shift = _stack_attr("s_shift")
        self.s_inv_scale = 1.0 / (_stack_attr("s_scale") + 1e-8)
        self.a_shift = _stack_attr("a_shift")
        self.a_inv_scale = 1.0 / (_stack_attr("a_scale") + 1e-8)
        self.out_shift = _stack_attr("out_shift")
        self.out_scale_eps = _stack_attr("out_scale") + 1e-8
        self.mask = _stack_attr("mask", dtype=torch.float32)

    @classmethod
    def try_build(cls, models, device):
        """Return BatchedEnsemble if all models share a compatible DynamicsNN layout, else None."""
        if not models:
            return None
        try:
            ref_nn = models[0].nn
            ref_layers = ref_nn.layers
            ref_shapes = [(layer.weight.shape, layer.bias.shape) for layer in ref_layers]
            ref_act = ref_nn.activation_fn
            ref_transform = bool(ref_nn.transform_out)
            for m in models:
                nn = m.nn
                if len(nn.layers) != len(ref_layers):
                    return None
                if [(layer.weight.shape, layer.bias.shape) for layer in nn.layers] != ref_shapes:
                    return None
                if nn.activation_fn is not ref_act or bool(nn.transform_out) != ref_transform:
                    return None
                for attr in ("s_shift", "s_scale", "a_shift", "a_scale", "out_shift", "out_scale", "mask"):
                    if not hasattr(nn, attr):
                        return None
            return cls(models, device)
        except Exception:
            return None

    @torch.no_grad()
    def predict_means_per_model(self, s, a):
        """Predict next-state means when each model has its own batch: s=(M, B, s_dim), a=(M, B, a_dim)."""
        s_in = (s - self.s_shift) * self.s_inv_scale
        a_in = (a - self.a_shift) * self.a_inv_scale
        h = torch.cat([s_in, a_in], dim=-1)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = self.act_fn(torch.bmm(h, w) + b)
        mean = torch.bmm(h, self.weights[-1]) + self.biases[-1]
        if self.transform_out:
            mean = mean * self.out_scale_eps + self.out_shift
            mean = mean * self.mask + s
        return mean

    @torch.no_grad()
    def predict_means_shared(self, s, a):
        """Predict next-state means of all M models on shared inputs: s=(B, s_dim), a=(B, a_dim) -> (M, B, s_dim)."""
        s_exp = s.unsqueeze(0).expand(self.num_models, -1, -1)
        a_exp = a.unsqueeze(0).expand(self.num_models, -1, -1)
        return self.predict_means_per_model(s_exp, a_exp)
