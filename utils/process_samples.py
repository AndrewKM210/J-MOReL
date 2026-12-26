import numpy as np

try:
    from scipy.signal import lfilter as _lfilter
except ImportError:
    _lfilter = None


def compute_returns(paths, gamma):
    for path in paths:
        path["returns"] = discount_sum(path["rewards"], gamma)


def compute_advantages(paths, baseline, gamma, gae_lambda=None, normalize=False):
    # compute and store returns, advantages, and baseline
    if hasattr(baseline, "predict_paths"):
        baselines = baseline.predict_paths(paths)
    else:
        baselines = [baseline.predict(path) for path in paths]

    # standard mode
    if gae_lambda is None or gae_lambda < 0.0 or gae_lambda > 1.0:
        for path, b in zip(paths, baselines):
            path["baseline"] = b
            path["advantages"] = path["returns"] - b
        if normalize:
            alladv = np.concatenate([path["advantages"] for path in paths])
            mean_adv = alladv.mean()
            std_adv = alladv.std()
            for path in paths:
                path["advantages"] = (path["advantages"] - mean_adv) / (std_adv + 1e-8)
    # GAE mode
    else:
        for path, b in zip(paths, baselines):
            path["baseline"] = b
            if b.ndim == 1:
                b1 = np.append(b, 0.0 if path["terminated"] else b[-1])
            else:
                b1 = np.vstack((b, np.zeros(b.shape[1]) if path["terminated"] else b[-1]))
            td_deltas = path["rewards"] + gamma * b1[1:] - b1[:-1]
            path["advantages"] = discount_sum(td_deltas, gamma * gae_lambda)
        if normalize:
            alladv = np.concatenate([path["advantages"] for path in paths])
            mean_adv = alladv.mean()
            std_adv = alladv.std()
            for path in paths:
                path["advantages"] = (path["advantages"] - mean_adv) / (std_adv + 1e-8)


def discount_sum(x, gamma, terminal=0.0):
    x = np.asarray(x, dtype=np.float64)
    if _lfilter is not None and terminal == 0.0 and x.size > 0:
        return _lfilter([1.0], [1.0, -float(gamma)], x[::-1], axis=0)[::-1].copy()
    y = np.empty_like(x)
    run_sum = terminal
    for t in range(len(x) - 1, -1, -1):
        run_sum = x[t] + gamma * run_sum
        y[t] = run_sum
    return y