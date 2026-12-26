import numpy as np

scale = 0.02
morel_mask = np.array([1, 1, 1, 1, 1, 1, 1, 1, scale, scale, scale, scale, scale, scale, scale, scale, scale])


def reward_fn(paths):
    obs = np.clip(paths["next_observations"], -100.0, 100.0)
    act = paths["actions"].clip(-1.0, 1.0)
    vel_x = obs[:, :, 8]
    power = np.square(act).sum(axis=-1)
    ctrl_cost = power
    rewards = vel_x - 0.1 * ctrl_cost
    paths["rewards"] = rewards if rewards.shape[0] > 1 else rewards.ravel()
    return paths


def termination_fn(paths):
    for path in paths:
        path["terminated"] = False
    return paths
