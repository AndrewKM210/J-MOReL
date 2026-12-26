"""
Adapted from https://github.com/aravindr93/mjrl/tree/v2/projects/morel
Wrapper around a gym or gymnasium env that provides convenience functions.
Prefers legacy `gym` (e.g. Hopper-v2 with mujoco_py) when available, and falls
back cleanly to `gymnasium` (mapping *-v2 -> *-v4 with native mujoco) when
legacy `gym`/`mujoco_py` is not installed (e.g. Google Colab or Apple Silicon).
"""

import numpy as np

try:
    import gym as _legacy_gym
except ImportError:
    _legacy_gym = None

try:
    import gymnasium as _gymnasium
except ImportError:
    _gymnasium = None


class EnvSpec(object):
    def __init__(self, obs_dim, act_dim, horizon):
        self.observation_dim = obs_dim
        self.action_dim = act_dim
        self.horizon = horizon


def _make_env(env_spec, env_kwargs=None):
    kwargs = env_kwargs or {}
    if isinstance(env_spec, str):
        if _legacy_gym is not None:
            try:
                return _legacy_gym.make(env_spec, **kwargs), False
            except Exception as legacy_err:
                if _gymnasium is None:
                    raise legacy_err
        if _gymnasium is not None:
            candidates = [env_spec]
            if env_spec.endswith("-v2"):
                candidates.append(env_spec[:-3] + "-v4")
            last_err = None
            for cand in candidates:
                try:
                    env = _gymnasium.make(cand, **kwargs)
                    if cand != env_spec:
                        print(f"[GymEnv] Legacy {env_spec} unavailable; using gymnasium '{cand}'")
                    return env, True
                except Exception as err:
                    last_err = err
            raise last_err
        raise ImportError("Neither `gym` nor `gymnasium` is installed.")
    if _legacy_gym is not None and isinstance(env_spec, _legacy_gym.Env):
        return env_spec, False
    if _gymnasium is not None and isinstance(env_spec, _gymnasium.Env):
        return env_spec, True
    if callable(env_spec):
        env = env_spec(**kwargs)
        is_gymnasium = _gymnasium is not None and isinstance(env, _gymnasium.Env)
        return env, is_gymnasium
    raise AttributeError(f"Unsupported environment format: {type(env_spec)}")


class GymEnv(object):
    def __init__(self, env, env_kwargs=None, obs_dim=None, *args, **kwargs):
        env, is_gymnasium = _make_env(env, env_kwargs=env_kwargs)
        self.env = env
        self._is_gymnasium = is_gymnasium
        self._pending_seed = None
        self._last_obs = None
        self.env_id = env.spec.id

        try:
            self._horizon = env.spec.max_episode_steps
        except AttributeError:
            self._horizon = env.spec._horizon

        unwrapped = getattr(self.env, "unwrapped", getattr(self.env, "env", self.env))
        try:
            self._action_dim = unwrapped.action_dim
        except AttributeError:
            self._action_dim = self.env.action_space.shape[0]

        if obs_dim is None:
            try:
                self._observation_dim = unwrapped.obs_dim
            except AttributeError:
                self._observation_dim = self.env.observation_space.shape[0]
        else:
            self._observation_dim = obs_dim

        # Specs
        self.spec = EnvSpec(self._observation_dim, self._action_dim, self._horizon)

        # velocity start index
        if "hopper" in self.env_id.lower():
            self.v_idx = 5
            self.v_idx_end = None
        elif "halfcheetah" in self.env_id.lower():
            self.v_idx = 8
            self.v_idx_end = None
        elif "walker" in self.env_id.lower():
            self.v_idx = 8
            self.v_idx_end = None
        elif "ant" in self.env_id.lower():
            self.v_idx = 13
            self.v_idx_end = 28
        else:
            self.v_idx = None
            self.v_idx_end = None

    @property
    def action_dim(self):
        return self._action_dim

    @property
    def observation_dim(self):
        return self._observation_dim

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def horizon(self):
        return self._horizon

    def reset(self, seed=None):
        if self._is_gymnasium:
            use_seed = seed if seed is not None else self._pending_seed
            self._pending_seed = None
            obs, _ = self.env.reset(seed=use_seed) if use_seed is not None else self.env.reset()
            self._last_obs = np.asarray(obs, dtype=np.float32)
            return self._last_obs
        try:
            self.env._elapsed_steps = 0
            obs = self.env.env.reset_model(seed=seed)
        except Exception:
            if seed is not None:
                self.set_seed(seed)
            obs = self.env.reset()
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return self._last_obs

    def reset_model(self, seed=None):
        # overloading for legacy code
        return self.reset(seed)

    def step(self, action):
        action = np.asarray(action, dtype=self.action_space.dtype).clip(self.action_space.low, self.action_space.high)
        if self._is_gymnasium:
            obs, cum_reward, terminated, truncated, ifo = self.env.step(action)
            done = bool(terminated or truncated)
        else:
            obs, cum_reward, done, ifo = self.env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return self._last_obs, float(cum_reward), done, ifo

    def render(self):
        try:
            self.env.env.mujoco_render_frames = True
            self.env.env.mj_render()
        except Exception:
            self.env.render()

    def set_seed(self, seed=123):
        if self._is_gymnasium:
            self._pending_seed = int(seed)
            return
        try:
            self.env.seed(seed)
        except AttributeError:
            self.env._seed(seed)

    def get_obs(self):
        unwrapped = getattr(self.env, "unwrapped", getattr(self.env, "env", self.env))
        if hasattr(unwrapped, "_get_obs"):
            return np.asarray(unwrapped._get_obs(), dtype=np.float32)
        return self._last_obs

    def get_env_infos(self):
        try:
            return self.env.env.get_env_infos()
        except Exception:
            return {}

    # ===========================================
    # Trajectory optimization related
    # Envs should support these functions in case of trajopt

    def get_env_state(self):
        try:
            return self.env.env.get_env_state()
        except Exception:
            raise NotImplementedError

    def set_env_state(self, state_dict):
        try:
            self.env.env.set_env_state(state_dict)
        except Exception:
            raise NotImplementedError

    def real_env_step(self, bool_val):
        try:
            self.env.env.real_step = bool_val
        except Exception:
            raise NotImplementedError

    # ===========================================

    def visualize_policy(self, policy, horizon=1000, num_episodes=1, mode="exploration"):
        try:
            self.env.env.visualize_policy(policy, horizon, num_episodes, mode)
        except Exception:
            for ep in range(num_episodes):
                o = self.reset()
                d = False
                t = 0
                score = 0.0
                while t < horizon and d is False:
                    a = policy.get_action(o)[0] if mode == "exploration" else policy.get_action(o)[1]["evaluation"]
                    o, r, d, _ = self.step(a)
                    score = score + r
                    self.render()
                    t = t + 1
                print("Episode score = %f" % score)
