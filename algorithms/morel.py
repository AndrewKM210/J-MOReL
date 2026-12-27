import numpy as np
import torch
from scipy.stats import percentileofscore, scoreatpercentile
from tqdm import tqdm
from utils.batched_ensemble import BatchedEnsemble
from utils.scaling import scale_obs


class MOReL:
    def __init__(self, agent, ensemble, penalty, logger, device, terminate_on_trunc=False):
        self.device = device
        self.agent = agent
        self.ensemble = ensemble
        self.penalty = penalty
        self.terminate_on_trunc = terminate_on_trunc
        self.obs_scale = None
        self.disc_scale = None
        self.threshold = None
        self.logger = logger

    def set_scalers(self, obs_scale, disc_scale):
        self.obs_scale = obs_scale
        self.disc_scale = disc_scale

    def set_threshold(self, s, a, sp, pc=None, percentile=None, logger=None):
        if (pc is None or pc <= 0) and percentile is None:
            print("\nNo pessimism used")
            return None

        print("\nComputing disagreement between members of ensemble")
        delta = np.zeros(s.shape[0])
        delta_full = np.zeros(s.shape)
        losses = []
        n_models = len(self.ensemble)
        pairs = n_models * (n_models - 1) // 2
        with tqdm(total=pairs) as pbar:
            for idx_1, model_1 in enumerate(self.ensemble):
                pred_1 = model_1.predict_batched(s, a, batch_size=2048)
                losses.append(model_1.compute_loss_batched(s, a, sp, batch_size=2048))
                for idx_2, model_2 in enumerate(self.ensemble):
                    if idx_2 > idx_1:
                        pred_2 = model_2.predict_batched(s, a, batch_size=2048)
                        error = pred_1 - pred_2
                        if self.disc_scale is not None:
                            error = error * self.disc_scale
                        disagreement = np.linalg.norm(error, axis=-1)
                        delta = np.maximum(delta, disagreement)
                        delta_full = np.maximum(delta_full, np.abs(error))
                        pbar.update(1)

        if percentile is None:
            threshold = np.mean(delta) + pc * np.std(delta)
            percentile = percentileofscore(delta, threshold)
        else:
            print("Setting threshold with percentile")
            threshold = scoreatpercentile(delta, percentile)

        if logger is not None:
            pessimism_coef_max = (np.max(delta) - np.mean(delta)) / np.std(delta)
            logger.log("threshold", threshold)
            logger.log("pessimism_coef", pc)
            logger.log("percentile", percentile)
            logger.log("disc_mean", np.mean(delta))
            logger.log("disc_max", np.max(delta))
            logger.log("disc_std", np.std(delta))
            logger.log("beta_max", pessimism_coef_max)
            for i in range(len(losses)):
                logger.log(f"loss_{i}", losses[i])

        self.threshold = threshold

    def select_elite(self, s, a, sp, num_elite):
        if len(self.agent.ensemble) > num_elite and hasattr(self.agent.ensemble[0], "holdout_idx"):
            print(f"\nSelecting the best {num_elite} MLPs out of {len(self.agent.ensemble)}")
            val_losses = []
            if self.agent.ensemble[0].holdout_idx is not None:
                holdout_idx = self.agent.ensemble[0].holdout_idx
                if hasattr(holdout_idx, "cpu"):
                    holdout_idx = holdout_idx.cpu().numpy()
                s_val = s[holdout_idx]
                a_val = a[holdout_idx]
                sp_val = sp[holdout_idx]
                s = np.delete(s, holdout_idx, axis=0)
                a = np.delete(a, holdout_idx, axis=0)
                sp = np.delete(sp, holdout_idx, axis=0)
                for model in tqdm(self.agent.ensemble):
                    val_losses.append(model.compute_loss_batched(s_val, a_val, sp_val))
            else:
                for model in tqdm(self.agent.ensemble):
                    val_losses.append(model.compute_loss_batched(s, a, sp))
            best_idx = np.argsort(np.array(val_losses))
            self.agent.ensemble = [self.agent.ensemble[i] for i in best_idx[:num_elite]]
        elif len(self.agent.ensemble) > num_elite:
            self.agent.ensemble = self.agent.ensemble[:num_elite]
        self.ensemble = self.agent.ensemble
        return s, a, sp

    def _get_batched_ensemble(self):
        key = (tuple(id(m) for m in self.ensemble), str(self.device))
        cached = getattr(self, "_batched_ensemble_cache", None)
        if cached is None or cached[0] != key:
            self._batched_ensemble_cache = (key, BatchedEnsemble.try_build(self.ensemble, self.device))
        return self._batched_ensemble_cache[1]

    def penalize_trajectories(self, paths, paths_model):
        if self.penalty is None or len(self.ensemble) <= 1 or len(paths) == 0:
            return paths

        # Optimization:
        #  - Don't predict again with the model that generated the trajectory
        #  - Predict chunks of paths in parallel across models on GPU and transfer only 1D max disagreement
        paths_truncated = 0
        paths_model = np.array(paths_model)
        idxs = [0] + list(np.where(paths_model[:-1] != paths_model[1:])[0] + 1) + [len(paths)]
        model_ids = [int(paths_model[idx]) for idx in idxs[:-1]]
        if len(model_ids) == 0:
            return paths

        batched_ens = self._get_batched_ensemble()
        disc_scale_t = None
        if batched_ens is not None and self.disc_scale is not None:
            disc_scale_t = torch.as_tensor(self.disc_scale, dtype=torch.float32, device=batched_ens.device).view(
                1, 1, -1
            )

        for i in range(len(model_ids)):
            chunk = slice(idxs[i], idxs[i + 1])
            s = np.concatenate([p["observations"][:-1] for p in paths[chunk]])
            a = np.clip(np.concatenate([p["actions"][:-1] for p in paths[chunk]]), -1.0, 1.0)
            sp = np.concatenate([p["observations"][1:] for p in paths[chunk]])

            if batched_ens is not None:
                n_trans = s.shape[0]
                batch_size = 16384
                pred_err = np.empty(n_trans, dtype=np.float32)
                M = batched_ens.num_models
                with torch.no_grad():
                    for start in range(0, n_trans, batch_size):
                        end = min(start + batch_size, n_trans)
                        s_b = torch.as_tensor(s[start:end], dtype=torch.float32, device=batched_ens.device)
                        a_b = torch.as_tensor(a[start:end], dtype=torch.float32, device=batched_ens.device)
                        sp_b = torch.as_tensor(sp[start:end], dtype=torch.float32, device=batched_ens.device)
                        preds = batched_ens.predict_means_shared(s_b, a_b)  # (M, B, D)
                        preds[model_ids[i]] = sp_b
                        if disc_scale_t is not None:
                            preds = preds * disc_scale_t
                        err_b = torch.zeros(end - start, dtype=torch.float32, device=batched_ens.device)
                        for idx_1 in range(M):
                            for idx_2 in range(idx_1 + 1, M):
                                d = torch.linalg.norm(preds[idx_1] - preds[idx_2], dim=-1)
                                err_b = torch.maximum(err_b, d)
                        pred_err[start:end] = err_b.cpu().numpy()
            else:
                preds = []
                for idx, model in enumerate(self.ensemble):
                    preds.append(sp if idx == model_ids[i] else model.predict_batched(s, a, batch_size=4096))

                pred_err = np.zeros(s.shape[0])
                for idx_1 in range(len(self.ensemble)):
                    for idx_2 in range(len(self.ensemble)):
                        if idx_2 > idx_1:
                            error = preds[idx_1] - preds[idx_2]
                            if self.disc_scale is not None:
                                error = error * self.disc_scale
                            model_err = np.linalg.norm(error, axis=-1)
                            pred_err = np.maximum(pred_err, model_err)

            offset = 0
            for path in paths[chunk]:
                n_steps = path["observations"].shape[0] - 1
                path_err = pred_err[offset : offset + n_steps]
                offset += n_steps
                violations = np.where(path_err > self.threshold)[0]
                truncated = len(violations) > 0
                T = int(violations[0]) + 1 if truncated else path["observations"].shape[0]
                T = max(4, T)  # we don't want corner cases of very short truncation
                path["observations"] = path["observations"][:T]
                path["actions"] = path["actions"][:T]
                path["rewards"] = path["rewards"][:T]
                if truncated:
                    path["rewards"][-1] += self.penalty
                    paths_truncated += 1
                if self.terminate_on_trunc:
                    if truncated:
                        path["terminated"] = True
                else:
                    # Matches original Kidambi et al. (mjrl) MOReL & msc_thesis:
                    # keep terminated=False so GAE bootstraps V(s_T) and the
                    # truncation penalty stays purely `self.penalty` (not `self.penalty - V(s_T)`).
                    path["terminated"] = False
        self.logger.log("paths_truncated", paths_truncated)
        return paths

    def normalize_paths(self, paths, obs_scale):
        for i in range(len(paths)):
            paths[i]["observations"] = scale_obs(paths[i]["observations"], obs_scale)
        return paths

    def count_samples(self, paths):
        return np.concatenate([p["observations"] for p in paths]).shape[0]

    def train_step(self, n, init_states, gamma, gae_lambda, horizon=1e6):
        paths, paths_model = self.agent.sample_trajectories(n, init_states, self.obs_scale, horizon=horizon)
        self.logger.log("paths_init", len(paths))
        self.logger.log("samples_init", self.count_samples(paths))
        if self.threshold is not None:
            paths = self.penalize_trajectories(paths, paths_model)
        self.logger.log("samples_update", self.count_samples(paths))
        self.logger.log("paths_update", len(paths))
        paths = self.normalize_paths(paths, self.obs_scale)
        return self.agent.train_step(n, paths, gamma, gae_lambda)

    def _get_eval_envs(self, eval_rollouts):
        if eval_rollouts <= 1:
            return [self.agent.env]
        existing = getattr(self, "_eval_envs", None)
        if existing is None:
            existing = [self.agent.env]
            self._eval_envs = existing
        if len(existing) < eval_rollouts:
            env_id = getattr(self.agent.env, "env_id", None)
            if env_id is not None:
                from envs.gym_env import GymEnv

                base_seed = int(self.agent.seed) if self.agent.seed is not None else 123
                try:
                    for idx in range(len(existing), eval_rollouts):
                        env_i = GymEnv(env_id)
                        env_i.set_seed(base_seed + 1000 * idx)
                        existing.append(env_i)
                except Exception:
                    pass
        return existing[:eval_rollouts]

    def _eval_actions(self, obs_batch):
        scaled = scale_obs(obs_batch, self.obs_scale)
        policy = self.agent.policy
        with torch.no_grad():
            obs_t = torch.as_tensor(scaled, dtype=torch.float32, device=policy.device)
            mean = policy.forward(obs_t)
            if hasattr(policy, "log_actions"):
                if isinstance(policy.out_fn, str):
                    mean = torch.clamp(mean, min=-1, max=1)
                elif policy.out_fn is not None:
                    mean = policy.out_fn(mean * policy.weight)
            return mean.cpu().numpy()

    def close(self):
        for env in getattr(self, "_eval_envs", [])[1:]:
            try:
                env.env.close()
            except Exception:
                pass
        self._eval_envs = [self.agent.env]

    def eval(self, eval_rollouts):
        envs = self._get_eval_envs(eval_rollouts)
        horizon = self.agent.env.horizon
        if len(envs) == eval_rollouts and eval_rollouts > 1:
            obs = np.stack([np.asarray(e.reset(), dtype=np.float32) for e in envs], axis=0)
            returns = np.zeros(eval_rollouts, dtype=np.float64)
            active = np.ones(eval_rollouts, dtype=bool)
            for _ in range(horizon):
                active_idx = np.flatnonzero(active)
                if active_idx.size == 0:
                    break
                actions = self._eval_actions(obs[active_idx])
                for k, idx in enumerate(active_idx):
                    next_o, r, done, _ = envs[idx].step(actions[k])
                    obs[idx] = next_o
                    returns[idx] += r
                    if done:
                        active[idx] = False
            return float(np.mean(returns))

        returns = []
        for _ in range(eval_rollouts):
            o = np.asarray(self.agent.env.reset(), dtype=np.float32)
            p_return = 0.0
            t = 0
            done = False
            while t < horizon and not done:
                a = self._eval_actions(o.reshape(1, -1))[0]
                o, r, done, _ = self.agent.env.step(a)
                p_return += r
                t += 1
            returns.append(p_return)
        return float(np.mean(returns))
