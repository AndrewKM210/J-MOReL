import argparse
import io
import os
import pickle
import random
import shutil
import sys
import time as timer
from importlib import import_module
from os import environ
import numpy as np
import torch
from omegaconf import OmegaConf
from tabulate import tabulate
from algorithms.bc import BC
from algorithms.mb_npg import ModelBasedNPG
from algorithms.morel import MOReL
from baselines.mlp_baseline import MLPBaseline
from envs.gym_env import GymEnv
from policies.gaussian_mlp import MLP
from utils import utils
from utils.logger import Log
from utils.scaling import jacobian_scale, k_scale

ZNORM = "znorm"
MOREL = "morel"
NONE = "none"
SCALING_K = "k"
SCALING_JACOBIAN = "jacobian"

environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
environ["MKL_THREADING_LAYER"] = "GNU"

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_ensemble(ensemble_path, device):
    if os.path.isdir(ensemble_path) or str(ensemble_path).endswith(".safetensors"):
        from models.safetensors_io import load_ensemble_safetensors

        ensemble, metadata = load_ensemble_safetensors(ensemble_path, device=device)
    else:
        with open(ensemble_path, "rb") as f:
            loaded = _CPUUnpickler(f).load()
        if type(loaded) is tuple and len(loaded) == 2:
            ensemble, metadata = loaded
        elif isinstance(loaded, list):
            ensemble, metadata = loaded, {}
        else:
            raise ValueError(f"Unsupported ensemble format in {ensemble_path}: {type(loaded)}")
        for m in ensemble:
            m.to(device)
            m.device = device
            for attr in ("s_shift", "s_scale", "a_shift", "a_scale", "out_shift", "out_scale", "mask"):
                val = getattr(m.nn, attr, None)
                if isinstance(val, torch.Tensor):
                    setattr(m.nn, attr, val.to(device))
    if "obs_mask" in metadata.keys():  # for deprecated ensembles
        metadata.pop("obs_mask")
    for model in ensemble:
        model.nn.eval()
        for param in model.nn.parameters():
            param.requires_grad = False
    return ensemble, metadata


def load_dataset(data_path):
    with open(data_path, "rb") as f:
        dataset = pickle.load(f)
    assert type(dataset) is tuple, "Dataset must include metadata"
    (paths, dataset_metadata) = dataset
    dataset_name = dataset_metadata.get("env_name") or dataset_metadata.get("dataset", "unknown")
    return paths, dataset_name


def load_reward_module(reward_file):
    reward_module = None
    splits = reward_file.split("/")
    dirpath = "" if splits[0] == "" else os.path.dirname(os.path.abspath(__file__))
    for x in splits[:-1]:
        dirpath = dirpath + "/" + x
    filename = splits[-1].split(".")[0]
    sys.path.append(dirpath)
    reward_module = import_module(filename)
    assert callable(getattr(reward_module, "reward_fn", None)), "Reward module must have reward_fn"
    reward_fn = reward_module.reward_fn
    assert callable(getattr(reward_module, "termination_fn", None)), "Reward module must have termination_fn"
    termination_fn = reward_module.termination_fn
    assert hasattr(reward_module, "morel_mask"), "Reward module must have morel_mask"
    morel_mask = reward_module.morel_mask
    return reward_fn, termination_fn, morel_mask


def _atomic_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync_to_backup(output_dir, backup_dir):
    """Mirror checkpoint, config, log CSV, and final policy to backup_dir (e.g. Google Drive)."""
    if not backup_dir:
        return
    os.makedirs(backup_dir, exist_ok=True)
    for rel in ("checkpoint.pt", "config.yaml", "logs/log.csv", "final_policy.pickle"):
        src = os.path.join(output_dir, rel)
        if os.path.exists(src):
            _atomic_copy(src, os.path.join(backup_dir, rel))


def find_checkpoint(output_dir, backup_dir=None):
    for root in (output_dir, backup_dir):
        if root:
            cand = os.path.join(root, "checkpoint.pt")
            if os.path.exists(cand):
                return cand
    return None


def save_checkpoint(
    output_dir,
    outer_iter,
    agent,
    morel,
    logger,
    last_100_eval_scores,
    done=False,
    backup_dir=None,
):
    ckpt_path = os.path.join(output_dir, "checkpoint.pt")
    tmp_path = ckpt_path + ".tmp"
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    payload = {
        "outer_iter": int(outer_iter),
        "done": bool(done),
        "policy_params": agent.policy.get_param_values().detach().cpu(),
        "baseline_state_dict": {k: v.detach().cpu() for k, v in agent.baseline.model.state_dict().items()},
        "baseline_optimizer_state_dict": agent.baseline.optimizer.state_dict(),
        "obs_scale": morel.obs_scale,
        "disc_scale": morel.disc_scale,
        "threshold": morel.threshold,
        "agent_running_score": agent.running_score,
        "agent_seed": agent.seed,
        "logger_log": logger._log,
        "logger_step": logger._step,
        "last_100_eval_scores": list(last_100_eval_scores),
        "py_rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": cuda_rng,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    sync_to_backup(output_dir, backup_dir)


def load_checkpoint(ckpt_path, agent, morel, logger, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    morel.set_scalers(ckpt["obs_scale"], ckpt["disc_scale"])
    morel.threshold = ckpt["threshold"]
    agent.policy.to(device)
    agent.policy.set_param_values(ckpt["policy_params"].to(device))
    agent.baseline.model.load_state_dict(ckpt["baseline_state_dict"])
    agent.baseline.model.to(device)
    agent.baseline.optimizer.load_state_dict(ckpt["baseline_optimizer_state_dict"])
    for state in agent.baseline.optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    agent.running_score = ckpt["agent_running_score"]
    agent.seed = ckpt["agent_seed"]
    logger._log = ckpt["logger_log"]
    logger._step = ckpt["logger_step"]
    random.setstate(ckpt["py_rng_state"])
    np.random.set_state(ckpt["np_rng_state"])
    torch.set_rng_state(ckpt["torch_rng_state"])
    if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    return ckpt["outer_iter"] + 1, list(ckpt["last_100_eval_scores"]), bool(ckpt.get("done", False))


def train_morel(ensemble, paths, config):
    run_start = timer.time()
    logger = Log()
    utils.seed_torch(config.seed)

    init_states_buffer = [p["observations"][0] for p in paths]
    s = np.concatenate([p["observations"][:-1] for p in paths])
    a = np.concatenate([p["actions"][:-1] for p in paths])
    sp = np.concatenate([p["observations"][1:] for p in paths])

    # Create environment
    e = GymEnv(config.env_name)
    e.set_seed(config.seed)

    # Import reward function module
    print("Loading reward module", config.reward_file)
    reward_fn, termination_fn, morel_mask = load_reward_module(config.reward_file)

    # Create policy
    policy = MLP(
        e.spec,
        seed=config.seed,
        hidden_sizes=(64, 64),
        init_log_std=config.init_log_std,
        min_log_std=config.min_log_std,
        out_fn=None,
        out_fn_weight=1,
    )

    # Create baseline for NPG
    inp_dim = e.spec.observation_dim
    baseline = MLPBaseline(
        e.spec, reg_coef=1e-3, batch_size=256, epochs=1, learn_rate=1e-3, device=config.device, inp_dim=inp_dim
    )

    # Customize NPG params depending on observation normalization method
    step_size, npg_iters = (0.002, 25) if config.obs_scale == ZNORM else (0.02, 20)

    # Create MB-NPG agent
    agent = ModelBasedNPG(
        ensemble=ensemble,
        env=e,
        policy=policy,
        baseline=baseline,
        seed=config.seed,
        normalized_step_size=step_size,
        reward_fn=reward_fn,
        termination_fn=termination_fn,
        iters=npg_iters,
        damping=1e-3,
        logger=logger,
        device=config.device,
    )

    # Define MOReL
    morel = MOReL(
        agent,
        ensemble,
        config.penalty,
        logger,
        config.device,
        terminate_on_trunc=bool(config.get("terminate_on_trunc", False)),
    )
    s, a, sp = morel.select_elite(s, a, sp, num_elite=4)
    ensemble = morel.ensemble

    checkpoint_every = int(config.get("checkpoint_every", 50))
    backup_dir = config.get("backup_dir", None)
    resume = bool(config.get("resume", False))
    ckpt_path = find_checkpoint(config.output, backup_dir) if resume else None

    if ckpt_path is not None:
        print(f"\nResuming from checkpoint: {ckpt_path}")
        start_iter, last_100_eval_scores, is_done = load_checkpoint(
            ckpt_path, agent, morel, logger, config.device
        )
        config["threshold"] = float(morel.threshold) if morel.threshold is not None else morel.threshold
        if is_done or start_iter >= config.num_iter:
            print(f"Run already completed ({start_iter}/{config.num_iter} iters). Skipping.")
            sync_to_backup(config.output, backup_dir)
            return
        print(f"Restored state; continuing from iteration {start_iter}/{config.num_iter}")
        OmegaConf.save(config, config.output + "/config.yaml")
    else:
        # Compute disagreement scaling
        disc_scale = None
        if config.disc_scale == SCALING_JACOBIAN:
            print("\nComputing disagreement scaling mask")
            print("Using the variance of jacobian")
            disc_scale = jacobian_scale(ensemble, s, a)  # Scale disagreement with jacobian variance
        elif config.disc_scale == SCALING_K:
            print("\nComputing disagreement scaling mask")
            print("Using k: std(d_x)/std(d_v)")
            disc_scale = k_scale(ensemble, s, a, e)  # Scale disagreement with k
        elif config.disc_scale == MOREL:
            print("\nUsing MOReL disagreement scaling mask")
            disc_scale = morel_mask
        else:
            print("\nNot using a disagreement scaling mask")
            disc_scale = np.ones_like(s[0])
        print("Disagreement mask:\n", disc_scale)

        # Set observation scaling
        if config.obs_scale == ZNORM:
            print("\nUsing z-normalization observation mask")
            obs_scale = (np.mean(s, axis=0), np.mean(np.abs(s - np.mean(s, axis=0)), axis=0))
        elif config.obs_scale == MOREL:
            print("\nUsing MOReL observation mask")
            obs_scale = morel_mask
        else:
            print("\nNot using a observation scaling mask")
            obs_scale = None
        print("Observation mask:\n", obs_scale)
        morel.set_scalers(obs_scale, disc_scale)

        # Compute disagreement threshold
        disc_log = Log()
        morel.set_threshold(s, a, sp, config.pessimism_coef, config.percentile, disc_log)
        config["threshold"] = float(morel.threshold) if morel.threshold is not None else morel.threshold

        # Output statistics
        print("\nDisagreement statistics")
        disc_log.print_current_log(sort=False)

        # Print and save config
        print("\nExperiment configuration")
        print(tabulate(config.items()))
        OmegaConf.save(config, config.output + "/config.yaml")

        # Behavior cloning
        print("\nBehaviour cloning initialization")
        policy.to(config.device)
        bc_agent = BC(paths, policy, epochs=5, batch_size=256, loss_type="MSE", obs_scale=obs_scale)
        bc_agent.train()

        start_iter = 0
        last_100_eval_scores = []
        if checkpoint_every > 0:
            save_checkpoint(
                config.output, -1, agent, morel, logger, last_100_eval_scores, done=False, backup_dir=backup_dir
            )

    # Policy optimization loop
    avg_eval_score = 0
    agent.to(config.device)

    for outer_iter in range(start_iter, config.num_iter):
        print(f"\nPolicy optimization step {outer_iter}")

        # Sample initial states from full pool (do not overwrite init_states_buffer)
        buffer_rand_idx = np.random.choice(len(init_states_buffer), size=config.update_paths, replace=True).tolist()
        init_states = [init_states_buffer[idx] for idx in buffer_rand_idx]

        # Update policy
        train_stats = morel.train_step(
            len(init_states), init_states, gamma=0.999, gae_lambda=0.97, horizon=config.horizon
        )
        logger.log("train_score", train_stats[0])

        # Evaluate performance
        do_eval = config.track_eval or outer_iter % 50 == 0 or outer_iter <= 1 or outer_iter >= config.num_iter - 101
        if config.eval_rollouts > 0 and do_eval:
            agent.policy.to("cpu")
            eval_score = morel.eval(config.eval_rollouts)
            agent.policy.to(config.device)
            logger.log("eval_score", eval_score)
            last_100_eval_scores.append(eval_score)
            if len(last_100_eval_scores) > 100:
                last_100_eval_scores = last_100_eval_scores[1:]
            avg_eval_score = np.average(last_100_eval_scores)
            logger.log("avg_eval_score", avg_eval_score)
        else:
            eval_score = -1e8

        logger.step()
        logger.print_current_log()
        logger.save(config.output + "/logs/log.csv")

        if checkpoint_every > 0 and (outer_iter + 1) % checkpoint_every == 0:
            print(f"Saving checkpoint at iteration {outer_iter}...")
            save_checkpoint(
                config.output,
                outer_iter,
                agent,
                morel,
                logger,
                last_100_eval_scores,
                done=False,
                backup_dir=backup_dir,
            )

    # Save policy
    policy_path = config.output + "/final_policy.pickle"
    print("\nSaving policy to", policy_path)
    with open(policy_path, "wb") as f:
        pickle.dump(agent.policy, f)

    morel.close()

    if checkpoint_every > 0 or backup_dir:
        save_checkpoint(
            config.output,
            config.num_iter - 1,
            agent,
            morel,
            logger,
            last_100_eval_scores,
            done=True,
            backup_dir=backup_dir,
        )

    run_end = timer.time()
    run_time = run_end - run_start
    logger.log("run_time", run_time)
    print(f"\nRun time: {int(run_time / 3600)}h {int(run_time / 60 % 60)}m {int(run_time % 60)}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model based policy optimization.")
    parser.add_argument("--config", "-c", type=str, required=True, help="path to config file with exp params")
    parser.add_argument("--data_path", type=str, required=True, help="path to dataset")
    parser.add_argument("--ensemble_path", type=str, required=True, help="path to trained ensemble")
    parser.add_argument("--output", "-o", type=str, required=True, help="location to store results")
    parser.add_argument("--pessimism_coef", type=float, help="controls the USAD threshold")
    parser.add_argument("--percentile", default=None, type=float, help="percentile of data accepted by USAD")
    parser.add_argument(
        "--obs_scale",
        type=str,
        choices=[ZNORM, MOREL, NONE],
        default=ZNORM,
        help="normalize observations",
    )
    parser.add_argument(
        "--disc_scale",
        type=str,
        choices=[SCALING_JACOBIAN, SCALING_K, MOREL, NONE],
        default=SCALING_JACOBIAN,
        help="scale disagreements",
    )
    parser.add_argument("--track_eval", action="store_true", help="always track eval_score")
    parser.add_argument(
        "--params", type=str, nargs="+", default=None, help="replaces config file parameters, format: param=value"
    )
    parser.add_argument("--seed", type=int, default=123, help="seed for reproducibility")
    parser.add_argument(
        "--checkpoint_every", type=int, default=50, help="save checkpoint every N iterations (0 to disable)"
    )
    parser.add_argument(
        "--backup_dir", type=str, default=None, help="optional persistent dir (e.g. Google Drive) to mirror outputs"
    )
    parser.add_argument(
        "--resume", action="store_true", help="resume from checkpoint.pt in --output or --backup_dir if present"
    )
    parser.add_argument(
        "--terminate_on_trunc",
        action="store_true",
        help="mark truncated/fallen paths terminated=True in GAE (default False matches original MOReL & msc_thesis)",
    )

    # Unpack args and config
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    args_dict = {k: v for k, v in vars(args).items() if v is not None and k != "override"}
    args_config = OmegaConf.create(args_dict)
    config = OmegaConf.merge(config, args_config)
    if args.percentile is None:
        config.percentile = None
    utils.create_output_dir(config.output)

    # Parse additional arguments
    if args.params is not None:
        config = utils.parse_params(args.params, config)

    # Load ensemble
    print("Loading ensemble", config.ensemble_path)
    ensemble, metadata = load_ensemble(config.ensemble_path, config.device)
    print("\nEnsemble metadata")
    print(tabulate(metadata.items()))

    # Load dataset
    print(f"\nLoading dataset {config.data_path}\n")
    paths, dataset_name = load_dataset(args.data_path)
    config["dataset_name"] = dataset_name

    train_morel(ensemble, paths, config)
