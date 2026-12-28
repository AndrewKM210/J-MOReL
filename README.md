# J-MOReL: Balancing Ensemble Disagreement in Offline MBRL

> **Frozen Paper Repository** — This repository is frozen to reproduce the exact experiments and results reported in our paper (*Balancing Ensemble Disagreement in Offline Model-Based Reinforcement Learning*, Mackay, Hollenstein, and Piater) and MSc thesis ([ULB Innsbruck](https://ulb-dok.uibk.ac.at/ulbtirolhs/content/titleinfo/12445583)). Future modernized development (e.g., Gymnasium-native / refactored codebase) will be maintained in a separate repository.

## Overview

This repository provides a clean, modular reimplementation and extension of **MOReL** (Kidambi et al., NeurIPS 2020) on the D4RL MuJoCo locomotion benchmarks (`HalfCheetah`, `Hopper`, `Walker2d`). In addition to upgrading the dynamics model to the probabilistic elite ensemble setup of PETS/MBPO/MOPO/COMBO (**Var-MOReL**), it decouples policy observation normalization from per-coordinate ensemble disagreement scaling:

- **Per-dimension state normalization (`--obs_scale znorm`)**: Normalizes all policy input states using dataset mean and mean absolute deviation (MAD), paired with adjusted NPG update settings (`normalized_step_size=0.002`, `25` CG iterations).
- **Supervised $k$-scaling (`--disc_scale k`, K-MOReL)**: Scales velocity disagreement coordinates by $k = \sigma_{dx}/\sigma_{dv}$.
- **Automatic Jacobian scaling (`--disc_scale jacobian`, J-MOReL)**: Computes domain-agnostic per-coordinate sensitivity weights $c_m = (\operatorname{mean}\operatorname{diag}(J J^\top) + \epsilon)^{-1/2}$ in raw, unscaled state space without requiring labeled velocity indices.
- **Performance & reproducibility utilities**: GPU-batched ensemble rollouts (`utils/batched_ensemble.py`), precomputed NPG HVP, atomic checkpointing & resumption (`--resume`), multi-GPU sweep runner (`vast_runner.py`), and live HTTP progress monitor (`monitor_server.py`). See [docs/optimization_report.md](docs/optimization_report.md) for measured speedups and VRAM reductions.

## Verified 12-Task D4RL-v0 Results (10 Seeds, OpenAI Gym `-v2`)

Every run uses an independently trained `4`-elite (`7` trained) Var-$\mathcal{M}$ ensemble per seed (`123, 246, ..., 1230`) and a single locked pessimism coefficient $\beta$ across all `10` seeds.

| Dataset | Environment | K-MOReL | J-MOReL ($\beta$) | Var-MOReL | COMBO | MOReL | MOPO |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| random | HalfCheetah | 43.0 ± 3.0 | 41.5 ± 1.9 (`35`) | **45.3 ± 3.1** | 38.8 ± 3.7 | 25.6 | 35.4 ± 2.5 |
| random | Hopper | 33.0 ± 13.0 | 30.8 ± 15.1 (`75`) | 25.6 ± 17.8 | 17.9 ± 1.4 | **53.6** | 11.7 ± 0.4 |
| random | Walker2d | 31.4 ± 10.9 | 27.4 ± 13.3 (`7.5`) | 8.8 ± 5.4 | 7.0 ± 3.6 | **37.3** | 13.6 ± 2.6 |
| med-replay | HalfCheetah | 57.8 ± 1.9 | **58.1 ± 2.0** (`25`) | 54.0 ± 2.0 | 55.1 ± 1.0 | 40.2 | 53.1 ± 2.0 |
| med-replay | Hopper | 90.7 ± 23.0 | **98.6 ± 7.6** (`10`) | 82.7 ± 16.0 | 89.5 ± 1.8 | 93.6 | 67.5 ± 24.7 |
| med-replay | Walker2d | **77.1 ± 13.2** | 75.0 ± 13.9 (`5`) | 47.0 ± 23.3 | 56.0 ± 8.6 | 49.8 | 39.0 ± 9.6 |
| medium | HalfCheetah | 57.8 ± 1.5 | **57.9 ± 2.1** (`25`) | 55.2 ± 2.4 | 54.2 ± 1.5 | 42.1 | 42.3 ± 1.6 |
| medium | Hopper | 102.1 ± 1.9 | 97.1 ± 9.0 (`10`) | **102.6 ± 3.9** | 97.2 ± 2.2 | 95.4 | 28.0 ± 12.4 |
| medium | Walker2d | **94.3 ± 4.9** | 89.6 ± 12.5 (`10`) | 73.9 ± 14.1 | 81.9 ± 2.8 | 77.8 | 17.8 ± 19.3 |
| med-expert | HalfCheetah | 62.6 ± 5.1 | 65.7 ± 3.3 (`25`) | 61.3 ± 2.3 | **90.0 ± 5.6** | 53.3 | 63.3 ± 38.0 |
| med-expert | Hopper | **116.0 ± 1.0** | 106.6 ± 22.5 (`20`) | 110.6 ± 6.5 | 111.1 ± 2.9 | 108.7 | 23.7 ± 6.0 |
| med-expert | Walker2d | 98.6 ± 24.0 | **105.3 ± 21.6** (`20`) | 70.9 ± 19.9 | 103.3 ± 5.6 | 95.6 | 44.6 ± 12.9 |
| **Average** | **All 12 tasks** | **72.0** | **71.2** | 61.5 | 66.8 | 64.4 | 36.7 |

## Setup

### Track A: Exact Paper Reproduction (Linux, OpenAI Gym `-v2` + `mujoco210`)

To match the paper's exact simulator physics (`HalfCheetah-v2`, `Hopper-v2`, `Walker2d-v2` via `gym==0.23.1` and `mujoco-py==2.1.2.14` in Python 3.10):

```bash
bash scripts/setup_v2.sh
```

### Track B: Quick Modern Setup (Gymnasium `-v4` Fallback)

On systems where legacy `mujoco-py` cannot be compiled (e.g., Apple Silicon or Google Colab), `envs/gym_env.py` automatically falls back to `gymnasium` (`*-v2` -> `*-v4`):

```bash
pip install -e ".[modern]"
git clone https://github.com/AndrewKM210/dynamics-ensembles-rl.git
pip install --no-deps -e dynamics-ensembles-rl
```

> **Simulator parity note:** Gymnasium `Hopper-v4` exhibits a small evaluation shift (~2-4 D4RL points) relative to legacy `Hopper-v2` because of simulator contact/MuJoCo version differences. All 120 J-MOReL runs in the paper were executed in real legacy OpenAI Gym `-v2` (Track A).

## Datasets and Ensembles

### Downloading Unscaled D4RL-v0 Datasets

Use the standalone downloader (requires only `h5py` and `numpy`, no legacy `d4rl` package):

```bash
python scripts/download_d4rl.py --dataset halfcheetah-medium-v0 --output_dir datasets
# Or download all 12 datasets:
python scripts/download_d4rl.py --all --output_dir datasets
```

### Training, Converting, or Loading Ensembles

Ensembles for **J-MOReL** must be trained on **raw, unscaled datasets** so that no hidden `0.02` velocity mask enters the dynamics Jacobian through the chain rule. `train_morel.py` accepts either `.pkl` ensembles or pickle-free `.safetensors` directories (`ensemble.safetensors` + `metadata.json`, exported via `dynamics-ensembles-rl/models/safetensors_io.py`):

- **Pre-trained ensembles (HuggingFace Hub):** All 120 unscaled 7-member Var-$\mathcal{M}$ ensembles (`12 tasks × 10 seeds`) are hosted in SafeTensors format at [AndrewKM210/dynamics-ensembles-rl](https://huggingface.co/AndrewKM210/dynamics-ensembles-rl). Download a task/seed folder with `huggingface_hub` and pass the folder directly to `--ensemble_path`:
  ```bash
  hf download AndrewKM210/dynamics-ensembles-rl \
      --include "d4rl_v0/halfcheetah_medium/seed_123/*" \
      --local-dir ensembles
  ```
- **Train from scratch:** Use [dynamics-ensembles-rl](https://github.com/AndrewKM210/dynamics-ensembles-rl):
  ```bash
  python dynamics-ensembles-rl/train_ensemble.py \
      --dataset halfcheetah-medium-v0 \
      --dataset_path datasets/d4rl_halfcheetah_medium_v0_unscaled.pickle \
      --config dynamics-ensembles-rl/configs/halfcheetah_pnn.yaml \
      --output ensembles/halfcheetah_medium_123.pkl
  ```
- **Convert legacy ensembles:** To convert velocity-scaled (`0.02`) thesis ensembles into mathematically equivalent unscaled-input ensembles without retraining, use `convert_thesis_ensemble.py`:
  ```bash
  python convert_thesis_ensemble.py --input old_scaled_ensemble.pickle --output ensembles/halfcheetah_medium_123.pkl
  ```

## Running Policy Search

### Single Run

```bash
# J-MOReL (unscaled Jacobian disagreement scaling + MAD state normalization)
python train_morel.py \
    --config configs/d4rl_halfcheetah.yaml \
    --data_path datasets/d4rl_halfcheetah_medium_v0_unscaled.pickle \
    --ensemble_path ensembles/halfcheetah_medium_123.pkl \
    --output results/hc_med_jmorel_s123 \
    --obs_scale znorm \
    --disc_scale jacobian \
    --pessimism_coef 25 \
    --seed 123 \
    --resume
```

To run other variants on the same unscaled dataset and ensemble:
- **K-MOReL**: `--obs_scale znorm --disc_scale k`
- **Var-MOReL** (fixed `0.02` velocity mask): `--obs_scale morel --disc_scale morel`
- **Unscaled baseline**: `--obs_scale none --disc_scale none`

> **GAE Truncation Note:** Following original Kidambi et al. (`mjrl`) MOReL, paths truncated by the disagreement detector receive the additive penalty $-\rho$ while keeping `terminated=False` in GAE so the value function bootstraps at $s_T$. Passing `--terminate_on_trunc` switches truncated paths to `terminated=True` for ablations.

### Multi-GPU Batch Sweeps and Live Monitoring

For multi-seed sweeps across one or more GPUs, provide a JSON job manifest to `vast_runner.py` and monitor progress live via `monitor_server.py`:

```bash
python vast_runner.py --manifest jobs.json --per_gpu 6 --summary_out results/summary.csv
python monitor_server.py --dirs results --port 8899
```

## Testing

Core invariants (Jacobian scaling without labels, `BatchedEnsemble` numerical parity, precomputed NPG HVP parity, truncation/GAE termination semantics, checkpoint save/resume parity, and vectorized reward/termination functions) can be verified on CPU without MuJoCo:

```bash
pytest tests/test_jmorel.py -v
```

## Citation

If you use this codebase, please cite the original MOReL paper:

```bibtex
@inproceedings{kidambi2020morel,
  title={{MOReL}: Model-Based Offline Reinforcement Learning},
  author={Kidambi, Rahul and Rajeswaran, Aravind and Netrapalli, Praneeth and Joachims, Thorsten},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2020}
}
```

And our MSc thesis / paper:

```bibtex
@mastersthesis{mackay2025mbrl,
  title  = {Model-based Reinforcement Learning: Optimizing Action Choice on Learned Dynamics},
  author = {Mackay Parrott, Andrew Keon},
  school = {University of Innsbruck},
  year   = {2025},
  month  = {oct},
  url    = {https://ulb-dok.uibk.ac.at/ulbtirolhs/content/titleinfo/12445583}
}
```

## Acknowledgements

This implementation builds on the original MOReL paper and [`mjrl`](https://github.com/aravindr93/mjrl/tree/v2/projects/morel) codebase.
