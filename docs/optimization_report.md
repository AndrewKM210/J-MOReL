# J-MOReL Performance & Memory Optimization Report

**Branch:** `fix/jmorel-bugs-and-perf` (`03bdf55` → `f012b45` → `6ef790b`)  
**Target workload:** Offline MBRL policy optimization on D4RL `Walker2d-v2/v4` (4 elite `4×512` probabilistic MLPs, `update_paths = 100`, `horizon = 700`, `1,000` NPG iterations, `eval_rollouts = 25`).

---

## 1. Executive Summary

Without changing the underlying MOReL / MB-NPG algorithm or hyperparameters, eliminating redundant autograd graphs, host-device PCIe transfers, sequential Python rollout loops, and unbatched CPU inference produced:

| Metric | Before (`main` / `f012b45`) | After (`6ef790b`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Colab L4 Peak VRAM (4 parallel Walker2d jobs)** | `21.3 GB` (`5.3 GB/job`) | **`10.7 GB` (`2.7 GB/job`)** | **−50% VRAM (2.0× lower)** |
| **Colab L4 Peak VRAM (6 parallel Walker2d jobs)** | *OOM (>22.5 GB)* | **`14.2 GB` (`2.4 GB/job`)** | **Fits 6 jobs in 1 wave (2.2× lower/job)** |
| **Colab L4 Full 1,000-Iter Throughput (Walker2d)** | `125.8 min / 4 jobs` (`31.5 min/run`) | **`~117 min / 6 jobs` (`19.5 min/run`)** | **1.62× full-run throughput** |
| **Colab L4 Early Wall-Clock (~115 iters, 4 jobs)** | `11.0 min` | **`5.8 min`** *(114–121 iters)* | **1.90× faster per job** |
| **`termination_fn` (400 paths × 700 steps)** | `160.8 ms` | **`5.2 ms`** | **30.8× faster** |
| **`eval(25)` policy inference (25 × 1,000 steps)** | `1,358.9 ms` | **`58.1 ms`** | **23.4× faster** |
| **`discount_sum` (800 paths × 500 steps)** | `61.6 ms` | **`5.9 ms`** | **10.4× faster** |
| **`MLPBaseline.predict_paths` (200k obs)** | `176.7 ms` | **`42.9 ms`** | **4.1× faster** |
| **`NPG HVP` (25 CG iters, 40k obs, CPU\*)** | `770.5 ms` | **`395.3 ms`** | **1.9× faster** *(larger on GPU)* |
| **`penalize_trajectories` (4 models, CPU\*)** | `26.3 ms` | **`14.8 ms`** | **1.8× faster** *(larger on GPU)* |
| **Ensemble rollout (4 × 64 × 80, CPU\*)** | `251.1 ms` | **`170.0 ms`** | **1.5× faster** *(larger on GPU)* |
| **Converted `walker_medium` ensemble file size** | `75.0 MB` | **`23.0 MB`** | **−69% smaller (3.3× lighter)** |

> **End-to-end validation (`walker2d-medium-replay`, 1,000 iters, 6 parallel jobs on 1× L4):** All 6 jobs completed in `~117 min` at `14.2 GB` steady VRAM (`2.37 GB/job`), with fixed unscaled J-MOReL averaging `65.5 ± 24.0` D4RL (`82.8`, `75.7`, `38.1`) vs. K-MOReL `50.2 ± 33.4` (`80.1`, `56.4`, `14.2`) and unscaled `46.7 ± 20.8`.

![Measured Colab L4 Memory, Runtime, and Storage Savings](figures/fig2_colab_l4_vram_and_speed.png)

![Per-Component Speedups Measured Locally on Real Walker2d Data](figures/fig1_component_speedups.png)

---

## 2. Why the Original Pipeline Was Slow & Memory-Hungry

In model-based RL with small MLPs (`64×64` policy, `4×512` dynamics), **GPU arithmetic is rarely the bottleneck** — Python dispatch overhead, unnecessary autograd graph construction, and CPU↔GPU PCIe ping-pong dominate both runtime and VRAM.

```mermaid
flowchart LR
    subgraph Before["Before (main): CPU/GPU Ping-Pong & Redundant Graphs"]
        direction TB
        B1["Rollouts: 4 loops x 700 steps (56k kernels + unused logvar)"]
        B2["termination_fn: Python while loop (280k steps)"]
        B3["penalize_trajectories: 12x full 17D GPU-CPU copies"]
        B4["Baseline & GAE: 400 autograd predicts + Python discount"]
        B5["NPG CG (25 iters): 26x PCIe copies, 26x KL grads, 3 live graphs"]
        B6["eval(25): 25,000 sequential autograd get_action() calls"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6
    end

    subgraph After["After (6ef790b): GPU-Resident Batched Pipeline"]
        direction TB
        A1["Rollouts: 1 stacked bmm loop x 700 steps (mean slice + F.silu)"]
        A2["termination_fn: NumPy np.argmax(invalid) (30.8x)"]
        A3["penalize_trajectories: GPU pairwise norms -> 1D error copy only"]
        A4["Baseline & GAE: 1 no_grad batch + scipy lfilter (4x-10x)"]
        A5["NPG CG (25 iters): 1 GPU copy, 1 KL grad reused (-50% VRAM)"]
        A6["eval(25): 1,000 batched no_grad forwards (23.4x)"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6
    end
```

![Root-Cause Mechanism](figures/fig3_why_it_worked.png)

---

## 3. Deep Dive: Each Optimization and Its Root Cause

### 3.1 NPG `HVP` Graph Reuse & VRAM Cleanup (`algorithms/npg.py`, `algorithms/reinforce.py`)
**What was wrong:**
- On full-horizon Walker2d iterations (`4 models × 100 paths × 700 steps = 280,000 transitions`), `train_from_paths` passed raw **CPU NumPy arrays** (`~20 MB`) into `cg_solve` (25 conjugate-gradient steps + initial residual = **26 HVP evaluations**).
- Every single CG call copied `20 MB` CPU→GPU (`~520 MB/iter` over PCIe), ran a full `280,000`-row MLP forward pass, and built a fresh first-order `torch.autograd.grad(mean_kl, params, create_graph=True)` graph — even though neither `observations` nor `∇_θ KL` changes during CG!
- Worse, `train_from_paths` evaluated `pg_surrogate`, `old_mean = policy.forward(...)`, post-update `pg_surrogate`, and `kl_old_new` **without `torch.no_grad()`**, leaving **3 simultaneous 280,000-sample autograd graphs** alive in GPU memory (causing VRAM to creep up to `21.3 GB` across 4 parallel jobs as trajectories lengthened).

**What we changed:**
- Converted `observations`, `actions`, `advantages` to GPU tensors **once** per update.
- Reused the `pg_surr` forward pass from `vpg_grad` to read `surr_before` and wrapped `old_mean`, `surr_after`, and `kl_old_new` in `torch.no_grad()`.
- Inside `build_Hvp_eval`, computed `mean_kl` and first-order `flat_grad` **once** before `cg_solve`, differentiated `gvp = sum(flat_grad * vec)` with `retain_graph=True` across all 26 CG calls, and explicitly freed the graph via `del hvp` immediately after `cg_solve`.

**Impact:** Bit-for-bit identical NPG gradient (`max_abs_diff = 0.000e+00`), **1.9× faster even on CPU**, and **50% lower peak GPU VRAM (`21.3 GB → 10.7 GB`)**.

---

### 3.2 Batched Stacked-Ensemble Rollouts (`utils/batched_ensemble.py`, `algorithms/mb_npg.py`)
**What was wrong:**
- `sample_trajectories` ran 4 sequential `policy_rollout` loops (one per elite model × 700 steps), launching ~`56,000` tiny `(100, 17)` CUDA kernels per iteration while leaving most of the L4's streaming multiprocessors idle.
- Each probabilistic dynamics step also computed full `logvar`, `2 × softplus`, `log`, and `exp` outputs that `policy_rollout` immediately discarded (`stp1 = stp1[0]`), and allocated 2,100 temporary step tensors stacked at the end.

**What we changed:**
- Added `BatchedEnsemble` to stack all `M=4` elite MLPs into `(M, in, out)` parameter tensors and evaluate all models simultaneously with `torch.bmm` in **one** 700-step loop and **one** `(400, 17)` policy forward per step.
- Sliced only the mean half (`:s_dim`) of the final layer weights (halving final-layer FLOPs and eliminating all unused `logvar`/`softplus`/`exp` ops), precomputed reciprocal input scales, swapped Python `x * sigmoid(x)` for fused `F.silu`, and preallocated output trajectory buffers.
- Added automatic fallback to the original per-model loop for non-standard/heterogeneous models.

**Impact:** `max_abs_diff = 1.4e-5–2.4e-5` (FP32 exact), **4× fewer CUDA kernel launches**, and **1.5× faster on CPU** (larger on GPU with TF32 Tensor Cores enabled via `allow_tf32 = True`).

---

### 3.3 GPU-Side Disagreement Penalty & Vectorized Termination (`algorithms/morel.py`, `reward_functions/gym_*.py`)
**What was wrong:**
- `termination_fn` scanned up to `280,000` timesteps per iteration with a pure-Python `while t < T` loop (`gym_halfcheetah.py` even ran 160,000 empty loop iterations just to set `terminated = False`).
- `penalize_trajectories` copied full 17D trajectory chunks back to GPU in 4,096-row mini-batches across all 3 non-generating models and copied every 17D prediction back to CPU (**12 full-state host-device roundtrips per iteration**) just to compute pairwise `np.linalg.norm`.

**What we changed:**
- Vectorized `termination_fn` in `gym_walker.py`, `gym_hopper.py`, and `gym_halfcheetah.py` using `np.argmax(invalid) + 1` (**30.8× faster**).
- Updated `penalize_trajectories` to run `BatchedEnsemble.predict_means_shared` in `16,384`-row GPU chunks, scale by `disc_scale` on GPU, compute max pairwise `torch.linalg.norm` on GPU, and copy only the **1D** scalar disagreement array back to CPU.

---

### 3.4 Batched `no_grad` Evaluation (`algorithms/morel.py`)
**What was wrong:**
- During the final 100 iterations (when `eval(25)` runs every iteration to compute `avg_eval_score`), the original loop ran 25 sequential episodes × 1,000 steps = **25,000 single-sample `policy.get_action()` calls** — each building a PyTorch autograd graph, sampling unused Gaussian noise, and discarding it to take `mean`. On a 2-vCPU T4 this added ~25s/iter (~40 minutes for the final 100 steps alone).

**What we changed:**
- Maintained a pool of persistent `GymEnv` instances stepped in lockstep, running **one** batched `torch.no_grad()` forward pass per timestep on only the still-active environments (`25,000 → ≤1,000` forwards), with automatic fallback to sequential `no_grad` evaluation.

**Impact:** Exact return match (`diff = 6.1e-7`) and **23.4× faster** policy inference (`1,358.9 ms → 58.1 ms`).

---

### 3.5 Value Baseline & Discounted Returns (`baselines/mlp_baseline.py`, `utils/process_samples.py`)
**What was wrong:**
- `compute_advantages` called `baseline.predict(path)` 400 separate times per iteration without `torch.no_grad()`, `fit_data` copied 256-sample mini-batches CPU→GPU ~780 times per epoch, and `discount_sum` ran a pure-Python reverse loop 800 times per iteration.

**What we changed:**
- Added batched `MLPBaseline.predict_paths(paths)` under `torch.no_grad()` (**4.1× faster**, `max_abs_diff = 1.1e-8`), moved `x, y` to GPU once per `fit_data` call with `optimizer.zero_grad(set_to_none=True)`, and replaced `discount_sum` with `scipy.signal.lfilter` (**10.4× faster**, `max_abs_diff = 0.000e+00`, contiguous `.copy()`).

---

### 3.6 Bonus Storage Fix: PyTorch `randperm` Slice Storage Leak (`convert_thesis_ensemble.py`)
**What was wrong:**
- Converted `walker_medium` ensembles were unexpectedly **75 MB** each despite 7 `4×512` MLPs totaling only ~23 MB.
- Profiling pickle field sizes revealed `model.holdout_idx` (just 1,000 `int64` indices = **8 KB**) was serializing as **7.96 MB per model** (`55.7 MB` total!) because it was sliced from a `torch.randperm(1_000_000)[:1000]` tensor whose full 8 MB backing `Storage` PyTorch saves unless cloned.

**What we changed:**
- Added `.clone()` to `holdout_idx.detach().cpu().clone()`, shrinking every `walker_medium` pickle from **75.0 MB → 23.0 MB** (**−69%**).

---

## 4. Verification & Numerical Parity

Every optimization was verified against the unoptimized reference on real `Walker2d-medium-replay` ensembles and trajectories before committing:

| Test Suite | Target Checked | Measured Max Error | Status |
| :--- | :--- | :---: | :---: |
| `test_gpu_optimizations_parity.py` | `NPG HVP` (25 CG iters, 20k obs) | `0.000e+00` | PASS |
| `test_gpu_optimizations_parity.py` | `BatchedEnsemble` shared / per-model | `2.38e-05` / `1.38e-05` | PASS |
| `test_gpu_optimizations_parity.py` | `penalize_trajectories` (56 paths) | Exact lengths, flags & rewards (`< 1e-5`) | PASS |
| `test_gpu_optimizations_parity.py` | `termination_fn` (Walker, Hopper, HC) | Bit-exact across all edge cases | PASS |
| `test_vectorized_eval_and_optimizations.py` | Batched `eval(25)` vs. sequential | `6.12e-07` | PASS |
| `test_vectorized_eval_and_optimizations.py` | `MLPBaseline.predict_paths` | `1.12e-08` | PASS |
| `test_vectorized_eval_and_optimizations.py` | `discount_sum` (`lfilter`) | `0.000e+00` | PASS |
| `test_checkpoint_and_gymnasium.py` | Crash + wipe + Drive `--resume` parity | Exact match across all steps | PASS |

### Commit Trail on `fix/jmorel-bugs-and-perf`
- **`03bdf55` (`main`)**: Original public repository baseline.
- **`f012b45`**: Fixed 7 correctness bugs (4D Jacobian transpose, `init_states` overwrite, `select_elite` sync, action clipping, `terminated` flag, `horizon` forwarding, `--obs_scale none`), added `gymnasium` fallback, `convert_thesis_ensemble.py`, crash-safe Drive checkpointing, batched `eval(25)`, batched baseline, and `lfilter`.
- **`6ef790b`**: Added `BatchedEnsemble` (`torch.bmm`), GPU-side `penalize_trajectories`, NPG `HVP` graph reuse + `no_grad` VRAM fix, vectorized `termination_fn`, TF32 Tensor Cores, and `zero_grad(set_to_none=True)`.
