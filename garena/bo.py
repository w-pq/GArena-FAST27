#!/usr/bin/env python3
"""
GArena BO: Bayesian Optimization for index parameter search order.
Based on VDTuner's qExpectedHypervolumeImprovement (EHVI) for
multi-objective optimization (maximize performance + maximize recall).

Pure simulation mode — takes measured config data as input,
outputs the BO-recommended search order.

Usage:
    python3 garena/bo.py \
      --configs "16:32,32:64,64:128" \
      --performances "68509,58366,45000" \
      --recalls "0.92,0.97,0.99" \
      --initial_samples 2 \
      --max_iterations 10 \
      --seed 1206

Output (stdout):
    1 16 32
    2 64 128
    3 32 64
"""

import argparse
import sys

import numpy as np

try:
    import torch
    from botorch.acquisition.multi_objective.monte_carlo import (
        qExpectedHypervolumeImprovement,
    )
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions.non_dominated import (
        FastNondominatedPartitioning,
    )
    from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

    try:
        from botorch.fit import fit_gpytorch_model
    except ImportError:
        from botorch.fit import fit_gpytorch_mll as fit_gpytorch_model

    HAS_BOTORCH = True
    BOTORCH_IMPORT_ERROR = None
except ImportError as exc:
    HAS_BOTORCH = False
    BOTORCH_IMPORT_ERROR = exc

# Reference point for hypervolume in the GP posterior (Standardized) space.
# Using [0.5, 0.5] matches VDTuner's original formulation.
# Since GP uses Standardize(m=1), the posterior is in zero-mean unit-variance
# space — REF_POINT [0.5, 0.5] means only solutions better than 0.5 std
# above the mean on both objectives contribute to hypervolume improvement.
REF_POINT = torch.tensor([0.5, 0.5]) if HAS_BOTORCH else None


def parse_configs(s):
    """Parse 'P1:P2,P1:P2,...' into list of tuples."""
    configs = []
    for item in s.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            print(f"Error: bad config '{item}', expected P1:P2", file=sys.stderr)
            sys.exit(1)
        configs.append((int(parts[0]), int(parts[1])))
    return configs


def parse_floats(s):
    """Parse comma-separated floats."""
    return [float(x.strip()) for x in s.split(",")]


def normalize_configs_to_2d(configs):
    """
    Normalize (P1, P2) configs to [0, 1]² continuous space.
    Matches the old BO's 2D parameter space modeling.
    """
    p1_values = [c[0] for c in configs]
    p2_values = [c[1] for c in configs]
    p1_min, p1_max = min(p1_values), max(p1_values)
    p2_min, p2_max = min(p2_values), max(p2_values)
    p1_range = (p1_max - p1_min) if p1_max != p1_min else 1.0
    p2_range = (p2_max - p2_min) if p2_max != p2_min else 1.0

    x_values = np.array(
        [
            [(c[0] - p1_min) / p1_range, (c[1] - p2_min) / p2_range]
            for c in configs
        ]
    )
    return x_values


def ehvi_recommend(model, x_observed, y_observed, bounds, seed):
    """Use EHVI acquisition to recommend next point in 2D parameter space."""
    qehvi_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))

    try:
        with torch.no_grad():
            pred = model.posterior(x_observed).mean
        partitioning = FastNondominatedPartitioning(ref_point=REF_POINT, Y=pred)

        acq_func = qExpectedHypervolumeImprovement(
            model=model,
            ref_point=REF_POINT,
            partitioning=partitioning,
            sampler=qehvi_sampler,
        )

        candidate, _ = optimize_acqf(
            acq_func,
            bounds=bounds,
            q=1,
            num_restarts=10,
            raw_samples=100,
            options={"seed": seed},
        )
        return candidate.detach().numpy()[0]
    except Exception as exc:
        raise RuntimeError(f"EHVI acquisition failed: {exc}") from exc


def initial_indices(configs, initial_samples, seed, strategy="product"):
    """Return the first K config indices used to seed the GP.

    product: sort by P1*P2 descending (VDTuner init_sample).
    random: sample K distinct indices with RandomState(seed).
    """
    n = len(configs)
    k = min(initial_samples, n)
    if strategy == "product":
        products = [c[0] * c[1] for c in configs]
        return np.argsort(products)[::-1][:k].tolist()
    if strategy == "random":
        rng = np.random.RandomState(seed)
        return rng.choice(n, size=k, replace=False).tolist()
    raise ValueError(f"unknown init strategy {strategy!r}")


def bo_search_order(
    configs,
    performances,
    recalls,
    initial_samples,
    max_iterations,
    seed,
    init_strategy="product",
):
    """
    Simulate multi-objective BO search order using EHVI (VDTuner-style).

    Uses 2D normalized parameter space [P1_norm, P2_norm] for GP modeling.
    Objectives: maximize performance + maximize recall (raw values).
    The GP's Standardize(m=1) handles normalization internally, matching
    the old BO's behavior exactly.

    Initial sampling defaults to 'product': sort configs by P1*P2
    descending and pick top-K, matching the old BO's init_sample logic.
    Use init_strategy='random' for a seeded random initial set.
    """
    if not HAS_BOTORCH:
        raise RuntimeError(
            "BoTorch dependencies are required for BO order generation. "
            "Install torch, botorch, and gpytorch in the Python environment "
            "used to run this script, or use GArena/tools/tuning/make_bo_order_isolated.py "
            "to generate the order file in an isolated environment. "
            f"Original import error: {BOTORCH_IMPORT_ERROR}"
        )

    n = len(configs)
    np.random.seed(seed)

    # Y matrix: [n, 2] — raw values, both objectives maximized.
    # GP with Standardize(m=1) handles normalization internally.
    y_all = np.column_stack([performances, recalls])

    # Normalize X to 2D [P1_norm, P2_norm] in [0, 1]²
    x_all = normalize_configs_to_2d(configs)

    initial_idx = initial_indices(
        configs, initial_samples, seed, strategy=init_strategy
    )

    observed_idx = list(initial_idx)
    remaining_idx = [i for i in range(n) if i not in observed_idx]
    order = list(initial_idx)

    if max_iterations > 0 and remaining_idx:
        torch.manual_seed(seed)
        bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])  # 2D bounds

        for iteration in range(max_iterations):
            if not remaining_idx:
                break

            # Build GP model on observed data (raw Y, Standardize handles it)
            x_obs = torch.tensor(x_all[observed_idx], dtype=torch.float64)
            y_obs = torch.tensor(y_all[observed_idx], dtype=torch.float64)

            # Create multi-output GP (one per objective)
            models = []
            for i in range(2):
                model = SingleTaskGP(
                    x_obs,
                    y_obs[:, i : i + 1],
                    outcome_transform=Standardize(m=1),
                )
                models.append(model)

            model = ModelListGP(*models)
            mll = SumMarginalLogLikelihood(model.likelihood, model)
            try:
                fit_gpytorch_model(mll)
            except Exception as exc:
                raise RuntimeError(f"GP fitting failed: {exc}") from exc

            # Get EHVI recommendation in 2D space
            candidate = ehvi_recommend(
                model, x_obs, y_obs, bounds, seed + iteration
            )

            # Find closest remaining config using Euclidean distance in 2D.
            best_idx = None
            best_dist = float("inf")
            for idx in remaining_idx:
                dist = np.linalg.norm(x_all[idx] - candidate)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            order.append(best_idx)
            observed_idx.append(best_idx)
            remaining_idx.remove(best_idx)

    # Add any remaining configs (sorted by P1*P2 descending as fallback)
    if remaining_idx:
        remaining_products = [
            (configs[i][0] * configs[i][1], i) for i in remaining_idx
        ]
        remaining_products.sort(reverse=True)
        order.extend([i for _, i in remaining_products])

    return order


def main():
    parser = argparse.ArgumentParser(
        description=(
            "GArena BO: multi-objective parameter search order via EHVI "
            "(VDTuner-style)"
        )
    )
    parser.add_argument(
        "--configs", required=True, help="Config space 'P1:P2,P1:P2,...'"
    )
    parser.add_argument(
        "--performances",
        required=True,
        help="Measured performance values (comma-separated)",
    )
    parser.add_argument(
        "--recalls", required=True, help="Measured recall values (comma-separated)"
    )
    parser.add_argument(
        "--initial_samples",
        type=int,
        default=5,
        help="Number of initial samples before EHVI",
    )
    parser.add_argument(
        "--init-strategy",
        choices=("product", "random"),
        default="product",
        help="product: P1*P2 descending (VDTuner). random: seeded random subset.",
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=20,
        help="BO iterations (0 = greedy sort)",
    )
    parser.add_argument("--seed", type=int, default=1206, help="Random seed")

    args = parser.parse_args()

    configs = parse_configs(args.configs)
    performances = parse_floats(args.performances)
    recalls = parse_floats(args.recalls)

    if len(configs) != len(performances) or len(configs) != len(recalls):
        print(
            "Error: configs, performances, recalls must have same length",
            file=sys.stderr,
        )
        sys.exit(1)

    order = bo_search_order(
        configs,
        performances,
        recalls,
        args.initial_samples,
        args.max_iterations,
        args.seed,
        init_strategy=args.init_strategy,
    )

    # Output: iteration P1 P2
    for i, idx in enumerate(order):
        p1, p2 = configs[idx]
        print(f"{i + 1} {p1} {p2}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
