import argparse
import random
import torch
import numpy as np
import copy
import json
import time
import os
from tqdm import tqdm
from data.partition import load_data, partition_data, get_class_distribution, get_dataset_config
from src.client import Client
from src.server import Server
from torch.utils.data import DataLoader
from models.vit import DEPTH
from src.reliability import select_best_reliable_exit


def get_args():
    parser = argparse.ArgumentParser(description="Federated Learning Simulation")

    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "cifar100", "svhn", "fmnist", "tinyimagenet"],
        help="Dataset to use.",
    )
    parser.add_argument("--data_root", type=str, default="./data", help="Directory used for downloaded datasets")
    parser.add_argument("--rounds", type=int, default=30, help="Number of global communication rounds")
    parser.add_argument("--num_users", type=int, default=6, help="Number of clients (6 recommended for 6 early exits)")
    parser.add_argument("--frac", type=float, default=1.0, help="Fraction of clients participating per round")
    parser.add_argument("--epochs", type=int, default=5, help="Local epochs per round")
    parser.add_argument("--local_bs", type=int, default=128, help="Local batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate (AdamW)")
    parser.add_argument(
        "--lr_schedule",
        type=str,
        default="cosine",
        choices=["cosine", "constant"],
        help="Per-client LR schedule within each round.",
    )
    parser.add_argument(
        "--lr_decay",
        type=float,
        default=1.0,
        help="LR decay factor applied between rounds (1.0 = no decay; cosine handles per-round)",
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="Optimizer momentum (unused for AdamW)")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--iid", action="store_true", help="Default set to IID. Use --non_iid for non-IID.")
    parser.add_argument("--non_iid", action="store_false", dest="iid", help="Set to non-IID partitioning")
    parser.add_argument(
        "--partition_strategy",
        type=str,
        default="random",
        choices=["random", "tiered", "random_difficulty", "dirichlet"],
        help="random=IID random split, tiered=label-skew easy/medium/hard non-IID, "
        "random_difficulty=mix random samples with easy/medium/hard image-difficulty buckets, "
        "dirichlet=label-skew non-IID controlled by --dirichlet_alpha.",
    )
    parser.add_argument(
        "--random_ratio",
        type=float,
        default=0.4,
        help="For random_difficulty partition: fraction of each client data sampled randomly.",
    )
    parser.add_argument(
        "--dirichlet_alpha",
        type=float,
        default=0.5,
        help="Dirichlet concentration parameter for non-IID label-skew. Smaller = more non-IID.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device: auto = CUDA > MPS > CPU",
    )
    parser.add_argument("--mixup_alpha", type=float, default=0.2, help="Mixup alpha (0 = off). DeiT-style strong aug: try 0.8")
    parser.add_argument(
        "--cutmix_alpha",
        type=float,
        default=0.0,
        help="CutMix beta alpha (0 = off). DeiT-style: try 1.0 together with MixUp.",
    )
    parser.add_argument(
        "--cutmix_prob",
        type=float,
        default=0.5,
        help="If both MixUp and CutMix are on: probability of CutMix vs MixUp per batch.",
    )
    parser.add_argument("--drop_path", type=float, default=0.1, help="Stochastic depth / drop path rate")
    parser.add_argument("--attn_drop", type=float, default=0.0, help="Attention dropout rate")
    parser.add_argument("--warmup_epochs", type=int, default=1, help="LR warmup epochs per client (0 = off)")
    parser.add_argument(
        "--exit_assignment",
        type=str,
        default="requirement",
        choices=["requirement", "complexity", "uniform", "full"],
        help="How each client exit is chosen: requirement = target accuracy + (simulated) latency/HW/throughput; "
        "complexity = data-difficulty score maps to exit depth (--allocation_policy deeper vs inverse); "
        "uniform / full = same exit for all clients. Client requirements and per-exit latencies are simulated "
        "proof-of-concept values unless you extend the code with real measurements.",
    )
    parser.add_argument(
        "--allocation_policy",
        type=str,
        default="complexity_deeper",
        choices=["complexity_deeper", "inverse", "uniform", "full"],
        help="Used when --exit_assignment complexity (deeper exit for harder clients vs inverse), "
        "or uniform/full within that allocator. Ignored when --exit_assignment is requirement, uniform, or full.",
    )
    parser.add_argument(
        "--uniform_exit",
        type=int,
        default=3,
        help="Exit index (1..DEPTH) when --exit_assignment uniform or when using uniform policy.",
    )
    parser.add_argument(
        "--probe_exit", type=int, default=2, help="How many shallow exits to use when estimating client complexity."
    )
    parser.add_argument(
        "--embed_dim",
        type=int,
        default=256,
        help="ViT embedding dimension (must be divisible by num_heads).",
    )
    parser.add_argument("--depth", type=int, default=DEPTH, help="Number of transformer blocks / early exits.")
    parser.add_argument("--num_heads", type=int, default=4, help="Attention heads.")
    parser.add_argument(
        "--mlp_drop",
        type=float,
        default=0.0,
        help="Dropout inside MLP blocks (DeiT default recipe uses 0; use drop_path + AugReg instead).",
    )

    parser.add_argument(
        "--use_randaugment", action="store_true", default=False, help="Use RandAugment for stronger data augmentation"
    )
    parser.add_argument(
        "--distill_weight",
        type=float,
        default=0.1,
        help="Self-distillation weight (deeper exits teach shallower). 0 = off; default 0.1 helps "
        "multi-exit training; try 0.15-0.3 for stronger coupling.",
    )
    parser.add_argument(
        "--distill_temp", type=float, default=3.0, help="Temperature for self-distillation KL divergence"
    )
    parser.add_argument(
        "--fedprox_mu", type=float, default=0.0, help="FedProx proximal term weight. 0 = off (pure FedAvg), try 0.01"
    )
    parser.add_argument(
        "--server_momentum",
        type=float,
        default=0.0,
        help="Server-side momentum (FedAvgM, EMA-style). 0 = off, try 0.5-0.7",
    )

    parser.add_argument(
        "--reassign_interval",
        type=int,
        default=10,
        help="Re-compute client complexities and reassign exits every N rounds. 0 = disabled.",
    )
    parser.add_argument("--save_results", type=str, default="", help="Path to save JSON results. Empty = no save.")
    parser.add_argument(
        "--exit_flops_gflops",
        nargs="*",
        default=[],
        help=(
            "Optional per-exit inference FLOPs in GFLOPs, ordered from exit 1 to exit depth. "
            "Used only to populate the final summary table."
        ),
    )
    parser.add_argument(
        "--training_flops_per_client_round_tflops",
        type=float,
        default=0.0,
        help="Optional estimated training FLOPs per client per FL round in TFLOPs.",
    )
    parser.add_argument(
        "--energy_note",
        type=str,
        default="not_measured",
        help="Optional energy/power-consumption note for the final table.",
    )

    parser.add_argument(
        "--adaptive_eval",
        action="store_true",
        default=True,
        help="Evaluate fixed, resource-aware global adaptive, and client-specific adaptive early exits at the end.",
    )
    parser.add_argument(
        "--no_adaptive_eval",
        action="store_false",
        dest="adaptive_eval",
        help="Disable final adaptive early-exit evaluations.",
    )
    parser.add_argument(
        "--fixed_threshold",
        type=float,
        default=0.6,
        help="Fixed early-exit confidence threshold used as baseline.",
    )
    parser.add_argument(
        "--adaptive_base_threshold",
        type=float,
        default=0.6,
        help="Base threshold for global/client-specific adaptive early exit.",
    )
    parser.add_argument(
        "--adaptive_min_threshold",
        type=float,
        default=0.45,
        help="Minimum allowed adaptive threshold.",
    )
    parser.add_argument(
        "--adaptive_max_threshold",
        type=float,
        default=0.95,
        help="Maximum allowed adaptive threshold.",
    )
    parser.add_argument(
        "--adaptive_difficulty_weight",
        type=float,
        default=0.25,
        help="Weight for entropy/confidence-based input or client difficulty.",
    )
    parser.add_argument(
        "--adaptive_resource_weight",
        type=float,
        default=0.10,
        help="Weight that encourages earlier exits in resource-aware global adaptive inference.",
    )

    parser.add_argument(
        "--robustness_eval",
        action="store_true",
        default=False,
        help="Run robustness-aware thresholding and FGSM robustness evaluations at the end.",
    )
    parser.add_argument(
        "--robustness_weight",
        type=float,
        default=0.20,
        help="Weight for robustness-risk term in robustness-aware adaptive thresholding.",
    )
    parser.add_argument(
        "--fgsm_epsilons",
        nargs="*",
        default=["0.0001", "0.001", "0.01", "0.03", "0.05"],
        help=(
            "FGSM epsilon values. Accepts either comma-separated or space-separated values, "
            "e.g. --fgsm_epsilons 0.0001 0.001 0.01 or --fgsm_epsilons 0.0001,0.001,0.01."
        ),
    )
    parser.add_argument(
        "--pgd_eval",
        action="store_true",
        default=False,
        help="Run PGD robustness evaluation at the end.",
    )
    parser.add_argument(
        "--pgd_epsilons",
        nargs="*",
        default=["0.0001", "0.001", "0.01"],
        help=(
            "PGD epsilon values. Accepts either comma-separated or space-separated values. "
            "For CIFAR-style normalized inputs, start with small values such as 0.0001 and 0.001."
        ),
    )
    parser.add_argument(
        "--pgd_alpha",
        type=float,
        default=0.0002,
        help="PGD step size. Should normally be smaller than epsilon; e.g. 0.00002 for eps=0.0001 or 0.0002 for eps=0.001.",
    )
    parser.add_argument(
        "--pgd_steps",
        type=int,
        default=10,
        help="Number of PGD iterations.",
    )
    parser.add_argument(
        "--pgd_random_start",
        action="store_true",
        default=False,
        help="Use random initialization within the epsilon ball for PGD.",
    )

    parser.add_argument(
        "--early_stop_acc",
        type=float,
        default=0.0,
        help="Stop training when global test accuracy reaches this percentage. Use 0 to disable.",
    )
    parser.add_argument(
        "--early_stop_min_rounds",
        type=int,
        default=1,
        help="Minimum number of rounds before early stopping is allowed.",
    )
    parser.add_argument(
        "--convergence_patience",
        type=int,
        default=0,
        help="Stop if global accuracy does not improve by convergence_min_delta for this many rounds. Use 0 to disable.",
    )
    parser.add_argument(
        "--convergence_min_delta",
        type=float,
        default=0.05,
        help="Minimum global accuracy improvement in percentage points required to reset convergence patience.",
    )

    parser.add_argument(
        "--min_exit",
        type=int,
        default=1,
        help="Floor on assigned exit (1..DEPTH). Values >1 avoid all clients collapsing to exit 1 so deeper "
        "layers still receive gradients; recommended 3 for requirement-aware runs with fair full-model test.",
    )
    parser.add_argument(
        "--full_depth_every",
        type=int,
        default=0,
        help="Every N rounds, all participating clients train the full model (deepest exit) once, then resume "
        "their assigned exit. 0 = disabled. Try 5 with requirement assignment.",
    )
    parser.add_argument(
        "--always_full_clients",
        type=str,
        default="",
        help='Comma-separated client ids (0-based) that always use full-depth local training, e.g. "0,3". '
        "Empty = none.",
    )
    parser.add_argument(
        "--warmup_full_rounds",
        type=int,
        default=10,
        help="First N global rounds: all participating clients train at full depth (deepest exit) before "
        "early-exit-assigned depths apply locally. Use 0 to disable. Stabilizes requirement-based exit "
        "choice when the model is still untrained.",
    )

    # Parameter-fault reliability (separate from adversarial robustness).
    parser.add_argument(
        "--reliability_pipeline",
        action="store_true",
        default=False,
        help="Run baseline reliability evaluation, reliability-aware FL fine-tuning, post-FT evaluation, and best-exit selection in one command.",
    )
    parser.add_argument(
        "--reliability_eval",
        action="store_true",
        default=False,
        help="Evaluate transient FP32 parameter-fault reliability after normal training.",
    )
    parser.add_argument("--fault_trials", type=int, default=20, help="Fault trials per exit for reliability evaluation.")
    parser.add_argument(
        "--reliability_failure_drop",
        type=float,
        default=5.0,
        help="A fault trial fails when accuracy drops by more than this many percentage points.",
    )
    parser.add_argument(
        "--fault_seed",
        type=int,
        default=-1,
        help="Reliability fault seed. -1 reuses --seed.",
    )
    parser.add_argument(
        "--reliability_aware_ft",
        action="store_true",
        default=False,
        help="Enable reliability-aware fault injection during ordinary local training. The pipeline enables it only in its fine-tuning phase.",
    )
    parser.add_argument("--fault_probability", type=float, default=0.10, help="Probability of a faulted second forward per local training batch.")
    parser.add_argument("--reliability_lambda", type=float, default=0.10, help="Weight of faulty classification + consistency loss.")
    parser.add_argument(
        "--best_exit_reliability_tolerance",
        type=float,
        default=1.0,
        help="Choose the shallowest exit within this many percentage points of the best mean faulty accuracy.",
    )
    parser.add_argument("--reliability_ft_rounds", type=int, default=5, help="Federated reliability-aware fine-tuning rounds used by --reliability_pipeline.")
    parser.add_argument("--reliability_ft_epochs", type=int, default=1, help="Local epochs per reliability-aware fine-tuning round.")
    parser.add_argument("--reliability_ft_lr", type=float, default=1e-4, help="Learning rate for reliability-aware fine-tuning.")
    parser.add_argument(
        "--reliability_max_batches",
        type=int,
        default=0,
        help="Limit batches per reliability trial for smoke tests. 0 evaluates the full loader.",
    )
    parser.add_argument(
        "--reliability_checkpoint_dir",
        type=str,
        default="results/checkpoints",
        help="Directory for clean/reliability model checkpoints.",
    )

    parser.set_defaults(iid=True)
    args = parser.parse_args()
    # Legacy: fixed exits used to be selected via --allocation_policy uniform|full.
    if args.exit_assignment == "requirement" and args.allocation_policy in ("uniform", "full"):
        args.exit_assignment = args.allocation_policy

    if args.embed_dim % args.num_heads != 0:
        raise SystemExit(f"embed_dim ({args.embed_dim}) must be divisible by num_heads ({args.num_heads})")
    d = max(1, int(args.depth))
    args.depth = d
    args.uniform_exit = max(1, min(int(args.uniform_exit), d))
    args.min_exit = max(1, min(int(args.min_exit), d))
    args.probe_exit = max(1, min(int(args.probe_exit), d))
    if args.full_depth_every < 0:
        args.full_depth_every = 0
    args.random_ratio = float(min(1.0, max(0.0, args.random_ratio)))
    args.dirichlet_alpha = float(max(1e-6, args.dirichlet_alpha))
    args.warmup_full_rounds = max(0, int(args.warmup_full_rounds))
    args.cutmix_prob = float(min(1.0, max(0.0, args.cutmix_prob)))
    args.early_stop_acc = float(max(0.0, args.early_stop_acc))
    args.early_stop_min_rounds = max(1, int(args.early_stop_min_rounds))
    args.convergence_patience = max(0, int(args.convergence_patience))
    args.convergence_min_delta = float(max(0.0, args.convergence_min_delta))
    args.fixed_threshold = float(min(0.999, max(0.0, args.fixed_threshold)))
    args.adaptive_base_threshold = float(min(0.999, max(0.0, args.adaptive_base_threshold)))
    args.adaptive_min_threshold = float(min(0.999, max(0.0, args.adaptive_min_threshold)))
    args.adaptive_max_threshold = float(min(0.999, max(0.0, args.adaptive_max_threshold)))
    if args.adaptive_min_threshold > args.adaptive_max_threshold:
        args.adaptive_min_threshold, args.adaptive_max_threshold = (
            args.adaptive_max_threshold,
            args.adaptive_min_threshold,
        )
    args.adaptive_difficulty_weight = float(max(0.0, args.adaptive_difficulty_weight))
    args.adaptive_resource_weight = float(max(0.0, args.adaptive_resource_weight))
    args.robustness_weight = float(max(0.0, args.robustness_weight))

    args.fgsm_epsilons = parse_float_list(args.fgsm_epsilons, "FGSM epsilon") or [
        0.0001,
        0.001,
        0.01,
        0.03,
        0.05,
    ]
    args.pgd_epsilons = parse_float_list(args.pgd_epsilons, "PGD epsilon") or [
        0.0001,
        0.001,
        0.01,
    ]
    args.pgd_alpha = float(max(0.0, args.pgd_alpha))
    args.pgd_steps = max(1, int(args.pgd_steps))
    args.exit_flops_gflops = parse_float_list(args.exit_flops_gflops, "exit FLOPs") or []
    args.training_flops_per_client_round_tflops = float(max(0.0, args.training_flops_per_client_round_tflops))
    args.fault_trials = max(1, int(args.fault_trials))
    args.reliability_failure_drop = float(max(0.0, args.reliability_failure_drop))
    if args.fault_seed < 0:
        args.fault_seed = int(args.seed)
    args.fault_probability = float(min(1.0, max(0.0, args.fault_probability)))
    args.reliability_lambda = float(max(0.0, args.reliability_lambda))
    args.best_exit_reliability_tolerance = float(max(0.0, args.best_exit_reliability_tolerance))
    args.reliability_ft_rounds = max(1, int(args.reliability_ft_rounds))
    args.reliability_ft_epochs = max(1, int(args.reliability_ft_epochs))
    args.reliability_ft_lr = float(max(0.0, args.reliability_ft_lr))
    args.reliability_max_batches = max(0, int(args.reliability_max_batches))
    if args.reliability_pipeline:
        args.reliability_eval = True
        args.reliability_aware_ft = True

    return args


def parse_always_full_clients(spec: str, num_users: int) -> set[int]:
    out: set[int] = set()
    if not spec or not str(spec).strip():
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            cid = int(part)
        except ValueError:
            print(f"  [warn] always_full_clients: skip invalid token {part!r}")
            continue
        if 0 <= cid < num_users:
            out.add(cid)
        else:
            print(f"  [warn] always_full_clients: id {cid} out of range [0, {num_users}); skipped")
    return out


def apply_min_exit_floor(assignments: dict[int, int], min_exit: int, model_depth: int) -> dict[int, int]:
    if min_exit <= 1:
        return dict(assignments)
    return {cid: min(model_depth, max(int(exit_idx), int(min_exit))) for cid, exit_idx in assignments.items()}


def parse_float_list(raw_values, arg_name):
    """
    Parse comma-separated or space-separated float CLI values.

    Examples accepted:
      --fgsm_epsilons 0.0001,0.001,0.01
      --fgsm_epsilons 0.0001 0.001 0.01
    """
    if raw_values is None:
        return []

    if isinstance(raw_values, (float, int)):
        raw_values = [str(raw_values)]
    elif isinstance(raw_values, str):
        raw_values = [raw_values]

    parsed = []
    for item in raw_values:
        for token in str(item).split(","):
            token = token.strip()
            if not token:
                continue
            try:
                value = float(token)
            except ValueError:
                raise SystemExit(f"Invalid {arg_name} value: {token!r}")
            if value < 0:
                raise SystemExit(f"{arg_name} values must be non-negative, got: {value}")
            parsed.append(value)

    return parsed


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_client_requirements(client_id, num_classes):
    """Per-client SLO-style knobs (simulated). ``task_num_classes`` encodes how fine-grained
    the *task* is meant to be for that client (story for the advisor), not inferred from
    local CIFAR entropy. Exit depth when ``--exit_assignment requirement`` is chosen only
    via ``find_min_exit_for_requirements`` using measured per-exit accuracy + these budgets.
    """
    profiles = [
        {
            "target_accuracy": 80.0,
            "latency_budget_ms": 25.0,
            "hardware_score": 0.3,
            "throughput_priority": 0.8,
            "task_num_classes": 2,
        },
        {
            "target_accuracy": 85.0,
            "latency_budget_ms": 40.0,
            "hardware_score": 0.5,
            "throughput_priority": 0.6,
            "task_num_classes": 5,
        },
        {
            "target_accuracy": 90.0,
            "latency_budget_ms": 70.0,
            "hardware_score": 0.9,
            "throughput_priority": 0.3,
            "task_num_classes": num_classes,
        },
    ]

    return profiles[client_id % len(profiles)]


def print_separator(char="=", length=80):
    print(char * length)


def print_client_analysis(
    client_id,
    train_loss,
    train_acc,
    eval_loss,
    eval_acc,
    num_samples,
    assigned_exit,
    complexity_score,
    class_dist=None,
    model_depth: int = DEPTH,
):
    print(f"  â”Œâ”€ Client {client_id}")
    print(f"  â”‚  Samples: {num_samples}")
    print(f"  â”‚  Assigned Exit: {assigned_exit}/{model_depth} | Data diagnostic (entropy/conf): {complexity_score:.4f}")
    print(f"  â”‚  Training   â†’ Loss: {train_loss:.4f} | Accuracy: {train_acc:.2f}%")
    print(f"  â”‚  Evaluation â†’ Loss: {eval_loss:.4f} | Accuracy: {eval_acc:.2f}%")
    if class_dist:
        classes = ", ".join([f"{k}:{v}" for k, v in sorted(class_dist.items())])
        print(f"  â”‚  Class Distribution: {classes}")
    print(f"  â””{'â”€' * 50}")


def normalize_series(values):
    values = np.array(values, dtype=np.float64)
    if len(values) == 0:
        return values
    min_value = values.min()
    max_value = values.max()
    if np.isclose(max_value, min_value):
        return np.zeros_like(values)
    return (values - min_value) / (max_value - min_value)


def compute_client_complexities(clients, global_weights, probe_exit):
    profiles = []
    for client in clients:
        profile = client.compute_complexity_profile(global_weights, probe_exit=probe_exit)
        profile["client_id"] = client.client_id
        profiles.append(profile)

    entropy_norm = normalize_series([profile["label_entropy"] for profile in profiles])
    confidence_norm = normalize_series([1.0 - profile["mean_shallow_confidence"] for profile in profiles])

    for idx, profile in enumerate(profiles):
        composite = 0.65 * entropy_norm[idx] + 0.35 * confidence_norm[idx]
        profile["normalized_entropy"] = float(entropy_norm[idx])
        profile["normalized_low_confidence"] = float(confidence_norm[idx])
        profile["complexity_score"] = float(composite)
    return profiles


def assign_client_exits(clients, complexity_profiles, policy, uniform_exit, model_depth: int):
    if not clients:
        return {}

    uniform_exit = max(1, min(uniform_exit, model_depth))
    exits = list(range(1, model_depth + 1))
    assignments = {}
    if policy == "uniform":
        for client in clients:
            assignments[client.client_id] = uniform_exit
        return assignments

    if policy == "full":
        for client in clients:
            assignments[client.client_id] = model_depth
        return assignments

    reverse = policy == "inverse"
    ranked_profiles = sorted(complexity_profiles, key=lambda profile: profile["complexity_score"], reverse=reverse)

    if len(ranked_profiles) == 1:
        assignments[ranked_profiles[0]["client_id"]] = exits[-1]
        return assignments

    for rank, profile in enumerate(ranked_profiles):
        mapped_idx = int(round(rank * (len(exits) - 1) / (len(ranked_profiles) - 1)))
        assignments[profile["client_id"]] = exits[mapped_idx]

    return assignments


def assign_client_exits_by_requirements(clients, global_weights):
    assignments = {}
    assignment_details = {}
    for client in clients:
        selected_exit, details = client.find_min_exit_for_requirements(global_weights)
        assignments[client.client_id] = selected_exit
        details = dict(details)
        details["mode"] = "requirement"
        assignment_details[client.client_id] = details
    return assignments, assignment_details


def compute_exit_assignments(
    clients,
    global_weights,
    complexity_profiles,
    exit_assignment,
    allocation_policy,
    uniform_exit,
    min_exit=1,
    model_depth: int = DEPTH,
):
    """Dispatch exit selection: requirement-aware, complexity-ranked, or fixed uniform/full; then apply min_exit floor."""
    uniform_exit = max(1, min(int(uniform_exit), model_depth))

    if exit_assignment == "uniform":
        assignments = {c.client_id: uniform_exit for c in clients}
        details = {c.client_id: {"mode": "uniform", "selected_exit": uniform_exit} for c in clients}
    elif exit_assignment == "full":
        assignments = {c.client_id: model_depth for c in clients}
        details = {c.client_id: {"mode": "full", "selected_exit": model_depth} for c in clients}
    elif exit_assignment == "complexity":
        assignments = assign_client_exits(
            clients,
            complexity_profiles,
            policy=allocation_policy,
            uniform_exit=uniform_exit,
            model_depth=model_depth,
        )
        details = {
            cid: {
                "mode": "complexity",
                "policy": allocation_policy,
                "selected_exit": exit_idx,
            }
            for cid, exit_idx in assignments.items()
        }
    else:
        assignments, details = assign_client_exits_by_requirements(clients, global_weights)

    before_floor = dict(assignments)
    assignments = apply_min_exit_floor(before_floor, min_exit, model_depth)
    for cid, e_new in assignments.items():
        det = details.setdefault(cid, {})
        e_old = before_floor[cid]
        det["selected_exit"] = e_new
        if min_exit > 1 and e_new != e_old:
            det["pre_min_exit_floor"] = e_old
            det["min_exit_floor"] = min_exit

    return assignments, details


def print_assignment_table(clients, exit_assignment="requirement"):
    print_separator("-")
    title = {
        "requirement": "CLIENT EXIT ASSIGNMENT (requirement + data metrics)",
        "complexity": "CLIENT EXIT ASSIGNMENT (complexity-ranked)",
        "uniform": "CLIENT EXIT ASSIGNMENT (uniform)",
        "full": "CLIENT EXIT ASSIGNMENT (full depth)",
    }.get(exit_assignment, "CLIENT EXIT ASSIGNMENT")
    print(title)
    print_separator("-")
    print("  Client | Samples | TargetAcc | Latency | HW   | Entropy | Conf. | Score  | Exit")
    print("  " + "-" * 88)

    for client in sorted(clients, key=lambda c: c.client_id):
        stats = client.complexity_breakdown
        req = client.get_requirement_profile()

        print(
            f"  {client.client_id:6d} | "
            f"{client.num_samples:7d} | "
            f"{req.get('target_accuracy', 0.0):9.1f} | "
            f"{req.get('latency_budget_ms', 0.0):7.1f} | "
            f"{req.get('hardware_score', 0.0):4.2f} | "
            f"{stats.get('label_entropy', 0.0):7.4f} | "
            f"{stats.get('mean_shallow_confidence', 0.0):5.3f} | "
            f"{client.complexity_score:6.4f} | "
            f"{client.assigned_exit:4d}"
        )



def save_results_log(path, results_log):
    if not path:
        return
    import os
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(results_log, f, indent=2, default=str)
    os.replace(tmp_path, path)

def summarize_client_metrics(client_metrics):
    if not client_metrics:
        return {"mean_accuracy": 0.0, "worst_accuracy": 0.0}
    accuracies = [metrics["accuracy"] for metrics in client_metrics.values()]
    return {"mean_accuracy": float(sum(accuracies) / len(accuracies)), "worst_accuracy": float(min(accuracies))}




def state_dict_size_mb(state_dict):
    """Approximate size of a PyTorch state_dict in megabytes."""
    total_bytes = 0
    for tensor in state_dict.values():
        if torch.is_tensor(tensor):
            total_bytes += tensor.numel() * tensor.element_size()
    return total_bytes / (1024 ** 2)


def find_convergence_round(rounds, patience=5, min_delta=0.1):
    """
    Estimate the communication round where global accuracy converged.

    Convergence is defined as `patience` consecutive rounds without an
    improvement larger than `min_delta` percentage points.
    """
    if not rounds:
        return None

    best = -1.0
    wait = 0
    for item in rounds:
        acc = float(item.get("global_acc", 0.0))
        if acc > best + min_delta:
            best = acc
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            return int(item.get("round"))

    return int(rounds[-1].get("round"))


def average_round_time(rounds):
    if not rounds:
        return 0.0
    return float(sum(r.get("round_time_sec", 0.0) for r in rounds) / len(rounds))


def total_transmitted_mb(rounds):
    return float(sum(r.get("transmitted_mb", 0.0) for r in rounds))


def should_stop_early(results_log, current_acc, round_number, args):
    """Return (should_stop, reason) for target-accuracy or convergence-based early stopping."""
    if round_number < args.early_stop_min_rounds:
        return False, ""

    if args.early_stop_acc > 0 and current_acc >= args.early_stop_acc:
        return True, (
            f"target accuracy reached: {current_acc:.2f}% >= "
            f"{args.early_stop_acc:.2f}%"
        )

    if args.convergence_patience > 0 and len(results_log.get("rounds", [])) >= args.convergence_patience + 1:
        conv_round = find_convergence_round(
            results_log["rounds"],
            patience=args.convergence_patience,
            min_delta=args.convergence_min_delta,
        )
        if conv_round is not None and int(conv_round) <= int(round_number):
            return True, (
                f"convergence detected at round {conv_round} "
                f"(patience={args.convergence_patience}, "
                f"min_delta={args.convergence_min_delta})"
            )

    return False, ""


def build_threshold_methodology(args):
    """
    Structured methodology notes saved into the JSON result file so the report can
    clearly explain how each thresholding method works.
    """
    return {
        "fixed_threshold": {
            "description": "A sample exits at the first branch where max softmax confidence exceeds a fixed threshold.",
            "rule": "exit if max(p_l(y|x)) >= T_fixed",
            "threshold": args.fixed_threshold,
        },
        "global_resource_aware": {
            "description": (
                "A global adaptive rule changes the threshold per input using uncertainty-based "
                "difficulty and a resource-saving term."
            ),
            "rule": "T_l(x) = clip(T_base + lambda_d * Difficulty_l(x) - lambda_c * Resource_l, T_min, T_max)",
            "difficulty": "Difficulty is computed from predictive uncertainty, using normalized entropy and low confidence.",
            "resource_term": "The resource term lowers the threshold at shallower exits to encourage computation saving.",
            "base_threshold": args.adaptive_base_threshold,
            "difficulty_weight": args.adaptive_difficulty_weight,
            "resource_weight": args.adaptive_resource_weight,
        },
        "client_specific": {
            "description": (
                "Each client receives a threshold based on its local data complexity score. "
                "More heterogeneous or difficult clients use higher thresholds and therefore tend to exit deeper."
            ),
            "rule": "T_i = clip(T_base + lambda_d * S_i, T_min, T_max)",
            "client_complexity": "S_i is the client complexity score estimated from label entropy and shallow-exit confidence.",
            "base_threshold": args.adaptive_base_threshold,
            "difficulty_weight": args.adaptive_difficulty_weight,
        },
        "robustness_aware": {
            "description": (
                "The proposed method incorporates robustness risk into threshold selection. "
                "Samples with high uncertainty or low confidence are treated as more fragile and are pushed to deeper exits."
            ),
            "rule": "T_l(x) = clip(T_base + lambda_d * Difficulty_l(x) + lambda_r * RobustnessRisk_l(x) - lambda_c * Resource_l, T_min, T_max)",
            "robustness_risk": "Robustness risk is estimated from uncertainty indicators such as normalized entropy and low confidence.",
            "intuition": "Higher robustness risk increases the threshold, preventing fragile samples from exiting too early.",
            "base_threshold": args.adaptive_base_threshold,
            "difficulty_weight": args.adaptive_difficulty_weight,
            "robustness_weight": args.robustness_weight,
            "resource_weight": args.adaptive_resource_weight,
        },
        "attacks": {
            "fgsm": {
                "description": "Single-step gradient sign attack used only during evaluation.",
                "epsilons": args.fgsm_epsilons,
            },
            "pgd": {
                "description": "Iterative projected gradient attack used only during evaluation.",
                "enabled": args.pgd_eval,
                "epsilons": args.pgd_epsilons,
                "alpha": args.pgd_alpha,
                "steps": args.pgd_steps,
                "random_start": args.pgd_random_start,
            },
        },
    }


def _avg_inference_flops_from_exit_distribution(exit_percentages, exit_flops_gflops):
    if not exit_percentages or not exit_flops_gflops:
        return None
    n = min(len(exit_percentages), len(exit_flops_gflops))
    return float(sum((exit_percentages[i] / 100.0) * exit_flops_gflops[i] for i in range(n)))


def _method_summary_row(method_name, result, args, attack_results=None):
    """Create one row for the final thesis comparison table."""
    if result is None:
        result = {}

    exit_percentages = result.get("exit_percentages", [])
    row = {
        "method": method_name,
        "clean_accuracy": result.get("accuracy"),
        "loss": result.get("loss"),
        "avg_exit_depth": result.get("avg_depth"),
        "compute_saved_percent": result.get("compute_saved"),
        "exit_percentages": exit_percentages,
        "exit_counts": result.get("exit_counts", []),
        "inference_time_ms_per_sample": result.get("inference_time_ms_per_sample"),
        "avg_inference_flops_gflops": _avg_inference_flops_from_exit_distribution(
            exit_percentages,
            args.exit_flops_gflops,
        ),
        "training_flops_per_client_round_tflops": (
            args.training_flops_per_client_round_tflops
            if args.training_flops_per_client_round_tflops > 0
            else None
        ),
        "energy": args.energy_note,
        "fgsm_accuracy": {},
        "pgd_accuracy": {},
    }

    attack_results = attack_results or {}
    for eps, methods in attack_results.get("fgsm", {}).items():
        if method_name in methods and isinstance(methods[method_name], dict):
            row["fgsm_accuracy"][eps] = methods[method_name].get("accuracy")
    for eps, methods in attack_results.get("pgd", {}).items():
        if method_name in methods and isinstance(methods[method_name], dict):
            row["pgd_accuracy"][eps] = methods[method_name].get("accuracy")

    return row


def build_final_summary_table(args, depth, final_acc, final_loss, adaptive_results):
    """Build a paper-ready comparison table directly inside the JSON output.

    The full-depth baseline is preferably measured with
    server.evaluate_full_depth_baseline(test_loader), so that it also contains
    inference time. If that measured result is missing, we fall back to the
    final full-depth accuracy/loss.
    """
    full_exit_percentages = [0.0] * depth
    full_exit_percentages[-1] = 100.0

    measured_full_depth = adaptive_results.get("full_depth_baseline")
    if measured_full_depth:
        full_depth_result = measured_full_depth
    else:
        full_depth_result = {
            "accuracy": final_acc,
            "loss": final_loss,
            "avg_depth": float(depth),
            "compute_saved": 0.0,
            "exit_counts": [],
            "exit_percentages": full_exit_percentages,
            "inference_time_ms_per_sample": None,
        }

    attack_results = {
        "fgsm": adaptive_results.get("fgsm", {}),
        "pgd": adaptive_results.get("pgd", {}),
    }

    table = [
        _method_summary_row("full_depth_baseline", full_depth_result, args, attack_results),
        _method_summary_row("fixed_threshold", adaptive_results.get("fixed_threshold"), args, attack_results),
        _method_summary_row("global_resource_aware", adaptive_results.get("global_resource_aware"), args, attack_results),
        _method_summary_row("client_specific", adaptive_results.get("client_specific"), args, attack_results),
        _method_summary_row("robustness_aware", adaptive_results.get("robustness_aware"), args, attack_results),
    ]

    return {
        "columns": [
            "method",
            "clean_accuracy",
            "fgsm_accuracy",
            "pgd_accuracy",
            "avg_exit_depth",
            "compute_saved_percent",
            "exit_percentages",
            "avg_inference_flops_gflops",
            "training_flops_per_client_round_tflops",
            "inference_time_ms_per_sample",
            "energy",
        ],
        "rows": table,
    }


def _unique_checkpoint_path(path):
    """Avoid silently overwriting a checkpoint from a different run."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    suffix = 1
    while os.path.exists(f"{root}_{suffix}{ext}"):
        suffix += 1
    return f"{root}_{suffix}{ext}"


def save_model_checkpoint(server, args, phase, filename):
    os.makedirs(args.reliability_checkpoint_dir, exist_ok=True)
    path = _unique_checkpoint_path(os.path.join(args.reliability_checkpoint_dir, filename))
    state = {
        "phase": phase,
        "seed": int(args.seed),
        "args": vars(args),
        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in server.get_weights().items()
        },
    }
    torch.save(state, path)
    print(f"  Reliability checkpoint saved: {path}")
    return path


def evaluate_reliability_snapshot(server, clients, test_loader, args, seed_offset=0):
    print("\n  PARAMETER-FAULT RELIABILITY EVALUATION")
    print("-" * 50)
    print(
        f"  trials/exit={args.fault_trials} | failure_drop>{args.reliability_failure_drop:.2f} pp | "
        f"max_batches={args.reliability_max_batches or 'all'}"
    )
    global_results = server.evaluate_reliability(
        test_loader,
        fault_trials=args.fault_trials,
        failure_drop_pp=args.reliability_failure_drop,
        seed=args.fault_seed + int(seed_offset),
        max_batches=args.reliability_max_batches,
    )
    client_results = {}
    global_weights = server.get_weights()
    for client in clients:
        print(f"  Reliability: client {client.client_id}")
        client_results[str(client.client_id)] = client.evaluate_reliability(
            global_weights,
            batch_size=args.local_bs,
            fault_trials=args.fault_trials,
            failure_drop_pp=args.reliability_failure_drop,
            seed=args.fault_seed + int(seed_offset) + (client.client_id + 1) * 1_000_003,
            max_batches=args.reliability_max_batches,
        )
    return {"global": global_results, "clients": client_results}


def run_reliability_finetuning(server, clients, test_loader, args):
    history = []
    print("\n")
    print_separator("=")
    print("  RELIABILITY-AWARE FEDERATED FINE-TUNING")
    print_separator("=")

    for ft_round in range(args.reliability_ft_rounds):
        global_weights = server.get_weights()
        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)
        client_updates = []
        losses = []
        accs = []

        print(
            f"\n  Reliability FT round {ft_round + 1}/{args.reliability_ft_rounds} | "
            f"lr={args.reliability_ft_lr:.6f}"
        )
        for idx in tqdm(idxs_users, desc=f"Reliability FT {ft_round + 1}", leave=False):
            client = clients[int(idx)]
            update, loss, acc = client.train(
                global_weights,
                epochs=args.reliability_ft_epochs,
                batch_size=args.local_bs,
                lr=args.reliability_ft_lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                mixup_alpha=args.mixup_alpha,
                cutmix_alpha=args.cutmix_alpha,
                cutmix_prob=args.cutmix_prob,
                warmup_epochs=0,
                drop_path_rate=args.drop_path,
                mu=args.fedprox_mu,
                distill_weight=args.distill_weight,
                distill_temp=args.distill_temp,
                lr_schedule=args.lr_schedule,
                attn_drop_rate=args.attn_drop,
                train_max_exit_idx=None,
                reliability_aware_ft=True,
                fault_probability=args.fault_probability,
                reliability_lambda=args.reliability_lambda,
                fault_seed=args.fault_seed + 50_000_000 + (ft_round + 1) * 100_000 + int(idx),
            )
            client_updates.append(copy.deepcopy(update))
            losses.append(float(loss))
            accs.append(float(acc))

        server.aggregate(client_updates)
        _, global_acc, _ = server.evaluate(test_loader)
        history.append(
            {
                "round": ft_round + 1,
                "participating_clients": [int(i) for i in idxs_users],
                "mean_train_loss": float(sum(losses) / len(losses)) if losses else 0.0,
                "mean_train_accuracy": float(sum(accs) / len(accs)) if accs else 0.0,
                "global_test_accuracy": float(global_acc),
            }
        )
    return history


def build_reliability_comparison(before, after, best_exits, depth):
    global_key = f"exit_{depth}"
    comparison = {
        "global_full_depth_before": before["global"].get(global_key, {}),
        "global_full_depth_after": after["global"].get(global_key, {}),
        "clients_at_selected_exits": {},
    }
    for client_id, selected in best_exits.items():
        exit_key = f"exit_{selected['selected_exit']}"
        comparison["clients_at_selected_exits"][client_id] = {
            "selected_exit": selected["selected_exit"],
            "before": before["clients"].get(client_id, {}).get(exit_key, {}),
            "after": after["clients"].get(client_id, {}).get(exit_key, {}),
        }
    return comparison


def run_reliability_pipeline(server, clients, test_loader, args):
    print("\n")
    print_separator("=")
    print("  RELIABILITY PIPELINE")
    print_separator("=")
    print("  Fault model: transient single-bit upset in an active FP32 parameter")
    print("  Note: depth-based compute saving is a proxy, not measured FLOPs.")

    clean_checkpoint = save_model_checkpoint(server, args, "clean_baseline", "clean_model.pt")
    before = evaluate_reliability_snapshot(server, clients, test_loader, args, seed_offset=0)

    fine_tuning_history = run_reliability_finetuning(server, clients, test_loader, args)
    reliability_checkpoint = save_model_checkpoint(
        server, args, "reliability_aware_finetuned", "reliability_model.pt"
    )

    after = evaluate_reliability_snapshot(server, clients, test_loader, args, seed_offset=10_000_000)

    best_exits = {}
    for client in clients:
        client_key = str(client.client_id)
        selected = select_best_reliable_exit(
            after["clients"][client_key],
            tolerance_pp=args.best_exit_reliability_tolerance,
            depth=args.depth,
        )
        best_exits[client_key] = selected
        # Apply the personalized reliable exit for subsequent deployment/evaluation.
        client.set_assignment(
            selected["selected_exit"],
            complexity_score=client.complexity_score,
            complexity_breakdown=client.complexity_breakdown,
        )
        print(
            f"  Client {client_key}: reliable exit={selected['selected_exit']}/{args.depth} | "
            f"faulty_acc={selected['faulty_accuracy']:.2f}% | "
            f"depth-proxy saved={selected['compute_saved_percent']:.1f}%"
        )

    return {
        "fault_model": "transient_single_bit_fp32_parameter_upset",
        "failure_definition": f"faulty accuracy drop > {args.reliability_failure_drop} percentage points",
        "before_finetuning": before,
        "after_finetuning": after,
        "best_exits": best_exits,
        "comparison": build_reliability_comparison(before, after, best_exits, args.depth),
        "fine_tuning_history": fine_tuning_history,
        "checkpoints": {
            "clean": clean_checkpoint,
            "reliability_aware": reliability_checkpoint,
        },
    }


def main():
    args = get_args()
    set_seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    ds_cfg = get_dataset_config(args.dataset)
    num_classes = ds_cfg["num_classes"]
    class_names = ds_cfg["class_names"]

    print_separator()
    print(f"  FEDERATED LEARNING - {args.dataset.upper()} EXPERIMENT")
    print_separator()
    print(f"\nDevice: {device}  |  Clients: {args.num_users}  |  Classes: {num_classes}")
    print(f"Partition: {args.partition_strategy}  |  IID flag: {args.iid}  |  random_ratio: {args.random_ratio}  |  dirichlet_alpha: {args.dirichlet_alpha}")
    print(f"Exit assignment: {args.exit_assignment}  |  allocation_policy (complexity only): {args.allocation_policy}")
    print(
        f"Min exit floor: {args.min_exit}  |  Full-depth every: {args.full_depth_every} rounds "
        f"|  Always-full clients: {args.always_full_clients or 'none'}"
    )
    print(f"Warmup full-depth rounds: {args.warmup_full_rounds} (0 = off)")
    print(f"LR: {args.lr}  |  Schedule: {args.lr_schedule}")
    print(f"FedProx mu: {args.fedprox_mu}  |  Server Momentum: {args.server_momentum}")
    print(f"Self-Distillation: weight={args.distill_weight}, temp={args.distill_temp}")
    print(
        f"ViT: dim={args.embed_dim} depth={args.depth} heads={args.num_heads} mlp_drop={args.mlp_drop}  |  "
        f"RandAugment: {args.use_randaugment}  |  Mixup: {args.mixup_alpha}  |  CutMix: {args.cutmix_alpha}  |  "
        f"DropPath: {args.drop_path}"
    )
    print(
        f"Robustness eval: {args.robustness_eval} | FGSM eps: {args.fgsm_epsilons} | "
        f"PGD eval: {args.pgd_eval} | PGD eps: {args.pgd_epsilons} | "
        f"PGD alpha: {args.pgd_alpha} | PGD steps: {args.pgd_steps}"
    )
    print()
    print(
        f"Parameter-fault reliability: pipeline={args.reliability_pipeline} | eval={args.reliability_eval} | "
        f"trials/exit={args.fault_trials} | fault_prob={args.fault_probability} | lambda={args.reliability_lambda}"
    )

    print(f"Loading {args.dataset.upper()} dataset...")
    trainset, testset = load_data(
        root=args.data_root,
        use_augmentation=True,
        dataset_name=args.dataset,
        use_randaugment=args.use_randaugment,
    )
    # Same underlying sample order as trainset; no random augs so difficulty / splits are stable.
    partition_trainset, _ = load_data(
        root=args.data_root,
        use_augmentation=False,
        dataset_name=args.dataset,
        use_randaugment=False,
    )

    print(f"Partitioning data among {args.num_users} clients (no-augmentation view for indices only)...")
    user_groups, partition_metadata = partition_data(
        partition_trainset,
        args.num_users,
        iid=args.iid,
        seed=args.seed,
        return_metadata=True,
        num_classes=num_classes,
        strategy=args.partition_strategy,
        random_ratio=args.random_ratio,
        dirichlet_alpha=args.dirichlet_alpha,
    )

    vit_cfg = {
        "embed_dim": args.embed_dim,
        "depth": args.depth,
        "num_heads": args.num_heads,
        "mlp_dropout": args.mlp_drop,
    }
    depth = args.depth

    server = Server(
        device=device,
        drop_path_rate=args.drop_path,
        num_classes=num_classes,
        server_momentum=args.server_momentum,
        attn_drop_rate=args.attn_drop,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_dropout=args.mlp_drop,
    )

    clients = []
    print_separator("-")
    print("INITIALIZING CLIENTS")
    print_separator("-")

    for i in range(args.num_users):
        client = Client(
            i,
            trainset,
            user_groups[i],
            device=device,
            partition_profile=partition_metadata.get(i, {}),
            num_classes=num_classes,
            requirements=build_client_requirements(i, num_classes),
            vit_config=vit_cfg,
        )
        clients.append(client)
        tier = partition_metadata.get(i, {}).get("tier", "unknown")
        print(f"  Client {i}: {client.num_samples} samples | tier={tier}")

    print()

    complexity_profiles = compute_client_complexities(clients, server.get_weights(), probe_exit=args.probe_exit)
    exit_assignments, exit_assignment_details = compute_exit_assignments(
        clients,
        server.get_weights(),
        complexity_profiles,
        exit_assignment=args.exit_assignment,
        allocation_policy=args.allocation_policy,
        uniform_exit=args.uniform_exit,
        min_exit=args.min_exit,
        model_depth=depth,
    )

    always_full_set = parse_always_full_clients(args.always_full_clients, args.num_users)

    for client in clients:
        profile = next(profile for profile in complexity_profiles if profile["client_id"] == client.client_id)

        assign_details = exit_assignment_details.get(client.client_id, {})
        profile["requirements"] = client.get_requirement_profile()
        profile["exit_assignment"] = assign_details

        client.set_assignment(
            assigned_exit=exit_assignments[client.client_id],
            complexity_score=profile["complexity_score"],
            complexity_breakdown=profile,
        )

    print_assignment_table(clients, exit_assignment=args.exit_assignment)
    print()

    test_loader = DataLoader(testset, batch_size=128, shuffle=False)

    print_separator()
    print("STARTING FEDERATED TRAINING")
    print_separator()

    current_lr = args.lr
    best_accuracy = 0.0
    results_log = {"args": vars(args), "methodology": build_threshold_methodology(args), "rounds": [], "final": {}}

    for round_idx in range(args.rounds):
        round_start_time = time.time()
        global_weights = server.get_weights()

        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)

        client_updates = []
        local_losses = []
        local_accs = []

        print(f"\n{'=' * 80}")
        print(f"  ROUND {round_idx + 1}/{args.rounds} | Learning Rate: {current_lr:.6f}")
        print(f"{'=' * 80}")

        full_depth_sync = args.full_depth_every > 0 and (round_idx + 1) % args.full_depth_every == 0
        warmup_full = round_idx < args.warmup_full_rounds
        if full_depth_sync:
            print(f"\n  [Full-depth sync] All participating clients train full model this round (exit {depth}).")
        if warmup_full and round_idx == 0 and args.warmup_full_rounds > 0:
            print(
                f"\n  [Warmup full-depth] Rounds 1â€“{args.warmup_full_rounds}: all clients train deepest exit "
                f"(then assigned early-exit depths apply)."
            )

        print("\n  LOCAL TRAINING PHASE")
        print("-" * 50)

        round_client_stats = {}

        for idx in tqdm(idxs_users, desc=f"Training Round {round_idx + 1}", leave=False):
            client = clients[idx]
            train_max = None
            if warmup_full or full_depth_sync or idx in always_full_set:
                train_max = depth - 1
            update, loss, acc = client.train(
                global_weights,
                epochs=args.epochs,
                batch_size=args.local_bs,
                lr=current_lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                mixup_alpha=args.mixup_alpha,
                cutmix_alpha=args.cutmix_alpha,
                cutmix_prob=args.cutmix_prob,
                warmup_epochs=args.warmup_epochs,
                drop_path_rate=args.drop_path,
                mu=args.fedprox_mu,
                distill_weight=args.distill_weight,
                distill_temp=args.distill_temp,
                lr_schedule=args.lr_schedule,
                attn_drop_rate=args.attn_drop,
                train_max_exit_idx=train_max,
                reliability_aware_ft=(args.reliability_aware_ft and not args.reliability_pipeline),
                fault_probability=args.fault_probability,
                reliability_lambda=args.reliability_lambda,
                fault_seed=args.fault_seed + (round_idx + 1) * 100_000 + int(idx),
            )
            client_updates.append(copy.deepcopy(update))
            local_losses.append(loss)
            local_accs.append(acc)

            round_client_stats[idx] = {
                "train_loss": loss,
                "train_acc": acc,
                "num_samples": client.num_samples,
                "assigned_exit": client.assigned_exit,
                "complexity_score": client.complexity_score,
            }

        _, coverage_stats = server.aggregate(client_updates)

        round_time_sec = time.time() - round_start_time
        model_mb = state_dict_size_mb(global_weights)
        transmitted_mb = model_mb * len(idxs_users) * 2  # server->clients + clients->server

        just_finished_warmup = (
            args.warmup_full_rounds > 0 and (round_idx + 1) == args.warmup_full_rounds and round_idx < args.rounds - 1
        )

        if just_finished_warmup:
            print(
                f"\n  [Post-warmup Re-assignment] Round {round_idx + 1}: re-computing exits after full-depth warmup..."
            )
            complexity_profiles = compute_client_complexities(clients, server.get_weights(), probe_exit=args.probe_exit)
            exit_assignments, exit_assignment_details = compute_exit_assignments(
                clients,
                server.get_weights(),
                complexity_profiles,
                exit_assignment=args.exit_assignment,
                allocation_policy=args.allocation_policy,
                uniform_exit=args.uniform_exit,
                min_exit=args.min_exit,
                model_depth=depth,
            )
            for client in clients:
                profile = next(p for p in complexity_profiles if p["client_id"] == client.client_id)
                assign_details = exit_assignment_details.get(client.client_id, {})
                profile["requirements"] = client.get_requirement_profile()
                profile["exit_assignment"] = assign_details
                client.set_assignment(
                    assigned_exit=exit_assignments[client.client_id],
                    complexity_score=profile["complexity_score"],
                    complexity_breakdown=profile,
                )
            print_assignment_table(clients, exit_assignment=args.exit_assignment)

        if (
            not just_finished_warmup
            and args.reassign_interval > 0
            and (round_idx + 1) % args.reassign_interval == 0
            and round_idx < args.rounds - 1
        ):
            print(f"\n  [Dynamic Re-assignment] Round {round_idx + 1}: re-computing client complexities...")
            complexity_profiles = compute_client_complexities(clients, server.get_weights(), probe_exit=args.probe_exit)
            exit_assignments, exit_assignment_details = compute_exit_assignments(
                clients,
                server.get_weights(),
                complexity_profiles,
                exit_assignment=args.exit_assignment,
                allocation_policy=args.allocation_policy,
                uniform_exit=args.uniform_exit,
                min_exit=args.min_exit,
                model_depth=depth,
            )
            for client in clients:
                profile = next(p for p in complexity_profiles if p["client_id"] == client.client_id)
                assign_details = exit_assignment_details.get(client.client_id, {})
                profile["requirements"] = client.get_requirement_profile()
                profile["exit_assignment"] = assign_details
                client.set_assignment(
                    assigned_exit=exit_assignments[client.client_id],
                    complexity_score=profile["complexity_score"],
                    complexity_breakdown=profile,
                )
            print_assignment_table(clients, exit_assignment=args.exit_assignment)

        print("\n  PER-CLIENT ANALYSIS (After Aggregation)")
        print("-" * 50)

        for idx in sorted(round_client_stats.keys()):
            client = clients[idx]
            eval_loss, eval_acc = client.evaluate(server.get_weights())
            class_dist = get_class_distribution(trainset, user_groups[idx])

            print_client_analysis(
                client_id=idx,
                train_loss=round_client_stats[idx]["train_loss"],
                train_acc=round_client_stats[idx]["train_acc"],
                eval_loss=eval_loss,
                eval_acc=eval_acc,
                num_samples=round_client_stats[idx]["num_samples"],
                assigned_exit=client.assigned_exit,
                complexity_score=client.complexity_score,
                class_dist=class_dist,
                model_depth=depth,
            )

        test_loss, test_acc, per_class_acc = server.evaluate(test_loader, class_names=class_names)

        if test_acc > best_accuracy:
            best_accuracy = test_acc

        avg_train_loss = sum(local_losses) / len(local_losses)
        avg_train_acc = sum(local_accs) / len(local_accs)
        participating_metrics = server.evaluate_on_clients([clients[idx] for idx in idxs_users])
        client_summary = summarize_client_metrics(participating_metrics)
        per_exit_metrics = server.evaluate_per_exit(test_loader)

        print("\n  GLOBAL MODEL EVALUATION")
        print("-" * 50)
        print(f"  Average Training Loss: {avg_train_loss:.4f}")
        print(f"  Average Training Accuracy: {avg_train_acc:.2f}%")
        print("  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
        print(f"  Global Test Loss: {test_loss:.4f}")
        print(f"  Global Test Accuracy: {test_acc:.2f}%")
        print(f"  Mean Client Accuracy (@assigned exits): {client_summary['mean_accuracy']:.2f}%")
        print(f"  Worst Client Accuracy (@assigned exits): {client_summary['worst_accuracy']:.2f}%")
        print(f"  Best Accuracy So Far: {best_accuracy:.2f}%")
        deep_keys = [
            key for key, contributors in coverage_stats.items() if key.startswith("blocks.") and contributors > 0
        ]
        print(f"  Updated Parameter Tensors This Round: {sum(1 for c in coverage_stats.values() if c > 0)}")
        print(f"  Deep Block Coverage Entries: {len(deep_keys)}")
        print(f"  Model Size: {model_mb:.2f} MB")
        print(f"  Transmitted Data This Round: {transmitted_mb:.2f} MB")
        print(f"  Training Time This Round: {round_time_sec:.2f} sec")

        if num_classes <= 20:
            print("\n  PER-CLASS ACCURACY")
            print("-" * 50)
            for class_name, class_acc in per_class_acc.items():
                bar = "â–ˆ" * int(class_acc / 5) + "â–‘" * (20 - int(class_acc / 5))
                print(f"  {class_name:12s} â”‚{bar}â”‚ {class_acc:.1f}%")

        print("\n  GLOBAL PER-EXIT DIAGNOSTIC")
        print("-" * 50)
        for exit_idx, metrics in per_exit_metrics.items():
            print(f"  Exit {exit_idx}: Loss={metrics['loss']:.4f} | Accuracy={metrics['accuracy']:.2f}%")

        server.evaluate_adaptive(test_loader)

        client_eval_metrics = {}
        for idx in idxs_users:
            eval_loss, eval_acc = clients[idx].evaluate(server.get_weights())
            client_eval_metrics[idx] = {
                "loss": eval_loss,
                "accuracy": eval_acc,
                "assigned_exit": clients[idx].assigned_exit,
                "complexity_score": clients[idx].complexity_score,
            }

        server.save_round_stats(round_idx, test_acc, test_loss, client_eval_metrics, per_class_acc)

        results_log["rounds"].append(
            {
                "round": round_idx + 1,
                "global_acc": test_acc,
                "global_loss": test_loss,
                "mean_client_acc": client_summary["mean_accuracy"],
                "worst_client_acc": client_summary["worst_accuracy"],
                "best_acc_so_far": best_accuracy,
                "lr": current_lr,
                "round_time_sec": round_time_sec,
                "participating_clients": int(len(idxs_users)),
                "model_size_mb": model_mb,
                "transmitted_mb": transmitted_mb,
                "per_exit": {str(k): v for k, v in per_exit_metrics.items()},
                "client_metrics": {str(k): v for k, v in client_eval_metrics.items()},
            }
        )

        should_stop, stop_reason = should_stop_early(
            results_log=results_log,
            current_acc=test_acc,
            round_number=round_idx + 1,
            args=args,
        )

        if should_stop:
            print("\n" + "=" * 80)
            print("  EARLY STOPPING TRIGGERED")
            print("=" * 80)
            print(f"  Round: {round_idx + 1}")
            print(f"  Reason: {stop_reason}")
            print(f"  Latest Global Accuracy: {test_acc:.2f}%")
            print(f"  Best Accuracy So Far: {best_accuracy:.2f}%")
            print("=" * 80)

            results_log["final"] = {
                "status": "early_stopped",
                "completed_rounds": round_idx + 1,
                "stopped_round": round_idx + 1,
                "stop_reason": stop_reason,
                "best_accuracy": best_accuracy,
                "latest_global_accuracy": test_acc,
                "latest_global_loss": test_loss,
                "convergence_round": find_convergence_round(
                    results_log["rounds"],
                    patience=max(1, args.convergence_patience) if args.convergence_patience > 0 else 5,
                    min_delta=args.convergence_min_delta,
                ),
                "total_transmitted_mb": total_transmitted_mb(results_log["rounds"]),
                "avg_round_time_sec": average_round_time(results_log["rounds"]),
            }
            if args.save_results:
                save_results_log(args.save_results, results_log)
            break

        if args.save_results:
            results_log["final"] = {
                "status": "in_progress",
                "completed_rounds": round_idx + 1,
                "best_accuracy": best_accuracy,
                "latest_global_accuracy": test_acc,
                "latest_global_loss": test_loss,
                "convergence_round": find_convergence_round(results_log["rounds"]),
                "total_transmitted_mb": total_transmitted_mb(results_log["rounds"]),
                "avg_round_time_sec": average_round_time(results_log["rounds"]),
            }
            save_results_log(args.save_results, results_log)
        current_lr *= args.lr_decay

    # â”€â”€â”€ Final Summary â”€â”€â”€
    print("\n")
    print_separator("=")
    print("  TRAINING COMPLETE - FINAL SUMMARY")
    print_separator("=")

    final_loss, final_acc, final_per_class = server.evaluate(test_loader, class_names=class_names)
    final_client_metrics = server.evaluate_on_clients(clients)
    final_client_summary = summarize_client_metrics(final_client_metrics)
    final_per_exit = server.evaluate_per_exit(test_loader)

    print(f"\n  Final Global Test Accuracy (All {depth} Layers): {final_acc:.2f}%")
    print(f"  Final Global Test Loss: {final_loss:.4f}")
    print(f"  Final Mean Client Accuracy (@assigned exits): {final_client_summary['mean_accuracy']:.2f}%")
    print(f"  Final Worst Client Accuracy (@assigned exits): {final_client_summary['worst_accuracy']:.2f}%")
    print(f"  Best Accuracy Achieved: {best_accuracy:.2f}%")

    print("\n  FULL-DEPTH BASELINE EVALUATION")
    print("-" * 50)

    adaptive_results = {}

    # Baseline row for the supervisor's final comparison table:
    # Original full-depth ViT without early-exit decision making.
    adaptive_results["full_depth_baseline"] = server.evaluate_full_depth_baseline(test_loader)

    print("\n  EARLY EXIT INFERENCE COMPARISON")
    print("-" * 50)

    if args.adaptive_eval:
        fixed_loss, fixed_acc, fixed_per_class, fixed_exit_counts = server.evaluate_adaptive(
            test_loader,
            threshold=args.fixed_threshold,
        )
        fixed_total = sum(fixed_exit_counts)
        fixed_summary = dict(getattr(server, "last_evaluation_result", {}) or {})
        fixed_summary.update({
            "threshold": args.fixed_threshold,
            "loss": fixed_loss,
            "accuracy": fixed_acc,
            "exit_counts": fixed_exit_counts,
            "exit_percentages": [
                100.0 * count / fixed_total if fixed_total > 0 else 0.0
                for count in fixed_exit_counts
            ],
        })
        adaptive_results["fixed_threshold"] = fixed_summary

        adaptive_results["global_resource_aware"] = server.evaluate_resource_aware_adaptive(
            test_loader,
            base_threshold=args.adaptive_base_threshold,
            min_threshold=args.adaptive_min_threshold,
            max_threshold=args.adaptive_max_threshold,
            difficulty_weight=args.adaptive_difficulty_weight,
            resource_weight=args.adaptive_resource_weight,
        )

        adaptive_results["client_specific"] = server.evaluate_client_specific_adaptive(
            clients,
            base_threshold=args.adaptive_base_threshold,
            min_threshold=args.adaptive_min_threshold,
            max_threshold=args.adaptive_max_threshold,
            difficulty_weight=args.adaptive_difficulty_weight,
        )

        if args.robustness_eval:
            print("\n  ROBUSTNESS-AWARE THRESHOLD EVALUATION")
            print("-" * 50)

            adaptive_results["robustness_aware"] = server.evaluate_robustness_aware_adaptive(
                test_loader,
                base_threshold=args.adaptive_base_threshold,
                min_threshold=args.adaptive_min_threshold,
                max_threshold=args.adaptive_max_threshold,
                difficulty_weight=args.adaptive_difficulty_weight,
                robustness_weight=args.robustness_weight,
                resource_weight=args.adaptive_resource_weight,
            )

            adaptive_results["fgsm"] = {}
            for epsilon in args.fgsm_epsilons:
                eps_key = str(epsilon)
                print(f"\n  FGSM ROBUSTNESS EVALUATION | epsilon={epsilon}")
                print("-" * 50)

                adaptive_results["fgsm"][eps_key] = {
                    "fixed_threshold": server.evaluate_adaptive_on_fgsm(
                        test_loader,
                        epsilon=epsilon,
                        method="fixed",
                        threshold=args.fixed_threshold,
                    ),
                    "global_resource_aware": server.evaluate_adaptive_on_fgsm(
                        test_loader,
                        epsilon=epsilon,
                        method="global",
                        base_threshold=args.adaptive_base_threshold,
                        min_threshold=args.adaptive_min_threshold,
                        max_threshold=args.adaptive_max_threshold,
                        difficulty_weight=args.adaptive_difficulty_weight,
                        resource_weight=args.adaptive_resource_weight,
                    ),
                    "robustness_aware": server.evaluate_adaptive_on_fgsm(
                        test_loader,
                        epsilon=epsilon,
                        method="robustness",
                        base_threshold=args.adaptive_base_threshold,
                        min_threshold=args.adaptive_min_threshold,
                        max_threshold=args.adaptive_max_threshold,
                        difficulty_weight=args.adaptive_difficulty_weight,
                        robustness_weight=args.robustness_weight,
                        resource_weight=args.adaptive_resource_weight,
                    ),
                    "client_specific": server.evaluate_client_specific_on_fgsm(
                        clients,
                        epsilon=epsilon,
                        base_threshold=args.adaptive_base_threshold,
                        min_threshold=args.adaptive_min_threshold,
                        max_threshold=args.adaptive_max_threshold,
                        difficulty_weight=args.adaptive_difficulty_weight,
                        robustness_weight=args.robustness_weight,
                    ),
                }

            if args.pgd_eval:
                adaptive_results["pgd"] = {}
                for epsilon in args.pgd_epsilons:
                    eps_key = str(epsilon)
                    print(
                        f"\n  PGD ROBUSTNESS EVALUATION | epsilon={epsilon}, "
                        f"alpha={args.pgd_alpha}, steps={args.pgd_steps}"
                    )
                    print("-" * 50)

                    adaptive_results["pgd"][eps_key] = {
                        "fixed_threshold": server.evaluate_adaptive_on_pgd(
                            test_loader,
                            epsilon=epsilon,
                            alpha=args.pgd_alpha,
                            steps=args.pgd_steps,
                            random_start=args.pgd_random_start,
                            method="fixed",
                            threshold=args.fixed_threshold,
                        ),
                        "global_resource_aware": server.evaluate_adaptive_on_pgd(
                            test_loader,
                            epsilon=epsilon,
                            alpha=args.pgd_alpha,
                            steps=args.pgd_steps,
                            random_start=args.pgd_random_start,
                            method="global",
                            base_threshold=args.adaptive_base_threshold,
                            min_threshold=args.adaptive_min_threshold,
                            max_threshold=args.adaptive_max_threshold,
                            difficulty_weight=args.adaptive_difficulty_weight,
                            resource_weight=args.adaptive_resource_weight,
                        ),
                        "robustness_aware": server.evaluate_adaptive_on_pgd(
                            test_loader,
                            epsilon=epsilon,
                            alpha=args.pgd_alpha,
                            steps=args.pgd_steps,
                            random_start=args.pgd_random_start,
                            method="robustness",
                            base_threshold=args.adaptive_base_threshold,
                            min_threshold=args.adaptive_min_threshold,
                            max_threshold=args.adaptive_max_threshold,
                            difficulty_weight=args.adaptive_difficulty_weight,
                            robustness_weight=args.robustness_weight,
                            resource_weight=args.adaptive_resource_weight,
                        ),
                        "client_specific": server.evaluate_client_specific_on_pgd(
                            clients,
                            epsilon=epsilon,
                            alpha=args.pgd_alpha,
                            steps=args.pgd_steps,
                            random_start=args.pgd_random_start,
                            base_threshold=args.adaptive_base_threshold,
                            min_threshold=args.adaptive_min_threshold,
                            max_threshold=args.adaptive_max_threshold,
                            difficulty_weight=args.adaptive_difficulty_weight,
                            robustness_weight=args.robustness_weight,
                        ),
                    }
            else:
                print("\n  PGD evaluations disabled. Use --pgd_eval to enable.")
        else:
            print("  Robustness-aware / FGSM evaluations disabled. Use --robustness_eval to enable.")
    else:
        print("  Adaptive evaluations disabled via --no_adaptive_eval.")

    print("\n  FINAL PER-CLIENT ANALYSIS")
    print("-" * 50)

    for client in clients:
        eval_loss, eval_acc = client.evaluate(server.get_weights())
        class_dist = get_class_distribution(trainset, user_groups[client.client_id])
        stats = client.get_stats()
        exit_profile = client.evaluate_exit_profile(server.get_weights())

        print(f"\nâ”Œâ”€ Client {client.client_id}")
        print(f"â”‚  Total Samples: {client.num_samples}")
        print(f"â”‚  Partition Tier: {stats['partition_profile'].get('tier', 'unknown')}")
        print(f"â”‚  Assigned Exit: {client.assigned_exit}/{depth}")
        print(f"â”‚  Complexity Score: {client.complexity_score:.4f}")
        print(f"â”‚  Final Eval Accuracy: {eval_acc:.2f}%")
        print(f"â”‚  Final Eval Loss: {eval_loss:.4f}")
        if stats["train_acc_history"]:
            print(
                f"â”‚  Training Accuracy Progress: {stats['train_acc_history'][0]:.1f}% â†’ {stats['train_acc_history'][-1]:.1f}%"
            )
        if exit_profile:
            profile_str = ", ".join([f"E{exit_idx}:{acc:.1f}%" for exit_idx, acc in exit_profile.items()])
            print(f"â”‚  Exit Profile: {profile_str}")
        print(f"â”‚  Class Distribution: {class_dist}")
        print(f"â””{'â”€' * 50}")

    print("\n  FINAL GLOBAL PER-EXIT DIAGNOSTIC")
    print("-" * 50)
    for exit_idx, metrics in final_per_exit.items():
        print(f"  Exit {exit_idx}: Loss={metrics['loss']:.4f} | Accuracy={metrics['accuracy']:.2f}%")

    if num_classes <= 20:
        print("\n  FINAL PER-CLASS ACCURACY")
        print("-" * 50)
        for class_name, class_acc in final_per_class.items():
            bar = "â–ˆ" * int(class_acc / 5) + "â–‘" * (20 - int(class_acc / 5))
            status = "+" if class_acc >= 90 else " "
            print(f"  {status} {class_name:12s} â”‚{bar}â”‚ {class_acc:.1f}%")

    print("\n")
    print(f"  Final accuracy: {final_acc:.2f}% (Best: {best_accuracy:.2f}%)")
    if final_acc >= 90:
        print("  SUCCESS: Achieved 90%+ accuracy!")
    else:
        print("  Suggestions:")
        print("    - Increase --rounds (try 50-100)")
        print("    - Increase --epochs (try 10)")
        print("    - Try --use_randaugment for stronger augmentation")
        print("    - Try --distill_weight 0.5 for self-distillation")
        print("    - Try --fedprox_mu 0.01 for non-IID stability")
        print("    - Try --server_momentum 0.9 for FedAvgM")

    results_log["final"] = {
        "global_accuracy": final_acc,
        "global_loss": final_loss,
        "best_accuracy": best_accuracy,
        "mean_client_accuracy": final_client_summary["mean_accuracy"],
        "worst_client_accuracy": final_client_summary["worst_accuracy"],
        "convergence_round": find_convergence_round(results_log["rounds"]),
        "total_transmitted_mb": total_transmitted_mb(results_log["rounds"]),
        "avg_round_time_sec": average_round_time(results_log["rounds"]),
        "per_exit": {str(k): v for k, v in final_per_exit.items()},
        "client_metrics": {str(k): v for k, v in final_client_metrics.items()},
        "adaptive_evaluation": adaptive_results,
        "full_depth_baseline": adaptive_results.get("full_depth_baseline"),
        "summary_table": build_final_summary_table(
            args=args,
            depth=depth,
            final_acc=final_acc,
            final_loss=final_loss,
            adaptive_results=adaptive_results,
        ),
    }

    if args.reliability_pipeline:
        results_log["reliability"] = run_reliability_pipeline(
            server, clients, test_loader, args
        )
    elif args.reliability_eval:
        results_log["reliability"] = {
            "fault_model": "transient_single_bit_fp32_parameter_upset",
            "evaluation_only": evaluate_reliability_snapshot(
                server, clients, test_loader, args, seed_offset=0
            ),
        }

    if args.save_results:
        save_results_log(args.save_results, results_log)
        print(f"\n  Results saved to {args.save_results}")

    print_separator()


if __name__ == "__main__":
    main()



