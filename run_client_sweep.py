import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_CLIENT_COUNTS = "3,6,9,12"


def parse_client_counts(value):
    counts = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        count = int(part)
        if count <= 0:
            raise argparse.ArgumentTypeError("client counts must be positive integers")
        counts.append(count)
    if not counts:
        raise argparse.ArgumentTypeError("at least one client count is required")
    return counts


def get_args():
    parser = argparse.ArgumentParser(
        description="Run a client-count sweep for the federated early-exit ViT experiment."
    )
    parser.add_argument("--dataset", default="svhn", choices=["cifar10", "cifar100", "svhn", "fmnist"])
    parser.add_argument("--client_counts", type=parse_client_counts, default=parse_client_counts(DEFAULT_CLIENT_COUNTS))
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--target_acc", type=float, default=90.0)
    parser.add_argument("--out_dir", type=Path, default=Path("sweep_results"))
    parser.add_argument("--data_root", default=r"C:\\tmp\\fl_data", help="Dataset download/cache directory")
    parser.add_argument("--python", default=sys.executable, help="Python executable used to run main.py")
    parser.add_argument("--force", action="store_true", help="Re-run scenarios even when result JSON already exists")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running them")

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--local_bs", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--exit_assignment",
        default="complexity",
        choices=["requirement", "complexity", "uniform", "full"],
    )
    parser.add_argument(
        "--allocation_policy",
        default="complexity_deeper",
        choices=["complexity_deeper", "inverse", "uniform", "full"],
    )
    parser.add_argument("--partition_strategy", default="tiered", choices=["random", "tiered", "random_difficulty"])
    parser.add_argument("--random_ratio", type=float, default=0.4)
    parser.add_argument("--min_exit", type=int, default=3)
    parser.add_argument("--warmup_full_rounds", type=int, default=10)
    parser.add_argument("--full_depth_every", type=int, default=5)
    parser.add_argument("--reassign_interval", type=int, default=10)
    parser.add_argument("--server_momentum", type=float, default=0.5)
    parser.add_argument("--distill_weight", type=float, default=0.2)
    parser.add_argument("--distill_temp", type=float, default=3.0)
    parser.add_argument("--fedprox_mu", type=float, default=0.0)
    parser.add_argument("--drop_path", type=float, default=0.1)
    parser.add_argument("--attn_drop", type=float, default=0.0)
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--cutmix_alpha", type=float, default=0.0)
    parser.add_argument("--use_randaugment", action="store_true")
    return parser.parse_args()


def build_command(args, num_users, result_path):
    cmd = [
        args.python,
        "main.py",
        "--dataset",
        args.dataset,
        "--data_root",
        args.data_root,
        "--non_iid",
        "--partition_strategy",
        args.partition_strategy,
        "--random_ratio",
        str(args.random_ratio),
        "--num_users",
        str(num_users),
        "--rounds",
        str(args.rounds),
        "--epochs",
        str(args.epochs),
        "--local_bs",
        str(args.local_bs),
        "--lr",
        str(args.lr),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--exit_assignment",
        args.exit_assignment,
        "--allocation_policy",
        args.allocation_policy,
        "--min_exit",
        str(args.min_exit),
        "--warmup_full_rounds",
        str(args.warmup_full_rounds),
        "--full_depth_every",
        str(args.full_depth_every),
        "--reassign_interval",
        str(args.reassign_interval),
        "--server_momentum",
        str(args.server_momentum),
        "--distill_weight",
        str(args.distill_weight),
        "--distill_temp",
        str(args.distill_temp),
        "--fedprox_mu",
        str(args.fedprox_mu),
        "--drop_path",
        str(args.drop_path),
        "--attn_drop",
        str(args.attn_drop),
        "--mixup_alpha",
        str(args.mixup_alpha),
        "--cutmix_alpha",
        str(args.cutmix_alpha),
        "--save_results",
        str(result_path),
    ]
    if args.use_randaugment:
        cmd.append("--use_randaugment")
    return cmd


def load_summary(result_path, target_acc):
    with result_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rounds = data.get("rounds", [])
    final = data.get("final", {})
    first_target_round = None
    for row in rounds:
        if float(row.get("global_acc", 0.0)) >= target_acc:
            first_target_round = row.get("round")
            break

    return {
        "file": str(result_path),
        "dataset": data.get("args", {}).get("dataset"),
        "clients": data.get("args", {}).get("num_users"),
        "rounds": data.get("args", {}).get("rounds"),
        "final_accuracy": final.get("global_accuracy"),
        "best_accuracy": final.get("best_accuracy"),
        "mean_client_accuracy": final.get("mean_client_accuracy"),
        "worst_client_accuracy": final.get("worst_client_accuracy"),
        "first_round_at_target": first_target_round,
        "target_accuracy": target_acc,
        "hit_target": bool(float(final.get("best_accuracy", 0.0)) >= target_acc),
    }


def write_summary(rows, summary_path):
    if not rows:
        return
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = get_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for num_users in args.client_counts:
        result_path = args.out_dir / (
            f"{args.dataset}_clients{num_users}_rounds{args.rounds}_seed{args.seed}.json"
        )
        if result_path.exists() and not args.force:
            print(f"[skip] {result_path} already exists")
            rows.append(load_summary(result_path, args.target_acc))
            continue

        cmd = build_command(args, num_users, result_path)
        print("[run] " + " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
            rows.append(load_summary(result_path, args.target_acc))

    if rows:
        summary_path = args.out_dir / f"{args.dataset}_client_sweep_summary.csv"
        write_summary(rows, summary_path)
        print(f"\nSummary saved to {summary_path}")
        for row in rows:
            print(
                f"clients={row['clients']} final={row['final_accuracy']:.2f} "
                f"best={row['best_accuracy']:.2f} hit_target={row['hit_target']} "
                f"first_round_at_target={row['first_round_at_target']}"
            )


if __name__ == "__main__":
    main()


