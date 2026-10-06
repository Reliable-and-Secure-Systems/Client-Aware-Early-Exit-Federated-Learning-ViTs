import json
import os
import torch
from torch.utils.data import DataLoader, Subset

from data.partition import load_data, partition_data, get_dataset_config
from src.server import Server
from src.reliability import evaluate_model_reliability, select_best_reliable_exit

DATASET = "cifar100"
DATA_ROOT = "./data"
NUM_USERS = 3
SEED = 42
FAULT_SEED = 42

FAULT_TRIALS = 100
MAX_BATCHES = 5
FAILURE_DROP_PP = 5.0
TOLERANCE_PP = 1.0
BATCH_SIZE = 128

DEPTH = 6
EMBED_DIM = 256
NUM_HEADS = 4

CLEAN_CKPT = "results/reliability_run1_checkpoints/clean_model.pt"
FT_CKPT = "results/reliability_run1_checkpoints/standard_ft_model.pt"
OUT_JSON = "results/reliability_eval100_standard_ft.json"


def load_checkpoint(server, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    server.global_model.load_state_dict(ckpt["model_state_dict"], strict=True)


def evaluate_snapshot(server, global_loader, client_loaders, device):
    global_results = evaluate_model_reliability(
        server.global_model,
        global_loader,
        device,
        fault_trials=FAULT_TRIALS,
        failure_drop_pp=FAILURE_DROP_PP,
        seed=FAULT_SEED,
        max_batches=MAX_BATCHES,
    )

    clients = {}
    for cid, loader in client_loaders.items():
        print(f"Evaluating client {cid}...")
        clients[str(cid)] = evaluate_model_reliability(
            server.global_model,
            loader,
            device,
            fault_trials=FAULT_TRIALS,
            failure_drop_pp=FAILURE_DROP_PP,
            seed=FAULT_SEED + (cid + 1) * 1_000_003,
            max_batches=MAX_BATCHES,
        )

    return {"global": global_results, "clients": clients}


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

cfg = get_dataset_config(DATASET)
num_classes = cfg["num_classes"]

_, testset = load_data(
    root=DATA_ROOT,
    use_augmentation=False,
    dataset_name=DATASET,
    use_randaugment=False,
)

test_groups, _ = partition_data(
    testset,
    NUM_USERS,
    iid=True,
    seed=SEED,
    return_metadata=True,
    num_classes=num_classes,
    strategy="random",
    random_ratio=0.4,
    dirichlet_alpha=0.5,
)

global_loader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)

client_loaders = {
    cid: DataLoader(
        Subset(testset, test_groups[cid]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    for cid in range(NUM_USERS)
}

print("Client test sizes:", {i: len(test_groups[i]) for i in range(NUM_USERS)})

server = Server(
    device=device,
    drop_path_rate=0.1,
    num_classes=num_classes,
    server_momentum=0.0,
    attn_drop_rate=0.0,
    embed_dim=EMBED_DIM,
    depth=DEPTH,
    num_heads=NUM_HEADS,
    mlp_dropout=0.0,
)

print("\n=== BEFORE RELIABILITY-AWARE FT ===")
load_checkpoint(server, CLEAN_CKPT, device)
before = evaluate_snapshot(server, global_loader, client_loaders, device)

print("\n=== AFTER RELIABILITY-AWARE FT ===")
load_checkpoint(server, FT_CKPT, device)
after = evaluate_snapshot(server, global_loader, client_loaders, device)

best_exits = {}

for cid in range(NUM_USERS):
    best_exits[str(cid)] = select_best_reliable_exit(
        after["clients"][str(cid)],
        tolerance_pp=TOLERANCE_PP,
        depth=DEPTH,
    )

result = {
    "methodology": {
        "evaluation_data": "held-out CIFAR100 test set",
        "client_evaluation": "separate IID test subset per client",
        "paired_fault_seeds_before_after": True,
        "fault_trials_per_exit": FAULT_TRIALS,
        "max_batches_per_trial": MAX_BATCHES,
        "failure_drop_pp": FAILURE_DROP_PP,
        "best_exit_tolerance_pp": TOLERANCE_PP,
    },
    "before_finetuning": before,
    "after_finetuning": after,
    "best_exits": best_exits,
}

with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=2)

print("\n=== BEST RELIABLE EXITS ===")
for cid, x in best_exits.items():
    print(
        f"Client {cid}: Exit {x['selected_exit']} | "
        f"faulty={x['faulty_accuracy']:.2f}% | "
        f"failure={x['failure_rate_percent']:.1f}% | "
        f"saved={x['compute_saved_percent']:.1f}%"
    )

gb = before["global"]["exit_6"]
ga = after["global"]["exit_6"]

print("\n=== GLOBAL FULL DEPTH ===")
print(
    f"Before: clean={gb['clean_accuracy']:.2f}% "
    f"faulty={gb['mean_faulty_accuracy']:.2f}% "
    f"failure={gb['failure_rate_percent']:.1f}%"
)
print(
    f"After : clean={ga['clean_accuracy']:.2f}% "
    f"faulty={ga['mean_faulty_accuracy']:.2f}% "
    f"failure={ga['failure_rate_percent']:.1f}%"
)

print("\nSaved:", OUT_JSON)
