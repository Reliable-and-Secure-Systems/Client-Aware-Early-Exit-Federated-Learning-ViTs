import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.partition import load_data, partition_data, get_dataset_config
from src.client import Client
from src.server import Server


SEED = 42
NUM_USERS = 3

DEPTH = 6
EMBED_DIM = 256
NUM_HEADS = 4

ROUNDS = 3
LOCAL_EPOCHS = 1
BATCH_SIZE = 128
LR = 0.0001

CLEAN_CKPT = "results/reliability_run1_checkpoints/clean_model.pt"
OUT_CKPT = "results/reliability_run1_checkpoints/standard_ft_model.pt"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

cfg = get_dataset_config("cifar100")
num_classes = cfg["num_classes"]

print("Loading CIFAR100...")

trainset, testset = load_data(
    root="./data",
    use_augmentation=True,
    dataset_name="cifar100",
    use_randaugment=False,
)

partition_trainset, _ = load_data(
    root="./data",
    use_augmentation=False,
    dataset_name="cifar100",
    use_randaugment=False,
)

user_groups, partition_metadata = partition_data(
    partition_trainset,
    NUM_USERS,
    iid=True,
    seed=SEED,
    return_metadata=True,
    num_classes=num_classes,
    strategy="random",
    random_ratio=0.4,
    dirichlet_alpha=0.5,
)

vit_cfg = {
    "embed_dim": EMBED_DIM,
    "depth": DEPTH,
    "num_heads": NUM_HEADS,
    "mlp_dropout": 0.0,
}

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

print("Loading clean checkpoint...")
ckpt = torch.load(CLEAN_CKPT, map_location=device, weights_only=False)
server.global_model.load_state_dict(ckpt["model_state_dict"], strict=True)

clients = []

for cid in range(NUM_USERS):
    client = Client(
        cid,
        trainset,
        user_groups[cid],
        device=device,
        partition_profile=partition_metadata.get(cid, {}),
        num_classes=num_classes,
        vit_config=vit_cfg,
    )

    # Same setup as the reliability experiment: all clients use full depth.
    client.set_assignment(DEPTH)
    clients.append(client)

print("Client sizes:", [c.num_samples for c in clients])

test_loader = DataLoader(
    testset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

_, baseline_acc, _ = server.evaluate(test_loader)
print(f"\nStarting clean-checkpoint accuracy: {baseline_acc:.2f}%")

history = []

for round_idx in range(ROUNDS):

    print(f"\n=== STANDARD FT ROUND {round_idx + 1}/{ROUNDS} ===")

    global_weights = {
        k: v.detach().clone()
        for k, v in server.get_weights().items()
    }

    client_updates = []
    losses = []
    accuracies = []

    for cid, client in enumerate(clients):

        # deterministic independent seed for each client/round
        seed_all(SEED + (round_idx + 1) * 1000 + cid)

        update, loss, acc = client.train(
            global_weights,
            epochs=LOCAL_EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LR,
            weight_decay=5e-4,
            mixup_alpha=0.2,
            cutmix_alpha=0.0,
            cutmix_prob=0.5,
            warmup_epochs=1,
            drop_path_rate=0.1,
            mu=0.0,
            distill_weight=0.1,
            distill_temp=3.0,
            lr_schedule="cosine",
            attn_drop_rate=0.0,
            train_max_exit_idx=DEPTH - 1,
        )

        client_updates.append(update)
        losses.append(loss)
        accuracies.append(acc)

        print(
            f"Client {cid}: "
            f"loss={loss:.4f}, train_acc={acc:.2f}%"
        )

    server.aggregate(client_updates)

    test_loss, test_acc, _ = server.evaluate(test_loader)

    history.append({
        "round": round_idx + 1,
        "mean_train_loss": float(np.mean(losses)),
        "mean_train_accuracy": float(np.mean(accuracies)),
        "global_test_accuracy": float(test_acc),
    })

    print(
        f"Round {round_idx + 1}: "
        f"global_test_accuracy={test_acc:.2f}%"
    )


torch.save(
    {
        "model_state_dict": server.global_model.state_dict(),
        "control": "standard_federated_finetuning",
        "source_checkpoint": CLEAN_CKPT,
        "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "lr": LR,
        "seed": SEED,
        "history": history,
    },
    OUT_CKPT,
)

print("\n=== STANDARD FT CONTROL COMPLETE ===")
for item in history:
    print(
        f"Round {item['round']}: "
        f"global accuracy={item['global_test_accuracy']:.2f}%"
    )

print("\nSaved:", OUT_CKPT)
