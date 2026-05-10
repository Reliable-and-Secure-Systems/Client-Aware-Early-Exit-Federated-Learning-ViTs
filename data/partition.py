import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
import os

CLIENT_TIERS = (
    ("easy", 2, 0.35),
    ("medium", 5, 0.8),
    ("hard", 10, 1.2),
)

DATASET_CONFIGS = {
    'cifar10': {
        'num_classes': 10,
        'img_size': 32,
        'channels': 3,
        'mean': (0.4914, 0.4822, 0.4465),
        'std': (0.2470, 0.2435, 0.2616),
        'class_names': ['airplane', 'automobile', 'bird', 'cat', 'deer',
                        'dog', 'frog', 'horse', 'ship', 'truck'],
    },
    'cifar100': {
        'num_classes': 100,
        'img_size': 32,
        'channels': 3,
        'mean': (0.5071, 0.4867, 0.4408),
        'std': (0.2675, 0.2565, 0.2761),
        'class_names': None,  # too many to list inline
    },
    'svhn': {
        'num_classes': 10,
        'img_size': 32,
        'channels': 3,
        'mean': (0.4377, 0.4438, 0.4728),
        'std': (0.1980, 0.2010, 0.1970),
        'class_names': [str(i) for i in range(10)],
    },
    'fmnist': {
        'num_classes': 10,
        'img_size': 32,
        'channels': 1,
        'mean': (0.2860,),
        'std': (0.3530,),
        'class_names': ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                        'sandal', 'shirt', 'sneaker', 'bag', 'ankle_boot'],
    },
}

CIFAR100_TIERS = (
    ("easy", 10, 0.35),
    ("medium", 40, 0.8),
    ("hard", 100, 1.2),
)


def get_dataset_config(dataset_name):
    name = dataset_name.lower()
    if name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from: {list(DATASET_CONFIGS.keys())}")
    return DATASET_CONFIGS[name]


def _build_augmentation(dataset_name, use_augmentation, use_randaugment):
    cfg = get_dataset_config(dataset_name)
    mean = cfg['mean']
    std = cfg['std']
    channels = cfg['channels']

    base = []

    if channels == 1:
        base.append(transforms.Resize(32))
        base.append(transforms.Grayscale(num_output_channels=3))

    if use_augmentation:
        base.append(transforms.RandomCrop(32, padding=4))
        base.append(transforms.RandomHorizontalFlip())
        if use_randaugment:
            base.append(transforms.RandAugment(num_ops=2, magnitude=9))
        base.append(transforms.ToTensor())
        if channels == 1:
            base.append(transforms.Normalize((mean[0],) * 3, (std[0],) * 3))
        else:
            base.append(transforms.Normalize(mean, std))
        base.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.20)))
    else:
        base.append(transforms.ToTensor())
        if channels == 1:
            base.append(transforms.Normalize((mean[0],) * 3, (std[0],) * 3))
        else:
            base.append(transforms.Normalize(mean, std))

    return transforms.Compose(base)


def _build_test_transform(dataset_name):
    cfg = get_dataset_config(dataset_name)
    mean = cfg['mean']
    std = cfg['std']
    channels = cfg['channels']

    base = []
    if channels == 1:
        base.append(transforms.Resize(32))
        base.append(transforms.Grayscale(num_output_channels=3))

    base.append(transforms.ToTensor())
    if channels == 1:
        base.append(transforms.Normalize((mean[0],) * 3, (std[0],) * 3))
    else:
        base.append(transforms.Normalize(mean, std))

    return transforms.Compose(base)


def load_data(root='./data', use_augmentation=True, dataset_name='cifar10', use_randaugment=False):
    if not os.path.exists(root):
        os.makedirs(root)

    train_transform = _build_augmentation(dataset_name, use_augmentation, use_randaugment)
    test_transform = _build_test_transform(dataset_name)

    name = dataset_name.lower()
    if name == 'cifar10':
        trainset = datasets.CIFAR10(root=root, train=True, download=True, transform=train_transform)
        testset = datasets.CIFAR10(root=root, train=False, download=True, transform=test_transform)
    elif name == 'cifar100':
        trainset = datasets.CIFAR100(root=root, train=True, download=True, transform=train_transform)
        testset = datasets.CIFAR100(root=root, train=False, download=True, transform=test_transform)
    elif name == 'svhn':
        trainset = datasets.SVHN(root=root, split='train', download=True, transform=train_transform)
        testset = datasets.SVHN(root=root, split='test', download=True, transform=test_transform)
        trainset.targets = trainset.labels.tolist()
    elif name == 'fmnist':
        trainset = datasets.FashionMNIST(root=root, train=True, download=True, transform=train_transform)
        testset = datasets.FashionMNIST(root=root, train=False, download=True, transform=test_transform)
        trainset.targets = trainset.targets.tolist()
        testset.targets = testset.targets.tolist()
    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'")

    return trainset, testset


def _assign_client_tier(client_id, num_classes=10):
    tiers = CIFAR100_TIERS if num_classes > 10 else CLIENT_TIERS
    return tiers[client_id % len(tiers)]


def _build_tiered_preferences(num_clients, num_classes, rng):
    preferences = np.zeros((num_clients, num_classes), dtype=np.float64)
    metadata = {}

    for client_id in range(num_clients):
        tier_name, active_class_count, alpha = _assign_client_tier(client_id, num_classes)
        active_class_count = min(active_class_count, num_classes)
        active_classes = rng.choice(num_classes, size=active_class_count, replace=False)
        tier_weights = rng.dirichlet(np.full(active_class_count, alpha))
        preferences[client_id, active_classes] = tier_weights
        metadata[client_id] = {
            'tier': tier_name,
            'preferred_classes': active_classes.tolist(),
            'tier_alpha': alpha,
        }

    return preferences, metadata


def _estimate_sample_difficulty(dataset, _num_classes=10):
    """
    Lightweight proxy for image difficulty:
    - high pixel variance / edge-like variation = harder
    - low variation / simpler image = easier

    This does not use labels as the only difficulty criterion.
    It gives us easy / medium / hard image buckets.
    (_num_classes reserved for future dataset-specific scaling.)
    """
    difficulties = []

    for idx in range(len(dataset)):
        img, _ = dataset[idx]

        if hasattr(img, "detach"):
            arr = img.detach().cpu().numpy().astype(np.float32)
        elif hasattr(img, "numpy"):
            arr = img.numpy().astype(np.float32)
        else:
            arr = np.asarray(img, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0

        score = float(np.std(arr))
        difficulties.append((idx, score))

    difficulties.sort(key=lambda x: x[1])

    n = len(difficulties)
    easy = [idx for idx, _ in difficulties[: n // 3]]
    medium = [idx for idx, _ in difficulties[n // 3: 2 * n // 3]]
    hard = [idx for idx, _ in difficulties[2 * n // 3:]]

    return {
        "easy": easy,
        "medium": medium,
        "hard": hard,
    }


def _partition_random_difficulty(dataset, num_clients, seed=42, num_classes=10, random_ratio=0.4):
    """
    Each client receives:
    - some purely random samples
    - some samples from a difficulty bucket: easy / medium / hard

    Indices are disjoint across clients (proper partition). Any quota shortfall
    is filled in a final leftovers pass.
    """
    rng = np.random.default_rng(seed)
    num_items = len(dataset)
    random_order = np.arange(num_items, dtype=np.int64)
    rng.shuffle(random_order)
    rp = 0  # scan pointer into random_order

    buckets = _estimate_sample_difficulty(dataset, num_classes=num_classes)
    for key in buckets:
        buckets[key] = np.array(buckets[key], dtype=np.int64)
        rng.shuffle(buckets[key])

    client_dict = {i: [] for i in range(num_clients)}
    metadata = {}

    samples_per_client = num_items // num_clients
    random_ratio = float(np.clip(random_ratio, 0.0, 1.0))
    random_count = int(samples_per_client * random_ratio)
    difficulty_count = samples_per_client - random_count

    bucket_cursors = {"easy": 0, "medium": 0, "hard": 0}
    tier_cycle = ["easy", "medium", "hard"]
    globally_assigned = set()

    def take_from_random_pool(selected, quota):
        nonlocal rp
        while len(selected) < quota and rp < len(random_order):
            idx = int(random_order[rp])
            rp += 1
            if idx not in globally_assigned:
                selected.append(idx)
                globally_assigned.add(idx)

    def take_from_bucket(selected, tier_name, quota):
        bucket = buckets[tier_name]
        cur = bucket_cursors[tier_name]
        while len(selected) < quota and cur < len(bucket):
            idx = int(bucket[cur])
            cur += 1
            if idx not in globally_assigned:
                selected.append(idx)
                globally_assigned.add(idx)
        bucket_cursors[tier_name] = cur

    for client_id in range(num_clients):
        tier = tier_cycle[client_id % len(tier_cycle)]
        selected = []
        quota_random = random_count
        quota_total = random_count + difficulty_count

        take_from_random_pool(selected, quota_random)
        take_from_bucket(selected, tier, quota_total)
        # if bucket/random overlap prevented filling quota_total, top up from random stream
        take_from_random_pool(selected, quota_total)

        client_dict[client_id] = selected
        metadata[client_id] = {
            "tier": f"random+{tier}",
            "difficulty_bucket": tier,
            "random_ratio": random_ratio,
            "difficulty_ratio": 1.0 - random_ratio,
        }

    leftovers = [idx for idx in range(num_items) if idx not in globally_assigned]
    rng.shuffle(leftovers)
    for i, idx in enumerate(leftovers):
        client_dict[i % num_clients].append(idx)

    return client_dict, metadata


def partition_data(
    dataset,
    num_clients,
    iid=True,
    seed=42,
    return_metadata=False,
    num_classes=10,
    strategy="random",
    random_ratio=0.4,
):
    """
    strategy:
      - random: IID-style random split
      - tiered: label-skew easy/medium/hard (legacy non-IID)
      - random_difficulty: mix of random indices + image-variance buckets
    Legacy: if iid=False and strategy=='random', strategy becomes 'tiered' (same as old --non_iid).
    """
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    num_items = len(dataset)
    indices = np.arange(num_items)

    client_dict = {}
    metadata = {}

    if not iid and strategy == "random":
        strategy = "tiered"

    if strategy == "random":
        rng.shuffle(indices)
        client_chunks = np.array_split(indices, num_clients)
        for i, chunk in enumerate(client_chunks):
            client_dict[i] = chunk.tolist()
            metadata[i] = {
                "tier": "random",
                "preferred_classes": list(range(num_classes)),
                "partition_strategy": "random",
            }

    elif strategy == "random_difficulty":
        client_dict, metadata = _partition_random_difficulty(
            dataset,
            num_clients,
            seed=seed,
            num_classes=num_classes,
            random_ratio=random_ratio,
        )
        for i in range(num_clients):
            metadata[i]["partition_strategy"] = "random_difficulty"

    else:
        # tiered (label-skew non-IID)
        targets = np.array(dataset.targets)
        preferences, metadata = _build_tiered_preferences(num_clients, num_classes, rng)

        class_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}
        for c in range(num_classes):
            rng.shuffle(class_indices[c])

        per_client_indices = {client_id: [] for client_id in range(num_clients)}

        for c in range(num_classes):
            class_pool = class_indices[c]
            class_preferences = preferences[:, c].copy()

            if class_preferences.sum() == 0:
                class_preferences[:] = 1.0 / num_clients
            else:
                class_preferences /= class_preferences.sum()

            counts = rng.multinomial(len(class_pool), class_preferences)
            cursor = 0

            for client_id, count in enumerate(counts):
                if count <= 0:
                    continue
                selected = class_pool[cursor: cursor + count]
                per_client_indices[client_id].extend(selected.tolist())
                cursor += count

        for client_id in range(num_clients):
            client_indices = np.array(per_client_indices[client_id], dtype=np.int64)
            rng.shuffle(client_indices)
            client_dict[client_id] = client_indices.tolist()
            metadata[client_id]["partition_strategy"] = "tiered"

    for client_id, client_indices in client_dict.items():
        metadata.setdefault(client_id, {})
        metadata[client_id]["num_samples"] = len(client_indices)
        metadata[client_id]["class_distribution"] = get_class_distribution(dataset, client_indices)

    if return_metadata:
        return client_dict, metadata

    return client_dict


def get_class_distribution(dataset, indices):
    targets = np.array(dataset.targets)
    client_targets = targets[indices]
    unique, counts = np.unique(client_targets, return_counts=True)
    return dict(zip(unique.tolist(), counts.tolist()))


if __name__ == '__main__':
    for ds_name in ['cifar10', 'cifar100', 'svhn', 'fmnist']:
        print(f"\nTesting {ds_name} partition...")
        cfg = get_dataset_config(ds_name)
        train, test = load_data(dataset_name=ds_name)
        print(f"  Train: {len(train)} | Test: {len(test)} | Classes: {cfg['num_classes']}")
        nc = cfg['num_classes']
        partitions = partition_data(train, 6, iid=True, num_classes=nc, strategy='random')
        print(f"  random: {len(partitions)} clients, {len(partitions[0])} samples first client")
        partitions_noniid = partition_data(train, 6, iid=False, num_classes=nc, strategy='random')
        print(f"  legacy non_iid→tiered: {len(partitions_noniid[0])} samples first client")
        if ds_name == 'cifar10':
            prd, md = partition_data(
                train, 6, iid=True, num_classes=nc, strategy='random_difficulty',
                random_ratio=0.4, return_metadata=True,
            )
            print(f"  random_difficulty client0: n={len(prd[0])} tier={md[0].get('tier')}")
