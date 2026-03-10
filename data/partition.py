import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
import os

CLIENT_TIERS = (
    ("easy", 2, 0.35),
    ("medium", 5, 0.8),
    ("hard", 10, 1.2),
)

def load_data(root='./data', use_augmentation=True):
    """
    Load CIFAR-10 data with proper augmentation for better accuracy.
    Data augmentation is critical for achieving 90%+ accuracy.
    """
    if not os.path.exists(root):
        os.makedirs(root)

    # CIFAR-10 normalization values (mean and std per channel)
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2470, 0.2435, 0.2616)

    if use_augmentation:
        # Training transform with augmentation
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std)
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std)
        ])

    # Test transform (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])

    trainset = datasets.CIFAR10(root=root, train=True, download=True, transform=train_transform)
    testset = datasets.CIFAR10(root=root, train=False, download=True, transform=test_transform)
    return trainset, testset

def _assign_client_tier(client_id):
    return CLIENT_TIERS[client_id % len(CLIENT_TIERS)]

def _build_tiered_preferences(num_clients, num_classes, rng):
    preferences = np.zeros((num_clients, num_classes), dtype=np.float64)
    metadata = {}

    for client_id in range(num_clients):
        tier_name, active_class_count, alpha = _assign_client_tier(client_id)
        active_classes = rng.choice(num_classes, size=active_class_count, replace=False)
        tier_weights = rng.dirichlet(np.full(active_class_count, alpha))
        preferences[client_id, active_classes] = tier_weights
        metadata[client_id] = {
            'tier': tier_name,
            'preferred_classes': active_classes.tolist(),
            'tier_alpha': alpha,
        }

    return preferences, metadata

def partition_data(dataset, num_clients, iid=True, seed=42, return_metadata=False):
    """
    Partition the dataset into num_clients subsets.
    Returns a dictionary mapping client_id -> list of indices.
    """
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    num_items = len(dataset)
    indices = np.arange(num_items)

    client_dict = {}
    metadata = {}

    if iid:
        rng.shuffle(indices)
        # Split into equal chunks
        client_chunks = np.array_split(indices, num_clients)
        for i, chunk in enumerate(client_chunks):
            client_dict[i] = chunk.tolist()
            metadata[i] = {'tier': 'iid', 'preferred_classes': list(range(10))}
    else:
        # Tiered non-IID partition: easy/medium/hard clients observe increasingly diverse class mixtures.
        targets = np.array(dataset.targets)
        num_classes = 10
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

    for client_id, client_indices in client_dict.items():
        metadata.setdefault(client_id, {})
        metadata[client_id]['num_samples'] = len(client_indices)
        metadata[client_id]['class_distribution'] = get_class_distribution(dataset, client_indices)

    if return_metadata:
        return client_dict, metadata
    return client_dict

def get_class_distribution(dataset, indices):
    """Get the class distribution for a client's data subset."""
    targets = np.array(dataset.targets)
    client_targets = targets[indices]
    unique, counts = np.unique(client_targets, return_counts=True)
    return dict(zip(unique.tolist(), counts.tolist()))

if __name__ == '__main__':
    print("Testing data partition...")
    train, test = load_data()
    partitions = partition_data(train, 5, iid=True)
    print(f"IID Partition: {len(partitions)} clients, {len(partitions[0])} samples each.")
    
    partitions_non_iid = partition_data(train, 5, iid=False)
    print(f"Non-IID Partition: {len(partitions_non_iid)} clients, {len(partitions_non_iid[0])} samples each.")
