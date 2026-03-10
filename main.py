import argparse
import random
import torch
import numpy as np
import copy
from tqdm import tqdm
from data.partition import load_data, partition_data, get_class_distribution
from src.client import Client
from src.server import Server
from torch.utils.data import DataLoader
from models.vit import DEPTH

def get_args():
    parser = argparse.ArgumentParser(description='Federated Learning Simulation')
    parser.add_argument('--rounds', type=int, default=20, help='Number of global communication rounds')
    parser.add_argument('--num_users', type=int, default=6, help='Number of clients (6 recommended for 6 early exits)')
    parser.add_argument('--frac', type=float, default=1.0, help='Fraction of clients participating per round')
    parser.add_argument('--epochs', type=int, default=5, help='Local epochs per round')
    parser.add_argument('--local_bs', type=int, default=128, help='Local batch size')
    parser.add_argument('--lr', type=float, default=0.1, help='Initial learning rate')
    parser.add_argument('--lr_decay', type=float, default=0.98, help='Learning rate decay per round')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--iid', action='store_true', help='Default set to IID. Use --non_iid for non-IID.')
    parser.add_argument('--non_iid', action='store_false', dest='iid', help='Set to non-IID partitioning')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'],
                        help='Device: auto = CUDA > MPS > CPU; or force cpu/cuda/mps')
    parser.add_argument('--mixup_alpha', type=float, default=0.2, help='Mixup alpha (0 = off). 0.2 typical for CIFAR.')
    parser.add_argument('--drop_path', type=float, default=0.1, help='Stochastic depth / drop path rate (0 = off).')
    parser.add_argument('--warmup_epochs', type=int, default=1, help='LR warmup epochs per client (0 = off).')
    parser.add_argument('--allocation_policy', type=str, default='complexity_deeper',
                        choices=['complexity_deeper', 'inverse', 'uniform', 'full'],
                        help='How clients are mapped to early exits.')
    parser.add_argument('--uniform_exit', type=int, default=3,
                        help='Exit used when allocation policy is uniform.')
    parser.add_argument('--probe_exit', type=int, default=2,
                        help='How many shallow exits to use when estimating client complexity.')
    parser.set_defaults(iid=True)
    return parser.parse_args()

def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def print_separator(char='=', length=80):
    print(char * length)

def print_client_analysis(client_id, train_loss, train_acc, eval_loss, eval_acc, num_samples,
                          assigned_exit, complexity_score, class_dist=None):
    """Print detailed analysis for a single client."""
    print(f"  ┌─ Client {client_id}")
    print(f"  │  Samples: {num_samples}")
    print(f"  │  Assigned Exit: {assigned_exit}/{DEPTH} | Complexity: {complexity_score:.4f}")
    print(f"  │  Training   → Loss: {train_loss:.4f} | Accuracy: {train_acc:.2f}%")
    print(f"  │  Evaluation → Loss: {eval_loss:.4f} | Accuracy: {eval_acc:.2f}%")
    if class_dist:
        classes = ', '.join([f"{k}:{v}" for k, v in sorted(class_dist.items())])
        print(f"  │  Class Distribution: {classes}")
    print(f"  └{'─' * 50}")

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
        profile['client_id'] = client.client_id
        profiles.append(profile)

    entropy_norm = normalize_series([profile['label_entropy'] for profile in profiles])
    confidence_norm = normalize_series([1.0 - profile['mean_shallow_confidence'] for profile in profiles])

    for idx, profile in enumerate(profiles):
        composite = 0.65 * entropy_norm[idx] + 0.35 * confidence_norm[idx]
        profile['normalized_entropy'] = float(entropy_norm[idx])
        profile['normalized_low_confidence'] = float(confidence_norm[idx])
        profile['complexity_score'] = float(composite)
    return profiles

def assign_client_exits(clients, complexity_profiles, policy, uniform_exit):
    if not clients:
        return {}

    uniform_exit = max(1, min(uniform_exit, DEPTH))
    exits = list(range(1, DEPTH + 1))
    assignments = {}
    if policy == 'uniform':
        for client in clients:
            assignments[client.client_id] = uniform_exit
        return assignments

    if policy == 'full':
        for client in clients:
            assignments[client.client_id] = DEPTH
        return assignments

    reverse = policy == 'inverse'
    ranked_profiles = sorted(
        complexity_profiles,
        key=lambda profile: profile['complexity_score'],
        reverse=reverse
    )

    if len(ranked_profiles) == 1:
        assignments[ranked_profiles[0]['client_id']] = exits[-1]
        return assignments

    for rank, profile in enumerate(ranked_profiles):
        mapped_idx = int(round(rank * (len(exits) - 1) / (len(ranked_profiles) - 1)))
        assignments[profile['client_id']] = exits[mapped_idx]

    return assignments

def print_assignment_table(clients):
    print_separator('-')
    print("CLIENT-TO-EXIT ASSIGNMENT")
    print_separator('-')
    print("  Client | Tier   | Samples | Entropy | Confidence | Score  | Exit")
    print("  " + "-" * 63)
    for client in sorted(clients, key=lambda c: c.client_id):
        stats = client.complexity_breakdown
        print(
            f"  {client.client_id:6d} | "
            f"{stats.get('partition_tier', 'n/a')[:6]:6s} | "
            f"{client.num_samples:7d} | "
            f"{stats.get('label_entropy', 0.0):7.4f} | "
            f"{stats.get('mean_shallow_confidence', 0.0):10.4f} | "
            f"{client.complexity_score:6.4f} | "
            f"{client.assigned_exit:4d}"
        )

def summarize_client_metrics(client_metrics):
    if not client_metrics:
        return {'mean_accuracy': 0.0, 'worst_accuracy': 0.0}
    accuracies = [metrics['accuracy'] for metrics in client_metrics.values()]
    return {
        'mean_accuracy': float(sum(accuracies) / len(accuracies)),
        'worst_accuracy': float(min(accuracies))
    }

def main():
    args = get_args()
    set_seed(args.seed)
    
    # Device: auto = CUDA > MPS > CPU (use GPU when available for scaling to 90%)
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print_separator()
    print("  FEDERATED LEARNING - CIFAR-10 EXPERIMENT")
    print_separator()
    print(f"\nDevice: {device}  |  Number of Clients: {args.num_users}")
    print()
    
    # Load data with augmentation
    print("Loading CIFAR-10 dataset with data augmentation...")
    trainset, testset = load_data(use_augmentation=True)
    
    # Partition data
    print(f"Partitioning data among {args.num_users} clients...")
    user_groups, partition_metadata = partition_data(
        trainset,
        args.num_users,
        iid=args.iid,
        seed=args.seed,
        return_metadata=True
    )
    
    # Initialize Server
    server = Server(device=device, drop_path_rate=args.drop_path)
    
    # Initialize Clients
    clients = []
    print_separator('-')
    print("INITIALIZING CLIENTS")
    print_separator('-')
    
    for i in range(args.num_users):
        client = Client(
            i,
            trainset,
            user_groups[i],
            device=device,
            partition_profile=partition_metadata.get(i, {})
        )
        clients.append(client)
        tier = partition_metadata.get(i, {}).get('tier', 'unknown')
        print(f"  Client {i}: {client.num_samples} samples | tier={tier}")
    
    print()

    # Static train-only complexity scoring and client-to-exit mapping
    complexity_profiles = compute_client_complexities(
        clients,
        server.get_weights(),
        probe_exit=args.probe_exit
    )
    exit_assignments = assign_client_exits(
        clients,
        complexity_profiles,
        policy=args.allocation_policy,
        uniform_exit=args.uniform_exit
    )

    for client in clients:
        profile = next(profile for profile in complexity_profiles if profile['client_id'] == client.client_id)
        client.set_assignment(
            assigned_exit=exit_assignments[client.client_id],
            complexity_score=profile['complexity_score'],
            complexity_breakdown=profile
        )

    print_assignment_table(clients)
    print()
    
    # Test loader for global evaluation
    test_loader = DataLoader(testset, batch_size=128, shuffle=False)
    
    # Training 
    print_separator()
    print("STARTING FEDERATED TRAINING")
    print_separator()
    
    current_lr = args.lr
    best_accuracy = 0.0
    
    for round_idx in range(args.rounds):
        # Get global weights
        global_weights = server.get_weights()
        
        # Select participating clients
        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)
        
        client_updates = []
        local_losses = []
        local_accs = []
        
        print(f"\n{'='*80}")
        print(f"  ROUND {round_idx+1}/{args.rounds} | Learning Rate: {current_lr:.6f}")
        print(f"{'='*80}")
        
        # Client Training
        print("\n📚 LOCAL TRAINING PHASE")
        print("-" * 50)
        
        round_client_stats = {}
        
        for idx in tqdm(idxs_users, desc=f"Training Round {round_idx+1}", leave=False):
            client = clients[idx]
            update, loss, acc = client.train(
                global_weights, 
                epochs=args.epochs, 
                batch_size=args.local_bs, 
                lr=current_lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                mixup_alpha=args.mixup_alpha,
                warmup_epochs=args.warmup_epochs,
                drop_path_rate=args.drop_path
            )
            client_updates.append(copy.deepcopy(update))
            local_losses.append(loss)
            local_accs.append(acc)
            
            round_client_stats[idx] = {
                'train_loss': loss,
                'train_acc': acc,
                'num_samples': client.num_samples,
                'assigned_exit': client.assigned_exit,
                'complexity_score': client.complexity_score
            }
        
        # Server Aggregation
        _, coverage_stats = server.aggregate(client_updates)
        
        # Evaluate each client on their local data using global model
        print("\n📊 PER-CLIENT ANALYSIS (After Aggregation)")
        print("-" * 50)
        
        for idx in sorted(round_client_stats.keys()):
            client = clients[idx]
            eval_loss, eval_acc = client.evaluate(server.get_weights())
            class_dist = get_class_distribution(trainset, user_groups[idx])
            
            print_client_analysis(
                client_id=idx,
                train_loss=round_client_stats[idx]['train_loss'],
                train_acc=round_client_stats[idx]['train_acc'],
                eval_loss=eval_loss,
                eval_acc=eval_acc,
                num_samples=round_client_stats[idx]['num_samples'],
                assigned_exit=round_client_stats[idx]['assigned_exit'],
                complexity_score=round_client_stats[idx]['complexity_score'],
                class_dist=class_dist
            )
        
        # Global Evaluation
        test_loss, test_acc, per_class_acc = server.evaluate(test_loader)
        
        # Update best accuracy
        if test_acc > best_accuracy:
            best_accuracy = test_acc
        
        # Summary Statistics
        avg_train_loss = sum(local_losses) / len(local_losses)
        avg_train_acc = sum(local_accs) / len(local_accs)
        participating_metrics = server.evaluate_on_clients([clients[idx] for idx in idxs_users])
        client_summary = summarize_client_metrics(participating_metrics)
        per_exit_metrics = server.evaluate_per_exit(test_loader)
        
        print("\n🌍 GLOBAL MODEL EVALUATION")
        print("-" * 50)
        print(f"  Average Training Loss: {avg_train_loss:.4f}")
        print(f"  Average Training Accuracy: {avg_train_acc:.2f}%")
        print("  ─────────────────────────────────")
        print(f"  Global Test Loss: {test_loss:.4f}")
        print(f"  Global Test Accuracy: {test_acc:.2f}%")
        print(f"  Mean Client Accuracy (@assigned exits): {client_summary['mean_accuracy']:.2f}%")
        print(f"  Worst Client Accuracy (@assigned exits): {client_summary['worst_accuracy']:.2f}%")
        print(f"  Best Accuracy So Far: {best_accuracy:.2f}%")
        deep_keys = [key for key, contributors in coverage_stats.items() if key.startswith('blocks.') and contributors > 0]
        print(f"  Updated Parameter Tensors This Round: {sum(1 for c in coverage_stats.values() if c > 0)}")
        print(f"  Deep Block Coverage Entries: {len(deep_keys)}")
        
        # Per-Class Accuracy
        print("\n📈 PER-CLASS ACCURACY")
        print("-" * 50)
        for class_name, class_acc in per_class_acc.items():
            bar = '█' * int(class_acc / 5) + '░' * (20 - int(class_acc / 5))
            print(f"  {class_name:12s} │{bar}│ {class_acc:.1f}%")

        print("\n🚪 GLOBAL PER-EXIT DIAGNOSTIC")
        print("-" * 50)
        for exit_idx, metrics in per_exit_metrics.items():
            print(f"  Exit {exit_idx}: Loss={metrics['loss']:.4f} | Accuracy={metrics['accuracy']:.2f}%")
        
        # Early Exit Inference evaluation
        server.evaluate_adaptive(test_loader)

        # Save round stats
        client_eval_metrics = {}
        for idx in idxs_users:
            eval_loss, eval_acc = clients[idx].evaluate(server.get_weights())
            client_eval_metrics[idx] = {
                'loss': eval_loss,
                'accuracy': eval_acc,
                'assigned_exit': clients[idx].assigned_exit,
                'complexity_score': clients[idx].complexity_score
            }
        
        server.save_round_stats(round_idx, test_acc, test_loss, client_eval_metrics, per_class_acc)
        
        # Learning rate decay
        current_lr *= args.lr_decay
    
    # Final Summary
    print("\n")
    print_separator('=')
    print("  TRAINING COMPLETE - FINAL SUMMARY")
    print_separator('=')
    
    final_loss, final_acc, final_per_class = server.evaluate(test_loader)
    final_client_metrics = server.evaluate_on_clients(clients)
    final_client_summary = summarize_client_metrics(final_client_metrics)
    final_per_exit = server.evaluate_per_exit(test_loader)
    
    print(f"\n🎯 Final Global Test Accuracy (All {DEPTH} Layers): {final_acc:.2f}%")
    print(f"📉 Final Global Test Loss: {final_loss:.4f}")
    print(f"📊 Final Mean Client Accuracy (@assigned exits): {final_client_summary['mean_accuracy']:.2f}%")
    print(f"📉 Final Worst Client Accuracy (@assigned exits): {final_client_summary['worst_accuracy']:.2f}%")
    print(f"🏆 Best Accuracy Achieved: {best_accuracy:.2f}%")

    print("\n🚪 EARLY EXIT INFERENCE COMPARISON")
    print("-" * 50)
    for thresh in [0.5, 0.6, 0.7, 0.8, 0.9]:
        server.evaluate_adaptive(test_loader, threshold=thresh)
    
    print("\n📊 FINAL PER-CLIENT ANALYSIS")
    print("-" * 50)
    
    for client in clients:
        eval_loss, eval_acc = client.evaluate(server.get_weights())
        class_dist = get_class_distribution(trainset, user_groups[client.client_id])
        stats = client.get_stats()
        exit_profile = client.evaluate_exit_profile(server.get_weights())
        
        print(f"\n┌─ Client {client.client_id}")
        print(f"│  Total Samples: {client.num_samples}")
        print(f"│  Partition Tier: {stats['partition_profile'].get('tier', 'unknown')}")
        print(f"│  Assigned Exit: {client.assigned_exit}/{DEPTH}")
        print(f"│  Complexity Score: {client.complexity_score:.4f}")
        print(f"│  Final Eval Accuracy: {eval_acc:.2f}%")
        print(f"│  Final Eval Loss: {eval_loss:.4f}")
        if stats['train_acc_history']:
            print(f"│  Training Accuracy Progress: {stats['train_acc_history'][0]:.1f}% → {stats['train_acc_history'][-1]:.1f}%")
        if exit_profile:
            profile_str = ', '.join([f"E{exit_idx}:{acc:.1f}%" for exit_idx, acc in exit_profile.items()])
            print(f"│  Exit Profile: {profile_str}")
        print(f"│  Class Distribution: {class_dist}")
        print(f"└{'─' * 50}")
    
    print("\n🚪 FINAL GLOBAL PER-EXIT DIAGNOSTIC")
    print("-" * 50)
    for exit_idx, metrics in final_per_exit.items():
        print(f"  Exit {exit_idx}: Loss={metrics['loss']:.4f} | Accuracy={metrics['accuracy']:.2f}%")

    print("\n📈 FINAL PER-CLASS ACCURACY")
    print("-" * 50)
    for class_name, class_acc in final_per_class.items():
        bar = '█' * int(class_acc / 5) + '░' * (20 - int(class_acc / 5))
        status = "✓" if class_acc >= 90 else "○"
        print(f"  {status} {class_name:12s} │{bar}│ {class_acc:.1f}%")
    
    # Final status
    print("\n")
    if final_acc >= 90:
        print("✅ SUCCESS: Achieved 90%+ accuracy!")
    else:
        print(f"⚠️  Current accuracy: {final_acc:.2f}% (Target: 90%+)")
        print("    Suggestions:")
        print("    - Increase --rounds (try 100)")
        print("    - Increase --epochs (try 10)")
        print("    - Adjust --lr (try 0.05 or 0.2)")
    
    print_separator()

if __name__ == '__main__':
    main()
