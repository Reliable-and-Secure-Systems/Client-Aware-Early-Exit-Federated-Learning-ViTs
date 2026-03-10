import torch
import copy
from models.vit import get_vit_cifar, EXIT_THRESHOLD, DEPTH

class Server:
    def __init__(self, device='cpu', drop_path_rate=0.0):
        # Initialize the global model with the specified drop path rate
        self.global_model = get_vit_cifar(drop_path_rate=drop_path_rate).to(device)
        self.device = device
        self.round_history = []

    def get_weights(self):
        """Return the current global model weights."""
        return self.global_model.state_dict()

    def aggregate(self, client_updates):
        """
        Perform mask-aware FedAvg over only the parameters covered by each client subnet.
        """
        if not client_updates:
            return self.get_weights(), {}

        total_samples = sum(update['num_samples'] for update in client_updates)
        current_weights = self.global_model.state_dict()
        avg_weights = copy.deepcopy(current_weights)
        weighted_sums = {
            key: torch.zeros_like(value, dtype=torch.float32)
            for key, value in current_weights.items()
        }
        total_ratios = {key: 0.0 for key in current_weights.keys()}
        contributor_counts = {key: 0 for key in current_weights.keys()}

        for update in client_updates:
            ratio = update['num_samples'] / total_samples if total_samples > 0 else 0.0
            for key in update['covered_keys']:
                weighted_sums[key] += update['weights'][key].to(self.device, dtype=torch.float32) * ratio
                total_ratios[key] += ratio
                contributor_counts[key] += 1

        for key, current_value in current_weights.items():
            if total_ratios[key] > 0:
                avg_weights[key] = (weighted_sums[key] / total_ratios[key]).to(dtype=current_value.dtype)
            else:
                avg_weights[key] = current_value

        self.global_model.load_state_dict(avg_weights)
        return avg_weights, contributor_counts

    def evaluate(self, testloader):
        """Evaluate the global model at the deepest exit on the hold-out test set."""
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Per-class accuracy tracking
        class_correct = [0] * 10
        class_total = [0] * 10
        
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.global_model.forward_until_exit(images, max_exit=DEPTH - 1)
                final_logits = outputs[-1]
                
                loss = criterion(final_logits, labels)
                
                total_loss += loss.item()
                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Track per-class accuracy
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_total[label] += 1
                    if predicted[i] == label:
                        class_correct[label] += 1
                
        avg_loss = total_loss / len(testloader) if len(testloader) > 0 else 0
        accuracy = 100.0 * correct / total if total > 0 else 0
        
        # Calculate per-class accuracy
        per_class_acc = {}
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                       'dog', 'frog', 'horse', 'ship', 'truck']
        for i in range(10):
            if class_total[i] > 0:
                per_class_acc[class_names[i]] = 100.0 * class_correct[i] / class_total[i]
            else:
                per_class_acc[class_names[i]] = 0.0
        
        return avg_loss, accuracy, per_class_acc

    def evaluate_per_exit(self, testloader):
        """Evaluate the shared global model at every exit depth."""
        self.global_model.eval()
        totals = [{'correct': 0, 'loss': 0.0} for _ in range(DEPTH)]
        total = 0
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                total += labels.size(0)
                for exit_idx, logits in enumerate(outputs):
                    loss = criterion(logits, labels)
                    totals[exit_idx]['loss'] += loss.item() * labels.size(0)
                    _, predicted = logits.max(1)
                    totals[exit_idx]['correct'] += predicted.eq(labels).sum().item()

        if total == 0:
            return {}

        return {
            exit_idx + 1: {
                'loss': metrics['loss'] / total,
                'accuracy': 100.0 * metrics['correct'] / total
            }
            for exit_idx, metrics in enumerate(totals)
        }

    def evaluate_adaptive(self, testloader, threshold=EXIT_THRESHOLD):
        """Evaluate using adaptive early exit — images exit as soon as confidence > threshold."""
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()

        total_loss = 0.0
        correct = 0
        total = 0

        class_correct = [0] * 10
        class_total = [0] * 10
        exit_counts = [0] * DEPTH

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
#for early exit in inference
                final_logits, exit_indices = self.global_model.forward_adaptive(images, threshold=threshold)

                loss = criterion(final_logits, labels)
                total_loss += loss.item()
                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                for e in exit_indices:
                    exit_counts[e.item()] += 1

                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_total[label] += 1
                    if predicted[i] == label:
                        class_correct[label] += 1

        avg_loss = total_loss / len(testloader) if len(testloader) > 0 else 0
        accuracy = 100.0 * correct / total if total > 0 else 0

        per_class_acc = {}
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
        for i in range(10):
            if class_total[i] > 0:
                per_class_acc[class_names[i]] = 100.0 * class_correct[i] / class_total[i]
            else:
                per_class_acc[class_names[i]] = 0.0

        avg_exit = sum(i * c for i, c in enumerate(exit_counts)) / total if total > 0 else (DEPTH - 1)
        layers_saved = (1 - (avg_exit + 1) / DEPTH) * 100

        print(f"\n  [Early Exit Inference] threshold={threshold}")
        print(f"    Accuracy: {accuracy:.2f}%  |  Avg Exit Layer: {avg_exit + 1:.2f}/{DEPTH}  |  Compute Saved: {layers_saved:.1f}%")
        print("    Exit Distribution:")
        for i, count in enumerate(exit_counts):
            pct = 100.0 * count / total if total > 0 else 0
            bar = '█' * int(pct / 3) + '░' * (33 - int(pct / 3))
            print(f"      Exit {i+1}: {bar} {count:5d} ({pct:.1f}%)")

        return avg_loss, accuracy, per_class_acc, exit_counts

    def evaluate_on_clients(self, clients):
        """
        Evaluate the global model on each client's local data.
        Returns a dict with per-client metrics.
        """
        global_weights = self.get_weights()
        client_metrics = {}
        
        for client in clients:
            loss, acc = client.evaluate(global_weights)
            client_metrics[client.client_id] = {
                'loss': loss,
                'accuracy': acc,
                'num_samples': client.num_samples,
                'assigned_exit': client.assigned_exit
            }
        
        return client_metrics

    def save_round_stats(self, round_idx, global_acc, global_loss, client_metrics, per_class_acc):
        """Save statistics for this round."""
        self.round_history.append({
            'round': round_idx,
            'global_accuracy': global_acc,
            'global_loss': global_loss,
            'client_metrics': client_metrics,
            'per_class_accuracy': per_class_acc
        })
