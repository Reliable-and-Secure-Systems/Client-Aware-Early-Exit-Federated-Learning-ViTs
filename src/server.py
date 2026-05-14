import torch
import copy
from models.vit import get_vit_cifar, EXIT_THRESHOLD

class Server:
    def __init__(
        self,
        device='cpu',
        drop_path_rate=0.0,
        num_classes=10,
        server_momentum=0.0,
        attn_drop_rate=0.0,
        embed_dim=256,
        depth=6,
        num_heads=4,
        mlp_dropout=0.0,
    ):
        self.global_model = get_vit_cifar(
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
            attn_drop_rate=attn_drop_rate,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_dropout=mlp_dropout,
        ).to(device)
        self.device = device
        self.num_classes = num_classes
        self.round_history = []
        self.server_momentum = server_momentum
        self.momentum_buffer = None

    def get_weights(self):
        return self.global_model.state_dict()

    def aggregate(self, client_updates):
        if not client_updates:
            return self.get_weights(), {}

        total_samples = sum(update['num_samples'] for update in client_updates)
        current_weights = self.global_model.state_dict()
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

        avg_weights = copy.deepcopy(current_weights)
        for key, current_value in current_weights.items():
            if total_ratios[key] > 0:
                avg_weights[key] = (weighted_sums[key] / total_ratios[key]).to(dtype=current_value.dtype)
            else:
                avg_weights[key] = current_value

        if self.server_momentum > 0:
            beta = self.server_momentum
            if self.momentum_buffer is None:
                self.momentum_buffer = {}
                for key in current_weights:
                    delta = avg_weights[key].float() - current_weights[key].float()
                    self.momentum_buffer[key] = delta
            else:
                for key in current_weights:
                    if total_ratios[key] > 0:
                        delta = avg_weights[key].float() - current_weights[key].float()
                        self.momentum_buffer[key] = beta * self.momentum_buffer[key] + (1 - beta) * delta
                    else:
                        self.momentum_buffer[key] = beta * self.momentum_buffer[key]

            final_weights = copy.deepcopy(current_weights)
            for key in current_weights:
                final_weights[key] = (current_weights[key].float() + self.momentum_buffer[key]).to(
                    dtype=current_weights[key].dtype)
            avg_weights = final_weights

        self.global_model.load_state_dict(avg_weights)
        return avg_weights, contributor_counts

    def evaluate(self, testloader, class_names=None):
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        class_correct = [0] * self.num_classes
        class_total = [0] * self.num_classes
        
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                d = self.global_model.depth
                outputs = self.global_model.forward_until_exit(images, max_exit=d - 1)
                final_logits = outputs[-1]
                
                loss = criterion(final_logits, labels)
                
                total_loss += loss.item()
                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_total[label] += 1
                    if predicted[i] == label:
                        class_correct[label] += 1
                
        avg_loss = total_loss / len(testloader) if len(testloader) > 0 else 0
        accuracy = 100.0 * correct / total if total > 0 else 0
        
        if class_names is None:
            class_names = [str(i) for i in range(self.num_classes)]
        per_class_acc = {}
        for i in range(self.num_classes):
            name = class_names[i] if i < len(class_names) else str(i)
            if class_total[i] > 0:
                per_class_acc[name] = 100.0 * class_correct[i] / class_total[i]
            else:
                per_class_acc[name] = 0.0
        
        return avg_loss, accuracy, per_class_acc

    def evaluate_per_exit(self, testloader):
        self.global_model.eval()
        d = self.global_model.depth
        totals = [{'correct': 0, 'loss': 0.0} for _ in range(d)]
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
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()

        total_loss = 0.0
        correct = 0
        total = 0

        class_correct = [0] * self.num_classes
        class_total = [0] * self.num_classes
        d = self.global_model.depth
        exit_counts = [0] * d

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)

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
        for i in range(self.num_classes):
            if class_total[i] > 0:
                per_class_acc[str(i)] = 100.0 * class_correct[i] / class_total[i]
            else:
                per_class_acc[str(i)] = 0.0

        avg_exit = sum(i * c for i, c in enumerate(exit_counts)) / total if total > 0 else (d - 1)
        layers_saved = (1 - (avg_exit + 1) / d) * 100

        print(f"\n  [Early Exit Inference] threshold={threshold}")
        print(f"    Accuracy: {accuracy:.2f}%  |  Avg Exit Layer: {avg_exit + 1:.2f}/{d}  |  Compute Saved: {layers_saved:.1f}%")
        print("    Exit Distribution:")
        for i, count in enumerate(exit_counts):
            pct = 100.0 * count / total if total > 0 else 0
            bar = '█' * int(pct / 3) + '░' * (33 - int(pct / 3))
            print(f"      Exit {i+1}: {bar} {count:5d} ({pct:.1f}%)")

        return avg_loss, accuracy, per_class_acc, exit_counts

    def evaluate_on_clients(self, clients):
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
        self.round_history.append({
            'round': round_idx,
            'global_accuracy': global_acc,
            'global_loss': global_loss,
            'client_metrics': client_metrics,
            'per_class_accuracy': per_class_acc
        })
