import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
from models.vit import get_vit_cifar, EarlyExitLoss, DEPTH

class Client:
    def __init__(self, client_id, dataset, indices, device='cpu', partition_profile=None):
        self.client_id = client_id
        self.dataset = Subset(dataset, indices)
        self.device = device
        self.num_samples = len(indices)
        self.indices = indices
        self.partition_profile = partition_profile or {}
        self.assigned_exit = DEPTH
        self.complexity_score = 0.0
        self.complexity_breakdown = {}
        
        # Store training history
        self.train_loss_history = []
        self.train_acc_history = []

    def set_assignment(self, assigned_exit, complexity_score=0.0, complexity_breakdown=None):
        self.assigned_exit = int(assigned_exit)
        self.complexity_score = float(complexity_score)
        self.complexity_breakdown = complexity_breakdown or {}

    def get_assigned_exit_idx(self):
        return max(0, self.assigned_exit - 1)
        
    def train(self, global_weights, epochs=1, batch_size=32, lr=0.01, momentum=0.9, weight_decay=5e-4, mixup_alpha=0.0, warmup_epochs=0, drop_path_rate=0.0):
        """
        Train the model locally on client data.
        mixup_alpha: Beta param for mixup (0 = off). warmup_epochs: LR warmup (0 = off).
        """
        model = get_vit_cifar(drop_path_rate=drop_path_rate).to(self.device).train()
        model.load_state_dict(global_weights)
        max_exit = self.get_assigned_exit_idx()

        optimizer = optim.AdamW(
            list(model.trainable_parameters(max_exit)),
            lr=lr,
            weight_decay=weight_decay
        )
        criterion = EarlyExitLoss().to(self.device)
        trainloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

        epoch_loss = []
        epoch_acc = []
        use_mixup = mixup_alpha > 0

        for epoch in range(epochs):
            # LR warmup
            if warmup_epochs > 0 and epoch < warmup_epochs:
                scale = (epoch + 1) / warmup_epochs
                for g in optimizer.param_groups:
                    g['lr'] = lr * scale

            batch_loss = []
            correct = 0
            total = 0

            for images, labels in trainloader:
                images, labels = images.to(self.device), labels.to(self.device)

                if use_mixup:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    idx = torch.randperm(images.size(0), device=images.device)
                    mixed_x = lam * images + (1 - lam) * images[idx]
                    y1, y2 = labels, labels[idx]
                    soft_labels = lam * F.one_hot(y1, 10).float() + (1 - lam) * F.one_hot(y2, 10).float()
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(mixed_x, max_exit=max_exit)
                    loss = criterion(outputs, soft_labels, max_exit=max_exit)
                else:
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(images, max_exit=max_exit)
                    loss = criterion(outputs, labels, max_exit=max_exit)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

                batch_loss.append(loss.item())
                _, predicted = outputs[-1].max(1)
                total += labels.size(0)
                if use_mixup:
                    correct += (lam * (predicted == y1).float() + (1 - lam) * (predicted == y2).float()).sum().item()
                else:
                    correct += predicted.eq(labels).sum().item()

            epoch_loss.append(sum(batch_loss) / len(batch_loss))
            epoch_acc.append(100.0 * correct / total)

        avg_loss = sum(epoch_loss) / len(epoch_loss)
        avg_acc = sum(epoch_acc) / len(epoch_acc)
        
        # Store history
        self.train_loss_history.append(avg_loss)
        self.train_acc_history.append(avg_acc)

        return {
            'client_id': self.client_id,
            'weights': model.active_state_dict(max_exit),
            'covered_keys': model.covered_parameter_names(max_exit),
            'num_samples': self.num_samples,
            'assigned_exit': self.assigned_exit
        }, avg_loss, avg_acc

    def evaluate(self, global_weights, batch_size=64, exit_override=None):
        """
        Evaluate the global model on this client's local data at the assigned exit.
        """
        model = get_vit_cifar().to(self.device)
        model.load_state_dict(global_weights)
        model.eval()
        max_exit = max(0, min((exit_override or self.assigned_exit) - 1, DEPTH - 1))
        
        criterion = nn.CrossEntropyLoss()
        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False)
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = model.forward_until_exit(images, max_exit=max_exit)
                final_logits = outputs[-1]
                
                loss = criterion(final_logits, labels)
                
                total_loss += loss.item() * labels.size(0)
                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Optional: log avg exit (0 to 5)
                # avg_exit = exit_indices.float().mean().item() + 1
        
        accuracy = 100.0 * correct / total if total > 0 else 0
        avg_loss = total_loss / total if total > 0 else 0
        
        return avg_loss, accuracy

    def evaluate_exit_profile(self, global_weights, batch_size=64):
        """
        Evaluate accuracy at every available exit up to the assigned boundary.
        """
        model = get_vit_cifar().to(self.device)
        model.load_state_dict(global_weights)
        model.eval()
        max_exit = self.get_assigned_exit_idx()
        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False)

        correct = [0] * (max_exit + 1)
        total = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model.forward_until_exit(images, max_exit=max_exit)
                total += labels.size(0)
                for exit_idx, logits in enumerate(outputs):
                    _, predicted = logits.max(1)
                    correct[exit_idx] += predicted.eq(labels).sum().item()

        if total == 0:
            return {}

        return {
            exit_idx + 1: 100.0 * hits / total
            for exit_idx, hits in enumerate(correct)
        }

    def compute_complexity_profile(self, global_weights, probe_exit=2, batch_size=64):
        """
        Estimate train-only client complexity using label entropy and shallow-exit confidence.
        Higher entropy and lower confidence imply higher complexity.
        """
        label_dist = self.get_class_distribution(self.dataset.dataset)
        counts = np.array(list(label_dist.values()), dtype=np.float64)
        probs = counts / counts.sum() if counts.sum() > 0 else np.array([1.0])
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        normalized_entropy = float(entropy / np.log(10)) if counts.sum() > 0 else 0.0
        imbalance = float(1.0 - probs.min() / (probs.max() + 1e-12)) if len(probs) > 0 else 0.0

        model = get_vit_cifar().to(self.device)
        model.load_state_dict(global_weights)
        model.eval()

        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False)
        probe_exit = max(1, min(probe_exit, DEPTH))

        confidence_sum = 0.0
        confidence_count = 0
        with torch.no_grad():
            for images, _ in dataloader:
                images = images.to(self.device)
                outputs = model.forward_until_exit(images, max_exit=probe_exit - 1)
                for logits in outputs:
                    probs = F.softmax(logits, dim=-1)
                    confidence_sum += probs.max(dim=-1).values.sum().item()
                    confidence_count += probs.size(0)

        mean_confidence = confidence_sum / confidence_count if confidence_count > 0 else 0.0
        score = 0.65 * normalized_entropy + 0.35 * (1.0 - mean_confidence)

        return {
            'label_entropy': normalized_entropy,
            'class_imbalance': imbalance,
            'mean_shallow_confidence': mean_confidence,
            'complexity_score': score,
            'num_samples': self.num_samples,
            'partition_tier': self.partition_profile.get('tier', 'unknown')
        }

    def get_class_distribution(self, full_dataset):
        """Get the class distribution for this client's data."""
        import numpy as np
        targets = np.array(full_dataset.targets)
        client_targets = targets[self.indices]
        unique, counts = np.unique(client_targets, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))

    def get_stats(self):
        """Get client statistics."""
        return {
            'client_id': self.client_id,
            'num_samples': self.num_samples,
            'assigned_exit': self.assigned_exit,
            'complexity_score': self.complexity_score,
            'train_loss_history': self.train_loss_history,
            'train_acc_history': self.train_acc_history,
            'partition_profile': self.partition_profile,
            'complexity_breakdown': self.complexity_breakdown
        }
