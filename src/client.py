import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import math
from models.vit import get_vit_cifar, EarlyExitLoss, DEPTH

class Client:
    def __init__(
        self,
        client_id,
        dataset,
        indices,
        device='cpu',
        partition_profile=None,
        num_classes=10,
        requirements=None,
    ):
        self.client_id = client_id
        self.dataset = Subset(dataset, indices)
        self.device = device
        self.num_samples = len(indices)
        self.indices = indices
        self.partition_profile = partition_profile or {}
        self.num_classes = num_classes

        self.requirements = requirements or {
            "target_accuracy": 80.0,
            "latency_budget_ms": 50.0,
            "hardware_score": 0.5,
            "throughput_priority": 0.5,
            "task_num_classes": num_classes,
        }

        self.assigned_exit = DEPTH
        self.complexity_score = 0.0
        self.complexity_breakdown = {}

        self.train_loss_history = []
        self.train_acc_history = []

    def set_assignment(self, assigned_exit, complexity_score=0.0, complexity_breakdown=None):
        self.assigned_exit = int(assigned_exit)
        self.complexity_score = float(complexity_score)
        self.complexity_breakdown = complexity_breakdown or {}

    def get_requirement_profile(self):
        return {
            "target_accuracy": self.requirements.get("target_accuracy", 80.0),
            "latency_budget_ms": self.requirements.get("latency_budget_ms", 50.0),
            "hardware_score": self.requirements.get("hardware_score", 0.5),
            "throughput_priority": self.requirements.get("throughput_priority", 0.5),
            "task_num_classes": self.requirements.get("task_num_classes", self.num_classes),
        }

    def find_min_exit_for_requirements(
        self,
        global_weights,
        target_accuracy=None,
        latency_budget_ms=None,
        exit_latency_ms=None,
        batch_size=64,
    ):
        """Shallowest exit k such that per-exit local accuracy and (simulated) latency
        meet the client's explicit requirements; hardware caps max k; throughput tightens
        latency budget. Exit choice is *not* derived from label-entropy ranking (see
        complexity mode in main.py). ``task_num_classes`` in requirements is metadata
        for the deployment story (e.g. binary vs fine-grained task), not the CIFAR label count.
        """
        requirements = self.get_requirement_profile()

        target_accuracy = (
            target_accuracy
            if target_accuracy is not None
            else requirements["target_accuracy"]
        )

        base_latency_budget_ms = (
            latency_budget_ms
            if latency_budget_ms is not None
            else requirements["latency_budget_ms"]
        )

        hw = float(np.clip(requirements.get("hardware_score", 0.5), 0.0, 1.0))
        tp = float(np.clip(requirements.get("throughput_priority", 0.5), 0.0, 1.0))

        # Deepest exit index this client is assumed to afford (proof-of-concept cap).
        max_exit_hw = max(1, min(DEPTH, int(round(hw * DEPTH))))

        # Higher throughput_priority → stricter effective latency budget (prefer shallower exits).
        effective_latency_budget_ms = float(base_latency_budget_ms) * (1.0 - 0.4 * tp)

        if exit_latency_ms is None:
            # Simulated per-exit cost; replace with measured timings for a deployment study.
            exit_latency_ms = {
                1: 10.0,
                2: 20.0,
                3: 30.0,
                4: 40.0,
                5: 50.0,
                6: 60.0,
            }

        exit_profile = self.evaluate_exit_profile(
            global_weights,
            batch_size=batch_size,
        )

        feasible_exits = []
        allowed_range = range(1, max_exit_hw + 1)

        for exit_idx in allowed_range:
            acc = exit_profile.get(exit_idx, 0.0)
            latency = exit_latency_ms.get(exit_idx, float("inf"))

            if acc >= target_accuracy and latency <= effective_latency_budget_ms:
                feasible_exits.append(exit_idx)

        if feasible_exits:
            selected_exit = min(feasible_exits)
        else:
            selected_exit = max(
                allowed_range,
                key=lambda e: (
                    exit_profile.get(e, 0.0)
                    - max(0.0, exit_latency_ms.get(e, 0.0) - effective_latency_budget_ms)
                ),
            )

        return selected_exit, {
            "exit_accuracy_profile": exit_profile,
            "target_accuracy": target_accuracy,
            "latency_budget_ms": base_latency_budget_ms,
            "effective_latency_budget_ms": effective_latency_budget_ms,
            "exit_latency_ms": exit_latency_ms,
            "hardware_score": hw,
            "throughput_priority": tp,
            "max_exit_hardware": max_exit_hw,
            "selected_exit": selected_exit,
            "task_num_classes": int(requirements.get("task_num_classes", self.num_classes)),
        }

    def get_assigned_exit_idx(self):
        return max(0, self.assigned_exit - 1)
        
    def train(self, global_weights, epochs=1, batch_size=32, lr=0.01, momentum=0.9,
              weight_decay=5e-4, mixup_alpha=0.0, warmup_epochs=0, drop_path_rate=0.0,
              mu=0.0, distill_weight=0.0, distill_temp=3.0, lr_schedule='cosine',
              attn_drop_rate=0.0, train_max_exit_idx=None):
        """train_max_exit_idx: if set, 0-based last exit to train (e.g. DEPTH-1 = full model), overriding assigned_exit."""
        model = get_vit_cifar(num_classes=self.num_classes, drop_path_rate=drop_path_rate,
                              attn_drop_rate=attn_drop_rate).to(self.device).train()
        model.load_state_dict(global_weights)
        if train_max_exit_idx is not None:
            max_exit = max(0, min(int(train_max_exit_idx), DEPTH - 1))
        else:
            max_exit = self.get_assigned_exit_idx()

        trainable_params = list(model.trainable_parameters(max_exit))
        optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        trainloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)
        total_steps = epochs * len(trainloader)
        step = 0

        criterion = EarlyExitLoss(
            distill_weight=distill_weight,
            distill_temp=distill_temp,
        ).to(self.device)

        global_params = None
        if mu > 0:
            global_params = {name: p.clone().detach() for name, p in model.named_parameters()
                            if p.requires_grad}

        epoch_loss = []
        epoch_acc = []
        use_mixup = mixup_alpha > 0

        for epoch in range(epochs):
            batch_loss = []
            correct = 0
            total = 0

            for images, labels in trainloader:
                images, labels = images.to(self.device), labels.to(self.device)

                current_lr = self._get_lr(lr, step, total_steps, warmup_epochs * len(trainloader),
                                          lr_schedule)
                for g in optimizer.param_groups:
                    g['lr'] = current_lr
                step += 1

                if use_mixup:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    idx = torch.randperm(images.size(0), device=images.device)
                    mixed_x = lam * images + (1 - lam) * images[idx]
                    y1, y2 = labels, labels[idx]
                    soft_labels = (lam * F.one_hot(y1, self.num_classes).float()
                                   + (1 - lam) * F.one_hot(y2, self.num_classes).float())
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(mixed_x, max_exit=max_exit)
                    loss = criterion(outputs, soft_labels, max_exit=max_exit)
                else:
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(images, max_exit=max_exit)
                    loss = criterion(outputs, labels, max_exit=max_exit)

                if mu > 0 and global_params is not None:
                    prox = 0.0
                    for name, param in model.named_parameters():
                        if param.requires_grad and name in global_params:
                            prox += ((param - global_params[name]) ** 2).sum()
                    loss = loss + (mu / 2.0) * prox

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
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
        
        self.train_loss_history.append(avg_loss)
        self.train_acc_history.append(avg_acc)

        return {
            'client_id': self.client_id,
            'weights': model.active_state_dict(max_exit),
            'covered_keys': model.covered_parameter_names(max_exit),
            'num_samples': self.num_samples,
            'assigned_exit': self.assigned_exit
        }, avg_loss, avg_acc

    @staticmethod
    def _get_lr(base_lr, step, total_steps, warmup_steps, schedule):
        if step < warmup_steps and warmup_steps > 0:
            return base_lr * (step + 1) / warmup_steps
        if schedule == 'cosine':
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return base_lr * 0.5 * (1 + math.cos(math.pi * progress))
        return base_lr

    def evaluate(self, global_weights, batch_size=64, exit_override=None):
        model = get_vit_cifar(num_classes=self.num_classes).to(self.device)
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
        
        accuracy = 100.0 * correct / total if total > 0 else 0
        avg_loss = total_loss / total if total > 0 else 0
        
        return avg_loss, accuracy

    def evaluate_exit_profile(self, global_weights, batch_size=64, max_exit_idx=None):
        """Profile accuracy at each early exit. Default: all exits (needed for requirement-based assignment)."""
        model = get_vit_cifar(num_classes=self.num_classes).to(self.device)
        model.load_state_dict(global_weights)
        model.eval()
        if max_exit_idx is None:
            max_exit = DEPTH - 1
        else:
            max_exit = max(0, min(int(max_exit_idx), DEPTH - 1))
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
        label_dist = self.get_class_distribution(self.dataset.dataset)
        counts = np.array(list(label_dist.values()), dtype=np.float64)
        probs = counts / counts.sum() if counts.sum() > 0 else np.array([1.0])
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        max_entropy = np.log(self.num_classes)
        normalized_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0
        imbalance = float(1.0 - probs.min() / (probs.max() + 1e-12)) if len(probs) > 0 else 0.0

        model = get_vit_cifar(num_classes=self.num_classes).to(self.device)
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
                    probs_tensor = F.softmax(logits, dim=-1)
                    confidence_sum += probs_tensor.max(dim=-1).values.sum().item()
                    confidence_count += probs_tensor.size(0)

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
        import numpy as np
        targets = np.array(full_dataset.targets)
        client_targets = targets[self.indices]
        unique, counts = np.unique(client_targets, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))

    def get_stats(self):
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
