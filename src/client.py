import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import math
import random
from models.vit import get_vit_cifar, EarlyExitLoss, DEPTH
from src.reliability import (
    classification_loss,
    consistency_kl,
    evaluate_model_reliability,
    functional_faulted_forward_until_exit,
    sample_fault_spec,
)


def _rand_bbox(h, w, lam):
    cut_rat = np.sqrt(max(0.0, min(1.0, 1.0 - lam)))
    cut_w = max(1, int(w * cut_rat))
    cut_h = max(1, int(h * cut_rat))
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    bbx1 = int(np.clip(cx - cut_w // 2, 0, w))
    bby1 = int(np.clip(cy - cut_h // 2, 0, h))
    bbx2 = int(np.clip(cx + (cut_w - cut_w // 2), 0, w))
    bby2 = int(np.clip(cy + (cut_h - cut_h // 2), 0, h))
    return bbx1, bby1, bbx2, bby2


def _apply_cutmix(images, labels, alpha, num_classes, device):
    lam = float(np.random.beta(alpha, alpha))
    _, _, h, w = images.shape
    idx = torch.randperm(images.size(0), device=device)
    bbx1, bby1, bbx2, bby2 = _rand_bbox(h, w, lam)
    mixed = images.clone()
    mixed[:, :, bbx1:bbx2, bby1:bby2] = images[idx, :, bbx1:bbx2, bby1:bby2]
    lam_box = 1.0 - (bbx2 - bbx1) * (bby2 - bby1) / (h * w)
    lam_box = float(np.clip(lam_box, 0.0, 1.0))
    y_a, y_b = labels, labels[idx]
    soft = lam_box * F.one_hot(y_a, num_classes).float() + (1.0 - lam_box) * F.one_hot(y_b, num_classes).float()
    return mixed, soft, lam_box, y_a, y_b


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
        vit_config=None,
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

        self.vit_config = dict(vit_config) if vit_config else {}
        self.model_depth = int(self.vit_config.get("depth", DEPTH))
        self.assigned_exit = self.model_depth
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
        d = self.model_depth
        max_exit_hw = max(1, min(d, int(round(hw * d))))

        # Higher throughput_priority → stricter effective latency budget (prefer shallower exits).
        effective_latency_budget_ms = float(base_latency_budget_ms) * (1.0 - 0.4 * tp)

        if exit_latency_ms is None:
            # Simulated per-exit cost; replace with measured timings for a deployment study.
            exit_latency_ms = {i: float(i * 10.0) for i in range(1, d + 1)}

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
        
    def _vit_kwargs(self, drop_path_rate, attn_drop_rate):
        kw = {
            "num_classes": self.num_classes,
            "drop_path_rate": drop_path_rate,
            "attn_drop_rate": attn_drop_rate,
        }
        kw.update(self.vit_config)
        return kw

    def _make_model(self, drop_path_rate, attn_drop_rate):
        return get_vit_cifar(**self._vit_kwargs(drop_path_rate, attn_drop_rate)).to(self.device)

    def train(
        self,
        global_weights,
        epochs=1,
        batch_size=32,
        lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        mixup_alpha=0.0,
        cutmix_alpha=0.0,
        cutmix_prob=0.5,
        warmup_epochs=0,
        drop_path_rate=0.0,
        mu=0.0,
        distill_weight=0.0,
        distill_temp=3.0,
        lr_schedule="cosine",
        attn_drop_rate=0.0,
        train_max_exit_idx=None,
        reliability_aware_ft=False,
        fault_probability=0.0,
        reliability_lambda=0.0,
        fault_seed=None,
    ):
        """train_max_exit_idx: if set, 0-based last exit to train (full model = depth-1), overriding assigned_exit."""
        model = self._make_model(drop_path_rate, attn_drop_rate).train()
        model.load_state_dict(global_weights)
        md = model.depth
        if train_max_exit_idx is not None:
            max_exit = max(0, min(int(train_max_exit_idx), md - 1))
        else:
            max_exit = self.get_assigned_exit_idx()

        trainable_params = list(model.trainable_parameters(max_exit))
        optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        trainloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)
        total_steps = epochs * len(trainloader)
        step = 0

        criterion = EarlyExitLoss(
            depth=md,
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
        use_cutmix = cutmix_alpha > 0
        reliability_rng = random.Random(fault_seed)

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

                do_cutmix = False
                if use_cutmix and use_mixup:
                    do_cutmix = torch.rand(1).item() < cutmix_prob
                elif use_cutmix:
                    do_cutmix = True

                lam_m = None
                y1 = y2 = None
                if do_cutmix and use_cutmix:
                    mixed_x, soft_labels, lam_box, y1, y2 = _apply_cutmix(
                        images, labels, cutmix_alpha, self.num_classes, images.device
                    )
                    lam_m = lam_box
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(mixed_x, max_exit=max_exit)
                    loss = criterion(outputs, soft_labels, max_exit=max_exit)
                    reliability_inputs = mixed_x
                    reliability_targets = soft_labels
                elif use_mixup:
                    lam_m = float(np.random.beta(mixup_alpha, mixup_alpha))
                    idx = torch.randperm(images.size(0), device=images.device)
                    mixed_x = lam_m * images + (1 - lam_m) * images[idx]
                    y1, y2 = labels, labels[idx]
                    soft_labels = lam_m * F.one_hot(y1, self.num_classes).float() + (
                        1 - lam_m
                    ) * F.one_hot(y2, self.num_classes).float()
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(mixed_x, max_exit=max_exit)
                    loss = criterion(outputs, soft_labels, max_exit=max_exit)
                    reliability_inputs = mixed_x
                    reliability_targets = soft_labels
                else:
                    optimizer.zero_grad()
                    outputs = model.forward_until_exit(images, max_exit=max_exit)
                    loss = criterion(outputs, labels, max_exit=max_exit)
                    reliability_inputs = images
                    reliability_targets = labels

                if mu > 0 and global_params is not None:
                    prox = 0.0
                    for name, param in model.named_parameters():
                        if param.requires_grad and name in global_params:
                            prox += ((param - global_params[name]) ** 2).sum()
                    loss = loss + (mu / 2.0) * prox

                if (
                    reliability_aware_ft
                    and reliability_lambda > 0.0
                    and fault_probability > 0.0
                    and reliability_rng.random() < fault_probability
                ):
                    fault = sample_fault_spec(
                        model,
                        max_exit=max_exit,
                        rng=reliability_rng,
                        trainable_only=True,
                    )
                    faulty_outputs, _ = functional_faulted_forward_until_exit(
                        model,
                        reliability_inputs,
                        max_exit=max_exit,
                        fault=fault,
                        straight_through=True,
                    )
                    faulty_logits = faulty_outputs[-1]
                    clean_logits = outputs[-1]
                    if torch.isfinite(faulty_logits).all():
                        fault_cls = classification_loss(faulty_logits, reliability_targets)
                        fault_consistency = consistency_kl(faulty_logits, clean_logits)
                        reliability_loss = fault_cls + fault_consistency
                        if torch.isfinite(reliability_loss):
                            loss = loss + float(reliability_lambda) * reliability_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
                optimizer.step()

                batch_loss.append(loss.item())
                _, predicted = outputs[-1].max(1)
                total += labels.size(0)
                if do_cutmix and use_cutmix and lam_m is not None and y1 is not None:
                    correct += (
                        lam_m * (predicted == y1).float() + (1.0 - lam_m) * (predicted == y2).float()
                    ).sum().item()
                elif use_mixup and lam_m is not None and y1 is not None:
                    correct += (
                        lam_m * (predicted == y1).float() + (1 - lam_m) * (predicted == y2).float()
                    ).sum().item()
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


    def get_dataloader(self, batch_size=128, shuffle=False):
        """Return a dataloader over this client's local dataset.

        This is used by the client-specific adaptive threshold evaluator.
        """
        return DataLoader(self.dataset, batch_size=batch_size, shuffle=shuffle)

    def evaluate(self, global_weights, batch_size=64, exit_override=None):
        model = self._make_model(0.0, 0.0)
        model.load_state_dict(global_weights)
        model.eval()
        md = model.depth
        max_exit = max(0, min((exit_override or self.assigned_exit) - 1, md - 1))
        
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
        model = self._make_model(0.0, 0.0)
        model.load_state_dict(global_weights)
        model.eval()
        md = model.depth
        if max_exit_idx is None:
            max_exit = md - 1
        else:
            max_exit = max(0, min(int(max_exit_idx), md - 1))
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

    def evaluate_reliability(
        self,
        global_weights,
        batch_size=128,
        fault_trials=20,
        failure_drop_pp=5.0,
        seed=42,
        max_batches=0,
    ):
        """Evaluate transient FP32 parameter-fault reliability at every exit."""
        model = self._make_model(0.0, 0.0)
        model.load_state_dict(global_weights)
        model.eval()
        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False)
        return evaluate_model_reliability(
            model,
            dataloader,
            self.device,
            fault_trials=fault_trials,
            failure_drop_pp=failure_drop_pp,
            seed=seed,
            max_batches=max_batches,
        )

    def compute_complexity_profile(self, global_weights, probe_exit=2, batch_size=64):
        label_dist = self.get_class_distribution(self.dataset.dataset)
        counts = np.array(list(label_dist.values()), dtype=np.float64)
        probs = counts / counts.sum() if counts.sum() > 0 else np.array([1.0])
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        max_entropy = np.log(self.num_classes)
        normalized_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0
        imbalance = float(1.0 - probs.min() / (probs.max() + 1e-12)) if len(probs) > 0 else 0.0

        model = self._make_model(0.0, 0.0)
        model.load_state_dict(global_weights)
        model.eval()
        md = model.depth

        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False)
        probe_exit = max(1, min(probe_exit, md))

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
