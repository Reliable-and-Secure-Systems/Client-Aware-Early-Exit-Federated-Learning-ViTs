import torch
import torch.nn.functional as F
import copy
import time
from models.vit import get_vit_cifar, EXIT_THRESHOLD
from src.reliability import evaluate_model_reliability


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
                final_weights[key] = (
                    current_weights[key].float() + self.momentum_buffer[key]
                ).to(dtype=current_weights[key].dtype)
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
                'accuracy': 100.0 * metrics['correct'] / total,
            }
            for exit_idx, metrics in enumerate(totals)
        }

    def _summarize_exit_result(self, total_loss, correct, total, exit_counts, num_batches):
        d = self.global_model.depth
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        accuracy = 100.0 * correct / total if total > 0 else 0.0

        avg_exit = sum(i * c for i, c in enumerate(exit_counts)) / total if total > 0 else (d - 1)
        avg_depth = avg_exit + 1
        compute_saved = (1 - avg_depth / d) * 100

        exit_percentages = [
            100.0 * c / total if total > 0 else 0.0
            for c in exit_counts
        ]

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "avg_depth": avg_depth,
            "compute_saved": compute_saved,
            "exit_counts": exit_counts,
            "exit_percentages": exit_percentages,
        }


    def _attach_timing(self, result, start_time, total):
        elapsed = time.perf_counter() - start_time
        result["inference_time_sec"] = elapsed
        result["inference_time_ms_per_sample"] = (
            1000.0 * elapsed / total if total > 0 else 0.0
        )
        return result

    def _print_exit_result(self, title, result):
        d = self.global_model.depth
        print(f"\n  [{title}]")
        print(
            f"    Accuracy: {result['accuracy']:.2f}%  |  "
            f"Avg Exit Layer: {result['avg_depth']:.2f}/{d}  |  "
            f"Compute Saved: {result['compute_saved']:.1f}%"
        )
        if "inference_time_ms_per_sample" in result:
            print(
                f"    Inference Time: {result['inference_time_ms_per_sample']:.4f} ms/sample  |  "
                f"Total: {result.get('inference_time_sec', 0.0):.3f} sec"
            )
        print("    Exit Distribution:")
        for i, count in enumerate(result["exit_counts"]):
            pct = result["exit_percentages"][i]
            bar = '█' * int(pct / 3) + '░' * (33 - int(pct / 3))
            print(f"      Exit {i+1}: {bar} {count:5d} ({pct:.1f}%)")


    def evaluate_full_depth_baseline(self, testloader):
        """
        Full-depth baseline inference.

        This is the original network without early-exit decision making:
        every sample is forced through the deepest exit. Use this row as
        "Baseline ViT / No Early Exit" in the supervisor's comparison table.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        total_loss = 0.0
        correct = 0
        total = 0

        d = self.global_model.depth
        exit_counts = [0] * d

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.global_model.forward_until_exit(
                    images,
                    max_exit=d - 1,
                )
                final_logits = outputs[-1]

                loss = criterion(final_logits, labels)
                total_loss += loss.item()

                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                # Full-depth baseline always exits at the deepest layer.
                exit_counts[d - 1] += labels.size(0)

        result = self._summarize_exit_result(
            total_loss=total_loss,
            correct=correct,
            total=total,
            exit_counts=exit_counts,
            num_batches=len(testloader),
        )
        self._attach_timing(result, start_time, total)

        self._print_exit_result(
            title="Full-Depth Baseline ViT | No Early Exit",
            result=result,
        )

        return result


    def evaluate_adaptive(self, testloader, threshold=EXIT_THRESHOLD):
        """
        Baseline fixed-threshold adaptive inference.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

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

                final_logits, exit_indices = self.global_model.forward_adaptive(
                    images,
                    threshold=threshold,
                )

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

        result = self._summarize_exit_result(
            total_loss=total_loss,
            correct=correct,
            total=total,
            exit_counts=exit_counts,
            num_batches=len(testloader),
        )
        self._attach_timing(result, start_time, total)

        per_class_acc = {}
        for i in range(self.num_classes):
            if class_total[i] > 0:
                per_class_acc[str(i)] = 100.0 * class_correct[i] / class_total[i]
            else:
                per_class_acc[str(i)] = 0.0

        self._print_exit_result(
            title=f"Fixed Threshold Early Exit | threshold={threshold}",
            result=result,
        )

        self.last_evaluation_result = result

        return (
            result["loss"],
            result["accuracy"],
            per_class_acc,
            result["exit_counts"],
        )

    def evaluate_resource_aware_adaptive(
        self,
        testloader,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        resource_weight=0.10,
    ):
        """
        Global resource-aware difficulty-adaptive threshold.

        This is the proposed globally adaptive strategy:
        threshold changes per input according to entropy/confidence difficulty
        and resource pressure.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        total_loss = 0.0
        correct = 0
        total = 0

        d = self.global_model.depth
        exit_counts = [0] * d

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)

                final_logits, exit_indices = self.global_model.forward_adaptive_resource_aware(
                    images,
                    base_threshold=base_threshold,
                    min_threshold=min_threshold,
                    max_threshold=max_threshold,
                    difficulty_weight=difficulty_weight,
                    resource_weight=resource_weight,
                )

                loss = criterion(final_logits, labels)
                total_loss += loss.item()

                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                for e in exit_indices:
                    exit_counts[e.item()] += 1

        result = self._summarize_exit_result(
            total_loss=total_loss,
            correct=correct,
            total=total,
            exit_counts=exit_counts,
            num_batches=len(testloader),
        )
        self._attach_timing(result, start_time, total)

        self._print_exit_result(
            title=(
                "Resource-Aware Global Adaptive Early Exit "
                f"| base={base_threshold}, diff_w={difficulty_weight}, res_w={resource_weight}"
            ),
            result=result,
        )

        return result

    def evaluate_client_specific_adaptive(
        self,
        clients,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
    ):
        """
        Client-specific adaptive threshold evaluation.

        Each client receives a threshold based on its complexity_score:

            threshold_client = base_threshold + difficulty_weight * complexity_score

        Higher-complexity clients get higher thresholds, forcing deeper exits
        to protect accuracy. Easier clients get lower thresholds and save compute.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        d = self.global_model.depth

        all_client_results = {}
        total_correct = 0
        total_samples = 0
        weighted_loss_sum = 0.0
        global_exit_counts = [0] * d

        with torch.no_grad():
            for client in clients:
                client_threshold = base_threshold + difficulty_weight * float(client.complexity_score)
                client_threshold = max(min_threshold, min(max_threshold, client_threshold))

                loader = client.get_dataloader(batch_size=128, shuffle=False)

                client_loss = 0.0
                client_correct = 0
                client_total = 0
                client_exit_counts = [0] * d

                for images, labels in loader:
                    images, labels = images.to(self.device), labels.to(self.device)

                    final_logits, exit_indices = self.global_model.forward_adaptive_client_specific(
                        images,
                        client_threshold=client_threshold,
                    )

                    loss = criterion(final_logits, labels)
                    client_loss += loss.item()

                    _, predicted = final_logits.max(1)
                    client_total += labels.size(0)
                    client_correct += predicted.eq(labels).sum().item()

                    for e in exit_indices:
                        idx = e.item()
                        client_exit_counts[idx] += 1
                        global_exit_counts[idx] += 1

                client_accuracy = 100.0 * client_correct / client_total if client_total > 0 else 0.0
                avg_client_loss = client_loss / len(loader) if len(loader) > 0 else 0.0

                client_avg_exit = (
                    sum(i * c for i, c in enumerate(client_exit_counts)) / client_total
                    if client_total > 0
                    else (d - 1)
                )
                client_avg_depth = client_avg_exit + 1
                client_compute_saved = (1 - client_avg_depth / d) * 100

                exit_percentages = [
                    100.0 * c / client_total if client_total > 0 else 0.0
                    for c in client_exit_counts
                ]

                all_client_results[client.client_id] = {
                    "threshold": client_threshold,
                    "loss": avg_client_loss,
                    "accuracy": client_accuracy,
                    "avg_depth": client_avg_depth,
                    "compute_saved": client_compute_saved,
                    "exit_counts": client_exit_counts,
                    "exit_percentages": exit_percentages,
                    "complexity_score": float(client.complexity_score),
                    "num_samples": int(client_total),
                }

                total_correct += client_correct
                total_samples += client_total
                weighted_loss_sum += avg_client_loss * client_total

        global_accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0
        global_loss = weighted_loss_sum / total_samples if total_samples > 0 else 0.0

        avg_exit = (
            sum(i * c for i, c in enumerate(global_exit_counts)) / total_samples
            if total_samples > 0
            else (d - 1)
        )
        avg_depth = avg_exit + 1
        compute_saved = (1 - avg_depth / d) * 100

        global_exit_percentages = [
            100.0 * c / total_samples if total_samples > 0 else 0.0
            for c in global_exit_counts
        ]

        result = {
            "loss": global_loss,
            "accuracy": global_accuracy,
            "avg_depth": avg_depth,
            "compute_saved": compute_saved,
            "exit_counts": global_exit_counts,
            "exit_percentages": global_exit_percentages,
            "client_results": all_client_results,
        }
        self._attach_timing(result, start_time, total_samples)

        self._print_exit_result(
            title=(
                "Client-Specific Adaptive Early Exit "
                f"| base={base_threshold}, diff_w={difficulty_weight}"
            ),
            result=result,
        )

        print("    Client-specific thresholds:")
        for cid, metrics in sorted(all_client_results.items()):
            print(
                f"      Client {cid}: threshold={metrics['threshold']:.3f}, "
                f"acc={metrics['accuracy']:.2f}%, "
                f"avg_depth={metrics['avg_depth']:.2f}/6, "
                f"saved={metrics['compute_saved']:.1f}%"
            )

        return result

    def evaluate_robustness_aware_adaptive(
        self,
        testloader,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        robustness_weight=0.20,
        resource_weight=0.10,
    ):
        """
        Robustness-aware adaptive threshold evaluation.

        This method evaluates the proposed robustness-aware thresholding rule on
        clean data. It uses uncertainty-based robustness risk to push fragile
        samples toward deeper exits.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        total_loss = 0.0
        correct = 0
        total = 0

        d = self.global_model.depth
        exit_counts = [0] * d

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)

                final_logits, exit_indices = self.global_model.forward_adaptive_robustness_aware(
                    images,
                    base_threshold=base_threshold,
                    min_threshold=min_threshold,
                    max_threshold=max_threshold,
                    difficulty_weight=difficulty_weight,
                    robustness_weight=robustness_weight,
                    resource_weight=resource_weight,
                )

                loss = criterion(final_logits, labels)
                total_loss += loss.item()

                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                for e in exit_indices:
                    exit_counts[e.item()] += 1

        result = self._summarize_exit_result(
            total_loss=total_loss,
            correct=correct,
            total=total,
            exit_counts=exit_counts,
            num_batches=len(testloader),
        )
        self._attach_timing(result, start_time, total)

        self._print_exit_result(
            title=(
                "Robustness-Aware Adaptive Early Exit "
                f"| base={base_threshold}, diff_w={difficulty_weight}, "
                f"rob_w={robustness_weight}, res_w={resource_weight}"
            ),
            result=result,
        )

        return result

    def _generate_fgsm_images(self, images, labels, epsilon):
        """
        Generate FGSM adversarial images against the full-depth classifier.
        The attack is used only during evaluation, not training.
        """
        self.global_model.eval()

        images = images.detach().clone().to(self.device)
        labels = labels.to(self.device)
        images.requires_grad = True

        outputs = self.global_model.forward_until_exit(
            images,
            max_exit=self.global_model.depth - 1,
        )
        logits = outputs[-1]

        loss = F.cross_entropy(logits, labels)
        self.global_model.zero_grad(set_to_none=True)
        loss.backward()

        adv_images = images + epsilon * images.grad.sign()
        adv_images = torch.clamp(adv_images, 0.0, 1.0)

        return adv_images.detach()

    def evaluate_adaptive_on_fgsm(
        self,
        testloader,
        epsilon=0.03,
        method="fixed",
        threshold=0.6,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        robustness_weight=0.20,
        resource_weight=0.10,
    ):
        """
        Evaluate an early-exit method under FGSM attack.

        Supported methods:
        - fixed
        - global
        - robustness

        The client-specific FGSM evaluation is intentionally not included here
        because it requires evaluating each client's local dataloader separately.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        total_loss = 0.0
        correct = 0
        total = 0

        d = self.global_model.depth
        exit_counts = [0] * d

        for images, labels in testloader:
            images, labels = images.to(self.device), labels.to(self.device)
            adv_images = self._generate_fgsm_images(images, labels, epsilon)

            with torch.no_grad():
                if method == "fixed":
                    final_logits, exit_indices = self.global_model.forward_adaptive(
                        adv_images,
                        threshold=threshold,
                    )
                    title = f"FGSM Fixed Threshold | eps={epsilon}, threshold={threshold}"

                elif method == "global":
                    final_logits, exit_indices = self.global_model.forward_adaptive_resource_aware(
                        adv_images,
                        base_threshold=base_threshold,
                        min_threshold=min_threshold,
                        max_threshold=max_threshold,
                        difficulty_weight=difficulty_weight,
                        resource_weight=resource_weight,
                    )
                    title = (
                        f"FGSM Resource-Aware Global Adaptive | eps={epsilon}, "
                        f"base={base_threshold}"
                    )

                elif method == "robustness":
                    final_logits, exit_indices = self.global_model.forward_adaptive_robustness_aware(
                        adv_images,
                        base_threshold=base_threshold,
                        min_threshold=min_threshold,
                        max_threshold=max_threshold,
                        difficulty_weight=difficulty_weight,
                        robustness_weight=robustness_weight,
                        resource_weight=resource_weight,
                    )
                    title = (
                        f"FGSM Robustness-Aware Adaptive | eps={epsilon}, "
                        f"base={base_threshold}, rob_w={robustness_weight}"
                    )

                else:
                    raise ValueError(
                        "method must be one of: 'fixed', 'global', 'robustness'"
                    )

                loss = criterion(final_logits, labels)
                total_loss += loss.item()

                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                for e in exit_indices:
                    exit_counts[e.item()] += 1

        result = self._summarize_exit_result(
            total_loss=total_loss,
            correct=correct,
            total=total,
            exit_counts=exit_counts,
            num_batches=len(testloader),
        )
        self._attach_timing(result, start_time, total)

        self._print_exit_result(title=title, result=result)

        return result

    def evaluate_client_specific_on_fgsm(
        self,
        clients,
        epsilon=0.03,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        robustness_weight=0.0,
    ):
        """
        Evaluate client-specific thresholds under FGSM attack.

        If robustness_weight > 0, the client threshold is increased according
        to client complexity. This gives a simple robustness-aware client-level
        threshold rule:

            threshold_client =
                base_threshold
                + difficulty_weight * complexity
                + robustness_weight * complexity
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        d = self.global_model.depth
        all_client_results = {}

        total_correct = 0
        total_samples = 0
        weighted_loss_sum = 0.0
        global_exit_counts = [0] * d

        for client in clients:
            complexity = float(client.complexity_score)
            client_threshold = (
                base_threshold
                + difficulty_weight * complexity
                + robustness_weight * complexity
            )
            client_threshold = max(min_threshold, min(max_threshold, client_threshold))

            loader = client.get_dataloader(batch_size=128, shuffle=False)

            client_loss = 0.0
            client_correct = 0
            client_total = 0
            client_exit_counts = [0] * d

            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                adv_images = self._generate_fgsm_images(images, labels, epsilon)

                with torch.no_grad():
                    final_logits, exit_indices = self.global_model.forward_adaptive_client_specific(
                        adv_images,
                        client_threshold=client_threshold,
                    )

                    loss = criterion(final_logits, labels)
                    client_loss += loss.item()

                    _, predicted = final_logits.max(1)
                    client_total += labels.size(0)
                    client_correct += predicted.eq(labels).sum().item()

                    for e in exit_indices:
                        idx = e.item()
                        client_exit_counts[idx] += 1
                        global_exit_counts[idx] += 1

            client_accuracy = (
                100.0 * client_correct / client_total if client_total > 0 else 0.0
            )
            avg_client_loss = client_loss / len(loader) if len(loader) > 0 else 0.0

            client_avg_exit = (
                sum(i * c for i, c in enumerate(client_exit_counts)) / client_total
                if client_total > 0
                else (d - 1)
            )
            client_avg_depth = client_avg_exit + 1
            client_compute_saved = (1 - client_avg_depth / d) * 100

            exit_percentages = [
                100.0 * c / client_total if client_total > 0 else 0.0
                for c in client_exit_counts
            ]

            all_client_results[client.client_id] = {
                "threshold": client_threshold,
                "loss": avg_client_loss,
                "accuracy": client_accuracy,
                "avg_depth": client_avg_depth,
                "compute_saved": client_compute_saved,
                "exit_counts": client_exit_counts,
                "exit_percentages": exit_percentages,
                "complexity_score": complexity,
                "num_samples": int(client_total),
            }

            total_correct += client_correct
            total_samples += client_total
            weighted_loss_sum += avg_client_loss * client_total

        global_accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0
        global_loss = weighted_loss_sum / total_samples if total_samples > 0 else 0.0

        avg_exit = (
            sum(i * c for i, c in enumerate(global_exit_counts)) / total_samples
            if total_samples > 0
            else (d - 1)
        )
        avg_depth = avg_exit + 1
        compute_saved = (1 - avg_depth / d) * 100

        global_exit_percentages = [
            100.0 * c / total_samples if total_samples > 0 else 0.0
            for c in global_exit_counts
        ]

        result = {
            "loss": global_loss,
            "accuracy": global_accuracy,
            "avg_depth": avg_depth,
            "compute_saved": compute_saved,
            "exit_counts": global_exit_counts,
            "exit_percentages": global_exit_percentages,
            "client_results": all_client_results,
        }
        self._attach_timing(result, start_time, total_samples)

        self._print_exit_result(
            title=(
                f"FGSM Client-Specific Adaptive | eps={epsilon}, "
                f"base={base_threshold}, rob_w={robustness_weight}"
            ),
            result=result,
        )

        print("    Client-specific FGSM thresholds:")
        for cid, metrics in sorted(all_client_results.items()):
            print(
                f"      Client {cid}: threshold={metrics['threshold']:.3f}, "
                f"acc={metrics['accuracy']:.2f}%, "
                f"avg_depth={metrics['avg_depth']:.2f}/6, "
                f"saved={metrics['compute_saved']:.1f}%"
            )

        return result


    def _generate_pgd_images(
        self,
        images,
        labels,
        epsilon=0.001,
        alpha=0.0002,
        steps=10,
        random_start=False,
    ):
        """
        Generate PGD adversarial images against the full-depth classifier.

        PGD is an iterative projected attack:
            x_0 = x + Uniform(-epsilon, epsilon)  optional
            x_{t+1} = Proj_{B_epsilon(x)}(x_t + alpha * sign(grad_x loss))

        The attack is used only during evaluation, not training.
        """
        self.global_model.eval()

        original_images = images.detach().clone().to(self.device)
        labels = labels.to(self.device)

        if random_start:
            adv_images = original_images + torch.empty_like(original_images).uniform_(
                -epsilon,
                epsilon,
            )
            adv_images = torch.clamp(adv_images, 0.0, 1.0)
        else:
            adv_images = original_images.clone()

        for _ in range(int(steps)):
            adv_images = adv_images.detach().clone()
            adv_images.requires_grad = True

            outputs = self.global_model.forward_until_exit(
                adv_images,
                max_exit=self.global_model.depth - 1,
            )
            logits = outputs[-1]
            loss = F.cross_entropy(logits, labels)

            self.global_model.zero_grad(set_to_none=True)
            loss.backward()

            with torch.no_grad():
                adv_images = adv_images + alpha * adv_images.grad.sign()
                perturbation = torch.clamp(
                    adv_images - original_images,
                    min=-epsilon,
                    max=epsilon,
                )
                adv_images = torch.clamp(original_images + perturbation, 0.0, 1.0)

        return adv_images.detach()

    def evaluate_adaptive_on_pgd(
        self,
        testloader,
        epsilon=0.001,
        alpha=0.0002,
        steps=10,
        random_start=False,
        method="fixed",
        threshold=0.6,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        robustness_weight=0.20,
        resource_weight=0.10,
    ):
        """
        Evaluate an early-exit method under PGD attack.

        Supported methods:
        - fixed
        - global
        - robustness
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        total_loss = 0.0
        correct = 0
        total = 0

        d = self.global_model.depth
        exit_counts = [0] * d

        for images, labels in testloader:
            images, labels = images.to(self.device), labels.to(self.device)
            adv_images = self._generate_pgd_images(
                images,
                labels,
                epsilon=epsilon,
                alpha=alpha,
                steps=steps,
                random_start=random_start,
            )

            with torch.no_grad():
                if method == "fixed":
                    final_logits, exit_indices = self.global_model.forward_adaptive(
                        adv_images,
                        threshold=threshold,
                    )
                    title = (
                        f"PGD Fixed Threshold | eps={epsilon}, alpha={alpha}, "
                        f"steps={steps}, threshold={threshold}"
                    )

                elif method == "global":
                    final_logits, exit_indices = self.global_model.forward_adaptive_resource_aware(
                        adv_images,
                        base_threshold=base_threshold,
                        min_threshold=min_threshold,
                        max_threshold=max_threshold,
                        difficulty_weight=difficulty_weight,
                        resource_weight=resource_weight,
                    )
                    title = (
                        f"PGD Resource-Aware Global Adaptive | eps={epsilon}, "
                        f"alpha={alpha}, steps={steps}, base={base_threshold}"
                    )

                elif method == "robustness":
                    final_logits, exit_indices = self.global_model.forward_adaptive_robustness_aware(
                        adv_images,
                        base_threshold=base_threshold,
                        min_threshold=min_threshold,
                        max_threshold=max_threshold,
                        difficulty_weight=difficulty_weight,
                        robustness_weight=robustness_weight,
                        resource_weight=resource_weight,
                    )
                    title = (
                        f"PGD Robustness-Aware Adaptive | eps={epsilon}, "
                        f"alpha={alpha}, steps={steps}, base={base_threshold}, "
                        f"rob_w={robustness_weight}"
                    )

                else:
                    raise ValueError("method must be one of: 'fixed', 'global', 'robustness'")

                loss = criterion(final_logits, labels)
                total_loss += loss.item()

                _, predicted = final_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                for e in exit_indices:
                    exit_counts[e.item()] += 1

        result = self._summarize_exit_result(
            total_loss=total_loss,
            correct=correct,
            total=total,
            exit_counts=exit_counts,
            num_batches=len(testloader),
        )

        self._print_exit_result(title=title, result=result)
        return result

    def evaluate_client_specific_on_pgd(
        self,
        clients,
        epsilon=0.001,
        alpha=0.0002,
        steps=10,
        random_start=False,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        robustness_weight=0.0,
    ):
        """
        Evaluate client-specific thresholds under PGD attack.

        The client threshold is:
            T_i = clip(T_base + lambda_d * complexity_i + lambda_r * complexity_i)

        This keeps the client-specific behavior aligned with the robustness-aware
        thresholding idea: more complex clients receive stricter exit thresholds.
        """
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        start_time = time.perf_counter()

        d = self.global_model.depth
        all_client_results = {}

        total_correct = 0
        total_samples = 0
        weighted_loss_sum = 0.0
        global_exit_counts = [0] * d

        for client in clients:
            complexity = float(client.complexity_score)
            client_threshold = (
                base_threshold
                + difficulty_weight * complexity
                + robustness_weight * complexity
            )
            client_threshold = max(min_threshold, min(max_threshold, client_threshold))

            loader = client.get_dataloader(batch_size=128, shuffle=False)

            client_loss = 0.0
            client_correct = 0
            client_total = 0
            client_exit_counts = [0] * d

            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                adv_images = self._generate_pgd_images(
                    images,
                    labels,
                    epsilon=epsilon,
                    alpha=alpha,
                    steps=steps,
                    random_start=random_start,
                )

                with torch.no_grad():
                    final_logits, exit_indices = self.global_model.forward_adaptive_client_specific(
                        adv_images,
                        client_threshold=client_threshold,
                    )

                    loss = criterion(final_logits, labels)
                    client_loss += loss.item()

                    _, predicted = final_logits.max(1)
                    client_total += labels.size(0)
                    client_correct += predicted.eq(labels).sum().item()

                    for e in exit_indices:
                        idx = e.item()
                        client_exit_counts[idx] += 1
                        global_exit_counts[idx] += 1

            client_accuracy = (
                100.0 * client_correct / client_total if client_total > 0 else 0.0
            )
            avg_client_loss = client_loss / len(loader) if len(loader) > 0 else 0.0

            client_avg_exit = (
                sum(i * c for i, c in enumerate(client_exit_counts)) / client_total
                if client_total > 0
                else (d - 1)
            )
            client_avg_depth = client_avg_exit + 1
            client_compute_saved = (1 - client_avg_depth / d) * 100

            exit_percentages = [
                100.0 * c / client_total if client_total > 0 else 0.0
                for c in client_exit_counts
            ]

            all_client_results[client.client_id] = {
                "threshold": client_threshold,
                "loss": avg_client_loss,
                "accuracy": client_accuracy,
                "avg_depth": client_avg_depth,
                "compute_saved": client_compute_saved,
                "exit_counts": client_exit_counts,
                "exit_percentages": exit_percentages,
                "complexity_score": complexity,
                "num_samples": int(client_total),
            }

            total_correct += client_correct
            total_samples += client_total
            weighted_loss_sum += avg_client_loss * client_total

        global_accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0
        global_loss = weighted_loss_sum / total_samples if total_samples > 0 else 0.0

        avg_exit = (
            sum(i * c for i, c in enumerate(global_exit_counts)) / total_samples
            if total_samples > 0
            else (d - 1)
        )
        avg_depth = avg_exit + 1
        compute_saved = (1 - avg_depth / d) * 100

        global_exit_percentages = [
            100.0 * c / total_samples if total_samples > 0 else 0.0
            for c in global_exit_counts
        ]

        result = {
            "loss": global_loss,
            "accuracy": global_accuracy,
            "avg_depth": avg_depth,
            "compute_saved": compute_saved,
            "exit_counts": global_exit_counts,
            "exit_percentages": global_exit_percentages,
            "client_results": all_client_results,
        }
        self._attach_timing(result, start_time, total_samples)

        self._print_exit_result(
            title=(
                f"PGD Client-Specific Adaptive | eps={epsilon}, alpha={alpha}, "
                f"steps={steps}, base={base_threshold}, rob_w={robustness_weight}"
            ),
            result=result,
        )

        print("    Client-specific PGD thresholds:")
        for cid, metrics in sorted(all_client_results.items()):
            print(
                f"      Client {cid}: threshold={metrics['threshold']:.3f}, "
                f"acc={metrics['accuracy']:.2f}%, "
                f"avg_depth={metrics['avg_depth']:.2f}/6, "
                f"saved={metrics['compute_saved']:.1f}%"
            )

        return result


    def evaluate_reliability(
        self,
        testloader,
        fault_trials=20,
        failure_drop_pp=5.0,
        seed=42,
        max_batches=0,
    ):
        """Evaluate transient FP32 parameter-fault reliability at every global exit."""
        return evaluate_model_reliability(
            self.global_model,
            testloader,
            self.device,
            fault_trials=fault_trials,
            failure_drop_pp=failure_drop_pp,
            seed=seed,
            max_batches=max_batches,
        )


    def evaluate_on_clients(self, clients):
        global_weights = self.get_weights()
        client_metrics = {}

        for client in clients:
            loss, acc = client.evaluate(global_weights)
            client_metrics[client.client_id] = {
                'loss': loss,
                'accuracy': acc,
                'num_samples': client.num_samples,
                'assigned_exit': client.assigned_exit,
            }

        return client_metrics

    def save_round_stats(self, round_idx, global_acc, global_loss, client_metrics, per_class_acc):
        self.round_history.append({
            'round': round_idx,
            'global_accuracy': global_acc,
            'global_loss': global_loss,
            'client_metrics': client_metrics,
            'per_class_accuracy': per_class_acc,
        })



        
