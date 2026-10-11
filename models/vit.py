import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import timm

EXIT_THRESHOLD = 0.6
DEPTH = 6


class ExitHead(nn.Module):
    def __init__(self, embed_dim, num_classes):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        cls = x[:, 0]
        gap = x[:, 1:].mean(dim=1)
        return self.head(self.norm((cls + gap) * 0.5))


class ViTWithExits(nn.Module):
    def __init__(
        self,
        num_classes=100,
        model_name="vit_small_patch16_224.augreg_in21k_ft_in1k",
        pretrained=True,
        drop_path_rate=0.0,
        depth=None,
        **kwargs,
    ):
        super().__init__()

        self.num_classes = num_classes

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )

        # Keep the transformer blocks registered in exactly one place.
        # Registering the same ModuleList both as backbone.blocks and self.blocks
        # makes torch.func.functional_call treat those parameters as tied aliases,
        # which can leave a faulted non-leaf tensor installed after a stateless call.
        if depth is not None:
            self.backbone.blocks = nn.ModuleList(list(self.backbone.blocks)[:depth])

        self.depth = len(self.backbone.blocks)
        embed_dim = self.backbone.embed_dim

        self.exit_heads = nn.ModuleList(
            [ExitHead(embed_dim, num_classes) for _ in range(self.depth)]
        )


    @property
    def blocks(self):
        """Convenience view without registering backbone.blocks a second time."""
        return self.backbone.blocks

    def forward(self, x, max_exit=None):
        # Optional max_exit keeps the original full-depth behavior while enabling
        # stateless faulted forwards via torch.func.functional_call.
        if max_exit is None:
            max_exit = self.depth - 1
        return self.forward_until_exit(x, max_exit=max_exit)

    def _forward_features_start(self, x):
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)
        return x

    def forward_until_exit(self, x, max_exit):
        max_exit = max(0, min(max_exit, self.depth - 1))

        x = self._forward_features_start(x)

        all_exits = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            all_exits.append(self.exit_heads[i](x))

            if i >= max_exit:
                break

        return all_exits

    def forward_adaptive(self, x, threshold=EXIT_THRESHOLD):
        """
        Fixed-threshold adaptive inference.

        This is the baseline:
        every sample uses the same confidence threshold.
        """
        x = self._forward_features_start(x)

        batch_size = x.shape[0]
        final_logits = torch.zeros(batch_size, self.num_classes, device=x.device)
        exit_indices = torch.full(
            (batch_size,),
            self.depth - 1,
            dtype=torch.long,
            device=x.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=x.device)

        last_logits = None

        for i, block in enumerate(self.blocks):
            x = block(x)
            logits = self.exit_heads[i](x)
            last_logits = logits

            probs = F.softmax(logits, dim=-1)
            max_conf, _ = probs.max(dim=-1)

            mask = (max_conf > threshold) & (~finished)

            if mask.any():
                final_logits[mask] = logits[mask]
                exit_indices[mask] = i
                finished[mask] = True

            if finished.all():
                break

        if not finished.all():
            final_logits[~finished] = last_logits[~finished]

        return final_logits, exit_indices

    def forward_adaptive_resource_aware(
        self,
        x,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        resource_weight=0.10,
    ):
        """
        Resource-aware difficulty-adaptive early exit.

        Novelty idea:
        - Estimate each input's difficulty using entropy and confidence.
        - Harder inputs receive a higher threshold and go deeper.
        - Easier inputs receive a lower threshold and exit earlier.
        - A resource-aware term encourages earlier exiting when possible.

        Dynamic threshold per sample and exit:

            difficulty = normalized_entropy * (1 - confidence)

            adaptive_threshold =
                base_threshold
                + difficulty_weight * difficulty
                - resource_weight * depth_ratio

        where depth_ratio = current_exit / total_exits.
        """
        x = self._forward_features_start(x)

        batch_size = x.shape[0]
        final_logits = torch.zeros(batch_size, self.num_classes, device=x.device)
        exit_indices = torch.full(
            (batch_size,),
            self.depth - 1,
            dtype=torch.long,
            device=x.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=x.device)

        last_logits = None

        log_num_classes = torch.log(
            torch.tensor(float(self.num_classes), device=x.device)
        )

        for i, block in enumerate(self.blocks):
            x = block(x)
            logits = self.exit_heads[i](x)
            last_logits = logits

            probs = F.softmax(logits, dim=-1)
            max_conf, _ = probs.max(dim=-1)

            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
            normalized_entropy = entropy / log_num_classes

            difficulty = normalized_entropy * (1.0 - max_conf)

            depth_ratio = float(i + 1) / float(self.depth)

            adaptive_threshold = (
                base_threshold
                + difficulty_weight * difficulty
                - resource_weight * depth_ratio
            )

            adaptive_threshold = torch.clamp(
                adaptive_threshold,
                min=min_threshold,
                max=max_threshold,
            )

            mask = (max_conf > adaptive_threshold) & (~finished)

            if mask.any():
                final_logits[mask] = logits[mask]
                exit_indices[mask] = i
                finished[mask] = True

            if finished.all():
                break

        if not finished.all():
            final_logits[~finished] = last_logits[~finished]

        return final_logits, exit_indices

    def forward_adaptive_client_specific(
        self,
        x,
        client_threshold,
    ):
        """
        Client-specific adaptive inference.

        Each client has its own threshold. This method is useful when the server
        or evaluation loop provides a threshold based on client-level difficulty.
        """
        return self.forward_adaptive(x, threshold=client_threshold)

    def forward_adaptive_robustness_aware(
        self,
        x,
        base_threshold=0.6,
        min_threshold=0.45,
        max_threshold=0.95,
        difficulty_weight=0.25,
        robustness_weight=0.20,
        resource_weight=0.10,
    ):
        """
        Robustness-aware adaptive early exit.

        This method extends the previous resource-aware adaptive thresholding by
        adding a robustness-risk term. The risk is estimated from uncertainty
        signals that are also strongly affected by adversarial perturbations:

        - high predictive entropy
        - low maximum confidence
        - low margin between the top-1 and top-2 class probabilities

        Intuition:
        - Easy and stable samples exit early.
        - Uncertain or potentially adversarially fragile samples require a
          higher threshold and are pushed toward deeper exits.

        threshold =
            base_threshold
            + difficulty_weight * difficulty
            + robustness_weight * robustness_risk
            - resource_weight * depth_ratio
        """
        x = self._forward_features_start(x)

        batch_size = x.shape[0]
        final_logits = torch.zeros(batch_size, self.num_classes, device=x.device)
        exit_indices = torch.full(
            (batch_size,),
            self.depth - 1,
            dtype=torch.long,
            device=x.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=x.device)

        last_logits = None

        log_num_classes = torch.log(
            torch.tensor(float(self.num_classes), device=x.device)
        )

        for i, block in enumerate(self.blocks):
            x = block(x)
            logits = self.exit_heads[i](x)
            last_logits = logits

            probs = F.softmax(logits, dim=-1)
            max_conf, _ = probs.max(dim=-1)

            top2_probs, _ = torch.topk(probs, k=2, dim=-1)
            margin = top2_probs[:, 0] - top2_probs[:, 1]

            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
            normalized_entropy = entropy / log_num_classes

            difficulty = normalized_entropy * (1.0 - max_conf)

            robustness_risk = (
                0.4 * normalized_entropy
                + 0.4 * (1.0 - max_conf)
                + 0.2 * (1.0 - margin)
            )

            depth_ratio = float(i + 1) / float(self.depth)

            adaptive_threshold = (
                base_threshold
                + difficulty_weight * difficulty
                + robustness_weight * robustness_risk
                - resource_weight * depth_ratio
            )

            adaptive_threshold = torch.clamp(
                adaptive_threshold,
                min=min_threshold,
                max=max_threshold,
            )

            mask = (max_conf > adaptive_threshold) & (~finished)

            if mask.any():
                final_logits[mask] = logits[mask]
                exit_indices[mask] = i
                finished[mask] = True

            if finished.all():
                break

        if not finished.all():
            final_logits[~finished] = last_logits[~finished]

        return final_logits, exit_indices

    def covered_parameter_names(self, max_exit):
        max_exit = max(0, min(max_exit, self.depth - 1))
        covered = set()

        for key in self.state_dict().keys():
            if key.startswith("backbone.blocks."):
                block_idx = int(key.split(".")[2])
                if block_idx <= max_exit:
                    covered.add(key)

            elif key.startswith("blocks."):
                block_idx = int(key.split(".")[1])
                if block_idx <= max_exit:
                    covered.add(key)

            elif key.startswith("exit_heads."):
                exit_idx = int(key.split(".")[1])
                if exit_idx <= max_exit:
                    covered.add(key)

            else:
                covered.add(key)

        return covered

    def active_state_dict(self, max_exit):
        covered = self.covered_parameter_names(max_exit)
        return OrderedDict(
            (key, value.detach().cpu().clone())
            for key, value in self.state_dict().items()
            if key in covered
        )

    def trainable_parameters(self, max_exit):
        covered = self.covered_parameter_names(max_exit)

        for name, param in self.named_parameters():
            param.requires_grad = name in covered
            if param.requires_grad:
                yield param


class EarlyExitLoss(nn.Module):
    def __init__(self, depth=DEPTH, distill_weight=0.0, distill_temp=3.0):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.distill_weight = distill_weight
        self.distill_temp = distill_temp
        self.depth = depth

    def forward(self, all_exits, labels, max_exit=None):
        total = 0.0
        soft_labels = labels.dim() == 2

        active_exits = all_exits if max_exit is None else all_exits[: max_exit + 1]
        active_depth = len(active_exits)

        weights = [(i + 1) for i in range(active_depth)]
        if active_depth:
            weights[-1] *= 2

        normalizer = float(sum(weights)) if weights else 1.0

        for i, logits in enumerate(active_exits):
            if soft_labels:
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(labels * log_p).sum(dim=-1).mean()
            else:
                loss = self.criterion(logits, labels)

            total = total + (weights[i] / normalizer) * loss

        if self.distill_weight > 0 and active_depth > 1:
            teacher_logits = active_exits[-1].detach()
            teacher_probs = F.softmax(teacher_logits / self.distill_temp, dim=-1)

            distill_loss = 0.0
            for i in range(active_depth - 1):
                student_log_p = F.log_softmax(
                    active_exits[i] / self.distill_temp,
                    dim=-1,
                )
                kl = F.kl_div(
                    student_log_p,
                    teacher_probs,
                    reduction="batchmean",
                )
                distill_loss = distill_loss + kl

            distill_loss = distill_loss / (active_depth - 1)
            distill_loss = distill_loss * (self.distill_temp ** 2)
            total = total + self.distill_weight * distill_loss

        return total


def get_vit_cifar(
    num_classes=10,
    drop_path_rate=0.0,
    attn_drop_rate=0.0,
    embed_dim=256,
    depth=None,
    num_heads=4,
    mlp_dropout=0.0,
    mlp_ratio=4.0,
    patch_size=4,
):
    return ViTWithExits(
        num_classes=num_classes,
        model_name="vit_small_patch16_224.augreg_in21k_ft_in1k",
        pretrained=True,
        drop_path_rate=drop_path_rate,
        depth=depth,
    )



    
