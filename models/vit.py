import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

# ==================== DEFAULT CONFIG (DeiT-style: no MLP dropout in default recipe) ====================
EMBED_DIM = 256
NUM_HEADS = 4
MLP_RATIO = 4.0
DROPOUT = 0.0  # MLP dropout; DeiT default removes dropout from training recipe (use drop_path + AugReg)
PATCH_SIZE = 4
DEPTH = 6  # default depth; must match --depth when overriding architecture
EXIT_THRESHOLD = 0.6


def drop_path(x, drop_prob: float, training: bool):
    """Stochastic depth: zero out residual branch with prob drop_prob."""
    if drop_prob == 0 or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep).div(keep)
    return x * mask


class PatchEmbedding(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, patch_size=PATCH_SIZE, in_channels=3):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (32 // patch_size) ** 2

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, attn_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.head_dim = embed_dim // num_heads
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class MLP(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, mlp_ratio=MLP_RATIO, dropout=DROPOUT):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.fc2 = nn.Linear(hidden, embed_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        mlp_ratio=MLP_RATIO,
        mlp_dropout=DROPOUT,
        drop_path=0.0,
        attn_drop=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, num_heads, attn_drop=attn_drop)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, mlp_dropout)
        self.drop_path = drop_path

    def forward(self, x):
        x = x + drop_path(self.attn(self.norm1(x)), self.drop_path, self.training)
        x = x + drop_path(self.mlp(self.norm2(x)), self.drop_path, self.training)
        return x


class ExitHead(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, num_classes=10):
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
        embed_dim=EMBED_DIM,
        patch_size=PATCH_SIZE,
        depth=DEPTH,
        num_heads=NUM_HEADS,
        num_classes=10,
        drop_path_rate=0.0,
        attn_drop_rate=0.0,
        mlp_dropout=DROPOUT,
        mlp_ratio=MLP_RATIO,
    ):
        super().__init__()
        self.depth = depth
        self.num_classes = num_classes
        self.patch_embed = PatchEmbedding(embed_dim, patch_size, in_channels=3)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        dpr = [drop_path_rate * (i / max(depth - 1, 1)) for i in range(depth)]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    mlp_dropout=mlp_dropout,
                    drop_path=dpr[i],
                    attn_drop=attn_drop_rate,
                )
                for i in range(depth)
            ]
        )
        self.exit_heads = nn.ModuleList([ExitHead(embed_dim, num_classes) for _ in range(depth)])
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.forward_until_exit(x, max_exit=self.depth - 1)

    def forward_until_exit(self, x, max_exit):
        max_exit = max(0, min(max_exit, self.depth - 1))
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.pos_embed

        all_exits = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            all_exits.append(self.exit_heads[i](x))
            if i >= max_exit:
                break
        return all_exits

    def covered_parameter_names(self, max_exit):
        max_exit = max(0, min(max_exit, self.depth - 1))
        covered = {
            "cls_token",
            "pos_embed",
        }

        for key in self.state_dict().keys():
            if key.startswith("patch_embed."):
                covered.add(key)
            elif key.startswith("blocks."):
                block_idx = int(key.split(".")[1])
                if block_idx <= max_exit:
                    covered.add(key)
            elif key.startswith("exit_heads."):
                exit_idx = int(key.split(".")[1])
                if exit_idx <= max_exit:
                    covered.add(key)

        return covered

    def active_state_dict(self, max_exit):
        covered = self.covered_parameter_names(max_exit)
        return OrderedDict((key, value.detach().cpu().clone()) for key, value in self.state_dict().items() if key in covered)

    def trainable_parameters(self, max_exit):
        covered = self.covered_parameter_names(max_exit)
        for name, param in self.named_parameters():
            param.requires_grad = name in covered
            if param.requires_grad:
                yield param

    def forward_adaptive(self, x, threshold=EXIT_THRESHOLD):
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.pos_embed

        finished = torch.zeros(B, dtype=torch.bool, device=x.device)
        final_logits = torch.zeros(B, self.num_classes, device=x.device)
        exit_indices = torch.full((B,), self.depth - 1, dtype=torch.long, device=x.device)

        for i, block in enumerate(self.blocks):
            x = block(x)
            logits = self.exit_heads[i](x)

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
            final_logits[~finished] = logits[~finished]

        return final_logits, exit_indices


class EarlyExitLoss(nn.Module):
    def __init__(self, depth=DEPTH, distill_weight=0.0, distill_temp=3.0):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.distill_weight = distill_weight
        self.distill_temp = distill_temp
        self.depth = depth

    def forward(self, all_exits, labels, max_exit=None):
        total = 0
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
            total += (weights[i] / normalizer) * loss

        if self.distill_weight > 0 and active_depth > 1:
            teacher_logits = active_exits[-1].detach()
            teacher_probs = F.softmax(teacher_logits / self.distill_temp, dim=-1)
            distill_loss = 0.0
            for i in range(active_depth - 1):
                student_log_p = F.log_softmax(active_exits[i] / self.distill_temp, dim=-1)
                kl = F.kl_div(student_log_p, teacher_probs, reduction="batchmean")
                distill_loss += kl
            distill_loss = distill_loss / (active_depth - 1) * (self.distill_temp**2)
            total = total + self.distill_weight * distill_loss

        return total


def get_vit_cifar(
    num_classes=10,
    drop_path_rate=0.0,
    attn_drop_rate=0.0,
    embed_dim=EMBED_DIM,
    depth=DEPTH,
    num_heads=NUM_HEADS,
    mlp_dropout=DROPOUT,
    mlp_ratio=MLP_RATIO,
    patch_size=PATCH_SIZE,
):
    return ViTWithExits(
        embed_dim=embed_dim,
        patch_size=patch_size,
        depth=depth,
        num_heads=num_heads,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        attn_drop_rate=attn_drop_rate,
        mlp_dropout=mlp_dropout,
        mlp_ratio=mlp_ratio,
    )
