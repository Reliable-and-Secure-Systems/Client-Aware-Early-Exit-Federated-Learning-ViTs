import random
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Run from repository root or from this patch directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliability import (
    bit_category,
    float32_to_bits,
    flip_float32_bit,
    functional_faulted_forward_until_exit,
    sample_fault_spec,
    flip_fp32_tensor_bit,
)


class ToyMultiExit(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth = 2
        self.fc0 = nn.Linear(4, 3)
        self.fc1 = nn.Linear(3, 2)

    def covered_parameter_names(self, max_exit):
        if max_exit <= 0:
            return {"fc0.weight", "fc0.bias"}
        return {name for name, _ in self.named_parameters()}

    def forward_until_exit(self, x, max_exit):
        y0 = self.fc0(x)
        outs = [y0]
        if max_exit >= 1:
            outs.append(self.fc1(torch.relu(y0)))
        return outs

    def forward(self, x, max_exit=None):
        if max_exit is None:
            max_exit = self.depth - 1
        return self.forward_until_exit(x, max_exit)


def test_exactly_one_bit_changes():
    value = torch.tensor([1.25], dtype=torch.float32)
    for bit in (0, 7, 22, 23, 30, 31):
        flipped, clean_bits, faulty_bits = flip_fp32_tensor_bit(value, 0, bit)
        assert clean_bits ^ faulty_bits == (1 << bit)
        assert torch.equal(value.view(torch.int32), torch.tensor([clean_bits if clean_bits < 2**31 else clean_bits - 2**32], dtype=torch.int32))
    assert bit_category(31) == "sign"
    assert bit_category(30) == "exponent"
    assert bit_category(22) == "mantissa"


def test_sampling_is_deterministic():
    model = ToyMultiExit()
    a = sample_fault_spec(model, 1, random.Random(123))
    b = sample_fault_spec(model, 1, random.Random(123))
    assert a == b




class SequenceRng:
    """Tiny deterministic RNG stub for testing weighted scalar sampling."""
    def __init__(self, values):
        self.values = iter(values)

    def randrange(self, stop):
        value = next(self.values)
        assert 0 <= value < stop
        return value


def test_sampling_is_uniform_over_parameter_scalars_not_tensors():
    model = ToyMultiExit()
    # named_parameters order: fc0.weight(12), fc0.bias(3), fc1.weight(6), fc1.bias(2)
    # Global scalar 0 -> first tensor, scalar 12 -> second tensor.
    first = sample_fault_spec(model, 1, SequenceRng([0, 7]))
    second = sample_fault_spec(model, 1, SequenceRng([12, 9]))
    last = sample_fault_spec(model, 1, SequenceRng([22, 11]))
    assert first.parameter_name == "fc0.weight" and first.scalar_index == 0
    assert second.parameter_name == "fc0.bias" and second.scalar_index == 0
    assert last.parameter_name == "fc1.bias" and last.scalar_index == 1
    assert first.bit_index == 7
    assert second.bit_index == 9
    assert last.bit_index == 11


def test_functional_fault_does_not_mutate_clean_model():
    torch.manual_seed(0)
    model = ToyMultiExit()
    x = torch.randn(5, 4)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    fault = sample_fault_spec(model, 1, random.Random(99))
    outputs, _ = functional_faulted_forward_until_exit(model, x, 1, fault)
    assert len(outputs) == 2
    for name, p in model.named_parameters():
        assert torch.equal(before[name], p.detach()), name
        assert p.is_leaf, f"{name} was replaced by a non-leaf tensor"


class ToyBackboneMultiExit(nn.Module):
    """Mimics the fixed ViT ownership pattern: blocks are registered once."""
    def __init__(self):
        super().__init__()
        self.depth = 2
        self.backbone = nn.Module()
        self.backbone.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.exit_heads = nn.ModuleList([nn.Linear(4, 2), nn.Linear(4, 2)])

    @property
    def blocks(self):
        return self.backbone.blocks

    def covered_parameter_names(self, max_exit):
        covered = set()
        for name, _ in self.named_parameters():
            if name.startswith("backbone.blocks."):
                idx = int(name.split(".")[2])
                if idx <= max_exit:
                    covered.add(name)
            elif name.startswith("exit_heads."):
                idx = int(name.split(".")[1])
                if idx <= max_exit:
                    covered.add(name)
        return covered

    def forward_until_exit(self, x, max_exit):
        outs = []
        for i, block in enumerate(self.blocks):
            x = torch.relu(block(x))
            outs.append(self.exit_heads[i](x))
            if i >= max_exit:
                break
        return outs

    def forward(self, x, max_exit=None):
        if max_exit is None:
            max_exit = self.depth - 1
        return self.forward_until_exit(x, max_exit)


def test_backbone_block_fault_restores_leaf_parameters():
    torch.manual_seed(0)
    model = ToyBackboneMultiExit()
    x = torch.randn(3, 4)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    # Force a fault into a transformer-block-like parameter path.
    from src.reliability import FaultSpec
    fault = FaultSpec(
        parameter_name="backbone.blocks.0.weight",
        scalar_index=0,
        bit_index=0,
        bit_category="mantissa",
    )
    functional_faulted_forward_until_exit(model, x, 1, fault, straight_through=True)
    for name, p in model.named_parameters():
        assert p.is_leaf, f"{name} is not leaf after functional fault"
        assert torch.equal(before[name], p.detach()), f"{name} mutated"


if __name__ == "__main__":
    test_exactly_one_bit_changes()
    test_sampling_is_deterministic()
    test_sampling_is_uniform_over_parameter_scalars_not_tensors()
    test_functional_fault_does_not_mutate_clean_model()
    test_backbone_block_fault_restores_leaf_parameters()
    print("reliability tests passed")
