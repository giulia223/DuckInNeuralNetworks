import copy
import math

import pytest
import torch
from torch import nn

from ducklab.init import SCHEMES, apply_init

FAN_IN, FAN_OUT = 600, 400
EXPECTED_STD = {
    "glorot_uniform": math.sqrt(2 / (FAN_IN + FAN_OUT)),
    "glorot_normal": math.sqrt(2 / (FAN_IN + FAN_OUT)),
    "he_normal": math.sqrt(2 / FAN_IN),
    "he_uniform": math.sqrt(2 / FAN_IN),
    "lecun_normal": math.sqrt(1 / FAN_IN),
    "orthogonal": math.sqrt(1 / FAN_IN),   # orthonormal rows: each row has length 1
}


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_std_and_zero_bias(scheme, scale):
    torch.manual_seed(0)
    layer = nn.Linear(FAN_IN, FAN_OUT)
    apply_init(layer, scheme, scale)
    assert layer.weight.std().item() == pytest.approx(scale * EXPECTED_STD[scheme], rel=0.02)
    assert layer.bias.abs().sum() == 0


def test_default_only_scales():
    model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.Flatten(), nn.Linear(4, 2))
    before = copy.deepcopy(model)
    apply_init(model, "default", scale=2.0)
    assert torch.equal(model[0].weight, 2 * before[0].weight)
    assert torch.equal(model[0].bias, before[0].bias)
    assert torch.equal(model[1].weight, before[1].weight)


def test_attention_weights_are_included():
    attn = nn.MultiheadAttention(16, 2)
    before = copy.deepcopy(attn)
    apply_init(attn, "he_normal")
    assert not torch.equal(attn.in_proj_weight, before.in_proj_weight)
    assert not torch.equal(attn.out_proj.weight, before.out_proj.weight)


def test_unknown_scheme():
    with pytest.raises(ValueError):
        apply_init(nn.Linear(2, 2), "magic")
