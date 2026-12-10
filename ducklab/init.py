"""Weight initialization schemes."""
from __future__ import annotations

import torch
from torch import nn


def _lecun_normal_(w: torch.Tensor) -> None:
    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(w)
    nn.init.normal_(w, 0.0, fan_in ** -0.5)


SCHEMES = {
    "glorot_uniform": nn.init.xavier_uniform_,
    "glorot_normal": nn.init.xavier_normal_,
    "he_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
    "he_uniform": lambda w: nn.init.kaiming_uniform_(w, nonlinearity="relu"),
    "lecun_normal": _lecun_normal_,
    "orthogonal": nn.init.orthogonal_,
}


@torch.no_grad()
def apply_init(model: nn.Module, scheme: str, scale: float = 1.0, zero_bias: bool = True) -> None:
    """Re-initialize every Linear / Conv2d / attention weight, then multiply it by scale.

    "default" keeps PyTorch's own weights and biases and only applies scale.
    Norm layers and other parameters (e.g. position embeddings) are not touched.
    """
    if scheme != "default" and scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}, expected 'default' or one of {sorted(SCHEMES)}")

    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            weights, biases = [module.weight], [module.bias]
        elif isinstance(module, nn.MultiheadAttention):
            # out_proj is a Linear, so the branch above already handles it.
            weights = [module.in_proj_weight, module.q_proj_weight, module.k_proj_weight,
                       module.v_proj_weight]
            biases = [module.in_proj_bias]
        else:
            continue
        for w in weights:
            if w is None:
                continue
            if scheme != "default":
                SCHEMES[scheme](w)
            w.mul_(scale)
        if zero_bias and scheme != "default":
            for b in biases:
                if b is not None:
                    b.zero_()
