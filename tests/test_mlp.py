import torch

from ducklab.models import mlp


def test_forward_shape():
    assert mlp.build(width=32)(torch.randn(2, 1, 28, 28)).shape == (2, 10)
    assert mlp.build(in_dim=1024, width=16, n_classes=369)(torch.randn(2, 1, 32, 32)).shape == (2, 369)


def test_duck_layers_exist():
    params = dict(mlp.build(width=32).named_parameters())
    assert params["fc1.weight"].shape == (32, 784)
    for name in mlp.DEFAULT_DUCK_LAYERS:
        assert params[name].shape == (32, 32)
