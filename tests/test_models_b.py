import pytest
import torch
import torch.nn.functional as F

from ducklab.duck import imprint_
from ducklab.models import cnn, resnet, vit
from ducklab.runner import weight_names

# (module, build kwargs, input shape)
CASES = {
    "cnn_fmnist": (cnn, {}, (2, 1, 28, 28)),
    "cnn_cifar": (cnn, {"in_channels": 3}, (2, 3, 32, 32)),
    "resnet8": (resnet, {}, (2, 3, 32, 32)),
    "vit_tiny": (vit, {}, (2, 3, 32, 32)),
}


@pytest.mark.parametrize("name", CASES)
def test_forward_shape(name):
    module, kwargs, shape = CASES[name]
    torch.manual_seed(0)
    model = module.build(**kwargs)
    assert model(torch.randn(shape)).shape == (2, 10)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {n_params:,} parameters")


@pytest.mark.parametrize("name", CASES)
def test_duck_layers_exist_and_are_tracked(name):
    module, kwargs, _ = CASES[name]
    model = module.build(**kwargs)
    params = dict(model.named_parameters())
    tracked = set(weight_names(model))
    for layer in module.DEFAULT_DUCK_LAYERS:
        assert layer in params, layer
        assert params[layer].ndim in (2, 4), layer
        assert layer in tracked, layer


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("method", ["permute", "mask"])
def test_duck_can_be_imprinted(name, method):
    module, kwargs, _ = CASES[name]
    model = module.build(**kwargs)
    params = dict(model.named_parameters())
    for layer in module.DEFAULT_DUCK_LAYERS:
        imprint = imprint_(params[layer], method)
        assert imprint.mask2d.sum() > 0, layer


@pytest.mark.parametrize("name", CASES)
def test_duck_layers_receive_gradients(name):
    module, kwargs, shape = CASES[name]
    model = module.build(**kwargs)
    loss = F.cross_entropy(model(torch.randn(shape)), torch.tensor([0, 1]))
    loss.backward()
    params = dict(model.named_parameters())
    for layer in module.DEFAULT_DUCK_LAYERS:
        assert params[layer].grad is not None and params[layer].grad.abs().sum() > 0, layer


def test_cnn_fc1_size_follows_image_size():
    assert cnn.build().fc1.in_features == 64 * 7 * 7
    assert cnn.build(in_channels=3).fc1.in_features == 64 * 8 * 8


def test_vit_shapes_match_spec():
    model = vit.build()
    assert model.pos_embed.shape == (1, 65, 128)  # 64 patches + CLS
    assert len(model.blocks) == 4
    assert model.blocks[0].attn.qkv.weight.shape == (384, 128)
    assert model.blocks[3].mlp.fc1.weight.shape == (256, 128)


def test_vit_attention_matches_pytorch():
    torch.manual_seed(0)
    attn = vit.build().blocks[0].attn
    x = torch.randn(2, 65, 128)
    q, k, v = attn.qkv(x).reshape(2, 65, 3, 4, 32).permute(2, 0, 3, 1, 4)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 65, 128)
    torch.testing.assert_close(attn(x), attn.proj(ref))
