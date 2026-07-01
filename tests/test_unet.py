import torch

from us_quality.models.unet import SmallUNet, count_parameters


def test_small_unet_forward_shape_for_128() -> None:
    model = SmallUNet()
    x = torch.randn(2, 1, 128, 128)

    logits = model(x)

    assert logits.shape == (2, 4, 128, 128)
    assert torch.isfinite(logits).all()
    assert count_parameters(model) > 0


def test_small_unet_forward_shape_for_256_with_transposed_convs() -> None:
    model = SmallUNet(base_channels=8, bilinear=False, dropout=0.1)
    x = torch.randn(1, 1, 256, 256)

    logits = model(x)

    assert logits.shape == (1, 4, 256, 256)
    assert torch.isfinite(logits).all()
