import pytest
import torch

from charamelvc.latent_transfer import transfer_latent_statistics


def test_zero_strength_is_identity():
    source = torch.randn(1, 20, 64)
    reference = torch.randn(1, 15, 64)
    result = transfer_latent_statistics(source, reference, strength=0.0)
    assert torch.equal(result, source)


def test_output_shape_and_finiteness():
    source = torch.randn(1, 37, 64)
    reference = torch.randn(1, 19, 64) * 2.0 + 1.0
    result = transfer_latent_statistics(source, reference, strength=0.5)
    assert result.shape == source.shape
    assert torch.isfinite(result).all()


def test_strength_validation():
    source = torch.randn(1, 10, 64)
    reference = torch.randn(1, 10, 64)
    with pytest.raises(ValueError):
        transfer_latent_statistics(source, reference, strength=1.1)


def test_channel_mismatch_is_rejected():
    source = torch.randn(1, 10, 64)
    reference = torch.randn(1, 10, 32)
    with pytest.raises(ValueError):
        transfer_latent_statistics(source, reference)
