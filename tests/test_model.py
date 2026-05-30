import pytest
import torch

from xray_anomaly.model import Autoencoder, reconstruction_error


def test_autoencoder_roundtrip_shapes():
    model = Autoencoder(latent_dim=16, image_size=32)
    x = torch.rand(4, 1, 32, 32)
    reconstructed, latent = model(x)
    assert reconstructed.shape == x.shape
    assert latent.shape == (4, 16)


def test_reconstruction_error_is_per_sample():
    model = Autoencoder(latent_dim=16, image_size=32)
    x = torch.rand(5, 1, 32, 32)
    errs = reconstruction_error(model, x)
    assert errs.shape == (5,)
    assert torch.all(errs >= 0)


def test_image_size_must_be_multiple_of_eight():
    with pytest.raises(ValueError):
        Autoencoder(image_size=30)


def test_architecture_summary_keys():
    summary = Autoencoder(latent_dim=8, image_size=32).architecture_summary()
    assert summary["latent_dim"] == 8
    assert summary["input_size"] == [1, 32, 32]
