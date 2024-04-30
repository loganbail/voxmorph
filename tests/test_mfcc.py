import numpy as np

from voxmorph.config import FeatureConfig
from voxmorph.datasets import synth_speaker
from voxmorph.features.mfcc import dct_ii, mfcc


def test_dct_preserves_energy() -> None:
    x = np.random.default_rng(1).standard_normal((6, 24))
    X = dct_ii(x)
    assert np.allclose(np.linalg.norm(x, axis=1), np.linalg.norm(X, axis=1))


def test_dct_constant_maps_to_dc() -> None:
    c = dct_ii(np.ones((1, 20)))
    assert np.allclose(c[0, 1:], 0.0, atol=1e-9)


def test_mfcc_shape() -> None:
    cfg = FeatureConfig(n_mfcc=13)
    x = synth_speaker("alice", content_seed=7, duration=0.3)
    coeffs = mfcc(x, cfg)
    assert coeffs.shape[1] == 13


def test_mfcc_respects_explicit_count() -> None:
    cfg = FeatureConfig()
    x = synth_speaker("bob", content_seed=2, duration=0.25)
    assert mfcc(x, cfg, n_mfcc=8).shape[1] == 8
