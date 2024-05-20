import numpy as np

from voxmorph.disentangle.instance_norm import (
    adain,
    apply_stats,
    channel_stats,
    instance_normalize,
)


def test_instance_normalize_is_zero_mean_unit_std() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(loc=3.0, scale=2.0, size=(200, 16))
    normed, _ = instance_normalize(x)
    assert np.allclose(normed.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(normed.std(axis=0), 1.0, atol=1e-2)


def test_apply_stats_inverts_normalization() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 8))
    normed, stats = instance_normalize(x)
    assert np.allclose(apply_stats(normed, stats), x, atol=1e-6)


def test_adain_transfers_target_statistics() -> None:
    rng = np.random.default_rng(2)
    source = rng.normal(loc=0.0, scale=1.0, size=(150, 10))
    target = rng.normal(loc=5.0, scale=3.0, size=(150, 10))
    out = adain(source, target)
    tgt = channel_stats(target)
    assert np.allclose(out.mean(axis=0), tgt.mean.ravel(), atol=1e-6)
    assert np.allclose(out.std(axis=0), tgt.std.ravel(), atol=1e-1)
