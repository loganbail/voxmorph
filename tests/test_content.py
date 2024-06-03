import numpy as np

from voxmorph.datasets import synth_speaker
from voxmorph.disentangle.content import ContentEncoder


def _corr(x, y) -> float:
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


def test_content_shape() -> None:
    enc = ContentEncoder()
    content = enc.encode(synth_speaker("carol", content_seed=1, duration=0.4))
    assert content.shape[1] == enc.config.n_mels
    # instance-normalised: each channel ~zero mean
    assert np.allclose(content.mean(axis=0), 0.0, atol=1e-6)


def test_content_is_more_about_content_than_speaker() -> None:
    enc = ContentEncoder()
    a = enc.encode(synth_speaker("alice", content_seed=1, duration=0.6))
    b = enc.encode(synth_speaker("bob", content_seed=1, duration=0.6))  # same words
    c = enc.encode(synth_speaker("alice", content_seed=2, duration=0.6))  # same voice

    same_content = _corr(a, b)
    same_speaker = _corr(a, c)
    assert same_content > same_speaker
    assert same_content > 0.2
