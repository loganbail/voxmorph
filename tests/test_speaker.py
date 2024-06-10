import numpy as np

from voxmorph.datasets import synth_speaker
from voxmorph.disentangle.speaker import SpeakerEncoder


def test_embedding_is_unit_norm() -> None:
    enc = SpeakerEncoder()
    e = enc.embed(synth_speaker("carol", content_seed=1, duration=0.4))
    assert e.shape == (enc.embedding_dim,)
    assert np.isclose(np.linalg.norm(e), 1.0)


def test_same_speaker_more_similar_than_different_speaker() -> None:
    enc = SpeakerEncoder()
    a1 = enc.embed(synth_speaker("alice", content_seed=1, duration=0.6))
    a2 = enc.embed(synth_speaker("alice", content_seed=2, duration=0.6))
    b1 = enc.embed(synth_speaker("bob", content_seed=1, duration=0.6))

    same_speaker = float(a1 @ a2)
    diff_speaker = float(a1 @ b1)
    assert same_speaker > diff_speaker


def test_target_stats_shapes() -> None:
    enc = SpeakerEncoder()
    stats = enc.target_stats(synth_speaker("bob", content_seed=3, duration=0.4))
    assert stats.mean.shape == (1, enc.config.n_mels)
    assert stats.std.shape == (1, enc.config.n_mels)
    assert np.all(stats.std > 0.0)
