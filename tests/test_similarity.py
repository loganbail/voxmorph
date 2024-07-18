import numpy as np
import pytest

from voxmorph.datasets import synth_speaker
from voxmorph.evaluation.similarity import (
    cosine_similarity,
    equal_error_rate,
    speaker_similarity,
)
from voxmorph.exceptions import ShapeError


def test_cosine_of_identical_is_one() -> None:
    v = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(v, v) == pytest.approx(1.0)
    assert cosine_similarity(v, -v) == pytest.approx(-1.0)


def test_speaker_similarity_same_vs_different() -> None:
    a1 = synth_speaker("alice", content_seed=1, duration=0.5)
    a2 = synth_speaker("alice", content_seed=2, duration=0.5)
    b1 = synth_speaker("bob", content_seed=1, duration=0.5)
    assert speaker_similarity(a1, a2) > speaker_similarity(a1, b1)


def test_eer_zero_when_separable() -> None:
    scores = np.array([0.9, 0.95, 0.1, 0.2])
    labels = np.array([1, 1, 0, 0])
    assert equal_error_rate(scores, labels) == pytest.approx(0.0)


def test_eer_high_when_overlapping() -> None:
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([1, 0, 1, 0])
    assert equal_error_rate(scores, labels) > 0.0


def test_eer_validates_inputs() -> None:
    with pytest.raises(ShapeError):
        equal_error_rate(np.array([0.5]), np.array([1, 0]))
    with pytest.raises(ShapeError):
        equal_error_rate(np.array([0.5, 0.6]), np.array([1, 1]))
