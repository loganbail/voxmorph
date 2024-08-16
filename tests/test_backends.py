import numpy as np
import pytest

from voxmorph.backends import NumpyBackend, get_backend, resolve_backend
from voxmorph.backends.torch_backend import TorchBackend
from voxmorph.datasets import synth_speaker
from voxmorph.exceptions import BackendError
from voxmorph.features.stft import stft


def test_numpy_backend_matches_numpy_fft() -> None:
    frames = np.random.default_rng(0).standard_normal((5, 256))
    be = NumpyBackend()
    spec = be.rfft(frames, 256)
    assert np.allclose(spec, np.fft.rfft(frames, n=256, axis=-1))
    assert np.allclose(be.irfft(spec, 256), frames, atol=1e-9)


def test_get_backend_unknown_raises() -> None:
    with pytest.raises(BackendError):
        get_backend("cuda")


def test_resolve_backend_variants() -> None:
    assert resolve_backend(None).name == "numpy"
    assert resolve_backend("numpy").name == "numpy"
    instance = NumpyBackend()
    assert resolve_backend(instance) is instance


def test_stft_backend_argument_is_consistent() -> None:
    x = synth_speaker("carol", content_seed=1, duration=0.3)
    assert np.allclose(stft(x), stft(x, backend="numpy"))


@pytest.mark.skipif(not TorchBackend.is_available(), reason="PyTorch not installed")
def test_torch_backend_parity() -> None:  # pragma: no cover - optional dependency
    frames = np.random.default_rng(1).standard_normal((4, 128))
    np_spec = NumpyBackend().rfft(frames, 128)
    torch_spec = TorchBackend().rfft(frames, 128)
    assert np.allclose(np_spec, torch_spec, atol=1e-6)
