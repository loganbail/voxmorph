"""Pluggable compute backends: NumPy by default, optional PyTorch.

The optional torch backend is imported lazily so importing ``voxmorph`` never
requires PyTorch to be installed.
"""

from __future__ import annotations

from voxmorph.backends.base import Backend
from voxmorph.backends.numpy_backend import NumpyBackend
from voxmorph.exceptions import BackendError


def get_backend(name: str = "numpy") -> Backend:
    """Return a backend by name (``"numpy"`` or ``"torch"``)."""
    if name == "numpy":
        return NumpyBackend()
    if name == "torch":
        from voxmorph.backends.torch_backend import TorchBackend

        return TorchBackend()
    raise BackendError(f"unknown backend: {name!r}")


def resolve_backend(backend: str | Backend | None) -> Backend:
    """Normalise a backend argument (name, instance or ``None``) to a backend."""
    if backend is None:
        return NumpyBackend()
    if isinstance(backend, str):
        return get_backend(backend)
    return backend


__all__ = ["Backend", "NumpyBackend", "get_backend", "resolve_backend"]
