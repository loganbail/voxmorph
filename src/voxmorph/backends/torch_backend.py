"""可选的 PyTorch FFT 后端。

未安装 PyTorch 时该后端保持不可用，``import voxmorph`` 不会因此失败；只有显式
请求 ``get_backend("torch")`` 时才会尝试导入并给出明确报错。
"""

from __future__ import annotations

import numpy as np

from voxmorph.arrays import ComplexSpectrogram, FeatureMatrix
from voxmorph.exceptions import BackendError

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on optional dependency
    _TORCH_AVAILABLE = False


class TorchBackend:
    """FFT backend backed by :mod:`torch.fft`, converting to/from NumPy."""

    name = "torch"

    def __init__(self) -> None:
        if not _TORCH_AVAILABLE:  # pragma: no cover - environment dependent
            raise BackendError("PyTorch 未安装，请先安装 voxmorph[torch]")

    @staticmethod
    def is_available() -> bool:
        return _TORCH_AVAILABLE

    def rfft(self, frames: FeatureMatrix, n_fft: int) -> ComplexSpectrogram:
        tensor = torch.as_tensor(np.asarray(frames, dtype=np.float64))
        spec = torch.fft.rfft(tensor, n=n_fft, dim=-1)
        out: ComplexSpectrogram = np.asarray(spec.cpu().numpy(), dtype=np.complex128)
        return out

    def irfft(self, spec: ComplexSpectrogram, n_fft: int) -> FeatureMatrix:
        tensor = torch.as_tensor(np.asarray(spec, dtype=np.complex128))
        wav = torch.fft.irfft(tensor, n=n_fft, dim=-1)
        out: FeatureMatrix = np.asarray(wav.cpu().numpy(), dtype=np.float64)
        return out
