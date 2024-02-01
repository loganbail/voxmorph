"""Minimal, dependency-free WAV I/O built on the standard-library ``wave`` module.

Only mono/stereo integer PCM (8/16/32-bit) is supported, which is enough for
the offline demos and tests. Samples are returned as ``float64`` in ``[-1, 1)``.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from voxmorph.exceptions import AudioIOError
from voxmorph.typing import Waveform

# Full-scale magnitude for each supported sample width (in bytes).
_FULL_SCALE: dict[int, float] = {1: 128.0, 2: 32768.0, 4: 2147483648.0}


def read_wav(path: str | Path) -> tuple[Waveform, int]:
    """Read a PCM WAV file.

    Returns a ``(waveform, sample_rate)`` pair. Multi-channel audio is
    downmixed to mono by averaging channels.
    """
    p = Path(path)
    try:
        with wave.open(str(p), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except (wave.Error, OSError) as exc:
        raise AudioIOError(f"failed to read WAV {p}: {exc}") from exc

    if sample_width not in _FULL_SCALE:
        raise AudioIOError(f"unsupported sample width: {sample_width * 8}-bit")

    if sample_width == 1:
        # 8-bit PCM is unsigned with a 128 offset.
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    else:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64)

    data = data / _FULL_SCALE[sample_width]
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    out: Waveform = np.asarray(data, dtype=np.float64)
    return out, sample_rate


def write_wav(
    path: str | Path,
    waveform: Waveform,
    sample_rate: int,
    sample_width: int = 2,
) -> None:
    """Write a mono waveform to a PCM WAV file.

    ``waveform`` is expected in ``[-1, 1]`` and is clipped before quantisation.
    """
    if sample_width not in _FULL_SCALE:
        raise AudioIOError(f"unsupported sample width: {sample_width * 8}-bit")

    x = np.clip(np.asarray(waveform, dtype=np.float64).reshape(-1), -1.0, 1.0)
    if sample_width == 1:
        samples = (np.round(x * 127.0) + 128.0).astype(np.uint8)
    elif sample_width == 2:
        samples = np.round(x * 32767.0).astype("<i2")
    else:
        samples = np.round(x * 2147483647.0).astype("<i4")

    p = Path(path)
    try:
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(sample_width)
            wf.setframerate(int(sample_rate))
            wf.writeframes(samples.tobytes())
    except (wave.Error, OSError) as exc:
        raise AudioIOError(f"failed to write WAV {p}: {exc}") from exc
