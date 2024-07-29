"""Sample-rate conversion.

A simple linear-interpolation resampler. It is not brick-wall band limited, but
it is dependency-free and more than adequate for the low sample rates used by
the speech front-end here.
"""

from __future__ import annotations

import numpy as np

from voxmorph.exceptions import ConfigError
from voxmorph.typing import Waveform


def resample(waveform: Waveform, sr_in: int, sr_out: int) -> Waveform:
    """Resample ``waveform`` from ``sr_in`` to ``sr_out`` Hz."""
    if sr_in <= 0 or sr_out <= 0:
        raise ConfigError("sample rates must be positive")

    x = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if sr_in == sr_out or x.shape[0] == 0:
        unchanged: Waveform = x.copy()
        return unchanged

    n_in = x.shape[0]
    n_out = int(round(n_in * sr_out / sr_in))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float64)

    # Interpolate on a shared *time* axis (seconds) so the output rate is exact
    # and no phase drift accumulates across the signal.
    t_in = np.arange(n_in, dtype=np.float64) / sr_in
    t_out = np.arange(n_out, dtype=np.float64) / sr_out
    out: Waveform = np.interp(t_out, t_in, x)
    return out
