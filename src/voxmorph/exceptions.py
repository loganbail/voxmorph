"""Exception hierarchy for voxmorph."""

from __future__ import annotations


class VoxmorphError(Exception):
    """Base class for all voxmorph errors."""


class ConfigError(VoxmorphError):
    """Raised when a configuration value is invalid or inconsistent."""


class AudioIOError(VoxmorphError):
    """Raised when reading or writing an audio file fails."""


class BackendError(VoxmorphError):
    """Raised when an optional compute backend is unavailable or misconfigured."""


class ShapeError(VoxmorphError, ValueError):
    """Raised when an array does not have the expected shape or dtype."""


__all__ = [
    "VoxmorphError",
    "ConfigError",
    "AudioIOError",
    "BackendError",
    "ShapeError",
]
