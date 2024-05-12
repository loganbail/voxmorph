"""Content/timbre disentanglement.

The package factorises a spectral feature stream into

* a **content** representation, made speaker-invariant by instance
  normalization, and
* a **speaker** representation, the per-channel statistics that instance
  normalization removes.

Recombining a source's content with a target's statistics (AdaIN) is the whole
conversion mechanism.
"""

from __future__ import annotations
