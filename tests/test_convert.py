import numpy as np
import pytest

from voxmorph.convert import VoiceConverter
from voxmorph.datasets import synth_speaker
from voxmorph.disentangle.content import ContentEncoder
from voxmorph.disentangle.speaker import SpeakerEncoder


def _cos(a, b) -> float:
    return float(a @ b)


def test_convert_output_length_matches_source() -> None:
    vc = VoiceConverter()
    src = synth_speaker("alice", content_seed=1, duration=0.5)
    tgt = synth_speaker("bob", content_seed=2, duration=0.5)
    y = vc.convert(src, tgt)
    assert y.shape == src.shape
    assert np.all(np.isfinite(y))


def test_conversion_moves_identity_towards_target() -> None:
    vc = VoiceConverter()
    spk = SpeakerEncoder()
    src = synth_speaker("alice", content_seed=1, duration=0.6)
    tgt = synth_speaker("bob", content_seed=2, duration=0.6)

    converted = vc.convert(src, tgt)
    # source passed through the same vocoder but keeping its own timbre
    reconstructed = vc.convert(src, src)

    e_tgt = spk.embed(tgt)
    gain = _cos(spk.embed(converted), e_tgt) - _cos(spk.embed(reconstructed), e_tgt)
    assert gain > 0.05


def test_conversion_preserves_content() -> None:
    vc = VoiceConverter()
    content = ContentEncoder()
    src = synth_speaker("carol", content_seed=3, duration=0.6)
    tgt = synth_speaker("bob", content_seed=5, duration=0.6)
    converted = vc.convert(src, tgt)

    src_content = content.encode(src)
    conv_content = content.encode(converted)
    corr = float(np.corrcoef(src_content.ravel(), conv_content.ravel())[0, 1])
    assert corr > 0.3


def test_convert_with_precomputed_stats_matches_convert() -> None:
    vc = VoiceConverter()
    src = synth_speaker("alice", content_seed=1, duration=0.4)
    tgt = synth_speaker("carol", content_seed=2, duration=0.4)
    a = vc.convert(src, tgt)
    b = vc.convert_with_stats(src, vc.speaker_stats(tgt))
    assert np.allclose(a, b)


def test_preserve_energy_matches_source_rms() -> None:
    from voxmorph.config import ConversionConfig

    src = synth_speaker("alice", content_seed=1, duration=0.5)
    tgt = synth_speaker("bob", content_seed=2, duration=0.5)

    keep = VoiceConverter(conversion_config=ConversionConfig(preserve_energy=True))
    converted = keep.convert(src, tgt)
    src_rms = float(np.sqrt(np.mean(src**2)))
    conv_rms = float(np.sqrt(np.mean(converted**2)))
    assert conv_rms == pytest.approx(src_rms, rel=1e-6)
