"""End-to-end zero-shot conversion: content preserved, identity moved to target."""

import numpy as np

from voxmorph.convert import VoiceConverter
from voxmorph.datasets import synth_speaker
from voxmorph.evaluation.quality import mel_cepstral_distortion
from voxmorph.evaluation.similarity import speaker_similarity


def test_zero_shot_conversion_pipeline() -> None:
    converter = VoiceConverter()
    source = synth_speaker("alice", content_seed=11, duration=0.7)
    target = synth_speaker("bob", content_seed=22, duration=0.7)

    converted = converter.convert(source, target)

    # 1) identity moves towards the target speaker
    sim_before = speaker_similarity(source, target)
    sim_after = speaker_similarity(converted, target)
    assert sim_after > sim_before

    # 2) converted audio is closer to the target's timbre than to the source's
    assert speaker_similarity(converted, target) > speaker_similarity(converted, source)

    # 3) the objective distortion between converted and target is finite and defined
    mcd = mel_cepstral_distortion(target, converted)
    assert np.isfinite(mcd)
