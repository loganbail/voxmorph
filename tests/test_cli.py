import numpy as np
import pytest

from voxmorph.audio.io import read_wav, write_wav
from voxmorph.cli import main
from voxmorph.datasets import synth_speaker


@pytest.fixture
def wav_pair(tmp_path):
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    write_wav(source, synth_speaker("alice", content_seed=1, duration=0.4), 16_000)
    write_wav(target, synth_speaker("bob", content_seed=2, duration=0.4), 16_000)
    return source, target


def test_cli_convert(tmp_path, wav_pair) -> None:
    source, target = wav_pair
    out = tmp_path / "out.wav"
    rc = main(
        [
            "convert",
            "--source",
            str(source),
            "--target",
            str(target),
            "--output",
            str(out),
            "--iters",
            "15",
        ]
    )
    assert rc == 0
    assert out.exists()
    y, sr = read_wav(out)
    assert sr == 16_000
    assert y.shape[0] > 0


def test_cli_features(tmp_path, wav_pair) -> None:
    source, _ = wav_pair
    out = tmp_path / "feat.npy"
    assert main(["features", "--input", str(source), "--output", str(out), "--kind", "mfcc"]) == 0
    feat = np.load(out)
    assert feat.shape[1] == 20


def test_cli_embed(tmp_path, wav_pair) -> None:
    source, _ = wav_pair
    out = tmp_path / "emb.npy"
    assert main(["embed", "--input", str(source), "--output", str(out)]) == 0
    assert np.load(out).shape == (160,)


def test_cli_evaluate(capsys, wav_pair) -> None:
    source, target = wav_pair
    assert main(["evaluate", "--reference", str(source), "--test", str(target)]) == 0
    printed = capsys.readouterr().out
    assert "mcd" in printed
    assert "speaker_similarity" in printed


def test_cli_version_exits() -> None:
    with pytest.raises(SystemExit):
        main(["--version"])


def test_cli_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        main([])
