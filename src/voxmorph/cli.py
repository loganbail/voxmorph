"""voxmorph 命令行入口。

提供 ``features`` / ``embed`` / ``convert`` / ``evaluate`` 四个子命令，输入输出均为
WAV 或 ``.npy`` 文件，方便离线批处理。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from voxmorph import __version__
from voxmorph.audio.io import read_wav, write_wav
from voxmorph.audio.resample import resample
from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.convert import VoiceConverter
from voxmorph.disentangle.speaker import SpeakerEncoder
from voxmorph.evaluation.quality import (
    log_spectral_distance,
    mel_cepstral_distortion,
    signal_to_noise_ratio,
)
from voxmorph.evaluation.similarity import speaker_similarity
from voxmorph.features.mel import melspectrogram
from voxmorph.features.mfcc import mfcc
from voxmorph.typing import Waveform


def _load_audio(path: str, config: FeatureConfig) -> Waveform:
    waveform, sample_rate = read_wav(path)
    if sample_rate != config.sample_rate:
        waveform = resample(waveform, sample_rate, config.sample_rate)
    return waveform


def _cmd_features(args: argparse.Namespace) -> int:
    config = FeatureConfig()
    waveform = _load_audio(args.input, config)
    features = melspectrogram(waveform, config) if args.kind == "mel" else mfcc(waveform, config)
    np.save(args.output, features)
    print(f"saved {args.kind} features {features.shape} -> {args.output}")
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    encoder = SpeakerEncoder()
    embedding = encoder.embed(_load_audio(args.input, encoder.config))
    np.save(args.output, embedding)
    print(f"saved speaker embedding dim={embedding.shape[0]} -> {args.output}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    config = FeatureConfig()
    converter = VoiceConverter(config, ConversionConfig(griffin_lim_iters=args.iters))
    source = _load_audio(args.source, config)
    target = _load_audio(args.target, config)
    converted = converter.convert(source, target)
    write_wav(args.output, converted, config.sample_rate)
    print(f"converted {args.source} -> {args.output} ({converted.shape[0]} samples)")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    config = FeatureConfig()
    reference = _load_audio(args.reference, config)
    test = _load_audio(args.test, config)
    metrics: dict[str, float] = {
        "mcd": mel_cepstral_distortion(reference, test, config),
        "lsd": log_spectral_distance(reference, test, config),
        "snr": signal_to_noise_ratio(reference, test),
        "speaker_similarity": speaker_similarity(reference, test),
    }
    selected = metrics if args.metric == "all" else {args.metric: metrics[args.metric]}
    for name, value in selected.items():
        print(f"{name}: {value:.4f}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxmorph", description="零样本任意到任意语音转换工具包")
    parser.add_argument("--version", action="version", version=f"voxmorph {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    features = subparsers.add_parser("features", help="提取 mel 或 mfcc 特征并保存为 .npy")
    features.add_argument("--input", required=True, help="输入 WAV 文件")
    features.add_argument("--output", required=True, help="输出 .npy 文件")
    features.add_argument("--kind", choices=["mel", "mfcc"], default="mel")
    features.set_defaults(func=_cmd_features)

    embed = subparsers.add_parser("embed", help="计算说话人嵌入并保存为 .npy")
    embed.add_argument("--input", required=True, help="输入 WAV 文件")
    embed.add_argument("--output", required=True, help="输出 .npy 文件")
    embed.set_defaults(func=_cmd_embed)

    convert = subparsers.add_parser("convert", help="把源语音的音色替换为目标说话人")
    convert.add_argument("--source", required=True, help="源语音 WAV（提供内容）")
    convert.add_argument("--target", required=True, help="目标语音 WAV（提供音色）")
    convert.add_argument("--output", required=True, help="输出 WAV 文件")
    convert.add_argument("--iters", type=int, default=60, help="Griffin-Lim 迭代次数")
    convert.set_defaults(func=_cmd_convert)

    evaluate = subparsers.add_parser("evaluate", help="计算转换质量与说话人相似度指标")
    evaluate.add_argument("--reference", required=True, help="参考 WAV")
    evaluate.add_argument("--test", required=True, help="待评测 WAV")
    evaluate.add_argument(
        "--metric",
        choices=["all", "mcd", "lsd", "snr", "speaker_similarity"],
        default="all",
    )
    evaluate.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
