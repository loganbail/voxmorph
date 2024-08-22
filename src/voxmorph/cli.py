"""voxmorph 命令行入口。

提供 ``features`` / ``embed`` / ``convert`` / ``evaluate`` 四个子命令，输入输出均为
WAV 或 ``.npy`` 文件，方便离线批处理。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from voxmorph import __version__
from voxmorph.audio.io import read_wav
from voxmorph.audio.resample import resample
from voxmorph.config import FeatureConfig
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxmorph", description="零样本任意到任意语音转换工具包")
    parser.add_argument("--version", action="version", version=f"voxmorph {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    features = subparsers.add_parser("features", help="提取 mel 或 mfcc 特征并保存为 .npy")
    features.add_argument("--input", required=True, help="输入 WAV 文件")
    features.add_argument("--output", required=True, help="输出 .npy 文件")
    features.add_argument("--kind", choices=["mel", "mfcc"], default="mel")
    features.set_defaults(func=_cmd_features)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
