"""
音声ファイルと対応テキストを結合するスクリプト

使用法:
    python concat.py audio1.wav audio2.wav audio3.wav
    python concat.py data/a.wav data/b.wav --out output/ --name result
    python concat.py data/a.wav data/b.wav --gap 0.5
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path))
    return y, sr


def make_silence(sr: int, duration_sec: float, channels: int) -> np.ndarray:
    samples = int(sr * duration_sec)
    return np.zeros(samples if channels == 1 else (samples, channels))


def concat_audio(files: list[Path], gap_sec: float, out_path: Path) -> float:
    segments: list[np.ndarray] = []
    sr_ref: int | None = None
    channels: int = 1

    for path in files:
        y, sr = load_audio(path)
        if sr_ref is None:
            sr_ref = sr
            channels = 1 if y.ndim == 1 else y.shape[1]
        elif sr != sr_ref:
            raise ValueError(f"サンプルレートが異なります: {path.name} ({sr} != {sr_ref})")
        segments.append(y)

    assert sr_ref is not None
    silence = make_silence(sr_ref, gap_sec, channels)
    combined = segments[0]
    for seg in segments[1:]:
        combined = np.concatenate([combined, silence, seg])

    sf.write(str(out_path), combined, sr_ref)
    return len(combined) / sr_ref


def concat_text(txt_files: list[Path], out_path: Path) -> int:
    lines: list[str] = []
    for path in txt_files:
        if not path.exists():
            print(f"  Warning: テキストファイルが見つかりません: {path}")
            continue
        text = path.read_text(encoding="utf-8").strip()
        if text:
            lines.append(text)
    combined = "\n".join(lines)
    out_path.write_text(combined, encoding="utf-8")
    return len(lines)


parser = argparse.ArgumentParser(description="音声とテキストを順番に結合する")
parser.add_argument("files", nargs="+", help="結合する音声ファイル（順番通りに指定）")
parser.add_argument("--gap", type=float, default=0.3, help="ファイル間の無音の長さ（秒）デフォルト: 0.3")
parser.add_argument("--out", default=None, help="出力先フォルダ（省略時は最初のファイルと同じ場所）")
parser.add_argument("--name", default="combined", help="出力ファイル名（拡張子なし）デフォルト: combined")
args = parser.parse_args()

audio_files = [Path(f) for f in args.files]

# 入力チェック
missing = [f for f in audio_files if not f.exists()]
if missing:
    for f in missing:
        print(f"エラー: ファイルが見つかりません: {f}")
    raise SystemExit(1)

out_dir = Path(args.out) if args.out else audio_files[0].parent
out_dir.mkdir(parents=True, exist_ok=True)

suffix = audio_files[0].suffix
out_audio = out_dir / f"{args.name}{suffix}"
out_txt = out_dir / f"{args.name}.txt"

print(f"結合するファイル ({len(audio_files)}個):")
for f in audio_files:
    print(f"  {f.name}")

# 音声結合
duration = concat_audio(audio_files, args.gap, out_audio)
print(f"\n音声 -> {out_audio} ({duration:.1f}s)")

# テキスト結合
txt_files = [f.with_suffix(".txt") for f in audio_files]
n = concat_text(txt_files, out_txt)
print(f"テキスト -> {out_txt} ({n}ファイル分)")
