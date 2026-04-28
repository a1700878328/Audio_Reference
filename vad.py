"""
VAD 静音圧縮スクリプト

使用法:
    python vad.py data/audio.wav              # 単一ファイル
    python vad.py data/                       # フォルダ内の全音声ファイル
    python vad.py data/ --max-silence 0.3     # 静音の最大長を指定（秒）
    python vad.py data/ --out data/processed/ # 出力先フォルダ指定
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

TARGET_SR = 16000  # Silero VAD の要求サンプルレート


def compress_silences(
    audio_path: Path,
    out_dir: Path | None,
    max_silence_sec: float,
) -> bool:
    print(f"Processing {audio_path.name}...")
    try:
        model = load_silero_vad()

        wav = read_audio(str(audio_path), sampling_rate=TARGET_SR)
        timestamps = get_speech_timestamps(wav, model, sampling_rate=TARGET_SR)

        if not timestamps:
            print(f"  Warning: no speech detected, skipping")
            return False

        # 元音声をオリジナルサンプルレートで読み込む
        y, sr = sf.read(str(audio_path))
        ratio = sr / TARGET_SR
        max_silence_samples = int(max_silence_sec * sr)
        padding = int(0.05 * sr)  # 発話前後に50msのパディング

        segments: list[np.ndarray] = []
        silence_chunk = np.zeros(max_silence_samples, dtype=y.dtype if y.ndim == 1 else None)

        for i, ts in enumerate(timestamps):
            start = max(0, int(ts["start"] * ratio) - padding)
            end = min(len(y), int(ts["end"] * ratio) + padding)
            segment = y[start:end] if y.ndim == 1 else y[start:end, :]
            segments.append(segment)

            if i < len(timestamps) - 1:
                # 次の発話までの元の間隔を計算
                next_start = int(timestamps[i + 1]["start"] * ratio)
                original_gap = next_start - int(ts["end"] * ratio)
                if original_gap > max_silence_samples:
                    if y.ndim == 1:
                        segments.append(np.zeros(max_silence_samples, dtype=y.dtype))
                    else:
                        segments.append(np.zeros((max_silence_samples, y.shape[1]), dtype=y.dtype))
                else:
                    # 元の間隔がすでに短い場合はそのまま保持
                    gap_start = int(ts["end"] * ratio)
                    gap_end = next_start
                    gap = y[gap_start:gap_end] if y.ndim == 1 else y[gap_start:gap_end, :]
                    segments.append(gap)

        axis = 0
        result = np.concatenate(segments, axis=axis)

        target_dir = out_dir if out_dir else audio_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / (audio_path.stem + "_vad" + audio_path.suffix)
        sf.write(str(out_path), result, sr)

        original_dur = len(y) / sr
        result_dur = len(result) / sr
        saved = original_dur - result_dur
        print(f"  {original_dur:.1f}s -> {result_dur:.1f}s (△{saved:.1f}s 削減) -> {out_path}")
        return True

    except Exception as e:
        print(f"  Error: {e}")
        return False


parser = argparse.ArgumentParser(description="VAD で長い静音を圧縮する")
parser.add_argument("input", help="音声ファイルまたはフォルダのパス")
parser.add_argument("--glob", default="*.mp3,*.wav", help="フォルダ指定時のファイルパターン")
parser.add_argument("--max-silence", type=float, default=0.3, help="静音の最大長（秒）デフォルト: 0.3")
parser.add_argument("--out", default=None, help="出力先フォルダ")
args = parser.parse_args()

input_path = Path(args.input)
out_dir = Path(args.out) if args.out else None

if input_path.is_file():
    compress_silences(input_path, out_dir, args.max_silence)
elif input_path.is_dir():
    patterns = [p.strip() for p in args.glob.split(",")]
    audio_files = sorted({f for pat in patterns for f in input_path.glob(pat)})
    if not audio_files:
        print(f"音声ファイルが見つかりません: {input_path}")
    else:
        success = sum(compress_silences(f, out_dir, args.max_silence) for f in audio_files)
        print(f"\n完了: {success}/{len(audio_files)} ファイル")
else:
    print(f"エラー: {input_path} が見つかりません")
