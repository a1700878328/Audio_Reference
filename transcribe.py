"""
音声文字起こしスクリプト

使用法:
    python transcribe.py data/          # フォルダ内の全音声ファイルを処理
    python transcribe.py audio.wav             # 単一ファイルを処理
    python transcribe.py data/ --glob "*.wav"  # パターン指定
    python transcribe.py data/ --lang ja       # 言語指定
    python transcribe.py data/ --out data/  # 出力先フォルダ指定
"""
import argparse
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

parser = argparse.ArgumentParser(description="音声ファイルを文字起こしして .txt に保存")
parser.add_argument("input", help="音声ファイルまたはフォルダのパス")
parser.add_argument("--glob", default="*.mp3,*.wav", help="フォルダ指定時のファイルパターン（カンマ区切り）")
parser.add_argument("--lang", default="ja", help="言語コード")
parser.add_argument("--out", default=None, help="出力先フォルダ（省略時は音声ファイルと同じ場所）")
args = parser.parse_args()

client = OpenAI()


def transcribe(audio_path: Path) -> str:
    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            file=f,
            model="gpt-4o-transcribe",
            language=args.lang,
        )
    return response.text


def process_file(audio_path: Path, out_dir: Path | None) -> bool:
    print(f"Transcribing {audio_path.name}...")
    try:
        text = transcribe(audio_path)
        target_dir = out_dir if out_dir else audio_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        txt_path = target_dir / audio_path.with_suffix(".txt").name
        txt_path.write_text(text, encoding="utf-8")
        print(f"  -> {txt_path}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


input_path = Path(args.input)
out_dir = Path(args.out) if args.out else None

if input_path.is_file():
    process_file(input_path, out_dir)
elif input_path.is_dir():
    patterns = [p.strip() for p in args.glob.split(",")]
    audio_files = sorted({f for pat in patterns for f in input_path.glob(pat)})
    if not audio_files:
        print(f"音声ファイルが見つかりません: {input_path}")
    else:
        success = sum(process_file(f, out_dir) for f in audio_files)
        print(f"\n完了: {success}/{len(audio_files)} ファイル")
else:
    print(f"エラー: {input_path} が見つかりません")
