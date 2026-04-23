# make_reference

GPT-4o を使った音声文字起こしツール。音声ファイル（.wav / .mp3）を入力し、同名の `.txt` ファイルを出力します。

## セットアップ

```bash
uv sync
```

`.env` ファイルに OpenAI API キーを設定：

```
OPENAI_API_KEY=sk-...
```

## 使い方

### フォルダ内の全音声を処理

```bash
python transcribe.py data/
```

フォルダ内の `.wav` / `.mp3` ファイルそれぞれに対して、同じディレクトリに同名の `.txt` を生成します。

### 単一ファイルを処理

```bash
python transcribe.py data/audio.wav
```

### オプション

| オプション | デフォルト | 説明 |
|---|---|---|
| `--glob` | `*.mp3,*.wav` | 処理するファイルのパターン（カンマ区切り） |
| `--lang` | `ja` | 言語コード |
| `--out` | 入力と同じ場所 | 出力先フォルダ |

### 使用例

```bash
# .wav のみ処理
python transcribe.py data/ --glob "*.wav"

# 英語で文字起こし
python transcribe.py data/ --lang en

# 出力先フォルダを指定
python transcribe.py data/ --out data/results/
```
