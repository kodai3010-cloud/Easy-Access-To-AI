# External AI Brain — Claude Code セッションガイド

## プロジェクト概要

士業（弁護士・公認会計士・税理士）向けのオフライン AI 監査アシスタント。
機密文書（M&A 資料、交際費明細、業務委託契約書）をローカル LLM で処理する
外部接続型 AI デバイス（NPU ボード）のプロトタイプ実装。

## アーキテクチャ

```
ターミナル
  ↕ (stdio)
host-bridge（Rust） — セキュア IPC ブリッジ
  ↕ (stdin/stdout パイプ + READY_TOKEN プロトコル)
shigyo_assistant.py（Python）— AI 推論エンジン
  ├── LocalRAG（sentence-transformers + TF-IDF フォールバック）
  ├── LLMEngine（llama-cpp-python / GGUF モデル）
  └── ルールベース監査（税務・下請法）
```

## クイックスタート

```bash
# 初回セットアップ
bash scripts/setup.sh

# テストデータ生成
inference/.venv/bin/python inference/src/generate_shigyo_data.py

# モデルダウンロード（~2GB）
inference/.venv/bin/python scripts/download_model.py

# 実行（法務モード / 実 LLM）
cargo run --bin host-bridge -- --mode legal \
  --file data/input/dummy_contract.txt

# 実行（会計モード / モック）
cargo run --bin host-bridge -- --mode accounting \
  --file data/input/kosaihi_meisai.csv --no-llm
```

## 双方向 IPC プロトコル（Step 8）

Python が `\x00READY\x00\n`（NUL バイトを含む 8 バイトトークン）を
stdout に書き込むと、Rust がそれを検出して `You:` プロンプトを表示する。

- NUL バイト(0x00) は UTF-8 マルチバイト列・ANSI エスケープに出現しないため安全
- Rust Thread 1: stdout 中継 + トークン検出（バイト単位ステートマシン）
- Rust Thread 2: ターミナル stdin → Python stdin 転送
- `std::process::exit(0)` で Thread 2 の `read_line()` ブロックを強制解除

## llama-cpp-python のインストール（Apple Silicon）

通常の `pip install` では Metal GPU が使えない。必ず以下を実行：

```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --no-cache-dir
```

setup.sh に自動化済み。

## モデル

- `models/Llama-3.2-3B-Instruct-Q4_K_M.gguf` （1.9GB、推奨）
- models/ は .gitignore で除外済み（git push されない）
- 自動検出: `MODEL_DIR.glob("*.gguf")` の先頭ファイルを使用

## ディレクトリ構造

```
external-ai-brain/
├── host-bridge/src/main.rs    # Rust IPC ブリッジ
├── inference/src/
│   ├── shigyo_assistant.py    # メイン推論スクリプト
│   ├── llm_engine.py          # LLM ラッパー（実モデル + モック）
│   ├── rag_engine.py          # ローカル RAG
│   └── generate_shigyo_data.py # テストデータ生成
├── scripts/
│   ├── setup.sh               # 環境セットアップ
│   └── download_model.py      # GGUF モデルダウンローダー
├── models/                    # GGUF ファイル（gitignore）
└── data/
    ├── input/                 # 分析対象ファイル（gitignore）
    └── output/                # 生成ドラフト
```
