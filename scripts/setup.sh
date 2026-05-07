#!/usr/bin/env bash
# 開発環境セットアップスクリプト
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> [1/3] Python仮想環境のセットアップ"
cd "$ROOT/inference"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# llama-cpp-python は Apple Silicon (Metal GPU) 対応版を優先インストール
if [[ "$(uname -m)" == "arm64" && "$(uname)" == "Darwin" ]]; then
  echo "    Apple Silicon 検出 → Metal GPU サポート付きでビルド（数分かかります）"
  CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --no-cache-dir
else
  pip install llama-cpp-python --no-cache-dir
fi

pip install -e ".[dev]"
echo "    Python環境: OK"

echo "==> [2/3] Rustワークスペースのビルド確認"
cd "$ROOT"
cargo check
echo "    Rust: OK"

echo "==> [3/3] dataディレクトリの準備"
mkdir -p "$ROOT/data/input" "$ROOT/data/output" "$ROOT/models"
echo "    ディレクトリ: OK"

echo ""
echo "セットアップ完了。"
echo "Pythonを使う場合: source inference/.venv/bin/activate"
