#!/usr/bin/env bash
# 開発環境セットアップスクリプト
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> [1/3] Python仮想環境のセットアップ"
cd "$ROOT/inference"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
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
