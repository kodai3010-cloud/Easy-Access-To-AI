#!/usr/bin/env python3
"""
External AI Brain — GGUF モデルダウンローダー

Hugging Face Hub から量子化済み GGUF モデルをダウンロードして
models/ ディレクトリに保存します。

使い方:
    python scripts/download_model.py                    # デフォルトモデル
    python scripts/download_model.py --model bartowski/Llama-3.2-3B-Instruct-GGUF
    python scripts/download_model.py --list             # 利用可能モデル一覧

依存:
    pip install huggingface-hub
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# プロジェクトルートを基準にモデル保存先を決定
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"

# ダウンロード対象の候補リスト（軽量〜中量、エッジ実行向け）
AVAILABLE_MODELS: list[dict] = [
    {
        "name": "Llama-3.2-3B-Instruct-Q4_K_M",
        "repo_id": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "size": "~2.0 GB",
        "description": "Llama 3.2 3B 命令チューニング済み / 4bit量子化 / 英日両対応",
        "recommended": True,
    },
    {
        "name": "Llama-3.2-1B-Instruct-Q4_K_M",
        "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF",
        "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "size": "~0.8 GB",
        "description": "Llama 3.2 1B / 最軽量 / RAM 4GB 以下の環境向け",
        "recommended": False,
    },
    {
        "name": "Llama-3-Swallow-8B-Instruct-Q4_K_M",
        "repo_id": "mmnga/Llama-3-Swallow-8B-Instruct-v0.1-gguf",
        "filename": "Llama-3-Swallow-8B-Instruct-v0.1-Q4_K_M.gguf",
        "size": "~4.9 GB",
        "description": "Swallow 8B / 日本語特化 / 法律・税務テキストに強い（要 8GB+ RAM）",
        "recommended": False,
    },
]


def list_models() -> None:
    print("\n利用可能なモデル一覧:\n")
    for m in AVAILABLE_MODELS:
        tag = " ★推奨" if m["recommended"] else ""
        print(f"  [{m['name']}]{tag}")
        print(f"    サイズ  : {m['size']}")
        print(f"    説明    : {m['description']}")
        print(f"    リポジトリ: {m['repo_id']}")
        print(f"    ファイル: {m['filename']}")
        print()


def download(repo_id: str, filename: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    if dest_path.exists():
        size_mb = dest_path.stat().st_size / (1024 ** 2)
        print(f"\n✓ モデルは既にダウンロード済みです: {dest_path}")
        print(f"  ファイルサイズ: {size_mb:.0f} MB")
        return dest_path

    print(f"\nダウンロード開始:")
    print(f"  リポジトリ: {repo_id}")
    print(f"  ファイル  : {filename}")
    print(f"  保存先    : {dest_dir}")
    print()

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest_dir),
        local_dir_use_symlinks=False,
    )

    final_path = dest_dir / filename
    size_mb = final_path.stat().st_size / (1024 ** 2)
    print(f"\n✓ ダウンロード完了: {final_path}")
    print(f"  ファイルサイズ: {size_mb:.0f} MB")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="External AI Brain — GGUF モデルダウンローダー"
    )
    parser.add_argument(
        "--repo", "--model",
        default=None,
        help="Hugging Face リポジトリ ID（例: bartowski/Llama-3.2-3B-Instruct-GGUF）",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="ダウンロードするGGUFファイル名（リポジトリ内のファイル名）",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="利用可能なモデル候補を表示して終了",
    )
    parser.add_argument(
        "--output-dir",
        default=str(MODELS_DIR),
        help=f"モデルの保存先ディレクトリ（デフォルト: {MODELS_DIR}）",
    )
    args = parser.parse_args()

    if args.list:
        list_models()
        return

    # デフォルトは推奨モデル
    if args.repo is None:
        default = next(m for m in AVAILABLE_MODELS if m["recommended"])
        repo_id = default["repo_id"]
        filename = default["filename"]
        print(f"推奨モデルをダウンロードします: {default['name']} ({default['size']})")
    else:
        repo_id = args.repo
        if args.file is None:
            parser.error("--repo を指定する場合は --file も必須です")
        filename = args.file

    dest_dir = Path(args.output_dir)
    model_path = download(repo_id, filename, dest_dir)

    print(f"\n起動コマンド例:")
    print(f"  cargo run --bin host-bridge -- --mode legal \\")
    print(f"    --file data/input/dummy_contract.txt \\")
    print(f"    --model {model_path.name}")
    print()
    print(f"  cargo run --bin host-bridge -- --mode accounting \\")
    print(f"    --file data/input/kosaihi_meisai.csv \\")
    print(f"    --model {model_path.name}")


if __name__ == "__main__":
    main()
