"""
External AI Brain — ドキュメントローダー

ファイル拡張子に応じて適切なテキスト抽出を行う。

対応形式:
  .pdf          → PyMuPDF (fitz) で全ページテキスト抽出
  .jpg/.jpeg/.png → pytesseract (Tesseract OCR / jpn+eng) でOCR
  .txt/.md/.text  → UTF-8 テキスト読み込み
  .csv          → そのままテキストとして返す（CSVパースは呼び出し側で行う）
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


# ── Tesseract バイナリ検索パス（M1 Homebrew は /opt/homebrew/bin 以下）──────
_TESSERACT_CANDIDATES = [
    "/opt/homebrew/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/usr/bin/tesseract",
]


def _find_tesseract() -> str | None:
    """Tesseract バイナリのパスを返す。見つからない場合は None。"""
    for path in _TESSERACT_CANDIDATES:
        if Path(path).exists():
            return path
    return shutil.which("tesseract")


def extract_text(path: Path) -> str:
    """
    ファイル種別を自動判定してテキストを抽出する。

    Returns:
        抽出したテキスト文字列（空でも例外を出さない）
    Raises:
        ValueError: 非対応の拡張子
        RuntimeError: 抽出処理のエラー
    """
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(path)
    elif ext in (".jpg", ".jpeg", ".png"):
        return _extract_image_ocr(path)
    elif ext in (".txt", ".text", ".md"):
        return path.read_text(encoding="utf-8", errors="replace")
    elif ext == ".csv":
        # CSV は生テキストとして返す（構造解析は shigyo_assistant.py が担う）
        return path.read_text(encoding="utf-8-sig", errors="replace")
    else:
        raise ValueError(f"非対応のファイル形式: {ext}  ({path.name})")


# ─────────────────────────────────────────────
# PDF 抽出（PyMuPDF）
# ─────────────────────────────────────────────

def _extract_pdf(path: Path) -> str:
    """PyMuPDF で全ページのテキストを結合して返す。"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise RuntimeError(
            "PyMuPDF がインストールされていません。\n"
            "  pip install pymupdf"
        )

    doc = fitz.open(str(path))
    pages: list[str] = []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text("text")
        if text.strip():
            pages.append(f"--- ページ {page_num} ---\n{text}")
    doc.close()

    if not pages:
        raise RuntimeError(f"PDF からテキストを抽出できませんでした: {path.name}\n"
                           "スキャン PDF の場合は画像として再試行してください。")

    full_text = "\n".join(pages)
    print(f"[document_loader] PDF 抽出完了: {len(pages)} ページ / "
          f"{len(full_text):,} 文字", file=sys.stderr)
    return full_text


# ─────────────────────────────────────────────
# 画像 OCR（pytesseract / Tesseract）
# ─────────────────────────────────────────────

def _extract_image_ocr(path: Path) -> str:
    """
    Pillow で画像を読み込み、pytesseract で OCR する（日本語 + 英語）。
    Tesseract が見つからない場合は詳細なエラーを表示する。
    """
    # Tesseract バイナリを探す
    tess_bin = _find_tesseract()
    if tess_bin is None:
        raise RuntimeError(
            "Tesseract OCR が見つかりません。\n"
            "  macOS: /opt/homebrew/bin/brew install tesseract tesseract-lang\n"
            "  Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-jpn"
        )

    try:
        import pytesseract
        from PIL import Image, ImageEnhance, ImageFilter
    except ImportError as e:
        raise RuntimeError(
            f"依存ライブラリが不足しています: {e}\n"
            "  pip install pytesseract Pillow"
        )

    # Tesseract バイナリパスを明示指定（PATH に依存しない）
    pytesseract.pytesseract.tesseract_cmd = tess_bin

    # 利用可能言語を確認し、jpn がなければ eng にフォールバック
    try:
        available_langs = pytesseract.get_languages()
        lang = "jpn+eng" if "jpn" in available_langs else "eng"
    except Exception:
        lang = "jpn+eng"

    # 画像前処理（OCR 精度向上）
    img = Image.open(str(path)).convert("RGB")
    # グレースケール変換 → コントラスト強調 → シャープ化
    img = img.convert("L")
    img = ImageEnhance.Contrast(img).enhance(2.0)
    img = img.filter(ImageFilter.SHARPEN)

    # OCR 実行（PSM 6: 均一なテキストブロック想定）
    config = f"--psm 6 --oem 1"
    text: str = pytesseract.image_to_string(img, lang=lang, config=config)

    if not text.strip():
        raise RuntimeError(
            f"OCR でテキストを検出できませんでした: {path.name}\n"
            "画像の解像度・コントラストを確認してください（推奨: 300 DPI 以上）。"
        )

    print(f"[document_loader] OCR 完了: 言語={lang} / {len(text):,} 文字", file=sys.stderr)
    return text
