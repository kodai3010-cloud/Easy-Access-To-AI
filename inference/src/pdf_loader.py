"""PDFファイルからテキストを抽出するモジュール。"""

from pathlib import Path
import fitz  # PyMuPDF


def extract_text(pdf_path: Path, max_pages: int = 50) -> str:
    """PDFからテキストを抽出する。大きなPDFはmax_pagesで打ち切る。"""
    doc = fitz.open(str(pdf_path))
    pages = min(len(doc), max_pages)
    chunks: list[str] = []
    for i in range(pages):
        text = doc[i].get_text()
        if text.strip():
            chunks.append(text)
    doc.close()
    return "\n".join(chunks)
