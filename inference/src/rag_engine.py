"""
ローカルRAGエンジン — 外部API不使用

sentence-transformers + numpy コサイン類似度による
完全ローカル動作のベクトル検索エンジン。
モデル未インストール時は TF-IDF フォールバックで動作する。
"""
from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

# 多言語対応の軽量モデル（日本語OK, ~120MB）
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class Chunk(NamedTuple):
    text: str
    source: str
    score: float


# ─────────────────────────────────────────
# テキストチャンキング
# ─────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """日本語テキストを段落→文字数ベースでチャンク分割する。"""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) > chunk_size:
            if buf:
                chunks.append(buf)
            # 長い段落は強制分割
            if len(para) > chunk_size:
                for i in range(0, len(para), chunk_size - overlap):
                    chunks.append(para[i : i + chunk_size])
                buf = para[-(overlap):]
            else:
                buf = para
        else:
            buf = (buf + "\n\n" + para).lstrip() if buf else para
    if buf:
        chunks.append(buf)
    return chunks or [text[:chunk_size]]


def chunk_csv_rows(rows: list[str], source: str) -> tuple[list[str], list[str]]:
    """CSV の各行をそのままチャンクにする。"""
    return rows, [source] * len(rows)


# ─────────────────────────────────────────
# TF-IDF フォールバック
# ─────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """簡易日本語トークナイザ（文字 n-gram + 英数字単語）。"""
    tokens = re.findall(r"[A-Za-z0-9]+|[　-鿿豈-﫿]{1,2}", text)
    return tokens


def _tfidf_matrix(corpus: list[str]) -> tuple[np.ndarray, list[str]]:
    vocab: dict[str, int] = {}
    tokenized = [_tokenize(d) for d in corpus]
    for toks in tokenized:
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
    N = len(corpus)
    mat = np.zeros((N, len(vocab)), dtype=np.float32)
    for i, toks in enumerate(tokenized):
        tf = Counter(toks)
        for t, c in tf.items():
            if t in vocab:
                mat[i, vocab[t]] = c / len(toks) if toks else 0
    # IDF
    df = (mat > 0).sum(axis=0)
    idf = np.log((N + 1) / (df + 1)) + 1
    mat = mat * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1
    mat /= norms
    return mat, list(vocab.keys())


# ─────────────────────────────────────────
# メイン RAG クラス
# ─────────────────────────────────────────

class LocalRAG:
    """
    sentence-transformers が利用可能なら高精度ベクトル検索、
    なければ TF-IDF フォールバックで動作する。
    """

    def __init__(self, model_name: str = EMBED_MODEL):
        self._model_name = model_name
        self._model = None
        self._use_transformers: bool | None = None  # None = 未確認
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None
        # TF-IDF フォールバック用
        self._tfidf_mat: np.ndarray | None = None
        self._tfidf_vocab: list[str] = []

    # ── モデルロード ──────────────────────────

    def _try_load_model(self) -> bool:
        if self._use_transformers is not None:
            return self._use_transformers
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            self._use_transformers = True
        except Exception:
            self._use_transformers = False
        return self._use_transformers

    # ── インデックス構築 ──────────────────────

    def add_texts(self, texts: list[str], sources: list[str]) -> None:
        for text, src in zip(texts, sources):
            self.documents.append({"text": text, "source": src})

        if self._try_load_model():
            vecs = self._model.encode(  # type: ignore[union-attr]
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            self.embeddings = (
                np.array(vecs)
                if self.embeddings is None
                else np.vstack([self.embeddings, vecs])
            )
        else:
            # TF-IDF は全文書を再計算
            all_texts = [d["text"] for d in self.documents]
            self._tfidf_mat, self._tfidf_vocab = _tfidf_matrix(all_texts)

    # ── 検索 ─────────────────────────────────

    def retrieve(self, query: str, top_k: int = 6) -> list[Chunk]:
        if not self.documents:
            return []

        if self._use_transformers and self.embeddings is not None:
            q_vec = self._model.encode([query], normalize_embeddings=True)  # type: ignore[union-attr]
            scores = (self.embeddings @ q_vec.T).flatten()
        else:
            # TF-IDF フォールバック
            q_toks = _tokenize(query)
            q_tf = Counter(q_toks)
            q_vec = np.zeros(len(self._tfidf_vocab), dtype=np.float32)
            for t, c in q_tf.items():
                if t in self._tfidf_vocab:
                    q_vec[self._tfidf_vocab.index(t)] = c
            norm = np.linalg.norm(q_vec)
            if norm > 0:
                q_vec /= norm
            scores = (self._tfidf_mat @ q_vec).flatten() if self._tfidf_mat is not None else np.zeros(len(self.documents))

        idx = np.argsort(scores)[::-1][:top_k]
        return [
            Chunk(self.documents[i]["text"], self.documents[i]["source"], float(scores[i]))
            for i in idx
        ]

    # ── 永続化 ───────────────────────────────

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"docs": self.documents, "embs": self.embeddings,
                 "tmat": self._tfidf_mat, "tvoc": self._tfidf_vocab},
                f,
            )

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        data = pickle.loads(path.read_bytes())
        self.documents = data["docs"]
        self.embeddings = data["embs"]
        self._tfidf_mat = data.get("tmat")
        self._tfidf_vocab = data.get("tvoc", [])
        return True

    @property
    def backend(self) -> str:
        if self._use_transformers is None:
            return "未初期化"
        return "sentence-transformers" if self._use_transformers else "TF-IDF (フォールバック)"
