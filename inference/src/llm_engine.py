"""
LLMエンジン — llama-cpp-python + ストリーミング対応モック

実モデル (GGUF) が models/ に存在する場合は llama-cpp-python で推論。
存在しない場合はデモ品質のモックをストリーミング形式で出力する。

推奨モデル（models/ に配置）:
  - Llama-3.2-3B-Instruct-Q4_K_M.gguf  (~2GB, 英日)
  - Llama-3-Swallow-8B-Instruct-v0.1-Q4_K_M.gguf (~5GB, 日本語特化)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterator

# モック時のストリーミング速度 (秒/文字)
_CHAR_DELAY = 0.013
_PAUSE_DELAY = 0.07   # 句読点・改行で少し間を置く
_PAUSE_CHARS = frozenset("。、！？\n…")


class LLMEngine:
    """llama-cpp-python ラッパー。モデル未配置時はモックで動作。"""

    def __init__(
        self,
        model_path: Path | None = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
    ) -> None:
        self._llm = None
        self._model_name = "mock"

        if model_path and model_path.exists():
            try:
                from llama_cpp import Llama  # type: ignore[import]
                self._llm = Llama(
                    model_path=str(model_path),
                    n_ctx=n_ctx,
                    n_gpu_layers=n_gpu_layers,
                    verbose=False,
                )
                self._model_name = model_path.name
            except Exception as exc:
                print(f"[LLM] モデル読み込み失敗: {exc} → モックモードで動作", file=sys.stderr)

    # ── パブリック API ─────────────────────────────

    @property
    def is_mock(self) -> bool:
        return self._llm is None

    @property
    def model_name(self) -> str:
        return self._model_name

    def stream(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 2048,
        temperature: float = 0.25,
        repeat_penalty: float = 1.15,
        top_p: float = 0.9,
    ) -> Iterator[str]:
        """テキストをトークン単位でストリームする。"""
        if self._llm is None:
            raise RuntimeError("モデル未ロード。mock_stream() を使用してください。")
        for chunk in self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            repeat_penalty=repeat_penalty,
            top_p=top_p,
            stream=True,
        ):
            token = chunk["choices"][0].get("delta", {}).get("content", "")
            if token:
                yield token

    def mock_stream(self, text: str) -> Iterator[str]:
        """事前生成テキストを文字単位でストリーミング風に出力する。"""
        for ch in text:
            yield ch
            time.sleep(_PAUSE_DELAY if ch in _PAUSE_CHARS else _CHAR_DELAY)


def stream_print(token_iter: Iterator[str]) -> str:
    """Iterator[str] をターミナルに逐次出力し、完全テキストを返す。"""
    buf: list[str] = []
    for token in token_iter:
        sys.stdout.write(token)
        sys.stdout.flush()
        buf.append(token)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(buf)
