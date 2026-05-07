"""ローカルLLM（llama-cpp-python）を使ったテキスト要約モジュール。"""

from pathlib import Path
from llama_cpp import Llama

# モデルは models/ に配置する（.gitignore対象）
DEFAULT_MODEL = Path(__file__).parents[2] / "models" / "model.gguf"

SYSTEM_PROMPT = (
    "あなたは機密ビジネス文書を分析する専門アナリストです。"
    "与えられた文書を日本語で簡潔に要約してください。"
    "箇条書きで重要ポイントを5点以内にまとめること。"
)


def load_model(model_path: Path = DEFAULT_MODEL, n_ctx: int = 4096) -> Llama:
    """GGUFモデルをロードする。GPU利用可能な場合はn_gpu_layersを設定する。"""
    return Llama(
        model_path=str(model_path),
        n_ctx=n_ctx,
        n_gpu_layers=-1,   # 利用可能な全レイヤーをGPU/NPUにオフロード
        verbose=False,
    )


def summarize(text: str, llm: Llama, max_tokens: int = 512) -> str:
    """テキストをLLMで要約する。"""
    # 長すぎるテキストは先頭部分のみ使用（コンテキスト上限の約60%）
    truncated = text[:8000]

    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"以下の文書を要約してください：\n\n{truncated}"},
        ],
        max_tokens=max_tokens,
        temperature=0.1,   # 要約タスクは低温度で安定した出力
    )
    return response["choices"][0]["message"]["content"]
