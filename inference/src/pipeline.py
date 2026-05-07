"""
External AI Brain — PDF要約パイプライン (プロトタイプ)

使い方:
    python pipeline.py --input-dir ../../data/input --model ../../models/model.gguf

依存:
    pip install pymupdf llama-cpp-python rich typer
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from pdf_loader import extract_text
from summarizer import load_model, summarize

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    input_dir: Path = typer.Option(
        Path("../../data/input"),
        "--input-dir", "-i",
        help="PDFファイルが入ったディレクトリ",
    ),
    model_path: Path = typer.Option(
        Path("../../models/model.gguf"),
        "--model", "-m",
        help="GGUFモデルファイルのパス",
    ),
    output_dir: Path = typer.Option(
        Path("../../data/output"),
        "--output-dir", "-o",
        help="要約結果の保存先（省略時は標準出力のみ）",
    ),
    max_pages: int = typer.Option(50, help="1PDFあたりの最大処理ページ数"),
) -> None:
    """指定ディレクトリのPDFをローカルLLMで要約する。"""

    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        console.print(f"[yellow]警告: {input_dir} にPDFが見つかりません[/yellow]")
        raise typer.Exit(1)

    if not model_path.exists():
        console.print(
            Panel(
                f"モデルが見つかりません: [bold]{model_path}[/bold]\n\n"
                "GGUFモデルを models/ ディレクトリに配置してください。\n"
                "例: models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                title="[red]エラー[/red]",
            )
        )
        raise typer.Exit(1)

    console.print(f"[bold]モデルをロード中:[/bold] {model_path.name}")
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        task = prog.add_task("ロード中...", total=None)
        llm = load_model(model_path)
        prog.update(task, description="[green]ロード完了[/green]")

    output_dir.mkdir(parents=True, exist_ok=True)

    for pdf in pdfs:
        console.rule(f"[bold]{pdf.name}[/bold]")

        with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
            t = prog.add_task("テキスト抽出中...", total=None)
            text = extract_text(pdf, max_pages=max_pages)
            prog.update(t, description=f"[green]抽出完了[/green] ({len(text):,} 文字)")

        with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
            t = prog.add_task("推論中...", total=None)
            summary = summarize(text, llm)
            prog.update(t, description="[green]推論完了[/green]")

        console.print(Panel(summary, title="要約結果", border_style="blue"))

        out_file = output_dir / f"{pdf.stem}_summary.txt"
        out_file.write_text(summary, encoding="utf-8")
        console.print(f"[dim]保存: {out_file}[/dim]\n")


if __name__ == "__main__":
    # inference/src/ をモジュール検索パスに追加
    sys.path.insert(0, str(Path(__file__).parent))
    app()
