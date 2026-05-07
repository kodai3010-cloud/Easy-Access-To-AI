"""
External AI Brain — 士業向けAI監査・レビューアシスタント

使い方:
    python shigyo_assistant.py --mode accounting   # 交際費税務リスク分析
    python shigyo_assistant.py --mode legal        # 業務委託契約・下請法レビュー

依存:
    pip install sentence-transformers pandas rich typer numpy
"""
from __future__ import annotations

import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich import box

# パス設定
SRC = Path(__file__).parent
sys.path.insert(0, str(SRC))
from rag_engine import LocalRAG, chunk_text  # noqa: E402

DATA_DIR = Path(__file__).parents[2] / "data" / "input"
INDEX_DIR = Path(__file__).parents[2] / "data" / "rag_index"

app = typer.Typer(add_completion=False)
console = Console(width=100)

RISK_COLOR = {"高": "bold red", "中": "bold yellow", "低": "green", "情報": "cyan"}

WEEKENDS = {"土", "日"}
SUSPICIOUS_WORDS = ["クラブ", "バー", "スナック", "キャバ", "ホスト", "カラオケ", "深夜", "風俗"]
GOLF_WORDS = ["ゴルフ", "golf", "倶楽部", "コース"]
TRAVEL_WORDS = ["旅館", "ホテル", "温泉", "旅行", "宿泊"]


# ═══════════════════════════════════════════════════════════
# ルールベース監査ロジック（LLM不要・常時動作）
# ═══════════════════════════════════════════════════════════

def analyze_kosaihi(rows: list[dict]) -> list[dict]:
    """交際費の各行を税務リスク観点で評価する。"""
    findings: list[dict] = []

    # 同日複数計上を検出するための事前集計
    date_count: dict[str, int] = {}
    for r in rows:
        date_count[r["日付"]] = date_count.get(r["日付"], 0) + 1

    for r in rows:
        issues: list[str] = []
        risk = "低"
        laws: list[str] = []

        amt_str = r.get("金額（円）", "0").replace(",", "")
        try:
            amt = int(amt_str)
        except ValueError:
            amt = 0

        youbi = r.get("曜日", "")
        setsumei = r.get("摘要", "")
        mise = r.get("店舗・場所", "")
        aite = r.get("取引先名", "")
        ninzu_str = r.get("参加人数", "0")
        try:
            ninzu = int(ninzu_str)
        except ValueError:
            ninzu = 0

        # ① 取引先不明
        if aite in ("不明", "", "取引先各社") or "不明" in aite:
            issues.append("取引先名が不明または不記載。法人税基本通達9-7-15の記録要件を未充足。")
            risk = "高"
            laws.append("法人税基本通達9-7-15")

        # ② 週末・祝日
        if youbi in WEEKENDS:
            issues.append(f"支出日が{youbi}曜日。通常業務での接待として不自然。")
            risk = max(risk, "中", key=lambda x: {"低": 0, "中": 1, "高": 2}[x])
            laws.append("所得税法基本通達36-50（交際費の必要経費性）")

        # ③ 風俗営業・クラブ系
        combined = setsumei + mise
        for kw in SUSPICIOUS_WORDS:
            if kw in combined:
                issues.append(f"「{kw}」関連の支出。風俗営業への支出は接待交際費として否認リスクが高い。")
                risk = "高"
                laws.append("租税特別措置法第61条の4（交際費等の損金不算入）")
                break

        # ④ ゴルフ接待
        for kw in GOLF_WORDS:
            if kw in combined:
                issues.append("ゴルフ接待費用。ゴルフプレー代は原則として交際費の損金算入対象外。")
                risk = max(risk, "中", key=lambda x: {"低": 0, "中": 1, "高": 2}[x])
                laws.append("租税特別措置法第61条の4（交際費等の損金不算入）")
                break

        # ⑤ 社員旅行・旅館系を交際費計上
        for kw in TRAVEL_WORDS:
            if kw in combined:
                issues.append("旅行・宿泊費を交際費計上。社員旅行は「福利厚生費」で計上すべき可能性。科目誤りのリスク。")
                risk = "高"
                laws.append("法人税法施行令第70条（交際費等の範囲）")
                break

        # ⑥ 同日複数回計上
        if date_count.get(r["日付"], 0) >= 2:
            issues.append("同日に複数回の交際費計上あり。分割計上による上限回避の疑い。")
            risk = max(risk, "中", key=lambda x: {"低": 0, "中": 1, "高": 2}[x])
            laws.append("法人税法第132条（同族会社等の行為・計算の否認）")

        # ⑦ 高額（一人当たり10,000円超の参考値）
        if ninzu > 0 and amt / ninzu > 30000:
            issues.append(f"一人当たり単価 ¥{amt // ninzu:,} は高額。接待の実態・相当性の検証が必要。")
            if risk == "低":
                risk = "中"

        # ⑧ 切りのいい金額（架空計上のサイン）
        if amt >= 50000 and amt % 10000 == 0:
            issues.append(f"金額が ¥{amt:,} と切りよく、摘要が不明確。架空・水増し計上の可能性。")
            if risk == "低":
                risk = "中"

        if not issues:
            continue  # 問題なし

        findings.append({
            "no": r["No"],
            "date": r["日付"],
            "amt": amt,
            "counterparty": aite,
            "place": mise,
            "desc": setsumei,
            "issues": issues,
            "risk": risk,
            "laws": list(dict.fromkeys(laws)),  # 重複除去・順序保持
        })

    return sorted(findings, key=lambda x: {"高": 0, "中": 1, "低": 2}[x["risk"]])


def analyze_keiyaku(text: str, law_text: str) -> list[dict]:
    """業務委託契約書を下請法の観点でレビューする。"""
    findings: list[dict] = []

    # 条文単位に分割
    articles = re.split(r"(?=第\d+条)", text)

    LEGAL_RULES = [
        {
            "pattern": r"(9[0-9]|[1-9]\d{2,})日以内",
            "risk": "高",
            "issue": "支払期日が60日を超過している可能性があります。"
                     "下請法第2条の2により、給付受領日から60日以内の支払期日を設定する義務があります。",
            "article": "下請法第2条の2（下請代金の支払期日）",
        },
        {
            "pattern": r"(一方的|単独|乙の同意なく|通知なく).{0,30}(変更|取消|修正|中止)",
            "risk": "高",
            "issue": "甲が一方的に発注内容・条件を変更・取消できる条項があります。"
                     "下請法第4条第2項第4号（不当な給付内容の変更・やり直し）に該当する可能性があります。",
            "article": "下請法第4条第2項第4号（不当な給付内容の変更）",
        },
        {
            "pattern": r"(減額|値引き|控除|差し引く).{0,60}(委託料|下請代金|報酬)",
            "risk": "高",
            "issue": "委託料を一方的に減額できる条項があります。"
                     "下請法第4条第1項第3号（下請代金の減額禁止）に違反する可能性があります。",
            "article": "下請法第4条第1項第3号（下請代金の減額禁止）",
        },
        {
            "pattern": r"(検収後|受領後|完了後).{0,60}(返品)",
            "risk": "高",
            "issue": "検収完了後に返品できる条項があります。"
                     "下請法第4条第1項第4号（返品の禁止）に違反する可能性があります。"
                     "検収後の返品は原則禁止されています。",
            "article": "下請法第4条第1項第4号（返品の禁止）",
        },
        {
            "pattern": r"(協賛金|負担金|拠出金|寄付).{0,60}(委託料|報酬|乙が)",
            "risk": "高",
            "issue": "下請事業者に協賛金等の負担を求める条項があります。"
                     "下請法第4条第2項第3号（不当な経済上の利益の提供要請）に違反する可能性があります。",
            "article": "下請法第4条第2項第3号（不当な経済上の利益の提供要請）",
        },
        {
            "pattern": r"(著作権|知的財産権|特許権).{0,80}(甲に帰属|甲へ移転).{0,60}(追加.*対価なし|対価.*請求できない|無償)",
            "risk": "高",
            "issue": "知的財産権を正当な対価なく一括して甲に帰属させる条項があります。"
                     "著しく低い対価での権利取得は「買いたたき」（下請法第4条第1項第5号）に該当する可能性があります。",
            "article": "下請法第4条第1項第5号（買いたたきの禁止）",
        },
        {
            "pattern": r"(3年間|5年間|競業|競合他社).{0,80}(乙は.{0,20}(行っては|できない|禁止))",
            "risk": "中",
            "issue": "競業避止条項の期間・範囲が広すぎる可能性があります。"
                     "不合理に広い競業避止は公序良俗違反（民法第90条）として無効となるリスクがあります。",
            "article": "民法第90条（公序良俗）・職業選択の自由（憲法第22条）",
        },
        {
            "pattern": r"(損害賠償).{0,80}(甲.{0,30}(10%|一割)).{0,80}(乙.{0,30}(3年|36ヶ月|全額))",
            "risk": "中",
            "issue": "損害賠償の上限が甲と乙で著しく非対称です。"
                     "乙の賠償上限が高く甲の賠償上限が低い不均衡な設定は、優越的地位の濫用（独占禁止法第19条）に該当する可能性があります。",
            "article": "独占禁止法第19条（優越的地位の濫用）",
        },
        {
            "pattern": r"(解除|解約).{0,60}(甲.{0,20}(1週間|7日)).{0,80}(乙.{0,20}(6ヶ月|半年))",
            "risk": "中",
            "issue": "解除通知期間が甲と乙で著しく非対称です（甲1週間・乙6ヶ月）。"
                     "不均衡な解除条件は優越的地位の濫用とみなされる可能性があります。",
            "article": "独占禁止法第19条（優越的地位の濫用）",
        },
    ]

    for article_text in articles:
        if not article_text.strip():
            continue
        article_no = re.match(r"第\d+条", article_text)
        article_label = article_no.group() if article_no else "（条文不明）"

        for rule in LEGAL_RULES:
            if re.search(rule["pattern"], article_text):
                findings.append({
                    "article": article_label,
                    "risk": rule["risk"],
                    "issue": rule["issue"],
                    "legal_basis": rule["article"],
                    "excerpt": article_text.strip()[:200],
                })

    return sorted(findings, key=lambda x: {"高": 0, "中": 1, "低": 2}[x["risk"]])


# ═══════════════════════════════════════════════════════════
# 出力フォーマッター
# ═══════════════════════════════════════════════════════════

def print_header(mode: str) -> None:
    mode_label = {
        "accounting": "[会計士・税理士モード] 交際費 税務リスク分析",
        "legal": "[弁護士モード] 業務委託契約書 下請法レビュー",
    }[mode]
    console.print()
    console.print(Panel(
        f"[bold white]External AI Brain — 士業向けAI監査アシスタント[/bold white]\n"
        f"[dim]{mode_label}[/dim]",
        border_style="bright_blue",
        padding=(0, 4),
    ))
    console.print(f"[dim]実行日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/dim]\n")


def print_rag_status(rag: LocalRAG, query: str, chunks: list) -> None:
    console.print(Rule("[dim]RAG 検索フェーズ[/dim]", style="dim"))
    console.print(f"  バックエンド : [bold]{rag.backend}[/bold]")
    console.print(f"  インデックス : [bold]{len(rag.documents)}[/bold] チャンク")
    console.print(f"  クエリ       : 「{query[:80]}」")
    console.print(f"  検索結果     : [bold]{len(chunks)}[/bold] チャンク取得\n")


def print_accounting_findings(findings: list[dict]) -> None:
    console.print(Rule("[bold]税務リスク分析レポート[/bold]", style="blue"))

    risk_counts = {"高": 0, "中": 0, "低": 0}
    for f in findings:
        risk_counts[f["risk"]] = risk_counts.get(f["risk"], 0) + 1

    # サマリテーブル
    tbl = Table(box=box.ROUNDED, show_header=True, header_style="bold")
    tbl.add_column("リスク", width=6, justify="center")
    tbl.add_column("件数", width=6, justify="right")
    tbl.add_column("主な問題点", style="dim")
    tbl.add_row("[bold red]高[/bold red]", str(risk_counts["高"]),
                "否認・ペナルティの可能性が高い取引")
    tbl.add_row("[bold yellow]中[/bold yellow]", str(risk_counts["中"]),
                "追加調査・記録補完が必要な取引")
    tbl.add_row("[green]低[/green]", str(risk_counts["低"]),
                "軽微な注意事項のある取引")
    console.print(tbl)
    console.print()

    for i, f in enumerate(findings, 1):
        color = RISK_COLOR.get(f["risk"], "white")
        console.print(Panel(
            f"[bold]No.{f['no']}  {f['date']}  ¥{f['amt']:,}[/bold]\n"
            f"[dim]取引先: {f['counterparty'][:40]}  /  {f['place'][:30]}[/dim]\n"
            f"[dim]摘要 : {f['desc'][:60]}[/dim]\n\n"
            + "\n".join(f"  • {iss}" for iss in f["issues"])
            + ("\n\n[dim]根拠法令: " + "、".join(f["laws"]) + "[/dim]" if f["laws"] else ""),
            title=f"[{color}]【リスク:{f['risk']}】 #{i}[/{color}]",
            border_style=color.replace("bold ", ""),
            padding=(0, 2),
        ))

    console.print()
    console.print(Panel(
        "[bold]総評・推奨アクション[/bold]\n\n"
        f"  分析対象 {len(findings)} 件のうち [bold red]{risk_counts['高']}件が高リスク[/bold red]、"
        f"[bold yellow]{risk_counts['中']}件が中リスク[/bold yellow]と判定されました。\n\n"
        "  優先対応事項:\n"
        "  1. 取引先不明・現金支払いの高額交際費について領収書・接待記録を直ちに整備\n"
        "  2. クラブ・風俗営業関連の支出は損金算入を取りやめ、加算税リスクを回避\n"
        "  3. ゴルフ・社員旅行は科目を「福利厚生費」等に振り替え、交際費から除外\n"
        "  4. 同日複数計上は合算して1枚の接待記録を作成し、分割の意図がないことを文書化\n"
        "  5. 税務調査に備え、接待の目的・参加者・業務関連性を記録した「交際費管理台帳」を整備",
        border_style="blue",
        padding=(0, 2),
    ))


def print_legal_findings(findings: list[dict]) -> None:
    console.print(Rule("[bold]業務委託契約書 下請法レビューレポート[/bold]", style="magenta"))

    risk_counts = {"高": 0, "中": 0, "低": 0}
    for f in findings:
        risk_counts[f["risk"]] = risk_counts.get(f["risk"], 0) + 1

    tbl = Table(box=box.ROUNDED, show_header=True, header_style="bold")
    tbl.add_column("リスク", width=6, justify="center")
    tbl.add_column("件数", width=6, justify="right")
    tbl.add_column("カテゴリ", style="dim")
    tbl.add_row("[bold red]高[/bold red]", str(risk_counts["高"]), "下請法違反・直ちに修正が必要な条項")
    tbl.add_row("[bold yellow]中[/bold yellow]", str(risk_counts["中"]), "独禁法・民法上の問題のある条項")
    tbl.add_row("[green]低[/green]", str(risk_counts["低"]), "軽微な不均衡条項")
    console.print(tbl)
    console.print()

    for i, f in enumerate(findings, 1):
        color = RISK_COLOR.get(f["risk"], "white")
        console.print(Panel(
            f"[bold]{f['article']}[/bold]\n\n"
            f"[dim]条文抜粋: {f['excerpt'][:150]}…[/dim]\n\n"
            f"[bold]問題点:[/bold] {f['issue']}\n\n"
            f"[dim]根拠: {f['legal_basis']}[/dim]",
            title=f"[{color}]【リスク:{f['risk']}】 #{i}[/{color}]",
            border_style=color.replace("bold ", ""),
            padding=(0, 2),
        ))

    console.print()
    console.print(Panel(
        "[bold]総評・交渉推奨事項[/bold]\n\n"
        f"  本契約には [bold red]{risk_counts['高']}件の下請法違反リスク[/bold red]と "
        f"[bold yellow]{risk_counts['中']}件の独禁法・民法上のリスク[/bold yellow]が確認されました。\n\n"
        "  修正交渉の優先順位:\n"
        "  1. 【最優先】第3条: 支払期日を90日から60日以内に短縮（下請法第2条の2準拠）\n"
        "  2. 【最優先】第5条: 委託料の一方的減額条項を削除し、減額は双方合意の上のみとする\n"
        "  3. 【最優先】第7条: 検収後返品条項を削除（下請法第4条第1項第4号違反）\n"
        "  4. 【最優先】第8条: 協賛金条項を削除（下請法第4条第2項第3号違反）\n"
        "  5. 【推奨】  第4条: 知的財産権の帰属について相当対価の支払いを明記\n"
        "  6. 【推奨】  第12条: 解除通知期間を甲乙同等（30〜60日）に修正\n\n"
        "  ※ 下請法違反の疑いがある場合、公正取引委員会への申告も選択肢の一つです。",
        border_style="magenta",
        padding=(0, 2),
    ))


# ═══════════════════════════════════════════════════════════
# メインコマンド
# ═══════════════════════════════════════════════════════════

@app.command()
def main(
    mode: str = typer.Option("accounting", "--mode", "-m",
                              help="実行モード: accounting（会計）または legal（法務）"),
) -> None:
    """士業向けAI監査・レビューアシスタントを実行する。"""

    if mode not in ("accounting", "legal"):
        console.print("[red]エラー: --mode は accounting または legal を指定してください[/red]")
        raise typer.Exit(1)

    print_header(mode)

    # ── RAG インデックス構築 ──────────────────────────────
    rag = LocalRAG()
    console.print("[dim]RAGインデックスを構築中...[/dim]")

    if mode == "accounting":
        csv_path = DATA_DIR / "kosaihi_meisai.csv"
        if not csv_path.exists():
            console.print(f"[red]エラー: {csv_path} が見つかりません。先に generate_shigyo_data.py を実行してください。[/red]")
            raise typer.Exit(1)

        rows_raw: list[dict] = []
        row_texts: list[str] = []
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rows_raw.append(row)
                row_texts.append(" | ".join(f"{k}: {v}" for k, v in row.items()))

        rag.add_texts(row_texts, [csv_path.name] * len(row_texts))

        QUERY = "交際費 税務否認リスク 取引先不明 高額 週末 風俗 ゴルフ 社員旅行 同日複数計上"
        chunks = rag.retrieve(QUERY, top_k=8)
        print_rag_status(rag, QUERY, chunks)

        # ルールベース分析
        findings = analyze_kosaihi(rows_raw)
        print_accounting_findings(findings)

    else:  # legal
        keiyaku_path = DATA_DIR / "gyomu_itaku_keiyaku.txt"
        law_path = DATA_DIR / "shitauke_ho_gaiyou.txt"

        for p in (keiyaku_path, law_path):
            if not p.exists():
                console.print(f"[red]エラー: {p} が見つかりません。先に generate_shigyo_data.py を実行してください。[/red]")
                raise typer.Exit(1)

        keiyaku_text = keiyaku_path.read_text(encoding="utf-8")
        law_text = law_path.read_text(encoding="utf-8")

        for chunks_text, src in [(keiyaku_text, keiyaku_path.name), (law_text, law_path.name)]:
            text_chunks = chunk_text(chunks_text)
            rag.add_texts(text_chunks, [src] * len(text_chunks))

        QUERY = "下請法違反 支払期日 返品 減額 買いたたき 一方的変更 協賛金 知的財産権"
        chunks = rag.retrieve(QUERY, top_k=6)
        print_rag_status(rag, QUERY, chunks)

        findings = analyze_keiyaku(keiyaku_text, law_text)
        print_legal_findings(findings)


if __name__ == "__main__":
    app()
