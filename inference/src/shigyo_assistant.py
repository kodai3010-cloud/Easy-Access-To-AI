"""
External AI Brain — 士業向けAI監査・レビューアシスタント

使い方:
    python shigyo_assistant.py --mode accounting   # 交際費税務リスク分析
    python shigyo_assistant.py --mode legal        # 業務委託契約・下請法レビュー
    python shigyo_assistant.py --mode accounting --no-llm  # LLMフェーズをスキップ

依存:
    pip install sentence-transformers pandas rich typer numpy
"""
from __future__ import annotations

import csv
import os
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
from llm_engine import LLMEngine, stream_print  # noqa: E402
from document_loader import extract_text  # noqa: E402

DATA_DIR = Path(__file__).parents[2] / "data" / "input"
INDEX_DIR = Path(__file__).parents[2] / "data" / "rag_index"

# 双方向IPCプロトコル: Rustホストへのチャット開始シグナル
# NULバイト(0x00)はUTF-8マルチバイト列・ANSIエスケープ(ESC=0x1B)に出現しないため安全
READY_TOKEN = "\x00READY\x00\n"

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

# ═══════════════════════════════════════════════════════════
# LLMフェーズ — モックドラフト生成
# ═══════════════════════════════════════════════════════════

def _risk_title(f: dict) -> str:
    """findingのキーワードから人間向けタイトルを返す。"""
    issues = " ".join(f.get("issues", []))
    if "取引先名が不明" in issues:
        return "取引先が不明な高額支出"
    if "クラブ" in issues or "バー" in issues or "風俗" in issues:
        return "クラブ・バー等への支出（風俗営業の可能性）"
    if "ゴルフ" in issues:
        return "ゴルフ接待費"
    if "旅行・宿泊" in issues or "社員旅行" in issues:
        return "社員旅行費の科目誤り"
    if "同日" in issues:
        return "同日複数回の交際費計上"
    if "切りよく" in issues:
        return "金額・摘要が不明確な支出"
    if "土曜" in issues or "曜日" in issues:
        return "週末の接待支出"
    return "交際費の記録不備"


def _required_docs(f: dict) -> str:
    issues = " ".join(f.get("issues", []))
    docs: list[str] = ["・領収書の原本（店舗名・日時・金額が明記されたもの）"]
    if "取引先名が不明" in issues:
        docs += [
            "・接待先の氏名・会社名・役職を記載した接待記録票またはメモ",
            "・名刺のコピー（接待先の方のもの）",
            "・接待後のメール・見積書等の業務関連書類",
        ]
    if "クラブ" in issues or "バー" in issues:
        docs += [
            "・接待の具体的な業務目的を記載した業務日報",
            "・当日の商談記録・提案書等の業務関連書類",
            "※ 業務関連性が確認できない場合、損金不算入処理をご検討ください",
        ]
    if "ゴルフ" in issues:
        docs += [
            "・ゴルフプレー代と食事代の内訳領収書",
            "・接待相手との業務上の関連を示す書類（受注書・商談記録等）",
        ]
    if "旅行" in issues or "宿泊" in issues:
        docs += [
            "・旅行参加者の全員名簿（全社員が均等に参加していることの確認）",
            "・旅行代理店・宿泊施設からの明細書",
            "→ 福利厚生費への科目振替仕訳を起票してください",
        ]
    if "同日" in issues:
        docs += [
            "・一次会・二次会を通じた接待記録（1枚の接待管理票に統合）",
            "・二次会参加者が一次会と同一かどうかの確認書",
        ]
    if "切りよく" in issues:
        docs += [
            "・現金出納帳との金額一致確認",
            "・接待目的・参加者を記載した接待申請書または承認記録",
        ]
    return "\n  ".join(docs)


def build_accounting_letter(findings: list[dict]) -> str:
    """ルールエンジンの検出結果を元に顧問先への質問状ドラフトを生成する。"""
    today = datetime.now().strftime("%Y年%m月%d日")
    high = [f for f in findings if f["risk"] == "高"]
    mid = [f for f in findings if f["risk"] == "中"]
    targets = high + mid

    items: list[str] = []
    for i, f in enumerate(targets, 1):
        title = _risk_title(f)
        issues_text = "\n  ".join(f["issues"])
        docs_text = _required_docs(f)
        items.append(
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            f"■ 確認事項 {i}：{title}\n"
            f"  取引日: {f['date']}　金額: ¥{f['amt']:,}　取引先: {f['counterparty'][:30]}\n\n"
            f"  【リスクの説明】\n"
            f"  {issues_text}\n\n"
            f"  【ご提供いただきたい書類・ご確認事項】\n"
            f"  {docs_text}\n"
        )

    items_text = "\n".join(items)
    penalty_note = (
        "【税務調査でのペナルティについて】\n"
        "  万一、税務調査において交際費が否認された場合には、以下のコストが生じます。\n"
        "  ・本税（法人税 約23.2%）\n"
        "  ・過少申告加算税（10〜15%）または重加算税（隠蔽・仮装認定時: 35〜40%）\n"
        "  ・延滞税（年利 約2.4〜8.7%、令和6年適用利率）\n"
        "  記録の事前整備が最も効果的かつ低コストなリスクヘッジでございます。"
    )

    return (
        f"\n{today}\n\n"
        "株式会社〇〇\n"
        "代表取締役社長 〇〇 〇〇 様\n\n"
        "            税務リスクに関するご確認のお願い\n\n"
        "拝啓　時下ますますご清栄のこととお喜び申し上げます。"
        "平素より格別のご高配を賜り、厚く御礼申し上げます。\n\n"
        "この度、貴社令和6年度の交際費につきまして税務リスク診断を実施いたしました。"
        "その結果、税務調査において否認されるリスクが懸念される取引が"
        f"{len(targets)}件確認されましたので、"
        "事前の記録整備という観点から、下記の事項についてご確認・ご対応を"
        "お願い申し上げます。\n\n"
        "お忙しいところ誠に恐れ入りますが、何卒よろしくお願い申し上げます。\n\n"
        "記\n\n"
        f"{items_text}\n"
        f"{penalty_note}\n\n"
        "お手数をおかけして誠に恐れ入りますが、上記確認書類について、"
        "2024年6月末日までにご送付いただけますと幸いでございます。\n"
        "ご不明な点がございましたら、いつでもお気軽にご連絡ください。\n\n"
        "                                                      敬具\n\n"
        "────────────────────────────────────────\n"
        "〇〇会計事務所・税理士法人\n"
        "担当: 〇〇 〇〇（公認会計士・税理士）\n"
        "TEL: 03-XXXX-XXXX　E-mail: info@xxxx-tax.co.jp\n"
        "────────────────────────────────────────\n"
    )


# ── 法務モード用ドラフト ──────────────────────────────────

_LEGAL_CLAUSE_DETAILS: dict[str, dict] = {
    "第3条": {
        "title": "委託料の支払期日",
        "problem": (
            "現行条項では「請求書受領月の翌月末日から起算して90日以内」と定められています。"
            "しかし下請法第2条の2は、給付の受領日から60日以内に支払期日を設定することを"
            "親事業者に義務付けています。90日という設定は最大30日間の違法な支払遅延を"
            "内包しており、違反状態の継続により下請事業者（乙）が実質的な金利負担を強いられます。"
        ),
        "legal_basis": (
            "下請代金支払遅延等防止法（下請法）第2条の2\n"
            "  「親事業者は、下請代金の支払期日を給付を受領した日から起算して60日以内において、"
            "できる限り短い期間内において定めなければならない。」\n"
            "  ※ 60日超の設定は違法。公正取引委員会の行政指導・勧告の対象となります。"
        ),
        "alternative": (
            "【修正案】\n"
            "第3条（委託料の支払い）\n"
            "2. 甲は、乙から請求書を受領した日の属する月の翌月末日（ただし、"
            "給付の受領日から起算して60日以内とする）までに、"
            "乙の指定する金融機関口座へ振込により委託料を支払うものとする。\n"
            "3. 甲が前項の支払期日を経過して支払う場合、遅延日数に応じた"
            "年14.6%（365日日割り）の遅延損害金を乙に支払うものとする。"
        ),
        "negotiation": (
            "① 「60日が法定上限」と明示し、それ以上の交渉余地がないことを伝える\n"
            "② さらに30〜45日払いへの短縮を要求し、60日を「妥協点」として位置づける\n"
            "③ 遅延損害金条項（年14.6%）を必ず追加し、遅延時のペナルティを明確化する"
        ),
    },
    "第5条": {
        "title": "委託料の一方的減額",
        "problem": (
            "「甲が単独で判断した場合に最大50%まで一方的に減額できる」という条項は、"
            "下請法第4条第1項第3号が禁止する「下請代金の減額」に直接該当します。"
            "さらに判断基準を「甲が随時変更できる」とする点は、事実上いつでも"
            "どんな理由でも減額できることを意味し、極めて悪質な条項です。"
        ),
        "legal_basis": (
            "下請法第4条第1項第3号\n"
            "  「親事業者が、下請事業者の責めに帰すべき理由がないのに、下請代金の額を減ずること。」\n"
            "  ※ 本条の違反は公正取引委員会から勧告・企業名公表の対象となります。\n"
            "独占禁止法第19条（優越的地位の濫用）も同時に問題となりえます。"
        ),
        "alternative": (
            "【修正案】\n"
            "第5条（成果物の品質基準と代金調整）\n"
            "1. 成果物の品質基準は、個別発注書に甲乙双方が合意した仕様書をもって定める。\n"
            "2. 成果物が仕様書の要件を充足しない場合、甲は乙に対し書面で"
            "具体的な不適合内容を通知し、乙は通知受領後14日以内に修補を行うものとする。\n"
            "3. 委託料の減額は、甲乙双方の書面による合意がある場合に限り、"
            "かつ合理的な根拠が示された場合にのみ行うことができる。"
        ),
        "negotiation": (
            "① 「下請法違反のため削除が必須」と明示し、代替案（修補義務）を提示する\n"
            "② 品質基準を個別発注書で明確化することで甲の懸念を解消する\n"
            "③ 「修補→協議→合意減額」という段階的プロセスを条文化することを提案する"
        ),
    },
    "第7条": {
        "title": "検収完了後の返品",
        "problem": (
            "「検収完了後180日以内に返品できる」という条項は、"
            "下請法第4条第1項第4号が禁止する「返品」に該当します。"
            "一度検収を完了した以上、乙に帰すべき理由がなければ返品は"
            "絶対的に禁止されます。180日という長期間の返品権は、"
            "事実上乙が長期間にわたり代金回収リスクを負い続けることを意味します。"
        ),
        "legal_basis": (
            "下請法第4条第1項第4号\n"
            "  「親事業者が、下請事業者の責めに帰すべき理由がないのに、"
            "受け取った物を返品すること。」\n"
            "  ※ 検収後の返品は「乙の責めに帰すべき理由」がある場合のみ許容されます。\n"
            "    甲の都合による返品は、理由の如何を問わず禁止されます。"
        ),
        "alternative": (
            "【修正案】\n"
            "第7条（成果物の受領と瑕疵担保）\n"
            "1. 甲は、成果物の受領後14日以内に検収を行い、その結果を乙に書面で通知する。\n"
            "   通知がない場合、検収完了とみなす。\n"
            "2. 検収完了後は、乙の責めに帰すべき隠れた瑕疵がある場合を除き、"
            "返品は行わないものとする。\n"
            "3. 瑕疵が発見された場合は、乙は無償で修補するか、代替品を提供するものとし、"
            "乙の選択による。"
        ),
        "negotiation": (
            "① 「検収後の返品は下請法上絶対禁止」と明示し、削除を求める\n"
            "② 甲の品質懸念については「検収期間の延長（7日→14日）」で対応する\n"
            "③ 瑕疵担保責任の範囲・期間（検収後1年等）を別途明確化し、甲の不安を除去する"
        ),
    },
    "第8条": {
        "title": "協賛金・負担金の強制徴収",
        "problem": (
            "乙（下請事業者）に委託料の5%相当の協賛金を義務付ける本条項は、"
            "下請法第4条第2項第3号が禁止する「不当な経済上の利益の提供要請」に"
            "明確に該当します。甲主催のイベントへの協賛は乙の自由意思によるべきであり、"
            "契約条項として義務付けることは許されません。"
        ),
        "legal_basis": (
            "下請法第4条第2項第3号\n"
            "  「親事業者が、自己のために金銭、役務その他の経済上の利益を提供させること"
            "によって、下請事業者の利益を不当に害すること。」\n"
            "  ※ 公正取引委員会は、協賛金・値引き要求・従業員の無償派遣等を"
            "    本号違反として過去多数の勧告を行っています。"
        ),
        "alternative": (
            "【修正案】\n"
            "第8条（削除 または 以下に全文置換）\n"
            "第8条（任意協力）\n"
            "甲が主催するイベント・セミナー等への協力は、乙が自主的に判断して行うものとし、"
            "本契約上の義務を構成しない。乙が任意で協力を希望する場合の条件は、"
            "その都度、甲乙の書面による個別合意によるものとする。"
        ),
        "negotiation": (
            "① 「下請法第4条第2項第3号の明確な違反条項のため、削除が必須」と伝える\n"
            "② 甲が協賛を希望する場合は「任意・書面合意」形式での代替案を提示する\n"
            "③ 甲が削除に応じない場合は公正取引委員会への申告も視野に入れる旨を示唆する"
        ),
    },
}


def build_legal_analysis(findings: list[dict]) -> str:
    """ルールエンジンの検出結果を元に法的解説・代替条項ドラフトを生成する。"""
    today = datetime.now().strftime("%Y年%m月%d日")
    sections: list[str] = []

    seen: set[str] = set()
    for f in findings:
        art = f.get("article", "")
        if art in seen:
            continue
        seen.add(art)
        detail = _LEGAL_CLAUSE_DETAILS.get(art, {})
        if not detail:
            continue
        sections.append(
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            f"■ {art}（{detail['title']}）\n\n"
            f"【問題点】\n{detail['problem']}\n\n"
            f"【法的根拠】\n{detail['legal_basis']}\n\n"
            f"{detail['alternative']}\n\n"
            f"【交渉のポイント】\n{detail['negotiation']}\n"
        )

    sections_text = "\n".join(sections)
    return (
        f"\n{today}\n\n"
        "株式会社シグマソリューションズ（乙）御中\n\n"
        "       業務委託基本契約書 下請法適合性レビュー報告書\n"
        "       〜 法的リスク解説と代替条項提案 〜\n\n"
        "本報告書は、株式会社オメガシステムとの間で締結予定の業務委託基本契約書について、"
        "下請代金支払遅延等防止法（下請法）および関連法令の観点からレビューを行い、"
        "問題のある条項の法的解説と修正案を提示するものです。\n\n"
        "記\n\n"
        f"{sections_text}\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "【最終所見】\n"
        "本契約書には複数の下請法違反条項が含まれており、このまま締結した場合、"
        "貴社（乙）は実質的に法律で保護されるべき権利を放棄することになります。\n"
        "上記修正案をベースに交渉することを強くお勧めします。\n"
        "甲が修正を拒否する場合は、公正取引委員会への申告（下請かけこみ寺: 0570-030-168）"
        "も有効な選択肢です。\n\n"
        "────────────────────────────────────────\n"
        "〇〇法律事務所\n"
        "担当: 〇〇 〇〇（弁護士 登録番号: 第XXXXX号）\n"
        "TEL: 03-XXXX-XXXX　E-mail: info@xxxx-law.co.jp\n"
        "────────────────────────────────────────\n"
    )


# ── LLM フェーズの表示 ──────────────────────────────────────

# ═══════════════════════════════════════════════════════════
# チャットループ（Step 8: 双方向IPC）
# ═══════════════════════════════════════════════════════════

def mock_chat_response_stream(
    question: str,
    mode: str,
    findings: list[dict],
    llm: LLMEngine,
):
    """質問キーワードに応じたモック回答をストリームするジェネレータ。"""
    q = question.strip()

    if mode == "legal":
        if any(kw in q for kw in ["3番目", "第7条", "返品"]):
            detail = _LEGAL_CLAUSE_DETAILS["第7条"]
            response = (
                f"【第7条 — {detail['title']}】の修正条文をご提示します。\n\n"
                f"{detail['alternative']}\n\n"
                f"【交渉のポイント】\n{detail['negotiation']}"
            )
        elif any(kw in q for kw in ["1番目", "第3条", "支払", "期日"]):
            detail = _LEGAL_CLAUSE_DETAILS["第3条"]
            response = (
                f"【第3条 — {detail['title']}】の修正条文をご提示します。\n\n"
                f"{detail['alternative']}\n\n"
                f"【交渉のポイント】\n{detail['negotiation']}"
            )
        elif any(kw in q for kw in ["2番目", "第5条", "減額", "一方的"]):
            detail = _LEGAL_CLAUSE_DETAILS["第5条"]
            response = (
                f"【第5条 — {detail['title']}】の修正条文をご提示します。\n\n"
                f"{detail['alternative']}\n\n"
                f"【交渉のポイント】\n{detail['negotiation']}"
            )
        elif any(kw in q for kw in ["4番目", "第8条", "協賛"]):
            detail = _LEGAL_CLAUSE_DETAILS["第8条"]
            response = (
                f"【第8条 — {detail['title']}】の修正条文をご提示します。\n\n"
                f"{detail['alternative']}\n\n"
                f"【交渉のポイント】\n{detail['negotiation']}"
            )
        elif any(kw in q for kw in ["全体", "まとめ", "優先", "サマリ"]):
            response = (
                "本契約書の修正優先順位は以下の通りです。\n\n"
                "【最優先 — 下請法違反（行政指導・勧告リスク）】\n"
                "1. 第3条: 支払期日90日 → 60日以内に短縮\n"
                "2. 第5条: 一方的減額条項を削除\n"
                "3. 第7条: 検収後180日返品条項を削除\n"
                "4. 第8条: 協賛金強制条項を削除\n\n"
                "【次優先 — 民法・独禁法リスク】\n"
                "5. 第4条: IP権帰属に相当対価条項を追記\n"
                "6. 第12条: 解除通知期間を甲乙対称（各30〜60日）に修正\n\n"
                "交渉が難航する場合、公正取引委員会『下請かけこみ寺』\n"
                "（0570-030-168）への相談も有効です。"
            )
        else:
            finding_list = "\n".join(
                f"  #{i} [{f['risk']}] {f['article']}: {f['issue'][:60]}…"
                for i, f in enumerate(findings, 1)
            )
            response = (
                "ご質問ありがとうございます。\n\n"
                "本契約書で検出された下請法リスクの一覧:\n"
                f"{finding_list}\n\n"
                "「第X条の修正条文を教えて」のように条番号を指定いただくと、\n"
                "具体的な代替条文と交渉ポイントをご提示できます。"
            )
    else:  # accounting
        if any(kw in q for kw in ["クラブ", "バー", "風俗", "深夜", "接待"]):
            response = (
                "クラブ・バー等の風俗営業への支出について補足します。\n\n"
                "【税務上の取り扱い】\n"
                "風俗営業等規制法上の「性風俗関連特殊営業」への支出は\n"
                "接待交際費として損金算入できません。\n"
                "一般のクラブ・バーは一律否認ではありませんが、\n"
                "業務関連性の立証責任が重く、税務調査での否認リスクが高い項目です。\n\n"
                "【推奨対応】\n"
                "・業務目的・商談内容を接待記録票に詳細記載\n"
                "・相手方の名刺・氏名・役職を保存\n"
                "・業務関連性が明確でない場合は損金不算入処理を推奨"
            )
        elif any(kw in q for kw in ["ゴルフ", "golf"]):
            response = (
                "ゴルフ接待費の税務処理について説明します。\n\n"
                "【原則】\n"
                "ゴルフのプレー代（グリーンフィー・キャディー費等）は\n"
                "租税特別措置法上の交際費控除計算において別途検討が必要です。\n"
                "接待飲食費（食事代）は別途明細で計上することを推奨します。\n\n"
                "【対応策】\n"
                "・プレー代と食事代を領収書で分離して保存\n"
                "・接待目的・参加者を接待記録票に記載\n"
                "・接待相手との業務上の関連（受注・商談等）を書面化"
            )
        elif any(kw in q for kw in ["取引先不明", "不明", "領収書"]):
            response = (
                "取引先不明の高額交際費について補足します。\n\n"
                "【法的要件】\n"
                "法人税基本通達9-7-15により、交際費の記録には以下が必要です:\n"
                "・支出の相手方の名称・所在地・代表者氏名\n"
                "・支出の目的（業務関連性）\n"
                "・支出の年月日・金額\n\n"
                "【対応策】\n"
                "記録が取れない場合、税務調査で否認されるリスクが極めて高く、\n"
                "重加算税（35〜40%）の対象となる可能性もあります。\n"
                "早急に接待記録票の整備を行ってください。"
            )
        else:
            risk_summary = "、".join(
                f"No.{f['no']}({f['risk']})" for f in findings[:5]
            )
            response = (
                f"ご質問ありがとうございます。\n\n"
                f"今回の分析では {len(findings)} 件のリスクを検出しました\n"
                f"（{risk_summary} 等）。\n\n"
                "詳細についてお知りになりたい取引番号や\n"
                "リスク項目（クラブ・ゴルフ・取引先不明・社員旅行等）を\n"
                "指定してご質問ください。"
            )

    yield from llm.mock_stream(response)


def _build_chat_system_prompt(mode: str, findings: list[dict], draft: str) -> str:
    """実 LLM チャット用のシステムプロンプトを構築する。"""
    if mode == "legal":
        findings_lines = []
        for i, f in enumerate(findings, 1):
            findings_lines.append(
                f"リスク#{i}: {f['article']} [{f['risk']}]\n"
                f"  問題: {f['issue'][:100]}\n"
                f"  根拠: {f['legal_basis']}"
            )
        findings_summary = "\n".join(findings_lines)
        draft_excerpt = draft[:800] if draft else "（ドラフト未生成）"
        return (
            "あなたは企業法務を専門とする弁護士アシスタントです。\n"
            "以下の業務委託契約書の下請法レビュー結果を踏まえて、\n"
            "ユーザーの質問に日本語で具体的・実務的に回答してください。\n"
            "代替条文を求められた場合は法的に正確な条文文言（条番号・項番号付き）で提示し、\n"
            "簡潔に要点をまとめてください。繰り返しは避けてください。\n\n"
            f"【検出された下請法違反リスク（番号で参照可能）】\n{findings_summary}\n\n"
            f"【分析レポート冒頭】\n{draft_excerpt}"
        )
    else:
        findings_lines = []
        for i, f in enumerate(findings, 1):
            findings_lines.append(
                f"リスク#{i}: No.{f['no']} {f['date']} ¥{f['amt']:,} "
                f"{f['counterparty'][:20]} [{f['risk']}]\n"
                f"  問題: {'; '.join(f['issues'])[:100]}"
            )
        findings_summary = "\n".join(findings_lines)
        draft_excerpt = draft[:800] if draft else "（ドラフト未生成）"
        return (
            "あなたは公認会計士・税理士のアシスタントです。\n"
            "以下の交際費税務リスク分析結果を踏まえて、\n"
            "ユーザーの質問に日本語で具体的・実務的に回答してください。\n"
            "税務処理・根拠法令・必要書類について詳しく説明してください。\n"
            "繰り返しは避け、簡潔に要点をまとめてください。\n\n"
            f"【検出された税務リスク（番号で参照可能）】\n{findings_summary}\n\n"
            f"【質問状冒頭】\n{draft_excerpt}"
        )


def chat_loop(
    mode: str,
    findings: list[dict],
    draft: str,
    llm: LLMEngine,
) -> None:
    """レポート生成後の対話チャットループ。Rustホストブリッジと双方向IPCで通信する。"""
    # 実 LLM 使用時は会話履歴を保持してマルチターン対話を実現
    chat_history: list[dict] = []
    system_prompt = _build_chat_system_prompt(mode, findings, draft)

    # READYトークンを送信してRustにチャット受付開始を通知
    sys.stdout.write(READY_TOKEN)
    sys.stdout.flush()

    while True:
        try:
            line = sys.stdin.readline()
        except (EOFError, KeyboardInterrupt):
            break

        if not line:
            break

        question = line.strip()

        if question.lower() in ("exit", "quit", "終了", "q"):
            break

        if not question:
            sys.stdout.write(READY_TOKEN)
            sys.stdout.flush()
            continue

        # ── 回答をストリーミング出力 ──────────────────────────────
        if llm.is_mock:
            # モックモード: キーワードルーティング
            token_iter = mock_chat_response_stream(question, mode, findings, llm)
        else:
            # 実 LLM モード: 会話履歴付きで推論
            chat_history.append({"role": "user", "content": question})
            messages = [{"role": "system", "content": system_prompt}] + chat_history
            # llm._llm は llama_cpp.Llama インスタンス
            def _real_stream():
                full_response = []
                for chunk in llm._llm.create_chat_completion(
                    messages=messages,
                    max_tokens=768,
                    temperature=0.3,
                    repeat_penalty=1.2,
                    top_p=0.9,
                    stream=True,
                ):
                    token = chunk["choices"][0].get("delta", {}).get("content", "")
                    if token:
                        full_response.append(token)
                        yield token
                # 会話履歴にアシスタント回答を追加
                chat_history.append({"role": "assistant", "content": "".join(full_response)})
            token_iter = _real_stream()

        for token in token_iter:
            sys.stdout.write(token)
            sys.stdout.flush()

        sys.stdout.write("\n")
        sys.stdout.flush()

        # 次の質問を受け付ける準備ができたことをRustに通知
        sys.stdout.write(READY_TOKEN)
        sys.stdout.flush()


def run_llm_phase(
    mode: str,
    findings: list[dict],
    llm: LLMEngine,
    output_dir: Path,
) -> str:
    """RAG+ルールの結果をLLMに渡してプロ文書をストリーミング生成する。"""
    console.print()
    console.print(Rule("[bold]LLM 生成フェーズ[/bold]", style="green"))

    mode_label = {"accounting": "顧問先への質問状", "legal": "法的解説・代替条項提案書"}[mode]
    backend_label = f"[dim]モック (高品質テンプレート)[/dim]" if llm.is_mock else f"[green]{llm.model_name}[/green]"

    console.print(f"  モデル   : {backend_label}")
    console.print(f"  生成文書 : [bold]{mode_label}[/bold]")
    console.print(f"  ストリーミング出力 ↓\n")

    # ─ ドラフト生成 or LLM呼び出し ─
    if llm.is_mock:
        if mode == "accounting":
            draft_text = build_accounting_letter(findings)
            system_p = "（モックモード: リスクデータから質問状を生成）"
        else:
            draft_text = build_legal_analysis(findings)
            system_p = "（モックモード: 下請法違反データから報告書を生成）"
        token_iter = llm.mock_stream(draft_text)
    else:
        # 実LLM: findingsを整形してプロンプトに渡す
        findings_summary = "\n".join(
            f"- {f.get('article', f.get('date', '?'))} [{f['risk']}]: "
            f"{'; '.join(f.get('issues', [f.get('issue', '')]))}"
            for f in findings
        )
        if mode == "accounting":
            system_p = (
                "あなたは公認会計士・税理士のアシスタントです。"
                "検出された交際費の税務リスクをもとに、顧問先の社長宛に"
                "角が立たない丁寧な文体で質問状を日本語で作成してください。"
                "具体的な日付・金額・問題点・必要書類を明記してください。"
            )
            user_p = f"以下の税務リスク検出結果をもとに質問状を作成してください:\n{findings_summary}"
        else:
            system_p = (
                "あなたは企業法務専門の弁護士アシスタントです。"
                "検出された下請法違反条項について、"
                "法的根拠・リスクの説明・適法な代替条項・交渉ポイントを"
                "日本語で詳しく解説してください。"
            )
            user_p = f"以下の下請法違反条項について法的解説と代替条項を作成してください:\n{findings_summary}"
        token_iter = llm.stream(system_p, user_p, max_tokens=2500, temperature=0.25)

    # ─ ストリーミング出力 & 保存 ─
    console.print(Panel("", title=f"[green]{mode_label} — ストリーミング生成中...[/green]",
                        border_style="green", padding=(0, 1)))
    full_text = stream_print(token_iter)

    # ファイル保存
    out_name = f"{mode}_draft_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    out_path = output_dir / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_text, encoding="utf-8")
    console.print(f"\n[dim]ドラフト保存: {out_path}[/dim]")
    return full_text


# ═══════════════════════════════════════════════════════════
# メインコマンド
# ═══════════════════════════════════════════════════════════

MODEL_DIR = Path(__file__).parents[2] / "models"
OUTPUT_DIR = Path(__file__).parents[2] / "data" / "output"


@app.command()
def main(
    mode: str = typer.Option("accounting", "--mode", "-m",
                              help="実行モード: accounting（会計）または legal（法務）"),
    no_llm: bool = typer.Option(False, "--no-llm",
                                 help="LLMフェーズをスキップしてルールベース分析のみ実行"),
    model_file: str = typer.Option("", "--model", help="GGUFモデルファイル名 (models/ 以下)"),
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
        # Rust host-bridge から環境変数経由でファイルパスを受け取る
        _env_file = os.environ.get("EXTERNAL_AI_INPUT_FILE")
        csv_path = Path(_env_file) if _env_file else DATA_DIR / "kosaihi_meisai.csv"
        if not csv_path.exists():
            console.print(f"[red]エラー: {csv_path} が見つかりません。先に generate_shigyo_data.py を実行してください。[/red]")
            raise typer.Exit(1)

        rows_raw: list[dict] = []
        row_texts: list[str] = []
        ext = csv_path.suffix.lower()
        if ext in (".pdf", ".jpg", ".jpeg", ".png"):
            # PDF/画像: OCR/抽出したテキストをそのまま RAG に投入
            raw_text = extract_text(csv_path)
            row_texts = chunk_text(raw_text)
            # ルールベース解析は空のまま（テキスト解析は LLM チャットで対応）
        else:
            # CSV: 通常のパース
            with open(csv_path, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    rows_raw.append(row)
                    row_texts.append(" | ".join(f"{k}: {v}" for k, v in row.items()))

        rag.add_texts(row_texts, [csv_path.name] * len(row_texts))

        QUERY = "交際費 税務否認リスク 取引先不明 高額 週末 風俗 ゴルフ 社員旅行 同日複数計上"
        chunks = rag.retrieve(QUERY, top_k=8)
        print_rag_status(rag, QUERY, chunks)

        findings = analyze_kosaihi(rows_raw)
        print_accounting_findings(findings)

    else:  # legal
        # Rust host-bridge から環境変数経由でファイルパスを受け取る
        _env_file = os.environ.get("EXTERNAL_AI_INPUT_FILE")
        keiyaku_path = Path(_env_file) if _env_file else DATA_DIR / "gyomu_itaku_keiyaku.txt"
        law_path = DATA_DIR / "shitauke_ho_gaiyou.txt"

        for p in (keiyaku_path, law_path):
            if not p.exists():
                console.print(f"[red]エラー: {p} が見つかりません。先に generate_shigyo_data.py を実行してください。[/red]")
                raise typer.Exit(1)

        keiyaku_text = extract_text(keiyaku_path)
        law_text = law_path.read_text(encoding="utf-8")

        for chunks_text, src in [(keiyaku_text, keiyaku_path.name), (law_text, law_path.name)]:
            text_chunks = chunk_text(chunks_text)
            rag.add_texts(text_chunks, [src] * len(text_chunks))

        QUERY = "下請法違反 支払期日 返品 減額 買いたたき 一方的変更 協賛金 知的財産権"
        chunks = rag.retrieve(QUERY, top_k=6)
        print_rag_status(rag, QUERY, chunks)

        findings = analyze_keiyaku(keiyaku_text, law_text)
        print_legal_findings(findings)

    # ── LLM エンジン初期化（チャットループでも使用するため常に生成）───
    model_path: Path | None = None
    if model_file:
        model_path = MODEL_DIR / model_file
    else:
        gguf_files = sorted(MODEL_DIR.glob("*.gguf"))
        if gguf_files:
            model_path = gguf_files[0]

    llm = LLMEngine(model_path=model_path)
    draft = ""

    # ── LLM フェーズ ─────────────────────────────────────
    if not no_llm:
        draft = run_llm_phase(mode, findings, llm, OUTPUT_DIR)

    # ── インタラクティブ チャットループ（双方向IPC）──────────
    chat_loop(mode, findings, draft, llm)


if __name__ == "__main__":
    app()
