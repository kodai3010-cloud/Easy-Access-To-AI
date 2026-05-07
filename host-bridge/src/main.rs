//! External AI Brain — Host Bridge
//!
//! Rust 製セキュア IPC ブリッジ。
//! CLI 入力を検証し、Python 推論エンジンをサブプロセスとして安全に起動する。
//! Python の stdout をバイト単位でリアルタイムに中継してストリーミング表示する。

use anyhow::{bail, Context, Result};
use clap::Parser;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

// コンパイル時にワークスペースルートを埋め込む
// CARGO_MANIFEST_DIR = <root>/host-bridge → parent = <root>
const MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");

// ─────────────────────────────────────────
// CLI 定義
// ─────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(
    name = "host-bridge",
    version = "0.1.0",
    about = "External AI Brain — Secure Rust Host Bridge\n\
             ローカル AI 推論エンジン（Python）をセキュアに呼び出し、\n\
             ストリーミング出力をターミナルに中継します。",
    long_about = None
)]
struct Cli {
    /// 解析モード
    #[arg(
        long, short = 'm',
        default_value = "accounting",
        value_parser = ["accounting", "legal"],
        help = "accounting（交際費監査）または legal（下請法レビュー）"
    )]
    mode: String,

    /// 解析対象ファイルのパス（省略時はデフォルトテストデータを使用）
    #[arg(
        long, short = 'f',
        help = "CSVファイル（accounting）または TXTファイル（legal）のパス"
    )]
    file: Option<PathBuf>,

    /// LLM 文書生成フェーズをスキップ
    #[arg(long, default_value_t = false)]
    no_llm: bool,

    /// GGUF モデルファイル名（models/ 以下）
    #[arg(long, help = "例: Llama-3.2-3B-Instruct-Q4_K_M.gguf")]
    model: Option<String>,
}

// ─────────────────────────────────────────
// エントリポイント
// ─────────────────────────────────────────

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("host_bridge=info")
        .without_time()
        .init();

    let args = Cli::parse();

    print_banner(&args.mode);

    let project_root = project_root();

    // ── ファイルパスの検証（インジェクション防止）────────────────
    let input_file: Option<PathBuf> = match &args.file {
        None => None,
        Some(raw) => {
            // 相対パスは CWD 基準で解決
            let abs = if raw.is_absolute() {
                raw.clone()
            } else {
                std::env::current_dir()
                    .context("カレントディレクトリの取得失敗")?
                    .join(raw)
            };
            // シンボリックリンク解決・存在確認
            let canonical = abs.canonicalize().with_context(|| {
                format!("ファイルが見つかりません: {}", abs.display())
            })?;
            // プロジェクトルート配下のみ許可（パストラバーサル防止）
            if !canonical.starts_with(&project_root) {
                bail!(
                    "セキュリティエラー: プロジェクトルート外のファイルは指定できません\n  \
                     許可範囲: {}\n  \
                     指定パス: {}",
                    project_root.display(),
                    canonical.display()
                );
            }
            // 拡張子チェック
            validate_extension(&canonical, &args.mode)?;
            Some(canonical)
        }
    };

    // ── Python インタープリタの確認 ───────────────────────────────
    let python = project_root.join("inference/.venv/bin/python");
    let script = project_root.join("inference/src/shigyo_assistant.py");

    if !python.exists() {
        bail!(
            "Python 仮想環境が見つかりません: {}\n\
             セットアップ手順: cd inference && python3 -m venv .venv && pip install -e '.[dev]'",
            python.display()
        );
    }
    if !script.exists() {
        bail!("推論スクリプトが見つかりません: {}", script.display());
    }

    // ── サブプロセス構築 ──────────────────────────────────────────
    eprintln!("\x1b[2m[host-bridge] Python: {}\x1b[0m", python.display());
    eprintln!("\x1b[2m[host-bridge] Script: {}\x1b[0m", script.display());
    eprintln!("\x1b[2m[host-bridge] Mode  : {}\x1b[0m", args.mode);
    if let Some(ref p) = input_file {
        eprintln!("\x1b[2m[host-bridge] File  : {}\x1b[0m", p.display());
    }
    eprintln!();

    let mut cmd = Command::new(&python);
    cmd.arg(&script)
        .arg("--mode")
        .arg(&args.mode)
        // stdout: パイプで取得してストリーミング中継
        .stdout(Stdio::piped())
        // stderr: 継承（Python の tracing 等は親に流す）
        .stderr(Stdio::inherit())
        // 作業ディレクトリ = inference/（pyproject.toml / src/ の解決のため）
        .current_dir(project_root.join("inference"));

    if args.no_llm {
        cmd.arg("--no-llm");
    }
    if let Some(ref m) = args.model {
        cmd.arg("--model").arg(m);
    }

    // ファイルパスは環境変数経由で渡す（引数インジェクション防止）
    if let Some(ref canonical) = input_file {
        cmd.env("EXTERNAL_AI_INPUT_FILE", canonical);
    }

    let mut child = cmd.spawn().context("Python サブプロセスの起動失敗")?;

    // ── stdout をバイト単位でストリーミング中継 ───────────────────
    let child_stdout = child.stdout.take().expect("stdout pipe の取得失敗");
    let mut reader = BufReader::new(child_stdout);
    let mut buf = [0u8; 4096];

    {
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        loop {
            let n = reader.read(&mut buf).context("stdout 読み取りエラー")?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).context("stdout 書き込みエラー")?;
            out.flush().context("stdout フラッシュエラー")?;
        }
    }

    // ── 終了コード確認 ─────────────────────────────────────────────
    let status = child.wait().context("子プロセスの待機失敗")?;
    if !status.success() {
        let code = status.code().unwrap_or(-1);
        bail!("[host-bridge] 推論エンジンがエラーで終了しました (exit code: {})", code);
    }

    eprintln!("\n\x1b[1;32m[host-bridge] 処理完了。\x1b[0m");
    Ok(())
}

// ─────────────────────────────────────────
// ヘルパー関数
// ─────────────────────────────────────────

fn project_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <root>/host-bridge
    PathBuf::from(MANIFEST_DIR)
        .parent()
        .expect("プロジェクトルートの解決失敗")
        .to_path_buf()
}

fn validate_extension(path: &Path, mode: &str) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    let allowed: &[&str] = match mode {
        "accounting" => &["csv"],
        "legal"      => &["txt", "text", "md"],
        _            => &[],
    };

    if !allowed.contains(&ext.as_str()) {
        bail!(
            "ファイル形式エラー: {} モードでは {:?} のみ許可されています（指定: .{}）",
            mode, allowed, ext
        );
    }
    Ok(())
}

fn print_banner(mode: &str) {
    let mode_label = match mode {
        "accounting" => "会計士・税理士モード｜交際費 税務リスク監査",
        "legal"      => "弁護士モード　　　　｜業務委託契約 下請法レビュー",
        _            => mode,
    };

    eprintln!("\x1b[1;34m");
    eprintln!("╔══════════════════════════════════════════════════════════════════╗");
    eprintln!("║   External AI Brain — Host Bridge  v0.1.0                      ║");
    eprintln!("║   Rust IPC Bridge → Python Inference Engine (Offline / Secure) ║");
    eprintln!("╠══════════════════════════════════════════════════════════════════╣");
    eprintln!("║   モード : {:<55}║", mode_label);
    eprintln!("╚══════════════════════════════════════════════════════════════════╝");
    eprintln!("\x1b[0m");
}
