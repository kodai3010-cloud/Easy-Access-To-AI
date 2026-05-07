//! External AI Brain — Host Bridge
//!
//! Rust 製セキュア IPC ブリッジ。
//! CLI 入力を検証し、Python 推論エンジンをサブプロセスとして安全に起動する。
//! Python の stdout をバイト単位でリアルタイムに中継してストリーミング表示する。
//! Step 8: 双方向 IPC — Python stdin/stdout を2スレッドで中継し、対話チャットを実現する。

use anyhow::{bail, Context, Result};
use clap::Parser;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

// コンパイル時にワークスペースルートを埋め込む
const MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");

// Python が送信するチャット開始シグナルトークン
// NUL(0x00) は UTF-8 マルチバイト列・ANSI エスケープに出現しないため誤検知なし
const READY_TOKEN: &[u8] = b"\x00READY\x00\n";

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
            let abs = if raw.is_absolute() {
                raw.clone()
            } else {
                std::env::current_dir()
                    .context("カレントディレクトリの取得失敗")?
                    .join(raw)
            };
            let canonical = abs.canonicalize().with_context(|| {
                format!("ファイルが見つかりません: {}", abs.display())
            })?;
            if !canonical.starts_with(&project_root) {
                bail!(
                    "セキュリティエラー: プロジェクトルート外のファイルは指定できません\n  \
                     許可範囲: {}\n  \
                     指定パス: {}",
                    project_root.display(),
                    canonical.display()
                );
            }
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
        // stdin:  パイプ経由でユーザー入力を Python に転送（Step 8）
        .stdin(Stdio::piped())
        // stdout: パイプで取得してストリーミング中継
        .stdout(Stdio::piped())
        // stderr: 継承（Python の tracing 等は親に流す）
        .stderr(Stdio::inherit())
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

    let child_stdout = child.stdout.take().expect("stdout pipe の取得失敗");
    let child_stdin = child.stdin.take().expect("stdin pipe の取得失敗");
    let child_stdin = Arc::new(Mutex::new(child_stdin));

    // ── Thread 1: Python stdout → ターミナル（READY_TOKEN 検出付き）─
    let t1 = thread::spawn(move || {
        relay_stdout(child_stdout);
    });

    // ── Thread 2: ターミナル stdin → Python stdin ──────────────────
    let t2 = {
        let child_stdin = Arc::clone(&child_stdin);
        thread::spawn(move || {
            relay_stdin(child_stdin);
        })
    };

    // Thread 1 の終了を待つ（Python プロセスが stdout を閉じたとき）
    t1.join().ok();

    // Python プロセスの終了コードを確認
    let status = child.wait().context("子プロセスの待機失敗")?;
    if !status.success() {
        let code = status.code().unwrap_or(-1);
        bail!("[host-bridge] 推論エンジンがエラーで終了しました (exit code: {})", code);
    }

    eprintln!("\n\x1b[1;32m[host-bridge] 処理完了。\x1b[0m");

    // Thread 2 は stdin.read_line() でブロック中の可能性があるため強制終了
    drop(t2);
    std::process::exit(0);
}

// ─────────────────────────────────────────
// Thread 1: Python stdout → ターミナル中継
// ─────────────────────────────────────────

fn relay_stdout(child_stdout: ChildStdout) {
    let mut reader = BufReader::new(child_stdout);
    let mut buf = [0u8; 1];
    // READY_TOKEN 検出用バッファ: 0x00 を見たら蓄積開始
    let mut pending: Vec<u8> = Vec::with_capacity(READY_TOKEN.len());

    loop {
        match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let b = buf[0];

                if pending.is_empty() && b != 0x00 {
                    // 高速パス: トークン検出モードでなければ直接出力
                    let so = std::io::stdout();
                    let mut out = so.lock();
                    out.write_all(&[b]).ok();
                    out.flush().ok();
                } else {
                    // トークン検出モード: バッファに蓄積して照合
                    pending.push(b);

                    if READY_TOKEN.starts_with(&pending) {
                        if pending.len() == READY_TOKEN.len() {
                            // トークン完全一致 → "You: " プロンプトを表示
                            let so = std::io::stdout();
                            let mut out = so.lock();
                            write!(out, "\n\x1b[1;32mYou\x1b[0m: ").ok();
                            out.flush().ok();
                            pending.clear();
                        }
                        // 部分一致: 引き続き蓄積
                    } else {
                        // 不一致: バッファ内容をそのまま出力してリセット
                        let so = std::io::stdout();
                        let mut out = so.lock();
                        out.write_all(&pending).ok();
                        out.flush().ok();
                        pending.clear();
                    }
                }
            }
        }
    }
}

// ─────────────────────────────────────────
// Thread 2: ターミナル stdin → Python stdin 転送
// ─────────────────────────────────────────

fn relay_stdin(child_stdin: Arc<Mutex<ChildStdin>>) {
    let stdin = std::io::stdin();
    let locked = stdin.lock();

    for line_result in locked.lines() {
        match line_result {
            Err(_) => break,
            Ok(text) => {
                let trimmed = text.trim().to_string();

                // 終了コマンド
                if trimmed.eq_ignore_ascii_case("exit")
                    || trimmed.eq_ignore_ascii_case("quit")
                    || trimmed == "終了"
                    || trimmed == "q"
                {
                    if let Ok(mut child_in) = child_stdin.lock() {
                        writeln!(child_in, "{}", trimmed).ok();
                    }
                    break;
                }

                if trimmed.is_empty() {
                    continue;
                }

                // "Assistant: " プロンプトを表示してから Python に転送
                {
                    let so = std::io::stdout();
                    let mut out = so.lock();
                    write!(out, "\x1b[1;34mAssistant\x1b[0m: ").ok();
                    out.flush().ok();
                }

                if let Ok(mut child_in) = child_stdin.lock() {
                    writeln!(child_in, "{}", trimmed).ok();
                }
            }
        }
    }
}

// ─────────────────────────────────────────
// ヘルパー関数
// ─────────────────────────────────────────

fn project_root() -> PathBuf {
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

    // PDF・画像は両モード共通で受け入れる（Step 10: ドキュメントパイプライン）
    let allowed: &[&str] = match mode {
        "accounting" => &["csv", "pdf", "jpg", "jpeg", "png"],
        "legal"      => &["txt", "text", "md", "pdf", "jpg", "jpeg", "png"],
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
