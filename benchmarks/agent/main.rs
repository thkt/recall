use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Write},
    os::unix::process::ExitStatusExt,
    path::Path,
    process::{self, Command},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

mod fixtures;
use fixtures::TASKS;
#[cfg(test)]
mod tests;

#[derive(Serialize, Deserialize)]
struct Event {
    task: String,
    args: Vec<String>,
    ns: u64,
    code: i32,
    stdout: String,
    stderr: String,
}

impl Event {
    fn contains(&self, session: &str, quote: &str) -> bool {
        if self.code != 0 {
            return false;
        }
        let Ok(output) = serde_json::from_str::<Value>(&self.stdout) else {
            return false;
        };
        let data = &output["data"];
        match self.args.first().map(String::as_str) {
            Some("search") => data["results"].as_array().is_some_and(|hits| {
                hits.iter().any(|hit| {
                    hit["session_id"] == session
                        && hit["excerpt"]
                            .as_str()
                            .is_some_and(|s| s.replace("**", "").contains(quote))
                })
            }),
            Some("show") => {
                data["session_id"] == session
                    && data["messages"].as_array().is_some_and(|messages| {
                        messages
                            .iter()
                            .any(|m| m["text"].as_str().is_some_and(|s| s.contains(quote)))
                    })
            }
            _ => false,
        }
    }
}

fn round_ms(ms: f64) -> f64 {
    format!("{ms:.2}").parse().unwrap()
}

fn valid_task(id: &str) -> bool {
    TASKS.iter().any(|task| task.id == id)
}

#[derive(Default, Serialize)]
struct Cost {
    search: usize,
    show: usize,
    errors: usize,
    chars: usize,
    bytes: usize,
    ms: f64,
}

#[derive(Serialize)]
struct TaskScore {
    correct: bool,
    supported: bool,
    #[serde(flatten)]
    cost: Cost,
}

fn score(events: &[Event], answers: &Value) -> Result<Value> {
    let answers = answers
        .as_object()
        .filter(|map| !map.is_empty() && map.keys().all(|k| valid_task(k)))
        .context("Expected a nonempty object keyed by task number")?;
    let mut tasks = BTreeMap::new();
    let mut total = Cost::default();
    for task in &TASKS {
        let mut ns = 0u64;
        let mut cost = Cost::default();
        let mut rows = events.iter().filter(|e| e.task == task.id);
        for event in rows.clone() {
            match event.args.first().map(String::as_str) {
                Some("search") => cost.search += 1,
                Some("show") => cost.show += 1,
                _ => anyhow::bail!("Invalid trace command"),
            }
            cost.errors += usize::from(event.code != 0);
            for text in [&event.stdout, &event.stderr] {
                cost.chars += text.chars().count();
                cost.bytes += text.len();
            }
            ns += event.ns;
        }
        cost.ms = round_ms(ns as f64 / 1e6);
        total.search += cost.search;
        total.show += cost.show;
        total.errors += cost.errors;
        total.chars += cost.chars;
        total.bytes += cost.bytes;
        total.ms += cost.ms;
        let (correct, supported) = if let Some(reply) = answers.get(task.id) {
            let [answer, sid, quote] =
                <[&str; 3]>::deserialize(reply).context("Expected [answer, session_id, quote]")?;
            let quote = quote.replace("**", "");
            let correct = answer == task.answer;
            let supported = correct
                && sid == task.session
                && quote.contains(task.fact)
                && rows.any(|e| e.contains(sid, &quote));
            (correct, supported)
        } else {
            (false, false)
        };
        tasks.insert(
            task.id,
            TaskScore {
                correct,
                supported,
                cost,
            },
        );
    }
    total.ms = round_ms(total.ms);
    let mut report = json!(total);
    report["correct"] = json!(tasks.values().filter(|row| row.correct).count());
    report["supported"] = json!(tasks.values().filter(|row| row.supported).count());
    report["tasks"] = json!(tasks);
    Ok(report)
}

fn recall(root: &Path) -> Command {
    let mut cmd = Command::new(root.join("recall"));
    cmd.current_dir(root)
        .env_clear()
        .env("HOME", root)
        .env("RECALL_DB", root.join("index.db"))
        .env("RECALL_MODEL_DIR", root.join("empty"))
        .env("RECALL_CLAUDE_DIR", root.join("input"))
        .env("RECALL_CODEX_DIR", root.join("codex"))
        .arg("--json");
    cmd
}

fn init(root: &Path, binary: &str) -> Result<()> {
    fs::create_dir(root)?;
    fs::copy(binary, root.join("recall"))?;
    let count = fixtures::seed(&root.join("input"))?;
    let result = recall(root).arg("index").output()?;
    ensure!(
        result.status.success(),
        "Index failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout)?;
    ensure!(
        report["data"]["observations"]["counts"]["sessions_stored"] == count,
        "Incomplete synthetic index"
    );
    fs::File::create_new(root.join("trace.jsonl"))?;
    let questions: BTreeMap<_, _> = TASKS.iter().map(|task| (task.id, task.question)).collect();
    println!("{}", json!(questions));
    Ok(())
}

fn allowed(task: &str, args: &[String]) -> bool {
    valid_task(task)
        && matches!(args.first().map(String::as_str), Some("search" | "show"))
        && !args
            .iter()
            .any(|arg| arg.starts_with("--db-path") || arg.starts_with("--model-manifest"))
}

const HELP: &str = r#"AIによる会話復元の評価

  agent DIR init BINARY
  agent DIR prompt
  agent DIR TASK search QUERY [OPTIONS]
  agent DIR TASK show SESSION_ID [OPTIONS]
  agent DIR score < answers.json

DIR は評価用ディレクトリ、TASK は問番号（1〜6）です。
15件の合成会話から、似た案件、撤回、保留、環境の違い、長文の途中や分割された発言に関する6問を調べます。埋め込みモデルは使いません。

リポジトリ直下でビルドし、評価ごとに新しいディレクトリを使います。
  cargo build --locked --bin recall --example agent
  run=$(mktemp -d "${TMPDIR:-/tmp}/recall-agent-XXXXXX")/run
  target/debug/examples/agent "$run" init target/debug/recall
  target/debug/examples/agent "$run" prompt

init は質問をJSONで表示します。新しい会話で評価者に渡すのは prompt の出力だけです。
採点コード、ログ、過去の回答は渡さないでください。ファイル閲覧は制限できないため、指示を守る評価者を使います。
評価者の回答を answers.json に保存し、同じディレクトリを指定して採点します。
  target/debug/examples/agent "$run" score < answers.json

回答は {"1":["答え","セッションID","根拠の一文"]} の形式で1問以上必要です。
空の入力、不正なJSON、範囲外の問番号、形式の違う回答は拒否します。省略した問は不正解で、分母は常に6問です。

結果の読み方
  correct    答えが一致した問数。
  supported  正答のうち、会話IDも一致し、その問で取得した同じ会話の抜粋か発言に引用全体があり、
             引用が正解の文を含む問数。検索抜粋と引用の強調記号（**）は無視します。
             前後の文を含む引用も認めます。抜粋が途中で切れていたら show で確認します。
  search, show  失敗を含む実行回数。実行前に拒否した入力は除きます。
  errors     終了コードが非ゼロの回数。
  chars, bytes  標準出力と標準エラーの合計文字数とUTF-8バイト数。トークン数は測りません。
  ms         CLIの起動を含む実行時間の合計。並列実行も加算し、モデルの思考時間は含めません。

trace.jsonl に各回の問番号、引数、標準出力、標準エラー、終了コード、実行時間を記録します。
比較時はモデル、依頼文、ビルド設定を揃え、実行順を入れ替えて繰り返します。
固定6問の得点を実運用の正答率として扱わないでください。
採点処理のテストは cargo test --locked --example agent で実行できます。"#;

fn prompt(binary: &Path, root: &Path) -> Result<String> {
    fn quoted(path: &Path) -> Result<String> {
        let text = path.to_str().context("Expected a UTF-8 path")?;
        Ok(format!("'{}'", text.replace('\'', "'\\''")))
    }

    let prefix = format!("{} {}", quoted(binary)?, quoted(root)?);
    let questions = TASKS
        .iter()
        .map(|t| format!("{}. {}", t.id, t.question))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(format!(
        r#"各問を独立に調べ、根拠を確認できたら終了してください。使えるのは次の2つのコマンドだけです。問番号は各質問の番号に置き換えてください。
{prefix} 問番号 search '語'
{prefix} 問番号 show セッションID
inspect の recall を必ず上記の接頭部と問番号に置き換え、指定されたオプションを付けてください。
他のファイルやコードは読まず、JSONだけで回答してください。
形式は {{"1":["答え","セッションID","根拠の一文"]}} です。
答えは単位込みの値か名詞のみ、保留は「未決定」、不明は「不明」としてください。
各問で実際に取得した原文から句点まで一文を正確に引用してください。

{questions}"#
    ))
}

fn main() -> Result<()> {
    let mut argv = env::args().skip(1);
    let usage =
        "Usage: agent DIR (init BINARY | prompt | TASK search/show ... | score). See agent --help";
    let dir = argv.next().context(usage)?;
    if matches!(dir.as_str(), "--help" | "-h") && argv.len() == 0 {
        println!("{HELP}");
        return Ok(());
    }
    let action = argv.next().context(usage)?;
    let args: Vec<_> = argv.collect();
    let root = env::current_dir()?.join(dir);
    if action == "init" {
        let [binary] = args.as_slice() else {
            anyhow::bail!(usage)
        };
        return init(&root, binary);
    }
    let trace = root.join("trace.jsonl");
    ensure!(
        trace.is_file(),
        "Initialize a fresh benchmark directory first"
    );
    if action == "prompt" {
        ensure!(args.is_empty(), usage);
        println!("{}", prompt(&env::current_exe()?, &root)?);
        return Ok(());
    }
    if action == "score" {
        let events = fs::read_to_string(trace)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Event>, _>>()?;
        let answers =
            serde_json::from_reader(io::stdin().lock()).context("Invalid answers JSON")?;
        println!(
            "{}",
            serde_json::to_string_pretty(&score(&events, &answers)?)?
        );
        return Ok(());
    }
    let event = invoke(&root, action, args)?;
    io::stdout().write_all(event.stdout.as_bytes())?;
    io::stderr().write_all(event.stderr.as_bytes())?;
    process::exit(event.code)
}

fn invoke(root: &Path, action: String, args: Vec<String>) -> Result<Event> {
    ensure!(
        allowed(&action, &args),
        "Use TASK search or TASK show on the synthetic index"
    );
    let start = Instant::now();
    let result = recall(root).args(&args).output()?;
    let ns = start.elapsed().as_nanos().try_into()?;
    let code = result
        .status
        .code()
        .unwrap_or_else(|| -result.status.signal().unwrap_or(1));
    let event = Event {
        task: action,
        args,
        ns,
        code,
        stdout: String::from_utf8(result.stdout)?,
        stderr: String::from_utf8(result.stderr)?,
    };
    let mut line = serde_json::to_vec(&event)?;
    line.push(b'\n');
    fs::OpenOptions::new()
        .append(true)
        .open(root.join("trace.jsonl"))?
        .write_all(&line)?;
    Ok(event)
}
