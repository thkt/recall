use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufReader, Write},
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
        data["session_id"] == session
            && data["messages"].as_array().is_some_and(|messages| {
                messages
                    .iter()
                    .any(|m| m["text"].as_str().is_some_and(|s| s.contains(quote)))
            })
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

#[derive(Default, Serialize)]
struct TaskScore<'a> {
    correct: bool,
    supported: bool,
    #[serde(flatten)]
    cost: Cost,
    #[serde(skip)]
    ns: u128,
    #[serde(skip)]
    citation: Option<(&'static str, &'a str)>,
}

fn score_trace(trace: impl BufRead, answers: &Value) -> Result<Value> {
    let answers = answers
        .as_object()
        .filter(|map| !map.is_empty() && map.keys().all(|k| valid_task(k)))
        .context("Expected a nonempty object keyed by task number")?;
    let mut tasks = BTreeMap::new();
    for task in &TASKS {
        let mut row = TaskScore::default();
        if let Some(reply) = answers.get(task.id) {
            let [answer, sid, quote] =
                <[&str; 3]>::deserialize(reply).context("Expected [answer, session_id, quote]")?;
            row.correct = answer == task.answer;
            if row.correct && sid == task.session && quote.contains(task.fact) {
                row.citation = Some((task.session, quote));
            }
        }
        tasks.insert(task.id, row);
    }

    for line in trace.lines() {
        let event: Event = serde_json::from_str(&line?)?;
        let Some(row) = tasks.get_mut(event.task.as_str()) else {
            continue;
        };
        match event.args.first().map(String::as_str) {
            Some("search") => row.cost.search += 1,
            Some("show") => {
                row.cost.show += 1;
                if let Some((session, quote)) = row.citation {
                    row.supported = row.supported || event.contains(session, quote);
                }
            }
            _ => anyhow::bail!("Invalid trace command"),
        }
        row.cost.errors += usize::from(event.code != 0);
        for text in [&event.stdout, &event.stderr] {
            row.cost.chars += text.chars().count();
            row.cost.bytes += text.len();
        }
        row.ns += u128::from(event.ns);
    }

    let mut total = Cost::default();
    for row in tasks.values_mut() {
        let cost = &mut row.cost;
        cost.ms = round_ms(row.ns as f64 / 1e6);
        total.search += cost.search;
        total.show += cost.show;
        total.errors += cost.errors;
        total.chars += cost.chars;
        total.bytes += cost.bytes;
        total.ms += cost.ms;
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
        .env("RECALL_CODEX_DIR", root.join("codex"));
    cmd
}

fn init(root: &Path, binary: &str) -> Result<()> {
    fs::create_dir(root)?;
    fs::copy(binary, root.join("recall"))?;
    let count = fixtures::seed(root)?;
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
  agent DIR TASK show --chunk ID --window 0 --verify DIGEST
  agent DIR score < answers.json

DIR は評価用ディレクトリ、TASK は問番号（1〜10）です。
Claude Code と Codex の合成21会話を使います。会話内や別の日の変更、改名、言い換えも調べます。埋め込みモデルは使いません。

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
空の入力、不正なJSON、範囲外の問番号、形式の違う回答は拒否します。省略した問は不正解で、分母は常に10問です。

結果の読み方
  correct    答えが一致した問数。
  supported  正答のうち会話IDも一致し、正解の文を含む引用全体が、その問で成功した show の
             同じ会話の一発言にある問数。検索抜粋は採点に使いません。旧版とは直接比較できません。
  search, show  失敗を含む実行回数。実行前に拒否した入力は除きます。
  errors     終了コードが非ゼロの回数。
  chars, bytes  標準出力と標準エラーの合計文字数とUTF-8バイト数。トークン数は測りません。
  ms         CLIの起動を含む実行時間の合計。並列実行も加算し、モデルの思考時間は含めません。

trace.jsonl に各回の問番号、引数、標準出力、標準エラー、終了コード、実行時間を記録します。
比較時はモデル、依頼文、ビルド設定を揃え、実行順を入れ替えて繰り返します。
固定10問の得点を実運用の正答率として扱わないでください。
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
検索の抜粋は対象や環境で候補を絞るために使い、根拠は show で確認してください。複数語は同じ発言内で照合されます。根拠が足りなければ、まず候補に出た固有名や同義語を単独で検索し、それでも不明で元の検索が10件なら --limit 20 で再検索してください。
改名が原文で分かったら、旧名で答えが見つかっても新名称だけで再検索し、同じ対象の続きか確認してください。
特定のやり取りだけを確かめるときは、inspect の recall を上記のコマンドと問番号に置き換え、show 以降の引数をそのまま使ってください。
最終判断や現状を問われたとき、候補が食い違うとき、根拠が足りないときは、該当する候補ごとに show セッションID で会話全体を読み、日付と訂正・撤回を確認してください。提案と決定を区別してください。
他のファイルやコードは読まず、JSONだけで回答してください。
形式は {{"1":["答え","セッションID","根拠の一文"]}} です。
答えは単位込みの値か名詞のみ、保留は「未決定」、不明は「不明」としてください。
各問で実際に取得した原文から答えの根拠となる一文を単位も含めて句点まで正確に引用してください。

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
        let trace = BufReader::new(fs::File::open(trace)?);
        let answers =
            serde_json::from_reader(io::stdin().lock()).context("Invalid answers JSON")?;
        println!(
            "{}",
            serde_json::to_string_pretty(&score_trace(trace, &answers)?)?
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
