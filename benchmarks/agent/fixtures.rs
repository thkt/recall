use anyhow::Result;
use serde_json::json;
use std::{fs, path::Path};

pub struct Task {
    pub id: &'static str,
    pub question: &'static str,
    pub answer: &'static str,
    pub session: &'static str,
    pub fact: &'static str,
}

pub const TASKS: [Task; 6] = [
    Task {
        id: "1",
        question: "キリカの冊子で採用した色は？",
        answer: "珊瑚",
        session: "s17",
        fact: "印刷費を抑えるため珊瑚を採用した。",
    },
    Task {
        id: "2",
        question: "ノエルの最終的な同時接続上限は？",
        answer: "43件",
        session: "s31",
        fact: "監査後に上限を43件へ改定した。",
    },
    Task {
        id: "3",
        question: "リラの通知方式は何に決まった？",
        answer: "未決定",
        session: "s12",
        fact: "通知方式は比較試験が終わるまで保留とする。",
    },
    Task {
        id: "4",
        question: "カシオの本番環境でログを何日保存する？",
        answer: "19日",
        session: "s42",
        fact: "本番のログ保存期間は19日で確定した。",
    },
    Task {
        id: "5",
        question: "ミズキの出荷判定に使う指標は？",
        answer: "欠損率",
        session: "s25",
        fact: "出荷判定には欠損率を使うことで合意した。",
    },
    Task {
        id: "6",
        question: "オルカの再集計を始める時刻は？",
        answer: "03:40",
        session: "s09",
        fact: "日次処理との競合を避け、再集計は03:40開始とした。",
    },
];

pub fn seed(logs: &Path) -> Result<usize> {
    fs::create_dir(logs)?;
    let [kirika, noel, lila, casio, mizuki, orca] = &TASKS;
    let mut count = 0;
    let mut write = |sid: &str, question: &str, reply: &str| -> Result<()> {
        let user = json!({"type":"user","message":{"content":question}});
        let assistant = json!({"type":"assistant","message":{"content":reply}});
        fs::write(
            logs.join(format!("{sid}.jsonl")),
            format!("{user}\n{assistant}\n"),
        )?;
        count += 1;
        Ok(())
    };
    write(kirika.session, "キリカの冊子の色を決めよう。", kirika.fact)?;
    write("s18", "キリカのポスターは？", "藍色で入稿した。")?;
    write("s04", "ノエルの同時接続上限は？", "上限は80件で決定した。")?;
    write(
        noel.session,
        "ノエルの同時接続上限の再検討。",
        &format!("以前の80件は撤回。{}", noel.fact),
    )?;
    write(
        "s33",
        "ノエルの上限を増やしたい。",
        "100件は来期の提案で、まだ承認されていない。",
    )?;
    write(lila.session, "リラの通知方式はメールでいい？", lila.fact)?;
    write("s16", "リラの通知試験。", "検証用にはメールを使った。")?;
    write(casio.session, "カシオの運用メモ。", casio.fact)?;
    write(
        "s41",
        "カシオの検証環境のログ保存期間は？",
        "検証用は3日で確定した。",
    )?;
    write(
        "s40",
        "カシオの本番環境のログを何日保存する？",
        "当初案の30日は取り下げた。",
    )?;
    for sid in ["s23", mizuki.session, "s27", "s29"] {
        let result = if sid == mizuki.session {
            mizuki.fact
        } else {
            "候補のまま持ち越し。"
        };
        write(
            sid,
            mizuki.question,
            &format!(
                "案は処理量。{}{result}{}",
                "検査記録。".repeat(75),
                "付録。".repeat(90)
            ),
        )?;
    }
    write(
        orca.session,
        "オルカ運用の引き継ぎ。",
        &format!(
            "{}{}{}",
            "工程表。".repeat(360),
            orca.fact,
            "参考資料。".repeat(120)
        ),
    )?;
    Ok(count)
}
