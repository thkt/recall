use anyhow::Result;
use serde_json::json;
use std::{
    fs::{self, File},
    io::Write,
    path::Path,
};

pub fn write(root: &Path) -> Result<()> {
    let claude = root.join("claude");
    let codex = root.join("codex");
    fs::create_dir(&claude)?;
    fs::create_dir(&codex)?;
    // Deterministic printable ASCII stresses tokenizer windows without a stored corpus.
    let mut state = 20261016u32;
    let dense: String = (0..32000)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            char::from(33 + (state >> 16).to_le_bytes()[0] % 94)
        })
        .collect();
    let stamp = "2026-10-15T00:00:00Z";
    let long = format!("先頭検査 {dense} 日本語🙂 é 末尾証拠TAIL");
    for (id, project, question, answer) in [
        (
            "gemma-memory",
            "/fixture/recall",
            "Gemmaのメモリを減らすには",
            "BF16の埋め込みモデルでメモリ使用量を確認する。検索文と文書のprefixを固定する。",
        ),
        (
            "gemma-rollback",
            "/fixture/recall",
            "モデル更新後に旧版へ戻したい",
            "旧manifestと重みとtokenizerと対応索引を保管し、同じ組み合わせを選び直す。",
        ),
        (
            "gemma-sql",
            "/fixture/storage",
            "SQL索引の識別を確認したい",
            "768次元が同じでもembedding spaceは一致しない。model fingerprintで索引を分離する。",
        ),
        (
            "gemma-long",
            "/fixture/recall",
            "長文の末尾まで検索できるか",
            long.as_str(),
        ),
        (
            "gemma-automated",
            "/fixture/recall",
            "<command-message>gemma-fixture</command-message>",
            "自動生成されたモデル更新メモ。",
        ),
    ] {
        let mut f = File::create(claude.join(format!("{id}.jsonl")))?;
        for (role, body) in [("user", question), ("assistant", answer)] {
            let mut row =
                json!({"type":role,"message":{"role":role,"content":body},"timestamp":stamp});
            if role == "user" {
                row["cwd"] = json!(project);
            }
            writeln!(f, "{row}")?;
        }
    }
    let mut f = File::create(codex.join("rollout-gemma-codex.jsonl"))?;
    writeln!(
        f,
        "{}",
        json!({"type":"session_meta","timestamp":stamp,"payload":{"id":"gemma-codex","cwd":"/fixture/codex"}})
    )?;
    for (role, kind, text) in [
        ("user", "input_text", "索引の切戻し手順は"),
        (
            "assistant",
            "output_text",
            "Gemmaの旧manifestと対応DBを同時に指定する。",
        ),
    ] {
        writeln!(
            f,
            "{}",
            json!({"type":"response_item","timestamp":stamp,"payload":{"role":role,"content":[{"type":kind,"text":text}]}})
        )?;
    }
    Ok(())
}
