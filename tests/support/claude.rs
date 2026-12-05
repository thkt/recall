pub fn question(text: &str) -> String {
    user_line(text, "2026-03-01T00:00:00Z")
}

pub fn user_line(text: &str, timestamp: &str) -> String {
    serde_json::json!({"type":"user", "cwd":"/proj", "message":{"role":"user","content":text}, "timestamp":timestamp}).to_string()
}

pub struct ExpectedHit<'a> {
    pub id: &'a str,
    pub slug: &'a str,
    pub chunk: Option<i64>,
    pub date: &'a str,
    pub timestamp: i64,
}

pub fn search_results<'a>(
    project: &str,
    excerpt: &str,
    rows: impl IntoIterator<Item = ExpectedHit<'a>>,
) -> (serde_json::Value, String) {
    let path = format!("/{project}");
    let mut results = Vec::new();
    let mut body = String::new();
    for ExpectedHit {
        id,
        slug,
        chunk,
        date,
        timestamp,
    } in rows
    {
        let mut inspect = format!("recall show {id}");
        if let Some(chunk) = chunk {
            inspect.push_str(&format!(" --chunk {chunk} --window 3"));
        }
        results.push(serde_json::json!({
            "chunk":chunk, "excerpt":excerpt, "inspect":inspect, "project":path,
            "session_id":id, "slug":slug, "source":"claude", "timestamp":timestamp,
        }));
        let rank = results.len();
        body.push_str(&format!(
            "[{rank}] {date} | {slug} | {project} [claude]\n    {path}\n    ID: {id}\n"
        ));
        if !excerpt.is_empty() {
            body.push_str(&format!("    > {excerpt}\n"));
        }
        body.push_str(&format!("    inspect: {inspect}\n\n"));
    }
    let text = if results.is_empty() {
        "No matching sessions found.\n".to_owned()
    } else {
        format!("Found {} sessions:\n\n{body}", results.len())
    };
    (serde_json::json!({"results": results}), text)
}
