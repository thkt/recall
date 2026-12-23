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
    pub timestamp: i64,
}

pub fn search_results<'a>(
    project: &str,
    excerpt: &str,
    rows: impl IntoIterator<Item = ExpectedHit<'a>>,
) -> serde_json::Value {
    let path = format!("/{project}");
    let mut results = Vec::new();
    for ExpectedHit {
        id,
        slug,
        chunk,
        timestamp,
    } in rows
    {
        let inspect = format!("recall show {id}");
        results.push(serde_json::json!({
            "chunk":chunk, "excerpt":excerpt, "inspect":inspect, "project":path,
            "session_id":id, "slug":slug, "source":"claude", "timestamp":timestamp,
        }));
    }
    serde_json::json!({"results": results})
}
