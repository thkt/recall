use crate::parser::{Message, Role};

#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct QAChunk {
    pub content: String,
    pub src_rowid_lo: i64,
    pub src_rowid_hi: i64,
}

const MAX_CHUNK_BYTES: usize = 16_000;

fn split_text(text: &str, max_body_bytes: usize, prefix: &str) -> Vec<String> {
    if text.len() <= max_body_bytes {
        return vec![format!("{prefix}{text}")];
    }
    let mut chunks = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        let split_at = find_split_boundary(remaining, max_body_bytes);
        chunks.push(format!("{prefix}{}", &remaining[..split_at]));
        remaining = &remaining[split_at..];
        remaining = remaining.trim_start_matches('\n');
    }
    chunks
}

fn build_content(question: &str, answer: &str) -> Vec<String> {
    if answer.is_empty() {
        return split_text(question, MAX_CHUNK_BYTES, "");
    }
    let header = format!("{question}\n");
    let available = MAX_CHUNK_BYTES.saturating_sub(header.len());
    if answer.len() <= available || available >= 4 {
        return split_text(answer, available, &header);
    }
    let mut chunks = split_text(question, MAX_CHUNK_BYTES, "");
    chunks.extend(split_text(answer, MAX_CHUNK_BYTES, ""));
    chunks
}

fn find_split_boundary(text: &str, max_bytes: usize) -> usize {
    if text.len() <= max_bytes {
        return text.len();
    }
    let end = text.floor_char_boundary(max_bytes);
    if let Some(pos) = text[..end].rfind("\n\n") {
        return pos + 2;
    }
    match text[..end].rfind('\n') {
        Some(pos) => pos + 1,
        None => end,
    }
}

pub(crate) fn chunk_messages(messages: &[(i64, Message)]) -> Vec<QAChunk> {
    let mut chunks = Vec::new();
    for turn in messages.chunk_by(|_, next| next.1.role == Role::Assistant) {
        let (lo, question) = &turn[0];
        if question.role != Role::User || question.text.is_empty() {
            continue;
        }
        let answer = turn[1..]
            .iter()
            .map(|(_, message)| message.text.as_str())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        let hi = turn[turn.len() - 1].0;
        for content in build_content(&question.text, &answer) {
            chunks.push(QAChunk {
                content,
                src_rowid_lo: *lo,
                src_rowid_hi: hi,
            });
        }
    }
    chunks
}

#[cfg(test)]
mod tests;
