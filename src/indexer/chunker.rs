use crate::parser::{Message, Role};

#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct QAChunk {
    pub content: String,
    pub src_rowid_lo: i64,
    pub src_rowid_hi: i64,
}

const MAX_CHUNK_BYTES: usize = 16_000;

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
        let joined;
        let answer = match &turn[1..] {
            [] => "",
            [(_, message)] => &message.text,
            answers => {
                joined = answers
                    .iter()
                    .map(|(_, message)| message.text.as_str())
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                &joined
            }
        };
        let mut append = |mut text: &str, prefix: &str| {
            let separator = if prefix.is_empty() { "" } else { "\n" };
            let limit = MAX_CHUNK_BYTES - prefix.len() - separator.len();
            while !text.is_empty() {
                let (part, rest) = text.split_at(find_split_boundary(text, limit));
                chunks.push(QAChunk {
                    content: [prefix, separator, part].concat(),
                    src_rowid_lo: *lo,
                    src_rowid_hi: turn[turn.len() - 1].0,
                });
                text = rest.trim_start_matches('\n');
            }
        };
        let available = MAX_CHUNK_BYTES.saturating_sub(question.text.len() + 1);
        if !answer.is_empty() && (answer.len() <= available || available >= 4) {
            append(answer, &question.text);
            continue;
        }
        append(&question.text, "");
        append(answer, "");
    }
    chunks
}

#[cfg(test)]
mod tests;
