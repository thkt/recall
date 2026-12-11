use itertools::Itertools;
use std::{borrow::Cow, iter, mem};

use crate::parser::{Message, Role};

const MAX_QA_BYTES: usize = 16_000;
const FRAGMENT_BYTES: usize = 4_096;

#[derive(Clone, Copy)]
enum ChunkFormat {
    Original,
    Fragmented,
}

impl ChunkFormat {
    fn pieces(self, mut text: &str, limit: usize) -> impl Iterator<Item = &str> {
        iter::from_fn(move || {
            if text.len() <= limit {
                return (!text.is_empty()).then(|| mem::take(&mut text));
            }
            let window = &text[..text.floor_char_boundary(limit)];
            let end = match self {
                Self::Original => window
                    .rfind("\n\n")
                    .map(|i| i + 2)
                    .or_else(|| window.rfind('\n').map(|i| i + 1)),
                Self::Fragmented => window
                    .rfind('\n')
                    .filter(|&i| window[..i].chars().count() > window[i..].chars().count())
                    .map(|i| i + 1),
            }
            .unwrap_or(window.len());
            let (piece, rest) = text.split_at(end);
            text = match self {
                Self::Original => rest.trim_start_matches('\n'),
                Self::Fragmented => rest,
            };
            Some(piece)
        })
    }
}

pub(super) fn visit_chunks(
    messages: &[(i64, Message)],
    mut emit: impl FnMut(&str, i64, i64) -> anyhow::Result<()>,
) -> anyhow::Result<usize> {
    let mut count = 0;
    visit_qa_bodies(messages, |body, lo, hi| {
        for fragment in ChunkFormat::Fragmented
            .pieces(body, FRAGMENT_BYTES)
            .filter(|fragment| !fragment.trim().is_empty())
        {
            emit(fragment, lo, hi)?;
            count += 1;
        }
        Ok(())
    })?;
    Ok(count)
}

fn visit_qa_bodies(
    messages: &[(i64, Message)],
    mut emit: impl FnMut(&str, i64, i64) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for turn in messages.chunk_by(|_, next| next.1.role == Role::Assistant) {
        let (lo, question) = &turn[0];
        if question.role != Role::User || question.text.is_empty() {
            continue;
        }
        let answers = turn[1..]
            .iter()
            .map(|(_, m)| m.text.as_str())
            .filter(|s| !s.is_empty());
        let answer = match answers.at_most_one() {
            Ok(single) => Cow::Borrowed(single.unwrap_or_default()),
            Err(mut multiple) => Cow::Owned(multiple.join("\n")),
        };
        let question = question.text.as_str();
        let available = MAX_QA_BYTES.saturating_sub(question.len() + 1);
        let repeat = !answer.is_empty() && available >= answer.len().min(4);
        let (standalone, prefix) = if repeat {
            ("", question)
        } else {
            (question, "")
        };
        let hi = turn[turn.len() - 1].0;
        for (text, prefix) in [(standalone, ""), (answer.as_ref(), prefix)] {
            let limit = MAX_QA_BYTES - prefix.len() - usize::from(!prefix.is_empty());
            for part in ChunkFormat::Original.pieces(text, limit) {
                let prefixed = (!prefix.is_empty()).then(|| format!("{prefix}\n{part}"));
                emit(prefixed.as_deref().unwrap_or(part), *lo, hi)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
