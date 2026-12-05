use itertools::Itertools;
use rusqlite::Connection;
use std::{borrow::Cow, iter};

mod operator;
use operator::prepare_operator_query;

pub const MIN_TRIGRAM_TERM_CHARS: usize = 3;

fn has_trigram(text: &str) -> bool {
    text.chars().nth(MIN_TRIGRAM_TERM_CHARS - 1).is_some()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece<'a> {
    Literal(&'a str),
    Word(&'a str),
}

fn scan_pieces(
    mut rest: &str,
    stands_alone: fn(char) -> bool,
) -> impl Iterator<Item = (bool, Piece<'_>)> + Clone {
    iter::from_fn(move || {
        let trimmed = rest.trim_start();
        let attached = trimmed.len() == rest.len();
        rest = trimmed;
        let c = rest.chars().next()?;
        let piece = if let Some(after_quote) = rest.strip_prefix('"') {
            let (literal, tail) = after_quote.split_once('"').unwrap_or((after_quote, ""));
            rest = tail;
            Piece::Literal(literal)
        } else {
            let end = if stands_alone(c) {
                c.len_utf8()
            } else {
                rest.find(|c: char| c.is_whitespace() || c == '"' || stands_alone(c))
                    .unwrap_or(rest.len())
            };
            let word = &rest[..end];
            rest = &rest[end..];
            Piece::Word(word)
        };
        Some((attached, piece))
    })
}

const FTS5_OPERATORS: &[&str] = &["AND", "OR", "NOT"];

fn is_fts5_operator(token: &str) -> bool {
    FTS5_OPERATORS
        .iter()
        .any(|op| token.eq_ignore_ascii_case(op))
}

impl<'a> Piece<'a> {
    fn trigram_anchor(self) -> Option<&'a str> {
        let (Self::Literal(text) | Self::Word(text)) = self;
        has_trigram(text).then_some(text)
    }
}

const MAX_TRIGRAM_COMBINATIONS: usize = 100;

fn plain_terms(query: &str) -> Vec<Piece<'_>> {
    let mut scanned = scan_pieces(query, |_| false).peekable();
    let mut group = Vec::new();
    let mut terms = Vec::new();
    let mut near_depth: usize = 0;
    let mut after_operand = false;
    let mut pending_operator = None;
    while let Some((_, first)) = scanned.next() {
        group.clear();
        group.push(first);
        while let Some((_, next)) = scanned.next_if(|(attached, _)| *attached) {
            group.push(next);
        }
        let near = matches!(first, Piece::Word(word) if word.get(..5).is_some_and(|prefix| {
            prefix.eq_ignore_ascii_case("NEAR(") || prefix.eq_ignore_ascii_case("NEAR/")
        }));
        if near || near_depth > 0 {
            let mut closing = 0;
            for piece in &group {
                if let Piece::Word(word) = piece {
                    if near {
                        near_depth += word.matches('(').count();
                    }
                    closing += word.matches(')').count();
                }
            }
            near_depth = near_depth.saturating_sub(closing);
            continue;
        }
        if let [Piece::Word(word)] = group.as_slice() {
            let text = word
                .trim_start_matches(['^', '+', '-'])
                .trim_matches(['(', ')']);
            group[0] = if text.contains([':', '-']) {
                Piece::Literal(text)
            } else {
                Piece::Word(text)
            };
        } else {
            if let Some(Piece::Word(first)) = group.first_mut() {
                *first = first.trim_start_matches(['^', '+', '-', '(', ')']);
            }
            if let Some(Piece::Word(last)) = group.last_mut() {
                *last = last.trim_end_matches(['(', ')']);
            }
        }
        group.retain(|piece| !matches!(piece, Piece::Word("")));
        if let [Piece::Word(op)] = group.as_slice()
            && is_fts5_operator(op)
        {
            pending_operator = after_operand.then_some(Piece::Word(op));
            after_operand = false;
        } else if !group.is_empty() {
            terms.extend(pending_operator.take());
            terms.extend_from_slice(&group);
            after_operand = true;
        }
    }
    terms
}

pub fn fts_quote(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Script {
    Han,
    Hiragana,
    Katakana,
    Latin,
    Other,
}

fn classify_script(c: char) -> Script {
    match c {
        'a'..='z' | 'A'..='Z' | '0'..='9' => Script::Latin,
        '\u{3040}'..='\u{309F}' => Script::Hiragana,
        '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}' | '\u{FF66}'..='\u{FF9D}' => {
            Script::Katakana
        }
        '\u{3005}'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}' => Script::Han,
        _ => Script::Other,
    }
}

fn segment_script_boundaries(query: &str) -> String {
    let mut out = String::with_capacity(query.len() + 8);
    let mut in_quotes = false;
    let mut previous = Script::Other;
    for c in query.chars() {
        if c == '"' {
            in_quotes.toggle();
        }
        let current = if in_quotes {
            Script::Other
        } else {
            classify_script(c)
        };
        if previous != Script::Other && current != Script::Other && previous != current {
            out.push(' ');
        }
        out.push(c);
        previous = current;
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct KeywordQuery<'q> {
    pub match_query: Option<String>,
    pub not_operands: Vec<String>,
    pub embed_text: Cow<'q, str>,
}

pub(crate) fn keyword_query<'q>(
    conn: &Connection,
    query: &'q str,
) -> anyhow::Result<Option<KeywordQuery<'q>>> {
    if let Some(operator) = prepare_operator_query(query)? {
        if operator.embed_text.is_empty() {
            tracing::debug!(target: "recall::search", %query, "operator query holds no term");
            return Ok(None);
        }
        return Ok(Some(operator));
    }
    plain_query(conn, query)
}

#[derive(Debug, thiserror::Error)]
#[error("fts vocab lookup failed: {0}")]
pub(crate) struct VocabLookupError(pub(crate) rusqlite::Error);

fn plain_query<'q>(conn: &Connection, query: &'q str) -> anyhow::Result<Option<KeywordQuery<'q>>> {
    let segmented = (!query.is_ascii()).then(|| segment_script_boundaries(query));
    let input = segmented
        .as_deref()
        .filter(|text| text.split_whitespace().any(has_trigram))
        .unwrap_or(query);
    let pieces = plain_terms(input);
    if pieces.is_empty() {
        tracing::debug!(target: "recall::search", %query, "query produced no searchable terms");
        return Ok(None);
    }
    Ok(Some(KeywordQuery {
        match_query: expand_short_terms(conn, &pieces).map_err(VocabLookupError)?,
        embed_text: query.into(),
        ..Default::default()
    }))
}

fn join_group(parts: impl Iterator<Item = String>, separator: &str) -> Option<String> {
    match parts.at_most_one() {
        Ok(single) => single,
        Err(multiple) => Some(format!("({})", multiple.format(separator))),
    }
}

// why-not: a LIKE prefix makes fts5vocab read every term, while a range on `term` narrows its scan.
const VOCAB_LOOKUP_SQL: &str = "SELECT term FROM messages_vocab \
     WHERE term >= ?1 AND term < ?2 \
     ORDER BY cnt DESC, term LIMIT 25";

fn expand_short_terms(conn: &Connection, pieces: &[Piece<'_>]) -> rusqlite::Result<Option<String>> {
    let mut stmt = conn.prepare_cached(VOCAB_LOOKUP_SQL)?;

    let anchors = || pieces.iter().filter_map(|piece| piece.trigram_anchor());
    let has_trigram_anchor = anchors().next().is_some();
    let mut parts = Vec::new();
    let mut remaining = MAX_TRIGRAM_COMBINATIONS;
    for &piece in pieces {
        if let Some(text) = piece.trigram_anchor() {
            parts.push(fts_quote(text));
            continue;
        }
        let Piece::Word(token) = piece else { continue };
        if is_fts5_operator(token)
            || (has_trigram_anchor
                && token
                    .chars()
                    .all(|c| classify_script(c) == Script::Hiragana))
        {
            continue;
        }
        let prefix = token.to_ascii_lowercase();
        let bound = format!("{prefix}{}", char::MAX);
        let terms = stmt
            .query_map([&prefix, &bound], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        remaining /= terms.len().max(1);
        if remaining > 0 {
            parts.extend(join_group(
                terms
                    .into_iter()
                    .filter(|s| has_trigram(s))
                    .map(|s| fts_quote(&s)),
                " OR ",
            ));
        }
    }
    if remaining == 0 {
        parts.clear();
        parts.extend(anchors().map(fts_quote));
    }
    Ok((!parts.is_empty()).then(|| parts.join(" AND ")))
}

#[cfg(test)]
mod tests;
