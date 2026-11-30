use crate::error::RecallError;
use std::borrow::Cow;

mod operator;
use operator::prepare_operator_query;

pub const MIN_TRIGRAM_TERM_CHARS: usize = 3;

use rusqlite::Connection;

#[derive(Debug, Clone, Copy)]
enum Piece<'a> {
    Phrase(&'a str),
    Word(&'a str),
}

fn scan_tokens(query: &str, stands_alone: fn(char) -> bool) -> Vec<Vec<Piece<'_>>> {
    let mut tokens: Vec<Vec<Piece<'_>>> = Vec::new();
    let mut rest = query;
    loop {
        let trimmed = rest.trim_start();
        let attached = trimmed.len() == rest.len();
        rest = trimmed;
        let Some(c) = rest.chars().next() else {
            break;
        };
        let piece = if let Some(after_quote) = rest.strip_prefix('"') {
            let end = after_quote.find('"').unwrap_or(after_quote.len());
            rest = after_quote.get(end + 1..).unwrap_or("");
            Piece::Phrase(&after_quote[..end])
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
        match tokens.last_mut() {
            Some(token) if attached => token.push(piece),
            _ => tokens.push(vec![piece]),
        }
    }
    tokens
}

fn count_in_words(token: &[Piece<'_>], paren: char) -> usize {
    token
        .iter()
        .map(|piece| match piece {
            Piece::Word(word) => word.matches(paren).count(),
            Piece::Phrase(_) => 0,
        })
        .sum()
}

fn strip_near_groups(query: &str) -> Vec<Vec<Piece<'_>>> {
    let mut tokens = Vec::new();
    let mut paren_depth: usize = 0;
    for token in scan_tokens(query, |_| false) {
        let opens_near = match token.first() {
            Some(Piece::Word(w)) => {
                let upper = w.to_ascii_uppercase();
                upper.starts_with("NEAR(") || upper.starts_with("NEAR/")
            }
            _ => false,
        };
        if opens_near {
            paren_depth += count_in_words(&token, '(');
            paren_depth = paren_depth.saturating_sub(count_in_words(&token, ')'));
            continue;
        }
        if paren_depth > 0 {
            paren_depth = paren_depth.saturating_sub(count_in_words(&token, ')'));
            continue;
        }
        tokens.push(token);
    }
    tokens
}

const FTS5_OPERATORS: &[&str] = &["AND", "OR", "NOT"];

fn is_fts5_operator(token: &str) -> bool {
    FTS5_OPERATORS
        .iter()
        .any(|op| token.eq_ignore_ascii_case(op))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MatchSegment<'a> {
    Fixed(&'a str),
    Alternatives(Vec<String>),
}

const MAX_TRIGRAM_COMBINATIONS: usize = 100;

fn trigram_match(segments: &[MatchSegment<'_>]) -> Option<String> {
    let combinations_counting_short_terms =
        segments.iter().fold(1usize, |n, segment| match segment {
            MatchSegment::Fixed(_) => n,
            MatchSegment::Alternatives(terms) => n.saturating_mul(terms.len()),
        });
    let overflow = combinations_counting_short_terms > MAX_TRIGRAM_COMBINATIONS;
    let mut parts: Vec<String> = Vec::new();
    for segment in segments {
        match segment {
            MatchSegment::Fixed(term) => parts.push(fts_quote(term)),
            MatchSegment::Alternatives(terms) if !overflow => {
                let terms = terms
                    .iter()
                    .filter(|term| term.chars().count() >= MIN_TRIGRAM_TERM_CHARS)
                    .map(|t| fts_quote(t))
                    .collect();
                parts.extend(join_group(terms, " OR "));
            }
            _ => {}
        }
    }
    (!parts.is_empty()).then(|| parts.join(" AND "))
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SanitizeError {
    #[error("search query is empty")]
    EmptyInput,
    #[error("search query contains no searchable terms")]
    NoSearchableTerms,
    #[error("fts vocab lookup failed: {0}")]
    VocabLookupFailed(String),
}

fn plain_terms(query: &str) -> Result<Vec<Piece<'_>>, SanitizeError> {
    if query.trim().is_empty() {
        return Err(SanitizeError::EmptyInput);
    }
    let mut groups = strip_near_groups(query);
    for group in &mut groups {
        if let [Piece::Word(word)] = group.as_slice() {
            let text = word
                .trim_start_matches(['^', '+', '-'])
                .trim_matches(['(', ')']);
            group[0] = if text.contains([':', '-']) {
                Piece::Phrase(text)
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
    }
    groups.retain(|g| !g.is_empty());

    let operator = |group: &[Piece<'_>]| matches!(group, [Piece::Word(w)] if is_fts5_operator(w));
    let mut terms = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        if !operator(group)
            || (i > 0
                && !operator(&groups[i - 1])
                && groups.get(i + 1).is_some_and(|right| !operator(right)))
        {
            terms.extend_from_slice(group);
        }
    }
    if terms.is_empty() {
        Err(SanitizeError::NoSearchableTerms)
    } else {
        Ok(terms)
    }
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
    let mut prev: Option<Script> = None;
    for c in query.chars() {
        if c == '"' {
            in_quotes = !in_quotes;
            out.push(c);
            prev = None;
            continue;
        }
        if in_quotes {
            out.push(c);
            continue;
        }
        let cur = classify_script(c);
        if cur != Script::Other
            && let Some(p) = prev
            && p != cur
        {
            out.push(' ');
        }
        out.push(c);
        prev = (cur != Script::Other).then_some(cur);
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
    if let Some(operator) =
        prepare_operator_query(query).map_err(|e| RecallError::QuerySyntax(e.to_string()))?
    {
        if operator.embed_text.is_empty() {
            tracing::debug!(target: "recall::search", %query, "operator query holds no term");
            return Ok(None);
        }
        return Ok(Some(operator));
    }
    match prepare_match_query(conn, query) {
        Ok(fts) => Ok(Some(KeywordQuery {
            match_query: fts,
            not_operands: Vec::new(),
            embed_text: query.into(),
        })),
        Err(SanitizeError::EmptyInput | SanitizeError::NoSearchableTerms) => {
            tracing::debug!(target: "recall::search", %query, "query produced no searchable terms");
            Ok(None)
        }
        Err(e @ SanitizeError::VocabLookupFailed(_)) => Err(e.into()),
    }
}

fn prepare_match_query(conn: &Connection, query: &str) -> Result<Option<String>, SanitizeError> {
    let segmented = segment_script_boundaries(query);
    let keeps_a_trigram_anchor = segmented
        .split_whitespace()
        .any(|t| t.chars().count() >= MIN_TRIGRAM_TERM_CHARS);
    let fts_input = if keeps_a_trigram_anchor {
        segmented.as_str()
    } else {
        query
    };
    let terms = plain_terms(fts_input)?;
    expand_short_terms(conn, &terms)
}

fn join_group(mut parts: Vec<String>, separator: &str) -> Option<String> {
    match parts.len() {
        0 => None,
        1 => parts.pop(),
        _ => Some(format!("({})", parts.join(separator))),
    }
}

// why-not: a LIKE prefix makes fts5vocab read every term, while a range on `term` narrows its scan.
const VOCAB_LOOKUP_SQL: &str = "SELECT term FROM messages_vocab \
     WHERE term >= ?1 AND term < ?2 \
     ORDER BY cnt DESC, term LIMIT 25";

fn expand_short_terms(
    conn: &Connection,
    pieces: &[Piece<'_>],
) -> Result<Option<String>, SanitizeError> {
    let mut stmt = conn
        .prepare_cached(VOCAB_LOOKUP_SQL)
        .map_err(|e| SanitizeError::VocabLookupFailed(e.to_string()))?;

    let has_trigram_anchor = pieces.iter().any(|piece| match piece {
        Piece::Word(text) | Piece::Phrase(text) => text.chars().count() >= MIN_TRIGRAM_TERM_CHARS,
    });
    let mut parts = Vec::new();
    for &piece in pieces {
        let token = match piece {
            Piece::Phrase(text) | Piece::Word(text)
                if text.chars().count() >= MIN_TRIGRAM_TERM_CHARS =>
            {
                parts.push(MatchSegment::Fixed(text));
                continue;
            }
            Piece::Phrase(_) => continue,
            Piece::Word(word) => word,
        };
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
            .query_map([&prefix, &bound], |row| row.get::<_, String>(0))
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>())
            .map_err(|e| SanitizeError::VocabLookupFailed(e.to_string()))?;
        if !terms.is_empty() {
            parts.push(MatchSegment::Alternatives(terms));
        }
    }
    Ok(trigram_match(&parts))
}

#[cfg(test)]
mod tests;
