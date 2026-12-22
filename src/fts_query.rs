use crate::error::RecallError;
use itertools::Itertools;
use std::{borrow::Cow, cmp::Reverse, iter};

mod operator;
use operator::Node;

pub(crate) fn has_trigram(text: &str) -> bool {
    text.chars().nth(2).is_some()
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

fn starts_near(word: &str) -> bool {
    word.get(..5).is_some_and(|prefix| {
        prefix.eq_ignore_ascii_case("NEAR(") || prefix.eq_ignore_ascii_case("NEAR/")
    })
}

fn plain_terms(query: &str) -> Vec<Piece<'_>> {
    let mut scanned = scan_pieces(query, |_| false).peekable();
    let mut group = Vec::new();
    let mut terms = Vec::new();
    let mut near_depth: usize = 0;
    while let Some((_, first)) = scanned.next() {
        group.clear();
        group.push(first);
        while let Some((_, next)) = scanned.next_if(|(attached, _)| *attached) {
            group.push(next);
        }
        let near = matches!(first, Piece::Word(word) if starts_near(word));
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
        for piece in group.iter().copied() {
            match piece {
                Piece::Word(word) => {
                    let word = word
                        .trim_start_matches(['^', '+', '-'])
                        .trim_matches(['(', ')']);
                    if !word.is_empty() {
                        terms.push(Piece::Word(word));
                    }
                }
                Piece::Literal("") => {}
                literal => terms.push(literal),
            }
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

pub(crate) fn is_word(text: &str) -> bool {
    text.chars().all(|c| classify_script(c) != Script::Other)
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

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum KeywordQuery {
    Fts(String),
    Filter {
        ranked: Option<String>,
        terms: Vec<String>,
        clauses: Vec<Vec<String>>,
        predicate: String,
        params: Vec<String>,
    },
}

impl KeywordQuery {
    pub fn literal(text: &str) -> Self {
        Node::Term(text).compile_branch()
    }

    pub fn snippet_query(&self) -> Cow<'_, str> {
        match self {
            Self::Fts(expr)
            | Self::Filter {
                ranked: Some(expr), ..
            } => Cow::Borrowed(expr),
            Self::Filter { terms, .. } => Cow::Owned(
                terms
                    .iter()
                    .filter(|term| has_trigram(term))
                    .map(|term| fts_quote(term))
                    .join(" OR "),
            ),
        }
    }
}

fn normalized_terms<'a>(query: &'a str, segmented: &'a str) -> impl Iterator<Item = &'a str> {
    let input = if segmented.split_whitespace().any(has_trigram) {
        segmented
    } else {
        query
    };
    let mut terms = plain_terms(input);
    let anchored = terms
        .iter()
        .any(|&piece| matches!(piece, Piece::Word(s) | Piece::Literal(s) if has_trigram(s)));
    terms.retain(|piece| match piece {
        Piece::Literal(_) => true,
        Piece::Word(s) => {
            !(anchored
                && !has_trigram(s)
                && s.chars().all(|c| classify_script(c) == Script::Hiragana))
        }
    });
    terms.into_iter().map(|piece| match piece {
        Piece::Literal(s) | Piece::Word(s) => s,
    })
}

const MAX_WORDS: usize = 16;

fn distinct_terms<'a>(text: &'a str, segmented: &'a str) -> Vec<&'a str> {
    normalized_terms(text, segmented)
        .unique_by(|word| word.to_ascii_lowercase())
        .take(MAX_WORDS + 1)
        .collect()
}

fn has_operator(query: &str) -> bool {
    scan_pieces(query, |c| matches!(c, '(' | ')'))
        .any(|(_, piece)| matches!(piece, Piece::Word(word) if FTS5_OPERATORS.contains(&word)))
}

pub enum Query<'a> {
    Files,
    Empty,
    Turn(Vec<KeywordQuery>),
    Text {
        keyword: Vec<KeywordQuery>,
        semantic: Option<&'a str>,
    },
}

impl<'a> Query<'a> {
    pub(crate) fn turn(text: &str) -> Result<Query<'static>, RecallError> {
        let segmented = segment_script_boundaries(text);
        let mut words = distinct_terms(text, &segmented);
        if text.contains('"')
            || has_operator(text)
            || segmented.split_whitespace().any(starts_near)
            || !(2..=MAX_WORDS).contains(&words.len())
        {
            return Err(RecallError::Usage(
                "--turn requires 2–16 distinct plain terms without quotes, Boolean operators or NEAR expressions"
                    .into(),
            ));
        }
        words.sort_unstable_by_key(|word| Reverse(word.chars().count()));
        Ok(Query::Turn(
            words.into_iter().map(KeywordQuery::literal).collect(),
        ))
    }

    pub(super) fn partial(text: &str) -> Option<Vec<KeywordQuery>> {
        let segmented = segment_script_boundaries(text);
        let words = distinct_terms(text, &segmented);
        if !(3..=MAX_WORDS).contains(&words.len())
            || words.iter().filter(|word| has_trigram(word)).count() < 2
        {
            return None;
        }
        let required = words.len() - 1;
        let alternatives = words
            .into_iter()
            .map(Node::Term)
            .combinations(required)
            .map(Node::and)
            .collect();
        Some(Node::Group(operator::Junction::Or, alternatives).compile())
    }

    pub fn parse(input: Option<&'a str>) -> Result<Self, RecallError> {
        let Some(query) = input else {
            return Ok(Self::Files);
        };
        if has_operator(query) {
            let pieces = scan_pieces(query, |c| matches!(c, '(' | ')')).map(|(_, piece)| piece);
            return Ok(match operator::parse(pieces)? {
                Some(node) => Self::Text {
                    keyword: node.compile(),
                    semantic: None,
                },
                None => Self::Empty,
            });
        }
        let segmented = segment_script_boundaries(query);
        let nodes = normalized_terms(query, &segmented)
            .map(Node::Term)
            .collect_vec();
        if nodes.is_empty() {
            return Ok(Self::Empty);
        }
        Ok(Self::Text {
            keyword: Node::and(nodes).compile(),
            semantic: (!query.contains('"')).then_some(query),
        })
    }
}

#[cfg(test)]
mod tests;
