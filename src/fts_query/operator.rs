use super::{FTS5_OPERATORS, KeywordQuery, Piece, fts_quote, has_trigram};
use crate::error::RecallError;
use crate::search::filter::escape_like;
use itertools::Itertools;
use std::iter::Peekable;

#[derive(Clone, Copy)]
pub(super) enum Junction {
    And,
    Or,
}

#[derive(Clone)]
pub(super) enum Node<'q> {
    Term(&'q str),
    Group(Junction, Vec<Node<'q>>),
    Not(Vec<Node<'q>>),
}

fn group<T>(mut items: Vec<T>, join: impl FnOnce(Vec<T>) -> T) -> Option<T> {
    if items.len() > 1 {
        Some(join(items))
    } else {
        items.pop()
    }
}

const MAX_PAREN_DEPTH: usize = 32;

struct Parser<I: Iterator> {
    tokens: Peekable<I>,
    depth: usize,
}

impl<'q, I: Iterator<Item = Piece<'q>>> Parser<I> {
    fn list(&mut self, junction: Junction) -> Result<Option<Node<'q>>, RecallError> {
        let separator = Piece::Word(match junction {
            Junction::Or => "OR",
            Junction::And => "AND",
        });
        let mut items = Vec::new();
        loop {
            if self.tokens.next_if_eq(&separator).is_some() {
                continue;
            }
            let item = match junction {
                Junction::Or => self.list(Junction::And)?,
                Junction::And => self.not()?,
            };
            let Some(item) = item else { break };
            match (junction, item) {
                (Junction::And, Node::Group(Junction::And, nested))
                | (Junction::Or, Node::Group(Junction::Or, nested)) => items.extend(nested),
                (_, item) => items.push(item),
            }
        }
        Ok(group(items, |nodes| Node::Group(junction, nodes)))
    }

    fn not(&mut self) -> Result<Option<Node<'q>>, RecallError> {
        let left = self.primary()?;
        let not = Piece::Word("NOT");
        if self.tokens.peek() != Some(&not) {
            return Ok(left);
        }
        let left =
            left.ok_or_else(|| RecallError::QuerySyntax("NOT needs a term on its left".into()))?;
        let mut operands = vec![left];
        while self.tokens.next_if_eq(&not).is_some() {
            operands.push(
                self.primary()?.ok_or_else(|| {
                    RecallError::QuerySyntax("NOT needs a term on its right".into())
                })?,
            );
        }
        Ok(group(operands, Node::Not))
    }

    fn primary(&mut self) -> Result<Option<Node<'q>>, RecallError> {
        loop {
            match self
                .tokens
                .next_if(|t| matches!(t, Piece::Literal(_) | Piece::Word("(")))
            {
                Some(Piece::Literal(text)) => return Ok(Some(Node::Term(text))),
                Some(Piece::Word("(")) => {
                    if self.depth == MAX_PAREN_DEPTH {
                        return Err(RecallError::QuerySyntax(format!(
                            "parentheses nest deeper than {MAX_PAREN_DEPTH} levels"
                        )));
                    }
                    self.depth += 1;
                    let inner = self.list(Junction::Or)?;
                    self.depth -= 1;
                    self.tokens.next_if_eq(&Piece::Word(")"));
                    if inner.is_some() {
                        return Ok(inner);
                    }
                }
                _ => return Ok(None),
            }
        }
    }
}

impl Node<'_> {
    pub(super) fn and(nodes: Vec<Self>) -> Self {
        group(nodes, |nodes| Self::Group(Junction::And, nodes)).unwrap()
    }

    fn needs_scan(&self) -> bool {
        match self {
            Self::Term(s) => !has_trigram(s),
            Self::Group(_, nodes) | Self::Not(nodes) => nodes.iter().any(Self::needs_scan),
        }
    }

    fn is_positive_fts(&self) -> bool {
        match self {
            Self::Term(text) => has_trigram(text),
            Self::Group(_, nodes) => nodes.iter().all(Self::is_positive_fts),
            Self::Not(_) => false,
        }
    }

    fn ranked_terms(&self, terms: &mut Vec<String>) -> Option<String> {
        match self {
            Self::Term(text) => {
                terms.push(text.to_ascii_lowercase());
                has_trigram(text).then(|| fts_quote(text))
            }
            Self::Not(nodes) => nodes[0].ranked_terms(terms),
            Self::Group(Junction::Or, nodes)
                if nodes.iter().any(|n| !matches!(n, Self::Term(_))) =>
            {
                self.is_positive_fts().then(|| self.render(None))
            }
            Self::Group(junction, nodes) => {
                let parts: Vec<_> = nodes.iter().filter_map(|n| n.ranked_terms(terms)).collect();
                let separator = match junction {
                    Junction::And => " AND ",
                    Junction::Or if parts.len() == nodes.len() => " OR ",
                    Junction::Or => return None,
                };
                group(parts, |parts| format!("({})", parts.join(separator)))
            }
        }
    }

    fn alternatives(&self) -> Option<Vec<Self>> {
        let (nodes, index, choices) = match self {
            Self::Term(_) => return None,
            Self::Group(Junction::Or, nodes) => {
                if nodes.iter().all(|n| matches!(n, Self::Term(_))) {
                    return None;
                }
                let mut choices = Vec::new();
                for node in nodes {
                    match node.alternatives() {
                        Some(inner) => choices.extend(inner),
                        None => choices.push(node.clone()),
                    }
                }
                return Some(choices);
            }
            Self::Not(nodes) => (nodes, 0, nodes[0].alternatives()?),
            Self::Group(Junction::And, nodes) => nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| !node.is_positive_fts())
                .find_map(|(i, node)| Some((nodes, i, node.alternatives()?)))?,
        };
        let mut branches = Vec::with_capacity(choices.len());
        for choice in choices {
            let mut parts = nodes[..index].to_vec();
            parts.push(choice);
            parts.extend_from_slice(&nodes[index + 1..]);
            branches.push(if matches!(self, Self::Not(_)) {
                Self::Not(parts)
            } else {
                Self::and(parts)
            });
        }
        Some(branches)
    }

    pub(super) fn compile(self) -> Vec<KeywordQuery> {
        if !self.needs_scan() {
            return vec![KeywordQuery::Fts(self.render(None))];
        }
        self.alternatives()
            .unwrap_or_else(|| vec![self])
            .into_iter()
            .map(Self::compile_branch)
            .collect()
    }

    pub(super) fn compile_branch(self) -> KeywordQuery {
        let mut terms = Vec::new();
        let ranked = self.ranked_terms(&mut terms);
        let mut params = Vec::new();
        let mut filters = Vec::new();
        self.collect_filters(&mut filters, &mut params);
        if filters.is_empty() {
            return KeywordQuery::Fts(ranked.unwrap());
        }
        if ranked.is_some() {
            filters.push("text MATCH ?".into());
        }
        KeywordQuery::Filter {
            ranked,
            terms,
            clauses: self.clauses(),
            predicate: filters.join(" AND "),
            params,
        }
    }

    fn clauses(&self) -> Vec<Vec<String>> {
        match self {
            Self::Term(text) => vec![vec![(*text).to_owned()]],
            Self::Group(Junction::And, nodes) => nodes.iter().flat_map(Self::clauses).collect(),
            Self::Group(Junction::Or, nodes) => {
                vec![
                    nodes
                        .iter()
                        .flat_map(|n| n.clauses().swap_remove(0))
                        .collect(),
                ]
            }
            Self::Not(nodes) => nodes[0].clauses(),
        }
    }

    fn collect_filters(&self, filters: &mut Vec<String>, params: &mut Vec<String>) {
        match self {
            Self::Group(Junction::And, nodes) => {
                for node in nodes {
                    node.collect_filters(filters, params);
                }
            }
            Self::Not(nodes) => {
                nodes[0].collect_filters(filters, params);
                for node in &nodes[1..] {
                    filters.push(format!("NOT ({})", node.render(Some(params))));
                }
            }
            _ if self.is_positive_fts() => {}
            _ => filters.push(self.render(Some(params))),
        }
    }

    fn render(&self, mut params: Option<&mut Vec<String>>) -> String {
        let (nodes, separator) = match self {
            Self::Term(text) => {
                let Some(params) = params else {
                    return fts_quote(text);
                };
                if has_trigram(text) {
                    params.push(fts_quote(text));
                    return "rowid IN (SELECT rowid FROM messages WHERE text MATCH ?)".into();
                }
                if text.contains(|c: char| c.is_ascii_alphabetic()) {
                    params.push(format!("%{}%", escape_like(text)));
                    return "text LIKE ? ESCAPE '\\'".into();
                }
                params.push((*text).to_owned());
                return "instr(CAST(text AS BLOB), CAST(? AS BLOB)) > 0".into();
            }
            Self::Group(Junction::And, nodes) => (nodes, " AND "),
            Self::Group(Junction::Or, nodes) => (nodes, " OR "),
            Self::Not(nodes) if params.is_some() => (nodes, " AND NOT "),
            Self::Not(nodes) => {
                let mut out = "(".repeat(nodes.len() - 1);
                out.push_str(&nodes[0].render(None));
                for node in &nodes[1..] {
                    out.push_str(" NOT ");
                    out.push_str(&node.render(None));
                    out.push(')');
                }
                return out;
            }
        };
        let parts = nodes
            .iter()
            .map(|node| node.render(params.as_deref_mut()))
            .join(separator);
        format!("({parts})")
    }
}

pub(super) fn parse<'a>(
    pieces: impl Iterator<Item = Piece<'a>>,
) -> Result<Option<Node<'a>>, RecallError> {
    let mut depth = 0usize;
    let tokens = pieces.filter_map(move |piece| {
        match piece {
            Piece::Word("(") => depth += 1,
            Piece::Word(")") => depth = depth.checked_sub(1)?,
            Piece::Word(word) if !FTS5_OPERATORS.contains(&word) => {
                let term = word.trim_start_matches(['^', '+', '-']);
                return (!term.is_empty()).then_some(Piece::Literal(term));
            }
            Piece::Literal("") => return None,
            _ => {}
        }
        Some(piece)
    });
    let mut parser = Parser {
        tokens: tokens.peekable(),
        depth: 0,
    };
    parser.list(Junction::Or)
}
