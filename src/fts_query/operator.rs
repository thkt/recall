use crate::error::RecallError;
use itertools::Itertools;
use std::iter::Peekable;

use super::{
    FTS5_OPERATORS, KeywordQuery, MIN_TRIGRAM_TERM_CHARS, Piece, fts_quote, has_trigram,
    join_group, scan_pieces,
};

#[derive(Clone, Copy)]
enum Junction {
    And,
    Or,
}

enum Node<'q> {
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
            items.push(item);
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
            operands.extend(self.primary()?);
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Required,
    Alternative,
    Excluded,
}

impl Node<'_> {
    fn render(
        &self,
        scope: Scope,
        query: &mut KeywordQuery,
    ) -> Result<Option<String>, RecallError> {
        match self {
            Self::Term(text) => {
                if scope != Scope::Excluded {
                    let text_out = query.embed_text.to_mut();
                    if !text_out.is_empty() {
                        text_out.push(' ');
                    }
                    text_out.push_str(text);
                }
                Ok(has_trigram(text).then(|| fts_quote(text)))
            }
            Self::Group(junction, nodes) => {
                let (separator, branch) = match (junction, scope) {
                    (Junction::And, _) => (" AND ", scope),
                    (Junction::Or, Scope::Required) => (" OR ", Scope::Alternative),
                    (Junction::Or, _) => (" OR ", scope),
                };
                Self::render_all(nodes, branch, query)
                    .process_results(|parts| join_group(parts, separator))
            }
            Self::Not(operands) => {
                let (left, excluded) = operands.split_first().expect("NOT has a left operand");
                let Some(left) = left.render(scope, query)? else {
                    return Err(RecallError::QuerySyntax(format!(
                        "NOT needs a left term of at least {MIN_TRIGRAM_TERM_CHARS} characters"
                    )));
                };
                let rights: Vec<_> =
                    Self::render_all(excluded, Scope::Excluded, query).try_collect()?;
                let mut rendered = "(".repeat(rights.len());
                rendered.push_str(&left);
                for right in &rights {
                    rendered.push_str(" NOT ");
                    rendered.push_str(right);
                    rendered.push(')');
                }
                if scope == Scope::Required {
                    query.not_operands.extend(rights);
                }
                Ok(Some(rendered))
            }
        }
    }

    fn render_all(
        nodes: &[Self],
        scope: Scope,
        query: &mut KeywordQuery,
    ) -> impl Iterator<Item = Result<String, RecallError>> {
        nodes
            .iter()
            .filter_map(move |node| node.render(scope, query).transpose())
    }
}

pub fn prepare_operator_query(query: &str) -> Result<Option<KeywordQuery<'static>>, RecallError> {
    let pieces = scan_pieces(query, |c| matches!(c, '(' | ')')).map(|(_, piece)| piece);
    if !pieces
        .clone()
        .any(|piece| matches!(piece, Piece::Word(word) if FTS5_OPERATORS.contains(&word)))
    {
        return Ok(None);
    }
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
    let mut plan = KeywordQuery::default();
    if let Some(tree) = parser.list(Junction::Or)? {
        plan.match_query = tree.render(Scope::Required, &mut plan)?;
    }
    Ok(Some(plan))
}

#[cfg(test)]
#[path = "operator_tests.rs"]
mod tests;
