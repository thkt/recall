use std::iter::Peekable;

use super::{
    FTS5_OPERATORS, KeywordQuery, MIN_TRIGRAM_TERM_CHARS, Piece, fts_quote, join_group, scan_tokens,
};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct QuerySyntaxError(String);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token<'q> {
    Open,
    Close,
    And,
    Or,
    Not,
    Term(&'q str),
}

enum Node<'q> {
    Term(&'q str),
    And(Vec<Node<'q>>),
    Or(Vec<Node<'q>>),
    Not(Box<Node<'q>>, Vec<Node<'q>>),
}

const MAX_PAREN_DEPTH: usize = 32;

struct Parser<I: Iterator> {
    tokens: Peekable<I>,
    depth: usize,
}

impl<'q, I: Iterator<Item = Token<'q>>> Parser<I> {
    fn list(
        &mut self,
        separator: &Token<'q>,
        item: fn(&mut Self) -> Result<Option<Node<'q>>, QuerySyntaxError>,
        join: fn(Vec<Node<'q>>) -> Node<'q>,
    ) -> Result<Option<Node<'q>>, QuerySyntaxError> {
        let mut items = Vec::new();
        loop {
            if self.tokens.next_if_eq(separator).is_some() {
                continue;
            }
            match item(self)? {
                Some(node) => items.push(node),
                None => break,
            }
        }
        Ok(match items.len() {
            0 => None,
            1 => items.pop(),
            _ => Some(join(items)),
        })
    }

    fn or(&mut self) -> Result<Option<Node<'q>>, QuerySyntaxError> {
        self.list(&Token::Or, Self::and, Node::Or)
    }

    fn and(&mut self) -> Result<Option<Node<'q>>, QuerySyntaxError> {
        self.list(&Token::And, Self::not, Node::And)
    }

    fn not(&mut self) -> Result<Option<Node<'q>>, QuerySyntaxError> {
        let Some(left) = self.primary()? else {
            if self.tokens.peek() == Some(&Token::Not) {
                return Err(QuerySyntaxError("NOT needs a term on its left".to_owned()));
            }
            return Ok(None);
        };
        let mut excluded = Vec::new();
        while self.tokens.next_if_eq(&Token::Not).is_some() {
            excluded.extend(self.primary()?);
        }
        Ok(Some(if excluded.is_empty() {
            left
        } else {
            Node::Not(Box::new(left), excluded)
        }))
    }

    fn primary(&mut self) -> Result<Option<Node<'q>>, QuerySyntaxError> {
        loop {
            match self
                .tokens
                .next_if(|t| matches!(t, Token::Term(_) | Token::Open))
            {
                Some(Token::Term(text)) => return Ok(Some(Node::Term(text))),
                Some(Token::Open) => {
                    if self.depth == MAX_PAREN_DEPTH {
                        return Err(QuerySyntaxError(format!(
                            "parentheses nest deeper than {MAX_PAREN_DEPTH} levels"
                        )));
                    }
                    self.depth += 1;
                    let inner = self.or()?;
                    self.depth -= 1;
                    self.tokens.next_if_eq(&Token::Close);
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
    ) -> Result<Option<String>, QuerySyntaxError> {
        match self {
            Self::Term(text) => {
                if scope != Scope::Excluded {
                    let text_out = query.embed_text.to_mut();
                    if !text_out.is_empty() {
                        text_out.push(' ');
                    }
                    text_out.push_str(text);
                }
                Ok((text.chars().count() >= MIN_TRIGRAM_TERM_CHARS).then(|| fts_quote(text)))
            }
            Self::And(nodes) => Ok(join_group(Self::render_all(nodes, scope, query)?, " AND ")),
            Self::Or(nodes) => {
                let branch = if scope == Scope::Required {
                    Scope::Alternative
                } else {
                    scope
                };
                Ok(join_group(Self::render_all(nodes, branch, query)?, " OR "))
            }
            Self::Not(left, excluded) => {
                let Some(left) = left.render(scope, query)? else {
                    return Err(QuerySyntaxError(format!(
                        "NOT needs a left term of at least {MIN_TRIGRAM_TERM_CHARS} characters"
                    )));
                };
                let rights = Self::render_all(excluded, Scope::Excluded, query)?;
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
    ) -> Result<Vec<String>, QuerySyntaxError> {
        let mut parts = Vec::new();
        for node in nodes {
            parts.extend(node.render(scope, query)?);
        }
        Ok(parts)
    }
}

pub fn prepare_operator_query(
    query: &str,
) -> Result<Option<KeywordQuery<'static>>, QuerySyntaxError> {
    let pieces = scan_tokens(query, |c| matches!(c, '(' | ')'));
    if !pieces
        .iter()
        .flatten()
        .any(|piece| matches!(piece, Piece::Word(word) if FTS5_OPERATORS.contains(word)))
    {
        return Ok(None);
    }
    let mut depth = 0usize;
    let tokens = pieces.into_iter().flatten().filter_map(move |piece| {
        let token = match piece {
            Piece::Word("(") => {
                depth += 1;
                Token::Open
            }
            Piece::Word(")") => {
                depth = depth.checked_sub(1)?;
                Token::Close
            }
            Piece::Word("AND") => Token::And,
            Piece::Word("OR") => Token::Or,
            Piece::Word("NOT") => Token::Not,
            Piece::Word(word) => Token::Term(word.trim_start_matches(['^', '+', '-'])),
            Piece::Phrase(text) => Token::Term(text),
        };
        (token != Token::Term("")).then_some(token)
    });
    let mut parser = Parser {
        tokens: tokens.peekable(),
        depth: 0,
    };
    let mut plan = KeywordQuery::default();
    if let Some(tree) = parser.or()? {
        plan.match_query = tree.render(Scope::Required, &mut plan)?;
    }
    Ok(Some(plan))
}

#[cfg(test)]
#[path = "operator_tests.rs"]
mod tests;
