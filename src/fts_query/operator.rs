use std::iter::{Peekable, repeat_n};
use std::vec::IntoIter;

use super::{KeywordQuery, MIN_TRIGRAM_TERM_CHARS, Piece, fts_quote, join_group, scan_tokens};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct QuerySyntaxError(String);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Open,
    Close,
    And,
    Or,
    Not,
    Term(String),
}

fn tokenize_operator_query(query: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut depth: usize = 0;
    let pieces = scan_tokens(query, |c| matches!(c, '(' | ')'));
    for piece in pieces.into_iter().flatten() {
        match piece {
            Piece::Phrase("") => {}
            Piece::Phrase(text) => tokens.push(Token::Term(text.to_owned())),
            Piece::Word("(") => {
                depth += 1;
                tokens.push(Token::Open);
            }
            Piece::Word(")") => {
                if depth > 0 {
                    depth -= 1;
                    tokens.push(Token::Close);
                }
            }
            Piece::Word("AND") => tokens.push(Token::And),
            Piece::Word("OR") => tokens.push(Token::Or),
            Piece::Word("NOT") => tokens.push(Token::Not),
            Piece::Word(word) => {
                let term = word.trim_start_matches(['^', '+', '-']);
                if !term.is_empty() {
                    tokens.push(Token::Term(term.to_owned()));
                }
            }
        }
    }
    tokens.extend(repeat_n(Token::Close, depth));
    tokens
}

enum Node {
    Term(String),
    And(Vec<Node>),
    Or(Vec<Node>),
    Not(Box<Node>, Vec<Node>),
}

const MAX_PAREN_DEPTH: usize = 32;

struct Parser {
    tokens: Peekable<IntoIter<Token>>,
    depth: usize,
}

impl Parser {
    fn list(
        &mut self,
        separator: &Token,
        item: fn(&mut Self) -> Result<Option<Node>, QuerySyntaxError>,
        join: fn(Vec<Node>) -> Node,
    ) -> Result<Option<Node>, QuerySyntaxError> {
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

    fn or(&mut self) -> Result<Option<Node>, QuerySyntaxError> {
        self.list(&Token::Or, Self::and, Node::Or)
    }

    fn and(&mut self) -> Result<Option<Node>, QuerySyntaxError> {
        self.list(&Token::And, Self::not, Node::And)
    }

    fn not(&mut self) -> Result<Option<Node>, QuerySyntaxError> {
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

    fn primary(&mut self) -> Result<Option<Node>, QuerySyntaxError> {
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

impl Node {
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
    let tokens = tokenize_operator_query(query);
    if !tokens
        .iter()
        .any(|t| matches!(t, Token::And | Token::Or | Token::Not))
    {
        return Ok(None);
    }
    let mut parser = Parser {
        tokens: tokens.into_iter().peekable(),
        depth: 0,
    };
    let mut plan = KeywordQuery::default();
    if let Some(tree) = parser.or()? {
        plan.match_query = tree.render(Scope::Required, &mut plan)?;
    }
    Ok(Some(plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn operator(query: &str) -> KeywordQuery<'static> {
        prepare_operator_query(query).unwrap().unwrap()
    }

    #[test]
    fn operator_query_is_absent_without_uppercase_operators() {
        assert_eq!(prepare_operator_query("tokio and async"), Ok(None));
        assert_eq!(prepare_operator_query("\"cats AND dogs\""), Ok(None));
    }

    #[test]
    fn operator_match_expression_obeys_precedence_and_recovers_incomplete_input() {
        for (query, expected) in [
            (
                "alpha OR beta AND gamma",
                r#"("alpha" OR ("beta" AND "gamma"))"#,
            ),
            (
                "(alpha OR beta) AND gamma",
                r#"(("alpha" OR "beta") AND "gamma")"#,
            ),
            (
                "(alpha OR beta AND gamma",
                r#"("alpha" OR ("beta" AND "gamma"))"#,
            ),
            ("() ( ) alpha OR beta", r#"("alpha" OR "beta")"#),
            ("alpha AND \"beta gamma", r#"("alpha" AND "beta gamma")"#),
            ("hello OR", r#""hello""#),
            ("alpha AND zz", r#""alpha""#),
            ("alpha OR zz", r#""alpha""#),
            ("alpha NOT zz", r#""alpha""#),
            (
                "alpha NOT beta NOT zz NOT gamma",
                r#"(("alpha" NOT "beta") NOT "gamma")"#,
            ),
        ] {
            assert_eq!(
                operator(query).match_query.as_deref(),
                Some(expected),
                "{query}"
            );
        }
        assert_eq!(operator("zz AND yy").match_query, None);
    }

    #[test]
    fn operator_scope_controls_embedding_and_session_exclusions() {
        let beta = r#""beta""#;
        let gamma = r#""gamma""#;
        for (query, embedding, excluded) in [
            ("alpha NOT zz", "alpha", &[][..]),
            (
                "alpha NOT (beta OR gamma)",
                "alpha",
                &[r#"("beta" OR "gamma")"#],
            ),
            ("release AND (alpha NOT beta)", "release alpha", &[beta]),
            ("(alpha NOT beta) NOT gamma", "alpha", &[beta, gamma]),
            ("alpha NOT beta NOT zz NOT gamma", "alpha", &[beta, gamma]),
            ("zz OR (alpha NOT beta)", "zz alpha", &[]),
            ("(alpha NOT beta) OR gamma", "alpha gamma", &[]),
            (
                "alpha NOT (beta NOT gamma)",
                "alpha",
                &[r#"("beta" NOT "gamma")"#],
            ),
        ] {
            let plan = operator(query);
            assert_eq!(plan.embed_text, embedding, "{query}");
            assert_eq!(plan.not_operands, excluded, "{query}");
        }
    }

    #[test]
    fn operator_query_rejects_a_not_without_a_usable_left_side() {
        for (query, message) in [
            (
                "zz NOT beta",
                "NOT needs a left term of at least 3 characters",
            ),
            ("NOT beta", "NOT needs a term on its left"),
            ("alpha AND NOT beta", "NOT needs a term on its left"),
        ] {
            assert_eq!(
                prepare_operator_query(query).unwrap_err().to_string(),
                message,
                "query: {query:?}"
            );
        }
    }

    #[test]
    fn operator_query_renders_a_chain_of_100_000_nots_without_overflowing_the_stack() {
        let query = format!("alpha{}", " NOT beta".repeat(100_000));

        let rendered = operator(&query);

        assert_eq!(rendered.not_operands.len(), 100_000);
    }
}
