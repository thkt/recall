use rusqlite::types::Value;

use super::{CurrentSession, SearchOptions};
use crate::date::MS_PER_DAY;

pub(super) fn anon_placeholders(n: usize) -> String {
    vec!["?"; n].join(",")
}

fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

pub(crate) fn like_prefix(s: &str) -> String {
    format!("{}%", escape_like(s))
}

#[derive(Clone, Copy)]
pub(super) enum Scope {
    Results,
    ExcludedAutomated,
}

pub(super) struct FilteredSessions {
    pub(super) sql: String,
    pub(super) params: Vec<Value>,
}

impl FilteredSessions {
    pub(super) fn from_hits(
        select: &str,
        join: &str,
        ids: &[Option<&str>],
        opts: &SearchOptions,
        now: i64,
        scope: Scope,
    ) -> Self {
        let ids = serde_json::to_string(ids).expect("string and null ids serialize");
        let mut query = Self {
            sql: format!("SELECT {select} FROM json_each(?) j{join} WHERE 1 = 1"),
            params: vec![ids.into()],
        };
        query.append_search_filters("j.value", opts, now, scope);
        query
    }

    pub(super) fn from_index(select: &str, opts: &SearchOptions, now: i64, scope: Scope) -> Self {
        let mut query = Self {
            sql: format!("SELECT {select} FROM sessions s WHERE 1 = 1"),
            params: Vec::new(),
        };
        query.append_search_filters("s.session_id", opts, now, scope);
        query
    }

    pub(super) fn append_search_filters(
        &mut self,
        column: &'static str,
        opts: &SearchOptions,
        now: i64,
        scope: Scope,
    ) {
        let sql = &mut self.sql;
        let params = &mut self.params;
        if opts.project.is_some() || opts.days.is_some() || opts.source.is_some() {
            sql.push_str(&format!(
                " AND {column} IN (SELECT s2.session_id FROM sessions s2 WHERE 1 = 1"
            ));
            if let Some(project) = &opts.project {
                sql.push_str(" AND (s2.project LIKE ? ESCAPE '\\')");
                params.push(like_prefix(project).into());
            }
            if let Some(days) = opts.days {
                sql.push_str(" AND s2.timestamp >= ?");
                params.push((now - days * MS_PER_DAY).into());
            }
            if let Some(source) = &opts.source {
                sql.push_str(" AND s2.source = ?");
                params.push(source.as_str().to_owned().into());
            }
            sql.push(')');
        }
        if let Some(file) = &opts.file {
            sql.push_str(&format!(" AND {column} IN (SELECT sf.session_id FROM session_files sf WHERE sf.path = ? OR sf.path LIKE ? ESCAPE '\\')"));
            params.push(file.clone().into());
            params.push(format!("%/{}", escape_like(file)).into());
        }
        let current = match &opts.current {
            CurrentSession::Ignore => None,
            CurrentSession::Exclude(id) => Some(("<>", id)),
            CurrentSession::Only(id) => Some(("=", id)),
        };
        if let Some((op, id)) = current {
            sql.push_str(&format!(" AND {column} {op} ?"));
            params.push(id.clone().into());
        }
        // SQLite exposes these aliases in errors from damaged indexes.
        let label_filter = match scope {
            Scope::Results if opts.include_automated => None,
            Scope::Results => Some(("s3", "<>")),
            Scope::ExcludedAutomated => Some(("s4", "=")),
        };
        if let Some((alias, op)) = label_filter {
            sql.push_str(&format!(" AND {column} IN (SELECT {alias}.session_id FROM sessions {alias} WHERE COALESCE({alias}.session_type, 'interactive') {op} 'automated')"));
        }
        debug_assert_eq!(
            params.len(),
            sql.matches('?').count(),
            "param count must match SQL placeholder count"
        );
    }
}
