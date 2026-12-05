use rusqlite::types::Value;

use super::{CurrentSession, SearchOptions};
use crate::date::day_cutoff;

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

impl SearchOptions {
    pub(super) fn sessions_query(
        &self,
        hit_ids: Option<String>,
        now: i64,
        scope: Scope,
    ) -> (String, Vec<Value>) {
        const METADATA: &str =
            "s.session_id, s.source, s.file_path, s.project, s.slug, s.timestamp";
        let lookup_metadata = hit_ids.is_some();
        let (column, from, params) = match hit_ids {
            Some(ids) => ("j.value", "json_each(?) j", vec![ids.into()]),
            None => ("s.session_id", "sessions s", Vec::new()),
        };
        let sql = match scope {
            Scope::Results if lookup_metadata => format!(
                "SELECT j.value AS session_id, {METADATA} FROM {from} LEFT JOIN sessions s ON s.session_id = j.value WHERE 1 = 1"
            ),
            Scope::Results => format!("SELECT {METADATA} FROM {from} WHERE 1 = 1"),
            Scope::ExcludedAutomated => format!("SELECT COUNT(*) FROM {from} WHERE 1 = 1"),
        };
        self.filtered_query(sql, column, params, now, scope)
    }

    pub(super) fn filtered_query(
        &self,
        mut sql: String,
        column: &'static str,
        mut params: Vec<Value>,
        now: i64,
        scope: Scope,
    ) -> (String, Vec<Value>) {
        if self.project.is_some() || self.days.is_some() || self.source.is_some() {
            sql.push_str(&format!(
                " AND {column} IN (SELECT s2.session_id FROM sessions s2 WHERE 1 = 1"
            ));
            if let Some(project) = &self.project {
                sql.push_str(" AND (s2.project LIKE ? ESCAPE '\\')");
                params.push(like_prefix(project).into());
            }
            if let Some(days) = self.days {
                sql.push_str(" AND s2.timestamp >= ?");
                params.push(day_cutoff(now, days).into());
            }
            if let Some(source) = &self.source {
                sql.push_str(" AND s2.source = ?");
                params.push(source.as_str().to_owned().into());
            }
            sql.push(')');
        }
        if let Some(file) = &self.file {
            sql.push_str(&format!(" AND {column} IN (SELECT sf.session_id FROM session_files sf WHERE sf.path = ? OR sf.path LIKE ? ESCAPE '\\')"));
            params.push(file.clone().into());
            params.push(format!("%/{}", escape_like(file)).into());
        }
        let current = match &self.current {
            CurrentSession::Ignore => None,
            CurrentSession::Exclude(id) => Some(("<>", id)),
            CurrentSession::Only(id) => Some(("=", id)),
        };
        if let Some((op, id)) = current {
            sql.push_str(&format!(" AND {column} {op} ?"));
            params.push(id.clone().into());
        }
        let label_filter = match scope {
            Scope::Results if self.include_automated => None,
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
        (sql, params)
    }
}
