use rusqlite::{Connection, types::Value};

use super::{CurrentSession, SearchOptions};
use crate::date::day_cutoff;
use crate::db::read_scalar;

pub(crate) fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

pub(crate) fn like_prefix(s: &str) -> String {
    format!("{}%", escape_like(s))
}

pub(super) struct SessionQuery {
    pub sql: String,
    pub params: Vec<Value>,
    excluded: Option<String>,
}

impl SessionQuery {
    pub fn excluded_automated(&self, conn: &Connection) -> rusqlite::Result<usize> {
        let Some(sql) = &self.excluded else {
            return Ok(0);
        };
        let count: i64 = read_scalar(conn, sql, rusqlite::params_from_iter(&self.params))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }
}

impl SearchOptions {
    pub(super) fn sessions_query(&self, hit_ids: Option<String>, now: i64) -> SessionQuery {
        const METADATA: &str =
            "s.session_id, s.source, s.file_path, s.project, s.slug, s.timestamp";
        match hit_ids {
            Some(ids) => self.filtered_query(
                format!("SELECT j.value AS session_id, {METADATA} FROM json_each(?) j LEFT JOIN sessions s ON s.session_id = j.value WHERE 1 = 1"),
                "j.value", vec![ids.into()], now, Some("json_each(?) j"),
            ),
            None => self.filtered_query(
                format!("SELECT {METADATA} FROM sessions s WHERE 1 = 1"),
                "s.session_id", Vec::new(), now, self.file.as_ref().map(|_| "sessions s"),
            ),
        }
    }

    pub(super) fn filtered_query(
        &self,
        mut select: String,
        column: &'static str,
        mut params: Vec<Value>,
        now: i64,
        count_from: Option<&str>,
    ) -> SessionQuery {
        let mut sql = String::new();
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
        let mut excluded = None;
        if !self.include_automated {
            let label = |op: &str| {
                format!(
                    " AND {column} IN (SELECT session_id FROM sessions WHERE COALESCE(session_type, 'interactive') {op} 'automated')"
                )
            };
            excluded = count_from
                .map(|from| format!("SELECT COUNT(*) FROM {from} WHERE 1 = 1{sql}{}", label("=")));
            sql.push_str(&label("<>"));
        }
        select.push_str(&sql);
        debug_assert_eq!(
            params.len(),
            select.matches('?').count(),
            "param count must match SQL placeholder count"
        );
        SessionQuery {
            sql: select,
            params,
            excluded,
        }
    }
}
