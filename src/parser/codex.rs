use itertools::Itertools;
use serde_json::Value;

use super::is_uuid;
use crate::date::parse_calendar_date;

use super::{ParseResult, Role, read_first_string, update_earliest};

pub(super) const SKIP_MARKERS: &[&str] = &[
    "<user_instructions>",
    "<environment_context>",
    "<permissions instructions>",
    "# AGENTS.md instructions",
];

fn single_tag(value: &Value) -> Option<(&str, &Value)> {
    let (tag, payload) = value.as_object()?.iter().exactly_one().ok()?;
    Some((tag, payload))
}

fn codex_automated(payload: &Value) -> bool {
    if matches!(
        payload["thread_source"].as_str(),
        Some("subagent" | "guardian_review" | "memory_consolidation")
    ) {
        return true;
    }
    let Some((tag, kind)) = single_tag(&payload["source"]) else {
        return false;
    };
    match (tag, kind.as_str()) {
        ("internal", Some("guardian" | "memory_consolidation"))
        | ("subagent", Some("review" | "compact" | "memory_consolidation")) => true,
        ("subagent", None) => match single_tag(kind) {
            Some(("other", name)) => name == "guardian",
            Some(("thread_spawn", spawn)) => {
                spawn["parent_thread_id"].as_str().is_some_and(is_uuid)
                    && spawn["depth"]
                        .as_i64()
                        .is_some_and(|n| i32::try_from(n).is_ok())
            }
            _ => false,
        },
        _ => false,
    }
}

pub(super) fn observe(session: &mut ParseResult, indexing: bool) -> impl FnMut(&mut Value) + '_ {
    let mut saw_metadata_id = false;
    move |entry| {
        let meta = &mut session.metadata;
        let origin = &mut session.origin;
        if indexing {
            update_earliest(&mut meta.timestamp, entry);
        }
        let payload = &entry["payload"];
        match entry["type"].as_str() {
            Some("session_meta") => {
                if let Some(id) = payload["id"].as_str().filter(|id| !id.is_empty()) {
                    let provisional = meta.session_id.starts_with("rollout-");
                    origin.identity_conflict |=
                        (saw_metadata_id || !provisional) && id != meta.session_id;
                    if provisional {
                        id.clone_into(&mut meta.session_id);
                    }
                    saw_metadata_id = true;
                    origin.has_records = true;
                    origin.automation_observed |= codex_automated(payload);
                }
                if indexing {
                    read_first_string(&mut meta.project, payload, "cwd");
                }
            }
            Some("response_item")
                if let Some(role) = payload["role"].as_str().and_then(Role::from_db) =>
            {
                session.observe_turn(role, entry, indexing);
            }
            _ => {}
        }
    }
}

fn extract_date_from_path(path: &str) -> Option<String> {
    for (dir, year, month, day) in path.split('/').tuple_windows() {
        if dir == "sessions"
            && year.len() == 4
            && year.bytes().all(|c| c.is_ascii_digit())
            && month.len() == 2
            && day.len() == 2
        {
            return Some(format!("{year}-{month}-{day}"));
        }
    }
    let name = path.rsplit('/').next()?;
    let date = name.strip_prefix("rollout-")?.get(..10)?;
    if date.bytes().filter(u8::is_ascii_digit).count() != 8 {
        return None;
    }
    parse_calendar_date(date).map(|_| date.to_owned())
}

pub(super) fn filename_slug(path: &str, filename: &str) -> String {
    let short =
        filename
            .split('-')
            .tuple_windows()
            .find_map(|(short, second, third, fourth, tail)| {
                (short.len() == 8
                    && [second, third, fourth].iter().all(|part| part.len() == 4)
                    && tail.len() >= 12
                    && short
                        .bytes()
                        .chain(second.bytes())
                        .all(|c| c.is_ascii_hexdigit()))
                .then_some(short)
            });
    extract_date_from_path(path)
        .as_deref()
        .into_iter()
        .chain(short)
        .join("-")
}

#[cfg(test)]
mod tests;
