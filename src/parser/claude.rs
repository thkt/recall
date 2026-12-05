use serde_json::Value;
use std::path::Path;

use super::{ParseResult, Role, is_uuid, read_first_string, update_earliest};

fn subagent_parent(path: &Path) -> Option<&str> {
    let agent = path.file_stem()?.to_str()?.strip_prefix("agent-")?;
    let dir = path.parent()?;
    let parent = dir.parent()?.file_name()?.to_str()?;
    (path.extension()? == "jsonl"
        && !agent.is_empty()
        && dir.file_name()? == "subagents"
        && is_uuid(parent))
    .then_some(parent)
}

pub(super) fn observe<'a>(
    path: &'a Path,
    session: &'a mut ParseResult,
    indexing: bool,
) -> impl FnMut(&mut Value) + 'a {
    let parent = subagent_parent(path);
    session.origin.automation_observed = parent.is_some();
    move |entry| {
        let origin = &mut session.origin;
        let meta = &mut session.metadata;
        let role = entry["type"].as_str().and_then(Role::from_db);
        if role.is_some()
            && let Some(id) = entry["sessionId"].as_str()
        {
            origin.identity_conflict |= id != meta.session_id && Some(id) != parent;
        }
        if entry["isMeta"] == true {
            return;
        }
        if indexing {
            read_first_string(&mut meta.project, entry, "cwd");
            read_first_string(&mut meta.slug, entry, "slug");
            update_earliest(&mut meta.timestamp, entry);
        }
        if let Some(role) = role {
            origin.automation_observed |= entry["isSidechain"] == true;
            session.observe_turn(role, entry, indexing);
        }
    }
}

#[cfg(test)]
mod tests;
