//! Hermes Agent adapter: session rows in SQLite → a journal file → `Event`s.
//!
//! Hermes keeps every session of one Hermes home in `state.db`: a `sessions`
//! table and a `messages` table. Unlike the file-per-session harnesses, rows
//! here are not append-only. Hermes flags rows when it compacts a session,
//! rewrites a session's rows on a rewind, and deletes whole sessions when it
//! prunes old ones.
//!
//! So the mirror is a journal that only ever grows: one JSON line per version
//! of a row that ravel has seen. A row that changes gets a new line; a row
//! Hermes deletes keeps the lines it already has. Reading the journal takes
//! the last line of each message id, which is the newest version seen.
//!
//! The journal leaves out columns that change without the conversation
//! changing (display order, the active and compacted flags, token counters),
//! so a compaction does not rewrite every line.

use crate::{Event, SourceKind, TextSpan};
use anyhow::{bail, Context, Result};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Message columns the journal carries when the database has them.
const MESSAGE_COLUMNS: &[&str] = &[
    "id",
    "session_id",
    "role",
    "content",
    "tool_call_id",
    "tool_calls",
    "tool_name",
    "timestamp",
    "finish_reason",
    "reasoning",
    "reasoning_content",
    "reasoning_details",
    "platform_message_id",
    "_compressed_summary",
    "api_content",
];

/// Message columns without which a row cannot become a turn.
const MESSAGE_REQUIRED: &[&str] = &["id", "session_id", "role", "content", "timestamp"];

/// Session columns the journal carries when the database has them.
const SESSION_COLUMNS: &[&str] = &[
    "id",
    "source",
    "user_id",
    "model",
    "system_prompt",
    "parent_session_id",
    "started_at",
    "ended_at",
    "end_reason",
    "title",
    "cwd",
    "git_repo_root",
    "git_branch",
    "profile_name",
];

/// One session as listed from a Hermes database.
#[derive(Debug, Clone, PartialEq)]
pub struct Session {
    pub id: String,
    /// The working directory the session ran in, when Hermes recorded it.
    pub cwd: Option<String>,
    /// Changes whenever the session's rows may have changed.
    pub stamp: String,
}

/// Read a Hermes `state.db` as it stood at one moment: everything `read` asks
/// for comes from the same snapshot, however many statements it runs. `read`
/// should only collect rows; a reader that stays open stops Hermes from
/// trimming its write-ahead log.
pub fn snapshot<T>(db: &Path, read: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
    let conn = open(db)?;
    conn.execute_batch("BEGIN")
        .with_context(|| format!("begin a read of {}", db.display()))?;
    let out = read(&conn);
    conn.execute_batch("COMMIT").ok();
    out
}

/// Open a Hermes `state.db` for reading only.
pub fn open(db: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("open {} read-only", db.display()))?;
    conn.busy_timeout(std::time::Duration::from_secs(2))?;
    Ok(conn)
}

fn columns(conn: &Connection, table: &str) -> Result<Vec<String>> {
    let mut st = conn.prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))?;
    let names = st
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(names)
}

/// The wanted columns this database has, refusing one that lacks a required column.
fn present(
    conn: &Connection,
    table: &str,
    wanted: &[&str],
    required: &[&str],
) -> Result<Vec<String>> {
    let have = columns(conn, table)?;
    if have.is_empty() {
        bail!("hermes: no {table} table in this database");
    }
    for r in required {
        if !have.iter().any(|h| h == r) {
            bail!("hermes: the {table} table has no {r} column; this Hermes version is not one ravel reads");
        }
    }
    Ok(wanted
        .iter()
        .filter(|w| have.iter().any(|h| h == *w))
        .map(|w| w.to_string())
        .collect())
}

/// Every session in the database, with a stamp that changes when its rows may
/// have: the number of messages, the newest id, and the total length of every
/// column the journal keeps. An edit that leaves every length the same is not
/// seen until the session changes in another way.
pub fn sessions(conn: &Connection) -> Result<Vec<Session>> {
    let cols = present(conn, "sessions", SESSION_COLUMNS, &["id", "started_at"])?;
    let lengths = present(conn, "messages", MESSAGE_COLUMNS, MESSAGE_REQUIRED)?
        .iter()
        .map(|c| format!("COALESCE(LENGTH(m.\"{c}\"), 0)"))
        .collect::<Vec<_>>()
        .join(" + ");
    let has = |c: &str| cols.iter().any(|x| x == c);
    let pick = |c: &str| {
        if has(c) {
            format!("s.{c}")
        } else {
            "NULL".to_string()
        }
    };
    let sql = format!(
        "SELECT s.id, {cwd}, {ended}, {title}, {model}, \
                COUNT(m.id), COALESCE(MAX(m.id), 0), COALESCE(SUM({lengths}), 0) \
         FROM sessions s LEFT JOIN messages m ON m.session_id = s.id \
         GROUP BY s.id ORDER BY s.started_at, s.id",
        cwd = pick("cwd"),
        ended = pick("ended_at"),
        title = pick("title"),
        model = pick("model"),
    );
    let mut st = conn.prepare(&sql)?;
    let rows = st.query_map([], |r| {
        let id: String = r.get(0)?;
        let cwd: Option<String> = r.get(1)?;
        let ended: Option<f64> = r.get(2)?;
        let title: Option<String> = r.get(3)?;
        let model: Option<String> = r.get(4)?;
        let n: i64 = r.get(5)?;
        let max: i64 = r.get(6)?;
        let lengths: i64 = r.get(7)?;
        Ok(Session {
            id,
            cwd: cwd.filter(|c| !c.trim().is_empty()),
            stamp: format!(
                "{n}:{max}:{lengths}:{}:{}:{}",
                ended.map(|e| e.to_string()).unwrap_or_default(),
                title.unwrap_or_default().len(),
                model.unwrap_or_default()
            ),
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

fn sql_value(v: rusqlite::types::ValueRef<'_>) -> Value {
    use rusqlite::types::ValueRef;
    match v {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) => Value::from(i),
        // JSON has no number for these, so they are kept as their names.
        ValueRef::Real(f) => serde_json::Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(f.to_string())),
        ValueRef::Text(t) => Value::String(String::from_utf8_lossy(t).into_owned()),
        ValueRef::Blob(b) => {
            use base64::Engine;
            serde_json::json!({ "base64": base64::engine::general_purpose::STANDARD.encode(b) })
        }
    }
}

fn row_object(
    kind: &str,
    cols: &[String],
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<Map<String, Value>> {
    let mut o = Map::new();
    o.insert("type".to_string(), Value::String(kind.to_string()));
    for (i, c) in cols.iter().enumerate() {
        let v = sql_value(row.get_ref(i)?);
        if !v.is_null() {
            o.insert(c.clone(), v);
        }
    }
    Ok(o)
}

/// The markers Hermes keeps in a session's `model_config` saying it was started
/// by another session: a helper run, or a branch.
fn config_markers(conn: &Connection, session_id: &str) -> Result<Vec<(String, Value)>> {
    if !columns(conn, "sessions")?
        .iter()
        .any(|c| c == "model_config")
    {
        return Ok(Vec::new());
    }
    let raw: Option<String> = conn
        .query_row(
            "SELECT model_config FROM sessions WHERE id = ?1",
            [session_id],
            |r| r.get(0),
        )
        .ok()
        .flatten();
    let Some(cfg) = raw.and_then(|s| serde_json::from_str::<Value>(&s).ok()) else {
        return Ok(Vec::new());
    };
    Ok(["_delegate_from", "_branched_from"]
        .iter()
        .filter_map(|k| {
            cfg.get(*k)
                .filter(|v| !v.is_null())
                .map(|v| (k.to_string(), v.clone()))
        })
        .collect())
}

/// One session's rows as journal lines, keyed `session` or `m<id>`, in order.
pub fn export(conn: &Connection, session_id: &str) -> Result<Vec<(String, String)>> {
    let scols = present(conn, "sessions", SESSION_COLUMNS, &["id", "started_at"])?;
    let mcols = present(conn, "messages", MESSAGE_COLUMNS, MESSAGE_REQUIRED)?;
    let mut out = Vec::new();

    let sql = format!("SELECT {} FROM sessions WHERE id = ?1", scols.join(", "));
    let mut session = conn
        .query_row(&sql, [session_id], |r| row_object("session", &scols, r))
        .with_context(|| format!("hermes: read session {session_id}"))?;
    for (k, v) in config_markers(conn, session_id)? {
        session.insert(k, v);
    }
    out.push((
        "session".to_string(),
        serde_json::to_string(&Value::Object(session))?,
    ));

    let sql = format!(
        "SELECT {} FROM messages WHERE session_id = ?1 ORDER BY id",
        mcols
            .iter()
            .map(|c| format!("\"{c}\""))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut st = conn.prepare(&sql)?;
    let rows = st.query_map([session_id], |r| row_object("message", &mcols, r))?;
    for row in rows {
        let o = row?;
        let Some(id) = o.get("id").and_then(Value::as_i64) else {
            bail!(
                "hermes: a message id in session {session_id} is not a whole number ({}); this Hermes version is not one ravel reads",
                o.get("id").unwrap_or(&Value::Null)
            );
        };
        out.push((format!("m{id}"), serde_json::to_string(&Value::Object(o))?));
    }
    Ok(out)
}

fn line_key(line: &str) -> Option<String> {
    let v: Value = serde_json::from_str(line).ok()?;
    match v.get("type").and_then(Value::as_str)? {
        "session" => Some("session".to_string()),
        "message" => Some(format!("m{}", v.get("id").and_then(Value::as_i64)?)),
        _ => None,
    }
}

/// What appending to a journal did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Appended {
    /// Lines written this time.
    pub lines: usize,
    /// True when a line replaced an earlier version of a message, so turns
    /// already loaded may no longer be what the journal now says.
    pub rewrote: bool,
}

/// The part of a journal's text that is whole lines. A write cut short leaves
/// an unfinished last line, which is not a line and is left out.
fn whole_lines(text: &str) -> &str {
    &text[..whole_len(text.as_bytes())]
}

/// How many of a journal's bytes are whole lines.
fn whole_len(bytes: &[u8]) -> usize {
    if bytes.is_empty() || bytes.ends_with(b"\n") {
        return bytes.len();
    }
    let start = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    if serde_json::from_slice::<Value>(&bytes[start..]).is_ok() {
        bytes.len()
    } else {
        start
    }
}

/// A journal's whole lines, and how many bytes the file holds. A missing file
/// is an empty journal. The file is read as bytes because a write cut short
/// can end inside a character, which would make the whole file unreadable as
/// text.
pub fn read_journal(journal: &Path) -> Result<(String, usize)> {
    let bytes = match std::fs::read(journal) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e).with_context(|| format!("read {}", journal.display())),
    };
    let on_disk = bytes.len();
    let mut kept = bytes;
    kept.truncate(whole_len(&kept));
    let text = String::from_utf8(kept)
        .with_context(|| format!("{} is not UTF-8 text", journal.display()))?;
    Ok((text, on_disk))
}

/// Append to `journal` every line whose row is new or differs from the last
/// version the journal holds. Lines already there are never changed or
/// removed; the unfinished end of a write that was cut short is removed
/// first. What is appended is on disk before this returns, since the journal
/// is the only copy of a row once Hermes deletes it.
pub fn append_journal(journal: &Path, lines: &[(String, String)]) -> Result<Appended> {
    let (existing, on_disk) = read_journal(journal)?;
    let mut last: BTreeMap<String, &str> = BTreeMap::new();
    for l in existing.lines() {
        if let Some(k) = line_key(l) {
            last.insert(k, l);
        }
    }
    let mut add = String::new();
    let mut done = Appended::default();
    for (key, line) in lines {
        match last.get(key) {
            Some(prev) if *prev == line.as_str() => continue,
            Some(_) if key != "session" => done.rewrote = true,
            _ => {}
        }
        add.push_str(line);
        add.push('\n');
        done.lines += 1;
    }
    if done.lines > 0 {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(journal)
            .with_context(|| format!("open {} to append", journal.display()))?;
        if existing.len() < on_disk {
            f.set_len(existing.len() as u64)
                .with_context(|| format!("drop the unfinished end of {}", journal.display()))?;
        }
        if !existing.is_empty() && !existing.ends_with('\n') {
            f.write_all(b"\n")?;
        }
        f.write_all(add.as_bytes())
            .with_context(|| format!("append to {}", journal.display()))?;
        f.sync_data()
            .with_context(|| format!("flush {}", journal.display()))?;
    }
    Ok(done)
}

/// Result of reading one Hermes journal.
#[derive(Debug, Default)]
pub struct Parsed {
    pub events: Vec<Event>,
    /// The working directory the session ran in, when Hermes recorded it.
    pub cwd: Option<String>,
    /// True when another session started this one as a helper. Its turns are
    /// kept in the journal and left out of `events`: the prompt a helper gets
    /// was written by a model, not by the person.
    pub helper: bool,
    /// Summary rows Hermes wrote when it compacted; kept in the journal only.
    pub summaries: usize,
}

fn rfc3339(epoch: f64) -> Option<String> {
    let secs = epoch.floor() as i64;
    let nanos = ((epoch - epoch.floor()) * 1e9) as u32;
    chrono::DateTime::from_timestamp(secs, nanos)
        .map(|d| d.to_rfc3339_opts(chrono::SecondsFormat::Millis, true))
}

/// The text of a `content` column: plain text, or the text parts of a JSON list.
fn content_text(raw: &str) -> String {
    if raw.trim_start().starts_with('[') {
        if let Ok(Value::Array(parts)) = serde_json::from_str::<Value>(raw) {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            if !texts.is_empty() || parts.iter().all(Value::is_object) {
                return texts.join("\n");
            }
        }
    }
    raw.to_string()
}

fn actions_of(tool_calls: Option<&str>) -> Vec<crate::Action> {
    let Some(Value::Array(calls)) = tool_calls.and_then(|s| serde_json::from_str::<Value>(s).ok())
    else {
        return Vec::new();
    };
    calls
        .iter()
        .filter_map(|c| {
            let f = c.get("function")?;
            let name = f.get("name").and_then(Value::as_str)?;
            let args = match f.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
                Some(v) => v.clone(),
                None => Value::Null,
            };
            let kind = crate::action_kind(name);
            let target = match kind {
                crate::ActionKind::Other => {
                    let t = crate::action_target(&args);
                    if t.is_empty() {
                        name.to_string()
                    } else {
                        format!("{name} {t}")
                    }
                }
                _ => crate::action_target(&args),
            };
            Some(crate::Action {
                id: c
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                kind,
                target,
            })
        })
        .collect()
}

fn tool_failed(body: &str) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    v.get("error").is_some_and(|e| !e.is_null())
        || v.get("exit_code")
            .and_then(Value::as_i64)
            .is_some_and(|c| c != 0)
}

/// Read one Hermes journal into generic Events: the newest version of each
/// message, in id order. Fails loud on a role it does not know. The unfinished
/// end of a write that was cut short is not read.
pub fn parse_transcript(jsonl: &str) -> Result<Parsed> {
    let mut session: Option<Value> = None;
    let mut messages: BTreeMap<i64, Value> = BTreeMap::new();
    for (n, raw) in whole_lines(jsonl).lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .with_context(|| format!("hermes: journal line {} is not JSON", n + 1))?;
        match v.get("type").and_then(Value::as_str) {
            Some("session") => session = Some(v),
            Some("message") => {
                let id = v
                    .get("id")
                    .and_then(Value::as_i64)
                    .with_context(|| format!("hermes: message without id at line {}", n + 1))?;
                messages.insert(id, v);
            }
            other => bail!(
                "hermes: unknown journal line type {other:?} at line {}",
                n + 1
            ),
        }
    }
    let text_of = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    let mut parsed = Parsed::default();
    let (session_id, model) = match &session {
        Some(s) => {
            parsed.cwd = text_of(s, "cwd");
            parsed.helper = s.get("_delegate_from").is_some_and(|v| !v.is_null());
            (text_of(s, "id"), text_of(s, "model"))
        }
        None => (None, None),
    };
    let mut parent: Option<String> = None;
    for (id, m) in &messages {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" {
            continue;
        }
        if m.get("_compressed_summary")
            .and_then(Value::as_i64)
            .unwrap_or(0)
            != 0
        {
            parsed.summaries += 1;
            continue;
        }
        let sid = text_of(m, "session_id")
            .or_else(|| session_id.clone())
            .unwrap_or_default();
        let body = m
            .get("content")
            .and_then(Value::as_str)
            .map(content_text)
            .unwrap_or_default();
        let (out_role, kind) = match role {
            "user" => ("user", SourceKind::Authored),
            "assistant" => ("assistant", SourceKind::Authored),
            "tool" => ("tool_result", SourceKind::ToolResult),
            other => bail!("hermes: unknown message role {other:?} in session {sid}, message {id}"),
        };
        let (text, text_provenance) = if body.is_empty() {
            (None, Vec::new())
        } else {
            let span = TextSpan {
                start: 0,
                end: body.len(),
                kind,
            };
            (Some(body.clone()), vec![span])
        };
        let event_id = format!("{sid}-{id}");
        let mut e = Event {
            event_id: event_id.clone(),
            parent_id: parent.clone(),
            role: out_role.to_string(),
            timestamp: m.get("timestamp").and_then(Value::as_f64).and_then(rfc3339),
            text,
            text_provenance,
            thinking: text_of(m, "reasoning")
                .or_else(|| text_of(m, "reasoning_content"))
                .filter(|t| !t.is_empty()),
            model: if role == "assistant" {
                model.clone()
            } else {
                None
            },
            model_setting: None,
            wrote: crate::Wrote::Nobody,
            actions: if role == "assistant" {
                actions_of(m.get("tool_calls").and_then(Value::as_str))
            } else {
                Vec::new()
            },
            outcomes: match (role, m.get("tool_call_id").and_then(Value::as_str)) {
                ("tool", Some(call)) => vec![crate::outcome_of(call, &body, tool_failed(&body))],
                _ => Vec::new(),
            },
        };
        e.wrote = match role {
            "assistant" => crate::Wrote::Soul,
            "user"
                if !parsed.helper
                    && crate::memory_extract::persons_own(&crate::memory_extract::authored(&e)) =>
            {
                crate::Wrote::Person
            }
            _ => crate::Wrote::Nobody,
        };
        parent = Some(event_id);
        if !parsed.helper {
            parsed.events.push(e);
        }
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db(dir: &Path) -> Connection {
        let conn = Connection::open(dir.join("state.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL, model TEXT, model_config TEXT,
                 parent_session_id TEXT, started_at REAL NOT NULL, ended_at REAL, title TEXT, cwd TEXT);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
                 content TEXT, tool_call_id TEXT, tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL,
                 reasoning TEXT, _compressed_summary INTEGER NOT NULL DEFAULT 0,
                 active INTEGER NOT NULL DEFAULT 1, compacted INTEGER NOT NULL DEFAULT 0, display_order INTEGER);
             INSERT INTO sessions (id, source, model, started_at, cwd) VALUES ('s1', 'cli', 'model-a', 1700000000.0, '/work/soul');
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'user', 'count the files', 1700000001.5);
             INSERT INTO messages (session_id, role, content, tool_calls, timestamp, reasoning) VALUES
                 ('s1', 'assistant', 'Counting.', '[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]', 1700000002.0, 'use ls');
             INSERT INTO messages (session_id, role, content, tool_call_id, timestamp) VALUES
                 ('s1', 'tool', '{\"output\": \"a b\", \"exit_code\": 0, \"error\": null}', 'c1', 1700000003.0);",
        )
        .unwrap();
        conn
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("ravel-hermes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A write cut short leaves half a line. The next append removes it and
    /// the journal reads again; until then reading skips it.
    #[test]
    fn the_unfinished_end_of_a_cut_short_write_is_dropped() {
        let dir = temp("torn");
        let conn = db(&dir);
        let journal = dir.join("s1.jsonl");
        let rows = export(&conn, "s1").unwrap();
        append_journal(&journal, &rows[..2]).unwrap();
        let whole = std::fs::read_to_string(&journal).unwrap();
        std::fs::write(
            &journal,
            format!("{whole}{{\"type\":\"message\",\"id\":2,\"ro"),
        )
        .unwrap();

        let torn = std::fs::read_to_string(&journal).unwrap();
        assert_eq!(parse_transcript(&torn).unwrap().events.len(), 1);

        let done = append_journal(&journal, &rows).unwrap();
        assert_eq!(
            done,
            Appended {
                lines: 2,
                rewrote: false
            }
        );
        let mended = std::fs::read_to_string(&journal).unwrap();
        assert_eq!(mended.lines().count(), 4);
        assert_eq!(parse_transcript(&mended).unwrap().events.len(), 3);
    }

    /// A write can be cut short inside a character. The file is then not
    /// valid text as a whole, and it still reads and mends.
    #[test]
    fn a_write_cut_short_inside_a_character_is_dropped_too() {
        let dir = temp("torn-char");
        let conn = db(&dir);
        let journal = dir.join("s1.jsonl");
        let rows = export(&conn, "s1").unwrap();
        append_journal(&journal, &rows[..2]).unwrap();
        let mut bytes = std::fs::read(&journal).unwrap();
        bytes.extend_from_slice(b"{\"type\":\"message\",\"id\":2,\"content\":\"\xf0\x9f");
        std::fs::write(&journal, &bytes).unwrap();
        assert!(std::fs::read_to_string(&journal).is_err());

        let (text, on_disk) = read_journal(&journal).unwrap();
        assert_eq!(on_disk, bytes.len());
        assert_eq!(parse_transcript(&text).unwrap().events.len(), 1);
        append_journal(&journal, &rows).unwrap();
        let mended = std::fs::read_to_string(&journal).unwrap();
        assert_eq!(parse_transcript(&mended).unwrap().events.len(), 3);
    }

    /// A line that is whole but has no line ending is kept, not dropped.
    #[test]
    fn a_whole_last_line_without_a_line_ending_is_kept() {
        assert_eq!(whole_lines("{\"a\":1}\n{\"b\":2}"), "{\"a\":1}\n{\"b\":2}");
        assert_eq!(whole_lines("{\"a\":1}\n{\"b\":"), "{\"a\":1}\n");
        assert_eq!(whole_lines("{\"b\":"), "");
    }

    #[test]
    fn a_message_id_that_is_not_a_whole_number_is_refused_by_name() {
        let dir = temp("textid");
        let conn = Connection::open(dir.join("state.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, started_at REAL NOT NULL);
             CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('s1', 1700000000.0);
             INSERT INTO messages VALUES ('abc', 's1', 'user', 'hello', 1700000001.0);",
        )
        .unwrap();
        let err = export(&conn, "s1").unwrap_err().to_string();
        assert!(err.contains("not a whole number"), "{err}");
    }

    #[test]
    fn bytes_are_kept_whole_and_a_changed_kept_column_changes_the_stamp() {
        let dir = temp("blob");
        let conn = db(&dir);
        let before = sessions(&conn).unwrap()[0].stamp.clone();
        conn.execute("UPDATE messages SET reasoning = x'00ff10' WHERE id = 1", [])
            .unwrap();
        assert_ne!(sessions(&conn).unwrap()[0].stamp, before);
        let rows = export(&conn, "s1").unwrap();
        assert!(
            rows[1].1.contains("\"reasoning\":{\"base64\":\"AP8Q\"}"),
            "{}",
            rows[1].1
        );
    }

    #[test]
    fn a_session_becomes_turns_with_roles_times_actions_and_outcomes() {
        let dir = temp("turns");
        let conn = db(&dir);
        let listed = sessions(&conn).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].cwd.as_deref(), Some("/work/soul"));
        let journal = dir.join("s1.jsonl");
        let done = append_journal(&journal, &export(&conn, "s1").unwrap()).unwrap();
        assert_eq!(
            done,
            Appended {
                lines: 4,
                rewrote: false
            }
        );
        let p = parse_transcript(&std::fs::read_to_string(&journal).unwrap()).unwrap();
        assert_eq!(p.cwd.as_deref(), Some("/work/soul"));
        let roles: Vec<&str> = p.events.iter().map(|e| e.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool_result"]);
        assert_eq!(
            p.events[0].timestamp.as_deref(),
            Some("2023-11-14T22:13:21.500Z")
        );
        assert_eq!(p.events[0].wrote, crate::Wrote::Person);
        assert_eq!(p.events[1].model.as_deref(), Some("model-a"));
        assert_eq!(p.events[1].thinking.as_deref(), Some("use ls"));
        assert_eq!(p.events[1].actions.len(), 1);
        assert_eq!(p.events[1].parent_id.as_deref(), Some("s1-1"));
        assert_eq!(p.events[2].outcomes.len(), 1);
        assert!(!p.events[2].outcomes[0].failed);
        assert_eq!(p.events[2].text_provenance[0].kind, SourceKind::ToolResult);
    }

    #[test]
    fn a_compaction_flag_adds_nothing_and_a_new_row_adds_one_line() {
        let dir = temp("grow");
        let conn = db(&dir);
        let journal = dir.join("s1.jsonl");
        append_journal(&journal, &export(&conn, "s1").unwrap()).unwrap();
        let before = sessions(&conn).unwrap()[0].stamp.clone();
        conn.execute(
            "UPDATE messages SET active = 0, compacted = 1, display_order = 9",
            [],
        )
        .unwrap();
        let done = append_journal(&journal, &export(&conn, "s1").unwrap()).unwrap();
        assert_eq!(
            done,
            Appended::default(),
            "flags are not part of a journal line"
        );
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'user', 'thanks', 1700000004.0)",
            [],
        )
        .unwrap();
        assert_ne!(
            sessions(&conn).unwrap()[0].stamp,
            before,
            "a new row changes the stamp"
        );
        let done = append_journal(&journal, &export(&conn, "s1").unwrap()).unwrap();
        assert_eq!(
            done,
            Appended {
                lines: 1,
                rewrote: false
            }
        );
    }

    #[test]
    fn deleted_and_rewritten_rows_stay_in_the_journal() {
        let dir = temp("delete");
        let conn = db(&dir);
        let journal = dir.join("s1.jsonl");
        append_journal(&journal, &export(&conn, "s1").unwrap()).unwrap();
        conn.execute(
            "UPDATE messages SET content = 'count the folders' WHERE id = 1",
            [],
        )
        .unwrap();
        conn.execute("DELETE FROM messages WHERE id = 3", [])
            .unwrap();
        let done = append_journal(&journal, &export(&conn, "s1").unwrap()).unwrap();
        assert_eq!(
            done,
            Appended {
                lines: 1,
                rewrote: true
            }
        );
        let text = std::fs::read_to_string(&journal).unwrap();
        assert!(
            text.contains("count the files"),
            "the first version is kept"
        );
        let p = parse_transcript(&text).unwrap();
        assert_eq!(p.events.len(), 3, "the deleted row is still a turn");
        assert_eq!(
            p.events[0].text.as_deref(),
            Some("count the folders"),
            "the newest version is the turn"
        );
    }

    #[test]
    fn a_helper_session_and_a_summary_row_give_no_turns() {
        let dir = temp("helper");
        let conn = db(&dir);
        conn.execute_batch(
            "INSERT INTO sessions (id, source, model, model_config, parent_session_id, started_at, cwd)
                 VALUES ('s2', 'cli', 'model-a', '{\"_delegate_from\": \"s1\"}', 's1', 1700000010.0, '/work/soul');
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s2', 'user', 'a prompt a model wrote', 1700000011.0);
             INSERT INTO messages (session_id, role, content, timestamp, _compressed_summary) VALUES ('s1', 'user', 'summary so far', 1700000012.0, 1);",
        )
        .unwrap();
        let helper = dir.join("s2.jsonl");
        append_journal(&helper, &export(&conn, "s2").unwrap()).unwrap();
        let p = parse_transcript(&std::fs::read_to_string(&helper).unwrap()).unwrap();
        assert!(p.helper);
        assert!(p.events.is_empty());
        let main = dir.join("s1.jsonl");
        append_journal(&main, &export(&conn, "s1").unwrap()).unwrap();
        let p = parse_transcript(&std::fs::read_to_string(&main).unwrap()).unwrap();
        assert_eq!((p.events.len(), p.summaries), (3, 1));
    }

    #[test]
    fn an_unknown_role_and_a_database_without_the_tables_are_refused() {
        let line = r#"{"type":"message","id":1,"session_id":"s","role":"narrator","content":"x","timestamp":1.0}"#;
        assert!(parse_transcript(line)
            .unwrap_err()
            .to_string()
            .contains("unknown message role"));
        let dir = temp("empty");
        let conn = Connection::open(dir.join("state.db")).unwrap();
        assert!(sessions(&conn)
            .unwrap_err()
            .to_string()
            .contains("no sessions table"));
    }
}
