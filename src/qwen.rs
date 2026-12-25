//! Qwen Code dialect adapter: session JSONL → generic `Event`s.
//!
//! Qwen Code writes one JSONL file per session under
//! `~/.qwen/projects/<encoded-cwd>/chats/<session-uuid>.jsonl` alongside small
//! JSON sidecars (`<session-uuid>.cwd.json`, `attribution.json`,
//! `prompt-time.json`, `title.json`, `recency.json`, `runtime.json`,
//! `artifacts.json`, and `telemetry.json`). Sync mirrors every small
//! `<session-uuid>.*.json` sibling and skips `<session-uuid>.telemetry.json`
//! (large telemetry log, not canonical conversation or attribution data).
//!
//! Each JSONL line carries a Claude-style spine (`uuid`, `parentUuid`,
//! `timestamp`, `type`, top-level `model`) and a Gemini-style `message.parts`
//! array (`text`, `thought: true`, `functionCall`, `functionResponse`).

use crate::{Event, SourceKind, TextSpan};
use anyhow::{bail, Result};
use serde_json::Value;

/// Result of parsing one Qwen Code `.jsonl` transcript.
#[derive(Debug, Default)]
pub struct Parsed {
    pub events: Vec<Event>,
    /// Conversational/tool records skipped because `uuid` was missing or empty.
    pub missing_uuid: usize,
}

/// Outcome of reading a `<session>.cwd.json` sidecar.
#[derive(Debug, PartialEq, Eq)]
pub enum CwdSidecar {
    /// Sidecar parsed cleanly and carried a non-empty `cwd`.
    Ok(String),
    /// Sidecar file does not exist beside the transcript.
    Missing,
    /// Sidecar file exists (or failed I/O other than NotFound), could not be
    /// parsed as JSON, or lacked a non-empty `cwd` string.
    Unreadable(String),
}

/// Parse one Qwen Code `.jsonl` transcript into generic Events.
///
/// Recognizes `user`, `assistant`, `tool_result`, and `system` records.
/// Fails loud on any unknown record `type` rather than silently skipping it,
/// so dialect changes surface immediately. Records missing a `uuid` are
/// counted in [`Parsed::missing_uuid`] rather than dropped silently.
pub fn parse_transcript(jsonl: &str) -> Result<Parsed> {
    let mut parsed = Parsed::default();
    for (line_no, raw) in jsonl.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let o: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let t = o.get("type").and_then(Value::as_str).unwrap_or("");
        match t {
            "system" => continue,
            "user" | "assistant" | "tool_result" => {}
            other => bail!(
                "qwen-code: unknown record type {other:?} at line {}",
                line_no + 1
            ),
        }
        let event_id = match o.get("uuid").and_then(Value::as_str) {
            Some(s) if !s.is_empty() => s.to_string(),
            _ => {
                parsed.missing_uuid += 1;
                continue;
            }
        };
        let parent_id = o
            .get("parentUuid")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let timestamp = o
            .get("timestamp")
            .and_then(Value::as_str)
            .map(str::to_string);
        let msg = o.get("message");
        let (text, text_provenance) = extract_text(msg, t == "tool_result");
        let model = reported_model(&o);
        let mut e = Event {
            event_id,
            parent_id,
            role: t.to_string(),
            timestamp,
            text,
            text_provenance,
            thinking: extract_thinking(msg),
            model,
            model_setting: None,
            wrote: crate::Wrote::Nobody,
            actions: extract_actions(msg),
            outcomes: extract_outcomes(msg),
        };
        let sidechain = o
            .get("isSidechain")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        e.wrote = match t {
            "assistant" if e.model.is_some() => crate::Wrote::Soul,
            "user"
                if !sidechain
                    && crate::memory_extract::persons_own(&crate::memory_extract::authored(&e)) =>
            {
                crate::Wrote::Person
            }
            _ => crate::Wrote::Nobody,
        };
        parsed.events.push(e);
    }
    Ok(parsed)
}

/// Read the exact working directory from a `<session>.cwd.json` sidecar,
/// distinguishing a missing file from an unreadable or malformed one.
pub fn read_cwd_sidecar_checked(path: &std::path::Path) -> CwdSidecar {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CwdSidecar::Missing,
        Err(e) => return CwdSidecar::Unreadable(e.to_string()),
    };
    let v: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => return CwdSidecar::Unreadable(format!("invalid JSON: {e}")),
    };
    match v
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(cwd) => CwdSidecar::Ok(cwd.to_string()),
        None => CwdSidecar::Unreadable("missing or empty cwd field".to_string()),
    }
}

/// Convenience helper returning `Some(cwd)` when the sidecar is readable.
pub fn read_cwd_sidecar(path: &std::path::Path) -> Option<String> {
    match read_cwd_sidecar_checked(path) {
        CwdSidecar::Ok(cwd) => Some(cwd),
        CwdSidecar::Missing | CwdSidecar::Unreadable(_) => None,
    }
}

fn reported_model(record: &Value) -> Option<String> {
    record
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty() && *m != "<synthetic>")
        .map(str::to_string)
}

fn is_thought_part(part: &Value) -> bool {
    part.get("thought")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Extract spoken/authored text and tool-result text from `message.parts`,
/// keeping `thought: true` parts out of `text` so reasoning never pollutes prose.
fn extract_text(message: Option<&Value>, is_tool_result: bool) -> (Option<String>, Vec<TextSpan>) {
    let Some(parts) = message
        .and_then(|m| m.get("parts"))
        .and_then(Value::as_array)
    else {
        return (None, Vec::new());
    };
    let mut out = String::new();
    let mut spans = Vec::new();
    for p in parts {
        if is_thought_part(p) {
            continue;
        }
        let (piece, kind) = if let Some(fr) = p.get("functionResponse") {
            (extract_function_response_text(fr), SourceKind::ToolResult)
        } else if let Some(s) = p.get("text").and_then(Value::as_str) {
            let k = if is_tool_result {
                SourceKind::ToolResult
            } else {
                SourceKind::Authored
            };
            (Some(s.to_string()), k)
        } else {
            (None, SourceKind::Authored)
        };
        let Some(piece) = piece else { continue };
        if piece.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        let start = out.len();
        out.push_str(&piece);
        spans.push(TextSpan {
            start,
            end: out.len(),
            kind,
        });
    }
    if out.is_empty() {
        (None, Vec::new())
    } else {
        (Some(out), spans)
    }
}

/// Extract `thought: true` parts into `Event::thinking`.
fn extract_thinking(message: Option<&Value>) -> Option<String> {
    let parts = message
        .and_then(|m| m.get("parts"))
        .and_then(Value::as_array)?;
    let thoughts: Vec<&str> = parts
        .iter()
        .filter(|p| is_thought_part(p))
        .filter_map(|p| p.get("text").and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .collect();
    if thoughts.is_empty() {
        None
    } else {
        Some(thoughts.join("\n\n"))
    }
}

/// Extract `functionCall` parts into generic `Action`s.
fn extract_actions(message: Option<&Value>) -> Vec<crate::Action> {
    let Some(parts) = message
        .and_then(|m| m.get("parts"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    parts
        .iter()
        .filter_map(|p| p.get("functionCall"))
        .filter_map(|fc| {
            let name = fc.get("name").and_then(Value::as_str)?;
            let args = fc.get("args").cloned().unwrap_or(Value::Null);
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
                id: fc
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

/// Extract `functionResponse` parts into generic `Outcome`s.
fn extract_outcomes(message: Option<&Value>) -> Vec<crate::Outcome> {
    let Some(parts) = message
        .and_then(|m| m.get("parts"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    parts
        .iter()
        .filter_map(|p| p.get("functionResponse"))
        .filter_map(|fr| {
            let id = fr.get("id").and_then(Value::as_str)?;
            let resp = fr.get("response");
            let failed = resp
                .and_then(|r| r.get("error"))
                .is_some_and(|e| !e.is_null());
            let body = extract_function_response_text(fr).unwrap_or_default();
            Some(crate::outcome_of(id, &body, failed))
        })
        .collect()
}

fn extract_function_response_text(fr: &Value) -> Option<String> {
    let resp = fr.get("response")?;
    if let Some(s) = resp.as_str() {
        return Some(s.to_string());
    }
    if let Some(s) = resp.get("output").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    if let Some(s) = resp.get("error").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_synthetic_fixture_and_separates_thought_and_tools() {
        let raw = include_str!("../tests/fixtures/qwen/sample.jsonl");
        let parsed = parse_transcript(raw).expect("sample fixture should parse");
        assert_eq!(parsed.missing_uuid, 0);
        let events = parsed.events;
        assert_eq!(
            events.len(),
            3,
            "system line skipped; user, assistant, tool_result kept"
        );

        assert_eq!(events[0].role, "user");
        assert_eq!(events[0].wrote, crate::Wrote::Person);
        assert_eq!(
            events[0].text.as_deref(),
            Some("Check the build status please.")
        );
        assert_eq!(events[0].thinking, None);

        assert_eq!(events[1].role, "assistant");
        assert_eq!(events[1].wrote, crate::Wrote::Soul);
        assert_eq!(events[1].model.as_deref(), Some("qwen-example-1"));
        assert_eq!(
            events[1].thinking.as_deref(),
            Some("Let me run the test suite.")
        );
        assert_eq!(events[1].text.as_deref(), Some("Running the tests now."));
        assert_eq!(events[1].actions.len(), 1);
        assert_eq!(events[1].actions[0].id, "call-001");

        assert_eq!(events[2].role, "tool_result");
        assert_eq!(events[2].wrote, crate::Wrote::Nobody);
        assert_eq!(events[2].outcomes.len(), 1);
        assert_eq!(events[2].outcomes[0].id, "call-001");
        assert!(!events[2].outcomes[0].failed);
        assert_eq!(events[2].text_provenance[0].kind, SourceKind::ToolResult);
    }

    #[test]
    fn counts_records_missing_uuid() {
        let line = r#"{"parentUuid":null,"timestamp":"2026-01-01T00:00:00Z","type":"user","message":{"role":"user","parts":[{"text":"hi"}]}}"#;
        let parsed = parse_transcript(line).expect("missing uuid should be counted, not fatal");
        assert!(parsed.events.is_empty());
        assert_eq!(parsed.missing_uuid, 1);
    }

    #[test]
    fn fails_loud_on_unknown_record_type() {
        let bad = r#"{"uuid":"u1","parentUuid":null,"timestamp":"2026-01-01T00:00:00Z","type":"mystery_event","message":{"role":"user","parts":[{"text":"hi"}]}}"#;
        let err = parse_transcript(bad).expect_err("unknown type must return Err");
        assert!(err.to_string().contains("mystery_event"));
    }

    #[test]
    fn distinguishes_missing_and_unreadable_cwd_sidecar() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen/sample.cwd.json");
        assert_eq!(
            read_cwd_sidecar_checked(&p),
            CwdSidecar::Ok("/tmp/example-soul".to_string())
        );
        let missing = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen/does-not-exist.cwd.json");
        assert_eq!(read_cwd_sidecar_checked(&missing), CwdSidecar::Missing);

        let tmp =
            std::env::temp_dir().join(format!("ravel-qwen-bad-cwd-{}.json", std::process::id()));
        std::fs::write(&tmp, "{not json").unwrap();
        assert!(matches!(
            read_cwd_sidecar_checked(&tmp),
            CwdSidecar::Unreadable(_)
        ));
        std::fs::remove_file(&tmp).ok();
    }
}
