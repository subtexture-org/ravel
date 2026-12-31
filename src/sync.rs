//! Soul-sync — the ONE blessed entrypoint that brings a soul's ravel up to
//! date. raveld runs it on its schedule; `ravel sync` runs it now.
//!
//! Two stages, both idempotent:
//!
//! 1. **Mirror** — copy new/changed session `.jsonl` files from the harness's
//!    session dir into the soul repo's transcript mirror. The mirror is
//!    dialect-scoped so other harnesses can land as siblings later:
//!
//!      `<repo>/.ravel/_ignore/transcripts/claude-code/<session>.jsonl`
//!
//!    Bytes live WITH the soul (one folder per agent, per goodlux: copying the
//!    soul folder copies the conversations), and the mirror — not the live
//!    harness dir — is what gets ingested, so the graph and the bytes it was
//!    derived from can never drift apart.
//!
//! 2. **Ingest** — project the mirror into `<repo>/.ravel/_ignore/oxigraph`.
//!    Turn-keyed IRIs + per-transcript named-graph replace make re-runs cheap
//!    and safe (only new turns add triples).
//!
//! Layout follows the stack-wide `_ignore/` pocket rule (per goodlux): inside `.ravel/`,
//! `_ignore/` holds all machine-local rebuildable-or-relocatable state and is
//! gitignored; everything else in `.ravel/` is committable. Pre-pocket installs
//! are migrated automatically by [`migrate_legacy_layout`] on every sync.
//!
//! This module owns the `.ravel/` layout; nothing else may hardcode it.

use crate::{adapter, agy, graph, qwen, reader};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// The dialect-scoped transcript mirror, relative to the soul repo root.
/// Other harnesses land as siblings of `claude-code/`.
pub const TRANSCRIPTS_SUBDIR: &str = ".ravel/_ignore/transcripts/claude-code";

/// The Gemini/Antigravity transcript mirror — sibling of `claude-code/`, named
/// for the substrate's kind as herdr reports it (per goodlux). The
/// per-dialect shelf has existed since before a second dialect did; this is its
/// first use.
pub const AGY_TRANSCRIPTS_SUBDIR: &str = ".ravel/_ignore/transcripts/agy";

/// The Qwen Code transcript mirror — sibling of `claude-code/` and `agy/`.
/// Holds each mirrored `<session-uuid>.jsonl` alongside its canonical
/// `<session-uuid>.cwd.json` sidecar.
pub const QWEN_TRANSCRIPTS_SUBDIR: &str = ".ravel/_ignore/transcripts/qwen-code";
/// Where this soul's Hermes session journals are kept.
pub const HERMES_TRANSCRIPTS_SUBDIR: &str = ".ravel/_ignore/transcripts/hermes";

/// Claude desktop / claude.ai exports, one directory per export, kept byte for
/// byte under the export's own name (`data-YYYY-MM-DD-hh-mm-ss-batch-0000`).
/// Every export ever imported stays here; a later one never replaces an
/// earlier one (per goodlux: the dump is kept in `.ravel`, and a new
/// dump months later must import without trouble).
pub const CLAUDE_AI_SUBDIR: &str = ".ravel/_ignore/transcripts/claude-ai";

/// The graph store, relative to the soul repo root.
pub const STORE_SUBDIR: &str = ".ravel/_ignore/oxigraph";

/// Pre-pocket locations of the two machine-local trees. This is
/// also git-lex's per-engine legacy list: its managed-gitignore emitter keeps
/// the whole-dir `.ravel/` entry until neither of these exists, then narrows
/// to `.ravel/_ignore/`. Transitional — dies with the fleet conversion.
const LEGACY_DIRS: [(&str, &str); 2] = [
    (".ravel/oxigraph", ".ravel/_ignore/oxigraph"),
    (".ravel/transcripts", ".ravel/_ignore/transcripts"),
];

/// Move pre-pocket trees into `.ravel/_ignore/`. Returns how many moved.
/// Fails loud when BOTH layouts hold the same tree — that's an ambiguity a
/// rename must not silently resolve (which copy is authoritative?).
pub fn migrate_legacy_layout(repo: &Path) -> Result<usize> {
    let mut moved = 0usize;
    for (old_rel, new_rel) in LEGACY_DIRS {
        let (old, new) = (repo.join(old_rel), repo.join(new_rel));
        if !old.exists() {
            continue;
        }
        if new.exists() {
            anyhow::bail!(
                "both {} and {} exist — refusing to migrate over live data; \
                 merge or remove one by hand, then re-run",
                old.display(),
                new.display()
            );
        }
        if let Some(parent) = new.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create pocket dir {}", parent.display()))?;
        }
        std::fs::rename(&old, &new)
            .with_context(|| format!("move {} → {}", old.display(), new.display()))?;
        eprintln!("[raveld] migrated {} → {}", old.display(), new.display());
        moved += 1;
    }
    Ok(moved)
}

/// How one mirrored session file relates to its source. `Growing` is the
/// by-design case (a live session's source outruns the mirror until
/// SessionEnd fires); `Stale` is the silent failure the diagnostic exists to
/// catch (source changed long ago and no hook caught up).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum MirrorState {
    Current,
    Growing,
    /// A live session whose mirror has been behind for longer than
    /// [`GROWING_DIVERGENCE_LIMIT_SECS`]. Still "growing" in mechanism, but no
    /// longer healthy: see the doc comment on that constant for why.
    GrowingLong,
    Stale,
    Missing,
}

/// A source file that still changed within this window is treated as a live
/// session (`Growing`); older divergence is `Stale`.
pub const LIVE_SESSION_WINDOW_SECS: u64 = 30 * 60;

/// How long a live session's mirror may lag before `Growing` stops counting as
/// healthy.
///
/// **Why this exists.** Without a duration, `Growing` asks only "is the
/// source still being written?" and never "for how long has the mirror been
/// behind?", so a 20-minute-old live session and a session left open for three
/// weeks print the same green output, while that conversation exists in
/// exactly one place on disk. Every component does what it was built to do;
/// the check must also ask that one question.
///
/// Three days is chosen to sit well clear of a long working session (souls here
/// run day-long ones routinely) while catching the real failure — a session
/// nobody has ended, whose SessionEnd hook therefore has not fired since it
/// opened. The backup is not broken; it is deferred indefinitely, which for a
/// custody engine is the same thing said politely.
pub const GROWING_DIVERGENCE_LIMIT_SECS: u64 = 3 * 24 * 60 * 60;

/// Classify one source file against its mirror.
///
/// `divergence_age_secs` answers "how long has the mirror been out of date?".
/// It is the mirror file's
/// own age when a mirror exists (it was last correct when it was written), and
/// the source's age since creation when no mirror exists (it has never been
/// correct). `None` when the filesystem could not supply it, which downgrades
/// to duration-blind behaviour rather than inventing a number.
pub fn classify_mirror_file(
    src_len: u64,
    mirror_len: Option<u64>,
    src_age_secs: u64,
    divergence_age_secs: Option<u64>,
) -> MirrorState {
    let live = src_age_secs <= LIVE_SESSION_WINDOW_SECS;
    let lagging_long = divergence_age_secs
        .map(|d| d > GROWING_DIVERGENCE_LIMIT_SECS)
        .unwrap_or(false);
    match mirror_len {
        Some(m) if m == src_len => MirrorState::Current,
        None if live && lagging_long => MirrorState::GrowingLong,
        None if live => MirrorState::Growing,
        None => MirrorState::Missing,
        Some(_) if live && lagging_long => MirrorState::GrowingLong,
        Some(_) if live => MirrorState::Growing,
        Some(_) => MirrorState::Stale,
    }
}

/// Seconds since a `SystemTime`, saturating at zero for clock skew.
fn secs_since(t: std::time::SystemTime, now: std::time::SystemTime) -> u64 {
    now.duration_since(t).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Default)]
pub struct SyncStats {
    pub mirrored: usize,
    pub unchanged: usize,
    pub sessions: usize,
    pub turns: usize,
    pub keys: usize,
    /// Mirror files skipped at ingest because the manifest shows them
    /// unchanged since their last successful ingest.
    pub skipped: usize,
    /// Dated copies (`YYYY-MM-DD-<session>.jsonl`) left out because the
    /// current `<session>.jsonl` begins with every byte of them.
    pub superseded: usize,
    /// Transcripts this pass could not parse, as `path: reason`. One bad file
    /// is reported and skipped; the rest of the soul still syncs.
    pub failed: Vec<String>,
    /// The Gemini/Antigravity half, counted separately so a green claude-side
    /// number can never stand in for an agy-side one.
    pub agy: AgyStats,
    /// The Qwen Code half, counted separately for the same reason.
    pub qwen: QwenStats,
    /// The Hermes half, same reason.
    pub hermes: HermesStats,
    /// The claude.ai export half, same reason.
    pub claude_ai: ClaudeAiStats,
    /// Mirror files of this soul that hold turns taken in another soul's
    /// folder, with that soul's folder: what the other soul's pass reads.
    pub handed_out: Vec<(PathBuf, PathBuf)>,
}

/// What one soul's pass needs to know about the others on this machine.
#[derive(Debug, Default, Clone)]
pub struct Neighbours {
    /// Every other registered soul's folder.
    pub others: Vec<PathBuf>,
    /// Mirror files in other souls that hold turns taken in this soul's
    /// folder, as other passes reported them.
    pub handed: Vec<PathBuf>,
}

/// What the claude.ai pass did.
#[derive(Debug, Default)]
pub struct ClaudeAiStats {
    /// Exports present under [`CLAUDE_AI_SUBDIR`].
    pub exports: usize,
    /// Conversations (re)projected this pass: new, or grown since last time.
    pub conversations: usize,
    pub turns: usize,
    /// Conversations already in the graph at their newest version.
    pub skipped: usize,
    /// `id: reason`; one bad conversation never stops the rest.
    pub failed: Vec<String>,
}

/// What the agy pass did. `unattributed` is the load-bearing field: a
/// conversation on disk that no map ties to a repo is NOT backed up, and a
/// summary that omits it would be another instrument printing OK over missing
/// data.
#[derive(Debug, Default)]
pub struct AgyStats {
    pub mirrored: usize,
    pub unchanged: usize,
    pub sessions: usize,
    pub turns: usize,
    pub skipped: usize,
    /// Conversations whose transcripts exist but whose owning workspace could
    /// not be determined; reported by id, never silently skipped.
    pub unattributed: Vec<String>,
    /// Conversations ingested from a `transcript.jsonl` that declares
    /// truncation with no `transcript_full.jsonl` beside it — the only copy is
    /// lossy and ravel says so.
    pub lossy: Vec<String>,
    /// Total `step_index` holes recorded across this soul's conversations.
    /// Expected to be roughly one per conversation; a spike means something else.
    pub gaps: usize,
    /// Conversations this pass could not mirror or ingest, as `id: reason`.
    /// One bad conversation is reported and skipped; the rest of the soul is
    /// still synced. Refusing is right; refusing everything is not.
    pub failed: Vec<String>,
}

/// What the Qwen Code pass did. `unattributed` holds chats whose `.cwd.json`
/// sidecar is missing or empty — never guessed from the encoded folder name.
#[derive(Debug, Default)]
pub struct QwenStats {
    pub mirrored: usize,
    pub unchanged: usize,
    pub sessions: usize,
    pub turns: usize,
    pub skipped: usize,
    /// Sessions whose `.jsonl` exists on disk without a valid `.cwd.json`
    /// sidecar; reported by id, never silently skipped or guessed.
    pub unattributed: Vec<String>,
    /// Sessions this pass could not mirror or ingest, as `id: reason`.
    pub failed: Vec<String>,
}

/// Where Claude Code keeps this soul repo's session logs:
/// `~/.claude/projects/<slug>`, slug = the absolute repo path with `/`→`-`.
/// (Claude-code dialect knowledge — that's why it lives here, not in a hook.)
pub fn claude_sessions_dir_for(repo: &Path) -> Result<PathBuf> {
    let abs = repo
        .canonicalize()
        .with_context(|| format!("canonicalize soul repo {}", repo.display()))?;
    // Claude Code turns `/` AND `.` into `-`: spaceG.O.A.T. is filed under
    // spaceG-O-A-T-, TR1P.L3X under TR1P-L3X.
    let slug = abs.to_string_lossy().replace(['/', '.'], "-");
    let home = std::env::var("HOME").context("HOME not set")?;
    Ok(PathBuf::from(home)
        .join(".claude")
        .join("projects")
        .join(slug))
}

/// Copy every top-level `*.jsonl` in `src` into `dst` when missing or grown.
/// A session JSONL only ever grows, so a SMALLER source is a stale snapshot
/// (e.g. a frozen Raw/ archive of a session the mirror holds in fuller form)
/// — never let it regress the mirror; warn and keep the fuller copy.
/// Returns (copied, unchanged).
/// Every `.jsonl` under `root`, recursively, sorted. Claude Code nests
/// subagent and workflow transcripts under a session's directory
/// (`<session>/subagents/*.jsonl`, `<session>/wf_*/*.jsonl`); a flat listing
/// misses them, and a session folder can hold hundreds of nested
/// transcripts.
pub fn walk_jsonl(root: &Path) -> Vec<PathBuf> {
    fn go(dir: &Path, out: &mut Vec<PathBuf>) {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            // A folder that is not there holds nothing; one that cannot be
            // read holds transcripts nobody is backing up.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                eprintln!(
                    "[raveld] cannot read {}: {e}; nothing under it is backed up",
                    dir.display()
                );
                return;
            }
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                go(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    go(root, &mut out);
    out.sort();
    out
}

fn mirror_jsonl(src: &Path, dst: &Path) -> Result<(usize, usize)> {
    std::fs::create_dir_all(dst).with_context(|| format!("create mirror dir {}", dst.display()))?;
    let (mut copied, mut unchanged) = (0usize, 0usize);
    for path in walk_jsonl(src) {
        let Ok(rel) = path.strip_prefix(src) else {
            continue;
        };
        if mirror_one(&path, &dst.join(rel))? {
            copied += 1;
        } else {
            unchanged += 1;
        }
    }
    Ok((copied, unchanged))
}

/// Bring one mirror file up to its source. True when bytes were copied.
/// Where a file handed over from another soul's mirror goes in this one: at
/// the same path relative to the mirror, so a subagent's transcript stays
/// under `<session>/subagents/`, where the memory reader knows to leave it
/// out. A path outside any mirror has no place here: flattening it to its
/// file name is how two subagents' files could collide, so it is refused.
fn mirror_relative(from: &Path) -> Option<PathBuf> {
    let rel = from
        .ancestors()
        .find(|a| a.ends_with(TRANSCRIPTS_SUBDIR))
        .and_then(|root| from.strip_prefix(root).ok())
        .map(Path::to_path_buf);
    if rel.is_none() {
        eprintln!(
            "[raveld] not copying {}: a handed file must come from another soul's mirror",
            from.display()
        );
    }
    rel
}

fn mirror_one(path: &Path, to: &Path) -> Result<bool> {
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create mirror dir {}", parent.display()))?;
    }
    let src_len = std::fs::metadata(path)?.len();
    match std::fs::metadata(to).map(|m| m.len()) {
        Ok(dst_len) if dst_len == src_len => Ok(false),
        Ok(dst_len) if dst_len > src_len => {
            // Said once per file for as long as the process runs: the source
            // stays shorter for good, and a daemon passes every few seconds.
            static SAID: std::sync::Mutex<Option<std::collections::HashSet<PathBuf>>> =
                std::sync::Mutex::new(None);
            let first = SAID
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Default::default)
                .insert(to.to_path_buf());
            if first {
                eprintln!(
                    "[raveld] REFUSING to shrink mirror of {} ({dst_len} → {src_len} bytes): source looks like a stale snapshot; mirror keeps the fuller copy",
                    to.display()
                );
            }
            Ok(false)
        }
        // The usual case for a live session: the source is the mirror plus
        // new lines. Only those bytes are copied, so a large live session
        // is not copied whole for every line added to it.
        Ok(dst_len) if dst_len > 0 && same_bytes_before(path, to, dst_len) => {
            append_after(path, to, dst_len)
                .with_context(|| format!("extend {} from {}", to.display(), path.display()))?;
            Ok(true)
        }
        _ => {
            std::fs::copy(path, to)
                .with_context(|| format!("copy {} → {}", path.display(), to.display()))?;
            Ok(true)
        }
    }
}

/// How many bytes before an offset are compared or fingerprinted to decide
/// that a file still begins the way it did.
const LOOK_BACK: u64 = 64 * 1024;

fn bytes_before(path: &Path, off: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let start = off.saturating_sub(LOOK_BACK);
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; (off - start) as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Whether two files hold the same last [`LOOK_BACK`] bytes before `off`.
/// Any failure to read is a no: the caller then copies the whole file.
/// True when the mirror is longer than its source and begins with what the
/// source ends with: the source was cut back and the mirror kept the rest.
fn mirror_holds_more(source: &Path, src_len: u64, mirror: &Path, mirror_len: u64) -> bool {
    mirror_len > src_len && src_len > 0 && same_bytes_before(source, mirror, src_len)
}

fn same_bytes_before(a: &Path, b: &Path, off: u64) -> bool {
    match (bytes_before(a, off), bytes_before(b, off)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// Append to `dst` everything `src` holds after byte `off`.
fn append_after(src: &Path, dst: &Path, off: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut from = std::fs::File::open(src)?;
    from.seek(SeekFrom::Start(off))?;
    let mut to = std::fs::OpenOptions::new().append(true).open(dst)?;
    std::io::copy(&mut from, &mut to)?;
    Ok(())
}

/// A number that stands for the [`LOOK_BACK`] bytes of `path` before `off`.
/// Kept in the manifest beside a transcript's loaded length: the same number
/// next pass means the part already loaded is still there unchanged.
pub(crate) fn mark_before(path: &Path, off: u64) -> Option<u64> {
    use sha2::{Digest, Sha256};
    let d = Sha256::digest(bytes_before(path, off).ok()?);
    Some(u64::from_be_bytes(d[..8].try_into().ok()?))
}

/// The part of a transcript to load this pass.
struct Unread {
    /// The byte this reading starts at; 0 means the whole file.
    from: u64,
    /// The byte after the last complete line read.
    upto: u64,
    text: String,
}

/// Read `path` from `from` to its last complete line. A last line with no
/// newline is taken when it is whole JSON and left for the next pass when it
/// is not (the client was caught mid-write).
fn read_unread(path: &Path, from: u64) -> Result<Unread> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(from))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    if !bytes.ends_with(b"\n") {
        let cut = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        let whole = serde_json::from_slice::<serde_json::Value>(&bytes[cut..]).is_ok();
        if !whole {
            bytes.truncate(cut);
        }
    }
    let upto = from + bytes.len() as u64;
    let text = String::from_utf8(bytes).context("transcript is not UTF-8")?;
    Ok(Unread { from, upto, text })
}

/// The folder a Claude Code session was sitting in for each of its turns, by
/// turn id: the `cwd` of the last prompt before the turn. A prompt is a user
/// record that a person, a peer or the harness typed, not a tool's result, so
/// a command that changes directory for a moment does not move the turns
/// around it. Turns before the first prompt take the first `cwd` written.
fn sittings(jsonl: &str) -> std::collections::HashMap<String, String> {
    use serde_json::Value;
    let mut at: Option<String> = None;
    let mut out = std::collections::HashMap::new();
    for line in jsonl.lines() {
        let Ok(o) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        let t = o.get("type").and_then(Value::as_str).unwrap_or("");
        if t != "user" && t != "assistant" {
            continue;
        }
        let prompt = t == "user"
            && o.get("toolUseResult").is_none()
            && match o.pointer("/message/content") {
                Some(Value::String(_)) => true,
                Some(Value::Array(blocks)) => blocks
                    .iter()
                    .any(|b| b.get("type").and_then(Value::as_str) == Some("text")),
                _ => false,
            };
        if let Some(c) = o.get("cwd").and_then(Value::as_str) {
            if at.is_none() || prompt {
                at = Some(c.to_string());
            }
        }
        if let (Some(id), Some(a)) = (o.get("uuid").and_then(Value::as_str), &at) {
            out.insert(id.to_string(), a.clone());
        }
    }
    out
}

/// Whose folder a turn was taken in.
#[derive(Debug, PartialEq, Eq)]
enum Place {
    Here,
    /// The other soul at this index of [`Neighbours::others`].
    Other(usize),
    /// No registered soul's folder: a code repository, a home folder.
    Nowhere,
}

/// Where `cwd` lies: in `here`, in one of `others`, or in no soul's folder.
/// Every path is compared both as written and with its links resolved,
/// because repos are reached through a link as well as directly, and without
/// regard to case, because this disk ignores case. When one soul's folder
/// lies inside another's, the deeper folder wins.
fn place_of(cwd: &str, here: &Path, others: &[PathBuf]) -> Place {
    let forms = |p: &Path| -> Vec<String> {
        let mut v = vec![p.to_string_lossy().to_lowercase()];
        if let Ok(real) = std::fs::canonicalize(p) {
            v.push(real.to_string_lossy().to_lowercase());
        }
        v.iter_mut().for_each(|f| {
            while f.len() > 1 && f.ends_with('/') {
                f.pop();
            }
        });
        v
    };
    let cwd_forms = forms(Path::new(cwd));
    // How deep `folder` matches `cwd`, if it holds it at all.
    let depth = |folder: &Path| -> Option<usize> {
        let fs = forms(folder);
        cwd_forms
            .iter()
            .flat_map(|c| fs.iter().map(move |f| (c, f)))
            .filter(|(c, f)| c == f || c.starts_with(&format!("{f}/")))
            .map(|(_, f)| f.len())
            .max()
    };
    let mut best: Option<(usize, Place)> = depth(here).map(|d| (d, Place::Here));
    for (i, o) in others.iter().enumerate() {
        if let Some(d) = depth(o) {
            if best.as_ref().is_none_or(|(b, _)| d > *b) {
                best = Some((d, Place::Other(i)));
            }
        }
    }
    best.map_or(Place::Nowhere, |(_, p)| p)
}

/// Whether a stretch of transcript was taken, even in part, in one of
/// `others`: each distinct `cwd` it names is placed, so a folder reached
/// through a link is found as well as one named directly.
fn names_another_soul(jsonl: &str, here: &Path, others: &[PathBuf]) -> bool {
    if others.is_empty() {
        return false;
    }
    let mut seen = std::collections::HashSet::new();
    let mut rest = jsonl;
    while let Some(i) = rest.find("\"cwd\":\"") {
        rest = &rest[i + 7..];
        let Some(end) = rest.find('"') else { break };
        let cwd = &rest[..end];
        if seen.insert(cwd) && matches!(place_of(cwd, here, others), Place::Other(_)) {
            return true;
        }
        rest = &rest[end..];
    }
    false
}

/// The turns of mirror file `name` (its path under the Claude Code mirror)
/// that belong to another soul, by what this soul's last pass recorded: all
/// turns not taken here, for a file handed over from another soul; the turns
/// taken in another soul's folder, for this soul's own file. `None` for a file
/// that holds only this soul's turns, which is nearly every file. An error
/// when the file is known to be shared and cannot be read: its turns must not
/// then pass for this soul's own.
pub(crate) fn turns_of_other_souls(
    repo: &Path,
    name: &str,
) -> Result<Option<std::collections::HashSet<String>>> {
    let manifest = read_manifest(repo);
    let handed = manifest.contains_key(&format!("handed:{name}"));
    let away_key = format!("foreign:{name} ");
    let away: Vec<PathBuf> = manifest
        .keys()
        .filter_map(|k| k.strip_prefix(&away_key).map(PathBuf::from))
        .collect();
    if !handed && away.is_empty() {
        return Ok(None);
    }
    let file = repo.join(TRANSCRIPTS_SUBDIR).join(name);
    let text = std::fs::read_to_string(&file)
        .with_context(|| format!("read {} to tell whose turns it holds", file.display()))?;
    let mut places: std::collections::HashMap<String, Place> = Default::default();
    Ok(Some(
        sittings(&text)
            .into_iter()
            .filter(|(_, cwd)| {
                match places
                    .entry(cwd.clone())
                    .or_insert_with(|| place_of(cwd, repo, &away))
                {
                    Place::Here => false,
                    Place::Other(_) => true,
                    Place::Nowhere => handed,
                }
            })
            .map(|(id, _)| id)
            .collect(),
    ))
}

/// The events of transcript `id` that no other transcript in the store holds.
/// A turn is its uuid, and Claude Code writes the same uuid into more than one
/// file: a resumed session starts with a copy of the conversation it resumes,
/// and a compaction or side question (`subagents/agent-acompact-…`,
/// `agent-aside_question-…`) with a copy of its parent. Loaded as written, each
/// copy would put its turns in the store twice. The first file to bring a
/// turn in owns it; a later copy leaves it out. The store says which graph holds a
/// turn, so no other record
/// of ownership is kept.
fn owned_here(
    store: &oxigraph::store::Store,
    names: &crate::names::Names,
    id: &str,
    events: Vec<crate::Event>,
) -> Result<Vec<crate::Event>> {
    use oxigraph::model::{GraphName, NamedNode, NamedOrBlankNodeRef, TermRef};
    let here = NamedNode::new(graph::transcript_graph_iri(names, id))?;
    let rdf_type = NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")?;
    let turn = NamedNode::new(format!("{}Turn", crate::RAVEL_NS))?;
    let mut out = Vec::with_capacity(events.len());
    for e in events {
        let s = NamedNode::new(names.turn(&e.event_id))?;
        let elsewhere = store
            .quads_for_pattern(
                Some(NamedOrBlankNodeRef::from(s.as_ref())),
                Some(rdf_type.as_ref()),
                Some(TermRef::from(turn.as_ref())),
                None,
            )
            .filter_map(|q| q.ok())
            .any(|q| q.graph_name != GraphName::NamedNode(here.clone()));
        if !elsewhere {
            out.push(e);
        }
    }
    Ok(out)
}

/// The current file a dated copy is an older version of, when it is one:
/// `YYYY-MM-DD-<session>.jsonl` beside `<session>.jsonl`, and every byte of
/// the dated copy is the start of the current file. A copy that differs
/// anywhere may hold turns the current file has lost, and is kept in the store.
fn superseded_by(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let b = name.as_bytes();
    let dated = b.len() > 11
        && b[..10].iter().enumerate().all(|(i, c)| {
            if i == 4 || i == 7 {
                *c == b'-'
            } else {
                c.is_ascii_digit()
            }
        })
        && b[10] == b'-';
    if !dated {
        return None;
    }
    let current = path.with_file_name(&name[11..]);
    starts(&current, path).then_some(current)
}

/// The subagent transcript a flat copy at the top of the mirror stands in
/// for, when it is one: `agent-<id>.jsonl` directly under the mirror, whose
/// records name the session it ran in, and `<session>/subagents/agent-<id>.jsonl`
/// holds every byte of it. Earlier builds copied a handed subagent file to the
/// top under its bare name; that copy loads first and claims the turns, so
/// their own file is left without them. An `agent-` file with no such twin is
/// a subagent in the older layout and is kept.
fn flat_subagent_copy(mirror: &Path, path: &Path) -> Option<PathBuf> {
    use std::io::BufRead;
    if path.parent()? != mirror {
        return None;
    }
    let name = path.file_name()?.to_str()?;
    if !name.starts_with("agent-") {
        return None;
    }
    let session = std::io::BufReader::new(std::fs::File::open(path).ok()?)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(&l).ok())
        .find_map(|o| o.get("sessionId")?.as_str().map(str::to_string))?;
    if session.is_empty() || session.contains(['/', '\\']) || session.starts_with('.') {
        return None;
    }
    let twin = mirror.join(&session).join("subagents").join(name);
    starts(&twin, path).then_some(twin)
}

/// Whether `whole` begins with every byte of `part`.
fn starts(whole: &Path, part: &Path) -> bool {
    use std::io::Read;
    let (Ok(p), Ok(w)) = (std::fs::metadata(part), std::fs::metadata(whole)) else {
        return false;
    };
    if p.len() > w.len() {
        return false;
    }
    let (Ok(mut a), Ok(mut c)) = (std::fs::File::open(part), std::fs::File::open(whole)) else {
        return false;
    };
    let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let Ok(n) = a.read(&mut x) else {
            return false;
        };
        if n == 0 {
            return true;
        }
        if c.read_exact(&mut y[..n]).is_err() || x[..n] != y[..n] {
            return false;
        }
    }
}

/// Per-transcript ingest bookkeeping: `<filename>\t<bytes>` per line, living
/// in the pocket beside the store. Sync state, not graph data — the store
/// stays a pure projection of the bytes, and no ontology term is spent on
/// operational bookkeeping.
const INGEST_MANIFEST: &str = ".ravel/_ignore/ingest-manifest.tsv";

fn read_manifest(repo: &Path) -> std::collections::HashMap<String, u64> {
    read_tsv(&repo.join(INGEST_MANIFEST))
        .into_iter()
        .filter_map(|(k, v)| Some((k, v.parse().ok()?)))
        .collect()
}

fn write_manifest(repo: &Path, m: &std::collections::HashMap<String, u64>) -> Result<()> {
    let m = m.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
    write_tsv(&repo.join(INGEST_MANIFEST), &m)
}

// ─────────────────────────── Gemini / Antigravity ───────────────────────────
//
// The agy half of sync. Structurally the same two stages as the claude-code
// half — mirror the bytes into the soul, then project the mirror — but three
// things differ, each for a measured reason:
//
//   1. **Attribution is a lookup, not a path slug.** Claude Code files sessions
//      in a directory named after the repo path. Antigravity files them by
//      conversation UUID under one flat store, so which soul a conversation
//      belongs to must be read from `history.jsonl`.
//   2. **Change detection is by CONTENT HASH, not size.** The client rewrites a
//      step's line in place (`RUNNING` → `DONE`) rather than appending a
//      correction, so bytes change without the file growing. Size comparison —
//      correct for an append-only claude log — is unsound here.
//   3. **No anti-shrink guard.** That guard exists because a frozen archive can
//      be smaller than a live mirror. An in-place rewrite may legitimately
//      shrink the file, and the agy source is always the live store rather than
//      an archive, so the guard would block correct updates and catch nothing.

/// The Antigravity CLI store root.
pub fn agy_store_root() -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME not set")?;
    Ok(PathBuf::from(home).join(".gemini").join("antigravity-cli"))
}

/// One conversation's transcript, resolved to the file ravel will actually read.
#[derive(Debug, Clone)]
pub struct AgyConversation {
    pub id: String,
    /// `transcript_full.jsonl` when it exists, else `transcript.jsonl`.
    pub source: PathBuf,
    /// True when the chosen source is a `transcript.jsonl` with no full
    /// counterpart. Whether that is actually lossy is only known after parsing
    /// (it depends on `truncated_fields` markers), so this only flags the
    /// *possibility* — [`sync_agy`] resolves it against the parse.
    pub short_only: bool,
}

/// Resolve the transcript file for one conversation, preferring the untruncated
/// copy. Returns `None` when the conversation folder holds neither.
pub fn agy_transcript_for(brain: &Path, conversation_id: &str) -> Option<AgyConversation> {
    let logs = brain
        .join(conversation_id)
        .join(".system_generated")
        .join("logs");
    let full = logs.join("transcript_full.jsonl");
    if full.is_file() {
        return Some(AgyConversation {
            id: conversation_id.to_string(),
            source: full,
            short_only: false,
        });
    }
    let short = logs.join("transcript.jsonl");
    short.is_file().then(|| AgyConversation {
        id: conversation_id.to_string(),
        source: short,
        short_only: true,
    })
}

/// Which conversations belong to which workspace, read from the CLI's
/// `history.jsonl` — one JSON object per user prompt carrying `workspace` and
/// `conversationId`. This is the agy analogue of Claude Code's path slug, and
/// unlike `conversation_summaries.db` (which is no longer
/// written) it is current.
///
/// Returns `workspace path → conversation ids`, in first-seen order.
///
/// Every soul's pass asks for the same file, so it is parsed once and kept
/// until its size or modification time changes.
pub fn agy_workspace_map(store_root: &Path) -> Result<Vec<(String, Vec<String>)>> {
    type Held = (
        u64,
        Option<std::time::SystemTime>,
        Vec<(String, Vec<String>)>,
    );
    static HELD: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, Held>>,
    > = std::sync::OnceLock::new();
    let path = store_root.join("history.jsonl");
    let meta = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let stamp = (meta.len(), meta.modified().ok());
    let held = HELD.get_or_init(Default::default);
    if let Some((len, at, map)) = held.lock().ok().and_then(|h| h.get(&path).cloned()) {
        if (len, at) == stamp {
            return Ok(map);
        }
    }
    let map = parse_agy_history(&path)?;
    if let Ok(mut h) = held.lock() {
        h.insert(path, (stamp.0, stamp.1, map.clone()));
    }
    Ok(map)
}

fn parse_agy_history(path: &Path) -> Result<Vec<(String, Vec<String>)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut order: Vec<String> = Vec::new();
    let mut map: std::collections::HashMap<String, Vec<String>> = Default::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(o) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let (Some(ws), Some(cid)) = (
            o.get("workspace").and_then(|v| v.as_str()),
            o.get("conversationId").and_then(|v| v.as_str()),
        ) else {
            continue; // a prompt logged before a conversation existed
        };
        let entry = map.entry(ws.to_string()).or_insert_with(|| {
            order.push(ws.to_string());
            Vec::new()
        });
        if !entry.iter().any(|c| c == cid) {
            entry.push(cid.to_string());
        }
    }
    Ok(order
        .into_iter()
        .map(|ws| {
            let ids = map.remove(&ws).unwrap_or_default();
            (ws, ids)
        })
        .collect())
}

/// The conversations belonging to `repo`, plus the ones on disk that no map
/// could place.
///
/// The unattributed list is deliberately part of the return value rather than a
/// silent filter. `history.jsonl` only records conversations that logged a user
/// prompt through it; a conversation older than that appears nowhere in it.
/// Such a conversation is NOT backed up, and an instrument must not print a
/// clean number over data it never counted.
///
/// KNOWN GAP, stated rather than papered over: `conversation_summaries.db` does
/// carry `workspace_uris` for exactly the conversations `history.jsonl` misses.
/// Reading it needs a SQLite dependency in a binary that is installed once and
/// shared by every soul on the machine, so that is a deliberate follow-up
/// decision, not an oversight. Until then the ids are reported and the fix is
/// one command, named in the message.
pub fn agy_conversations_for(repo: &Path) -> Result<(Vec<AgyConversation>, Vec<String>)> {
    agy_conversations_in(&agy_store_root()?, repo)
}

/// [`agy_conversations_for`] against a named store root.
///
/// A conversation is this soul's on either of two grounds:
///   - **by workspace**: `history.jsonl` records it under a folder that is
///     this repo today;
///   - **proven**: this repo's mirror already holds it, and every folder it
///     is recorded under is gone. `history.jsonl` keeps the path a prompt was
///     typed in, for good, so renaming a soul's folder leaves all its older
///     conversations pointing at a folder that no longer exists. Without this
///     they would belong to no soul and stop being read, with nothing said.
///     The mirror sits inside
///     the repo and moves with it, and conversation ids are unique, so a copy
///     already here is evidence, the same rule the claude-code side uses for
///     a renamed session directory ([`sibling_slugs_for`]).
///
/// A conversation whose folder still exists somewhere else is never claimed
/// this way: it has a live owner.
fn agy_conversations_in(root: &Path, repo: &Path) -> Result<(Vec<AgyConversation>, Vec<String>)> {
    let brain = root.join("brain");
    if !brain.is_dir() {
        return Ok((Vec::new(), Vec::new()));
    }
    let abs = repo
        .canonicalize()
        .with_context(|| format!("canonicalize soul repo {}", repo.display()))?;

    let map = agy_workspace_map(root)?;
    let mut mine: Vec<AgyConversation> = Vec::new();
    let mut placed: std::collections::HashSet<String> = Default::default();
    let mut taken: std::collections::HashSet<String> = Default::default();
    // Conversations recorded under at least one folder that still exists.
    let mut housed: std::collections::HashSet<String> = Default::default();
    for (ws, ids) in &map {
        let at = Path::new(ws).canonicalize().ok();
        let same = at.as_ref() == Some(&abs);
        for id in ids {
            placed.insert(id.clone());
            if at.is_some() {
                housed.insert(id.clone());
            }
            if same && taken.insert(id.clone()) {
                if let Some(c) = agy_transcript_for(&brain, id) {
                    mine.push(c);
                }
            }
        }
    }
    let mirror = repo.join(AGY_TRANSCRIPTS_SUBDIR);
    for id in placed.iter().filter(|id| !housed.contains(*id)) {
        if mirror.join(format!("{id}.jsonl")).is_file() && taken.insert(id.clone()) {
            if let Some(c) = agy_transcript_for(&brain, id) {
                mine.push(c);
            }
        }
    }

    // A conversation `history.jsonl` does not name is still placed when
    // another conversation started it: it goes wherever the one that began
    // the chain went.
    let typed_here = taken.clone();
    let indexed = agy_index_starters(root)?;
    let mut unattributed: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&brain).with_context(|| format!("read {}", brain.display()))? {
        let path = entry?.path();
        if !path.is_dir() {
            continue;
        }
        let Some(id) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if placed.contains(id) {
            continue;
        }
        let Some(c) = agy_transcript_for(&brain, id) else {
            continue;
        };
        match agy_first_starter(&brain, &c, &placed, &indexed) {
            Some(first) if typed_here.contains(&first) => {
                if taken.insert(id.to_string()) {
                    mine.push(c);
                }
            }
            Some(_) => {} // started from a conversation some other folder holds
            None => unattributed.push(id.to_string()),
        }
    }
    mine.sort_by(|a, b| a.id.cmp(&b.id));
    unattributed.sort();
    Ok((mine, unattributed))
}

/// The id of the conversation that started this one, for a conversation an
/// agent started (Antigravity's `invoke_subagent`). Such a conversation has
/// no line typed by a person; its first line is a `SYSTEM_MESSAGE` whose
/// content carries `[Message] timestamp=… sender=<conversation id> …`.
/// None for a conversation a person started, and for a first line that is
/// not yet whole.
pub fn agy_started_by(source: &Path) -> Option<String> {
    use std::io::BufRead;
    static KNOWN: std::sync::Mutex<Option<std::collections::HashMap<PathBuf, Option<String>>>> =
        std::sync::Mutex::new(None);
    if let Some(k) = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        if let Some(v) = k.get(source) {
            return v.clone();
        }
    }
    let mut line = String::new();
    std::io::BufReader::new(std::fs::File::open(source).ok()?)
        .read_line(&mut line)
        .ok()?;
    if !line.ends_with('\n') {
        return None; // still being written; ask again next time
    }
    let found = starter_in_first_line(&line);
    // A conversation's first line never changes, so it is read once.
    KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(source.to_path_buf(), found.clone());
    found
}

fn starter_in_first_line(line: &str) -> Option<String> {
    let o: serde_json::Value = serde_json::from_str(line).ok()?;
    if o.get("type")?.as_str()? != "SYSTEM_MESSAGE" {
        return None;
    }
    let content = o.get("content")?.as_str()?;
    let message = content
        .lines()
        .find_map(|l| l.strip_prefix("[Message] timestamp="))?;
    let id = message.split(' ').find_map(|w| w.strip_prefix("sender="))?;
    let plain = id.len() == 36 && id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-');
    plain.then(|| id.to_string())
}

/// Follow [`agy_started_by`] back to a conversation `history.jsonl` names.
/// None when the chain ends anywhere else.
fn agy_first_starter(
    brain: &Path,
    c: &AgyConversation,
    placed: &std::collections::HashSet<String>,
    indexed: &std::collections::HashMap<String, String>,
) -> Option<String> {
    // The transcript's own first line where it names a starter; otherwise
    // what Antigravity's index recorded.
    let starter = |id: &str, source: Option<&Path>| {
        source
            .and_then(agy_started_by)
            .or_else(|| indexed.get(id).cloned())
    };
    let mut at = starter(&c.id, Some(&c.source))?;
    for _ in 0..32 {
        if placed.contains(&at) {
            return Some(at);
        }
        let t = agy_transcript_for(brain, &at);
        at = starter(&at, t.as_ref().map(|t| t.source.as_path()))?;
    }
    None
}

/// Which conversation started each one, as Antigravity's own index
/// (`conversation_summaries.db`) records it. A conversation started from a
/// workflow script opens like one a person typed, so its transcript names no
/// starter and the index holds the only link. Empty when the index, or the
/// columns, are not there.
fn agy_index_starters(root: &Path) -> Result<std::collections::HashMap<String, String>> {
    type Map = std::collections::HashMap<String, String>;
    type Stamp = [Option<(u64, Option<std::time::SystemTime>)>; 2];
    static HELD: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<PathBuf, (Stamp, Map)>>,
    > = std::sync::OnceLock::new();
    let db = root.join("conversation_summaries.db");
    if !db.is_file() {
        return Ok(Map::new());
    }
    let of = |p: PathBuf| {
        std::fs::metadata(p)
            .ok()
            .map(|m| (m.len(), m.modified().ok()))
    };
    let stamp: Stamp = [
        of(db.clone()),
        of(root.join("conversation_summaries.db-wal")),
    ];
    let held = HELD.get_or_init(Default::default);
    if let Some((was, map)) = held.lock().ok().and_then(|h| h.get(&db).cloned()) {
        if was == stamp {
            return Ok(map);
        }
    }
    let map = crate::hermes::snapshot(&db, |conn| {
        let mut cols = Vec::new();
        {
            let mut st =
                conn.prepare("SELECT name FROM pragma_table_info('conversation_summaries')")?;
            for name in st.query_map([], |r| r.get::<_, String>(0))? {
                cols.push(name?);
            }
        }
        // The nearest starter first: a parent where one is recorded, else
        // whoever spawned it.
        let wanted: Vec<&str> = ["parent_conversation_id", "spawner_conversation_id"]
            .into_iter()
            .filter(|c| cols.iter().any(|have| have == c))
            .collect();
        let mut map = Map::new();
        if wanted.is_empty() || !cols.iter().any(|c| c == "conversation_id") {
            return Ok(map);
        }
        let sql = format!(
            "SELECT conversation_id, {} FROM conversation_summaries",
            wanted.join(", ")
        );
        let mut st = conn.prepare(&sql)?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let Some(id) = r.get::<_, Option<String>>(0)? else {
                continue;
            };
            for i in 1..=wanted.len() {
                let by = r.get::<_, Option<String>>(i)?.unwrap_or_default();
                if !by.is_empty() && by != id {
                    map.insert(id, by);
                    break;
                }
            }
        }
        Ok(map)
    })
    .with_context(|| format!("read {}", db.display()))?;
    if let Ok(mut h) = held.lock() {
        h.insert(db, (stamp, map.clone()));
    }
    Ok(map)
}

/// Hex sha256 of a file's bytes — the agy shelf's change detector.
fn file_sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

/// Per-conversation ingest bookkeeping for the agy shelf: `<id>\t<sha256>`.
/// A SEPARATE file from the claude-code manifest on purpose — that one stores a
/// byte length, this one a content hash, and one file holding two silently
/// different meanings in the same column is exactly the kind of ambiguity that
/// reads fine until it doesn't.
const AGY_MANIFEST: &str = ".ravel/_ignore/ingest-manifest-agy.tsv";

fn read_agy_manifest(repo: &Path) -> std::collections::HashMap<String, String> {
    read_tsv(&repo.join(AGY_MANIFEST))
}

fn write_agy_manifest(repo: &Path, m: &std::collections::HashMap<String, String>) -> Result<()> {
    write_tsv(&repo.join(AGY_MANIFEST), m)
}

/// The first five of a list for a status line, with a count of the rest: a
/// machine can hold thousands of these, and a status that prints them all is
/// no longer a quick check.
fn first_few(items: &[String]) -> String {
    const SHOWN: usize = 5;
    let shown = items
        .iter()
        .take(SHOWN)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    match items.len().saturating_sub(SHOWN) {
        0 => shown,
        more => format!("{shown}, and {more} more"),
    }
}

/// Whether the machine-wide unattributed list differs from the one this
/// process last printed. The list is the same for every soul, and the daemon
/// syncs every soul every 30 seconds: printing it each time would fill
/// raveld.log with gigabytes of one warning. It is said
/// once, again whenever it changes, and `ravel status` always shows it.
fn unattributed_changed(now: &[String]) -> bool {
    static LAST: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_slice() == now {
        return false;
    }
    *last = now.to_vec();
    true
}

/// Mirror and ingest this soul's Gemini/Antigravity conversations.
///
/// A clean no-op when the CLI is not installed or no conversation belongs to
/// this repo — most souls on this machine are claude-only and must not pay for
/// this pass.
pub fn sync_agy(repo: &Path) -> Result<AgyStats> {
    let mut st = AgyStats::default();
    let (convs, unattributed) = agy_conversations_for(repo)?;
    st.unattributed = unattributed;
    if unattributed_changed(&st.unattributed) && !st.unattributed.is_empty() {
        eprintln!(
            "[raveld] {} agy conversation(s) on disk are attributed to NO workspace and are therefore NOT backed up: {}\n\
             [raveld]   history.jsonl does not name them, and no conversation it names started them.\n\
             [raveld]   check the owner by hand: sqlite3 \"file:$HOME/.gemini/antigravity-cli/conversation_summaries.db?mode=ro\" \\\n\
             [raveld]     \"SELECT conversation_id, workspace_uris FROM conversation_summaries;\"",
            st.unattributed.len(),
            st.unattributed.join(", ")
        );
    }
    if convs.is_empty() {
        return Ok(st);
    }

    let mirror = repo.join(AGY_TRANSCRIPTS_SUBDIR);
    std::fs::create_dir_all(&mirror)
        .with_context(|| format!("create agy mirror dir {}", mirror.display()))?;

    let names = crate::names::Names::for_soul(repo)?;
    let store = crate::readdress::open_current(repo, &names)?;
    // A store that has never listed its newest turns does so now, even
    // when this pass brings it nothing new.
    graph::keep_recent(&store, &names, &[])?;
    let mut manifest = read_agy_manifest(repo);

    for c in &convs {
        if let Err(e) = sync_agy_one(c, &mirror, &store, &names, &mut manifest, &mut st) {
            eprintln!(
                "[raveld] agy {}: SKIPPED this pass — {e:#}",
                &c.id[..8.min(c.id.len())]
            );
            st.failed.push(format!("{}: {e:#}", c.id));
        }
    }
    write_agy_manifest(repo, &manifest)?;
    Ok(st)
}

/// How much of an Antigravity conversation is loaded, kept in the agy
/// manifest as one line of JSON. (An entry that holds the file's hash
/// instead, as older builds wrote, is not this, and the conversation is
/// loaded whole once more.)
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct AgyLoaded {
    /// The byte after the last line loaded.
    len: u64,
    /// The source's last-written time when all of it was loaded; 0 otherwise.
    mtime: u128,
    /// Stands for the bytes just before `len` ([`mark_before`]).
    mark: u64,
    carry: agy::Carry,
}

fn mtime_nanos(p: &Path) -> u128 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos())
}

/// Mirror and ingest ONE conversation. An error here is that conversation's
/// alone: the caller records it and moves on to the next.
fn sync_agy_one(
    c: &AgyConversation,
    mirror: &Path,
    store: &oxigraph::store::Store,
    names: &crate::names::Names,
    manifest: &mut std::collections::HashMap<String, String>,
    st: &mut AgyStats,
) -> Result<()> {
    let to = mirror.join(format!("{}.jsonl", c.id));
    let src_len = std::fs::metadata(&c.source)?.len();
    let src_mtime = mtime_nanos(&c.source);
    let was = manifest
        .get(&c.id)
        .and_then(|v| serde_json::from_str::<AgyLoaded>(v).ok())
        .filter(|_| to.is_file());

    // Nothing has touched the source since all of it was loaded. (Without
    // this, every conversation of every soul would be hashed whole on every
    // pass to learn this.)
    if let Some(w) = &was {
        let same_bytes = w.len == src_len
            && (w.mtime == src_mtime || mark_before(&c.source, src_len) == Some(w.mark));
        if same_bytes {
            st.unchanged += 1;
            st.skipped += 1;
            if w.mtime != src_mtime {
                let mut w = w.clone();
                w.mtime = src_mtime;
                manifest.insert(c.id.clone(), serde_json::to_string(&w)?);
            }
            return Ok(());
        }
    }

    // MIRROR. The usual change is new lines at the end: only those bytes are
    // copied. Anything else (a mirror that is not the start of the source)
    // is copied whole.
    let dst_len = std::fs::metadata(&to).map(|m| m.len()).unwrap_or(0);
    if dst_len > 0 && dst_len <= src_len && same_bytes_before(&c.source, &to, dst_len) {
        if dst_len < src_len {
            append_after(&c.source, &to, dst_len)
                .with_context(|| format!("extend {} from {}", to.display(), c.source.display()))?;
            st.mirrored += 1;
        } else {
            st.unchanged += 1;
        }
    } else {
        std::fs::copy(&c.source, &to)
            .with_context(|| format!("copy {} → {}", c.source.display(), to.display()))?;
        st.mirrored += 1;
    }

    // INGEST. A conversation that has only grown since it was loaded, and
    // still holds the loaded part unchanged, gives up its new lines alone;
    // they are added to its graph. Otherwise it is read and loaded whole.
    let grown = was
        .as_ref()
        .filter(|w| w.len < src_len && mark_before(&to, w.len) == Some(w.mark));
    let mut later = None;
    if let Some(w) = grown {
        let unread = read_unread(&to, w.len)?;
        let p = agy::parse_after(&unread.text, &c.id, Some(&w.carry))?;
        // A step that arrives after later ones cannot be added on.
        if p.late_rows == 0 {
            later = Some((p, unread.upto));
        }
    }
    let appended = later.is_some();
    let (parsed, upto) = match later {
        Some(x) => x,
        None => {
            let unread = read_unread(&to, 0)?;
            (agy::parse_transcript(&unread.text, &c.id)?, unread.upto)
        }
    };
    let loaded = |manifest: &mut std::collections::HashMap<String, String>,
                  carry: &agy::Carry|
     -> Result<()> {
        let Some(mark) = mark_before(&to, upto) else {
            manifest.remove(&c.id);
            return Ok(());
        };
        let l = AgyLoaded {
            len: upto,
            // A last line still being written is read on a later pass.
            mtime: if upto == src_len { src_mtime } else { 0 },
            mark,
            carry: carry.clone(),
        };
        manifest.insert(c.id.clone(), serde_json::to_string(&l)?);
        Ok(())
    };
    st.gaps += parsed.gaps.len();
    if parsed.duplicate_rows > 0 {
        eprintln!(
            "[raveld] agy {}: {} byte-identical duplicate row(s) dropped — the client wrote the same step twice",
            &c.id[..8.min(c.id.len())],
            parsed.duplicate_rows
        );
    }
    if !parsed.gaps.is_empty() {
        eprintln!(
            "[raveld] agy {}: step_index gap(s) at {:?} — the spine is left DISCONNECTED there rather than bridged (expected: the client burns an index on an interrupted step)",
            &c.id[..8.min(c.id.len())],
            parsed.gaps
        );
    }
    if c.short_only && parsed.truncated_rows > 0 {
        st.lossy.push(c.id.clone());
        eprintln!(
            "[raveld] agy {}: LOSSY SOURCE — {} row(s) declare truncated_fields and there is no transcript_full.jsonl beside them; ingesting the short copy, which is NOT the whole conversation",
            &c.id[..8.min(c.id.len())],
            parsed.truncated_rows
        );
    }
    if parsed.malformed_lines > 0 {
        eprintln!(
            "[raveld] agy {}: {} unparseable line(s) skipped",
            &c.id[..8.min(c.id.len())],
            parsed.malformed_lines
        );
    }
    if parsed.events.is_empty() {
        // Lines with no turn in them: on the first reading nothing was
        // loaded, on a later one the state before them still stands.
        let carry = if appended {
            was.as_ref().map(|w| w.carry.clone()).unwrap_or_default()
        } else {
            parsed.carry.clone()
        };
        loaded(manifest, &carry)?;
        return Ok(());
    }
    let anns = reader::emojikey_read(&parsed.events);
    // Dialect-prefixed graph name: the named graph is the provenance unit,
    // and which substrate a conversation came from is provenance.
    let transcript_id = format!("agy-{}", c.id);
    if appended {
        graph::append_transcript(store, &parsed.events, &anns, &transcript_id, names)?;
    } else {
        graph::ingest_transcript(store, &parsed.events, &anns, &transcript_id, names)?;
    }
    loaded(manifest, &parsed.carry)?;
    st.sessions += 1;
    st.turns += parsed.events.len();
    Ok(())
}

/// A soul is a git repo. When its folder is renamed while raveld runs, the
/// path raveld was started with is simply gone, and a pass that makes the
/// folders it needs would build an empty soul at the old name and fill it
/// with a second, partial store. A pass never creates the soul it serves.
fn refuse_a_folder_that_is_not_a_repo(repo: &Path) -> Result<()> {
    if repo.join(".git").exists() {
        return Ok(());
    }
    anyhow::bail!(
        "{} is not a git repo (moved or renamed?); nothing was written there. Put its new path under souls: in the raveld config and run `raveld restart`",
        repo.display()
    )
}

/// Bring one soul's ravel fully up to date: mirror then ingest-the-mirror.
/// `sessions_src` defaults to the Claude Code dir for this repo.
pub fn sync_soul(repo: &Path, sessions_src: Option<&Path>) -> Result<SyncStats> {
    sync_soul_among(repo, sessions_src, &Neighbours::default())
}

/// One pass over one soul, knowing where the other souls live. A Claude Code
/// session stays in the project folder it began in even when it is resumed
/// from another soul's folder, so a file in this soul's folder can hold
/// another soul's turns, and a file in another soul's folder can hold this
/// one's. Each turn is stored in the soul whose folder the session was
/// sitting in when it was taken; the file is kept whole in both.
pub fn sync_soul_among(
    repo: &Path,
    sessions_src: Option<&Path>,
    nb: &Neighbours,
) -> Result<SyncStats> {
    refuse_a_folder_that_is_not_a_repo(repo)?;
    migrate_legacy_layout(repo)?;
    // Alone at the store for the whole pass: see `graph::writing`.
    let _alone = graph::writing(&repo.join(STORE_SUBDIR));
    let src = match sessions_src {
        Some(p) => p.to_path_buf(),
        None => claude_sessions_dir_for(repo)?,
    };
    let mirror = repo.join(TRANSCRIPTS_SUBDIR);
    let mut stats = SyncStats::default();
    if src.is_dir() {
        let (copied, unchanged) = mirror_jsonl(&src, &mirror)?;
        stats.mirrored = copied;
        stats.unchanged = unchanged;
    }
    // A default pass also reads every PROVEN previous directory of this repo.
    // A session open while the repo moved keeps writing under its old path;
    // reading only the current one silently stops backing it up. Suspected
    // directories are never read here — a name resemblance is not evidence.
    if sessions_src.is_none() {
        for sib in sibling_slugs_for(repo)?.into_iter().filter(|s| s.proven) {
            let (copied, unchanged) = mirror_jsonl(&sib.dir, &mirror)?;
            stats.mirrored += copied;
            stats.unchanged += unchanged;
        }
    }
    // Files from other souls that hold turns taken here.
    let mut handed_names = Vec::new();
    for from in &nb.handed {
        let Some(rel) = mirror_relative(from) else {
            continue;
        };
        if mirror_one(from, &mirror.join(&rel))? {
            stats.mirrored += 1;
        } else {
            stats.unchanged += 1;
        }
        handed_names.push(rel.to_string_lossy().into_owned());
    }

    if mirror.is_dir() {
        let fresh = tsv_is_stale(&repo.join(INGEST_MANIFEST));
        let names = crate::names::Names::for_soul(repo)?;
        let store = crate::readdress::open_current(repo, &names)?;
        // A store that has never listed its newest turns does so now, even
        // when this pass brings it nothing new.
        graph::keep_recent(&store, &names, &[])?;
        let mut manifest = read_manifest(repo);
        // The files that hold another soul's turns, sorted, so each file
        // asks by its own prefix instead of scanning the whole manifest.
        let foreign: std::collections::BTreeSet<String> = manifest
            .keys()
            .filter(|k| k.starts_with("foreign:"))
            .cloned()
            .collect();
        for name in &handed_names {
            manifest.insert(format!("handed:{name}"), 1);
        }
        // Owners first: a turn belongs to the first file that brings it in,
        // so sessions load before their subagents, and older before newer,
        // which makes the original conversation the owner of a resumed one.
        let mut paths = walk_jsonl(&mirror);
        paths.sort_by_cached_key(|p| {
            let depth = p
                .strip_prefix(&mirror)
                .map(|r| r.components().count())
                .unwrap_or(usize::MAX);
            let mtime = std::fs::metadata(p).and_then(|m| m.modified()).ok();
            (depth, mtime, p.clone())
        });
        // A new projection starts ownership over: every transcript graph is
        // emptied first, or an old copy would claim turns from their owner.
        if fresh {
            for p in &paths {
                let Ok(rel) = p.strip_prefix(&mirror) else {
                    continue;
                };
                let id = rel.to_string_lossy().trim_end_matches(".jsonl").to_string();
                let g = oxigraph::model::NamedNode::new(graph::transcript_graph_iri(&names, &id))?;
                graph::drop_graph(&store, &g)?;
            }
        }
        for path in paths {
            // Keyed by the path relative to the mirror, so a nested subagent
            // transcript never collides with a session's file of the same
            // name. A top-level file's key is its bare filename, as before.
            let Ok(rel) = path.strip_prefix(&mirror) else {
                continue;
            };
            let name = rel.to_string_lossy().into_owned();
            let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            // An older dated copy of a session that the current file still
            // holds in full: loading it would put every one of its turns in
            // the store twice. Its graph is cleared; the file stays.
            let sup_key = format!("superseded:{name}");
            if manifest.get(&sup_key) == Some(&len) {
                stats.superseded += 1;
                continue;
            }
            // A flat subagent copy is checked even when it is unchanged: it
            // was loaded by earlier builds and still holds its twin's turns.
            let current = if manifest.get(&name) != Some(&len) {
                superseded_by(&path).or_else(|| flat_subagent_copy(&mirror, &path))
            } else {
                flat_subagent_copy(&mirror, &path)
            };
            if let Some(current) = current {
                let id = name.trim_end_matches(".jsonl");
                let g = oxigraph::model::NamedNode::new(graph::transcript_graph_iri(&names, id))?;
                graph::drop_graph(&store, &g)?;
                eprintln!(
                    "[raveld] {name}: an older copy of {}, left out of the store",
                    current.display()
                );
                manifest.remove(&name);
                manifest.remove(&format!("mark:{name}"));
                manifest.insert(sup_key, len);
                // The copy may have claimed turns of the current file, which
                // then left them out; read it whole so it holds them again.
                if let Ok(cur) = current.strip_prefix(&mirror) {
                    let cur = cur.to_string_lossy().into_owned();
                    manifest.remove(&format!("mark:{cur}"));
                    manifest.remove(&cur);
                }
                stats.superseded += 1;
                continue;
            }
            // Unchanged since its last successful ingest → the graph already
            // holds this projection; skip the parse. Makes a large backfilled
            // mirror cost nothing per pass. (A dated copy already ingested is
            // checked once more above, the first pass after this rule shipped:
            // the manifest's TURN_PROJECTION bump re-reads every file.)
            if manifest.get(&name) == Some(&len) {
                stats.skipped += 1;
                continue;
            }
            // A transcript that has only grown is read from where the last
            // pass stopped, and its new turns are added. It is read whole,
            // and its graph replaced, the first time, and whenever the bytes
            // just before that point are not the ones loaded then.
            let mark_key = format!("mark:{name}");
            let from = match manifest.get(&name).copied() {
                Some(done)
                    if done > 0
                        && done < len
                        && manifest.get(&mark_key).copied() == mark_before(&path, done) =>
                {
                    done
                }
                _ => 0,
            };
            // A file that holds more than one soul's turns is read whole,
            // so the folder each turn was taken in is known from its first
            // prompt.
            let handed = manifest.contains_key(&format!("handed:{name}"));
            let away_key = format!("foreign:{name} ");
            let mixed = handed
                || foreign
                    .range(away_key.clone()..)
                    .next()
                    .is_some_and(|k| k.starts_with(&away_key));
            let from = if mixed { 0 } else { from };
            let mut unread = match read_unread(&path, from) {
                Ok(u) => u,
                Err(e) => {
                    eprintln!("[raveld] skip {}: {e:#}", path.display());
                    stats.failed.push(format!("{name}: {e:#}"));
                    continue;
                }
            };
            let mixed = mixed || names_another_soul(&unread.text, repo, &nb.others);
            if mixed && unread.from > 0 {
                unread = match read_unread(&path, 0) {
                    Ok(u) => u,
                    Err(e) => {
                        eprintln!("[raveld] skip {}: {e:#}", path.display());
                        stats.failed.push(format!("{name}: {e:#}"));
                        continue;
                    }
                };
            }
            let jsonl = &unread.text;
            let events = match adapter::parse_transcript(jsonl) {
                Ok(ev) => ev,
                Err(e) => {
                    eprintln!("[raveld] {name}: SKIPPED this pass — {e:#}");
                    stats.failed.push(format!("{name}: {e:#}"));
                    continue;
                }
            };
            let loaded = |manifest: &mut std::collections::HashMap<String, u64>| {
                manifest.insert(name.clone(), unread.upto);
                match mark_before(&path, unread.upto) {
                    Some(m) => manifest.insert(mark_key.clone(), m),
                    None => manifest.remove(&mark_key),
                };
            };
            if events.is_empty() {
                loaded(&mut manifest);
                continue;
            }
            let mut events = events;
            if mixed {
                let at = sittings(&unread.text);
                let mut places: std::collections::HashMap<&str, Place> = Default::default();
                for cwd in at.values() {
                    places
                        .entry(cwd.as_str())
                        .or_insert_with(|| place_of(cwd, repo, &nb.others));
                }
                let mut away = std::collections::BTreeSet::new();
                events.retain(|e| {
                    let place = at
                        .get(&e.event_id)
                        .and_then(|c| places.get(c.as_str()))
                        .unwrap_or(&Place::Nowhere);
                    match place {
                        Place::Here => true,
                        Place::Nowhere => !handed,
                        Place::Other(i) => {
                            away.insert(nb.others[*i].clone());
                            false
                        }
                    }
                });
                if !handed {
                    manifest.retain(|k, _| !k.starts_with(&away_key));
                    for folder in away {
                        manifest.insert(format!("{away_key}{}", folder.display()), 1);
                    }
                }
            }
            let transcript_id = name.trim_end_matches(".jsonl");
            let events = owned_here(&store, &names, transcript_id, events)?;
            let anns = reader::emojikey_read(&events);
            if unread.from == 0 {
                graph::ingest_transcript(&store, &events, &anns, transcript_id, &names)?;
            } else {
                graph::append_transcript(&store, &events, &anns, transcript_id, &names)?;
            }
            loaded(&mut manifest);
            stats.sessions += 1;
            stats.turns += events.len();
            stats.keys += anns.len();
        }
        write_manifest(repo, &manifest)?;
        for key in manifest.keys() {
            if let Some((name, folder)) =
                key.strip_prefix("foreign:").and_then(|r| r.split_once(' '))
            {
                stats
                    .handed_out
                    .push((mirror.join(name), PathBuf::from(folder)));
            }
        }
    }

    // The agy half. Independent of the claude half on purpose: a soul with no
    // Antigravity conversations pays nothing, and a failure on one side must
    // not be able to silently swallow the other's numbers.
    stats.agy = sync_agy(repo)?;
    let mut known_souls = vec![repo.to_path_buf()];
    known_souls.extend(nb.others.iter().cloned());
    stats.qwen = sync_qwen_among(repo, &known_souls)?;
    stats.hermes = sync_hermes(repo)?;
    stats.claude_ai = sync_claude_ai(repo)?;
    Ok(stats)
}

// ─────────────────────────── Qwen Code ───────────────────────────

/// Where Qwen Code keeps project chat logs: `~/.qwen/projects`.
pub fn qwen_projects_root() -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME not set")?;
    Ok(PathBuf::from(home).join(".qwen").join("projects"))
}

/// One Qwen Code chat on disk, tied to a soul by its `.cwd.json` sidecar.
#[derive(Debug, Clone)]
pub struct QwenConversation {
    pub id: String,
    pub source: PathBuf,
    pub chats_dir: PathBuf,
    pub cwd: String,
}

/// Find Qwen Code sessions belonging to `repo`, plus any chats on disk that
/// lack a readable `.cwd.json` sidecar or whose `cwd` belongs to no known soul
/// (reported, never guessed from the slug).
pub fn qwen_conversations_for(repo: &Path) -> Result<(Vec<QwenConversation>, Vec<String>)> {
    qwen_conversations_in(&qwen_projects_root()?, repo, &[])
}

/// [`qwen_conversations_for`] against a named projects root and optional list
/// of all registered soul folders on this machine.
pub fn qwen_conversations_in(
    root: &Path,
    repo: &Path,
    known_souls: &[PathBuf],
) -> Result<(Vec<QwenConversation>, Vec<String>)> {
    if !root.is_dir() {
        return Ok((Vec::new(), Vec::new()));
    }
    let repo_canon = repo.canonicalize().unwrap_or_else(|_| repo.to_path_buf());
    let known_canon: std::collections::HashSet<PathBuf> = known_souls
        .iter()
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .collect();
    let mut mine = Vec::new();
    let mut unattributed = Vec::new();

    let mut project_dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .with_context(|| format!("read {}", root.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    project_dirs.sort();

    for proj in project_dirs {
        let chats = proj.join("chats");
        if !chats.is_dir() {
            continue;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&chats)
            .with_context(|| format!("read {}", chats.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("jsonl"))
            .collect();
        files.sort();

        for source in files {
            let id = source
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            if id.is_empty() {
                continue;
            }
            let cwd_sidecar = chats.join(format!("{id}.cwd.json"));
            let cwd = match qwen::read_cwd_sidecar_checked(&cwd_sidecar) {
                qwen::CwdSidecar::Ok(c) => c,
                qwen::CwdSidecar::Missing => {
                    unattributed.push(format!("{id} (no .cwd.json sidecar)"));
                    continue;
                }
                qwen::CwdSidecar::Unreadable(reason) => {
                    unattributed.push(format!("{id} (unreadable .cwd.json: {reason})"));
                    continue;
                }
            };
            let cwd_path = PathBuf::from(&cwd);
            let cwd_exists = cwd_path.exists();
            let cwd_canon = cwd_path.canonicalize().unwrap_or(cwd_path);
            if cwd_canon == repo_canon {
                mine.push(QwenConversation {
                    id,
                    source,
                    chats_dir: chats.clone(),
                    cwd,
                });
            } else if !known_canon.is_empty() {
                if !known_canon.contains(&cwd_canon) {
                    unattributed.push(format!("{id} (cwd {cwd} belongs to no registered soul)"));
                }
            } else if !cwd_exists {
                unattributed.push(format!("{id} (cwd {cwd} does not exist)"));
            }
        }
    }
    unattributed.sort();
    unattributed.dedup();
    Ok((mine, unattributed))
}

const QWEN_MANIFEST: &str = ".ravel/_ignore/ingest-manifest-qwen-code.tsv";

fn read_qwen_manifest(repo: &Path) -> std::collections::HashMap<String, String> {
    read_tsv(&repo.join(QWEN_MANIFEST))
}

fn write_qwen_manifest(repo: &Path, m: &std::collections::HashMap<String, String>) -> Result<()> {
    write_tsv(&repo.join(QWEN_MANIFEST), m)
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct QwenLoaded {
    len: u64,
    mtime: u128,
    mark: u64,
}

/// Mirror and ingest this soul's Qwen Code sessions.
pub fn sync_qwen(repo: &Path) -> Result<QwenStats> {
    sync_qwen_in(&qwen_projects_root()?, repo, &[])
}

/// Mirror and ingest this soul's Qwen Code sessions, reporting chats whose
/// sidecar `cwd` matches none of `known_souls`.
pub fn sync_qwen_among(repo: &Path, known_souls: &[PathBuf]) -> Result<QwenStats> {
    sync_qwen_in(&qwen_projects_root()?, repo, known_souls)
}

/// [`sync_qwen`] against a named projects root and optional known-soul list.
pub fn sync_qwen_in(root: &Path, repo: &Path, known_souls: &[PathBuf]) -> Result<QwenStats> {
    let mut st = QwenStats::default();
    let (convs, unattributed) = qwen_conversations_in(root, repo, known_souls)?;
    st.unattributed = unattributed;
    if convs.is_empty() {
        return Ok(st);
    }
    let mirror = repo.join(QWEN_TRANSCRIPTS_SUBDIR);
    std::fs::create_dir_all(&mirror)
        .with_context(|| format!("create qwen-code mirror dir {}", mirror.display()))?;
    let names = crate::names::Names::for_soul(repo)?;
    let store = crate::readdress::open_current(repo, &names)?;
    graph::keep_recent(&store, &names, &[])?;
    let mut manifest = read_qwen_manifest(repo);

    for c in &convs {
        if let Err(e) = sync_qwen_one(c, &mirror, &store, &names, &mut manifest, &mut st) {
            eprintln!("[raveld] qwen-code {}: SKIPPED this pass — {e:#}", c.id);
            st.failed.push(format!("{}: {e:#}", c.id));
        }
    }
    write_qwen_manifest(repo, &manifest)?;
    Ok(st)
}

/// Mirror every small `<id>.*.json` sibling beside `<id>.jsonl`, skipping
/// `<id>.telemetry.json` (large telemetry log, not canonical conversation data).
fn mirror_qwen_sidecars(c: &QwenConversation, mirror: &Path) -> Result<()> {
    let prefix = format!("{}.", c.id);
    let skip = format!("{}.telemetry.json", c.id);
    let Ok(entries) = std::fs::read_dir(&c.chats_dir) else {
        return Ok(());
    };
    for e in entries.flatten() {
        let src = e.path();
        if !src.is_file() {
            continue;
        }
        let Some(name) = src.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with(&prefix) || !name.ends_with(".json") || name == skip {
            continue;
        }
        let dst = mirror.join(name);
        let same = dst.is_file() && std::fs::read(&src).ok() == std::fs::read(&dst).ok();
        if !same {
            std::fs::copy(&src, &dst)
                .with_context(|| format!("copy {} → {}", src.display(), dst.display()))?;
        }
    }
    Ok(())
}

fn sync_qwen_one(
    c: &QwenConversation,
    mirror: &Path,
    store: &oxigraph::store::Store,
    names: &crate::names::Names,
    manifest: &mut std::collections::HashMap<String, String>,
    st: &mut QwenStats,
) -> Result<()> {
    let to = mirror.join(format!("{}.jsonl", c.id));
    mirror_qwen_sidecars(c, mirror)?;

    let src_len = std::fs::metadata(&c.source)?.len();
    let src_mtime = mtime_nanos(&c.source);
    let was = manifest
        .get(&c.id)
        .and_then(|v| serde_json::from_str::<QwenLoaded>(v).ok())
        .filter(|_| to.is_file());

    if let Some(w) = &was {
        let same_bytes = w.len == src_len
            && (w.mtime == src_mtime || mark_before(&c.source, src_len) == Some(w.mark));
        if same_bytes {
            st.unchanged += 1;
            st.skipped += 1;
            if w.mtime != src_mtime {
                let mut w = w.clone();
                w.mtime = src_mtime;
                manifest.insert(c.id.clone(), serde_json::to_string(&w)?);
            }
            return Ok(());
        }
    }

    let dst_len = std::fs::metadata(&to).map(|m| m.len()).unwrap_or(0);
    let mut mirror_unchanged_shrunk = false;
    if dst_len == 0 {
        std::fs::copy(&c.source, &to)
            .with_context(|| format!("copy {} → {}", c.source.display(), to.display()))?;
        st.mirrored += 1;
    } else if dst_len <= src_len && same_bytes_before(&c.source, &to, dst_len) {
        if dst_len < src_len {
            append_after(&c.source, &to, dst_len)
                .with_context(|| format!("extend {} from {}", to.display(), c.source.display()))?;
            st.mirrored += 1;
        } else {
            st.unchanged += 1;
        }
    } else if src_len < dst_len && same_bytes_before(&to, &c.source, src_len) {
        // Source shrank while remaining a prefix of our mirror: never drop
        // bytes the mirror alone holds.
        st.unchanged += 1;
        mirror_unchanged_shrunk = true;
    } else {
        // Source truly diverged from our mirror: preserve the prior copy aside
        // before copying the new source, and record a loud failure entry.
        let old_mark = mark_before(&to, dst_len).unwrap_or(0);
        let aside_name = format!("{}.jsonl.before-{old_mark:016x}", c.id);
        let aside = mirror.join(&aside_name);
        std::fs::rename(&to, &aside).with_context(|| {
            format!(
                "preserve diverged mirror {} → {}",
                to.display(),
                aside.display()
            )
        })?;
        std::fs::copy(&c.source, &to)
            .with_context(|| format!("copy {} → {}", c.source.display(), to.display()))?;
        st.mirrored += 1;
        st.failed.push(format!(
            "{}: source diverged from mirror; prior copy preserved as {aside_name}",
            c.id
        ));
    }

    if mirror_unchanged_shrunk && was.is_some() {
        st.skipped += 1;
        return Ok(());
    }

    let grown = was
        .as_ref()
        .filter(|w| w.len < src_len && mark_before(&to, w.len) == Some(w.mark));
    let (parsed, upto, appended) = match grown {
        Some(w) => {
            let unread = read_unread(&to, w.len)?;
            (qwen::parse_transcript(&unread.text)?, unread.upto, true)
        }
        None => {
            let unread = read_unread(&to, 0)?;
            (qwen::parse_transcript(&unread.text)?, unread.upto, false)
        }
    };

    if parsed.missing_uuid > 0 {
        eprintln!(
            "[raveld] qwen-code {}: {} record(s) without uuid skipped",
            c.id, parsed.missing_uuid
        );
    }

    let save_loaded = |manifest: &mut std::collections::HashMap<String, String>| -> Result<()> {
        let Some(mark) = mark_before(&to, upto) else {
            manifest.remove(&c.id);
            return Ok(());
        };
        let l = QwenLoaded {
            len: upto,
            mtime: if upto == src_len { src_mtime } else { 0 },
            mark,
        };
        manifest.insert(c.id.clone(), serde_json::to_string(&l)?);
        Ok(())
    };

    if parsed.events.is_empty() {
        save_loaded(manifest)?;
        return Ok(());
    }

    let anns = reader::emojikey_read(&parsed.events);
    let transcript_id = format!("qwen-code-{}", c.id);
    if appended {
        graph::append_transcript(store, &parsed.events, &anns, &transcript_id, names)?;
    } else {
        graph::ingest_transcript(store, &parsed.events, &anns, &transcript_id, names)?;
    }
    save_loaded(manifest)?;
    st.sessions += 1;
    st.turns += parsed.events.len();
    Ok(())
}

// ─────────────────────────── Hermes Agent ───────────────────────────
//
// Hermes keeps a home's sessions in one SQLite file. A soul's own home is
// `<soul>/.hermes`; sessions from before a soul had one are in the machine's
// homes under `~/.hermes`. Rows change after they are written, so each
// session is mirrored as a journal that only grows (see `hermes.rs`).

/// Per-session bookkeeping, plus one `db:<path>` line per database holding
/// its size and time, which lets an unchanged database cost four stats.
const HERMES_MANIFEST: &str = ".ravel/_ignore/ingest-manifest-hermes.tsv";

/// What one pass did with this soul's Hermes sessions.
#[derive(Debug, Default, Clone)]
pub struct HermesStats {
    /// Sessions whose journal gained lines this pass.
    pub mirrored: usize,
    pub unchanged: usize,
    /// Sessions loaded into the graph this pass.
    pub sessions: usize,
    pub turns: usize,
    pub skipped: usize,
    /// Sessions another session started as a helper: mirrored, not loaded.
    pub helpers: usize,
    /// Sessions or databases this pass could not read, as `id: reason`.
    pub failed: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HermesLoaded {
    stamp: String,
    /// Turns already in the graph for this session.
    loaded: usize,
}

/// The Hermes databases a soul's sessions can be in, with whether each is the
/// soul's own home: `<soul>/.hermes/state.db`, then `~/.hermes/state.db` and
/// every `~/.hermes/profiles/*/state.db`. Only files that exist are returned,
/// each once. A home is the soul's own only when its file really is inside the
/// soul's folder: a `.hermes` that links to a machine home holds other souls'
/// sessions too, so it is read as a machine home.
pub fn hermes_databases_for(repo: &Path) -> Vec<(PathBuf, bool)> {
    let mut out = vec![(repo.join(".hermes").join("state.db"), true)];
    if let Some(home) = std::env::var_os("HOME") {
        let root = PathBuf::from(home).join(".hermes");
        out.push((root.join("state.db"), false));
        let mut profiles: Vec<PathBuf> = std::fs::read_dir(root.join("profiles"))
            .map(|d| d.flatten().map(|e| e.path().join("state.db")).collect())
            .unwrap_or_default();
        profiles.sort();
        out.extend(profiles.into_iter().map(|p| (p, false)));
    }
    out.retain(|(p, _)| p.is_file());
    let repo_canon = repo.canonicalize().unwrap_or_else(|_| repo.to_path_buf());
    let mut seen = std::collections::HashSet::new();
    out.into_iter()
        .filter_map(|(p, _)| {
            let real = p.canonicalize().unwrap_or_else(|_| p.clone());
            let own = real.starts_with(&repo_canon);
            seen.insert(real).then_some((p, own))
        })
        .collect()
}

/// The sessions in `db` that are this soul's: every session of its own home,
/// and in a machine home the sessions that ran in the soul's folder or
/// anywhere under it.
///
/// With them, the ids of the sessions Hermes recorded no folder for. A session
/// with no folder in a machine home can be given to no soul.
fn hermes_sessions_split(
    conn: &rusqlite::Connection,
    own: bool,
    repo: &Path,
) -> Result<(Vec<crate::hermes::Session>, Vec<String>)> {
    let repo_canon = repo.canonicalize().unwrap_or_else(|_| repo.to_path_buf());
    let mut mine = Vec::new();
    let mut no_folder = Vec::new();
    for s in crate::hermes::sessions(conn)? {
        let cwd = s.cwd.as_deref().map(str::trim).filter(|c| !c.is_empty());
        if own {
            mine.push(s);
        } else if let Some(c) = cwd {
            let p = PathBuf::from(c);
            if p.canonicalize().unwrap_or(p).starts_with(&repo_canon) {
                mine.push(s);
            }
        } else {
            no_folder.push(s.id);
        }
    }
    Ok((mine, no_folder))
}

/// What status says about Hermes for one soul.
#[derive(Debug, Default)]
pub struct HermesShelf {
    /// This soul's sessions, each with the database it is in.
    pub mine: Vec<(PathBuf, crate::hermes::Session)>,
    /// Sessions in machine homes with no folder recorded.
    pub no_folder: Vec<String>,
    /// Databases that could not be read, as `path: reason`.
    pub unread: Vec<String>,
}

/// This soul's Hermes sessions across every database it can be in. A database
/// that cannot be read is reported and the others are still read.
pub fn hermes_sessions_for(repo: &Path) -> HermesShelf {
    let mut shelf = HermesShelf::default();
    for (db, own) in hermes_databases_for(repo) {
        match crate::hermes::snapshot(&db, |conn| hermes_sessions_split(conn, own, repo)) {
            Ok((mine, no_folder)) => {
                shelf.mine.extend(mine.into_iter().map(|s| (db.clone(), s)));
                shelf.no_folder.extend(no_folder);
            }
            Err(e) => shelf.unread.push(format!("{}: {e:#}", db.display())),
        }
    }
    shelf
}

fn hermes_db_stamp(db: &Path) -> String {
    let wal = PathBuf::from(format!("{}-wal", db.display()));
    let len = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    // An empty write-ahead log holds nothing, and reading the database can
    // create one or remove it, so it counts the same as none.
    let wal_time = if len(&wal) == 0 { 0 } else { mtime_nanos(&wal) };
    format!("{}:{}:{}:{wal_time}", len(db), mtime_nanos(db), len(&wal))
}

/// Mirror and ingest this soul's Hermes sessions.
pub fn sync_hermes(repo: &Path) -> Result<HermesStats> {
    sync_hermes_in(&hermes_databases_for(repo), repo)
}

/// [`sync_hermes`] against named databases.
pub fn sync_hermes_in(dbs: &[(PathBuf, bool)], repo: &Path) -> Result<HermesStats> {
    let mut st = HermesStats::default();
    if dbs.is_empty() {
        return Ok(st);
    }
    let mut manifest = read_tsv(&repo.join(HERMES_MANIFEST));
    let mut opened: Option<(crate::names::Names, oxigraph::store::Store)> = None;
    let mirror = repo.join(HERMES_TRANSCRIPTS_SUBDIR);
    let mut changed = false;

    for (db, own) in dbs {
        let db_key = format!("db:{}", db.display());
        let db_stamp = hermes_db_stamp(db);
        if manifest.get(&db_key) == Some(&db_stamp) {
            continue;
        }
        // One read of the database as it stood at one moment: the list of
        // sessions and the rows of every changed one, held in memory so the
        // read is over before anything is written.
        let read = crate::hermes::snapshot(db, |conn| {
            let mut out = Vec::new();
            for s in hermes_sessions_split(conn, *own, repo)?.0 {
                let was = manifest
                    .get(&s.id)
                    .and_then(|v| serde_json::from_str::<HermesLoaded>(v).ok())
                    .filter(|_| mirror.join(format!("{}.jsonl", s.id)).is_file());
                let rows = if was.as_ref().is_some_and(|w| w.stamp == s.stamp) {
                    None
                } else {
                    Some(crate::hermes::export(conn, &s.id))
                };
                out.push((s, was, rows));
            }
            Ok(out)
        });
        let mine = match read {
            Ok(m) => m,
            Err(e) => {
                eprintln!(
                    "[raveld] hermes {}: SKIPPED this pass — {e:#}",
                    db.display()
                );
                st.failed.push(format!("{}: {e:#}", db.display()));
                continue;
            }
        };
        let mut all_read = true;
        for (s, was, rows) in mine {
            let rows = match rows {
                None => {
                    st.unchanged += 1;
                    st.skipped += 1;
                    continue;
                }
                Some(Ok(rows)) => rows,
                Some(Err(e)) => {
                    eprintln!("[raveld] hermes {}: SKIPPED this pass — {e:#}", s.id);
                    st.failed.push(format!("{}: {e:#}", s.id));
                    all_read = false;
                    continue;
                }
            };
            if opened.is_none() {
                std::fs::create_dir_all(&mirror)
                    .with_context(|| format!("create hermes mirror dir {}", mirror.display()))?;
                let names = crate::names::Names::for_soul(repo)?;
                let store = crate::readdress::open_current(repo, &names)?;
                graph::keep_recent(&store, &names, &[])?;
                opened = Some((names, store));
            }
            let (names, store) = opened.as_ref().expect("opened above");
            match sync_hermes_one(&rows, &s, was, &mirror, store, names, &mut st) {
                Ok(loaded) => {
                    manifest.insert(s.id.clone(), serde_json::to_string(&loaded)?);
                    changed = true;
                }
                Err(e) => {
                    eprintln!("[raveld] hermes {}: SKIPPED this pass — {e:#}", s.id);
                    st.failed.push(format!("{}: {e:#}", s.id));
                    all_read = false;
                }
            }
        }
        if all_read {
            manifest.insert(db_key, db_stamp);
            changed = true;
        }
    }
    if changed {
        write_tsv(&repo.join(HERMES_MANIFEST), &manifest)?;
    }
    Ok(st)
}

fn sync_hermes_one(
    rows: &[(String, String)],
    s: &crate::hermes::Session,
    was: Option<HermesLoaded>,
    mirror: &Path,
    store: &oxigraph::store::Store,
    names: &crate::names::Names,
    st: &mut HermesStats,
) -> Result<HermesLoaded> {
    let journal = mirror.join(format!("{}.jsonl", s.id));
    let done = crate::hermes::append_journal(&journal, rows)?;
    if done.lines > 0 {
        st.mirrored += 1;
    } else {
        st.unchanged += 1;
    }
    let (text, _) = crate::hermes::read_journal(&journal)?;
    let parsed = crate::hermes::parse_transcript(&text)?;
    let already = was.map_or(0, |w| w.loaded);
    let loaded = HermesLoaded {
        stamp: s.stamp.clone(),
        loaded: parsed.events.len(),
    };
    if parsed.helper {
        st.helpers += 1;
        return Ok(loaded);
    }
    if parsed.events.is_empty() {
        return Ok(loaded);
    }
    let transcript_id = format!("hermes-{}", s.id);
    let grew_only = already > 0 && !done.rewrote && parsed.events.len() >= already;
    if grew_only {
        let new = &parsed.events[already..];
        if new.is_empty() {
            return Ok(loaded);
        }
        let anns = reader::emojikey_read(new);
        graph::append_transcript(store, new, &anns, &transcript_id, names)?;
        st.turns += new.len();
    } else {
        let anns = reader::emojikey_read(&parsed.events);
        graph::ingest_transcript(store, &parsed.events, &anns, &transcript_id, names)?;
        st.turns += parsed.events.len();
    }
    st.sessions += 1;
    Ok(loaded)
}

// ─────────────────────────── Claude desktop / claude.ai ───────────────────────────
//
// Imported, not watched: an export is a file the human downloads, so nothing
// here looks for new ones. `import_claude_ai` copies an export into the soul;
// every pass then makes sure each conversation in every export is in the
// graph at its newest version. Older history arriving after newer history is
// the normal case here, not an edge case.

/// Per-conversation ingest bookkeeping: `<conversation uuid>\t<version key>`,
/// plus one `export:<name>\t<bytes of its conversations.json>` line per
/// export, which is what lets an unchanged shelf cost one stat per export
/// instead of a full parse every 30 seconds.
const CLAUDE_AI_MANIFEST: &str = ".ravel/_ignore/ingest-manifest-claude-ai.tsv";

/// The outcome of `import_claude_ai`.
#[derive(Debug, PartialEq, Eq)]
pub enum ImportOutcome {
    /// Copied into the soul; the next pass ingests it.
    Copied {
        name: String,
        files: usize,
        bytes: u64,
    },
    /// An export of this name is already here with identical bytes.
    AlreadyImported { name: String },
}

/// Copy a claude.ai export directory into this soul, byte for byte.
///
/// Refuses, and changes nothing, when the source is not an export or when an
/// export of the same name is already here with DIFFERENT bytes: two different
/// files under one name is a question for a human, not something to settle by
/// overwriting. The copy goes to a temporary directory first and is renamed
/// into place only after every file's hash matches its source.
pub fn import_claude_ai(repo: &Path, src: &Path) -> Result<ImportOutcome> {
    use crate::claude_ai::is_export_dir;
    if !is_export_dir(src) {
        anyhow::bail!(
            "{} is not a claude.ai export: it needs {}",
            src.display(),
            crate::claude_ai::EXPORT_FILES.join(" and ")
        );
    }
    let name = src
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("export path {} has no usable name", src.display()))?
        .to_string();
    let files: Vec<PathBuf> = std::fs::read_dir(src)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    let shelf = repo.join(CLAUDE_AI_SUBDIR);
    let dest = shelf.join(&name);
    if dest.exists() {
        for f in &files {
            let there = dest.join(f.file_name().unwrap_or_default());
            if !there.is_file() || file_sha256(&there)? != file_sha256(f)? {
                anyhow::bail!(
                    "an export named {name} is already in {} with different contents ({} differs); nothing was copied",
                    shelf.display(),
                    f.file_name().unwrap_or_default().to_string_lossy()
                );
            }
        }
        return Ok(ImportOutcome::AlreadyImported { name });
    }
    std::fs::create_dir_all(&shelf).with_context(|| format!("create {}", shelf.display()))?;
    let tmp = shelf.join(format!(".{name}.importing"));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp)?;
    }
    std::fs::create_dir_all(&tmp)?;
    let mut bytes = 0u64;
    for f in &files {
        let to = tmp.join(f.file_name().unwrap_or_default());
        bytes += std::fs::copy(f, &to)
            .with_context(|| format!("copy {} → {}", f.display(), to.display()))?;
        if file_sha256(&to)? != file_sha256(f)? {
            std::fs::remove_dir_all(&tmp)?;
            anyhow::bail!(
                "copy of {} does not match its source; nothing was imported",
                f.display()
            );
        }
    }
    std::fs::rename(&tmp, &dest).with_context(|| format!("move {} into place", dest.display()))?;
    Ok(ImportOutcome::Copied {
        name,
        files: files.len(),
        bytes,
    })
}

/// What a projected Turn carries. Bump it whenever `project::project_nt`
/// changes, and every ingest manifest reads as empty once, so every soul's
/// whole history is projected again with the new terms. Without it, a turn
/// ingested before the change keeps the old shape forever, because an
/// unchanged file is never read twice. 2: `ravel:model`, `ravel:modelSetting`.
/// 3: superseded dated copies leave the store. 4: subagent files drop the
/// turns they copy from their parent session. 5: one owner per turn across
/// all of a soul's transcripts (resumed sessions too). 6: `ravel:author`
/// replaces `ravel:model`.
const TURN_PROJECTION: &str = "6";
/// The manifest line that records [`TURN_PROJECTION`]. `#` cannot begin a
/// transcript file name, a conversation id or an export key.
const PROJECTION_KEY: &str = "#turn-projection";

/// True when a manifest exists but was written under another
/// [`TURN_PROJECTION`]: the pass that re-reads everything.
fn tsv_is_stale(path: &Path) -> bool {
    match std::fs::read_to_string(path) {
        Ok(s) => !s
            .lines()
            .any(|l| l == format!("{PROJECTION_KEY}\t{TURN_PROJECTION}")),
        Err(_) => false,
    }
}

/// An ingest manifest: `<key>\t<value>` per line. A manifest written under an
/// older [`TURN_PROJECTION`] reads as empty.
fn read_tsv(path: &Path) -> std::collections::HashMap<String, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            // No manifest yet is the first pass. Any other failure empties
            // it, and every conversation is then read again from the start.
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!(
                    "[raveld] cannot read {}: {e}; reading every conversation again",
                    path.display()
                );
            }
            String::new()
        }
    };
    let mut m: std::collections::HashMap<String, String> = text
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('\t')?;
            Some((k.to_string(), v.to_string()))
        })
        .collect();
    if m.remove(PROJECTION_KEY).as_deref() != Some(TURN_PROJECTION) {
        m.clear();
    }
    m
}

fn write_tsv(path: &Path, m: &std::collections::HashMap<String, String>) -> Result<()> {
    let mut lines: Vec<String> = m.iter().map(|(k, v)| format!("{k}\t{v}")).collect();
    lines.push(format!("{PROJECTION_KEY}\t{TURN_PROJECTION}"));
    lines.sort();
    let tmp = path.with_extension("tsv.tmp");
    std::fs::write(&tmp, lines.join("\n") + "\n")?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Make sure every conversation in every imported export is in the graph at
/// its newest version.
///
/// When the same conversation is in several exports, the copy with the larger
/// version key (`updated_at`, then message count) wins, so an older export
/// imported after a newer one can never roll a conversation back. A
/// conversation present in an old export and missing from a new one (deleted
/// on claude.ai) is kept: the record does not forget because the source did.
pub fn sync_claude_ai(repo: &Path) -> Result<ClaudeAiStats> {
    use crate::claude_ai::{conversation_events, read_conversations, version_key};
    let mut st = ClaudeAiStats::default();
    let shelf = repo.join(CLAUDE_AI_SUBDIR);
    if !shelf.is_dir() {
        return Ok(st);
    }
    let mut exports: Vec<PathBuf> = std::fs::read_dir(&shelf)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
                && crate::claude_ai::is_export_dir(p)
        })
        .collect();
    exports.sort();
    st.exports = exports.len();
    if exports.is_empty() {
        return Ok(st);
    }
    let manifest_path = repo.join(CLAUDE_AI_MANIFEST);
    let mut manifest = read_tsv(&manifest_path);
    let export_key = |p: &Path| -> Result<(String, String)> {
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let len = std::fs::metadata(p.join("conversations.json"))?.len();
        Ok((format!("export:{name}"), len.to_string()))
    };
    let mut all_seen = true;
    for e in &exports {
        let (k, v) = export_key(e)?;
        if manifest.get(&k) != Some(&v) {
            all_seen = false;
        }
    }
    if all_seen {
        return Ok(st);
    }

    // Newest version of every conversation across all exports.
    let mut best: std::collections::HashMap<String, (String, crate::claude_ai::Conversation)> =
        std::collections::HashMap::new();
    for e in &exports {
        for c in read_conversations(e)? {
            let key = version_key(&c);
            let newer = best.get(&c.uuid).is_none_or(|(k, _)| key > *k);
            if newer {
                best.insert(c.uuid.clone(), (key, c));
            }
        }
    }

    let names = crate::names::Names::for_soul(repo)?;
    let store = crate::readdress::open_current(repo, &names)?;
    // A store that has never listed its newest turns does so now, even
    // when this pass brings it nothing new.
    graph::keep_recent(&store, &names, &[])?;
    let mut ids: Vec<&String> = best.keys().collect();
    ids.sort();
    for id in ids {
        let (key, c) = &best[id];
        if manifest.get(id.as_str()) == Some(key) {
            st.skipped += 1;
            continue;
        }
        let events = conversation_events(c);
        if !events.is_empty() {
            let anns = reader::emojikey_read(&events);
            let graph_id = format!("claude-ai-{id}");
            if let Err(err) = graph::ingest_transcript(&store, &events, &anns, &graph_id, &names) {
                st.failed.push(format!("{id}: {err:#}"));
                continue;
            }
            st.conversations += 1;
            st.turns += events.len();
        }
        manifest.insert(id.clone(), key.clone());
    }
    // An export is marked done only when every conversation in it made it;
    // otherwise the next pass looks again and retries the failures.
    if st.failed.is_empty() {
        for e in &exports {
            let (k, v) = export_key(e)?;
            manifest.insert(k, v);
        }
    }
    write_tsv(&manifest_path, &manifest)?;
    Ok(st)
}

/// A slug reduced to its comparable core: lowercase, punctuation dropped.
///
/// Claude Code names a session directory after the repo's absolute path with
/// `/` → `-`, so ANY change to the path spells a different directory. In
/// practice the change that actually happens is cosmetic — dots dropped,
/// letters changing case — and the old directory keeps its sessions forever
/// (with a large `cleanupPeriodDays`, nothing expires). Normalizing to
/// letters and digits makes those renames comparable without matching two genuinely
/// different repos that merely share a word.
fn slug_core(slug: &str) -> String {
    slug.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// A session directory OTHER than this repo's current one that appears to hold
/// this repo's history.
#[derive(Debug)]
pub struct SiblingSlug {
    pub slug: String,
    /// The directory itself, so a pass can mirror from it.
    pub dir: PathBuf,
    /// Top-level session files in that directory.
    pub sessions: usize,
    /// Every transcript in it, nested subagent and workflow files included.
    pub transcripts: usize,
    /// Transcripts whose bytes are not all in this repo's mirror: missing, or
    /// present but smaller than the source.
    pub unmirrored: usize,
    /// Bytes the mirror is behind by, summed over `unmirrored`.
    pub unmirrored_bytes: u64,
    /// Transcripts behind the mirror but written within [`SIBLING_LIVE_WINDOW`]
    /// in a PROVEN directory: a live session the next pass will copy. Not a
    /// finding; counted apart so it never hides in `unmirrored` or vanishes.
    pub growing: usize,
    /// Transcripts that also exist, at the same relative path, in this repo's
    /// CURRENT directory. Two live copies of one session; the mirror can keep
    /// only one, so this must be said out loud.
    pub in_both: Vec<String>,
    /// True when at least one of its session files is ALREADY in this mirror —
    /// proof the directory served this repo, not a guess from its name.
    pub proven: bool,
}

/// Find session directories that belong to this repo under a name it no longer
/// uses.
///
/// **The blind spot this closes.** The mirror check counts source sessions in
/// ONE directory — the slug for the repo's current path. Rename the repo and
/// the old directory keeps every session it ever held, outside the counted set:
/// not stale, not missing, simply never looked at. The verdict stays a clean
/// `0 missing` while history sits unbacked-up, and a full backfill of the
/// current slug sweeps past it without a word.
///
/// **The second blind spot.** Counting by NAME is not counting bytes.
/// Moving a repo behind a symlink leaves sessions that were open during the
/// move writing to the old directory. Their names are already in the mirror,
/// so health says "already mirrored" while the mirror falls behind and new
/// subagent transcripts are never copied at all. So every transcript, nested
/// ones included, is compared by size against the mirror.
///
/// Two classes, kept apart on purpose:
///   - **proven** — the directory holds at least one session file this repo's
///     mirror already has. Session ids are unique, so that is evidence, not
///     resemblance. A pass mirrors from proven directories automatically.
///   - **suspected** — the directory's slug normalizes to the same core as this
///     repo's ([`slug_core`]). Reported so a human can look, never asserted,
///     never mirrored without a human naming it.
pub fn sibling_slugs_for(repo: &Path) -> Result<Vec<SiblingSlug>> {
    let current = claude_sessions_dir_for(repo)?;
    let Some(projects) = current.parent() else {
        return Ok(Vec::new());
    };
    sibling_slugs_in(projects, &current, &repo.join(TRANSCRIPTS_SUBDIR))
}

/// How recently a proven directory's transcript may have been written and
/// still count as "the next pass will copy it" rather than "behind". raveld
/// passes every 30 s; five minutes is ten passes of slack.
pub const SIBLING_LIVE_WINDOW: std::time::Duration = std::time::Duration::from_secs(300);

/// [`sibling_slugs_for`] with every location given, so tests need no `$HOME`.
fn sibling_slugs_in(projects: &Path, current: &Path, mirror: &Path) -> Result<Vec<SiblingSlug>> {
    if !projects.is_dir() {
        return Ok(Vec::new());
    }
    let current_name = current
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let core = slug_core(&current_name);
    let len_of = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    // Top-level mirror filenames with their sizes. A hand backfill may have
    // stored a session under a date prefix (`YYYY-MM-DD-<id>.jsonl`).
    let top_mirrored: Vec<(String, u64)> = std::fs::read_dir(mirror)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let n = e.file_name().to_str()?.to_string();
                    let l = e.metadata().ok().filter(|m| m.is_file())?.len();
                    Some((n, l))
                })
                .collect()
        })
        .unwrap_or_default();
    let current_rel: std::collections::HashSet<PathBuf> = walk_jsonl(current)
        .into_iter()
        .filter_map(|p| p.strip_prefix(current).ok().map(Path::to_path_buf))
        .collect();

    let current_on_disk = std::fs::canonicalize(current).ok();
    let mut out = Vec::new();
    for entry in std::fs::read_dir(projects)? {
        let dir = entry?.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // A second name for the current directory is not a second directory:
        // on a filesystem that ignores case, the slug as the disk spells it
        // and the slug built from the repo's path can differ only in case.
        let same_place = match (std::fs::canonicalize(&dir), &current_on_disk) {
            (Ok(d), Some(c)) => &d == c,
            _ => false,
        };
        if name == current_name || same_place {
            continue;
        }
        let all: Vec<PathBuf> = walk_jsonl(&dir);
        let top: Vec<String> = all
            .iter()
            .filter(|p| p.parent() == Some(dir.as_path()))
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
            .collect();
        if top.is_empty() {
            continue;
        }
        let dated = |n: &str| -> Option<u64> {
            top_mirrored
                .iter()
                .filter(|(m, _)| m == n || m.ends_with(&format!("-{n}")))
                .map(|(_, l)| *l)
                .max()
        };
        let proven = top.iter().any(|n| dated(n).is_some());
        if !proven && slug_core(name) != core {
            continue;
        }
        let (mut unmirrored, mut behind, mut growing) = (0usize, 0u64, 0usize);
        let mut in_both = Vec::new();
        for p in &all {
            let Ok(rel) = p.strip_prefix(&dir) else {
                continue;
            };
            let Some(src_len) = len_of(p) else { continue };
            let exact = len_of(&mirror.join(rel));
            let have = if p.parent() == Some(dir.as_path()) {
                let n = rel.to_string_lossy();
                exact.max(dated(&n))
            } else {
                exact
            }
            .unwrap_or(0);
            if have < src_len {
                let live = std::fs::metadata(p)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.elapsed().ok())
                    .is_some_and(|age| age < SIBLING_LIVE_WINDOW);
                if proven && live {
                    growing += 1;
                } else {
                    unmirrored += 1;
                    behind += src_len - have;
                }
            }
            if current_rel.contains(rel) {
                in_both.push(rel.to_string_lossy().into_owned());
            }
        }
        out.push(SiblingSlug {
            slug: name.to_string(),
            dir: dir.clone(),
            sessions: top.len(),
            transcripts: all.len(),
            unmirrored,
            unmirrored_bytes: behind,
            growing,
            in_both,
            proven,
        });
    }
    out.sort_by(|a, b| a.slug.cmp(&b.slug));
    Ok(out)
}

/// One diagnostic finding: severity tag + human line. "attention" findings
/// make the diagnostic exit non-zero; "ok"/"expected" never do.
#[derive(Debug)]
pub struct DiagFinding {
    pub attention: bool,
    pub line: String,
}

/// `ravel health` — the ONE diagnostic (squad rule: every tool gets exactly
/// one, and it is read-only). STRICTLY READ-ONLY: it
/// reports a legacy layout, it never migrates one; it opens the store
/// read-only; it creates nothing. Healthy output is short and ends in a
/// one-line verdict; every problem is named with its fix.
pub fn diagnose(repo: &Path, sessions_src: Option<&Path>) -> Result<Vec<DiagFinding>> {
    let mut out: Vec<DiagFinding> = Vec::new();
    let mut push = |attention: bool, line: String| out.push(DiagFinding { attention, line });

    // Layout — pocket law.
    let legacy: Vec<&str> = LEGACY_DIRS
        .iter()
        .filter(|(old, _)| repo.join(old).exists())
        .map(|(old, _)| *old)
        .collect();
    if legacy.is_empty() {
        push(false, "layout: pocket (.ravel/_ignore/) — OK".into());
    } else {
        push(
            true,
            format!(
                "layout: PRE-POCKET paths present ({}) — run `ravel sync {}` to migrate",
                legacy.join(", "),
                repo.display()
            ),
        );
    }

    // Kit, and the hook older kits shipped. raveld is the writer:
    // the SessionEnd hook is a SECOND writer while a `ravel-sync` binary is
    // still installed beside it, and inert once that binary is gone.
    let kit_reg = std::fs::read_to_string(repo.join(".lex/repo.yml"))
        .map(|s| s.contains("git-lex-kit-ravel"))
        .unwrap_or(false);
    if kit_reg {
        push(false, "kit: git-lex-kit-ravel registered — OK".into());
    } else {
        push(
            true,
            "kit: git-lex-kit-ravel NOT in .lex/repo.yml — the pocket layout and its gitignore come from the kit \
             (`git lex kit-add subtexture-org/git-lex-kit-ravel`, then kit-update)"
                .into(),
        );
    }
    let hook = repo
        .join(".claude/hooks/SessionEnd-ravel-ravelsync.sh")
        .is_file();
    let stale_bin = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".cargo/bin/ravel-sync").is_file())
        .unwrap_or(false);
    match (hook, stale_bin) {
        (true, true) => push(
            true,
            "hook: legacy SessionEnd-ravel-ravelsync.sh present AND ~/.cargo/bin/ravel-sync still installed — \
             two writers to one store; delete ~/.cargo/bin/ravel-sync (raveld syncs on its own)"
                .into(),
        ),
        (true, false) => push(
            false,
            "hook: legacy SessionEnd-ravel-ravelsync.sh present, inert (no ravel-sync binary); the kit will stop shipping it"
                .into(),
        ),
        (false, _) => {}
    }

    // Mirror vs source.
    let src = match sessions_src {
        Some(p) => p.to_path_buf(),
        None => claude_sessions_dir_for(repo)?,
    };
    let mirror = repo.join(TRANSCRIPTS_SUBDIR);
    let now = std::time::SystemTime::now();
    let (mut current, mut growing, mut stale, mut missing, mut src_n) =
        (0u32, 0u32, 0u32, 0u32, 0u32);
    // The source was cut back after it was mirrored, and the mirror still
    // holds everything the source has plus more. Nothing is owed.
    let mut fuller = 0u32;
    let mut long_lag: Vec<(String, u64, u64)> = Vec::new(); // (name, days behind, unmirrored bytes)
    if src.is_dir() {
        for path in walk_jsonl(&src) {
            src_n += 1;
            let meta = std::fs::metadata(&path)?;
            let age = secs_since(meta.modified()?, now);
            let mirror_path = path.strip_prefix(&src).ok().map(|r| mirror.join(r));
            let mirror_meta = mirror_path.as_ref().and_then(|p| std::fs::metadata(p).ok());
            let mirror_len = mirror_meta.as_ref().map(|m| m.len());
            // How long the mirror has been out of date: the mirror's own age
            // when one exists, else how long the source has existed unmirrored.
            let divergence = match &mirror_meta {
                Some(m) => m.modified().ok().map(|t| secs_since(t, now)),
                None => meta.created().ok().map(|t| secs_since(t, now)),
            };
            if let (Some(m), Some(mp)) = (mirror_len, &mirror_path) {
                if mirror_holds_more(&path, meta.len(), mp, m) {
                    fuller += 1;
                    continue;
                }
            }
            match classify_mirror_file(meta.len(), mirror_len, age, divergence) {
                MirrorState::Current => current += 1,
                MirrorState::Growing => growing += 1,
                MirrorState::GrowingLong => {
                    growing += 1;
                    long_lag.push((
                        path.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        divergence.unwrap_or(0) / 86_400,
                        meta.len().saturating_sub(mirror_len.unwrap_or(0)),
                    ));
                }
                MirrorState::Stale => stale += 1,
                MirrorState::Missing => missing += 1,
            }
        }
        let mut summary = format!(
            "mirror: {src_n} source session(s) → {current} current, {growing} growing (live, catches up at session end), {stale} stale, {missing} missing"
        );
        if fuller > 0 {
            summary.push_str(&format!(
                ", {fuller} where the mirror holds more than the source does now (kept)"
            ));
        }
        if stale > 0 || missing > 0 {
            push(true, format!("{summary} — stale/missing with no live session means raveld has not passed over this soul; is it running? (`ravel`) — or run `ravel sync {}` now", repo.display()));
        } else {
            push(false, summary);
        }
        // The age question. A live session is healthy; a live session whose
        // mirror has been behind for weeks is a backup deferred indefinitely,
        // and must not print as green as the healthy one.
        if !long_lag.is_empty() {
            let unmirrored: u64 = long_lag.iter().map(|(_, _, b)| *b).sum();
            let worst = long_lag.iter().map(|(_, d, _)| *d).max().unwrap_or(0);
            push(
                true,
                format!(
                    "mirror age: {} live session(s) have been ahead of the mirror for over {} day(s) (worst: {worst}) — {:.1} MB currently exists in ONE place only. raveld re-mirrors a live session within a minute of it growing, so a lag this long means raveld was not running; start it (`ravel`) or run `ravel sync {}` now. Sessions: {}",
                    long_lag.len(),
                    GROWING_DIVERGENCE_LIMIT_SECS / 86_400,
                    unmirrored as f64 / 1_048_576.0,
                    repo.display(),
                    long_lag
                        .iter()
                        .map(|(n, d, _)| format!("{n} ({d}d)"))
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
            );
        }
    } else if mirror.is_dir() {
        push(
            false,
            format!("mirror: source dir {} absent; mirror exists (archived soul?) — verify the slug if this soul is active", src.display()),
        );
    } else {
        // A Gemini-only soul has no Claude Code directory and never
        // will; its backup is the agy shelf. Do not shout about the dialect
        // it does not speak.
        let agy_n = walk_jsonl(&repo.join(AGY_TRANSCRIPTS_SUBDIR)).len();
        if agy_n > 0 {
            push(
                false,
                format!(
                    "mirror: no Claude Code sessions for this repo — Antigravity-only soul ({agy_n} conversation(s) mirrored under agy)"
                ),
            );
        } else {
            push(
                true,
                format!(
                    "mirror: NO source dir ({}) and NO mirror — nothing has ever been backed up here",
                    src.display()
                ),
            );
        }
    }

    // Other session directories that hold this repo's history under a name it
    // no longer uses. `0 missing` above only ever covered the current slug.
    match sibling_slugs_for(repo) {
        Ok(sibs) if sibs.is_empty() => push(
            false,
            "other slugs: none — no renamed session directory holds this repo's history".into(),
        ),
        Ok(sibs) => {
            for sib in sibs {
                let how = if sib.proven {
                    "PROVEN (shares session ids with this mirror)"
                } else {
                    "suspected (name matches after normalizing)"
                };
                let dir = sib.dir.display();
                let live = if sib.growing > 0 {
                    format!(
                        ", {} live (written in the last 5 min; the next pass copies them)",
                        sib.growing
                    )
                } else {
                    String::new()
                };
                if sib.unmirrored > 0 {
                    let fix = if sib.proven {
                        "raveld reads this directory on every pass, so it is failing or not running: check `ravel status`; by hand"
                    } else {
                        "raveld never reads a suspected directory; if it is this repo's, bring it home"
                    };
                    push(true, format!(
                        "other slugs: {} — {how}, {} of {} transcript(s) are NOT fully in this mirror ({:.1} MB behind){live}. {fix}: `ravel sync {} {dir}`",
                        sib.slug, sib.unmirrored, sib.transcripts,
                        sib.unmirrored_bytes as f64 / 1_048_576.0,
                        repo.display(),
                    ));
                } else {
                    push(
                        false,
                        format!(
                        "other slugs: {} — {how}, all {} transcript(s) mirrored in full{live}{}",
                        sib.slug, sib.transcripts,
                        if sib.proven { "; raveld reads it on every pass" } else { "" },
                    ),
                    );
                }
                if !sib.in_both.is_empty() {
                    push(true, format!(
                        "other slugs: {} — {} transcript(s) exist in BOTH this directory and the current one ({}); the mirror keeps only the larger copy, so check whether they diverged before either is lost",
                        sib.slug, sib.in_both.len(),
                        sib.in_both.iter().take(3).cloned().collect::<Vec<_>>().join(", "),
                    ));
                }
            }
        }
        Err(e) => push(
            true,
            format!("other slugs: could not scan for renamed session directories — {e}"),
        ),
    }

    // The agy shelf. Reported only when the substrate is present, so a
    // claude-only soul does not read a row of zeros as a finding — but an
    // unattributed conversation is always said out loud.
    match agy_conversations_for(repo) {
        Ok((convs, unattributed)) => {
            if !convs.is_empty() {
                let agy_mirror = repo.join(AGY_TRANSCRIPTS_SUBDIR);
                let home = convs
                    .iter()
                    .filter(|c| agy_mirror.join(format!("{}.jsonl", c.id)).is_file())
                    .count();
                let line = format!(
                    "agy: {} conversation(s) for this soul → {home} mirrored, {} never backed up",
                    convs.len(),
                    convs.len() - home
                );
                if home < convs.len() {
                    push(
                        true,
                        format!("{line} — run `ravel sync {}`", repo.display()),
                    );
                } else {
                    push(false, line);
                }
            }
            // Deliberately NOT an attention finding, and deliberately printed
            // even on souls with no agy conversations of their own. An
            // unattributed conversation is a fact about the MACHINE, not about
            // this soul — raising the verdict here would flip every soul on the
            // box to ATTENTION for one orphan belonging to none of them, which
            // is how a real warning gets trained into background noise. It
            // stays visible everywhere so it cannot be missed, and owning it
            // belongs to the fleet-wide health pass that walks every soul.
            if !unattributed.is_empty() {
                push(false, format!(
                    "agy (machine-wide, not this soul): {} conversation(s) on disk belong to no workspace and are backed up nowhere: {} — find the owner with `sqlite3 \"file:$HOME/.gemini/antigravity-cli/conversation_summaries.db?mode=ro\" \"SELECT conversation_id, workspace_uris FROM conversation_summaries;\"`",
                    unattributed.len(), first_few(&unattributed),
                ));
            }
        }
        Err(e) => push(
            true,
            format!("agy: could not resolve Antigravity conversations — {e}"),
        ),
    }

    // The Hermes shelf: shown only when this soul has Hermes sessions.
    let shelf = hermes_sessions_for(repo);
    if !shelf.mine.is_empty() {
        let mine = &shelf.mine;
        let journals = repo.join(HERMES_TRANSCRIPTS_SUBDIR);
        let home = mine
            .iter()
            .filter(|(_, s)| journals.join(format!("{}.jsonl", s.id)).is_file())
            .count();
        let line = format!(
            "hermes: {} session(s) for this soul → {home} mirrored, {} never backed up",
            mine.len(),
            mine.len() - home
        );
        if home < mine.len() {
            push(
                true,
                format!("{line} — run `ravel sync {}`", repo.display()),
            );
        } else {
            push(false, line);
        }
    }
    for unread in &shelf.unread {
        push(
            true,
            format!(
                "hermes: cannot read a session database, its sessions are not counted — {unread}"
            ),
        );
    }
    // A fact about the machine, not this soul, so it does not raise the verdict.
    if !shelf.no_folder.is_empty() {
        push(false, format!(
            "hermes (machine-wide, not this soul): {} session(s) have no folder recorded and are backed up nowhere: {}",
            shelf.no_folder.len(), first_few(&shelf.no_folder),
        ));
    }

    // The Qwen Code shelf. Same pattern: only shown for this soul when chats
    // exist for it, while chats missing a `.cwd.json` sidecar are always
    // reported machine-wide (never silently skipped or guessed).
    match qwen_conversations_for(repo) {
        Ok((convs, unattributed)) => {
            if !convs.is_empty() {
                let qwen_mirror = repo.join(QWEN_TRANSCRIPTS_SUBDIR);
                let home = convs
                    .iter()
                    .filter(|c| qwen_mirror.join(format!("{}.jsonl", c.id)).is_file())
                    .count();
                let line = format!(
                    "qwen-code: {} session(s) for this soul → {home} mirrored, {} never backed up",
                    convs.len(),
                    convs.len() - home
                );
                if home < convs.len() {
                    push(
                        true,
                        format!("{line} — run `ravel sync {}`", repo.display()),
                    );
                } else {
                    push(false, line);
                }
            }
            if !unattributed.is_empty() {
                push(
                    false,
                    format!(
                        "qwen-code (machine-wide, not this soul): {} chat(s) on disk are backed up nowhere: {}",
                        unattributed.len(),
                        first_few(&unattributed),
                    ),
                );
            }
        }
        Err(e) => push(
            true,
            format!("qwen-code: could not resolve Qwen Code sessions — {e}"),
        ),
    }

    // Store — read-only look, never create.
    let store_dir = repo.join(STORE_SUBDIR);
    if !store_dir.join("CURRENT").exists() {
        push(
            true,
            format!(
                "store: {} is not an oxigraph store (no CURRENT) — mirror exists but nothing is ingested; run `ravel sync {}`",
                store_dir.display(),
                repo.display()
            ),
        );
    } else {
        let _hold = graph::reading(&store_dir);
        let store = graph::open_read_only(&store_dir)?;
        let count = |q: &str| -> Result<String> {
            use oxigraph::model::Term;
            use oxigraph::sparql::{QueryResults, SparqlEvaluator};
            if let QueryResults::Solutions(mut sols) = SparqlEvaluator::new()
                .parse_query(q)?
                .on_store(&store)
                .execute()?
            {
                if let Some(s) = sols.next() {
                    if let Some((_, t)) = s?.iter().next() {
                        // lexical form only — "11994", not "11994"^^xsd:integer
                        return Ok(match t {
                            Term::Literal(l) => l.value().to_string(),
                            other => other.to_string(),
                        });
                    }
                }
            }
            Ok("0".into())
        };
        let turns = count(
            "SELECT (COUNT(?s) AS ?n) WHERE { GRAPH ?g { ?s <https://subtexture.org/ontology/ravel/turnId> ?id } }",
        )?;
        let graphs = count("SELECT (COUNT(DISTINCT ?g) AS ?n) WHERE { GRAPH ?g { ?s ?p ?o } }")?;
        let latest = count(
            "SELECT ?t WHERE { GRAPH ?g { ?s <https://subtexture.org/ontology/ravel/timestamp> ?t } } ORDER BY DESC(?t) LIMIT 1",
        )?;
        push(
            false,
            format!("store: {graphs} transcript graph(s), {turns} turns, latest turn {latest}"),
        );
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn a_long_list_in_a_status_line_is_cut_to_five_and_counted() {
        let ids: Vec<String> = (1..=8).map(|n| format!("c{n}")).collect();
        assert_eq!(first_few(&ids), "c1, c2, c3, c4, c5, and 3 more");
        assert_eq!(first_few(&ids[..2]), "c1, c2");
    }

    fn hermes_db(path: &Path, cwd: &str) -> rusqlite::Connection {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let conn = rusqlite::Connection::open(path).unwrap();
        conn.execute_batch(&format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL, model TEXT, model_config TEXT,
                 started_at REAL NOT NULL, ended_at REAL, title TEXT, cwd TEXT);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
                 content TEXT, tool_call_id TEXT, tool_calls TEXT, timestamp REAL NOT NULL);
             INSERT INTO sessions (id, source, model, started_at, cwd) VALUES ('s1', 'cli', 'model-a', 1700000000.0, '{cwd}');
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'user', 'hello there', 1700000001.0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'assistant', 'hello back', 1700000002.0);"
        ))
        .unwrap();
        conn
    }

    /// Reading a database can leave an empty write-ahead log beside it, or
    /// remove one. Neither is a change to the sessions.
    #[test]
    fn an_empty_write_ahead_log_does_not_change_the_database_stamp() {
        let base = std::env::temp_dir().join(format!("ravel-hermes-stamp-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let db = base.join("state.db");
        drop(hermes_db(&db, "/some/folder"));
        let wal = base.join("state.db-wal");
        fs::remove_file(&wal).ok();
        let bare = hermes_db_stamp(&db);
        fs::write(&wal, b"").unwrap();
        assert_eq!(hermes_db_stamp(&db), bare);
        fs::write(&wal, b"frames").unwrap();
        assert_ne!(hermes_db_stamp(&db), bare);
        fs::remove_dir_all(&base).ok();
    }

    /// In a machine home a session that ran in a subfolder of the soul is the
    /// soul's, one with no folder is nobody's and is named, and a home that is
    /// only a link to a machine home is read as a machine home.
    #[test]
    fn hermes_machine_home_sessions_are_matched_by_folder() {
        let base = std::env::temp_dir().join(format!("ravel-hermes-match-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let repo = base.join("soul");
        let sub = repo.join("Soul/Note");
        fs::create_dir_all(&sub).unwrap();
        let machine = base.join("machine/state.db");
        let conn = hermes_db(&machine, &sub.display().to_string());
        conn.execute_batch(
            "INSERT INTO sessions (id, source, model, started_at, cwd) VALUES ('blank', 'cli', 'model-a', 1700000005.0, '');
             INSERT INTO sessions (id, source, model, started_at) VALUES ('null', 'cli', 'model-a', 1700000006.0);
             INSERT INTO sessions (id, source, model, started_at, cwd) VALUES ('elsewhere', 'cli', 'model-a', 1700000007.0, '/not/this/soul');",
        )
        .unwrap();

        let (mine, no_folder) = hermes_sessions_split(&conn, false, &repo).unwrap();
        assert_eq!(
            mine.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            ["s1"]
        );
        assert_eq!(no_folder, ["blank", "null"]);

        std::os::unix::fs::symlink(base.join("machine"), repo.join(".hermes")).unwrap();
        let dbs = hermes_databases_for(&repo);
        assert_eq!(dbs[0], (repo.join(".hermes/state.db"), false));
        fs::remove_dir_all(&base).ok();
    }

    /// A soul's own Hermes home gives all its sessions; a machine home gives
    /// only those that ran in the soul's folder. An unchanged database is not
    /// opened again, a new row adds its turn, and nothing is loaded twice.
    #[test]
    fn hermes_sessions_are_mirrored_once_and_grow_by_their_new_turns() {
        let base = std::env::temp_dir().join(format!("ravel-hermes-sync-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let repo = base.join("soul");
        fs::create_dir_all(&repo).unwrap();
        let own = repo.join(".hermes/state.db");
        let conn = hermes_db(&own, "/some/code/repo");
        let machine = base.join("machine/state.db");
        let other = hermes_db(&machine, "/not/this/soul");
        other
            .execute(
                "INSERT INTO sessions (id, source, model, started_at, cwd) VALUES ('s2', 'cli', 'model-a', 1700000005.0, ?1)",
                [repo.display().to_string()],
            )
            .unwrap();
        other
            .execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s2', 'user', 'earlier', 1700000006.0)", [])
            .unwrap();
        let dbs = vec![(own.clone(), true), (machine.clone(), false)];

        let st = sync_hermes_in(&dbs, &repo).unwrap();
        assert!(st.failed.is_empty(), "{:?}", st.failed);
        assert_eq!((st.mirrored, st.sessions, st.turns), (2, 2, 3));
        let journals = repo.join(HERMES_TRANSCRIPTS_SUBDIR);
        assert!(
            journals.join("s1.jsonl").is_file(),
            "its own home's session, whatever folder it ran in"
        );
        assert!(
            journals.join("s2.jsonl").is_file(),
            "the machine home's session that ran in this soul"
        );
        assert_eq!(
            fs::read_dir(&journals).unwrap().count(),
            2,
            "the other folder's session is not this soul's"
        );

        let st = sync_hermes_in(&dbs, &repo).unwrap();
        assert_eq!(
            (st.mirrored, st.sessions, st.turns, st.unchanged),
            (0, 0, 0, 0),
            "unchanged databases are not opened"
        );

        conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'user', 'one more', 1700000009.0)", [])
            .unwrap();
        let st = sync_hermes_in(&dbs, &repo).unwrap();
        assert!(st.failed.is_empty(), "{:?}", st.failed);
        assert_eq!(
            (st.mirrored, st.sessions, st.turns),
            (1, 1, 1),
            "only the new turn is loaded"
        );
        fs::remove_dir_all(&base).ok();
    }

    /// New files copy; same-size files skip; grown files re-copy.
    #[test]
    fn mirror_copies_new_and_grown_skips_unchanged() {
        let base = std::env::temp_dir().join("ravel-sync-test-mirror");
        let (src, dst) = (base.join("src"), base.join("dst"));
        fs::remove_dir_all(&base).ok();
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("a.jsonl"), "line1\n").unwrap();
        fs::write(src.join("noise.txt"), "ignored").unwrap();

        let (copied, unchanged) = mirror_jsonl(&src, &dst).unwrap();
        assert_eq!(
            (copied, unchanged),
            (1, 0),
            "first pass copies the jsonl only"
        );
        assert!(dst.join("a.jsonl").exists());
        assert!(!dst.join("noise.txt").exists(), "non-jsonl never mirrors");

        let (copied, unchanged) = mirror_jsonl(&src, &dst).unwrap();
        assert_eq!((copied, unchanged), (0, 1), "second pass is a no-op");

        fs::write(src.join("a.jsonl"), "line1\nline2\n").unwrap();
        let (copied, _) = mirror_jsonl(&src, &dst).unwrap();
        assert_eq!(copied, 1, "a grown session re-mirrors");
        assert_eq!(
            fs::read_to_string(dst.join("a.jsonl")).unwrap(),
            "line1\nline2\n"
        );

        fs::remove_dir_all(&base).ok();
    }

    /// A source cut back after it was mirrored is told apart from a mirror
    /// that fell behind and from one holding different bytes.
    #[test]
    fn a_cut_back_source_leaves_a_mirror_that_holds_more() {
        let base = std::env::temp_dir().join(format!("ravel-holds-more-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        fs::create_dir_all(&base).unwrap();
        let (s, m) = (base.join("source.jsonl"), base.join("mirror.jsonl"));
        fs::write(&s, "{\"n\":1}\n{\"n\":2}\n").unwrap();
        fs::write(&m, "{\"n\":1}\n{\"n\":2}\n{\"n\":3}\n").unwrap();
        let (sl, ml) = (
            fs::metadata(&s).unwrap().len(),
            fs::metadata(&m).unwrap().len(),
        );
        assert!(mirror_holds_more(&s, sl, &m, ml));
        assert!(
            !mirror_holds_more(&m, ml, &s, sl),
            "a shorter mirror holds less"
        );
        assert!(!mirror_holds_more(&m, ml, &m, ml), "equal is not more");
        fs::write(&s, "{\"n\":1}\n{\"n\":9}\n").unwrap();
        assert!(
            !mirror_holds_more(&s, sl, &m, ml),
            "different bytes are not a cut-back"
        );
        fs::remove_dir_all(&base).ok();
    }

    /// A smaller source (stale snapshot) must never regress a fuller mirror
    /// copy; a larger one still re-mirrors.
    #[test]
    fn mirror_never_shrinks() {
        let base = std::env::temp_dir().join("ravel-sync-test-noshrink");
        let (src, dst) = (base.join("src"), base.join("dst"));
        fs::remove_dir_all(&base).ok();
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        fs::write(src.join("a.jsonl"), "old-snapshot\n").unwrap();
        fs::write(dst.join("a.jsonl"), "the fuller, newer mirror copy\n").unwrap();

        let (copied, unchanged) = mirror_jsonl(&src, &dst).unwrap();
        assert_eq!((copied, unchanged), (0, 1), "stale snapshot must not copy");
        assert_eq!(
            fs::read_to_string(dst.join("a.jsonl")).unwrap(),
            "the fuller, newer mirror copy\n"
        );
        fs::remove_dir_all(&base).ok();
    }

    /// Manifest round-trip: what write_manifest stores, read_manifest returns.
    #[test]
    fn a_turn_copied_into_a_resumed_session_or_a_subagent_is_stored_once() {
        let repo = std::env::temp_dir().join(format!("ravel-owner-{}", std::process::id()));
        fs::remove_dir_all(&repo).ok();
        let mirror = repo.join(TRANSCRIPTS_SUBDIR);
        fs::create_dir_all(mirror.join("s1/subagents")).unwrap();
        let src = repo.join("no-sessions");
        fs::create_dir_all(&src).unwrap();
        let rec = |id: &str, t: &str| {
            format!(
            "{{\"type\":\"user\",\"uuid\":\"{id}\",\"timestamp\":\"{t}\",\"message\":{{\"role\":\"user\",\"content\":\"x\"}}}}\n")
        };
        // s1 is the original; s2 resumes it (copies a, b); the compaction copies b.
        fs::write(
            mirror.join("s1.jsonl"),
            rec(
                "a1111111-0000-0000-0000-000000000000",
                "2026-01-01T00:00:00Z",
            ) + &rec(
                "b2222222-0000-0000-0000-000000000000",
                "2026-01-01T00:01:00Z",
            ),
        )
        .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(
            mirror.join("s2.jsonl"),
            rec(
                "a1111111-0000-0000-0000-000000000000",
                "2026-01-01T00:00:00Z",
            ) + &rec(
                "b2222222-0000-0000-0000-000000000000",
                "2026-01-01T00:01:00Z",
            ) + &rec(
                "c3333333-0000-0000-0000-000000000000",
                "2026-01-02T00:00:00Z",
            ),
        )
        .unwrap();
        fs::write(
            mirror.join("s1/subagents/agent-acompact-x.jsonl"),
            rec(
                "b2222222-0000-0000-0000-000000000000",
                "2026-01-01T00:01:00Z",
            ) + &rec(
                "d4444444-0000-0000-0000-000000000000",
                "2026-01-01T00:02:00Z",
            ),
        )
        .unwrap();
        // A pass never creates the soul it serves: no repo, nothing written.
        let refused = sync_soul(&repo, Some(&src)).unwrap_err();
        assert!(format!("{refused:#}").contains("is not a git repo"));
        assert!(!repo.join(STORE_SUBDIR).exists());
        fs::create_dir_all(repo.join(".git")).unwrap();
        sync_soul(&repo, Some(&src)).unwrap();
        let store = graph::open(repo.join(STORE_SUBDIR)).unwrap();
        let rows = graph::query_rows(&store, "SELECT (COUNT(*) AS ?n) (COUNT(DISTINCT ?t) AS ?d) WHERE { GRAPH ?g { ?t a <https://subtexture.org/ontology/ravel/Turn> } }").unwrap();
        assert_eq!(rows[0]["n"], "4", "{rows:?}");
        assert_eq!(rows[0]["d"], "4", "{rows:?}");
        let owner = graph::query_rows(&store, "SELECT ?g WHERE { GRAPH ?g { <https://subtexture.org/ravel/Turn/a1111111-0000-0000-0000-000000000000> a ?k } }").unwrap();
        assert!(
            owner[0]["g"].ends_with("/s1"),
            "the original session owns its turns: {owner:?}"
        );
        drop(store);
        // Both files grow: the owner keeps its turns, the copy still leaves them out.
        let mut f1 = fs::read_to_string(mirror.join("s1.jsonl")).unwrap();
        f1 += &rec(
            "e5555555-0000-0000-0000-000000000000",
            "2026-01-01T00:03:00Z",
        );
        fs::write(mirror.join("s1.jsonl"), f1).unwrap();
        let mut f2 = fs::read_to_string(mirror.join("s2.jsonl")).unwrap();
        f2 += &rec(
            "f6666666-0000-0000-0000-000000000000",
            "2026-01-02T00:01:00Z",
        );
        fs::write(mirror.join("s2.jsonl"), f2).unwrap();
        sync_soul(&repo, Some(&src)).unwrap();
        let store = graph::open(repo.join(STORE_SUBDIR)).unwrap();
        let rows = graph::query_rows(&store, "SELECT (COUNT(*) AS ?n) (COUNT(DISTINCT ?t) AS ?d) WHERE { GRAPH ?g { ?t a <https://subtexture.org/ontology/ravel/Turn> } }").unwrap();
        assert_eq!(
            (rows[0]["n"].as_str(), rows[0]["d"].as_str()),
            ("6", "6"),
            "{rows:?}"
        );
        drop(store);
        fs::remove_dir_all(&repo).ok();
    }

    /// One line added to a long session must not make a pass copy, read and
    /// rewrite all of it. A pass takes only what is new, and still starts
    /// over when the earlier bytes are not the same.
    #[test]
    fn a_grown_transcript_is_picked_up_where_the_last_pass_stopped() {
        use std::io::Write;
        let repo = std::env::temp_dir().join(format!("ravel-pickup-{}", std::process::id()));
        fs::remove_dir_all(&repo).ok();
        fs::create_dir_all(repo.join(".git")).unwrap();
        let src = repo.join("sessions");
        fs::create_dir_all(&src).unwrap();
        let rec = |n: u32| {
            format!(
            "{{\"type\":\"user\",\"uuid\":\"{n:08}-0000-0000-0000-000000000000\",\"timestamp\":\"2026-01-01T00:00:{:02}Z\",\"message\":{{\"role\":\"user\",\"content\":\"line {n}\"}}}}\n", n % 60)
        };
        let file = src.join("live.jsonl");
        let add = |text: &str| {
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&file)
                .unwrap()
                .write_all(text.as_bytes())
                .unwrap()
        };
        let turns = || {
            let store = graph::open_read_only(repo.join(STORE_SUBDIR)).unwrap();
            let rows = graph::query_rows(&store, "SELECT (COUNT(DISTINCT ?t) AS ?d) WHERE { GRAPH ?g { ?t a <https://subtexture.org/ontology/ravel/Turn> } }").unwrap();
            rows[0]["d"].parse::<u32>().unwrap()
        };
        let mirror = repo.join(TRANSCRIPTS_SUBDIR).join("live.jsonl");

        // First sight: read whole.
        add(&(1..=50).map(rec).collect::<String>());
        assert_eq!(sync_soul(&repo, Some(&src)).unwrap().turns, 50);
        assert_eq!(turns(), 50);

        // One line more: one turn read, and all 51 are there.
        add(&rec(51));
        let st = sync_soul(&repo, Some(&src)).unwrap();
        assert_eq!(st.turns, 1, "only the new line is read");
        assert_eq!(turns(), 51);
        assert_eq!(fs::read(&mirror).unwrap(), fs::read(&file).unwrap());

        // Caught mid-write: the half line waits, nothing is lost or doubled.
        let next = rec(52);
        let (first, rest) = next.split_at(40);
        add(first);
        assert_eq!(sync_soul(&repo, Some(&src)).unwrap().turns, 0);
        assert_eq!(turns(), 51);
        add(rest);
        assert_eq!(sync_soul(&repo, Some(&src)).unwrap().turns, 1);
        assert_eq!(turns(), 52);

        // Nothing new: nothing read.
        let st = sync_soul(&repo, Some(&src)).unwrap();
        assert_eq!((st.sessions, st.turns), (0, 0));

        // The file is replaced by a longer one with a different past: the
        // whole of it is read again and the turns it no longer holds are gone.
        fs::write(&file, (100..=160).map(rec).collect::<String>()).unwrap();
        assert_eq!(sync_soul(&repo, Some(&src)).unwrap().turns, 61);
        assert_eq!(turns(), 61);
        assert_eq!(fs::read(&mirror).unwrap(), fs::read(&file).unwrap());

        fs::remove_dir_all(&repo).ok();
    }

    /// A pass over a real transcript, timed. `RAVEL_TRIAL_DIR` is a scratch
    /// folder holding `sessions/`; run once to load, add lines, run again.
    #[test]
    #[ignore]
    fn real_pickup() {
        let repo = PathBuf::from(std::env::var("RAVEL_TRIAL_DIR").unwrap());
        fs::create_dir_all(repo.join(".git")).unwrap();
        let t = std::time::Instant::now();
        let st = sync_soul(&repo, Some(&repo.join("sessions"))).unwrap();
        eprintln!(
            "PASS: {:.1}s, mirrored {}, sessions {}, turns read {}",
            t.elapsed().as_secs_f64(),
            st.mirrored,
            st.sessions,
            st.turns
        );
    }

    #[test]
    fn a_dated_copy_is_superseded_only_when_the_current_file_holds_all_of_it() {
        let dir = std::env::temp_dir().join(format!("ravel-superseded-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        let cur = dir.join("4d4b072c.jsonl");
        fs::write(&cur, "line1\nline2\nline3\n").unwrap();
        let older = dir.join("2026-05-30-4d4b072c.jsonl");
        fs::write(&older, "line1\nline2\n").unwrap();
        assert_eq!(superseded_by(&older), Some(cur.clone()));
        let differs = dir.join("2026-05-31-4d4b072c.jsonl");
        fs::write(&differs, "line1\nOTHER\n").unwrap();
        assert_eq!(
            superseded_by(&differs),
            None,
            "a copy that differs may hold lost turns"
        );
        let alone = dir.join("2026-05-30-ffff.jsonl");
        fs::write(&alone, "x\n").unwrap();
        assert_eq!(
            superseded_by(&alone),
            None,
            "no current file: the copy is the only record"
        );
        assert_eq!(superseded_by(&cur), None, "an undated file is never a copy");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ingest_manifest_round_trips() {
        let repo = std::env::temp_dir().join("ravel-sync-test-manifest");
        fs::remove_dir_all(&repo).ok();
        fs::create_dir_all(repo.join(".ravel/_ignore")).unwrap();
        let mut m = std::collections::HashMap::new();
        m.insert("a.jsonl".to_string(), 42u64);
        m.insert("b.jsonl".to_string(), 991_000_000u64);
        write_manifest(&repo, &m).unwrap();
        assert_eq!(read_manifest(&repo), m);
        assert_eq!(
            read_manifest(&std::env::temp_dir().join("no-such-repo")).len(),
            0
        );
        // A manifest from before the current turn projection reads as empty,
        // so every file is projected again with the new terms.
        fs::write(repo.join(INGEST_MANIFEST), "a.jsonl\t42\nb.jsonl\t7\n").unwrap();
        assert!(read_manifest(&repo).is_empty());
        fs::remove_dir_all(&repo).ok();
    }

    /// The mirror-state classifier: same-size is current regardless of age;
    /// divergence within the live window is a growing session (healthy);
    /// old divergence or absence is the hook having failed to fire.
    #[test]
    fn mirror_state_classification() {
        let w = LIVE_SESSION_WINDOW_SECS;
        let fresh = Some(60u64);
        assert_eq!(
            classify_mirror_file(100, Some(100), w * 10, fresh),
            MirrorState::Current
        );
        assert_eq!(
            classify_mirror_file(100, Some(100), 0, fresh),
            MirrorState::Current
        );
        assert_eq!(
            classify_mirror_file(200, Some(100), w / 2, fresh),
            MirrorState::Growing
        );
        assert_eq!(
            classify_mirror_file(200, None, w / 2, fresh),
            MirrorState::Growing
        );
        assert_eq!(
            classify_mirror_file(200, Some(100), w + 1, fresh),
            MirrorState::Stale
        );
        assert_eq!(
            classify_mirror_file(200, None, w + 1, fresh),
            MirrorState::Missing
        );
    }

    /// A live session whose mirror has been behind for weeks must not look
    /// like one that started twenty minutes ago, though both are `Growing`.
    /// The classifier asks how long, and the two cases part.
    #[test]
    fn a_live_session_lagging_for_weeks_is_no_longer_green() {
        let w = LIVE_SESSION_WINDOW_SECS;
        let day = 86_400u64;
        let twenty_days = Some(20 * day);
        let twenty_minutes = Some(20 * 60);

        // Same source, same mirror, same live source age — only the DURATION
        // of the divergence differs, and that is now decisive.
        assert_eq!(
            classify_mirror_file(200, Some(100), w / 2, twenty_minutes),
            MirrorState::Growing,
            "a session that has been running twenty minutes is healthy"
        );
        assert_eq!(
            classify_mirror_file(200, Some(100), w / 2, twenty_days),
            MirrorState::GrowingLong,
            "the same shape after twenty days is a backup deferred indefinitely"
        );

        // A never-mirrored live session, judged by how long it has existed.
        assert_eq!(
            classify_mirror_file(200, None, w / 2, twenty_days),
            MirrorState::GrowingLong
        );

        // The threshold is a boundary, not a vibe.
        let lim = GROWING_DIVERGENCE_LIMIT_SECS;
        assert_eq!(
            classify_mirror_file(200, Some(100), 0, Some(lim)),
            MirrorState::Growing
        );
        assert_eq!(
            classify_mirror_file(200, Some(100), 0, Some(lim + 1)),
            MirrorState::GrowingLong
        );

        // Unknown duration must NOT be invented — it falls back to the old
        // duration-blind answer rather than guessing a bad one.
        assert_eq!(
            classify_mirror_file(200, Some(100), w / 2, None),
            MirrorState::Growing
        );
        // …and a stale or missing verdict never depended on duration anyway.
        assert_eq!(
            classify_mirror_file(200, Some(100), w + 1, twenty_days),
            MirrorState::Stale
        );
    }

    /// Renames like `spaceG.O.A.T.` → `spaceGOAT` and `M4RQ` → `m4rq` match;
    /// two different repos that merely share a word do not.
    #[test]
    fn slug_core_matches_renames_not_neighbours() {
        assert_eq!(
            slug_core("-Users-dev-repos-SQUAD-spaceG-O-A-T-"),
            slug_core("-Users-dev-repos-SQUAD-spaceGOAT"),
        );
        assert_eq!(
            slug_core("-Users-dev-repos-SQUAD--M4RQ"),
            slug_core("-Users-dev-repos-SQUAD-m4rq"),
        );
        assert_ne!(
            slug_core("-Users-dev-repos-SQUAD-lUX"),
            slug_core("-Users-dev-repos-SQUAD-lUX-making"),
            "a neighbouring repo is not a rename"
        );
    }

    /// Legacy trees move into the pocket once; a second run is a no-op; a
    /// pocket-born repo is untouched.
    #[test]
    fn legacy_layout_migrates_once_then_noop() {
        let repo = std::env::temp_dir().join("ravel-sync-test-migrate");
        fs::remove_dir_all(&repo).ok();
        fs::create_dir_all(repo.join(".ravel/oxigraph")).unwrap();
        fs::create_dir_all(repo.join(".ravel/transcripts/claude-code")).unwrap();
        fs::write(repo.join(".ravel/oxigraph/CURRENT"), "x").unwrap();
        fs::write(repo.join(".ravel/transcripts/claude-code/a.jsonl"), "l\n").unwrap();

        assert_eq!(migrate_legacy_layout(&repo).unwrap(), 2, "both trees move");
        assert!(repo.join(".ravel/_ignore/oxigraph/CURRENT").exists());
        assert!(repo.join(TRANSCRIPTS_SUBDIR).join("a.jsonl").exists());
        assert!(
            !repo.join(".ravel/oxigraph").exists(),
            "legacy path is gone"
        );
        assert!(
            !repo.join(".ravel/transcripts").exists(),
            "legacy path is gone"
        );

        assert_eq!(
            migrate_legacy_layout(&repo).unwrap(),
            0,
            "second run is a no-op"
        );
        fs::remove_dir_all(&repo).ok();
    }

    /// Both layouts holding the same tree is ambiguous — refuse, loudly.
    #[test]
    fn migration_refuses_ambiguous_dual_layout() {
        let repo = std::env::temp_dir().join("ravel-sync-test-migrate-dual");
        fs::remove_dir_all(&repo).ok();
        fs::create_dir_all(repo.join(".ravel/oxigraph")).unwrap();
        fs::create_dir_all(repo.join(".ravel/_ignore/oxigraph")).unwrap();

        let err = migrate_legacy_layout(&repo).unwrap_err().to_string();
        assert!(err.contains("refusing to migrate"), "got: {err}");
        assert!(repo.join(".ravel/oxigraph").exists(), "nothing was touched");
        fs::remove_dir_all(&repo).ok();
    }

    /// Prefer the untruncated transcript; fall back to the short one and SAY
    /// that it is the short one.
    #[test]
    fn agy_prefers_full_transcript_and_flags_short_only() {
        let brain = std::env::temp_dir().join("ravel-agy-test-brain");
        fs::remove_dir_all(&brain).ok();
        let logs = |id: &str| brain.join(id).join(".system_generated").join("logs");
        fs::create_dir_all(logs("both")).unwrap();
        fs::create_dir_all(logs("short")).unwrap();
        fs::create_dir_all(logs("neither")).unwrap();
        fs::write(logs("both").join("transcript.jsonl"), "{}").unwrap();
        fs::write(logs("both").join("transcript_full.jsonl"), "{}").unwrap();
        fs::write(logs("short").join("transcript.jsonl"), "{}").unwrap();

        let both = agy_transcript_for(&brain, "both").unwrap();
        assert!(both.source.ends_with("transcript_full.jsonl"));
        assert!(!both.short_only);

        let short = agy_transcript_for(&brain, "short").unwrap();
        assert!(short.source.ends_with("transcript.jsonl"));
        assert!(
            short.short_only,
            "a short-only source must be flagged, not assumed whole"
        );

        assert!(agy_transcript_for(&brain, "neither").is_none());
        fs::remove_dir_all(&brain).ok();
    }

    /// A conversation an agent started names no folder of its own. It goes
    /// to the soul whose conversation began the chain, through any number of
    /// agents in between; one whose chain ends nowhere is still reported.
    #[test]
    fn agy_conversations_an_agent_started_go_where_their_starter_went() {
        let base = std::env::temp_dir().join("ravel-agy-test-started");
        fs::remove_dir_all(&base).ok();
        let root = base.join("store");
        let soul = base.join("kira");
        let other = base.join("tr1pl3x");
        for d in [&soul, &other] {
            fs::create_dir_all(d).unwrap();
        }
        let id = |n: u8| format!("{n:08x}-0000-4000-8000-000000000000");
        let (typed, child, grandchild, theirs, their_child, orphan, lost) =
            (id(1), id(2), id(3), id(4), id(5), id(6), id(7));
        // Started from a workflow script: opens like a typed conversation,
        // and only the index says who started it.
        let (scripted, scripted_child, their_scripted) = (id(8), id(9), id(10));
        let started = |by: &str| {
            format!(
                "{}\n",
                serde_json::json!({"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE",
                    "content": format!("The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n<SYSTEM_MESSAGE>\n[Message] timestamp=2026-11-14T05:04:01Z sender={by} priority=MESSAGE_PRIORITY_HIGH content=paint sender=nobody")})
            )
        };
        let person = "{\"step_index\":0,\"source\":\"USER_EXPLICIT\",\"type\":\"USER_INPUT\",\"content\":\"hi sender=x\"}\n".to_string();
        for (c, first) in [
            (&typed, person.clone()),
            (&child, started(&typed)),
            (&grandchild, started(&child)),
            (&theirs, person.clone()),
            (&their_child, started(&theirs)),
            (&orphan, person.clone()),
            (&lost, started(&id(99))),
            (&scripted, person.clone()),
            (&scripted_child, person.clone()),
            (&their_scripted, person.clone()),
        ] {
            let logs = root.join("brain").join(c).join(".system_generated/logs");
            fs::create_dir_all(&logs).unwrap();
            fs::write(logs.join("transcript_full.jsonl"), first).unwrap();
        }
        let row = |ws: &Path, c: &str| {
            format!(
                "{}\n",
                serde_json::json!({"workspace": ws.to_string_lossy(), "conversationId": c})
            )
        };
        fs::write(
            root.join("history.jsonl"),
            [row(&soul, &typed), row(&other, &theirs)].concat(),
        )
        .unwrap();

        // With no index the scripted ones have no known starter.
        let (_, unattributed) = agy_conversations_in(&root, &soul).unwrap();
        assert_eq!(
            unattributed,
            vec![
                orphan.clone(),
                lost.clone(),
                scripted.clone(),
                scripted_child.clone(),
                their_scripted.clone()
            ]
        );
        let conn = rusqlite::Connection::open(root.join("conversation_summaries.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE conversation_summaries (conversation_id text PRIMARY KEY, \
             parent_conversation_id text NOT NULL DEFAULT '', \
             spawner_conversation_id text NOT NULL DEFAULT '');",
        )
        .unwrap();
        for (c, parent, spawner) in [
            (&scripted, "", grandchild.as_str()),
            (&scripted_child, scripted.as_str(), typed.as_str()),
            (&their_scripted, "", theirs.as_str()),
            (&orphan, "", ""),
        ] {
            conn.execute(
                "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3)",
                [c.as_str(), parent, spawner],
            )
            .unwrap();
        }
        drop(conn);

        let (mine, unattributed) = agy_conversations_in(&root, &soul).unwrap();
        let mut got: Vec<_> = mine.iter().map(|c| c.id.clone()).collect();
        got.sort();
        assert_eq!(
            got,
            vec![
                typed.clone(),
                child.clone(),
                grandchild.clone(),
                scripted.clone(),
                scripted_child.clone()
            ]
        );
        assert_eq!(unattributed, vec![orphan.clone(), lost.clone()]);

        let (mine, unattributed) = agy_conversations_in(&root, &other).unwrap();
        let mut got: Vec<_> = mine.iter().map(|c| c.id.clone()).collect();
        got.sort();
        assert_eq!(got, vec![theirs, their_child, their_scripted]);
        assert_eq!(
            unattributed,
            vec![orphan, lost],
            "the same list for every soul"
        );
        fs::remove_dir_all(&base).ok();
    }

    /// Reads the real Antigravity folder; writes nothing.
    /// `RAVEL_TRIAL_REPO=/path/to/soul cargo test --release real_agy_owners -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_agy_owners() {
        let repo = PathBuf::from(std::env::var("RAVEL_TRIAL_REPO").expect("RAVEL_TRIAL_REPO"));
        let (mine, unattributed) = agy_conversations_for(&repo).unwrap();
        println!(
            "{}: {} conversation(s); {} on disk belong to no soul",
            repo.display(),
            mine.len(),
            unattributed.len()
        );
    }

    /// `history.jsonl` is the agy analogue of the claude path slug: rows carry
    /// `workspace` + `conversationId`, a conversation repeats across many rows,
    /// and the earliest rows have no conversation yet.
    /// A soul's folder is renamed: its older conversations still name the old
    /// path. The ones its mirror holds stay its own; a neighbour's do not move
    /// in; one whose folder still exists elsewhere is left to its owner.
    #[test]
    fn agy_conversations_follow_a_renamed_soul_by_its_mirror() {
        let base = std::env::temp_dir().join("ravel-agy-test-renamed");
        fs::remove_dir_all(&base).ok();
        let root = base.join("store");
        let soul = base.join("tr1p-l3x");
        let other = base.join("kira");
        let gone = base.join("TR1P.L3X-was-here");
        let gone_other = base.join("someone-else-was-here");
        for d in [&soul, &other] {
            fs::create_dir_all(d.join(AGY_TRANSCRIPTS_SUBDIR)).unwrap();
        }
        for id in [
            "old-mine",
            "new-mine",
            "old-stranger",
            "old-kira",
            "moved-live",
        ] {
            let logs = root.join("brain").join(id).join(".system_generated/logs");
            fs::create_dir_all(&logs).unwrap();
            fs::write(logs.join("transcript_full.jsonl"), "{}\n").unwrap();
        }
        let row = |ws: &Path, id: &str| {
            format!(
                "{}\n",
                serde_json::json!({"workspace": ws.to_string_lossy(), "conversationId": id})
            )
        };
        fs::write(
            root.join("history.jsonl"),
            [
                row(&gone, "old-mine"),
                row(&soul, "new-mine"),
                row(&gone_other, "old-stranger"),
                row(&gone, "old-kira"),
                row(&other, "moved-live"),
            ]
            .concat(),
        )
        .unwrap();
        // This soul's mirror holds its own old conversation, and (as it can
        // after a shared past) one that now lives in kira's folder.
        for id in ["old-mine", "moved-live"] {
            fs::write(
                soul.join(AGY_TRANSCRIPTS_SUBDIR)
                    .join(format!("{id}.jsonl")),
                "{}\n",
            )
            .unwrap();
        }
        fs::write(
            other.join(AGY_TRANSCRIPTS_SUBDIR).join("old-kira.jsonl"),
            "{}\n",
        )
        .unwrap();

        let ids = |repo: &Path| -> Vec<String> {
            let (mine, unattributed) = agy_conversations_in(&root, repo).unwrap();
            assert!(
                unattributed.is_empty(),
                "every conversation is in history.jsonl"
            );
            mine.into_iter().map(|c| c.id).collect()
        };
        assert_eq!(ids(&soul), ["new-mine", "old-mine"]);
        assert_eq!(ids(&other), ["moved-live", "old-kira"]);
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn agy_workspace_map_groups_and_dedupes() {
        let root = std::env::temp_dir().join("ravel-agy-test-history");
        fs::remove_dir_all(&root).ok();
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("history.jsonl"),
            [
                r#"{"display":"hi","timestamp":1,"workspace":"/w/one"}"#,
                r#"{"display":"a","timestamp":2,"workspace":"/w/one","conversationId":"c1"}"#,
                r#"{"display":"b","timestamp":3,"workspace":"/w/one","conversationId":"c1"}"#,
                r#"{"display":"c","timestamp":4,"workspace":"/w/one","conversationId":"c2"}"#,
                r#"{"display":"d","timestamp":5,"workspace":"/w/two","conversationId":"c3"}"#,
                r#"garbage"#,
            ]
            .join("\n"),
        )
        .unwrap();

        let map = agy_workspace_map(&root).unwrap();
        assert_eq!(map.len(), 2);
        assert_eq!(map[0].0, "/w/one");
        assert_eq!(
            map[0].1,
            vec!["c1", "c2"],
            "repeated ids collapse, order preserved"
        );
        assert_eq!(map[1].1, vec!["c3"]);

        // A missing history file is empty, not an error — most machines have no
        // Antigravity CLI at all.
        assert!(agy_workspace_map(&std::env::temp_dir().join("nope"))
            .unwrap()
            .is_empty());
        fs::remove_dir_all(&root).ok();
    }

    /// An Antigravity conversation is loaded whole once; after that an
    /// untouched one costs nothing, a grown one gives up only its new lines,
    /// and one whose earlier lines changed is loaded whole again.
    #[test]
    fn a_grown_agy_conversation_is_picked_up_where_the_last_pass_stopped() {
        let dir = std::env::temp_dir().join(format!("ravel-agy-grow-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        let mirror = dir.join("mirror");
        fs::create_dir_all(&mirror).unwrap();
        let source = dir.join("transcript_full.jsonl");
        let row = |i: u64, text: &str| {
            format!(
                r#"{{"step_index":{i},"type":"PLANNER_RESPONSE","source":"MODEL","status":"DONE","created_at":"2026-11-22T14:00:{i:02}Z","content":"{text}"}}"#
            ) + "\n"
        };
        fs::write(&source, row(0, "one") + &row(1, "two")).unwrap();
        let c = AgyConversation {
            id: "conv".into(),
            source: source.clone(),
            short_only: false,
        };
        let store = oxigraph::store::Store::new().unwrap();
        let names = crate::names::Names::new("7r1pl3f0rc3", "kira").unwrap();
        let mut manifest = std::collections::HashMap::new();
        let turns = |store: &oxigraph::store::Store| {
            graph::query_rows(store, "SELECT ?t ?x ?p WHERE { GRAPH ?g { ?t <https://subtexture.org/ontology/ravel/text> ?x OPTIONAL { ?t <https://subtexture.org/ontology/ravel/parentTurn> ?p } } } ORDER BY ?t").unwrap()
        };
        let pass = |manifest: &mut std::collections::HashMap<String, String>| {
            let mut st = AgyStats::default();
            sync_agy_one(&c, &mirror, &store, &names, manifest, &mut st).unwrap();
            st
        };

        let st = pass(&mut manifest);
        assert_eq!((st.sessions, st.turns, st.mirrored), (1, 2, 1));
        // Untouched: nothing read, nothing loaded.
        let st = pass(&mut manifest);
        assert_eq!((st.sessions, st.turns, st.skipped), (0, 0, 1));

        // Two lines more: only they are loaded, and the first of them still
        // names the step before it as its parent.
        let mut f = fs::OpenOptions::new().append(true).open(&source).unwrap();
        std::io::Write::write_all(&mut f, (row(2, "three") + &row(3, "four")).as_bytes()).unwrap();
        drop(f);
        let st = pass(&mut manifest);
        assert_eq!((st.sessions, st.turns, st.mirrored), (1, 2, 1));
        let rows = turns(&store);
        assert_eq!(rows.len(), 4, "{rows:?}");
        let third = rows.iter().find(|r| r["x"] == "three").unwrap();
        assert!(
            third["p"].ends_with(&crate::agy::turn_id("conv", 1)),
            "{third:?}"
        );
        assert_eq!(
            fs::read(&source).unwrap(),
            fs::read(mirror.join("conv.jsonl")).unwrap()
        );

        // An earlier line rewritten: the whole conversation is loaded again.
        fs::write(
            &source,
            row(0, "one") + &row(1, "TWO") + &row(2, "three") + &row(3, "four"),
        )
        .unwrap();
        let st = pass(&mut manifest);
        assert_eq!((st.sessions, st.turns), (1, 4));
        let rows = turns(&store);
        assert_eq!(rows.len(), 4, "{rows:?}");
        assert!(rows.iter().any(|r| r["x"] == "TWO"));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The agy manifest stores a CONTENT HASH where the claude one stores a
    /// byte length — separate files, because the same column meaning two
    /// different things is how a stale entry passes for a fresh one.
    #[test]
    fn agy_manifest_round_trips_hashes() {
        let repo = std::env::temp_dir().join("ravel-agy-test-manifest");
        fs::remove_dir_all(&repo).ok();
        fs::create_dir_all(repo.join(".ravel/_ignore")).unwrap();
        let mut m = std::collections::HashMap::new();
        m.insert(
            "d6bf9dc3-c6e6-49ef-9e9b-fc70c7186501".to_string(),
            "a".repeat(64),
        );
        write_agy_manifest(&repo, &m).unwrap();
        assert_eq!(read_agy_manifest(&repo), m);
        assert!(
            !repo.join(INGEST_MANIFEST).exists(),
            "must not collide with the claude manifest"
        );
        fs::remove_dir_all(&repo).ok();
    }

    /// An in-place rewrite that keeps the file the SAME SIZE must still be seen.
    /// This is the whole reason the agy shelf hashes instead of measuring: the
    /// client rewrites a step's line from RUNNING to DONE without appending.
    #[test]
    fn agy_change_detection_catches_a_same_size_rewrite() {
        let dir = std::env::temp_dir().join("ravel-agy-test-hash");
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.jsonl");
        fs::write(&f, r#"{"status":"RUNNING"}"#).unwrap();
        let before = file_sha256(&f).unwrap();
        let before_len = fs::metadata(&f).unwrap().len();

        fs::write(&f, r#"{"status":"DONE___"}"#).unwrap();
        let after = file_sha256(&f).unwrap();
        assert_eq!(
            before_len,
            fs::metadata(&f).unwrap().len(),
            "same size by construction"
        );
        assert_ne!(
            before, after,
            "size says unchanged; the hash says otherwise"
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// The slug is the absolute repo path with slashes flattened to dashes.
    #[test]
    fn sessions_dir_slug_matches_claude_code_convention() {
        let repo = std::env::temp_dir().join("ravel-sync-test-slug");
        fs::create_dir_all(&repo).unwrap();
        let dir = claude_sessions_dir_for(&repo).unwrap();
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert!(
            name.starts_with('-'),
            "abs path starts with / → slug starts with -"
        );
        assert!(name.contains("ravel-sync-test-slug"));
        assert!(!name.contains('/'));
        fs::remove_dir_all(&repo).ok();
    }

    /// Subagent and workflow transcripts nest under a session's directory;
    /// the mirror keeps the same shape, and a second pass copies nothing.
    #[test]
    fn mirror_walks_nested_subagent_transcripts() {
        let base = std::env::temp_dir().join("ravel-sync-test-nested");
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let dst = base.join("dst");
        fs::create_dir_all(src.join("s1/subagents")).unwrap();
        fs::write(src.join("s1.jsonl"), "a\n").unwrap();
        fs::write(src.join("s1/subagents/agent-x.jsonl"), "b\n").unwrap();
        assert_eq!(mirror_jsonl(&src, &dst).unwrap(), (2, 0));
        assert!(dst.join("s1/subagents/agent-x.jsonl").is_file());
        assert_eq!(mirror_jsonl(&src, &dst).unwrap(), (0, 2));
        assert_eq!(walk_jsonl(&dst).len(), 2);
    }

    /// Moving a repo behind a symlink leaves open sessions writing to the
    /// OLD directory. Their names are in the mirror, so health says "already
    /// mirrored" while the mirror falls behind. The
    /// scan must compare BYTES, walk nested subagent files, honour a
    /// date-prefixed backfill copy, and let a just-written file count as live.
    #[cfg(unix)]
    #[test]
    fn the_current_directory_under_another_name_is_not_a_sibling() {
        let base = std::env::temp_dir().join("ravel-sync-test-sibling-same-place");
        let _ = fs::remove_dir_all(&base);
        let projects = base.join("projects");
        let current = projects.join("-path-soul");
        let mirror = base.join("mirror");
        fs::create_dir_all(&current).unwrap();
        fs::create_dir_all(&mirror).unwrap();
        fs::write(current.join("s1.jsonl"), "a\n").unwrap();
        fs::write(mirror.join("s1.jsonl"), "a\n").unwrap();
        std::os::unix::fs::symlink(&current, projects.join("-other-name-soul")).unwrap();

        assert!(sibling_slugs_in(&projects, &current, &mirror)
            .unwrap()
            .is_empty());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sibling_scan_counts_bytes_not_names() {
        let base = std::env::temp_dir().join("ravel-sync-test-sibling-bytes");
        let _ = fs::remove_dir_all(&base);
        let projects = base.join("projects");
        let current = projects.join("-new-path-soul");
        let old = projects.join("-old-path-soul");
        let mirror = base.join("mirror");
        fs::create_dir_all(&current).unwrap();
        fs::create_dir_all(old.join("s2/subagents")).unwrap();
        fs::create_dir_all(&mirror).unwrap();
        let aged = |p: &Path| {
            let f = fs::OpenOptions::new().write(true).open(p).unwrap();
            f.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600))
                .unwrap();
        };
        // s1: grew after its last copy — same name, more bytes.
        fs::write(old.join("s1.jsonl"), "a\nb\nc\n").unwrap();
        fs::write(mirror.join("s1.jsonl"), "a\n").unwrap();
        // s2: mirrored in full, but a nested subagent file never copied.
        fs::write(old.join("s2.jsonl"), "x\n").unwrap();
        fs::write(mirror.join("s2.jsonl"), "x\n").unwrap();
        fs::write(old.join("s2/subagents/agent-a.jsonl"), "sub\n").unwrap();
        // s3: only a date-prefixed backfill copy, full size — home.
        fs::write(old.join("s3.jsonl"), "q\n").unwrap();
        fs::write(mirror.join("2026-07-23-s3.jsonl"), "q\n").unwrap();
        for p in walk_jsonl(&old) {
            aged(&p);
        }

        let sibs = sibling_slugs_in(&projects, &current, &mirror).unwrap();
        assert_eq!(sibs.len(), 1);
        let sib = &sibs[0];
        assert!(sib.proven);
        assert_eq!((sib.sessions, sib.transcripts), (3, 4));
        assert_eq!(sib.unmirrored, 2, "grown s1 and never-copied subagent");
        assert_eq!(sib.unmirrored_bytes, 4 + 4);
        assert_eq!(sib.growing, 0);

        // Once mirrored from, nothing is behind.
        mirror_jsonl(&old, &mirror).unwrap();
        let sib = &sibling_slugs_in(&projects, &current, &mirror).unwrap()[0];
        assert_eq!(sib.unmirrored, 0);

        // A write in the last minutes is a live session, not a finding.
        fs::write(old.join("s1.jsonl"), "a\nb\nc\nd\n").unwrap();
        let sib = &sibling_slugs_in(&projects, &current, &mirror).unwrap()[0];
        assert_eq!((sib.unmirrored, sib.growing), (0, 1));
        fs::remove_dir_all(&base).ok();
    }

    /// A session present in both the old and the current directory is two
    /// live copies of one id; the mirror can hold only one, so it is named.
    /// And a directory that only LOOKS like ours is never proven.
    #[test]
    fn sibling_scan_names_overlap_and_keeps_suspects_apart() {
        let base = std::env::temp_dir().join("ravel-sync-test-sibling-overlap");
        let _ = fs::remove_dir_all(&base);
        let projects = base.join("projects");
        let current = projects.join("-repos-SQUAD-spaceGOAT");
        let old = projects.join("-old-SQUAD-spaceGOAT");
        let lookalike = projects.join("-repos-SQUAD-spaceG-O-A-T-");
        let mirror = base.join("mirror");
        for d in [&current, &old, &lookalike, &mirror] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(current.join("dup.jsonl"), "1\n").unwrap();
        fs::write(old.join("dup.jsonl"), "1\n2\n").unwrap();
        fs::write(mirror.join("dup.jsonl"), "1\n2\n").unwrap();
        fs::write(lookalike.join("other.jsonl"), "z\n").unwrap();

        let sibs = sibling_slugs_in(&projects, &current, &mirror).unwrap();
        let old_s = sibs
            .iter()
            .find(|s| s.slug == "-old-SQUAD-spaceGOAT")
            .unwrap();
        assert!(old_s.proven);
        assert_eq!(old_s.in_both, vec!["dup.jsonl".to_string()]);
        let look = sibs
            .iter()
            .find(|s| s.slug == "-repos-SQUAD-spaceG-O-A-T-")
            .unwrap();
        assert!(!look.proven, "a name resemblance is not evidence");
        assert_eq!(
            look.unmirrored, 1,
            "a fresh file in a suspect dir is never 'live'"
        );
        fs::remove_dir_all(&base).ok();
    }

    /// Claude Code files `TR1P.L3X` under `TR1P-L3X`: dots become dashes.
    #[test]
    fn slug_turns_dots_into_dashes_like_claude_code() {
        let repo = std::env::temp_dir().join("ravel-sync-test-TR1P.L3X");
        fs::create_dir_all(&repo).unwrap();
        let dir = claude_sessions_dir_for(&repo).unwrap();
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.ends_with("ravel-sync-test-TR1P-L3X"), "{name}");
        assert!(!name.contains('.'), "{name}");
    }
}

#[cfg(test)]
mod claude_ai_tests {
    use super::*;
    use crate::claude_ai::tests::write_fixture;

    fn fresh(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("ravel-claude-ai-{name}"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("soul")).unwrap();
        base
    }

    /// Turns in the store, and the text of one turn.
    fn turns(repo: &Path) -> (usize, Option<String>) {
        let store = graph::open(repo.join(STORE_SUBDIR)).unwrap();
        let q = "SELECT (COUNT(DISTINCT ?t) AS ?n) WHERE { GRAPH ?g { ?t a <https://subtexture.org/ontology/ravel/Turn> } }";
        let n = graph::query_rows(&store, q).unwrap()[0]["n"]
            .parse()
            .unwrap();
        let q = "SELECT ?x WHERE { GRAPH ?g { <https://subtexture.org/ravel/Turn/m4> <https://subtexture.org/ontology/ravel/text> ?x } }";
        let x = graph::query_rows(&store, q)
            .unwrap()
            .first()
            .map(|r| r["x"].clone());
        (n, x)
    }

    #[test]
    fn import_copies_ingests_and_repeating_it_changes_nothing() {
        let base = fresh("repeat");
        let repo = base.join("soul");
        let export = base.join("data-2024-01-02-batch-0000");
        write_fixture(&export, false);

        let out = import_claude_ai(&repo, &export).unwrap();
        assert!(matches!(out, ImportOutcome::Copied { files: 2, .. }));
        let st = sync_claude_ai(&repo).unwrap();
        assert_eq!((st.exports, st.conversations, st.turns), (1, 2, 3));
        assert_eq!(turns(&repo).0, 3);

        // Same export again: recognized, nothing copied, nothing re-projected.
        let out = import_claude_ai(&repo, &export).unwrap();
        assert!(matches!(out, ImportOutcome::AlreadyImported { .. }));
        let st = sync_claude_ai(&repo).unwrap();
        assert_eq!(
            (st.conversations, st.skipped),
            (0, 0),
            "an unchanged shelf is not even parsed"
        );
        assert_eq!(turns(&repo).0, 3);
    }

    #[test]
    fn a_newer_export_adds_and_an_older_one_never_rolls_back() {
        let base = fresh("newer");
        let repo = base.join("soul");
        // Names sort OPPOSITE to age, so only the version key, never the
        // directory order, can pick the right copy.
        let old = base.join("export-b-older");
        let new = base.join("export-a-newer");
        write_fixture(&old, false);
        write_fixture(&new, true); // c2 has grown by one reply, m4

        // Newer first, older after: the order history really arrives in.
        import_claude_ai(&repo, &new).unwrap();
        sync_claude_ai(&repo).unwrap();
        assert_eq!(turns(&repo), (4, Some("and more".to_string())));

        import_claude_ai(&repo, &old).unwrap();
        let st = sync_claude_ai(&repo).unwrap();
        assert_eq!(st.exports, 2);
        assert_eq!(st.conversations, 0, "the older export holds nothing newer");
        assert_eq!(
            turns(&repo),
            (4, Some("and more".to_string())),
            "m4 survives"
        );
    }

    #[test]
    fn a_different_export_under_a_known_name_is_refused() {
        let base = fresh("clash");
        let repo = base.join("soul");
        let a = base.join("one").join("data-x");
        let b = base.join("two").join("data-x");
        write_fixture(&a, false);
        write_fixture(&b, true);
        import_claude_ai(&repo, &a).unwrap();
        let err = import_claude_ai(&repo, &b).unwrap_err().to_string();
        assert!(err.contains("different contents"), "{err}");
    }

    #[test]
    fn a_directory_that_is_not_an_export_is_refused() {
        let base = fresh("notexport");
        let repo = base.join("soul");
        let d = base.join("random");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("conversations.json"), "[]").unwrap();
        assert!(import_claude_ai(&repo, &d).is_err());
        assert!(!repo.join(CLAUDE_AI_SUBDIR).exists());
    }
}

#[cfg(test)]
mod moved_session_tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    fn id(n: u32) -> String {
        format!("{n:08}-0000-0000-0000-000000000000")
    }

    fn prompt(n: u32, cwd: &Path) -> String {
        format!(
            "{{\"type\":\"user\",\"uuid\":\"{}\",\"cwd\":\"{}\",\"timestamp\":\"2026-01-01T00:00:{n:02}Z\",\"message\":{{\"role\":\"user\",\"content\":\"prompt {n}\"}}}}\n",
            id(n),
            cwd.display()
        )
    }

    fn reply(n: u32, cwd: &Path) -> String {
        format!(
            "{{\"type\":\"assistant\",\"uuid\":\"{}\",\"cwd\":\"{}\",\"timestamp\":\"2026-01-01T00:00:{n:02}Z\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"reply {n}\"}}]}}}}\n",
            id(n),
            cwd.display()
        )
    }

    fn tool_result(n: u32, cwd: &Path) -> String {
        format!(
            "{{\"type\":\"user\",\"uuid\":\"{}\",\"cwd\":\"{}\",\"timestamp\":\"2026-01-01T00:00:{n:02}Z\",\"toolUseResult\":{{}},\"message\":{{\"role\":\"user\",\"content\":[{{\"type\":\"tool_result\",\"tool_use_id\":\"t{n}\",\"content\":\"ok\"}}]}}}}\n",
            id(n),
            cwd.display()
        )
    }

    fn turn_ids(repo: &Path) -> Vec<String> {
        let store = graph::open_read_only(repo.join(STORE_SUBDIR)).unwrap();
        let mut ids: Vec<String> = graph::query_rows(
            &store,
            "SELECT DISTINCT ?id WHERE { GRAPH ?g { ?t <https://subtexture.org/ontology/ravel/turnId> ?id } }",
        )
        .unwrap()
        .into_iter()
        .map(|r| r["id"].clone())
        .collect();
        ids.sort();
        ids
    }

    #[test]
    fn a_handed_subagent_transcript_keeps_its_path_and_stays_out_of_memory() {
        let base = std::env::temp_dir().join(format!("ravel-handed-sub-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        for d in ["soul-a/.git", "soul-b/.git", "sessions-a", "sessions-b"] {
            fs::create_dir_all(base.join(d)).unwrap();
        }
        let a = fs::canonicalize(base.join("soul-a")).unwrap();
        let b = fs::canonicalize(base.join("soul-b")).unwrap();
        let (src_a, src_b) = (base.join("sessions-a"), base.join("sessions-b"));

        // A session of soul A started a subagent that worked in soul B.
        fs::write(
            src_a.join("s1.jsonl"),
            [prompt(1, &a), reply(2, &a)].concat(),
        )
        .unwrap();
        let sub = src_a.join("s1").join("subagents");
        fs::create_dir_all(&sub).unwrap();
        fs::write(
            sub.join("agent-x.jsonl"),
            [prompt(3, &b), reply(4, &b)].concat(),
        )
        .unwrap();

        let for_a = Neighbours {
            others: vec![b.clone()],
            handed: vec![],
        };
        let st = sync_soul_among(&a, Some(&src_a), &for_a).unwrap();
        let in_a = a
            .join(TRANSCRIPTS_SUBDIR)
            .join("s1/subagents/agent-x.jsonl");
        assert!(st.handed_out.iter().any(|(f, o)| f == &in_a && o == &b));

        let for_b = Neighbours {
            others: vec![a.clone()],
            handed: vec![in_a],
        };
        sync_soul_among(&b, Some(&src_b), &for_b).unwrap();
        let mirror_b = b.join(TRANSCRIPTS_SUBDIR);
        assert!(mirror_b.join("s1/subagents/agent-x.jsonl").is_file());
        assert!(
            !mirror_b.join("agent-x.jsonl").exists(),
            "a subagent's file is never flattened into the top of the mirror"
        );
        assert!(turn_ids(&b).contains(&id(3)), "B still keeps the turns");
        // A copy flattened by an older build is still known by its records.
        let flat = mirror_b.join("agent-old.jsonl");
        let sidechain = prompt(5, &b).replacen("{", "{\"isSidechain\":true,", 1);
        fs::write(&flat, sidechain).unwrap();
        assert!(
            crate::memory_extract::conversations(&b).unwrap().is_empty(),
            "a subagent's prompt is no one's words to remember"
        );
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn a_flat_subagent_copy_gives_its_turns_back_to_its_own_file() {
        let base = std::env::temp_dir().join(format!("ravel-flat-sub-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        for d in ["soul/.git", "sessions"] {
            fs::create_dir_all(base.join(d)).unwrap();
        }
        let repo = fs::canonicalize(base.join("soul")).unwrap();
        let src = base.join("sessions");
        let mirror = repo.join(TRANSCRIPTS_SUBDIR);
        let side = |r: String| r.replacen('{', "{\"sessionId\":\"s1\",\"isSidechain\":true,", 1);
        let body = [side(prompt(3, &repo)), side(reply(4, &repo))].concat();
        fs::write(
            src.join("s1.jsonl"),
            [prompt(1, &repo), reply(2, &repo)].concat(),
        )
        .unwrap();

        // An earlier build left a flat copy at the top of the mirror and
        // loaded it before its own file was there.
        fs::create_dir_all(&mirror).unwrap();
        fs::write(mirror.join("agent-x.jsonl"), &body).unwrap();
        // A subagent in the older layout, with no twin, stays.
        fs::write(mirror.join("agent-old.jsonl"), side(prompt(5, &repo))).unwrap();
        sync_soul(&repo, Some(&src)).unwrap();
        let owner = |n: u32| {
            let store = graph::open_read_only(repo.join(STORE_SUBDIR)).unwrap();
            let mut g: Vec<String> = graph::query_rows(
                &store,
                &format!(
                    "SELECT ?g WHERE {{ GRAPH ?g {{ ?t <https://subtexture.org/ontology/ravel/turnId> \"{}\" }} }}",
                    id(n)
                ),
            )
            .unwrap()
            .into_iter()
            .map(|r| r["g"].clone())
            .collect();
            g.sort();
            g
        };
        assert_eq!(owner(3).len(), 1);
        assert!(
            !owner(3)[0].contains("subagents"),
            "the flat copy owns it so far"
        );

        let sub = src.join("s1").join("subagents");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("agent-x.jsonl"), &body).unwrap();
        let st = sync_soul(&repo, Some(&src)).unwrap();
        assert_eq!(st.superseded, 1);
        for n in [3, 4] {
            let g = owner(n);
            assert_eq!(g.len(), 1, "turn {n} is in one graph: {g:?}");
            assert!(
                g[0].contains("subagents"),
                "turn {n} is its own file's: {g:?}"
            );
        }
        assert_eq!(owner(5).len(), 1, "a subagent with no twin keeps its turns");
        assert!(
            mirror.join("agent-x.jsonl").is_file(),
            "the copy itself is left on disk"
        );

        // Nothing changes on the next pass.
        let st = sync_soul(&repo, Some(&src)).unwrap();
        assert_eq!((st.sessions, st.superseded), (0, 1));
        assert!(owner(3)[0].contains("subagents"));
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn mirror_relative_keeps_the_path_under_the_mirror() {
        let m = Path::new("/x/soul").join(TRANSCRIPTS_SUBDIR);
        assert_eq!(
            mirror_relative(&m.join("s1/subagents/agent-x.jsonl")),
            Some(PathBuf::from("s1/subagents/agent-x.jsonl"))
        );
        assert_eq!(
            mirror_relative(&m.join("s1.jsonl")),
            Some(PathBuf::from("s1.jsonl"))
        );
        assert_eq!(mirror_relative(Path::new("/elsewhere/s2.jsonl")), None);
    }

    #[test]
    fn a_session_resumed_from_another_souls_folder_files_each_turn_where_it_was_taken() {
        let base = std::env::temp_dir().join(format!("ravel-moved-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        for d in [
            "soul-a/.git",
            "soul-b/.git",
            "code",
            "sessions-a",
            "sessions-b",
        ] {
            fs::create_dir_all(base.join(d)).unwrap();
        }
        let a = fs::canonicalize(base.join("soul-a")).unwrap();
        let b = fs::canonicalize(base.join("soul-b")).unwrap();
        let code = fs::canonicalize(base.join("code")).unwrap();
        let (src_a, src_b) = (base.join("sessions-a"), base.join("sessions-b"));

        // Begun in soul A; resumed from soul B's folder at turn 3; at turn 5
        // a command ran in a code repository for a moment.
        let file = src_a.join("s1.jsonl");
        let lines = [
            prompt(1, &a),
            reply(2, &a),
            prompt(3, &b),
            reply(4, &b),
            tool_result(5, &code),
            reply(6, &b),
        ]
        .concat();
        fs::write(&file, lines).unwrap();

        let for_a = Neighbours {
            others: vec![b.clone()],
            handed: vec![],
        };
        let st = sync_soul_among(&a, Some(&src_a), &for_a).unwrap();
        assert_eq!(
            turn_ids(&a),
            vec![id(1), id(2)],
            "A keeps only what was taken in A"
        );
        let mirrored_in_a = a.join(TRANSCRIPTS_SUBDIR).join("s1.jsonl");
        assert_eq!(st.handed_out, vec![(mirrored_in_a.clone(), b.clone())]);
        assert_eq!(
            fs::read(&mirrored_in_a).unwrap(),
            fs::read(&file).unwrap(),
            "the copy stays whole"
        );

        let for_b = Neighbours {
            others: vec![a.clone()],
            handed: vec![mirrored_in_a.clone()],
        };
        sync_soul_among(&b, Some(&src_b), &for_b).unwrap();
        let in_b = turn_ids(&b);
        for n in [3, 4, 6] {
            assert!(in_b.contains(&id(n)), "B holds turn {n}: {in_b:?}");
        }
        assert!(!in_b.contains(&id(1)) && !in_b.contains(&id(2)));

        // An unchanged file still says whose turns it holds.
        let st = sync_soul_among(&a, Some(&src_a), &for_a).unwrap();
        assert_eq!(st.handed_out, vec![(mirrored_in_a.clone(), b.clone())]);

        // The session goes on in B: the new turn lands in B, not A.
        fs::OpenOptions::new()
            .append(true)
            .open(&file)
            .unwrap()
            .write_all(reply(7, &b).as_bytes())
            .unwrap();
        sync_soul_among(&a, Some(&src_a), &for_a).unwrap();
        sync_soul_among(&b, Some(&src_b), &for_b).unwrap();
        assert_eq!(turn_ids(&a), vec![id(1), id(2)]);
        assert!(turn_ids(&b).contains(&id(7)));

        // The memory reader of each soul is told the other soul's turns.
        let theirs = |repo: &Path| {
            let mut v: Vec<String> = turns_of_other_souls(repo, "s1.jsonl")
                .unwrap()
                .unwrap()
                .into_iter()
                .collect();
            v.sort();
            v
        };
        assert_eq!(theirs(&a), vec![id(3), id(4), id(5), id(6), id(7)]);
        assert_eq!(theirs(&b), vec![id(1), id(2)]);

        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn a_soul_reached_through_a_link_is_still_that_soul() {
        let base = std::env::temp_dir().join(format!("ravel-linked-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        for d in ["real/soul-a/.git", "real/soul-b/.git", "sessions-a"] {
            fs::create_dir_all(base.join(d)).unwrap();
        }
        std::os::unix::fs::symlink(base.join("real"), base.join("link")).unwrap();
        let a = fs::canonicalize(base.join("real/soul-a")).unwrap();
        let b = fs::canonicalize(base.join("real/soul-b")).unwrap();
        // The session names soul B through the link.
        let b_by_link = base.join("link/soul-b");
        let src = base.join("sessions-a");
        fs::write(
            src.join("s.jsonl"),
            [
                prompt(1, &a),
                reply(2, &a),
                prompt(3, &b_by_link),
                reply(4, &b_by_link),
            ]
            .concat(),
        )
        .unwrap();
        let nb = Neighbours {
            others: vec![b.clone()],
            handed: vec![],
        };
        let st = sync_soul_among(&a, Some(&src), &nb).unwrap();
        assert_eq!(turn_ids(&a), vec![id(1), id(2)]);
        assert_eq!(st.handed_out.len(), 1);
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn the_deeper_soul_folder_wins() {
        let base = std::env::temp_dir().join(format!("ravel-nested-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        fs::create_dir_all(base.join("outer/inner")).unwrap();
        let outer = fs::canonicalize(base.join("outer")).unwrap();
        let inner = fs::canonicalize(base.join("outer/inner")).unwrap();
        let cwd = inner.join("src");
        assert_eq!(
            place_of(&cwd.to_string_lossy(), &outer, std::slice::from_ref(&inner)),
            Place::Other(0)
        );
        assert_eq!(
            place_of(
                &outer.to_string_lossy(),
                &outer,
                std::slice::from_ref(&inner)
            ),
            Place::Here
        );
        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn a_soul_that_never_left_its_folder_reads_only_what_is_new() {
        let base = std::env::temp_dir().join(format!("ravel-stayed-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        for d in ["soul-a/.git", "soul-b", "sessions-a"] {
            fs::create_dir_all(base.join(d)).unwrap();
        }
        let a = fs::canonicalize(base.join("soul-a")).unwrap();
        let b = fs::canonicalize(base.join("soul-b")).unwrap();
        let src = base.join("sessions-a");
        let file = src.join("s.jsonl");
        fs::write(&file, [prompt(1, &a), reply(2, &a)].concat()).unwrap();
        let nb = Neighbours {
            others: vec![b],
            handed: vec![],
        };
        sync_soul_among(&a, Some(&src), &nb).unwrap();
        fs::OpenOptions::new()
            .append(true)
            .open(&file)
            .unwrap()
            .write_all(reply(3, &a).as_bytes())
            .unwrap();
        let st = sync_soul_among(&a, Some(&src), &nb).unwrap();
        assert_eq!(st.turns, 1, "only the new line is read");
        assert!(st.handed_out.is_empty());
        assert!(turns_of_other_souls(&a, "s.jsonl").unwrap().is_none());
        fs::remove_dir_all(&base).ok();
    }
}

#[cfg(test)]
mod qwen_code_tests {
    use super::*;
    use std::fs;

    #[test]
    fn mirrors_jsonl_and_sidecars_and_reports_unattributed_without_guessing() {
        let base = std::env::temp_dir().join(format!("ravel-qwen-sync-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let soul = base.join("soul-demo");
        let other_dir = base.join("unregistered-folder");
        fs::create_dir_all(soul.join(".git")).unwrap();
        fs::create_dir_all(&other_dir).unwrap();
        let soul_canon = fs::canonicalize(&soul).unwrap();
        let other_canon = fs::canonicalize(&other_dir).unwrap();

        let projects = base.join("qwen-projects");
        let chats = projects.join("-synthetic-slug").join("chats");
        fs::create_dir_all(&chats).unwrap();

        let fixture = include_str!("../tests/fixtures/qwen/sample.jsonl");
        fs::write(chats.join("sess-good.jsonl"), fixture).unwrap();
        fs::write(
            chats.join("sess-good.cwd.json"),
            serde_json::json!({"version": 1, "cwd": soul_canon.display().to_string()}).to_string(),
        )
        .unwrap();
        fs::write(chats.join("sess-good.attribution.json"), r#"{"v":1}"#).unwrap();
        fs::write(chats.join("sess-good.telemetry.json"), r#"{"big":true}"#).unwrap();

        // Missing sidecar -> reported as missing.
        fs::write(chats.join("sess-orphan.jsonl"), fixture).unwrap();
        // Unreadable sidecar -> reported as unreadable, not missing.
        fs::write(chats.join("sess-badcwd.jsonl"), fixture).unwrap();
        fs::write(chats.join("sess-badcwd.cwd.json"), "{broken").unwrap();
        // Valid sidecar pointing to a folder owned by no registered soul -> reported.
        fs::write(chats.join("sess-homeless.jsonl"), fixture).unwrap();
        fs::write(
            chats.join("sess-homeless.cwd.json"),
            serde_json::json!({"version": 1, "cwd": other_canon.display().to_string()}).to_string(),
        )
        .unwrap();

        let known = vec![soul_canon.clone()];
        let st = sync_qwen_in(&projects, &soul_canon, &known).unwrap();
        assert_eq!(st.mirrored, 1);
        assert_eq!(st.sessions, 1);
        assert_eq!(st.turns, 3);
        assert!(st.failed.is_empty());
        assert_eq!(st.unattributed.len(), 3);
        assert!(st
            .unattributed
            .iter()
            .any(|u| u.contains("sess-orphan") && u.contains("no .cwd.json")));
        assert!(st
            .unattributed
            .iter()
            .any(|u| u.contains("sess-badcwd") && u.contains("unreadable .cwd.json")));
        assert!(st
            .unattributed
            .iter()
            .any(|u| u.contains("sess-homeless") && u.contains("no registered soul")));

        let mirror = soul_canon.join(QWEN_TRANSCRIPTS_SUBDIR);
        assert!(mirror.join("sess-good.jsonl").is_file());
        assert!(mirror.join("sess-good.cwd.json").is_file());
        assert!(mirror.join("sess-good.attribution.json").is_file());
        assert!(
            !mirror.join("sess-good.telemetry.json").exists(),
            "telemetry.json skipped by design"
        );
        assert!(!mirror.join("sess-orphan.jsonl").exists());

        // Second pass with unchanged bytes skips cleanly.
        let st2 = sync_qwen_in(&projects, &soul_canon, &known).unwrap();
        assert_eq!(st2.mirrored, 0);
        assert_eq!(st2.unchanged, 1);
        assert_eq!(st2.skipped, 1);
        assert_eq!(st2.sessions, 0);

        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn source_shrink_never_shrinks_mirror() {
        let base = std::env::temp_dir().join(format!("ravel-qwen-shrink-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let soul = base.join("soul-demo");
        fs::create_dir_all(soul.join(".git")).unwrap();
        let soul_canon = fs::canonicalize(&soul).unwrap();

        let projects = base.join("qwen-projects");
        let chats = projects.join("-synthetic-slug").join("chats");
        fs::create_dir_all(&chats).unwrap();

        let fixture = include_str!("../tests/fixtures/qwen/sample.jsonl");
        let src = chats.join("sess-shrink.jsonl");
        fs::write(&src, fixture).unwrap();
        fs::write(
            chats.join("sess-shrink.cwd.json"),
            serde_json::json!({"version": 1, "cwd": soul_canon.display().to_string()}).to_string(),
        )
        .unwrap();

        let known = vec![soul_canon.clone()];
        let st1 = sync_qwen_in(&projects, &soul_canon, &known).unwrap();
        assert_eq!(st1.mirrored, 1);
        let mirror_file = soul_canon
            .join(QWEN_TRANSCRIPTS_SUBDIR)
            .join("sess-shrink.jsonl");
        let full_len = fs::metadata(&mirror_file).unwrap().len();

        // Truncate source to its first two lines (prefix of mirror).
        let shorter: String = fixture.lines().take(2).collect::<Vec<_>>().join("\n") + "\n";
        fs::write(&src, &shorter).unwrap();
        assert!(fs::metadata(&src).unwrap().len() < full_len);

        let st2 = sync_qwen_in(&projects, &soul_canon, &known).unwrap();
        assert_eq!(st2.mirrored, 0);
        assert_eq!(st2.unchanged, 1);
        assert!(st2.failed.is_empty());
        assert_eq!(
            fs::metadata(&mirror_file).unwrap().len(),
            full_len,
            "mirror must never shrink when source truncates"
        );

        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn diverged_source_moves_old_mirror_aside_and_records_failure() {
        let base = std::env::temp_dir().join(format!("ravel-qwen-diverge-{}", std::process::id()));
        fs::remove_dir_all(&base).ok();
        let soul = base.join("soul-demo");
        fs::create_dir_all(soul.join(".git")).unwrap();
        let soul_canon = fs::canonicalize(&soul).unwrap();

        let projects = base.join("qwen-projects");
        let chats = projects.join("-synthetic-slug").join("chats");
        fs::create_dir_all(&chats).unwrap();

        let fixture = include_str!("../tests/fixtures/qwen/sample.jsonl");
        let src = chats.join("sess-diverge.jsonl");
        fs::write(&src, fixture).unwrap();
        fs::write(
            chats.join("sess-diverge.cwd.json"),
            serde_json::json!({"version": 1, "cwd": soul_canon.display().to_string()}).to_string(),
        )
        .unwrap();

        let known = vec![soul_canon.clone()];
        sync_qwen_in(&projects, &soul_canon, &known).unwrap();

        // Rewrite source with completely different bytes (true divergence).
        let rewritten = r#"{"uuid":"new-001","parentUuid":null,"sessionId":"sess-diverge","timestamp":"2026-01-16T10:00:00Z","type":"user","cwd":"/tmp/example-soul","version":"0.31.1","message":{"role":"user","parts":[{"text":"Rewritten line."}]}}"#;
        fs::write(&src, format!("{rewritten}\n")).unwrap();

        let st2 = sync_qwen_in(&projects, &soul_canon, &known).unwrap();
        assert_eq!(st2.mirrored, 1);
        assert_eq!(st2.failed.len(), 1);
        assert!(st2.failed[0].contains("diverged"));

        let mirror_dir = soul_canon.join(QWEN_TRANSCRIPTS_SUBDIR);
        let aside_files: Vec<_> = fs::read_dir(&mirror_dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("sess-diverge.jsonl.before-")
            })
            .collect();
        assert_eq!(aside_files.len(), 1, "prior mirror must be moved aside");
        assert_eq!(fs::read_to_string(aside_files[0].path()).unwrap(), fixture);

        fs::remove_dir_all(&base).ok();
    }
}
