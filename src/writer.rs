//! Who writes a soul's memory: a harness's own command line, run on the
//! user's subscription (per goodlux: subscription first, and harness
//! independent — ravel must work for a soul that never touches Claude).
//!
//! The memory needs one thing from a model: a structured answer to a prompt.
//! [`Llm`] is that, and nothing else. A harness becomes a writer when its
//! command line can give it under five conditions, the writer contract:
//!
//! 1. **One-shot and non-interactive.** A prompt in, an answer out, then exit.
//! 2. **A structured answer.** A JSON schema, or JSON that can be held to one.
//! 3. **The user's own login.** The subscription the user already has, never
//!    an API key in the environment (an exported key leaks into every child
//!    process and bills per call).
//! 4. **No tools, no project.** No file access, no MCP servers, no hooks, and
//!    no project instructions picked up from the working directory.
//! 5. **Nothing written where ravel reads.** A writer's sessions are a reading
//!    aid, not a life. If the harness saves them, they must land outside every
//!    soul's transcript folder, and be deletable.
//!
//! Optional: a resumable session ([`Llm::context_tokens`], [`Llm::reset`]),
//! so a run reads on the way the soul lived instead of waking for every
//! stretch. Without one, every call wakes: correct, and costlier.
//!
//! Built: Claude Code; Antigravity (`agy`), which meets the contract except
//! that MCP servers in the user's own Antigravity config still load (see
//! [`Antigravity`]); and [`OpenAiCompatible`] for a model server, on this
//! machine or a hosted API (a writer outside the harness contract: no
//! subscription, and a key only from the keychain). Planned, as stubs that
//! refuse by name: Codex, Gemini CLI, Hermes. What each one still needs is said in
//! [`Harness::plan`], so a stub's refusal is a roadmap, not a dead end.

use anyhow::{anyhow, Context, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// One structured-output call. A trait so tests run without a network.
pub trait Llm: Sync + Send {
    fn model(&self) -> &str;
    /// Returns the parsed JSON and the (input, output) token counts.
    fn json(&self, system: &str, user: &str, schema: &Value) -> Result<(Value, u64, u64)>;

    /// For a model that keeps a session across calls: the tokens its
    /// context held at the last call. 0 for one-shot calls.
    fn context_tokens(&self) -> u64 {
        0
    }

    /// Start the next call in a fresh session. A no-op for one-shot calls.
    fn reset(&self) {}
}

/// The harnesses ravel knows of as memory writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Harness {
    ClaudeCode,
    Codex,
    Gemini,
    Antigravity,
    Hermes,
}

impl Harness {
    pub const ALL: [Harness; 5] = [
        Harness::ClaudeCode,
        Harness::Codex,
        Harness::Gemini,
        Harness::Antigravity,
        Harness::Hermes,
    ];

    /// The name the config uses: `memory: { writer: claude-code }`.
    pub fn name(self) -> &'static str {
        match self {
            Harness::ClaudeCode => "claude-code",
            Harness::Codex => "codex",
            Harness::Gemini => "gemini",
            Harness::Antigravity => "antigravity",
            Harness::Hermes => "hermes",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|h| h.name() == s.trim())
            .ok_or_else(|| {
                anyhow!(
                    "unknown memory writer {s:?}; ravel knows {}",
                    Self::ALL.map(|h| h.name()).join(", ")
                )
            })
    }

    /// The model a writer uses when the config names none.
    pub fn default_model(self) -> &'static str {
        match self {
            // Haiku, per goodlux: it relives a soul's memory cleanly.
            Harness::ClaudeCode => "claude-haiku-5-5",
            // The small Gemini model at low effort: the same role as Haiku
            // with thinking off.
            Harness::Antigravity => "gemini-helium-low",
            _ => "",
        }
    }

    pub fn built(self) -> bool {
        matches!(self, Harness::ClaudeCode | Harness::Antigravity)
    }

    /// What this harness still needs before it can write, against the writer
    /// contract above. Unchecked claims say so.
    pub fn plan(self) -> &'static str {
        match self {
            Harness::ClaudeCode => "built: `claude -p` with --json-schema, no tools, no settings, an empty working directory, sessions resumed by id and deleted after",
            Harness::Codex => "not built. Needs: `codex exec` (its non-interactive mode) answering to a JSON schema on the ChatGPT login, with tools and sandbox writes off, and its sessions kept out of the transcripts ravel reads. To check: the exact flags, and how it reports a usage limit.",
            Harness::Gemini => "not built, and not buildable on a personal Google login: Gemini CLI refuses it and points to Antigravity. Use writer = \"antigravity\".",
            Harness::Antigravity => "built: `agy -p` with --json-schema, slash commands off, sandboxed terminal, an empty working directory, on the user's Antigravity login. MCP servers in the user's Antigravity config still load, and each call waits for them to connect.",
            Harness::Hermes => "not built. Needs: Hermes Agent's one-shot command-line mode answering in JSON, on whatever model login the user configured for it, with its tools and memory off so it does not write its own notes. To check: the exact flags.",
        }
    }

    /// A writer for this harness, or a refusal naming what is missing.
    pub fn open(self, model: &str) -> Result<Box<dyn Llm>> {
        match self {
            Harness::ClaudeCode => Ok(Box::new(ClaudeCode::new(model)?.in_session())),
            Harness::Antigravity => Ok(Box::new(Antigravity::new(model)?)),
            other => anyhow::bail!("memory writer {}: {}", other.name(), other.plan()),
        }
    }
}

/// The account is out of its allowance for now: a subscription's five-hour
/// or weekly limit, or a server's quota. Every later call fails the same way
/// until it resets, so the caller stops and waits instead of retrying.
///
/// Each writer raises it itself, from its harness's own failure, so the
/// words of a model's answer can never be read as a limit.
#[derive(Debug)]
pub struct UsageLimit(pub String);

impl std::fmt::Display for UsageLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "usage limit: {}", self.0)
    }
}

impl std::error::Error for UsageLimit {}

/// Whether a writer raised [`UsageLimit`] anywhere in this error's chain.
pub fn is_usage_limit(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<UsageLimit>())
}

/// A harness's own failure text that says it is out of allowance. Read only
/// from what the harness itself printed as its failure, never from a model's
/// answer. Matched loosely, because the wording has changed between versions
/// ("Claude AI usage limit reached|<epoch>", "You've hit your limit · resets
/// 3pm") and no copy of the current one is at hand to test against.
fn is_usage_limit_text(m: &str) -> bool {
    let m = m.to_lowercase();
    m.contains("usage limit")
        || m.contains("hit your limit")
        || m.contains("hit your session limit")
        || m.contains("hit your weekly limit")
        || (m.contains("limit") && m.contains("resets"))
        || m.contains("resource_exhausted")
        || m.contains("quota exceeded")
        || m.contains("exhausted your quota")
}

/// Gemini through Antigravity's print mode (`agy -p`), on the user's
/// Antigravity login: no API key, nothing billed per call.
///
/// Antigravity has no flag for a system prompt, so the system text opens the
/// prompt. Each call runs in an empty directory with slash commands and
/// skills off and the terminal sandboxed, and answers to the schema. One-shot:
/// every call is its own conversation. Antigravity keeps those under its own
/// app-data folder, outside every soul's transcript folder; ravel never reads
/// them as a soul's, because their workspace is the empty directory.
///
/// Not off: MCP servers in the user's Antigravity config. Print mode loads
/// them and waits for each to connect, so one unreachable server adds its
/// connect timeout to every call.
pub struct Antigravity {
    model: String,
    dir: PathBuf,
}

impl Antigravity {
    pub fn new(model: &str) -> Result<Self> {
        let dir = private_dir("ravel-antigravity")?;
        Ok(Antigravity {
            model: model.to_string(),
            dir,
        })
    }
}

/// Delete one writer call's conversation from the user's Antigravity history.
/// agy saves every `-p` call as a conversation, with no flag to skip it; left
/// there, each would keep the soul's turns outside the soul. A failed delete
/// is said on stderr and does not fail the call.
fn forget_agy_conversation(id: &str) {
    // `clean` with no id matches by age and size instead, so only ever pass
    // one well-formed id.
    if cfg!(test) || !is_conversation_id(id) {
        return;
    }
    let ok = std::process::Command::new("agy")
        .args(["conversations", "clean", "-y", id])
        .stdin(std::process::Stdio::null())
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("ravel: could not delete Antigravity conversation {id} after a writer call");
    }
    match crate::sync::agy_store_root() {
        Ok(root) => {
            if let Err(e) = forget_agy_folder(&root, id) {
                eprintln!("ravel: could not delete Antigravity's folder for writer call {id}: {e}");
            }
        }
        Err(e) => eprintln!("ravel: no Antigravity store to tidy after a writer call: {e}"),
    }
}

/// Remove the working folder Antigravity keeps for one conversation. `clean`
/// drops a conversation from the history and can leave this folder, with the
/// call's whole prompt in it, behind. Nothing to do when it is already gone.
fn forget_agy_folder(root: &Path, id: &str) -> std::io::Result<()> {
    if !is_conversation_id(id) {
        return Ok(());
    }
    match std::fs::remove_dir_all(root.join("brain").join(id)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// A conversation id as agy prints it: a UUID's letters, digits and dashes.
fn is_conversation_id(id: &str) -> bool {
    (8..=64).contains(&id.len())
        && id.starts_with(|c: char| c.is_ascii_alphanumeric())
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

/// The answer and the tokens in an `agy -p --output-format json` result.
fn agy_answer(stdout: &str) -> Result<(Value, u64, u64)> {
    let r: Value = serde_json::from_str(stdout.trim()).with_context(|| {
        format!(
            "agy -p printed no JSON: {}",
            stdout.chars().take(300).collect::<String>()
        )
    })?;
    if let Some(id) = r["conversation_id"].as_str() {
        forget_agy_conversation(id);
    }
    if r["status"] != "SUCCESS" {
        let why = format!(
            "agy -p failed ({}): {}",
            r["status"].as_str().unwrap_or("no status"),
            r["response"]
                .as_str()
                .or(r["error"].as_str())
                .unwrap_or(&r.to_string())
                .chars()
                .take(500)
                .collect::<String>()
        );
        if is_usage_limit_text(&why) {
            return Err(UsageLimit(why).into());
        }
        anyhow::bail!(why);
    }
    let so = match r.get("structured_output") {
        Some(v) if !v.is_null() => v.clone(),
        _ => anyhow::bail!(
            "agy -p returned no structured output; it said: {:?}",
            r["response"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(300)
                .collect::<String>()
        ),
    };
    let u = &r["usage"];
    let input = u["input_tokens"].as_u64().unwrap_or(0);
    // total_tokens is input + output on real replies, so output_tokens
    // already holds the thinking; adding thinking_tokens would count it twice.
    let output = u["output_tokens"].as_u64().unwrap_or(0);
    Ok((so, input, output))
}

impl Llm for Antigravity {
    fn model(&self) -> &str {
        &self.model
    }

    fn json(&self, system: &str, user: &str, schema: &Value) -> Result<(Value, u64, u64)> {
        use std::process::{Command, Stdio};
        // The prompt rides on the flag itself: `-p <text>` would take the
        // next flag as the prompt.
        let out = Command::new("agy")
            .current_dir(&self.dir)
            .env_remove("GEMINI_API_KEY")
            .env_remove("GOOGLE_API_KEY")
            .args([
                "--model",
                &self.model,
                "--disable-slash-commands",
                "--sandbox",
            ])
            .args([
                "--output-format",
                "json",
                "--json-schema",
                &schema.to_string(),
            ])
            .arg(format!("-p={system}\n\n{user}"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .context("run agy (Antigravity) — is it installed and logged in?")?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        agy_answer(&stdout).with_context(|| {
            format!(
                "agy exit {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
                    .lines()
                    .filter(|l| !l.contains("setpgid"))
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(500)
                    .collect::<String>()
            )
        })
    }
}

/// Claude through Claude Code's print mode, on the user's subscription: no
/// API key, nothing billed per call (per goodlux: the memory index must
/// run on a subscription).
///
/// Each call is one `claude -p` with no tools, no MCP servers, no settings
/// (so no hooks), no skills and no thinking. `ANTHROPIC_API_KEY` is removed
/// from the child's environment so it can never fall through to API billing,
/// and it runs in an empty directory so no project's CLAUDE.md is picked up.
pub struct ClaudeCode {
    model: String,
    dir: PathBuf,
    /// Session mode: every call continues one Claude Code session, the way
    /// the soul lived it, until [`Llm::reset`]. `None`: one-shot calls.
    session: Option<std::sync::Mutex<Sess>>,
}

#[derive(Default)]
struct Sess {
    id: Option<String>,
    context: u64,
}

impl ClaudeCode {
    pub fn new(model: &str) -> Result<Self> {
        let dir = private_dir("ravel-claude-code")?;
        Ok(ClaudeCode {
            model: model.to_string(),
            dir,
            session: None,
        })
    }

    /// A writer that keeps one session across calls.
    pub fn in_session(mut self) -> Self {
        self.session = Some(std::sync::Mutex::new(Sess::default()));
        self
    }
}

/// An empty working directory for a writer, under the user's own cache and
/// readable by the user alone. A harness reads instruction files
/// (`CLAUDE.md`, `GEMINI.md`, `AGENTS.md`) from its working directory into
/// the prompt, so the directory must be one no other user can create first or
/// write into, which a fixed name under a shared `/tmp` is not.
fn private_dir(name: &str) -> Result<PathBuf> {
    let home = std::env::var_os("HOME").ok_or_else(|| anyhow!("HOME is not set"))?;
    let dir = PathBuf::from(home).join(".cache/ravel").join(name);
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("make {} private", dir.display()))?;
    }
    Ok(dir)
}

/// A fresh v4-shaped UUID, from the clock and a counter (no uuid crate).
fn new_uuid() -> String {
    use sha2::{Digest, Sha256};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let h = format!(
        "{:x}",
        Sha256::digest(format!("{t}-{n}-{}", std::process::id()))
    );
    format!(
        "{}-{}-4{}-a{}-{}",
        &h[0..8],
        &h[8..12],
        &h[13..16],
        &h[17..20],
        &h[20..32]
    )
}

impl Llm for ClaudeCode {
    fn model(&self) -> &str {
        &self.model
    }

    fn json(&self, system: &str, user: &str, schema: &Value) -> Result<(Value, u64, u64)> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        // Session mode: the first call opens a session, later ones resume it.
        let session_arg = self.session.as_ref().map(|m| {
            let mut s = m.lock().unwrap();
            match &s.id {
                Some(id) => ("--resume", id.clone()),
                None => {
                    let id = new_uuid();
                    s.id = Some(id.clone());
                    ("--session-id", id)
                }
            }
        });
        // Thinking off: about a minute and thousands of tokens per call for
        // no better notes, as measured.
        let mut child = Command::new("claude")
            .env("MAX_THINKING_TOKENS", "0")
            .current_dir(&self.dir)
            .env_remove("ANTHROPIC_API_KEY")
            .args(["-p", "--model", &self.model, "--system-prompt", system])
            .args([
                "--tools",
                "",
                "--strict-mcp-config",
                "--setting-sources",
                "",
            ])
            .arg("--disable-slash-commands")
            .args(match &session_arg {
                Some((flag, id)) => vec![flag.to_string(), id.clone()],
                None => vec!["--no-session-persistence".to_string()],
            })
            .args([
                "--output-format",
                "json",
                "--json-schema",
                &schema.to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("run claude (Claude Code) — is it installed and logged in?")?;
        child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("no stdin for claude"))?
            .write_all(user.as_bytes())?;
        let out = child.wait_with_output()?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if serde_json::from_str::<Value>(&stdout).is_err() && is_usage_limit_text(&stderr) {
            return Err(UsageLimit(format!(
                "claude -p: {}",
                stderr.chars().take(500).collect::<String>()
            ))
            .into());
        }
        let v: Value = serde_json::from_str(&stdout).with_context(|| {
            format!(
                "claude -p printed no JSON (exit {}): {}{}",
                out.status,
                stdout.chars().take(300).collect::<String>(),
                String::from_utf8_lossy(&out.stderr)
                    .chars()
                    .take(500)
                    .collect::<String>()
            )
        })?;
        let r = match &v {
            Value::Array(a) => a.last().cloned().unwrap_or_default(),
            other => other.clone(),
        };
        if r["is_error"].as_bool().unwrap_or(true) {
            let why = format!(
                "claude -p failed: {}",
                r["result"]
                    .as_str()
                    .unwrap_or(&r.to_string())
                    .chars()
                    .take(500)
                    .collect::<String>()
            );
            if is_usage_limit_text(&why) {
                return Err(UsageLimit(why).into());
            }
            anyhow::bail!(why);
        }
        // The session's opening record says which credential it used.
        let key_source = match &v {
            Value::Array(a) => a
                .iter()
                .find(|m| m["subtype"] == "init")
                .and_then(|m| m["apiKeySource"].as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        if key_source != "none" {
            anyhow::bail!("claude -p used an API key, not the subscription; stopping");
        }
        let so = r.get("structured_output").cloned().ok_or_else(|| {
            // Say what came back instead, so a stopped run can be read.
            let said: String = r["result"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(300)
                .collect();
            anyhow!("claude -p returned no structured output; it said: {said:?}")
        })?;
        let u = &r["usage"];
        let input = u["input_tokens"].as_u64().unwrap_or(0)
            + u["cache_read_input_tokens"].as_u64().unwrap_or(0)
            + u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
        let output = u["output_tokens"].as_u64().unwrap_or(0);
        if let Some(m) = &self.session {
            m.lock().unwrap().context = input + output;
        }
        Ok((so, input, output))
    }

    fn context_tokens(&self) -> u64 {
        self.session
            .as_ref()
            .map_or(0, |m| m.lock().unwrap().context)
    }

    /// Close the session: the next call opens a new one. The closed
    /// session's file is deleted — it is a reading aid, not a transcript of
    /// anyone's life, and must never be mirrored back in.
    fn reset(&self) {
        let Some(m) = &self.session else { return };
        let mut s = m.lock().unwrap();
        if let Some(id) = s.id.take() {
            if let Some(home) = std::env::var_os("HOME") {
                let projects = PathBuf::from(home).join(".claude/projects");
                for e in std::fs::read_dir(&projects).into_iter().flatten().flatten() {
                    let f = e.path().join(format!("{id}.jsonl"));
                    if f.is_file()
                        && e.file_name()
                            .to_string_lossy()
                            .contains("ravel-claude-code")
                    {
                        let _ = std::fs::remove_file(f);
                    }
                }
            }
        }
        s.context = 0;
    }
}

/// Claude through the Anthropic API, billed per call against the account's
/// API credits. **Not a memory writer**: the writer contract above forbids an
/// API key, and the daemon never opens one. It exists for one job, run by
/// hand: `raveld reword-api`, moving an old memory to the current merge
/// wording all at once instead of a few merges a pass (per goodlux: a
/// rewording backlog goes on API credits, the ongoing writing stays on the
/// subscription).
///
/// The key is read from the macOS keychain (`security`, account `ravel`,
/// service [`AnthropicApi::KEYCHAIN_SERVICE`]) when the writer opens, held in
/// memory only, and never put in the environment, so no child can inherit it.
/// One-shot: no session, so every call carries only its own prompt.
pub struct AnthropicApi {
    model: String,
    key: String,
    http: reqwest::blocking::Client,
}

impl AnthropicApi {
    pub const KEYCHAIN_SERVICE: &'static str = "ravel-anthropic-api-key";

    pub fn from_keychain(model: &str) -> Result<Self> {
        let key = keychain_secret(Self::KEYCHAIN_SERVICE)?;
        Ok(AnthropicApi {
            model: model.to_string(),
            key,
            http: reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .build()?,
        })
    }
}

impl Llm for AnthropicApi {
    fn model(&self) -> &str {
        &self.model
    }

    fn json(&self, system: &str, user: &str, schema: &Value) -> Result<(Value, u64, u64)> {
        let body = serde_json::json!({
            "model": self.model,
            "max_tokens": 4096,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            // Thinking on (adaptive, Haiku 5.5's default). Off at effort
            // low, one-shot and unable to think, Haiku sends the same line
            // back to every "too long" ask.
            "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
        });
        let res = self
            .http
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", &self.key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .context("calling the Anthropic API")?;
        let status = res.status();
        let v: Value = res.json().context("reading the Anthropic API's answer")?;
        anyhow::ensure!(
            status.is_success(),
            "Anthropic API {status}: {}",
            v["error"]["message"]
        );
        if v["stop_reason"] == "refusal" {
            anyhow::bail!(
                "the model can't help with this (API refusal: {})",
                v["stop_details"]
            );
        }
        let text = v["content"]
            .as_array()
            .and_then(|c| c.iter().find(|b| b["type"] == "text"))
            .and_then(|b| b["text"].as_str())
            .ok_or_else(|| {
                anyhow!(
                    "Anthropic API answer has no text: stop_reason {}",
                    v["stop_reason"]
                )
            })?;
        let u = &v["usage"];
        let input = u["input_tokens"].as_u64().unwrap_or(0)
            + u["cache_read_input_tokens"].as_u64().unwrap_or(0)
            + u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
        let parsed: Value = serde_json::from_str(text).context("the API's answer is not JSON")?;
        Ok((parsed, input, u["output_tokens"].as_u64().unwrap_or(0)))
    }
}

/// What writes the memory: a harness's own command line, or a model server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Writer {
    Harness(Harness),
    /// Any server that speaks the OpenAI chat-completions API and holds an
    /// answer to a JSON schema: llama-server, `mlx_lm.server` or Ollama on
    /// this machine, or a hosted API such as Gemini's. `keychain` names the
    /// keychain entry holding its key, for a server that wants one.
    OpenAiCompatible {
        url: String,
        keychain: Option<String>,
    },
}

impl Writer {
    /// The config's name for [`Writer::OpenAiCompatible`].
    pub const OPENAI_COMPATIBLE: &'static str = "openai-compatible";

    pub fn name(&self) -> &'static str {
        match self {
            Writer::Harness(h) => h.name(),
            Writer::OpenAiCompatible { .. } => Self::OPENAI_COMPATIBLE,
        }
    }

    /// Whose account pays, said the way `ravel` and /health say it.
    pub fn account(&self) -> String {
        match self {
            Writer::Harness(_) => "on the subscription".into(),
            Writer::OpenAiCompatible { url, keychain } => {
                if is_loopback_url(url) {
                    "on this machine".into()
                } else if keychain.is_some() {
                    format!("on API credits at {}", host_of(url))
                } else {
                    format!("at {}", host_of(url))
                }
            }
        }
    }

    /// How raveld reaches the model: the command it runs, or the server's
    /// host.
    pub fn via(&self) -> String {
        match self {
            Writer::Harness(Harness::ClaudeCode) => "claude -p".into(),
            Writer::Harness(Harness::Antigravity) => "agy -p".into(),
            Writer::Harness(h) => h.name().into(),
            Writer::OpenAiCompatible { url, .. } => host_of(url),
        }
    }

    /// A writer ready to call, or the reason it cannot be.
    pub fn open(&self, model: &str) -> Result<Box<dyn Llm>> {
        match self {
            Writer::Harness(h) => h.open(model),
            Writer::OpenAiCompatible { url, keychain } => Ok(Box::new(OpenAiCompatible::new(
                url,
                model,
                keychain.as_deref(),
            )?)),
        }
    }
}

fn host_of(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| url.to_string())
}

/// Whether a URL points at this machine: `localhost` or a loopback address.
pub fn is_loopback_url(url: &str) -> bool {
    let Ok(u) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(h) = u.host_str() else {
        return false;
    };
    let h = h.trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost")
        || h.parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Checks a model server's address before anything is sent to it: https, or
/// plain http only to this machine. A soul's turns and any key never cross a
/// network in the clear.
pub fn check_server_url(url: &str) -> Result<()> {
    let u = reqwest::Url::parse(url).with_context(|| format!("{url:?} is not a URL"))?;
    anyhow::ensure!(
        u.scheme() == "https" || (u.scheme() == "http" && is_loopback_url(url)),
        "{url:?}: a model server is reached over https, or over http only on this machine"
    );
    Ok(())
}

/// A secret from the macOS keychain (account `ravel`), held in memory only and
/// never put in the environment, so no child can inherit it.
fn keychain_secret(service: &str) -> Result<String> {
    let out = std::process::Command::new("security")
        .args(["find-generic-password", "-a", "ravel", "-s", service, "-w"])
        .output()
        .context("running `security` to read a key (the keychain is macOS only)")?;
    anyhow::ensure!(
        out.status.success(),
        "no key in the keychain under account `ravel`, service `{service}`"
    );
    let key: String = String::from_utf8(out.stdout)?.split_whitespace().collect();
    anyhow::ensure!(!key.is_empty(), "the keychain entry `{service}` is empty");
    Ok(key)
}

/// A memory writer on any OpenAI-compatible chat server. One-shot: every call
/// carries its own prompt, with no session kept between calls.
///
/// A model that thinks out loud may put a `<think>` block or a code fence
/// around its JSON; both are taken off before the answer is read. An answer
/// that is still not JSON, or that the server cut off at its length limit,
/// is an error, never an empty memory. The schema is sent as a hint, not
/// strict, since many servers do not support strict; the caller checks the
/// fields it reads. A 429 that says a quota is spent, or asks to wait more
/// than [`QUOTA_WAIT`], is a [`UsageLimit`]; any other 429 and every 5xx is a
/// passing failure the caller retries; any other 4xx is refused.
pub struct OpenAiCompatible {
    url: String,
    model: String,
    key: Option<String>,
    http: reqwest::blocking::Client,
}

impl OpenAiCompatible {
    pub fn new(url: &str, model: &str, keychain: Option<&str>) -> Result<Self> {
        check_server_url(url)?;
        anyhow::ensure!(
            !model.trim().is_empty(),
            "an openai-compatible writer needs a model"
        );
        let key = keychain.map(keychain_secret).transpose()?;
        Ok(OpenAiCompatible {
            url: format!("{}/chat/completions", url.trim_end_matches('/')),
            model: model.to_string(),
            key,
            // A local model reading a long stretch of turns can take minutes.
            // A redirect is never followed, so the turns and the key go only
            // to the address configured.
            http: reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(900))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
        })
    }
}

/// A 429 asking to wait longer than this is a spent quota, not a rate limit.
pub const QUOTA_WAIT: u64 = 300;

/// Whether a 429 means a spent quota (wait for the reset) rather than a
/// passing rate limit (retry soon): the server says so, or asks for a long wait.
fn quota_spent(body: &str, retry_after: Option<u64>) -> bool {
    let b = body.to_lowercase();
    retry_after.is_some_and(|s| s > QUOTA_WAIT)
        || b.contains("insufficient_quota")
        || b.contains("quota")
        || b.contains("resource_exhausted")
}

/// The JSON inside a model's answer: any `<think>` block and code fence taken off.
fn answer_json(text: &str) -> Result<Value> {
    let mut t = text.trim();
    if let Some(end) = t.find("</think>") {
        if t.starts_with("<think>") {
            t = t[end + "</think>".len()..].trim();
        }
    }
    if let Some(rest) = t.strip_prefix("```") {
        let rest = rest.strip_prefix("json").unwrap_or(rest);
        t = rest.trim().strip_suffix("```").unwrap_or(rest).trim();
    }
    serde_json::from_str(t).with_context(|| {
        let head: String = t.chars().take(200).collect();
        format!("the model's answer is not JSON: {head:?}")
    })
}

impl Llm for OpenAiCompatible {
    fn model(&self) -> &str {
        &self.model
    }

    fn json(&self, system: &str, user: &str, schema: &Value) -> Result<(Value, u64, u64)> {
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": 8192,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            },
        });
        let mut req = self.http.post(&self.url).json(&body);
        if let Some(k) = &self.key {
            req = req.bearer_auth(k);
        }
        let res = req
            .send()
            .with_context(|| format!("calling the model server at {}", self.url))?;
        let status = res.status();
        let retry_after = res
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok());
        let text = res.text().context("reading the model server's answer")?;
        if !status.is_success() {
            let head: String = text.chars().take(300).collect();
            let why = match retry_after {
                Some(s) => format!("model server {status}, retry after {s}s: {head}"),
                None => format!("model server {status}: {head}"),
            };
            if status.as_u16() == 429 && quota_spent(&text, retry_after) {
                return Err(UsageLimit(why).into());
            }
            anyhow::bail!(why);
        }
        let v: Value =
            serde_json::from_str(&text).context("the model server's answer is not JSON")?;
        let choice = &v["choices"][0];
        anyhow::ensure!(
            choice["finish_reason"] != "length",
            "the model's answer was cut off at the server's length limit; raise the \
             server's limit or use a model that does not think out loud"
        );
        let content = choice["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow!("the model server's answer has no text: {}", choice))?;
        let parsed = answer_json(content)?;
        let u = &v["usage"];
        Ok((
            parsed,
            u["prompt_tokens"].as_u64().unwrap_or(0),
            u["completion_tokens"].as_u64().unwrap_or(0),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn via_names_the_command_or_the_server_host() {
        assert_eq!(Writer::Harness(Harness::ClaudeCode).via(), "claude -p");
        assert_eq!(Writer::Harness(Harness::Antigravity).via(), "agy -p");
        let w = Writer::OpenAiCompatible {
            url: "http://127.0.0.1:8080/v1".into(),
            keychain: None,
        };
        assert_eq!(w.via(), "127.0.0.1");
    }

    #[test]
    fn every_harness_parses_by_name_and_a_stub_refuses_with_its_plan() {
        for h in Harness::ALL {
            assert_eq!(Harness::parse(h.name()).unwrap(), h);
            assert!(!h.plan().is_empty());
            if !h.built() {
                let e = h.open("m").err().expect("a stub must refuse");
                assert!(format!("{e}").contains("not built"), "{e}");
            }
        }
        assert!(Harness::parse("vim").is_err());
    }

    #[test]
    fn an_agy_result_gives_its_structured_answer_and_tokens() {
        let ok = r#"{"conversation_id":"c","status":"SUCCESS","response":"- a\n{\"n\":\"a\"}","structured_output":{"n":"a"},"usage":{"input_tokens":100,"output_tokens":7,"thinking_tokens":3,"cache_read_tokens":40,"total_tokens":107}}"#;
        let (v, i, o) = agy_answer(ok).unwrap();
        assert_eq!(v["n"], "a");
        assert_eq!((i, o), (100, 7), "thinking is already inside output_tokens");
        let none = r#"{"status":"SUCCESS","response":"I could not do that.","usage":{}}"#;
        let e = agy_answer(none).unwrap_err();
        assert!(format!("{e}").contains("I could not do that."), "{e}");
        let failed = r#"{"status":"ERROR","response":"RESOURCE_EXHAUSTED: quota"}"#;
        let e = agy_answer(failed).unwrap_err();
        assert!(is_usage_limit(&e), "{e}");
        assert!(agy_answer("not json").is_err());
        assert!(is_conversation_id("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"));
        for bad in [
            "",
            "-y",
            "c",
            "a b",
            "../x",
            "--older-than",
            "--keep-recent",
        ] {
            assert!(!is_conversation_id(bad), "{bad}");
        }
    }

    #[test]
    fn a_writer_calls_folder_is_removed_and_no_other() {
        let root = std::env::temp_dir().join(format!("ravel-writer-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let brain = root.join("brain");
        let mine = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
        let other = "11111111-2222-3333-4444-555555555555";
        for id in [mine, other] {
            let logs = brain.join(id).join(".system_generated/logs");
            std::fs::create_dir_all(&logs).unwrap();
            std::fs::write(logs.join("transcript.jsonl"), "{}\n").unwrap();
        }
        forget_agy_folder(&root, mine).unwrap();
        assert!(!brain.join(mine).exists());
        assert!(brain.join(other).is_dir());
        // Already gone, and an id that is not one: both leave everything alone.
        forget_agy_folder(&root, mine).unwrap();
        forget_agy_folder(&root, "..").unwrap();
        forget_agy_folder(&root, "").unwrap();
        assert!(brain.join(other).is_dir());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_usage_limit_is_told_from_other_failures() {
        for m in [
            "claude -p failed: Claude AI usage limit reached|1762390800",
            "claude -p failed: You've hit your limit · resets 3pm (America/Los_Angeles)",
            "claude -p failed: 5-hour limit reached ∙ resets 11pm",
        ] {
            assert!(is_usage_limit_text(m), "{m}");
        }
        for m in [
            "claude -p returned no structured output; it said: \"done\"",
            "claude -p failed: API Error: Haiku 5.5 can't help with this.",
        ] {
            assert!(!is_usage_limit_text(m), "{m}");
        }
        // Words alone never make a limit: only a writer raising UsageLimit does.
        assert!(!is_usage_limit(&anyhow!(
            "You've hit your limit · resets 3pm"
        )));
        assert!(is_usage_limit(
            &anyhow::Error::from(UsageLimit("x".into())).context("merge #3")
        ));
    }

    /// One canned HTTP answer on a local port; returns the base URL and the
    /// request body the server was sent.
    fn one_answer(status: &str, body: &str) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        let (status, body) = (status.to_string(), body.to_string());
        let h = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let mut got = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = c.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
                let t = String::from_utf8_lossy(&got).to_string();
                if let Some(i) = t.find("\r\n\r\n") {
                    let len = t[..i]
                        .lines()
                        .find_map(|l| {
                            l.to_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if got.len() >= i + 4 + len {
                        break;
                    }
                }
            }
            write!(c, "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).unwrap();
            String::from_utf8_lossy(&got).to_string()
        });
        (url, h)
    }

    #[test]
    fn an_openai_compatible_answer_is_read_through_think_and_fences() {
        let answer = serde_json::json!({
            "choices": [{"finish_reason": "stop", "message": {"content": "<think>weighing it</think>\n```json\n{\"notes\": [\"a\"]}\n```"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 7},
        })
        .to_string();
        let (url, h) = one_answer("200 OK", &answer);
        let w = Writer::OpenAiCompatible {
            url,
            keychain: None,
        };
        assert_eq!(w.account(), "on this machine");
        let llm = w.open("local-model").unwrap();
        let schema = serde_json::json!({"type": "object"});
        let (v, i, o) = llm.json("sys", "user", &schema).unwrap();
        assert_eq!(v, serde_json::json!({"notes": ["a"]}));
        assert_eq!((i, o), (120, 7));
        let sent = h.join().unwrap();
        assert!(
            sent.contains("\"json_schema\"") && sent.contains("local-model"),
            "{sent}"
        );
        assert!(
            !sent.to_lowercase().contains("authorization"),
            "no key without a keychain entry"
        );
    }

    #[test]
    fn a_spent_quota_is_a_usage_limit_and_everything_else_is_an_error() {
        let (url, h) = one_answer("429 Too Many Requests", "{\"error\": \"quota\"}");
        let llm = OpenAiCompatible::new(&url, "m", None).unwrap();
        let e = llm.json("s", "u", &serde_json::json!({})).unwrap_err();
        assert!(is_usage_limit(&e), "{e:#}");
        h.join().unwrap();
        for (status, body) in [
            ("429 Too Many Requests", "{\"error\": \"slow down\"}"),
            ("503 Service Unavailable", "{\"error\": \"loading model\"}"),
        ] {
            let (url, h) = one_answer(status, body);
            let llm = OpenAiCompatible::new(&url, "m", None).unwrap();
            let e = llm.json("s", "u", &serde_json::json!({})).unwrap_err();
            assert!(!is_usage_limit(&e), "a passing failure, retried: {e:#}");
            h.join().unwrap();
        }
        assert!(quota_spent("", Some(QUOTA_WAIT + 1)));
        assert!(!quota_spent("", Some(30)));
        for content in [
            "{\"notes\": [",
            "no json here",
            "You've hit your limit · resets 3pm",
        ] {
            let finish = if content.starts_with('{') {
                "length"
            } else {
                "stop"
            };
            let answer = serde_json::json!({"choices": [{"finish_reason": finish, "message": {"content": content}}]}).to_string();
            let (url, h) = one_answer("200 OK", &answer);
            let llm = OpenAiCompatible::new(&url, "m", None).unwrap();
            let e = llm.json("s", "u", &serde_json::json!({})).unwrap_err();
            assert!(!is_usage_limit(&e), "{e:#}");
            h.join().unwrap();
        }
    }

    #[test]
    fn turns_and_keys_go_only_over_https_or_to_this_machine() {
        assert!(is_loopback_url("http://localhost:8080/v1"));
        assert!(is_loopback_url("http://127.0.0.2:8080/v1"));
        assert!(is_loopback_url("http://[::1]:8080/v1"));
        assert!(!is_loopback_url("http://192.168.1.4:8080/v1"));
        assert!(check_server_url("http://192.168.1.4:8080/v1").is_err());
        assert!(check_server_url("https://example.com/v1").is_ok());
        assert!(check_server_url("http://127.0.0.1:8080/v1").is_ok());
        assert!(check_server_url("ftp://example.com/v1").is_err());
    }
}
