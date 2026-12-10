//! AI Agent pane & runtime:
//! - Cloud LLM API (OpenRouter, AgentRouter, OpenAI, Anthropic, Gemini, DeepSeek, Groq, Custom)
//!   with automatic model routing (user only enters API Key).
//! - Terminal CLI Agents (`agy`, `claude`, `codex`, custom CLI) with model selection and
//!   per-user account model access verification.
//! - Local LLM via Ollama (`http://localhost:11434`) with automatic detection of installed models.
//!
//! Each mode maintains its own independent connection status and background worker so switching
//! tabs NEVER disconnects or stops an active connection in another tab!
//!
//! Fork-local feature: the pane and its heuristics predate the workspace's strict Clippy policy
//! (0.13), and the upstream sync keeps them intact rather than reshaping ~6k lines of working AI
//! logic. Split the long functions and argument lists when the pane is reworked.
#![allow(clippy::cognitive_complexity, clippy::too_many_arguments)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use egui::{RichText, Stroke, Ui, vec2};
use gridcraft_engine::core::{CellRef, RangeRef, col_to_letters, split_sheet};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::SheetApp;
use crate::control::{self, ControlRequest, Outcome};
use crate::icons::Icon;
use crate::theme::{self, Tokens};

/// Tab selector in the AI Agent pane. Switching tabs only changes the view — active connections
/// in other tabs stay connected!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentMode {
    Api,
    Terminal,
    Ollama,
}

impl AgentMode {
    pub fn short_label(self) -> &'static str {
        match self {
            AgentMode::Api => "LLM API",
            AgentMode::Terminal => "Terminal Agent",
            AgentMode::Ollama => "Ollama (Local)",
        }
    }
}

/// Supported Cloud API providers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApiProvider {
    OpenRouter,
    AgentRouter,
    OpenAI,
    Anthropic,
    Gemini,
    DeepSeek,
    Groq,
    Custom,
}

impl ApiProvider {
    pub const ALL: &'static [ApiProvider] = &[
        ApiProvider::OpenRouter,
        ApiProvider::AgentRouter,
        ApiProvider::OpenAI,
        ApiProvider::Anthropic,
        ApiProvider::Gemini,
        ApiProvider::DeepSeek,
        ApiProvider::Groq,
        ApiProvider::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ApiProvider::OpenRouter => "OpenRouter",
            ApiProvider::AgentRouter => "AgentRouter",
            ApiProvider::OpenAI => "OpenAI",
            ApiProvider::Anthropic => "Anthropic (Claude)",
            ApiProvider::Gemini => "Google Gemini",
            ApiProvider::DeepSeek => "DeepSeek",
            ApiProvider::Groq => "Groq",
            ApiProvider::Custom => "Custom (OpenAI-Compatible)",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            ApiProvider::OpenRouter => "https://openrouter.ai/api/v1",
            ApiProvider::AgentRouter => "https://agentrouter.org/v1",
            ApiProvider::OpenAI => "https://api.openai.com/v1",
            ApiProvider::Anthropic => "https://api.anthropic.com/v1",
            ApiProvider::Gemini => "https://generativelanguage.googleapis.com/v1beta/openai",
            ApiProvider::DeepSeek => "https://api.deepseek.com/v1",
            ApiProvider::Groq => "https://api.groq.com/openai/v1",
            ApiProvider::Custom => "https://openrouter.ai/api/v1",
        }
    }

    /// Prioritized candidate models for automatic selection when user connects with an API Key (2026 generation).
    pub fn candidate_models(self) -> &'static [&'static str] {
        match self {
            ApiProvider::OpenRouter => &[
                "openrouter/auto",
                "google/gemini-3.8-flash",
                "google/gemini-3.1-pro",
                "anthropic/claude-sonnet-5-5",
                "anthropic/claude-opus-4-8",
                "openai/gpt-5.5",
                "openai/gpt-5.4-mini",
                "deepseek/deepseek-flash",
                "openai/gpt-oss-120b:free",
            ],
            ApiProvider::AgentRouter => {
                &["claude-sonnet-5-5", "claude-sonnet-5", "claude-opus-4-8", "gpt-5.5", "gpt-5.4-mini", "gemini-3.8-flash", "deepseek-flash", "auto"]
            }
            ApiProvider::OpenAI => &["gpt-5.5", "gpt-5.4-mini", "gpt-6-sol", "gpt-6-luna", "gpt-6-astra"],
            ApiProvider::Anthropic => &[
                "claude-sonnet-5-5",
                "claude-sonnet-5",
                "claude-opus-4-8",
                "claude-opus-5-5",
                "claude-fable-5-1",
                "claude-fable-5",
                "claude-haiku-5-5",
                "claude-sonnet-4-6",
            ],
            ApiProvider::Gemini => &["gemini-3.8-flash", "gemini-4-argon", "gemini-3.1-pro", "gemini-3.5-flash", "gemini-3.1-flash-lite"],
            ApiProvider::DeepSeek => &["deepseek-chat", "deepseek-reasoner", "deepseek-flash", "deepseek-v4-pro"],
            ApiProvider::Groq => &["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            ApiProvider::Custom => &["gpt-5.5", "auto"],
        }
    }

    /// Parse a provider name/id as used by agents, the control channel and tests: `"deepseek"`,
    /// `"DeepSeek"`, `"openai"`, `"claude"`, `"custom"`…
    pub fn from_str_name(name: &str) -> Option<ApiProvider> {
        let wanted = name.trim().to_ascii_lowercase();
        if wanted.is_empty() {
            return None;
        }
        ApiProvider::ALL.iter().copied().find(|p| {
            let variant = format!("{p:?}").to_ascii_lowercase();
            variant == wanted
                || p.label().to_ascii_lowercase() == wanted
                || variant.contains(&wanted)
                || p.label().to_ascii_lowercase().contains(&wanted)
        })
    }
}

/// Models that can answer chat turns: drop embedding, speech and moderation endpoints and
/// duplicates, keeping the provider's order.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn filter_chat_models(ids: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for id in ids {
        let id = id.trim().to_string();
        if id.is_empty() {
            continue;
        }
        let lower = id.to_ascii_lowercase();
        if lower.contains("embed") || lower.contains("whisper") || lower.contains("tts") || lower.contains("moderation") {
            continue;
        }
        if !out.iter().any(|existing| existing == &id) {
            out.push(id);
        }
    }
    out
}

/// Merge the provider's reported models with the built-in candidates: the provider's order wins,
/// candidates fill the gaps, duplicates are dropped.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn merge_api_models(listed: Vec<String>, candidates: &[&str]) -> Vec<String> {
    let mut all = filter_chat_models(listed);
    for candidate in candidates {
        let candidate = (*candidate).to_string();
        if !all.iter().any(|existing| existing == &candidate) {
            all.push(candidate);
        }
    }
    all
}

/// Order to use models in: the user's pick first, then the models the provider reports for this
/// key (authoritative), then the built-in candidates. De-duplicated, empty entries dropped.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn build_api_candidate_order(preferred: Option<&str>, discovered: &[String], candidates: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(pick) = preferred.map(str::trim).filter(|pick| !pick.is_empty()) {
        out.push(pick.to_string());
    }
    for model in discovered {
        let model = model.trim();
        if !model.is_empty() && !out.iter().any(|existing| existing == model) {
            out.push(model.to_string());
        }
    }
    for candidate in candidates {
        if !out.iter().any(|existing| existing == *candidate) {
            out.push((*candidate).to_string());
        }
    }
    out
}

/// Supported Terminal CLI Agents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CliAgent {
    Agy,
    Claude,
    Codex,
    Custom,
}

impl CliAgent {
    pub const ALL: &'static [CliAgent] = &[CliAgent::Agy, CliAgent::Claude, CliAgent::Codex, CliAgent::Custom];

    pub fn label(self) -> &'static str {
        match self {
            CliAgent::Agy => "Antigravity CLI (agy)",
            CliAgent::Claude => "Claude Code (claude)",
            CliAgent::Codex => "OpenAI Codex (codex)",
            CliAgent::Custom => "Custom Terminal Command",
        }
    }

    pub fn cmd_name(self) -> &'static str {
        match self {
            CliAgent::Agy => "agy",
            CliAgent::Claude => "claude",
            CliAgent::Codex => "codex",
            CliAgent::Custom => "",
        }
    }

    pub fn default_models(self) -> Vec<CliModelInfo> {
        #[cfg(not(target_arch = "wasm32"))]
        if self == CliAgent::Codex
            && let Some(cached) = discover_codex_models_from_disk()
            && !cached.is_empty()
        {
            return cached.into_iter().map(|(id, name)| CliModelInfo { id, display_name: name, access: CliModelAccess::Unknown }).collect();
        }

        let pairs: &[(&str, &str)] = match self {
            CliAgent::Agy => &[
                ("gemini-3.8-flash-low", "Gemini 3.8 Flash (Low)"),
                ("gemini-4-hydrogen-low", "Gemini 4 Hydrogen (Low)"),
                ("gemini-4-argon-low", "Gemini 4 Argon (Low)"),
                ("gemini-4-carbon-low", "Gemini 4 Carbon (Low)"),
                ("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
                ("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
                ("gemini-3.8-flash-high", "Gemini 3.8 Flash (High)"),
                ("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
                ("gemini-4-carbon-high", "Gemini 4 Carbon (High)"),
                ("gemini-4-argon-high", "Gemini 4 Argon (High)"),
                ("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High)"),
                ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
                ("gpt-oss-120b-medium", "GPT-OSS 120B"),
            ],
            CliAgent::Claude => &[
                ("sonnet", "Claude Sonnet 5 (Default 1M)"),
                ("opus", "Claude Opus 4.8 / 5.5"),
                ("opus[1m]", "Claude Opus (1M Context)"),
                ("fable", "Claude Fable 5"),
                ("haiku", "Claude Haiku 5.5"),
                ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
                ("claude-opus-5-5", "Claude Opus 5.5"),
                ("claude-opus-4-8", "Claude Opus 4.8"),
                ("claude-fable-5", "Claude Fable 5 (Full ID)"),
            ],
            CliAgent::Codex => &[
                ("gpt-5.5", "GPT-5.5 (Frontier Coding & Reasoning)"),
                ("gpt-5.4-mini", "GPT-5.4-Mini (Fast & Cost-Efficient)"),
                ("gpt-6-sol", "GPT-6 Sol"),
                ("gpt-6-astra", "GPT-6 Astra"),
            ],
            CliAgent::Custom => &[("default", "Default CLI Model")],
        };
        pairs
            .iter()
            .map(|(id, name)| CliModelInfo { id: (*id).to_string(), display_name: (*name).to_string(), access: CliModelAccess::Unknown })
            .collect()
    }
}

/// Per-user verification status of a Terminal Agent model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliModelAccess {
    Unknown,
    Usable,
    Unavailable(String),
}

/// Information and verification status for a single Terminal Agent model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliModelInfo {
    pub id: String,
    pub display_name: String,
    pub access: CliModelAccess,
}

impl CliModelInfo {
    pub fn badge_label(&self) -> String {
        let title = if self.display_name.is_empty() || self.display_name == self.id { self.id.clone() } else { self.display_name.clone() };
        match &self.access {
            CliModelAccess::Usable => format!("✓ {title}"),
            CliModelAccess::Unavailable(_) => format!("✕ {title}"),
            CliModelAccess::Unknown => title,
        }
    }
}

/// Connection indicator status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConnStatus {
    Disconnected,
    Connecting,
    Connected(String),
    Failed(String),
}

impl ConnStatus {
    pub fn is_connected(&self) -> bool {
        matches!(self, ConnStatus::Connected(_))
    }
    pub fn is_connecting(&self) -> bool {
        matches!(self, ConnStatus::Connecting)
    }
}

/// Chat history item.
#[derive(Clone, Debug)]
pub enum ChatEntry {
    User(String),
    Assistant(String),
    ToolCall { name: String, summary: String, is_error: bool },
    System(String),
}

/// Events sent from background worker threads back to the UI.
pub enum WorkerEvent {
    ConnResult {
        mode: AgentMode,
        result: Result<String, String>,
        resolved_model: Option<String>,
        models: Option<Vec<String>>,
    },
    /// Models reported by the cloud provider's `/models` endpoint (or an error from trying).
    ApiModelsListed {
        models: Vec<String>,
        error: Option<String>,
    },
    OllamaModelsScanned {
        models: Vec<String>,
        error: Option<String>,
    },
    CliModelsDiscovered {
        agent: CliAgent,
        models: Vec<(String, String)>,
    },
    CliModelVerified {
        agent: CliAgent,
        model_id: String,
        usable: Result<(), String>,
    },
    CliScanFinished,
    ToolStart {
        name: String,
        args: String,
    },
    ToolDone {
        name: String,
        summary: String,
        is_error: bool,
    },
    AssistantReply(String),
    TaskErrorLogged(AiErrorLogEntry),
    Error(String),
    ConnectionLost {
        mode: AgentMode,
        reason: String,
    },
    /// Windows speech recognition finished: the recognizer's language and its transcript (or a
    /// friendly error message when no recognizer/speech was available).
    VoiceResult {
        language: String,
        result: Result<String, String>,
    },
    /// Microphone devices reported by the speech helper, or a friendly error.
    VoiceDevices(Result<Vec<String>, String>),
    Finished,
}

/// One recorded AI Agent prompt/task failure, persisted to `ai_agent_error_log.txt` and browsable
/// via the dedicated `LogError` button in the AI Agent pane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AiErrorLogEntry {
    pub timestamp: String,
    pub sheet: String,
    pub backend: String,
    pub prompt: String,
    pub failed_steps: Vec<String>,
    pub reason: String,
}

/// Identified table block on a sheet (formal Excel table or 2D connected grid table), kept hidden
/// from the grid and enriched with semantic metadata strictly for the LLM to identify tables cleanly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SheetTableIndicator {
    pub index: usize,
    pub name: String,
    pub display_label: String,
    pub range: RangeRef,
    pub header_row: Option<u32>,
    pub data_start_row: u32,
    pub data_end_row: u32,
    pub totals_row: Option<u32>,
    pub headers: Vec<String>,
    pub is_formal: bool,
}

/// Hidden semantic provenance metadata for one table (never drawn on the grid; fed exclusively to
/// the LLM so natural references like "Salin table gabungan dari table sebelumnya" resolve accurately).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TableProvenance {
    pub sheet_uid: u64,
    pub range: RangeRef,
    pub origin: String,
    pub last_prompt: String,
    pub history: Vec<String>,
    pub last_turn: u64,
}

/// Chronological record of an action performed by the AI Agent during this workbook session.
/// Stores stable `SheetUid` so even if sheets are switched or renamed later, anaphoric references
/// ("yang baru disalin tadi", "barusan dibuat", "sheet sebelumnya") resolve to the right live sheet!
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionActionRecord {
    pub turn: u64,
    pub prompt: String,
    pub tool: String,
    pub sheet_uid: Option<u64>,
    pub sheet_fallback: String,
    pub source_sheet_uid: Option<u64>,
    pub source_sheet_fallback: Option<String>,
    pub range: Option<String>,
    pub detail: String,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct PreTurnTableSnap {
    sheet_uid: u64,
    sheet_name: String,
    range: RangeRef,
    title: Option<String>,
    headers: Vec<String>,
    sample_items: Vec<String>,
    data_rows: usize,
}

/// One file's AI chat session: its History, draft, sheet navigation memory, and hidden table metadata.
#[derive(Default)]
struct ChatSession {
    messages: Vec<ChatEntry>,
    input: String,
    tracked_active_sheet: Option<(u64, String)>,
    previous_active_sheet: Option<(u64, String)>,
    tracked_sheets: Vec<(u64, String)>,
    pending_sheet_events: Vec<String>,
    table_provenance: Vec<TableProvenance>,
    action_ledger: Vec<SessionActionRecord>,
    turn_counter: u64,
}

/// State of the AI Agent panel.
pub struct AiAgentState {
    /// Currently viewed configuration tab (`Api`, `Terminal`, `Ollama`).
    /// Switching this NEVER disconnects active connections!
    pub mode: AgentMode,
    /// Which connected backend is selected to handle chat messages when multiple are connected.
    pub active_chat_backend: AgentMode,

    /// Give the agent the whole command surface: catalog-aware discovery tools, arbitrary-command
    /// execution (`execute_command`/`execute_commands`), selection/sort/undo helpers, and no
    /// hard-coded single-purpose shortcuts in place of the commands the model asked for.
    pub full_tool_access: bool,
    /// Put the compact live command catalog in the model prompt (needs more context tokens but makes
    /// every feature discoverable without a first `list_commands` round trip).
    pub include_command_catalog: bool,
    /// Allow the `ui_control` tool (inspect UI state, switch ribbon tabs/theme, interface language,
    /// read-only workbook queries; dialogs and pointer input stay blocked).
    pub allow_ui_tools: bool,

    // --- Cloud LLM API config & independent connection state ---
    pub provider: ApiProvider,
    pub base_url: String,
    pub api_key: String,
    pub show_api_key: bool,
    /// Model used for the next API chat turn. Picked from the dropdown, typed by hand, or resolved
    /// automatically when the connection is verified.
    pub model: String,
    /// Models the API key can use: the provider's `/models` list first, then the built-in
    /// candidates. Drives the Model dropdown.
    pub api_models: Vec<String>,
    pub api_models_scanning: bool,
    pub api_models_error: Option<String>,
    pub api_models_rx: Option<Receiver<WorkerEvent>>,
    pub api_models_cancel: Arc<AtomicBool>,
    pub api_status: ConnStatus,
    pub api_verify_rx: Option<Receiver<WorkerEvent>>,
    pub api_verify_cancel: Arc<AtomicBool>,

    // --- Terminal CLI Agent config & independent connection state ---
    pub cli_agent: CliAgent,
    pub custom_cli_cmd: String,
    pub cli_model: String,
    pub cli_models: Vec<CliModelInfo>,
    pub cli_scanning_models: bool,
    pub cli_status: ConnStatus,
    pub cli_verify_rx: Option<Receiver<WorkerEvent>>,
    pub cli_verify_cancel: Arc<AtomicBool>,

    // --- Local LLM (Ollama) config & independent connection state ---
    pub ollama_url: String,
    pub ollama_model: String,
    /// Strictly the models actually installed in the user's local Ollama instance.
    pub ollama_models: Vec<String>,
    pub ollama_scanned: bool,
    pub ollama_scanning: bool,
    pub ollama_scan_error: Option<String>,
    pub ollama_status: ConnStatus,
    pub ollama_verify_rx: Option<Receiver<WorkerEvent>>,
    pub ollama_verify_cancel: Arc<AtomicBool>,

    // --- Shared Chat & Active Task state ---
    pub messages: Vec<ChatEntry>,
    pub chat_input: String,
    pub running: bool,
    pub cancel_flag: Arc<AtomicBool>,
    pub worker_rx: Option<Receiver<WorkerEvent>>,
    /// Dismissible English error notification banner shown when a process fails.
    pub error_notification: Option<String>,
    /// English toast notification forwarded to `SheetApp::toast`.
    pub pending_toast: Option<String>,

    /// Voice input: true while the microphone is recording (click the mic again to stop).
    pub voice_listening: bool,
    /// True while the local Whisper model turns the recording into text.
    pub voice_transcribing: bool,
    /// Microphones Windows reports, and which one to record from (`None` = system default).
    pub voice_devices: Vec<String>,
    pub voice_device: Option<usize>,
    pub voice_devices_loading: bool,
    pub voice_devices_loaded: bool,
    /// One-line voice status shown under the input box (recording/transcribing/added).
    pub voice_status: Option<String>,
    voice_rx: Option<Receiver<WorkerEvent>>,
    voice_devices_rx: Option<Receiver<WorkerEvent>>,
    voice_cancel: Arc<AtomicBool>,
    /// File the recording loop watches: writing it stops the microphone and starts transcription.
    voice_stop_file: Option<std::path::PathBuf>,

    /// Dedicated in-process control channel so background AI threads can execute MCP tools on `SheetApp`
    /// even when `--control` TCP server is also active.
    pub control_tx: Option<Sender<ControlRequest>>,
    pub control_rx: Option<Receiver<ControlRequest>>,
    /// Local TCP control port if the desktop host started a control listener.
    pub control_port: Option<u16>,
    /// Chat sessions per workbook document: each opened/created file keeps its own History and
    /// input draft, so switching files never mixes conversations.
    sessions: std::collections::HashMap<u64, ChatSession>,
    /// Document whose session is currently loaded into `messages`/`chat_input`.
    session_doc: Option<u64>,
    /// Whether the backend setup drawer is expanded. Collapses automatically once connected so the
    /// pane stays minimal and focused on the conversation.
    pub config_expanded: bool,
    /// Optional manual model ID input toggle on the API tab.
    pub show_custom_api_model: bool,
    /// Optional custom Ollama server URL toggle on the Local tab.
    pub show_ollama_url: bool,
    /// Persistent AI Agent error log entries (newest last in Vec, rendered newest-first in `LogError`).
    pub error_logs: Vec<AiErrorLogEntry>,
    error_logs_loaded: bool,
    /// When true, displays the dedicated AI Agent Error Log viewer inside the pane.
    pub show_error_log: bool,
    /// Number of newly recorded errors not yet viewed in `LogError` (drives the red notification ping).
    pub unread_error_count: usize,
    /// Preliminary error log index for the active prompt turn so retries/LLM diagnostics merge cleanly.
    active_turn_error_idx: Option<usize>,
    active_turn_error_persisted: bool,
    #[cfg(not(target_arch = "wasm32"))]
    error_log_path_override: Option<std::path::PathBuf>,
    /// Metadata of the currently active/last submitted prompt so backend errors also log cleanly.
    last_user_prompt: String,
    last_prompt_sheet: String,
    last_prompt_backend: String,
    /// Tracked active sheet `(uid, name)`, previously active sheet `(uid, name)`, and full workbook sheet roster.
    tracked_active_sheet: Option<(u64, String)>,
    previous_active_sheet: Option<(u64, String)>,
    tracked_sheets: Vec<(u64, String)>,
    pending_sheet_events: Vec<String>,
    /// Hidden per-table semantic provenance metadata (origin, merge history, last prompt/turn) kept
    /// strictly for the LLM — never rendered as clutter on the grid.
    table_provenance: Vec<TableProvenance>,
    /// Chronological action ledger across turns so cross-sheet & conversational references stay accurate.
    action_ledger: Vec<SessionActionRecord>,
    turn_counter: u64,
    #[cfg(not(target_arch = "wasm32"))]
    pre_turn_tables: Vec<PreTurnTableSnap>,
    /// Per-sheet table style/formula/table blueprints keyed by `sheet.uid` so cross-sheet edits never clobber siblings!
    #[cfg(not(target_arch = "wasm32"))]
    table_blueprints: std::collections::HashMap<u64, TableStyleBlueprint>,
    /// Persistent warm `agy --input-format stream-json --output-format stream-json` process for
    /// near-instant follow-up turns and live streaming tool execution.
    #[cfg(not(target_arch = "wasm32"))]
    agy_session: Arc<Mutex<Option<AgyStreamSession>>>,
    /// Cancellation handle for background `agy` pre-warming on Connect / model switch.
    #[cfg(not(target_arch = "wasm32"))]
    agy_warm_cancel: Arc<AtomicBool>,
}

impl Default for AiAgentState {
    fn default() -> Self {
        let provider = ApiProvider::OpenRouter;
        let cli_agent = CliAgent::Agy;
        let cli_models = cli_agent.default_models();
        let default_cli_model = cli_models.first().map(|m| m.id.clone()).unwrap_or_else(|| "gemini-3.8-flash-low".to_string());
        let (control_tx, control_rx) = channel();

        Self {
            mode: AgentMode::Api,
            active_chat_backend: AgentMode::Api,

            full_tool_access: true,
            include_command_catalog: true,
            allow_ui_tools: true,

            provider,
            base_url: provider.default_base_url().to_string(),
            api_key: String::new(),
            show_api_key: false,
            model: provider.candidate_models().first().copied().unwrap_or("openrouter/auto").to_string(),
            api_models: provider.candidate_models().iter().map(|s| (*s).to_string()).collect(),
            api_models_scanning: false,
            api_models_error: None,
            api_models_rx: None,
            api_models_cancel: Arc::new(AtomicBool::new(false)),
            api_status: ConnStatus::Disconnected,
            api_verify_rx: None,
            api_verify_cancel: Arc::new(AtomicBool::new(false)),

            cli_agent,
            custom_cli_cmd: cli_agent.cmd_name().to_string(),
            cli_model: default_cli_model,
            cli_models,
            cli_scanning_models: false,
            cli_status: ConnStatus::Disconnected,
            cli_verify_rx: None,
            cli_verify_cancel: Arc::new(AtomicBool::new(false)),

            ollama_url: "http://127.0.0.1:11434".to_string(),
            ollama_model: String::new(),
            ollama_models: Vec::new(),
            ollama_scanned: false,
            ollama_scanning: false,
            ollama_scan_error: None,
            ollama_status: ConnStatus::Disconnected,
            ollama_verify_rx: None,
            ollama_verify_cancel: Arc::new(AtomicBool::new(false)),

            messages: Vec::new(),
            chat_input: String::new(),
            running: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            worker_rx: None,
            error_notification: None,
            pending_toast: None,
            voice_listening: false,
            voice_transcribing: false,
            voice_devices: Vec::new(),
            voice_device: None,
            voice_devices_loading: false,
            voice_devices_loaded: false,
            voice_status: None,
            voice_rx: None,
            voice_devices_rx: None,
            voice_cancel: Arc::new(AtomicBool::new(false)),
            voice_stop_file: None,
            control_tx: Some(control_tx),
            control_rx: Some(control_rx),
            control_port: None,
            sessions: std::collections::HashMap::new(),
            session_doc: None,
            config_expanded: true,
            show_custom_api_model: false,
            show_ollama_url: false,
            error_logs: Vec::new(),
            error_logs_loaded: false,
            show_error_log: false,
            unread_error_count: 0,
            active_turn_error_idx: None,
            active_turn_error_persisted: false,
            #[cfg(not(target_arch = "wasm32"))]
            error_log_path_override: None,
            last_user_prompt: String::new(),
            last_prompt_sheet: String::new(),
            last_prompt_backend: String::new(),
            tracked_active_sheet: None,
            previous_active_sheet: None,
            tracked_sheets: Vec::new(),
            pending_sheet_events: Vec::new(),
            table_provenance: Vec::new(),
            action_ledger: Vec::new(),
            turn_counter: 0,
            #[cfg(not(target_arch = "wasm32"))]
            pre_turn_tables: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            table_blueprints: std::collections::HashMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            agy_session: Arc::new(Mutex::new(None)),
            #[cfg(not(target_arch = "wasm32"))]
            agy_warm_cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// Poll both in-process AI control requests and AI worker events each frame.
pub fn poll_app(app: &mut SheetApp, ctx: &egui::Context) {
    if let Some(rx) = app.ai_agent.control_rx.take() {
        while let Ok(req) = rx.try_recv() {
            if !req.take() {
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(custom_reply) = handle_ai_custom_control(app, &req.method, &req.params) {
                let _ = req.reply.send(custom_reply);
                continue;
            }
            let outcome = control::handle(app, ctx, &req.method, &req.params);
            match outcome {
                Outcome::Done(v) => {
                    let _ = req.reply.send(v);
                }
                Outcome::Screenshot { path } => {
                    let _ = req.reply.send(json!({"ok": true, "result": {"path": path}}));
                }
            }
        }
        app.ai_agent.control_rx = Some(rx);
    }
    app.ai_agent.poll(ctx);
    if let Some(toast_msg) = app.ai_agent.pending_toast.take() {
        app.toast = Some((toast_msg, crate::now_ms()));
    }
}

impl AiAgentState {
    /// Switch Cloud API provider and populate default URL & candidate model (only resets Cloud API status).
    pub fn set_provider(&mut self, p: ApiProvider) {
        if self.provider != p {
            self.provider = p;
            self.base_url = p.default_base_url().to_string();
            self.api_models = p.candidate_models().iter().map(|s| (*s).to_string()).collect();
            self.api_models_error = None;
            self.api_models_scanning = false;
            self.model = self.api_models.first().cloned().unwrap_or_else(|| "gpt-5.5".to_string());
            self.disconnect_mode(AgentMode::Api, None);
        }
    }

    /// Use `model` for the next API chat turn (dropdown pick or a hand-typed id).
    pub fn select_api_model(&mut self, model: impl Into<String>) {
        let model = model.into();
        let model = model.trim().to_string();
        if !model.is_empty() {
            self.model = model;
        }
    }

    /// Merge models reported by the provider with the built-in candidates: the provider's order
    /// wins, candidates fill the gaps, and duplicates are dropped. Keeps a hand-typed model that
    /// the provider did not list.
    fn merge_api_models(&mut self, listed: Vec<String>) {
        let merged = merge_api_models(listed, self.provider.candidate_models());
        if merged.is_empty() {
            return;
        }
        self.api_models = merged;
        if self.model.is_empty() {
            self.model = self.api_models.first().cloned().unwrap_or_default();
        }
    }

    /// Switch CLI Agent and reset CLI model list.
    pub fn set_cli_agent(&mut self, c: CliAgent) {
        if self.cli_agent != c {
            self.cli_agent = c;
            if c != CliAgent::Custom {
                self.custom_cli_cmd = c.cmd_name().to_string();
            }
            self.cli_models = c.default_models();
            self.cli_model = self.cli_models.first().map(|m| m.id.clone()).unwrap_or_default();
            self.cli_scanning_models = false;
            self.disconnect_mode(AgentMode::Terminal, None);
        }
    }

    /// Connect the Terminal CLI backend programmatically (used by automation & end-to-end QA).
    pub fn connect_terminal(&mut self, agent: CliAgent, model: &str, ctx: egui::Context) {
        self.mode = AgentMode::Terminal;
        self.set_cli_agent(agent);
        if !model.trim().is_empty() {
            self.cli_model = model.trim().to_string();
        }
        start_cli_verify(self, ctx);
    }

    /// Submit a chat prompt to the active connected backend (used by automation & end-to-end QA).
    pub fn submit_prompt(&mut self, prompt: String, ctx: egui::Context) {
        self.voice_status = None;
        send_chat_prompt(self, prompt, ctx);
    }

    /// Status for a given mode.
    pub fn status_of(&self, mode: AgentMode) -> &ConnStatus {
        match mode {
            AgentMode::Api => &self.api_status,
            AgentMode::Terminal => &self.cli_status,
            AgentMode::Ollama => &self.ollama_status,
        }
    }

    /// Whether at least one backend (API, Terminal, or Ollama) is currently connected.
    pub fn any_connected(&self) -> bool {
        self.api_status.is_connected() || self.cli_status.is_connected() || self.ollama_status.is_connected()
    }

    /// Ensure `active_chat_backend` points to a connected backend if one exists.
    pub fn sync_active_backend(&mut self) {
        if self.status_of(self.active_chat_backend).is_connected() {
            return;
        }
        for m in [self.mode, AgentMode::Api, AgentMode::Terminal, AgentMode::Ollama] {
            if self.status_of(m).is_connected() {
                self.active_chat_backend = m;
                return;
            }
        }
    }

    /// Detach and asynchronously terminate any warm persistent `agy` process without blocking the UI thread.
    pub fn reset_agy_session(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.agy_warm_cancel.store(true, Ordering::SeqCst);
            self.agy_warm_cancel = Arc::new(AtomicBool::new(false));
            let old = std::mem::replace(&mut self.agy_session, Arc::new(Mutex::new(None)));
            let _ = std::thread::Builder::new().name("ai-agy-drop".into()).spawn(move || {
                if let Ok(mut guard) = old.lock() {
                    let _ = guard.take();
                }
            });
        }
    }

    /// Disconnect a single mode without disturbing the other modes.
    pub fn disconnect_mode(&mut self, target: AgentMode, reason: Option<String>) {
        let new_status = match reason {
            Some(msg) => ConnStatus::Failed(msg),
            None => ConnStatus::Disconnected,
        };
        match target {
            AgentMode::Api => {
                self.api_verify_cancel.store(true, Ordering::SeqCst);
                self.api_verify_rx = None;
                self.api_models_cancel.store(true, Ordering::SeqCst);
                self.api_models_rx = None;
                self.api_models_scanning = false;
                self.api_status = new_status;
            }
            AgentMode::Terminal => {
                self.cli_verify_cancel.store(true, Ordering::SeqCst);
                self.cli_verify_rx = None;
                self.cli_scanning_models = false;
                self.cli_status = new_status;
                self.reset_agy_session();
            }
            AgentMode::Ollama => {
                self.ollama_verify_cancel.store(true, Ordering::SeqCst);
                self.ollama_verify_rx = None;
                self.ollama_scanning = false;
                self.ollama_status = new_status;
            }
        }
        if self.active_chat_backend == target && self.running {
            self.cancel_task();
        }
        self.sync_active_backend();
    }

    /// Record an error notification in English and clear any broken/failed chat history.
    pub fn notify_error(&mut self, err: impl Into<String>) {
        let raw = err.into();
        let clean = format_english_error(&raw);
        self.error_notification = Some(clean.clone());
        self.pending_toast = Some(format!("Process Error: {clean}"));
    }

    /// Stop any active chat task immediately without wiping prior conversation history.
    pub fn cancel_task(&mut self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if self.running {
            self.running = false;
            self.messages.push(ChatEntry::System("Stopped.".into()));
            if self.active_chat_backend == AgentMode::Terminal {
                self.reset_agy_session();
            }
        }
    }

    /// Start recording from the selected microphone. The second press of the mic button stops the
    /// recording and the local Whisper model turns it into text; the text only fills the input box.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::disallowed_methods)]
    pub fn start_voice_input(&mut self, ctx: egui::Context) {
        if self.voice_listening || self.voice_transcribing {
            return;
        }
        self.error_notification = None;
        self.voice_status = Some("Recording... click the mic again when you finish speaking.".into());
        self.voice_cancel = Arc::new(AtomicBool::new(false));
        let cancel = Arc::clone(&self.voice_cancel);
        let id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let wav_path = std::env::temp_dir().join(format!("gridcraft-voice-{id}.wav"));
        let stop_path = std::env::temp_dir().join(format!("gridcraft-voice-{id}.stop"));
        let _ = std::fs::remove_file(&stop_path);
        self.voice_stop_file = Some(stop_path.clone());
        let device = self.voice_device;
        let (tx, rx) = channel();
        self.voice_rx = Some(rx);
        self.voice_listening = true;
        let _ = std::thread::Builder::new().name("ai-voice".into()).spawn(move || {
            let (language, result) = run_voice_recognition(&cancel, device, &wav_path, &stop_path);
            let _ = std::fs::remove_file(&stop_path);
            let _ = tx.send(WorkerEvent::VoiceResult { language, result });
            ctx.request_repaint();
        });
    }

    /// Stop recording: the helper finishes the WAV and starts local Whisper transcription.
    pub fn stop_voice_input(&mut self) {
        if !self.voice_listening {
            return;
        }
        if let Some(stop_file) = self.voice_stop_file.take() {
            let _ = std::fs::write(&stop_file, b"stop");
        }
        self.voice_listening = false;
        self.voice_transcribing = true;
        self.voice_status = Some("Transcribing with the local multilingual Whisper model...".into());
    }

    /// Refresh the list of microphones Windows exposes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn refresh_voice_devices(&mut self, ctx: egui::Context) {
        if self.voice_devices_loading {
            return;
        }
        self.voice_devices_loading = true;
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        self.voice_devices_rx = Some(rx);
        let _ = std::thread::Builder::new().name("ai-voice-devices".into()).spawn(move || {
            let result = run_voice_devices(&cancel);
            let _ = tx.send(WorkerEvent::VoiceDevices(result));
            ctx.request_repaint();
        });
    }

    /// Loads the AI session of workbook document `doc`: a new file starts with an empty History;
    /// switching back to an earlier file restores that file's own conversation and input draft.
    /// Backend connections and API configuration stay global (configured once).
    ///
    /// A running turn cannot be split across files: its history is parked with the file it started
    /// on and the turn is stopped, so the new file never receives another file's messages.
    pub fn use_document_session(&mut self, doc: u64) {
        if self.session_doc == Some(doc) {
            return;
        }
        // A voice utterance belongs to the file it was started from: stop listening on a switch.
        self.voice_cancel.store(true, Ordering::SeqCst);
        self.voice_listening = false;
        self.voice_transcribing = false;
        self.voice_rx = None;
        self.voice_stop_file = None;
        self.voice_status = None;
        let was_running = self.running;
        if was_running {
            self.cancel_flag.store(true, Ordering::SeqCst);
            self.running = false;
            self.worker_rx = None;
        }
        if let Some(previous) = self.session_doc.take() {
            let mut session = ChatSession {
                messages: std::mem::take(&mut self.messages),
                input: std::mem::take(&mut self.chat_input),
                tracked_active_sheet: self.tracked_active_sheet.take(),
                previous_active_sheet: self.previous_active_sheet.take(),
                tracked_sheets: std::mem::take(&mut self.tracked_sheets),
                pending_sheet_events: std::mem::take(&mut self.pending_sheet_events),
                table_provenance: std::mem::take(&mut self.table_provenance),
                action_ledger: std::mem::take(&mut self.action_ledger),
                turn_counter: self.turn_counter,
            };
            if was_running {
                session.messages.push(ChatEntry::System("Task stopped because the active file changed.".into()));
            }
            self.sessions.insert(previous, session);
        }
        let session = self.sessions.remove(&doc).unwrap_or_default();
        self.messages = session.messages;
        self.chat_input = session.input;
        self.tracked_active_sheet = session.tracked_active_sheet;
        self.previous_active_sheet = session.previous_active_sheet;
        self.tracked_sheets = session.tracked_sheets;
        self.pending_sheet_events = session.pending_sheet_events;
        self.table_provenance = session.table_provenance;
        self.action_ledger = session.action_ledger;
        self.turn_counter = session.turn_counter;
        self.session_doc = Some(doc);
        #[cfg(not(target_arch = "wasm32"))]
        self.table_blueprints.clear();
        self.error_notification = None;
        self.active_turn_error_idx = None;
        self.active_turn_error_persisted = false;
        self.reset_agy_session();
    }

    /// Track live active sheet switches, sheet renames (using stable `SheetUid`), and added/deleted
    /// sheets every frame so the AI Agent always knows which sheet is active, which was previously
    /// active, and what any renamed sheet used to be called.
    pub fn sync_sheet_state(&mut self, wb: &gridcraft_engine::model::Workbook) {
        let cur_sheets: Vec<(u64, String)> = wb.sheets.iter().map(|s| (s.uid.get(), s.name.clone())).collect();
        let active_idx = wb.active_sheet();
        let cur_active = wb.sheet(active_idx).map(|s| (s.uid.get(), s.name.clone()));

        let prev_sheets = std::mem::replace(&mut self.tracked_sheets, cur_sheets.clone());
        let prev_active = std::mem::replace(&mut self.tracked_active_sheet, cur_active.clone());

        if !prev_sheets.is_empty() {
            // 1. Detect sheet renames (same stable `SheetUid`, different name).
            for (uid, new_name) in &cur_sheets {
                if let Some((_, old_name)) = prev_sheets.iter().find(|(old_uid, _)| old_uid == uid)
                    && old_name != new_name
                {
                    if let Some((prev_uid, prev_name)) = &mut self.previous_active_sheet
                        && prev_uid == uid
                    {
                        *prev_name = new_name.clone();
                    }
                    let evt = format!("Sheet \"{old_name}\" was renamed to \"{new_name}\".");
                    self.push_sheet_event(evt);
                    if !self.messages.is_empty() {
                        self.messages.push(ChatEntry::System(format!("Renamed sheet \"{old_name}\" → \"{new_name}\"")));
                    }
                }
            }
            // 2. Detect newly added sheets.
            for (uid, new_name) in &cur_sheets {
                if !prev_sheets.iter().any(|(old_uid, _)| old_uid == uid) {
                    self.push_sheet_event(format!("New sheet \"{new_name}\" was added."));
                }
            }
            // 3. Detect deleted sheets.
            for (old_uid, old_name) in &prev_sheets {
                if !cur_sheets.iter().any(|(uid, _)| uid == old_uid) {
                    if self.previous_active_sheet.as_ref().is_some_and(|(u, _)| u == old_uid) {
                        self.previous_active_sheet = None;
                    }
                    self.push_sheet_event(format!("Sheet \"{old_name}\" was removed."));
                }
            }
        }

        // 4. Detect active sheet switch (different `SheetUid`).
        if let (Some((prev_uid, prev_name)), Some((cur_uid, cur_name))) = (&prev_active, &cur_active)
            && prev_uid != cur_uid
        {
            // If the previous sheet was just renamed too, report its current name cleanly.
            let from_label = cur_sheets.iter().find(|(u, _)| u == prev_uid).map(|(_, n)| n.as_str()).unwrap_or(prev_name.as_str());
            self.previous_active_sheet = Some((*prev_uid, from_label.to_string()));
            self.push_sheet_event(format!("User switched active sheet from \"{from_label}\" to \"{cur_name}\"."));
            if !self.messages.is_empty() {
                self.messages.push(ChatEntry::System(format!("Switched to sheet \"{cur_name}\"")));
            }
        }
    }

    fn push_sheet_event(&mut self, event: String) {
        if self.pending_sheet_events.last().is_some_and(|last| last == &event) {
            return;
        }
        self.pending_sheet_events.push(event);
        if self.pending_sheet_events.len() > 12 {
            let excess = self.pending_sheet_events.len() - 12;
            self.pending_sheet_events.drain(..excess);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn error_log_file_path(&self) -> std::path::PathBuf {
        self.error_log_path_override.clone().unwrap_or_else(ai_error_log_path)
    }

    /// Load persisted AI Agent error logs from `ai_agent_error_log.txt` once per session.
    pub fn ensure_error_logs_loaded(&mut self) {
        if self.error_logs_loaded {
            return;
        }
        self.error_logs_loaded = true;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let loaded = load_error_logs_from_file(&self.error_log_file_path());
            if !loaded.is_empty() {
                self.error_logs = loaded;
            }
        }
    }

    /// Append a failed prompt entry to memory, persist it to `ai_agent_error_log.txt`, and trigger
    /// the unread red notification ping on `LogError` when the viewer is closed.
    pub fn record_error_log(&mut self, entry: AiErrorLogEntry) {
        self.ensure_error_logs_loaded();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = append_error_log_to_file(&self.error_log_file_path(), &entry);
        }
        self.error_logs.push(entry);
        if self.error_logs.len() > 200 {
            let excess = self.error_logs.len() - 200;
            self.error_logs.drain(..excess);
            self.active_turn_error_idx = self.active_turn_error_idx.and_then(|idx| idx.checked_sub(excess));
        }
        if !self.show_error_log {
            self.unread_error_count = self.unread_error_count.saturating_add(1);
        }
    }

    /// Record a failing tool call from the active turn straight into `LogError` (keeping the chat
    /// transcript clean) and light up the red notification ping immediately.
    fn record_turn_tool_error(&mut self, tool_name: &str, raw_summary: &str) {
        self.ensure_error_logs_loaded();
        let cleaned = raw_summary.trim().strip_prefix("Failed:").map(str::trim).unwrap_or(raw_summary.trim());
        let step = if cleaned.is_empty() {
            format!("{tool_name}: tool execution failed")
        } else if cleaned.to_ascii_lowercase().starts_with(&format!("{}:", tool_name.to_ascii_lowercase())) {
            cleaned.to_string()
        } else {
            format!("{tool_name}: {cleaned}")
        };

        if let Some(idx) = self.active_turn_error_idx
            && let Some(existing) = self.error_logs.get_mut(idx)
        {
            if !existing.failed_steps.iter().any(|s| s == &step) {
                existing.failed_steps.push(step);
            }
            if !self.show_error_log && self.unread_error_count == 0 {
                self.unread_error_count = 1;
            }
            return;
        }

        let entry = AiErrorLogEntry {
            timestamp: current_local_timestamp(),
            sheet: if self.last_prompt_sheet.is_empty() { "Sheet1".into() } else { self.last_prompt_sheet.clone() },
            backend: self.last_prompt_backend.clone(),
            prompt: if self.last_user_prompt.is_empty() { "(AI tool call)".into() } else { self.last_user_prompt.clone() },
            failed_steps: vec![step],
            reason: "A tool step failed during execution (the AI agent may recover on retry).".into(),
        };
        self.error_logs.push(entry);
        if self.error_logs.len() > 200 {
            let excess = self.error_logs.len() - 200;
            self.error_logs.drain(..excess);
        }
        self.active_turn_error_idx = self.error_logs.len().checked_sub(1);
        self.active_turn_error_persisted = false;
        if !self.show_error_log {
            self.unread_error_count = self.unread_error_count.saturating_add(1);
        }
    }

    /// Clear all stored AI Agent error logs in memory and in `ai_agent_error_log.txt`.
    pub fn clear_error_logs(&mut self) {
        self.error_logs.clear();
        self.error_logs_loaded = true;
        self.unread_error_count = 0;
        self.active_turn_error_idx = None;
        self.active_turn_error_persisted = false;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = clear_error_log_file(&self.error_log_file_path());
        }
    }

    /// Forgets the sessions of documents that are no longer open.
    pub fn retain_document_sessions(&mut self, open: &[u64]) {
        self.sessions.retain(|doc, _| open.contains(doc));
    }

    /// Stop active tasks and disconnect all backends when the AI Agent panel itself is closed.
    pub fn stop_and_disconnect(&mut self, reason: Option<String>) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        self.voice_cancel.store(true, Ordering::SeqCst);
        self.api_verify_cancel.store(true, Ordering::SeqCst);
        self.cli_verify_cancel.store(true, Ordering::SeqCst);
        self.ollama_verify_cancel.store(true, Ordering::SeqCst);
        self.reset_agy_session();
        self.running = false;
        self.voice_listening = false;
        self.voice_transcribing = false;
        self.voice_rx = None;
        self.voice_devices_rx = None;
        self.voice_stop_file = None;
        self.voice_status = None;
        self.cli_scanning_models = false;
        self.ollama_scanning = false;
        self.worker_rx = None;
        self.api_verify_rx = None;
        self.cli_verify_rx = None;
        self.ollama_verify_rx = None;
        let st = match reason {
            Some(r) => ConnStatus::Failed(format_english_error(&r)),
            None => ConnStatus::Disconnected,
        };
        self.api_status = st.clone();
        self.cli_status = st.clone();
        self.ollama_status = st;
    }

    /// Poll background verification & chat worker events each frame.
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut events = Vec::new();
        for rx in [
            &self.api_verify_rx,
            &self.api_models_rx,
            &self.cli_verify_rx,
            &self.ollama_verify_rx,
            &self.worker_rx,
            &self.voice_rx,
            &self.voice_devices_rx,
        ]
        .into_iter()
        .flatten()
        {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        if events.is_empty() {
            return;
        }
        for ev in events {
            match ev {
                WorkerEvent::ConnResult { mode, result, resolved_model, models } => {
                    if mode == AgentMode::Api
                        && let Some(m) = resolved_model
                        && !m.is_empty()
                    {
                        self.model = m;
                    }
                    if mode == AgentMode::Api
                        && let Some(list) = models.clone()
                    {
                        // The verification response also carries the account's model list.
                        self.merge_api_models(list);
                    }
                    if mode == AgentMode::Ollama
                        && let Some(list) = models
                    {
                        self.ollama_scanned = true;
                        self.ollama_scanning = false;
                        self.ollama_models = list;
                        if !self.ollama_models.is_empty() && !self.ollama_models.contains(&self.ollama_model) {
                            self.ollama_model = self.ollama_models[0].clone();
                        } else if self.ollama_models.is_empty() {
                            self.ollama_model.clear();
                        }
                    }
                    match result {
                        Ok(info) => {
                            let status = ConnStatus::Connected(info);
                            match mode {
                                AgentMode::Api => self.api_status = status,
                                AgentMode::Terminal => self.cli_status = status,
                                AgentMode::Ollama => self.ollama_status = status,
                            }
                            self.active_chat_backend = mode;
                            self.config_expanded = false;
                            self.error_notification = None;
                        }
                        Err(err) => {
                            let eng_err = format_english_error(&err);
                            let status = ConnStatus::Failed(eng_err.clone());
                            match mode {
                                AgentMode::Api => self.api_status = status,
                                AgentMode::Terminal => self.cli_status = status,
                                AgentMode::Ollama => self.ollama_status = status,
                            }
                            self.config_expanded = true;
                            self.notify_error(format!("Failed to connect to {}: {eng_err}", mode.short_label()));
                        }
                    }
                }
                WorkerEvent::ApiModelsListed { models, error } => {
                    self.api_models_scanning = false;
                    self.api_models_error = error.map(|e| format_english_error(&e));
                    if !models.is_empty() {
                        self.merge_api_models(models);
                    }
                }
                WorkerEvent::OllamaModelsScanned { models, error } => {
                    self.ollama_scanned = true;
                    self.ollama_scanning = false;
                    self.ollama_scan_error = error.map(|e| format_english_error(&e));
                    self.ollama_models = models;
                    if !self.ollama_models.is_empty() {
                        if !self.ollama_models.contains(&self.ollama_model) {
                            // Prefer Qwen / Coder / Instruct local SLMs when picking the initial model.
                            let best = self
                                .ollama_models
                                .iter()
                                .find(|m| {
                                    let low = m.to_ascii_lowercase();
                                    low.contains("qwen") || low.contains("coder") || low.contains("llama") || low.contains("deepseek")
                                })
                                .unwrap_or(&self.ollama_models[0])
                                .clone();
                            self.ollama_model = best;
                        }
                        // Auto-connect local Ollama when models are ready so SLM users can type immediately.
                        if matches!(self.ollama_status, ConnStatus::Disconnected) {
                            self.ollama_status = ConnStatus::Connected(format!("Ollama ({})", self.ollama_model));
                            if !self.api_status.is_connected() && !self.cli_status.is_connected() {
                                self.active_chat_backend = AgentMode::Ollama;
                            }
                        }
                    } else {
                        self.ollama_model.clear();
                    }
                }
                WorkerEvent::CliModelsDiscovered { agent, models } => {
                    if self.cli_agent == agent && !models.is_empty() {
                        let mut merged = Vec::new();
                        for (id, display_name) in models {
                            let prev_access =
                                self.cli_models.iter().find(|m| m.id == id).map(|m| m.access.clone()).unwrap_or(CliModelAccess::Unknown);
                            merged.push(CliModelInfo { id, display_name, access: prev_access });
                        }
                        self.cli_models = merged;
                        if !self.cli_models.iter().any(|m| m.id == self.cli_model)
                            && let Some(first) = self.cli_models.first()
                        {
                            self.cli_model = first.id.clone();
                        }
                    }
                }
                WorkerEvent::CliModelVerified { agent, model_id, usable } => {
                    if self.cli_agent == agent {
                        let new_access = match usable {
                            Ok(()) => CliModelAccess::Usable,
                            Err(reason) => CliModelAccess::Unavailable(format_english_error(&reason)),
                        };
                        if let Some(item) = self.cli_models.iter_mut().find(|m| m.id == model_id) {
                            item.access = new_access;
                        }
                    }
                }
                WorkerEvent::CliScanFinished => {
                    self.cli_scanning_models = false;
                    // If current selected model was marked Unavailable and there is a Usable model, auto-select the Usable one if not yet connected
                    let cur_unavailable =
                        self.cli_models.iter().find(|m| m.id == self.cli_model).is_some_and(|m| matches!(m.access, CliModelAccess::Unavailable(_)));
                    if cur_unavailable && let Some(good) = self.cli_models.iter().find(|m| m.access == CliModelAccess::Usable) {
                        self.cli_model = good.id.clone();
                    }
                }
                WorkerEvent::ToolStart { name, args } => {
                    self.messages.push(ChatEntry::ToolCall {
                        name: name.clone(),
                        summary: if args.is_empty() { format!("Running {name}…") } else { args },
                        is_error: false,
                    });
                }
                WorkerEvent::ToolDone { name, summary, is_error } => {
                    if is_error {
                        // Keep chat clean: remove the pending running-tool indicator and route the
                        // error exclusively to `LogError` with the red unread notification ping.
                        if let Some(pos) = self.messages.iter().rposition(|entry| {
                            matches!(entry, ChatEntry::ToolCall { name: n, is_error: false, .. } if *n == name)
                        }) {
                            self.messages.remove(pos);
                        }
                        self.record_turn_tool_error(&name, &summary);
                    } else if let Some(ChatEntry::ToolCall { name: n, summary: s, is_error: err }) = self.messages.last_mut()
                        && *n == name
                    {
                        *s = summary;
                        *err = false;
                    } else {
                        self.messages.push(ChatEntry::ToolCall { name, summary, is_error: false });
                    }
                }
                WorkerEvent::AssistantReply(text) => {
                    let clean = sanitize_and_compact_reply(&text);
                    if !clean.is_empty() {
                        self.messages.push(ChatEntry::Assistant(clean));
                    }
                }
                WorkerEvent::TaskErrorLogged(mut entry) => {
                    if let Some(idx) = self.active_turn_error_idx
                        && let Some(prev) = self.error_logs.get(idx)
                    {
                        let mut merged_steps = prev.failed_steps.clone();
                        for step in entry.failed_steps {
                            if !merged_steps.iter().any(|s| s == &step) {
                                merged_steps.push(step);
                            }
                        }
                        entry.failed_steps = merged_steps;
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let _ = append_error_log_to_file(&self.error_log_file_path(), &entry);
                        }
                        self.error_logs[idx] = entry;
                        self.active_turn_error_persisted = true;
                        if !self.show_error_log && self.unread_error_count == 0 {
                            self.unread_error_count = 1;
                        }
                    } else {
                        self.record_error_log(entry);
                        self.active_turn_error_persisted = true;
                    }
                }
                WorkerEvent::Error(e) => {
                    self.running = false;
                    let eng = format_english_error(&e);
                    self.notify_error(eng.clone());
                    if !self.last_user_prompt.is_empty() {
                        let entry = AiErrorLogEntry {
                            timestamp: current_local_timestamp(),
                            sheet: if self.last_prompt_sheet.is_empty() { "Sheet1".into() } else { self.last_prompt_sheet.clone() },
                            backend: self.last_prompt_backend.clone(),
                            prompt: self.last_user_prompt.clone(),
                            failed_steps: vec![e],
                            reason: eng,
                        };
                        self.record_error_log(entry);
                    }
                }
                WorkerEvent::ConnectionLost { mode, reason } => {
                    self.running = false;
                    let eng_reason = format_english_error(&reason);
                    self.notify_error(format!("{eng_reason} — task stopped."));
                    if !self.last_user_prompt.is_empty() {
                        let entry = AiErrorLogEntry {
                            timestamp: current_local_timestamp(),
                            sheet: if self.last_prompt_sheet.is_empty() { "Sheet1".into() } else { self.last_prompt_sheet.clone() },
                            backend: self.last_prompt_backend.clone(),
                            prompt: self.last_user_prompt.clone(),
                            failed_steps: vec![reason],
                            reason: format!("{eng_reason} — connection was lost while running the task."),
                        };
                        self.record_error_log(entry);
                    }
                    self.disconnect_mode(mode, Some(eng_reason));
                    self.config_expanded = true;
                }
                WorkerEvent::VoiceResult { language, result } => {
                    self.voice_listening = false;
                    self.voice_transcribing = false;
                    self.voice_rx = None;
                    self.voice_stop_file = None;
                    match result {
                        Ok(transcript) if !transcript.trim().is_empty() => {
                            // Voice only fills the input box: the user reviews/edits, then presses
                            // Send or Enter themselves. Nothing is submitted automatically.
                            self.chat_input = merge_voice_transcript(&self.chat_input, &transcript);
                            self.voice_status = Some(format!("Voice added to the input box ({language}). Review it, then press Send."));
                            self.error_notification = None;
                        }
                        Ok(_) => {
                            self.notify_error("Voice input: no speech was recognized. Try again, speak clearly, and pause when finished.".to_string())
                        }
                        Err(error) => self.notify_error(format!("Voice input: {error}")),
                    }
                }
                WorkerEvent::VoiceDevices(result) => {
                    self.voice_devices_loading = false;
                    self.voice_devices_loaded = true;
                    self.voice_devices_rx = None;
                    match result {
                        Ok(devices) => {
                            if self.voice_device.is_some_and(|index| index >= devices.len()) {
                                self.voice_device = None;
                            }
                            self.voice_devices = devices;
                        }
                        Err(error) => self.notify_error(format!("Microphones: {error}")),
                    }
                }
                WorkerEvent::Finished => {
                    self.running = false;
                    if let Some(idx) = self.active_turn_error_idx.take()
                        && !self.active_turn_error_persisted
                        && let Some(entry) = self.error_logs.get_mut(idx)
                    {
                        entry.reason = "A tool step failed during execution; the AI agent recovered on retry.".into();
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let entry_clone = entry.clone();
                            let _ = append_error_log_to_file(&self.error_log_file_path(), &entry_clone);
                        }
                    }
                    self.active_turn_error_persisted = false;
                }
            }
        }
        ctx.request_repaint();
    }
}

/// Normalize any error message into clean, concise English without markdown `*` characters.
fn format_english_error(raw: &str) -> String {
    let clean = raw.replace('*', "").trim().to_string();
    if clean.is_empty() {
        return "An unexpected error occurred during processing.".to_string();
    }
    let lower = clean.to_ascii_lowercase();
    if lower.contains("no internet connection") {
        return "No internet connection detected. Please check your network and try again.".to_string();
    }
    if lower.contains("waktu tunggu habis") || lower.contains("timed out") || lower.contains("print timeout") {
        return "Request timed out while waiting for the AI model response. Please try again or switch models.".to_string();
    }
    if lower.contains("individual quota reached") || lower.contains("resource_exhausted") || lower.contains("insufficient_quota") {
        return "Model quota or rate limit reached for this account. Please select another model.".to_string();
    }
    if lower.contains("no table or data") {
        return "No table or data found on the active sheet to process.".to_string();
    }
    if lower.contains("has no numeric column") {
        return "The active table has no numeric columns available for chart visualization.".to_string();
    }
    clean
}

fn elide_text(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let kept: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{kept}…")
}

fn active_backend_summary(state: &AiAgentState) -> String {
    state.active_backend_label(state.active_chat_backend)
}

impl AiAgentState {
    fn active_backend_label(&self, mode: AgentMode) -> String {
        match mode {
            AgentMode::Api => {
                let m = self.model.split('/').next_back().unwrap_or(&self.model);
                format!("{} · {}", self.provider.label(), elide_text(m, 22))
            }
            AgentMode::Terminal => {
                let cmd = if self.cli_agent == CliAgent::Custom { self.custom_cli_cmd.as_str() } else { self.cli_agent.cmd_name() };
                format!("{cmd} · {}", elide_text(&self.cli_model, 22))
            }
            AgentMode::Ollama => {
                let m = if self.ollama_model.is_empty() { "local" } else { self.ollama_model.as_str() };
                format!("Local · {}", elide_text(m, 22))
            }
        }
    }
}

/// Render the minimalist AI Agent pane inside the right-hand task pane.
pub fn show(app: &mut SheetApp, ui: &mut Ui, ctx: &egui::Context) {
    let t = Tokens::get(ctx);
    ui.set_width(ui.available_width());
    app.ai_agent.ensure_error_logs_loaded();

    // Proactively scan local Ollama once so SLM users have their installed models ready immediately.
    if !app.ai_agent.ollama_scanned && !app.ai_agent.ollama_scanning && app.ai_agent.mode == AgentMode::Ollama {
        start_ollama_scan(&mut app.ai_agent, ctx.clone());
    }

    app.ai_agent.sync_active_backend();
    let connected = app.ai_agent.any_connected();

    if connected && !app.ai_agent.config_expanded {
        show_compact_connected_bar(app, ui, &t);
    } else {
        show_setup_drawer(app, ui, ctx, &t, connected);
    }

    if app.ai_agent.show_error_log {
        ui.add_space(6.0);
        show_error_log_view(app, ui, &t);
        return;
    }

    show_active_sheet_strip(app, ui, &t);

    if let Some(err_msg) = app.ai_agent.error_notification.clone() {
        ui.add_space(4.0);
        let mut dismiss = false;
        egui::Frame::NONE
            .fill(t.notice_warn_bg)
            .corner_radius(5.0)
            .inner_margin(egui::Margin::symmetric(8, 5))
            .stroke(Stroke::new(1.0, t.danger.gamma_multiply(0.55)))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("✕").on_hover_text("Dismiss").clicked() {
                            dismiss = true;
                        }
                        if ui.small_button("LogError").on_hover_text("Open AI Agent Error Log").clicked() {
                            app.ai_agent.show_error_log = true;
                            app.ai_agent.unread_error_count = 0;
                            dismiss = true;
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.add(egui::Label::new(RichText::new(err_msg).font(theme::ui_font(11.5)).color(t.text)).wrap());
                        });
                    });
                });
            });
        if dismiss {
            app.ai_agent.error_notification = None;
        }
    }

    ui.add_space(6.0);
    show_conversation(app, ui, ctx, &t, connected);
}

fn show_log_error_button(app: &mut SheetApp, ui: &mut Ui, t: &Tokens) {
    let count = app.ai_agent.error_logs.len();
    let unread = app.ai_agent.unread_error_count;
    let label = if count > 0 { format!("LogError ({count})") } else { "LogError".to_string() };
    let rich = if app.ai_agent.show_error_log {
        RichText::new(label).color(t.accent).strong()
    } else if unread > 0 {
        RichText::new(label).color(t.danger).strong()
    } else if count > 0 {
        RichText::new(label).color(t.text)
    } else {
        RichText::new(label).color(t.text_dim)
    };
    let hover = if unread > 0 {
        format!("{unread} new AI error(s) logged — click to open LogError (saved in ai_agent_error_log.txt)")
    } else {
        "View AI Agent error log and LLM failure reasons (saved in ai_agent_error_log.txt)".to_string()
    };
    let acc_name = if unread > 0 {
        format!("LogError, {unread} unread error{}", if unread == 1 { "" } else { "s" })
    } else {
        "LogError".to_string()
    };
    let resp = ui.add(egui::Button::new(rich).small()).on_hover_text(hover).accessible_name(acc_name);
    if unread > 0 && !app.ai_agent.show_error_log {
        let ping_center = resp.rect.right_top() + vec2(-1.5, 1.5);
        ui.painter().circle_filled(ping_center, 5.5, t.danger.gamma_multiply(0.32));
        ui.painter().circle(ping_center, 3.6, t.danger, Stroke::new(1.0, t.menu_bg));
    }
    if resp.clicked() {
        app.ai_agent.show_error_log = !app.ai_agent.show_error_log;
        if app.ai_agent.show_error_log {
            app.ai_agent.unread_error_count = 0;
        }
    }
}

/// Compact active-sheet indicator strip so the user always sees which sheet the AI is targeting.
/// Table indicators & rich semantic metadata are kept hidden for the LLM so the sheet stays clean.
fn show_active_sheet_strip(app: &mut SheetApp, ui: &mut Ui, t: &Tokens) {
    let Some(sheet_name) = app.session.active().and_then(|d| d.wb.active().map(|sh| sh.name.clone())) else {
        return;
    };
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("Sheet: {}", elide_text(&sheet_name, 28))).small().strong().color(t.text_dim))
            .on_hover_text(format!("Active sheet: {sheet_name}"));
    });
}

/// Dedicated AI Agent Error Log viewer (`LogError`): lists failed prompts, raw tool/backend errors,
/// and the LLM's explanation of why each task failed, synced with `ai_agent_error_log.txt`.
fn show_error_log_view(app: &mut SheetApp, ui: &mut Ui, t: &Tokens) {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Back").on_hover_text("Return to AI Agent chat").clicked() {
                app.ai_agent.show_error_log = false;
            }
            if !app.ai_agent.error_logs.is_empty() && ui.small_button("Clear").on_hover_text("Clear all AI error logs").clicked() {
                app.ai_agent.clear_error_logs();
            }
            #[cfg(not(target_arch = "wasm32"))]
            if ui.small_button("Open .txt").on_hover_text("Open ai_agent_error_log.txt in your text editor").clicked() {
                let path = ai_error_log_path();
                if let Err(err) = open_error_log_file(&path) {
                    app.ai_agent.notify_error(format!("Could not open error log file: {err}"));
                }
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("AI Error Log ({})", app.ai_agent.error_logs.len())).font(theme::ui_bold(12.5)).color(t.text));
            });
        });
    });

    #[cfg(not(target_arch = "wasm32"))]
    {
        let path_str = ai_error_log_path().display().to_string();
        ui.add(egui::Label::new(RichText::new(elide_text(&path_str, 52)).small().color(t.text_dim)).sense(egui::Sense::click()).wrap())
            .on_hover_text(format!("Error log file: {path_str} (click to copy path)"))
            .clicked()
            .then(|| {
                ui.ctx().copy_text(path_str);
                app.ai_agent.pending_toast = Some("Copied error log file path".into());
            });
    }

    ui.add_space(4.0);
    let log_h = ui.available_height().max(120.0);
    egui::ScrollArea::vertical().id_salt("ai_error_log_scroll").max_height(log_h).auto_shrink([false, false]).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if app.ai_agent.error_logs.is_empty() {
            ui.add_space(12.0);
            ui.add(
                egui::Label::new(
                    RichText::new("No AI errors logged yet. Any failed prompt and the LLM's explanation will be recorded in ai_agent_error_log.txt.")
                        .font(theme::ui_font(12.0))
                        .color(t.text_dim),
                )
                .wrap(),
            );
            return;
        }
        for entry in app.ai_agent.error_logs.iter().rev() {
            egui::Frame::NONE
                .fill(t.menu_bg)
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .stroke(Stroke::new(1.0, t.danger.gamma_multiply(0.45)))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(format!("{} · {} · {}", entry.timestamp, entry.sheet, elide_text(&entry.backend, 24)))
                            .small()
                            .color(t.text_dim),
                    );
                    ui.add_space(2.0);
                    ui.add(egui::Label::new(RichText::new(format!("Prompt: {}", entry.prompt)).font(theme::ui_bold(11.5)).color(t.text)).wrap());
                    for step in &entry.failed_steps {
                        ui.add(egui::Label::new(RichText::new(format!("✕ {step}")).font(theme::ui_font(11.0)).color(t.danger)).wrap());
                    }
                    if !entry.reason.trim().is_empty() {
                        ui.add_space(2.0);
                        ui.add(
                            egui::Label::new(RichText::new(format!("Reason: {}", entry.reason.trim())).font(theme::ui_font(11.5)).color(t.text))
                                .wrap(),
                        );
                    }
                });
            ui.add_space(6.0);
        }
    });
}

/// Single-line compact model bar shown once connected so the pane feels calm and spacious.
fn show_compact_connected_bar(app: &mut SheetApp, ui: &mut Ui, t: &Tokens) {
    let summary = active_backend_summary(&app.ai_agent);
    let connected_modes: Vec<AgentMode> =
        [AgentMode::Ollama, AgentMode::Api, AgentMode::Terminal].into_iter().filter(|&m| app.ai_agent.status_of(m).is_connected()).collect();

    egui::Frame::NONE.fill(t.menu_bg).corner_radius(6.0).inner_margin(egui::Margin::symmetric(8, 5)).stroke(Stroke::new(1.0, t.separator)).show(
        ui,
        |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Setup").on_hover_text("Change backend or model").clicked() {
                        app.ai_agent.mode = app.ai_agent.active_chat_backend;
                        app.ai_agent.config_expanded = true;
                        app.ai_agent.show_error_log = false;
                    }
                    show_log_error_button(app, ui, t);
                    if !app.ai_agent.messages.is_empty() && ui.small_button("Clear").on_hover_text("Clear conversation").clicked() {
                        app.ai_agent.messages.clear();
                        app.ai_agent.action_ledger.clear();
                        app.ai_agent.pending_sheet_events.clear();
                        app.ai_agent.reset_agy_session();
                        #[cfg(not(target_arch = "wasm32"))]
                        if app.ai_agent.cli_agent == CliAgent::Agy && app.ai_agent.cli_status.is_connected() {
                            prewarm_agy_session(&mut app.ai_agent);
                        }
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let (dot_rect, _) = ui.allocate_exact_size(vec2(9.0, 9.0), egui::Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 4.0, t.accent);
                        if connected_modes.len() > 1 {
                            let resp = ui
                                .add(egui::Button::new(RichText::new(elide_text(&summary, 18)).font(theme::ui_bold(12.0)).color(t.text)).frame(false))
                                .on_hover_text(format!("{summary} — click to switch connected model"));
                            if resp.clicked()
                                && let Some(pos) = connected_modes.iter().position(|&m| m == app.ai_agent.active_chat_backend)
                            {
                                app.ai_agent.active_chat_backend = connected_modes[(pos + 1) % connected_modes.len()];
                            }
                        } else {
                            ui.label(RichText::new(elide_text(&summary, 18)).font(theme::ui_bold(12.0)).color(t.text)).on_hover_text(summary);
                        }
                    });
                });
            });
        },
    );
}

/// Collapsible, uncluttered backend setup card.
fn show_setup_drawer(app: &mut SheetApp, ui: &mut Ui, ctx: &egui::Context, t: &Tokens, any_connected: bool) {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if any_connected && ui.small_button("Done").on_hover_text("Collapse setup").clicked() {
                app.ai_agent.config_expanded = false;
            }
            show_log_error_button(app, ui, t);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                for (mode, label) in [(AgentMode::Ollama, "Local"), (AgentMode::Api, "API Key"), (AgentMode::Terminal, "Terminal")] {
                    let selected = app.ai_agent.mode == mode;
                    let is_conn = app.ai_agent.status_of(mode).is_connected();
                    let pill_text = if is_conn { format!("● {label}") } else { label.to_string() };
                    let rich = if is_conn { RichText::new(pill_text).color(t.accent).strong() } else { RichText::new(pill_text) };
                    if ui.selectable_label(selected, rich).clicked() {
                        app.ai_agent.mode = mode;
                        if is_conn {
                            app.ai_agent.active_chat_backend = mode;
                        }
                        if mode == AgentMode::Ollama && !app.ai_agent.ollama_scanned && !app.ai_agent.ollama_scanning {
                            start_ollama_scan(&mut app.ai_agent, ctx.clone());
                        }
                    }
                }
            });
        });
    });
    ui.add_space(4.0);

    let viewed_mode = app.ai_agent.mode;
    egui::Frame::NONE.fill(t.menu_bg).corner_radius(6.0).inner_margin(8.0).stroke(Stroke::new(1.0, t.separator)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        match viewed_mode {
            AgentMode::Api => show_api_config(app, ui, ctx, t),
            AgentMode::Terminal => show_terminal_config(app, ui, ctx, t),
            AgentMode::Ollama => show_ollama_config(app, ui, ctx, t),
        }
    });
}

fn form_label(ui: &mut Ui, width: f32, text: &str, t: &Tokens) {
    ui.allocate_ui_with_layout(vec2(width, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.label(RichText::new(text).color(t.text_dim));
    });
}

/// Minimal Cloud LLM API setup: Provider, API Key, Model, Connect.
fn show_api_config(app: &mut SheetApp, ui: &mut Ui, ctx: &egui::Context, t: &Tokens) {
    let label_w = 54.0;
    ui.horizontal(|ui| {
        form_label(ui, label_w, "Provider", t);
        let current = app.ai_agent.provider;
        let combo_w = (ui.available_width() - 4.0).max(90.0);
        egui::ComboBox::from_id_salt("ai_provider_combo")
            .selected_text(elide_text(current.label(), 26))
            .width(combo_w)
            .show_ui(ui, |ui| {
                for &provider in ApiProvider::ALL {
                    if ui.selectable_label(provider == current, provider.label()).clicked() {
                        app.ai_agent.set_provider(provider);
                    }
                }
            })
            .response
            .accessible_name("Provider");
    });

    if app.ai_agent.provider == ApiProvider::Custom {
        ui.horizontal(|ui| {
            form_label(ui, label_w, "URL", t);
            ui.add(
                egui::TextEdit::singleline(&mut app.ai_agent.base_url).hint_text("https://your-endpoint.com/v1").desired_width(ui.available_width()),
            );
        });
    }

    let mut connect_on_enter = false;
    ui.horizontal(|ui| {
        form_label(ui, label_w, "API Key", t);
        let show_key = app.ai_agent.show_api_key;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(if show_key { "Hide" } else { "Show" }).clicked() {
                app.ai_agent.show_api_key = !app.ai_agent.show_api_key;
            }
            let response = ui.add(
                egui::TextEdit::singleline(&mut app.ai_agent.api_key).password(!show_key).hint_text("sk-...").desired_width(ui.available_width()),
            );
            if response.changed() && matches!(app.ai_agent.api_status, ConnStatus::Failed(_)) {
                app.ai_agent.api_status = ConnStatus::Disconnected;
            }
            if response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !app.ai_agent.api_key.trim().is_empty() {
                connect_on_enter = true;
            }
        });
    });

    ui.horizontal(|ui| {
        form_label(ui, label_w, "Model", t);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button(if app.ai_agent.show_custom_api_model { "List" } else { "Type" })
                .on_hover_text("Toggle between model dropdown and custom model ID")
                .clicked()
            {
                app.ai_agent.show_custom_api_model = !app.ai_agent.show_custom_api_model;
            }
            let scanning = app.ai_agent.api_models_scanning;
            if !app.ai_agent.show_custom_api_model
                && ui.add_enabled(!scanning, egui::Button::new("↻").small()).on_hover_text("Load models from provider").clicked()
            {
                start_api_model_scan(&mut app.ai_agent, ctx.clone());
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                if app.ai_agent.show_custom_api_model {
                    ui.add(
                        egui::TextEdit::singleline(&mut app.ai_agent.model)
                            .hint_text("Model ID (e.g. deepseek-chat)")
                            .desired_width(ui.available_width()),
                    );
                } else {
                    let selected = if app.ai_agent.model.is_empty() { "(select)".to_string() } else { elide_text(&app.ai_agent.model, 24) };
                    let combo_w = (ui.available_width() - 4.0).max(80.0);
                    egui::ComboBox::from_id_salt("ai_api_model_combo")
                        .selected_text(selected)
                        .width(combo_w)
                        .show_ui(ui, |ui| {
                            let models = app.ai_agent.api_models.clone();
                            for model in models {
                                if ui.selectable_label(app.ai_agent.model == model, model.as_str()).clicked() {
                                    app.ai_agent.select_api_model(model);
                                }
                            }
                        })
                        .response
                        .accessible_name("Model");
                }
            });
        });
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let is_connecting = app.ai_agent.api_status.is_connecting();
        let is_connected = app.ai_agent.api_status.is_connected();
        let btn = if is_connecting {
            "Connecting…"
        } else if is_connected {
            "Reconnect"
        } else {
            "Connect"
        };
        if ui.add_enabled(!is_connecting, egui::Button::new(btn)).clicked() || connect_on_enter {
            start_api_verify(&mut app.ai_agent, ctx.clone());
        }
        if (is_connected || is_connecting) && ui.small_button("Disconnect").clicked() {
            app.ai_agent.disconnect_mode(AgentMode::Api, None);
        }
        show_inline_status(app.ai_agent.status_of(AgentMode::Api), ui, t);
    });
}

/// Minimal Terminal CLI agent setup: Agent, Model, instant Connect.
fn show_terminal_config(app: &mut SheetApp, ui: &mut Ui, ctx: &egui::Context, t: &Tokens) {
    let label_w = 54.0;
    ui.horizontal(|ui| {
        form_label(ui, label_w, "Agent", t);
        let current = app.ai_agent.cli_agent;
        let combo_w = (ui.available_width() - 4.0).max(90.0);
        egui::ComboBox::from_id_salt("ai_cli_combo")
            .selected_text(elide_text(current.label(), 26))
            .width(combo_w)
            .show_ui(ui, |ui| {
                for &agent in CliAgent::ALL {
                    if ui.selectable_label(agent == current, agent.label()).clicked() && agent != current {
                        app.ai_agent.set_cli_agent(agent);
                    }
                }
            })
            .response
            .accessible_name("CLI agent");
    });

    if app.ai_agent.cli_agent == CliAgent::Custom {
        ui.horizontal(|ui| {
            form_label(ui, label_w, "Cmd", t);
            ui.add(egui::TextEdit::singleline(&mut app.ai_agent.custom_cli_cmd).hint_text("e.g. agy, claude").desired_width(ui.available_width()));
        });
    }

    let selected_badge = app
        .ai_agent
        .cli_models
        .iter()
        .find(|model| model.id == app.ai_agent.cli_model)
        .map(CliModelInfo::badge_label)
        .unwrap_or_else(|| app.ai_agent.cli_model.clone());

    let mut model_changed_to: Option<String> = None;
    ui.horizontal(|ui| {
        form_label(ui, label_w, "Model", t);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let scanning = app.ai_agent.cli_scanning_models;
            let refresh_lbl = if scanning { "…" } else { "↻" };
            if ui.add_enabled(!scanning, egui::Button::new(refresh_lbl).small()).on_hover_text("Refresh available CLI models").clicked() {
                start_cli_refresh_models(&mut app.ai_agent, ctx.clone());
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let combo_w = (ui.available_width() - 4.0).max(80.0);
                egui::ComboBox::from_id_salt("ai_cli_model_combo")
                    .selected_text(elide_text(&selected_badge, 24))
                    .width(combo_w)
                    .show_ui(ui, |ui| {
                        let models = app.ai_agent.cli_models.clone();
                        for item in models {
                            let is_selected = app.ai_agent.cli_model == item.id;
                            let label = match &item.access {
                                CliModelAccess::Usable => RichText::new(item.badge_label()).color(t.accent),
                                CliModelAccess::Unavailable(_) => RichText::new(item.badge_label()).color(t.danger),
                                CliModelAccess::Unknown => RichText::new(item.badge_label()),
                            };
                            let resp = ui.selectable_label(is_selected, label);
                            let resp = if let CliModelAccess::Unavailable(reason) = &item.access {
                                resp.on_hover_text(format!("Unavailable: {reason}"))
                            } else {
                                resp
                            };
                            if resp.clicked() && !is_selected {
                                model_changed_to = Some(item.id.clone());
                            }
                        }
                    })
                    .response
                    .accessible_name("Model");
            });
        });
    });

    if let Some(new_model) = model_changed_to {
        app.ai_agent.cli_model = new_model;
        if app.ai_agent.cli_status.is_connected() {
            let cmd = if app.ai_agent.cli_agent == CliAgent::Custom {
                app.ai_agent.custom_cli_cmd.clone()
            } else {
                app.ai_agent.cli_agent.cmd_name().to_string()
            };
            app.ai_agent.cli_status = ConnStatus::Connected(format!("{cmd} ({})", app.ai_agent.cli_model));
            app.ai_agent.reset_agy_session();
            #[cfg(not(target_arch = "wasm32"))]
            if app.ai_agent.cli_agent == CliAgent::Agy {
                prewarm_agy_session(&mut app.ai_agent);
            }
        }
    }

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let is_connecting = app.ai_agent.cli_status.is_connecting();
        let is_connected = app.ai_agent.cli_status.is_connected();
        let btn = if is_connecting {
            "Checking…"
        } else if is_connected {
            "Reconnect"
        } else {
            "Connect"
        };
        if ui.add_enabled(!is_connecting, egui::Button::new(btn)).clicked() {
            start_cli_verify(&mut app.ai_agent, ctx.clone());
        }
        if (is_connected || is_connecting) && ui.small_button("Disconnect").clicked() {
            app.ai_agent.disconnect_mode(AgentMode::Terminal, None);
        }
        show_inline_status(app.ai_agent.status_of(AgentMode::Terminal), ui, t);
    });
}

/// Minimal Local SLM / Ollama setup: Model picker (auto-scanned), optional URL toggle, Connect.
fn show_ollama_config(app: &mut SheetApp, ui: &mut Ui, ctx: &egui::Context, t: &Tokens) {
    let label_w = 54.0;
    ui.horizontal(|ui| {
        form_label(ui, label_w, "Model", t);
        let has_models = !app.ai_agent.ollama_models.is_empty();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("URL").on_hover_text("Configure custom local Ollama/OpenAI URL").clicked() {
                app.ai_agent.show_ollama_url = !app.ai_agent.show_ollama_url;
            }
            if ui.add_enabled(!app.ai_agent.ollama_scanning, egui::Button::new("↻").small()).on_hover_text("Scan local Ollama models").clicked() {
                start_ollama_scan(&mut app.ai_agent, ctx.clone());
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let selected_text = if app.ai_agent.ollama_scanning {
                    "Scanning…".to_string()
                } else if has_models {
                    elide_text(&app.ai_agent.ollama_model, 22)
                } else {
                    "(no local models)".to_string()
                };
                let combo_w = (ui.available_width() - 4.0).max(80.0);
                let mut picked_model: Option<String> = None;
                ui.add_enabled_ui(has_models && !app.ai_agent.ollama_scanning, |ui| {
                    egui::ComboBox::from_id_salt("ai_ollama_model_combo")
                        .selected_text(selected_text)
                        .width(combo_w)
                        .show_ui(ui, |ui| {
                            let models = app.ai_agent.ollama_models.clone();
                            for model in models {
                                if ui.selectable_label(app.ai_agent.ollama_model == model, &model).clicked() {
                                    picked_model = Some(model);
                                }
                            }
                        })
                        .response
                        .accessible_name("Installed model");
                });
                if let Some(m) = picked_model {
                    app.ai_agent.ollama_model = m.clone();
                    if app.ai_agent.ollama_status.is_connected() {
                        app.ai_agent.ollama_status = ConnStatus::Connected(format!("Ollama ({m})"));
                    }
                }
            });
        });
    });

    if app.ai_agent.show_ollama_url {
        ui.horizontal(|ui| {
            form_label(ui, label_w, "Server", t);
            ui.add(egui::TextEdit::singleline(&mut app.ai_agent.ollama_url).hint_text("http://127.0.0.1:11434").desired_width(ui.available_width()));
        });
    }

    if app.ai_agent.ollama_scanned && app.ai_agent.ollama_models.is_empty() && !app.ai_agent.ollama_scanning {
        let hint = app.ai_agent.ollama_scan_error.as_deref().unwrap_or("Run `ollama pull qwen2.5:3b` in a terminal, then click ↻.");
        ui.add(egui::Label::new(RichText::new(elide_text(hint, 90)).small().color(t.text_dim)).wrap());
    }

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let is_connecting = app.ai_agent.ollama_status.is_connecting();
        let is_connected = app.ai_agent.ollama_status.is_connected();
        let can_connect = !is_connecting && !app.ai_agent.ollama_models.is_empty();
        let btn = if is_connecting {
            "Connecting…"
        } else if is_connected {
            "Use Local"
        } else {
            "Connect"
        };
        if ui.add_enabled(can_connect, egui::Button::new(btn)).clicked() {
            if is_connected {
                app.ai_agent.active_chat_backend = AgentMode::Ollama;
                app.ai_agent.config_expanded = false;
            } else {
                start_ollama_verify(&mut app.ai_agent, ctx.clone());
            }
        }
        if (is_connected || is_connecting) && ui.small_button("Disconnect").clicked() {
            app.ai_agent.disconnect_mode(AgentMode::Ollama, None);
        }
        show_inline_status(app.ai_agent.status_of(AgentMode::Ollama), ui, t);
    });
}

fn show_inline_status(status: &ConnStatus, ui: &mut Ui, t: &Tokens) {
    let (color, label) = match status {
        ConnStatus::Disconnected => (t.text_dim, "Offline"),
        ConnStatus::Connecting => (t.notice_warn_border, "Checking…"),
        ConnStatus::Connected(_) => (t.accent, "● Ready"),
        ConnStatus::Failed(_) => (t.danger, "Failed"),
    };
    ui.label(RichText::new(label).small().color(color));
}

const CHAT_INPUT_ID: &str = "gridcraft.ai_chat_input";

/// Conversation stream + pinned minimalist prompt bar.
fn show_conversation(app: &mut SheetApp, ui: &mut Ui, ctx: &egui::Context, t: &Tokens, connected: bool) {
    let input_id = egui::Id::unique(CHAT_INPUT_ID);
    let voice_banner_h =
        if app.ai_agent.voice_listening || app.ai_agent.voice_transcribing || app.ai_agent.voice_status.is_some() { 22.0 } else { 0.0 };
    let input_area_h = 54.0 + voice_banner_h;
    let stream_h = (ui.available_height() - input_area_h).max(96.0);

    egui::ScrollArea::vertical().id_salt("ai_history_scroll").max_height(stream_h).auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if app.ai_agent.messages.is_empty() {
            ui.add_space(10.0);
            ui.add(
                egui::Label::new(
                    RichText::new(if connected {
                        "Describe what you want on this sheet."
                    } else {
                        "Connect a local SLM, API key, or CLI agent above to start."
                    })
                    .font(theme::ui_font(12.0))
                    .color(t.text_dim),
                )
                .wrap(),
            );
            if connected {
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    for (chip, draft) in [
                        ("Sales report", "Create a sales report with 10 products, formulas, and totals"),
                        ("Tidy layout", "Clean up column widths, number formats, and table layout"),
                        ("Add chart", "Create a comparison column chart from this table"),
                    ] {
                        if ui.small_button(chip).on_hover_text(draft).clicked() {
                            app.ai_agent.chat_input = draft.to_string();
                            ctx.memory_mut(|m| m.request_focus(input_id));
                        }
                    }
                });
            }
            return;
        }

        for entry in &app.ai_agent.messages {
            match entry {
                ChatEntry::User(message) => {
                    egui::Frame::NONE.fill(t.accent_soft).corner_radius(6.0).inner_margin(egui::Margin::symmetric(8, 6)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add(egui::Label::new(RichText::new(message).font(theme::ui_font(12.0)).color(t.text)).wrap());
                    });
                    ui.add_space(4.0);
                }
                ChatEntry::Assistant(message) => {
                    egui::Frame::NONE
                        .fill(t.menu_bg)
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .stroke(Stroke::new(1.0, t.separator))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            render_clean_assistant_message(ui, message, t);
                        });
                    ui.add_space(4.0);
                }
                ChatEntry::ToolCall { name: _, summary, is_error } => {
                    if *is_error {
                        continue;
                    }
                    let clean_summary = summary.replace('*', "");
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("✓").small().strong().color(t.accent));
                        ui.add(egui::Label::new(RichText::new(clean_summary).font(theme::ui_font(11.0)).color(t.text_dim)).wrap());
                    });
                    ui.add_space(2.0);
                }
                ChatEntry::System(message) => {
                    ui.add(egui::Label::new(RichText::new(message).small().italics().color(t.text_dim)).wrap());
                    ui.add_space(2.0);
                }
            }
        }
        if app.ai_agent.running {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new("Working…").small().color(t.text_dim));
            });
        }
    });

    ui.add_space(4.0);

    if app.ai_agent.voice_transcribing {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Transcribing speech…").small().color(t.text_dim));
        });
    } else if app.ai_agent.voice_listening {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Listening… click mic to finish").small().color(t.danger));
        });
    } else if let Some(status) = &app.ai_agent.voice_status {
        ui.label(RichText::new(elide_text(status, 48)).small().color(t.text_dim));
    }

    let mut trigger_send = false;
    egui::Frame::NONE.fill(t.input_bg).corner_radius(6.0).inner_margin(egui::Margin::symmetric(6, 5)).stroke(Stroke::new(1.0, t.input_border)).show(
        ui,
        |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if app.ai_agent.running {
                        if ui.button("Stop").on_hover_text("Stop active task").clicked() {
                            app.ai_agent.cancel_task();
                        }
                    } else {
                        let can_send = connected && !app.ai_agent.chat_input.trim().is_empty();
                        if ui.add_enabled(can_send, egui::Button::new("Send")).clicked() {
                            trigger_send = true;
                        }
                    }

                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let listening = app.ai_agent.voice_listening;
                        let transcribing = app.ai_agent.voice_transcribing;
                        let mic_color = if listening { t.danger } else { t.text_dim };
                        let (rect, resp) = ui.allocate_exact_size(vec2(26.0, 26.0), egui::Sense::click());
                        if resp.hovered() && !transcribing {
                            ui.painter().rect_filled(rect, 4.0, t.hover);
                        }
                        crate::icons::paint(ui.painter(), rect.shrink(5.0), Icon::Mic, mic_color);
                        let resp = resp.on_hover_text(if listening { "Stop recording" } else { "Voice input (right-click to select microphone)" });
                        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Voice input"));
                        if resp.clicked() && !transcribing {
                            app.ai_agent.voice_status = None;
                            if listening {
                                app.ai_agent.stop_voice_input();
                            } else {
                                app.ai_agent.start_voice_input(ctx.clone());
                            }
                        }
                        resp.context_menu(|ui| {
                            if !app.ai_agent.voice_devices_loaded && !app.ai_agent.voice_devices_loading {
                                app.ai_agent.refresh_voice_devices(ctx.clone());
                            }
                            ui.label(RichText::new("Microphone").small().color(t.text_dim));
                            if ui.selectable_label(app.ai_agent.voice_device.is_none(), "Default microphone").clicked() {
                                app.ai_agent.voice_device = None;
                                ui.close();
                            }
                            for (index, name) in app.ai_agent.voice_devices.clone().into_iter().enumerate() {
                                if ui.selectable_label(app.ai_agent.voice_device == Some(index), &name).clicked() {
                                    app.ai_agent.voice_device = Some(index);
                                    ui.close();
                                }
                            }
                            ui.separator();
                            if ui.button("Refresh microphones").clicked() {
                                app.ai_agent.voice_devices_loaded = false;
                                app.ai_agent.refresh_voice_devices(ctx.clone());
                            }
                        });
                    }

                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let hint = if connected { "Ask to build tables, formulas, charts…" } else { "Connect a model above…" };
                        let resp = ui.add_enabled(
                            connected,
                            egui::TextEdit::singleline(&mut app.ai_agent.chat_input)
                                .id(input_id)
                                .frame(egui::Frame::NONE)
                                .hint_text(hint)
                                .desired_width(ui.available_width()),
                        );
                        // In egui, `TextEdit::singleline` drops focus (`lost_focus() == true`) on the
                        // exact frame `Key::Enter` is pressed. Consume Enter, submit, and immediately
                        // re-focus the chat box so the grid never steals Enter and typing continues smoothly.
                        let enter_pressed =
                            (resp.lost_focus() || resp.has_focus()) && ui.input(|i| !i.modifiers.shift && i.key_pressed(egui::Key::Enter));
                        if enter_pressed && connected {
                            ui.input_mut(|i| {
                                i.events.retain(|e| !matches!(e, egui::Event::Key { key: egui::Key::Enter, .. }));
                            });
                            if !app.ai_agent.chat_input.trim().is_empty() && !app.ai_agent.running {
                                trigger_send = true;
                            }
                            resp.request_focus();
                        }
                    });
                });
            });
        },
    );

    if trigger_send {
        app.ai_agent.voice_status = None;
        let prompt = app.ai_agent.chat_input.trim().to_string();
        app.ai_agent.chat_input.clear();
        ctx.memory_mut(|m| m.request_focus(input_id));
        send_chat_prompt(&mut app.ai_agent, prompt, ctx.clone());
    }
}

/// Sanitize and compact AI replies so there are ZERO raw `*` / markdown symbols or `<think>` monologues.
fn sanitize_and_compact_reply(raw: &str) -> String {
    let without_think = crate::ai_tools::strip_think_blocks(raw);
    let mut cleaned_lines: Vec<String> = Vec::new();
    let mut in_code_fence = false;

    for raw_line in without_think.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence {
            continue;
        }
        if trimmed.is_empty() {
            if cleaned_lines.last().is_some_and(|l| !l.is_empty()) {
                cleaned_lines.push(String::new());
            }
            continue;
        }
        // Skip markdown horizontal dividers (`---`, `***`, `___`)
        if trimmed.chars().all(|c| matches!(c, '-' | '*' | '_' | ' ')) && trimmed.len() >= 3 {
            continue;
        }

        // Detect bullet lines (`* item`, `- item`, `+ item`, `• item`) before stripping `*`
        let is_bullet = trimmed.starts_with("* ") || trimmed.starts_with("- ") || trimmed.starts_with("+ ") || trimmed.starts_with("• ");
        let body = if is_bullet { trimmed.trim_start_matches(['*', '-', '+', '•']).trim_start() } else { trimmed };

        // Strip all markdown `*`, `` ` ``, and leading `#` characters
        let no_hashes = body.trim_start_matches('#').trim_start();
        let no_stars: String = no_hashes.chars().filter(|&c| c != '*' && c != '`').collect();
        let final_line = no_stars.trim();
        if final_line.is_empty() {
            continue;
        }

        if is_bullet {
            cleaned_lines.push(format!("• {final_line}"));
        } else {
            cleaned_lines.push(final_line.to_string());
        }
    }

    while cleaned_lines.last().is_some_and(String::is_empty) {
        cleaned_lines.pop();
    }

    // Keep the output concise (max 10 non-empty lines) so the user is never overwhelmed by a wall of text
    let mut out_lines = Vec::new();
    let mut non_empty_count = 0usize;
    for l in cleaned_lines {
        if l.is_empty() {
            if non_empty_count > 0 && non_empty_count < 10 {
                out_lines.push(l);
            }
        } else {
            non_empty_count += 1;
            if non_empty_count <= 10 {
                out_lines.push(l);
            }
        }
    }
    while out_lines.last().is_some_and(String::is_empty) {
        out_lines.pop();
    }

    let joined = out_lines.join("\n");
    if joined.trim().is_empty() { "Done.".to_string() } else { joined }
}

/// Render an assistant message with clean native typography, structured bullets, bold labels, and zero `*` characters.
fn render_clean_assistant_message(ui: &mut Ui, raw_msg: &str, t: &Tokens) {
    let clean = sanitize_and_compact_reply(raw_msg);
    for line in clean.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            ui.add_space(3.0);
            continue;
        }

        if let Some(bullet_body) = trimmed.strip_prefix("• ") {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("•").strong().color(t.accent));
                render_key_value_line(ui, bullet_body, t);
            });
        } else if let Some((num_prefix, rest)) = split_numbered_prefix(trimmed) {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(num_prefix).strong().color(t.accent));
                render_key_value_line(ui, rest, t);
            });
        } else if trimmed.ends_with(':') && trimmed.chars().count() <= 60 {
            ui.label(RichText::new(trimmed).font(theme::ui_bold(12.5)).color(t.text));
        } else {
            render_key_value_line(ui, trimmed, t);
        }
    }
}

fn split_numbered_prefix(s: &str) -> Option<(&str, &str)> {
    let dot_pos = s.find(". ")?;
    if dot_pos == 0 || dot_pos > 3 {
        return None;
    }
    let prefix = &s[..dot_pos];
    if prefix.chars().all(|c| c.is_ascii_digit()) { Some((&s[..=dot_pos], s[dot_pos + 2..].trim_start())) } else { None }
}

fn render_key_value_line(ui: &mut Ui, text: &str, t: &Tokens) {
    let clean_text = text.replace('*', "");
    if let Some((left, right)) = clean_text.split_once(':') {
        let left_trim = left.trim();
        let right_trim = right.trim();
        if !left_trim.is_empty() && !right_trim.is_empty() && left_trim.chars().count() <= 38 && !left_trim.contains("http") {
            let mut job = egui::text::LayoutJob::default();
            job.append(&format!("{left_trim}: "), 0.0, egui::TextFormat { font_id: theme::ui_bold(12.0), color: t.text, ..Default::default() });
            job.append(right_trim, 0.0, egui::TextFormat { font_id: theme::ui_font(12.0), color: t.text, ..Default::default() });
            ui.label(job);
            return;
        }
    }
    ui.label(RichText::new(clean_text).font(theme::ui_font(12.0)).color(t.text));
}

// ============================================================================
// Network & Endpoint Reachability Checks
// ============================================================================

/// Rewrite a local endpoint URL to the loopback IP. Pure string handling, so it also compiles for
/// the web build (the connection tabs are shown there too, even though they cannot connect).
fn normalize_local_url(url: &str) -> String {
    url.replace("://localhost", "://127.0.0.1")
}

#[cfg(not(target_arch = "wasm32"))]
fn check_endpoint_reachable(url: &str) -> bool {
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;

    let norm = normalize_local_url(url);
    if let Some(host_port) = extract_host_port(&norm)
        && let Ok(addrs) = host_port.to_socket_addrs()
    {
        for addr in addrs {
            if TcpStream::connect_timeout(&addr, Duration::from_secs(2)).is_ok() {
                return true;
            }
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn check_internet_online(url_hint: Option<&str>) -> bool {
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    if let Some(u) = url_hint
        && check_endpoint_reachable(u)
    {
        return true;
    }
    let fallbacks: &[SocketAddr] = &[SocketAddr::from(([1, 1, 1, 1], 443)), SocketAddr::from(([8, 8, 8, 8], 53))];
    for addr in fallbacks {
        if TcpStream::connect_timeout(addr, Duration::from_secs(2)).is_ok() {
            return true;
        }
    }
    false
}

#[cfg(target_arch = "wasm32")]
fn check_internet_online(_url_hint: Option<&str>) -> bool {
    true
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_host_port(url: &str) -> Option<String> {
    let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://"))?;
    let default_port = if url.starts_with("https://") { 443 } else { 80 };
    let host_part = rest.split('/').next()?;
    if host_part.contains(':') { Some(host_part.to_string()) } else { Some(format!("{host_part}:{default_port}")) }
}

// ============================================================================
// Independent Verification & Model Discovery Workers
// ============================================================================

fn start_api_verify(state: &mut AiAgentState, ctx: egui::Context) {
    let key = state.api_key.trim().to_string();
    if key.is_empty() {
        let msg = "API key cannot be empty.";
        state.api_status = ConnStatus::Failed(msg.into());
        state.notify_error(msg);
        return;
    }
    let provider = state.provider;
    let base_url = if provider == ApiProvider::Custom {
        state.base_url.trim().trim_end_matches('/').to_string()
    } else {
        provider.default_base_url().to_string()
    };
    let preferred = state.model.trim().to_string();

    state.api_verify_cancel.store(true, Ordering::SeqCst);
    let cancel = Arc::new(AtomicBool::new(false));
    state.api_verify_cancel = Arc::clone(&cancel);
    state.api_status = ConnStatus::Connecting;
    state.error_notification = None;

    let (tx, rx) = channel();
    state.api_verify_rx = Some(rx);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("ai-verify-api".into()).spawn(move || {
            if !check_internet_online(Some(&base_url)) {
                let _ = tx.send(WorkerEvent::ConnResult {
                    mode: AgentMode::Api,
                    result: Err("No internet connection detected.".into()),
                    resolved_model: None,
                    models: None,
                });
                ctx.request_repaint();
                return;
            }
            let pick = if preferred.trim().is_empty() { None } else { Some(preferred.trim()) };
            let (res, resolved_model, models) = verify_api_connection_auto_model(provider, &base_url, &key, &cancel, pick);
            if !cancel.load(Ordering::SeqCst) {
                let _ = tx.send(WorkerEvent::ConnResult { mode: AgentMode::Api, result: res, resolved_model, models: Some(models) });
                ctx.request_repaint();
            }
        });
    }
}

/// Fetch the model list the API key can use (`GET {base_url}/models`) and merge it into the
/// dropdown, without connecting or changing the current model.
fn start_api_model_scan(state: &mut AiAgentState, ctx: egui::Context) {
    let provider = state.provider;
    let base_url = if provider == ApiProvider::Custom {
        state.base_url.trim().trim_end_matches('/').to_string()
    } else {
        provider.default_base_url().to_string()
    };
    let key = state.api_key.trim().to_string();
    if key.is_empty() {
        let msg = "Enter the API key first to load the provider's model list.";
        state.api_models_error = Some(msg.into());
        state.notify_error(msg);
        return;
    }

    state.api_models_cancel.store(true, Ordering::SeqCst);
    let cancel = Arc::new(AtomicBool::new(false));
    state.api_models_cancel = Arc::clone(&cancel);
    state.api_models_scanning = true;
    state.api_models_error = None;

    let (tx, rx) = channel();
    state.api_models_rx = Some(rx);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("ai-scan-api-models".into()).spawn(move || {
            if !check_internet_online(Some(&base_url)) {
                let _ = tx.send(WorkerEvent::ApiModelsListed { models: Vec::new(), error: Some("No internet connection detected.".into()) });
                ctx.request_repaint();
                return;
            }
            match fetch_api_models_list(provider, &base_url, &key, &cancel) {
                Ok(models) => {
                    let _ = tx.send(WorkerEvent::ApiModelsListed { models, error: None });
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::ApiModelsListed { models: Vec::new(), error: Some(e) });
                }
            }
            ctx.request_repaint();
        });
    }
}

/// Pure-Rust PATH lookup so Terminal Connect checks binary availability in <1ms without spawning
/// a subprocess or waiting 2-3s on `agy models`.
#[cfg(not(target_arch = "wasm32"))]
fn find_executable_on_path(program: &str) -> bool {
    let trimmed = program.trim();
    if trimmed.is_empty() {
        return false;
    }
    let direct = std::path::Path::new(trimmed);
    if direct.components().count() > 1 {
        return direct.is_file();
    }
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    #[cfg(windows)]
    let exts: &[&str] = &["", ".exe", ".cmd", ".bat"];
    #[cfg(not(windows))]
    let exts: &[&str] = &[""];
    for dir in std::env::split_paths(&path_var) {
        for ext in exts {
            let candidate = dir.join(format!("{trimmed}{ext}"));
            if candidate.is_file() {
                return true;
            }
        }
    }
    false
}

/// Spawn a background pre-warm thread for the persistent `agy --input-format stream-json` session
/// so its ~3s startup finishes silently while the user is typing their prompt.
#[cfg(not(target_arch = "wasm32"))]
fn prewarm_agy_session(state: &mut AiAgentState) {
    if state.cli_agent != CliAgent::Agy {
        return;
    }
    let cmd_str = state.cli_agent.cmd_name().to_string();
    let model = state.cli_model.trim().to_string();
    let effort = cli_effort_for_model(&model).to_string();
    let slot = Arc::clone(&state.agy_session);
    let warm_cancel = Arc::clone(&state.agy_warm_cancel);
    let _ = std::thread::Builder::new().name("ai-agy-prewarm".into()).spawn(move || {
        ensure_clean_agy_mcp_config();
        let Ok(mut guard) = slot.lock() else {
            return;
        };
        if warm_cancel.load(Ordering::SeqCst) {
            return;
        }
        let already_warm = guard.as_ref().is_some_and(|s| s.matches(&cmd_str, &model, &effort));
        if already_warm {
            return;
        }
        let work_dir = isolated_agent_workspace();
        if let Ok(session) = AgyStreamSession::spawn(&cmd_str, &model, &effort, work_dir.as_deref(), &warm_cancel) {
            *guard = Some(session);
        }
    });
}

fn start_cli_verify(state: &mut AiAgentState, ctx: egui::Context) {
    let cli = state.cli_agent;
    let cmd_str = if cli == CliAgent::Custom { state.custom_cli_cmd.trim().to_string() } else { cli.cmd_name().to_string() };
    if cmd_str.is_empty() {
        let msg = "CLI command cannot be empty.";
        state.cli_status = ConnStatus::Failed(msg.into());
        state.notify_error(msg);
        return;
    }
    let chosen_model = state.cli_model.trim().to_string();

    state.cli_verify_cancel.store(true, Ordering::SeqCst);
    let cancel = Arc::new(AtomicBool::new(false));
    state.cli_verify_cancel = Arc::clone(&cancel);
    state.error_notification = None;

    let (tx, rx) = channel();
    state.cli_verify_rx = Some(rx);

    #[cfg(not(target_arch = "wasm32"))]
    {
        if !find_executable_on_path(&cmd_str) {
            let msg = format!("CLI `{cmd_str}` was not found on PATH.");
            state.cli_status = ConnStatus::Failed(msg.clone());
            state.notify_error(msg);
            return;
        }

        // Instant Connect (<5ms): binary is installed, so unlock the chat box immediately and
        // collapse setup while model discovery & warm session startup run in the background!
        let info = format!("{cmd_str} ({chosen_model})");
        state.cli_status = ConnStatus::Connected(info);
        state.active_chat_backend = AgentMode::Terminal;
        state.config_expanded = false;

        if cli == CliAgent::Agy {
            state.reset_agy_session();
            prewarm_agy_session(state);
        }

        let _ = std::thread::Builder::new().name("ai-discover-cli-models".into()).spawn(move || {
            if cli == CliAgent::Agy {
                if let Some(discovered) = discover_agy_models(&cmd_str, &cancel) {
                    let _ = tx.send(WorkerEvent::CliModelsDiscovered { agent: cli, models: discovered });
                    ctx.request_repaint();
                }
            } else if cli == CliAgent::Codex
                && let Some(discovered) = discover_codex_models_from_disk()
            {
                let _ = tx.send(WorkerEvent::CliModelsDiscovered { agent: cli, models: discovered });
                ctx.request_repaint();
            }
        });
    }
}

/// Fast non-blocking refresh of available Terminal CLI models (`agy models` / `~/.codex/models_cache.json`).
/// Never locks `Connect`, never sets `cli_status = Connecting`, and always clears `cli_scanning_models`.
fn start_cli_refresh_models(state: &mut AiAgentState, ctx: egui::Context) {
    let cli = state.cli_agent;
    let cmd_str = if cli == CliAgent::Custom { state.custom_cli_cmd.trim().to_string() } else { cli.cmd_name().to_string() };
    if cmd_str.is_empty() {
        return;
    }

    state.cli_verify_cancel.store(true, Ordering::SeqCst);
    let cancel = Arc::new(AtomicBool::new(false));
    state.cli_verify_cancel = Arc::clone(&cancel);
    state.cli_scanning_models = true;
    state.error_notification = None;

    let (tx, rx) = channel();
    state.cli_verify_rx = Some(rx);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("ai-refresh-cli-models".into()).spawn(move || {
            if cli == CliAgent::Agy {
                ensure_clean_agy_mcp_config();
                if let Some(discovered) = discover_agy_models(&cmd_str, &cancel) {
                    let _ = tx.send(WorkerEvent::CliModelsDiscovered { agent: cli, models: discovered });
                }
            } else if cli == CliAgent::Codex
                && let Some(discovered) = discover_codex_models_from_disk()
            {
                let _ = tx.send(WorkerEvent::CliModelsDiscovered { agent: cli, models: discovered });
            }
            let _ = tx.send(WorkerEvent::CliScanFinished);
            ctx.request_repaint();
        });
    }
}

/// Scan installed Ollama models without connecting yet (or when Refresh/Scan is clicked).
fn start_ollama_scan(state: &mut AiAgentState, ctx: egui::Context) {
    let base_url = normalize_local_url(state.ollama_url.trim().trim_end_matches('/'));
    state.ollama_scanning = true;
    state.ollama_scan_error = None;

    let cancel = Arc::new(AtomicBool::new(false));
    state.ollama_verify_cancel = Arc::clone(&cancel);

    let (tx, rx) = channel();
    state.ollama_verify_rx = Some(rx);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("ai-scan-ollama".into()).spawn(move || {
            let (models, err) = discover_installed_ollama_models(&base_url, &cancel);
            if !cancel.load(Ordering::SeqCst) {
                let _ = tx.send(WorkerEvent::OllamaModelsScanned { models, error: err });
                ctx.request_repaint();
            }
        });
    }
}

fn start_ollama_verify(state: &mut AiAgentState, ctx: egui::Context) {
    let base_url = normalize_local_url(state.ollama_url.trim().trim_end_matches('/'));
    if base_url.is_empty() {
        let msg = "Ollama server URL cannot be empty.";
        state.ollama_status = ConnStatus::Failed(msg.into());
        state.notify_error(msg);
        return;
    }
    let chosen_model = state.ollama_model.trim().to_string();

    state.ollama_verify_cancel.store(true, Ordering::SeqCst);
    let cancel = Arc::new(AtomicBool::new(false));
    state.ollama_verify_cancel = Arc::clone(&cancel);
    state.ollama_status = ConnStatus::Connecting;
    state.error_notification = None;

    let (tx, rx) = channel();
    state.ollama_verify_rx = Some(rx);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("ai-verify-ollama".into()).spawn(move || {
            let (models, err) = discover_installed_ollama_models(&base_url, &cancel);
            if cancel.load(Ordering::SeqCst) {
                return;
            }
            if let Some(e) = err
                && models.is_empty()
            {
                let _ = tx.send(WorkerEvent::ConnResult { mode: AgentMode::Ollama, result: Err(e), resolved_model: None, models: Some(Vec::new()) });
                ctx.request_repaint();
                return;
            }
            if models.is_empty() {
                let _ = tx.send(WorkerEvent::ConnResult {
                    mode: AgentMode::Ollama,
                    result: Err("No models are installed in Ollama. Run `ollama pull llama3.2` in your terminal first.".into()),
                    resolved_model: None,
                    models: Some(Vec::new()),
                });
                ctx.request_repaint();
                return;
            }
            let active_model = if models.iter().any(|m| m == &chosen_model) { chosen_model } else { models[0].clone() };
            let _ = tx.send(WorkerEvent::ConnResult {
                mode: AgentMode::Ollama,
                result: Ok(format!("Ollama ({active_model} — {} installed)", models.len())),
                resolved_model: Some(active_model),
                models: Some(models),
            });
            ctx.request_repaint();
        });
    }
}

/// Detect installed models in Ollama using fast in-process HTTP (`GET /api/tags`), falling back to `ollama list` CLI only if needed.
#[cfg(not(target_arch = "wasm32"))]
fn discover_installed_ollama_models(base_url: &str, cancel: &AtomicBool) -> (Vec<String>, Option<String>) {
    let mut models = Vec::new();
    let mut api_err = None;
    let tags_url = format!("{base_url}/api/tags");

    let http_res = if tags_url.starts_with("http://") {
        local_http_request("GET", &tags_url, &[], None, cancel, 3)
    } else {
        let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
        run_process_cancellable_with_stdin(curl_bin, &["-sS", "--max-time", "5", &tags_url], None, None, cancel, true, 6)
    };

    match http_res {
        Ok(out) => {
            if let Ok(parsed) = serde_json::from_str::<Value>(&out)
                && let Some(arr) = parsed.get("models").and_then(Value::as_array)
            {
                for m in arr {
                    if let Some(name) = m.get("name").or_else(|| m.get("model")).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
                        && !models.iter().any(|x| x == name)
                    {
                        models.push(name.to_string());
                    }
                }
            }
        }
        Err(e) => api_err = Some(format!("Ollama server at {base_url} is not reachable ({e}).")),
    }

    // Only spawn `ollama list` CLI when `/api/tags` returned nothing.
    if models.is_empty()
        && let Ok(cli_out) = run_process_cancellable_with_stdin("ollama", &["list"], None, None, cancel, true, 4)
    {
        for line in cli_out.lines().skip(1) {
            if let Some(first_col) = line.split_whitespace().next() {
                let name = first_col.trim();
                if !name.is_empty() && !name.eq_ignore_ascii_case("NAME") && !models.iter().any(|x| x == name) {
                    models.push(name.to_string());
                }
            }
        }
        if !models.is_empty() {
            api_err = None;
        }
    }

    (models, api_err)
}

/// Verify the API key and resolve the model to use. Tries the user's pick first, then the models
/// the provider reports for this key, then the built-in candidates. Also returns the model list the
/// UI shows in its dropdown.
#[cfg(not(target_arch = "wasm32"))]
fn verify_api_connection_auto_model(
    provider: ApiProvider,
    base_url: &str,
    api_key: &str,
    cancel: &AtomicBool,
    preferred: Option<&str>,
) -> (Result<String, String>, Option<String>, Vec<String>) {
    let discovered = fetch_api_models_list(provider, base_url, api_key, cancel).unwrap_or_default();
    let candidates = build_api_candidate_order(preferred, &discovered, provider.candidate_models());
    let models = merge_api_models(discovered, provider.candidate_models());

    let endpoint = if provider == ApiProvider::Anthropic { format!("{base_url}/messages") } else { format!("{base_url}/chat/completions") };

    let mut last_err = String::from("Failed to verify API key.");

    for candidate in candidates.iter().take(3) {
        if cancel.load(Ordering::SeqCst) {
            return (Err("Verification cancelled.".into()), None, models);
        }
        let body = json!({
            "model": candidate,
            "max_tokens": 6,
            "messages": [{"role": "user", "content": "ping"}]
        });
        match http_post_json(&endpoint, provider, api_key, &body, cancel, false, 10) {
            Ok(resp) => {
                if let Some(err) = resp.get("error") {
                    let msg = err.get("message").and_then(Value::as_str).or_else(|| err.as_str()).unwrap_or("API error");
                    let lower = msg.to_ascii_lowercase();
                    // If the API key itself is invalid/unauthorized, stop immediately!
                    if lower.contains("invalid api key")
                        || lower.contains("incorrect api key")
                        || lower.contains("unauthorized")
                        || lower.contains("authentication")
                        || lower.contains("invalid x-api-key")
                        || lower.contains("insufficient_quota")
                        || lower.contains("insufficient balance")
                    {
                        return (Err(msg.to_string()), None, models);
                    }
                    last_err = msg.to_string();
                    continue;
                }
                if resp.get("choices").is_some() || resp.get("content").is_some() || resp.get("id").is_some() {
                    let actual_model = resp.get("model").and_then(Value::as_str).unwrap_or(candidate.as_str()).to_string();
                    return (Ok(format!("{} ({actual_model})", provider.label())), Some(candidate.clone()), models);
                }
            }
            Err(e) => {
                last_err = e;
            }
        }
    }

    (Err(last_err), None, models)
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_api_models_list(provider: ApiProvider, base_url: &str, api_key: &str, cancel: &AtomicBool) -> Result<Vec<String>, String> {
    let models_url = format!("{base_url}/models");
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut args: Vec<String> = vec!["-sS".into(), "--max-time".into(), "8".into(), models_url];
    if provider == ApiProvider::Anthropic {
        args.push("-H".into());
        args.push(format!("x-api-key: {api_key}"));
        args.push("-H".into());
        args.push("anthropic-version: 2023-06-01".into());
    } else if !api_key.is_empty() {
        args.push("-H".into());
        args.push(format!("Authorization: Bearer {api_key}"));
    }
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_process_cancellable_with_stdin(curl_bin, &arg_refs, None, None, cancel, false, 10)?;
    let val: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
    let ids = val
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(|item| item.get("id").and_then(Value::as_str)).map(str::to_string).collect::<Vec<_>>())
        .unwrap_or_default();
    Ok(filter_chat_models(ids))
}

/// Discover available models from `agy models`.
#[cfg(not(target_arch = "wasm32"))]
fn discover_agy_models(cmd_name: &str, cancel: &AtomicBool) -> Option<Vec<(String, String)>> {
    let out = run_process_cancellable_with_stdin(cmd_name, &["models"], None, None, cancel, true, 8).ok()?;
    let mut list = Vec::new();
    for line in out.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((id, name)) = trimmed.split_once('\t') {
            let id = id.trim().to_string();
            let name = name.trim().to_string();
            if !id.is_empty() {
                list.push((id, if name.is_empty() { "Model".into() } else { name }));
            }
        } else {
            let mut parts = trimmed.splitn(2, char::is_whitespace);
            if let Some(id) = parts.next() {
                let name = parts.next().unwrap_or(id).trim();
                list.push((id.to_string(), name.to_string()));
            }
        }
    }
    // Prioritize low-latency models at the top while keeping medium/high/xhigh options right below.
    list.sort_by_key(|(id, _)| {
        if id == "gemini-3.8-flash-low" {
            0
        } else if id.starts_with("gemini-3.8-flash") {
            1
        } else if id == "gemini-4-argon-low" {
            2
        } else if id == "gemini-4-carbon-low" {
            3
        } else if id == "gemini-4-neon-low" {
            4
        } else if id == "claude-sonnet-5-5-low" {
            5
        } else if id.ends_with("-low") {
            6
        } else if id.ends_with("-medium") {
            7
        } else {
            8
        }
    });
    if list.is_empty() { None } else { Some(list) }
}

/// Discover available Codex CLI models from `~/.codex/models_cache.json` and `~/.codex/config.toml`.
#[cfg(not(target_arch = "wasm32"))]
fn discover_codex_models_from_disk() -> Option<Vec<(String, String)>> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let codex_dir = std::path::PathBuf::from(home).join(".codex");
    let mut list: Vec<(String, String)> = Vec::new();

    // 1. Check active model in `~/.codex/config.toml`
    let cfg_path = codex_dir.join("config.toml");
    if let Ok(cfg_text) = std::fs::read_to_string(&cfg_path) {
        for line in cfg_text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("model") {
                let rest = rest.trim_start();
                if let Some(val_part) = rest.strip_prefix('=') {
                    let slug = val_part.trim().trim_matches('"').trim_matches('\'').trim();
                    if !slug.is_empty() {
                        list.push((slug.to_string(), format!("{} (Configured)", slug.to_uppercase())));
                    }
                }
            }
        }
    }

    // 2. Read `~/.codex/models_cache.json` for official listed models (`gpt-5.5`, `gpt-5.4-mini`, etc.)
    let cache_path = codex_dir.join("models_cache.json");
    if let Ok(raw) = std::fs::read_to_string(&cache_path)
        && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
        && let Some(models) = parsed.get("models").and_then(Value::as_array)
    {
        for m in models {
            let slug = m.get("slug").and_then(Value::as_str).unwrap_or("").trim();
            if slug.is_empty() {
                continue;
            }
            let vis = m.get("visibility").and_then(Value::as_str).unwrap_or("list");
            if vis == "hide" {
                continue;
            }
            let display = m.get("display_name").and_then(Value::as_str).unwrap_or(slug).trim();
            let desc = m.get("description").and_then(Value::as_str).unwrap_or("").trim();
            let label = if !desc.is_empty() { format!("{display} — {desc}") } else { display.to_string() };
            if let Some(existing) = list.iter_mut().find(|(id, _)| id == slug) {
                existing.1 = label;
            } else {
                list.push((slug.to_string(), label));
            }
        }
    }

    if list.is_empty() { None } else { Some(list) }
}

/// Inspect CLI stdout/stderr for model access errors, quota errors, or print timeouts even if exit code was 0.
#[cfg(not(target_arch = "wasm32"))]
fn detect_cli_output_error(output: &str) -> Option<String> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return Some("CLI agent returned an empty response.".into());
    }
    for line in trimmed.lines() {
        let l = line.trim();
        let lower = l.to_ascii_lowercase();
        if lower.starts_with("error:")
            || lower.starts_with("agy_error:")
            || lower.contains("individual quota reached")
            || lower.contains("resource_exhausted")
            || lower.contains("there's an issue with the selected model")
            || lower.contains("may not have access to it")
            || lower.contains("model is not supported")
            || lower.contains("not logged into")
            || lower.contains("print timeout after")
            || lower.contains("reconnecting... 3/5")
        {
            return Some(l.to_string());
        }
    }
    None
}

/// Ensure `~/.gemini/config/mcp_config.json` does not contain a hanging `unity-mcp` entry when Unity is not running.
#[cfg(not(target_arch = "wasm32"))]
fn ensure_clean_agy_mcp_config() {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    let Some(home_dir) = home.map(std::path::PathBuf::from) else {
        return;
    };
    let cfg_path = home_dir.join(".gemini").join("config").join("mcp_config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return;
    };
    let Ok(mut val) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    let Some(servers) = val.get_mut("mcpServers").and_then(Value::as_object_mut) else {
        return;
    };
    // Remove any disabled entries or `unity-mcp` entry that blocks `agy` print mode when Unity is closed.
    let keys_to_remove: Vec<String> = servers
        .iter()
        .filter_map(|(k, v)| {
            let is_disabled = v.get("disabled").and_then(Value::as_bool) == Some(true);
            let is_unity = k == "unity-mcp";
            if is_disabled || is_unity { Some(k.clone()) } else { None }
        })
        .collect();
    if !keys_to_remove.is_empty() {
        for k in keys_to_remove {
            servers.remove(&k);
        }
        if let Ok(updated) = serde_json::to_string_pretty(&val) {
            let _ = std::fs::write(&cfg_path, updated);
        }
    }
}

/// Return an isolated empty directory in `%TEMP%\gridcraft_ai_workspace` so CLI agents never scan
/// the 100k-line Rust repository or load repository-level `AGENTS.md` / `CLAUDE.md` files!
#[cfg(not(target_arch = "wasm32"))]
fn isolated_agent_workspace() -> Option<std::path::PathBuf> {
    let dir = std::env::temp_dir().join("gridcraft_ai_workspace");
    let _ = std::fs::create_dir_all(&dir);
    Some(dir)
}

// ============================================================================
// Persistent AI Agent Error Log (`ai_agent_error_log.txt`) & 2D Table Detector
// ============================================================================

const ERROR_LOG_SEPARATOR: &str = "============================================================";

fn current_local_timestamp() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
    }
    #[cfg(target_arch = "wasm32")]
    {
        "web".to_string()
    }
}

/// Persistent `.txt` path for the AI Agent's dedicated error log.
#[cfg(not(target_arch = "wasm32"))]
pub fn ai_error_log_path() -> std::path::PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_DATA_HOME"))
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local").join("share")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("GridCraft").join("ai_agent_error_log.txt")
}

/// Serialize one AI Agent error entry into a readable `.txt` block.
pub fn format_error_log_entry_txt(entry: &AiErrorLogEntry) -> String {
    let mut out = String::new();
    out.push_str(ERROR_LOG_SEPARATOR);
    out.push('\n');
    out.push_str(&format!("Timestamp : {}\n", entry.timestamp.replace('\n', " ")));
    out.push_str(&format!("Sheet     : {}\n", entry.sheet.replace('\n', " ")));
    out.push_str(&format!("Backend   : {}\n", entry.backend.replace('\n', " ")));
    out.push_str(&format!("Prompt    : {}\n", entry.prompt.replace('\n', " ")));
    out.push_str("Errors    :\n");
    if entry.failed_steps.is_empty() {
        out.push_str("  - (unspecified error)\n");
    } else {
        for err in &entry.failed_steps {
            out.push_str(&format!("  - {}\n", err.replace('\n', " ")));
        }
    }
    out.push_str("LLM Reason:\n");
    let reason = entry.reason.trim();
    if reason.is_empty() {
        out.push_str("  (no explanation returned)\n");
    } else {
        for line in reason.lines() {
            out.push_str("  ");
            out.push_str(line.trim());
            out.push('\n');
        }
    }
    out
}

/// Parse persisted `.txt` blocks back into `AiErrorLogEntry` items for the `LogError` viewer.
pub fn parse_error_log_txt(content: &str) -> Vec<AiErrorLogEntry> {
    let mut entries = Vec::new();
    for raw_block in content.split(ERROR_LOG_SEPARATOR) {
        let block = raw_block.trim();
        if block.is_empty() {
            continue;
        }
        let mut timestamp = String::new();
        let mut sheet = String::new();
        let mut backend = String::new();
        let mut prompt = String::new();
        let mut failed_steps: Vec<String> = Vec::new();
        let mut reason_lines: Vec<String> = Vec::new();
        let mut section = "";
        for line in block.lines() {
            if let Some(v) = line.strip_prefix("Timestamp :") {
                timestamp = v.trim().to_string();
                section = "";
            } else if let Some(v) = line.strip_prefix("Sheet     :") {
                sheet = v.trim().to_string();
                section = "";
            } else if let Some(v) = line.strip_prefix("Backend   :") {
                backend = v.trim().to_string();
                section = "";
            } else if let Some(v) = line.strip_prefix("Prompt    :") {
                prompt = v.trim().to_string();
                section = "";
            } else if line.starts_with("Errors    :") {
                section = "errors";
            } else if line.starts_with("LLM Reason:") {
                section = "reason";
            } else if section == "errors" {
                let item = line.trim().trim_start_matches('-').trim();
                if !item.is_empty() {
                    failed_steps.push(item.to_string());
                }
            } else if section == "reason" {
                let item = line.trim();
                if !item.is_empty() {
                    reason_lines.push(item.to_string());
                }
            }
        }
        if !prompt.is_empty() || !failed_steps.is_empty() || !reason_lines.is_empty() {
            entries.push(AiErrorLogEntry { timestamp, sheet, backend, prompt, failed_steps, reason: reason_lines.join("\n") });
        }
    }
    entries
}

#[cfg(not(target_arch = "wasm32"))]
fn append_error_log_to_file(path: &std::path::Path, entry: &AiErrorLogEntry) -> Result<(), String> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| e.to_string())?;
    let block = format_error_log_entry_txt(entry);
    file.write_all(block.as_bytes()).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn load_error_logs_from_file(path: &std::path::Path) -> Vec<AiErrorLogEntry> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut list = parse_error_log_txt(&raw);
    if list.len() > 200 {
        let excess = list.len() - 200;
        list.drain(..excess);
    }
    list
}

#[cfg(not(target_arch = "wasm32"))]
fn clear_error_log_file(path: &std::path::Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, "").map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn open_error_log_file(path: &std::path::Path) -> Result<(), String> {
    if !path.exists() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, "GridCraft AI Agent Error Log\n\nNo errors recorded yet.\n").map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let path_str = path.to_string_lossy().to_string();
        std::process::Command::new("cmd").args(["/C", "start", "", &path_str]).creation_flags(CREATE_NO_WINDOW).spawn().map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(path).spawn().map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open").arg(path).spawn().map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Detect all distinct tables on `sh` in 2D (separating both vertically stacked AND side-by-side
/// tables split by blank columns or blank rows) plus formal Excel tables.
/// Sorted in natural reading order (top-to-bottom, left-to-right) and indexed `Table 1`, `Table 2`, …
pub(crate) fn detect_sheet_table_indicators(sh: &gridcraft_engine::model::Sheet) -> Vec<SheetTableIndicator> {
    use std::collections::{HashSet, VecDeque};

    let cell_has_content =
        |r: u32, c: u32| -> bool { sh.cell(CellRef::new(r, c)).is_some_and(|cell| !cell.value.is_empty() || cell.formula.is_some()) };

    // Raw candidate: `(range, optional_name_or_title, formal_totals, is_formal)`
    let mut raw_tables: Vec<(RangeRef, Option<String>, bool, bool)> = Vec::new();
    for ft in &sh.tables {
        raw_tables.push((ft.range, Some(ft.name.clone()), ft.totals_row, true));
    }
    let formal_ranges: Vec<RangeRef> = sh.tables.iter().map(|ft| ft.range).collect();
    let in_formal = |r: u32, c: u32| formal_ranges.iter().any(|fr| fr.contains(CellRef::new(r, c)));

    // Collect non-empty cells outside formal tables (bounded so huge 100k-cell sheets stay instant).
    let mut populated: HashSet<(u32, u32)> = HashSet::new();
    let mut overflow = false;
    for (at, cell) in sh.cells.iter() {
        if (!cell.value.is_empty() || cell.formula.is_some()) && !in_formal(at.row, at.col) {
            populated.insert((at.row, at.col));
            if populated.len() > 16_000 {
                overflow = true;
                break;
            }
        }
    }

    if !overflow && !populated.is_empty() {
        let mut visited: HashSet<(u32, u32)> = HashSet::with_capacity(populated.len());
        let mut coords: Vec<(u32, u32)> = populated.iter().copied().collect();
        coords.sort_unstable();
        for start in coords {
            if !visited.insert(start) {
                continue;
            }
            let mut queue = VecDeque::new();
            queue.push_back(start);
            let (mut r0, mut r1, mut c0, mut c1) = (start.0, start.0, start.1, start.1);
            while let Some((r, c)) = queue.pop_front() {
                r0 = r0.min(r);
                r1 = r1.max(r);
                c0 = c0.min(c);
                c1 = c1.max(c);
                let neighbors = [r.checked_sub(1).map(|nr| (nr, c)), Some((r + 1, c)), c.checked_sub(1).map(|nc| (r, nc)), Some((r, c + 1))];
                for nb in neighbors.into_iter().flatten() {
                    if populated.contains(&nb) && visited.insert(nb) {
                        queue.push_back(nb);
                    }
                }
            }
            // Trim leading 1-cell title rows attached directly to the top of a table (e.g. `A3 = "Sales Q1"` above `A4:D15`).
            let mut title_hint: Option<String> = None;
            while r0 < r1 {
                let row_cells: Vec<u32> = (c0..=c1).filter(|&c| cell_has_content(r0, c)).collect();
                let next_cells = (c0..=c1).filter(|&c| cell_has_content(r0 + 1, c)).count();
                if row_cells.len() == 1 && next_cells >= 2 {
                    if title_hint.is_none()
                        && let Some(cell) = sh.cell(CellRef::new(r0, row_cells[0]))
                        && let gridcraft_engine::core::Value::Text(s) = &cell.value
                    {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() && trimmed.chars().count() <= 40 {
                            title_hint = Some(trimmed.to_string());
                        }
                    }
                    r0 += 1;
                } else {
                    break;
                }
            }
            // Also check for a standalone heading/title label above the table's top-left corner:
            // directly 1 row above, or separated by 1 blank spacer row (including Title + Subtitle + spacer).
            if title_hint.is_none() {
                let single_title_at = |row: u32| -> Option<String> {
                    let row_cols: Vec<u32> = (c0..=c1).filter(|&c| cell_has_content(row, c)).collect();
                    if row_cols.len() == 1
                        && row_cols[0] == c0
                        && let Some(cell) = sh.cell(CellRef::new(row, c0))
                        && let gridcraft_engine::core::Value::Text(s) = &cell.value
                    {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() && trimmed.chars().count() <= 48 {
                            return Some(trimmed.to_string());
                        }
                    }
                    None
                };
                if let Some(above1) = r0.checked_sub(1) {
                    if let Some(t1) = single_title_at(above1) {
                        // Prefer main title if `above1` is a subtitle right under a single-cell title on `above2`.
                        title_hint = above1.checked_sub(1).and_then(single_title_at).or(Some(t1));
                    } else if (c0..=c1).all(|c| !cell_has_content(above1, c))
                        && let Some(above2) = r0.checked_sub(2)
                        && let Some(t2) = single_title_at(above2)
                    {
                        title_hint = above2.checked_sub(1).and_then(single_title_at).or(Some(t2));
                    }
                }
            }
            if c1 > c0 && r1 > r0 {
                raw_tables.push((RangeRef::new(CellRef::new(r0, c0), CellRef::new(r1, c1)), title_hint, false, false));
            }
        }
    } else if overflow && let Some(used) = sh.used_range() {
        // Fallback for giant >16k-cell sheets: keep fast O(rows) scanning.
        let mut cur: Option<(u32, u32, u32, u32)> = None;
        for row in used.start.row..=used.end.row {
            let mut non_empty = Vec::new();
            for col in used.start.col..=used.end.col {
                if !in_formal(row, col) && cell_has_content(row, col) {
                    non_empty.push(col);
                }
            }
            if non_empty.len() >= 2 {
                let rc0 = non_empty.first().copied().unwrap_or(used.start.col);
                let rc1 = non_empty.last().copied().unwrap_or(used.end.col);
                match &mut cur {
                    Some((_, r1, c0, c1)) => {
                        *r1 = row;
                        *c0 = (*c0).min(rc0);
                        *c1 = (*c1).max(rc1);
                    }
                    None => cur = Some((row, row, rc0, rc1)),
                }
            } else if let Some((r0, r1, c0, c1)) = cur.take()
                && r1 > r0
            {
                raw_tables.push((RangeRef::new(CellRef::new(r0, c0), CellRef::new(r1, c1)), None, false, false));
            }
        }
        if let Some((r0, r1, c0, c1)) = cur.take()
            && r1 > r0
        {
            raw_tables.push((RangeRef::new(CellRef::new(r0, c0), CellRef::new(r1, c1)), None, false, false));
        }
    }

    // Natural reading order: top-to-bottom, left-to-right (so side-by-side tables at Row 4 are Table 1, Table 2).
    raw_tables.sort_by_key(|(r, _, _, _)| (r.start.row, r.start.col, r.end.row, r.end.col));

    raw_tables
        .into_iter()
        .enumerate()
        .map(|(i, (range, title_opt, formal_totals, is_formal))| {
            let index = i + 1;
            let mut text_headers = 0usize;
            let mut non_empty_top = 0usize;
            let mut headers = Vec::new();
            for col in range.start.col..=range.end.col {
                if let Some(cell) = sh.cell(CellRef::new(range.start.row, col)) {
                    match &cell.value {
                        gridcraft_engine::core::Value::Text(s) if !s.trim().is_empty() => {
                            text_headers += 1;
                            non_empty_top += 1;
                            headers.push(s.trim().to_string());
                        }
                        gridcraft_engine::core::Value::Empty if cell.formula.is_none() => {}
                        _ => {
                            non_empty_top += 1;
                            headers.push(cell.value.display());
                        }
                    }
                }
            }
            let has_header = range.height() >= 2 && text_headers > 0 && text_headers * 2 >= non_empty_top;
            let header_row = has_header.then_some(range.start.row);
            let data_start_row = if has_header { range.start.row + 1 } else { range.start.row };
            if !has_header {
                headers.clear();
            }

            let mut has_totals = formal_totals;
            if !has_totals && range.end.row > data_start_row {
                for col in range.start.col..=range.end.col {
                    if let Some(cell) = sh.cell(CellRef::new(range.end.row, col))
                        && let gridcraft_engine::core::Value::Text(s) = &cell.value
                    {
                        let low = s.trim().to_ascii_lowercase();
                        if matches!(low.as_str(), "total" | "subtotal" | "grand total" | "average" | "jumlah")
                            || low.starts_with("total ")
                            || low.starts_with("jumlah ")
                        {
                            has_totals = true;
                            break;
                        }
                    }
                }
            }
            let totals_row = (has_totals && range.end.row > data_start_row).then_some(range.end.row);
            let data_end_row = if totals_row.is_some() { range.end.row - 1 } else { range.end.row };

            let base_id = format!("Table {index}");
            let (name, display_label) = match title_opt {
                Some(t) if !t.trim().is_empty() && !t.eq_ignore_ascii_case(&base_id) => {
                    let clean_t = elide_text(&t, 20);
                    (t, format!("{base_id} · {clean_t}"))
                }
                _ => (base_id.clone(), base_id),
            };

            SheetTableIndicator { index, name, display_label, range, header_row, data_start_row, data_end_row, totals_row, headers, is_formal }
        })
        .collect()
}

fn send_chat_prompt(state: &mut AiAgentState, prompt: String, ctx: egui::Context) {
    state.sync_active_backend();
    let backend = state.active_chat_backend;
    let active_sheet_name = state.tracked_active_sheet.as_ref().map(|(_, n)| n.clone()).unwrap_or_else(|| "Sheet1".into());
    let backend_label = state.active_backend_label(backend);
    let sheet_events: Vec<String> = std::mem::take(&mut state.pending_sheet_events);

    state.last_user_prompt = prompt.clone();
    state.last_prompt_sheet = active_sheet_name.clone();
    state.last_prompt_backend = backend_label.clone();
    state.error_notification = None;
    state.show_error_log = false;
    state.active_turn_error_idx = None;
    state.active_turn_error_persisted = false;
    state.messages.push(ChatEntry::User(prompt.clone()));
    state.cancel_flag.store(true, Ordering::SeqCst);
    let cancel = Arc::new(AtomicBool::new(false));
    state.cancel_flag = Arc::clone(&cancel);
    state.running = true;

    let (tx, rx) = channel();
    state.worker_rx = Some(rx);

    let provider = state.provider;
    let base_url = if provider == ApiProvider::Custom {
        state.base_url.trim().trim_end_matches('/').to_string()
    } else {
        provider.default_base_url().to_string()
    };
    let api_key = state.api_key.trim().to_string();
    let model = state.model.trim().to_string();

    let cli_agent = state.cli_agent;
    let custom_cli = state.custom_cli_cmd.trim().to_string();
    let cli_model = state.cli_model.trim().to_string();

    let ollama_base = normalize_local_url(state.ollama_url.trim().trim_end_matches('/'));
    let ollama_model = state.ollama_model.trim().to_string();

    let control_tx = state.control_tx.clone();

    let history: Vec<(String, String)> = state
        .messages
        .iter()
        .filter_map(|m| match m {
            ChatEntry::User(u) => Some(("user".into(), u.clone())),
            ChatEntry::Assistant(a) => Some(("assistant".into(), a.clone())),
            _ => None,
        })
        .collect();

    #[cfg(not(target_arch = "wasm32"))]
    {
        let full_tool_access = state.full_tool_access;
        let include_command_catalog = state.include_command_catalog;
        let allow_ui_tools = state.allow_ui_tools;
        let agy_session = Arc::clone(&state.agy_session);
        let _ = std::thread::Builder::new().name("ai-chat-worker".into()).spawn(move || {
            match backend {
                AgentMode::Api => {
                    let api_is_local =
                        base_url.starts_with("http://127.0.0.1") || base_url.starts_with("http://localhost") || base_url.starts_with("http://[::1]");
                    if api_is_local && !check_endpoint_reachable(&base_url) {
                        let _ = tx.send(WorkerEvent::ConnectionLost {
                            mode: AgentMode::Api,
                            reason: format!("Local API server at {base_url} is unreachable"),
                        });
                        ctx.request_repaint();
                        return;
                    }
                    run_api_agent_loop(
                        AgentMode::Api,
                        provider,
                        &base_url,
                        &api_key,
                        &model,
                        history,
                        control_tx,
                        &tx,
                        &cancel,
                        &ctx,
                        api_is_local,
                        full_tool_access,
                        include_command_catalog,
                        allow_ui_tools,
                        &sheet_events,
                        &backend_label,
                    );
                }
                AgentMode::Ollama => {
                    if !check_endpoint_reachable(&ollama_base) {
                        let _ = tx.send(WorkerEvent::ConnectionLost {
                            mode: AgentMode::Ollama,
                            reason: format!("Ollama server at {ollama_base} is unreachable"),
                        });
                        ctx.request_repaint();
                        return;
                    }
                    let ollama_v1 = format!("{ollama_base}/v1");
                    run_api_agent_loop(
                        AgentMode::Ollama,
                        ApiProvider::Custom,
                        &ollama_v1,
                        "ollama",
                        &ollama_model,
                        history,
                        control_tx,
                        &tx,
                        &cancel,
                        &ctx,
                        true,
                        full_tool_access,
                        include_command_catalog,
                        allow_ui_tools,
                        &sheet_events,
                        &backend_label,
                    );
                }
                AgentMode::Terminal => {
                    let cmd = if cli_agent == CliAgent::Custom { custom_cli } else { cli_agent.cmd_name().to_string() };
                    run_cli_agent_turn(
                        cli_agent,
                        &cmd,
                        &cli_model,
                        &prompt,
                        &history,
                        control_tx,
                        agy_session,
                        &tx,
                        &cancel,
                        &ctx,
                        full_tool_access,
                        include_command_catalog,
                        allow_ui_tools,
                        &sheet_events,
                        &backend_label,
                    );
                }
            }
            let _ = tx.send(WorkerEvent::Finished);
            ctx.request_repaint();
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (
        prompt,
        ctx,
        backend,
        provider,
        base_url,
        api_key,
        model,
        cli_agent,
        custom_cli,
        cli_model,
        ollama_base,
        ollama_model,
        control_tx,
        history,
        active_sheet_name,
        backend_label,
        sheet_events,
    );
}

// ============================================================================
// In-Process MCP Tool Definitions, Live Grid/Table Context & Smart Chart Engine
// ============================================================================

const SYSTEM_PROMPT: &str = "You are the built-in AI Agent inside GridCraft, a Rust-native spreadsheet. \
Work on the open workbook using the provided tools. Follow the ROLE AND GROUND RULES above: execute work orders \
directly, answer workbook questions from live context or tool results, give 1-3 line answers to spreadsheet questions, \
and decline out-of-topic requests. Prefer semantic, range-optional tools (create_report for new reports/tables, \
layout_sheet to tidy existing sheets, sort_range/filter_range by column header name, insert_chart without guessing \
ranges) and always use '=' formulas for calculated values. Keep replies short plain text (1-3 lines, no asterisks, \
no markdown tables). Never fabricate command ids, values or results. \
If native function calling is unavailable, emit tool calls inside <gridcraft_tool>{\"name\":\"...\",\"arguments\":{...}}</gridcraft_tool>.";

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct ColStyleBlueprint {
    header_text: String,
    header_style: gridcraft_engine::model::Style,
    even_data_style: gridcraft_engine::model::Style,
    odd_data_style: gridcraft_engine::model::Style,
    totals_style: Option<gridcraft_engine::model::Style>,
    data_formula_template: Option<(u32, String)>,
    totals_label: Option<String>,
    totals_formula_fn: Option<String>,
    is_numeric_col: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct SecondaryTableSnapshot {
    range: RangeRef,
    headers: Vec<String>,
    data_rows: Vec<Vec<gridcraft_engine::core::Value>>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct TableStyleBlueprint {
    formal_table: Option<gridcraft_engine::model::Table>,
    orig_range: RangeRef,
    header_row: Option<u32>,
    data_start_row: u32,
    data_end_row: u32,
    totals_row: Option<u32>,
    data_row_size: Option<f32>,
    totals_row_size: Option<f32>,
    col_blueprints: Vec<ColStyleBlueprint>,
    sparkline_templates: Vec<(u32, u32, u32, gridcraft_engine::model::Sparkline)>,
    cond_format_templates: Vec<(u32, u32, gridcraft_engine::model::CondFormat)>,
    secondary_tables: Vec<SecondaryTableSnapshot>,
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_sheet_index_opt(wb: &gridcraft_engine::model::Workbook, sel: Option<&str>) -> Result<usize, String> {
    let Some(raw) = sel.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(wb.active_sheet());
    };
    let clean = raw.trim_matches('\'');
    if let Some(i) = wb.sheets.iter().position(|s| s.name.eq_ignore_ascii_case(clean)) {
        return Ok(i);
    }
    if let Ok(i) = clean.parse::<usize>()
        && i < wb.sheets.len()
    {
        return Ok(i);
    }
    let avail: Vec<&str> = wb.sheets.iter().map(|s| s.name.as_str()).collect();
    Err(format!("sheet `{clean}` not found. Available sheets: {}", avail.join(", ")))
}

/// Run an operation scoped to `target_sheet` (if given), inside a single optional Undo group, and
/// cleanly restore the user's currently viewed active sheet before returning to the UI loop!
#[cfg(not(target_arch = "wasm32"))]
fn run_scoped_on_app<F>(app: &mut SheetApp, target_sheet: Option<&str>, undo_label: Option<&str>, rollback_on_err: bool, f: F) -> Result<Value, String>
where
    F: FnOnce(&mut SheetApp, usize) -> Result<Value, String>,
{
    let (target_idx, orig_uid, switched) = {
        let doc = app.session.doc().map_err(|e| e.to_string())?;
        let orig_idx = doc.wb.active_sheet();
        let target_idx = resolve_sheet_index_opt(&doc.wb, target_sheet)?;
        let orig_uid = doc.wb.sheet(orig_idx).map(|s| s.uid);
        (target_idx, orig_uid, target_idx != orig_idx)
    };

    let group_token = undo_label.and_then(|lbl| app.session.group_begin(lbl).ok());
    if switched
        && let Ok(doc_mut) = app.session.doc_mut()
    {
        if group_token.is_some() {
            let _ = Arc::make_mut(&mut doc_mut.wb);
        }
        doc_mut.wb_switch_sheet(target_idx);
    }

    let res = f(app, target_idx);

    if switched
        && let Some(uid) = orig_uid
        && let Ok(doc_mut) = app.session.doc_mut()
        && let Some(restore_idx) = doc_mut.wb.sheets.iter().position(|s| s.uid == uid)
    {
        doc_mut.wb_switch_sheet(restore_idx);
    }

    if let Some(tok) = group_token {
        if res.is_err() && rollback_on_err {
            let _ = app.session.group_rollback(tok);
        } else {
            let _ = app.session.group_end(tok);
        }
    }
    res
}

/// Map natural style/color hints (e.g. `"green"`, `"biru"`, `"dark"`, `"TableStyleLight9"`) to a
/// real GridCraft gallery style ID, cycling cleanly to a visually distinct style when restyling without
/// changing into the exact same look already applied!
#[cfg(not(target_arch = "wasm32"))]
fn resolve_table_style_name(raw_opt: Option<&str>, cur_formal_style: Option<&str>, cur_header_color: Option<&str>) -> String {
    const GALLERY: &[&str] = &[
        "TableStyleMedium2",
        "TableStyleMedium4",
        "TableStyleMedium6",
        "TableStyleMedium3",
        "TableStyleLight9",
        "TableStyleMedium5",
        "TableStyleDark9",
        "TableStyleMedium7",
    ];
    let cur_fam_color = cur_header_color.unwrap_or("").to_ascii_lowercase();
    if let Some(raw) = raw_opt.map(str::trim).filter(|s| !s.is_empty()) {
        let low = raw.to_ascii_lowercase();
        let compact = low.replace([' ', '-', '_'], "");
        for prefix in ["light", "medium", "dark"] {
            if let Some(num_str) = compact.strip_prefix(&format!("tablestyle{prefix}")).or_else(|| compact.strip_prefix(prefix))
                && let Ok(n) = num_str.parse::<u32>()
                && n >= 1
            {
                let fam = match prefix {
                    "light" => "Light",
                    "dark" => "Dark",
                    _ => "Medium",
                };
                return format!("TableStyle{fam}{n}");
            }
        }
        if low.contains("hijau muda") || low.contains("lime") {
            return "TableStyleMedium7".into();
        }
        if low.contains("hijau") || low.contains("green") || low.contains("forest") {
            return "TableStyleMedium4".into();
        }
        if low.contains("ungu") || low.contains("purple") {
            return "TableStyleMedium6".into();
        }
        if low.contains("oranye") || low.contains("orange") || low.contains("jingga") || low.contains("amber") {
            return "TableStyleMedium3".into();
        }
        if low.contains("toska") || low.contains("cyan") || low.contains("teal") || low.contains("aqua") {
            return "TableStyleMedium5".into();
        }
        if low.contains("biru") || low.contains("blue") {
            return if cur_formal_style == Some("TableStyleMedium2") { "TableStyleMedium9".into() } else { "TableStyleMedium2".into() };
        }
        if low.contains("abu") || low.contains("gray") || low.contains("grey") || low.contains("slate") || low.contains("neutral") {
            return "TableStyleMedium1".into();
        }
        if low.contains("hitam") || low.contains("black") || low.contains("gelap") || low.contains("dark") {
            return if cur_formal_style == Some("TableStyleDark9") { "TableStyleDark2".into() } else { "TableStyleDark9".into() };
        }
        if low.contains("terang") || low.contains("light") || low.contains("minimal") || low.contains("clean") || low.contains("putih") {
            return if cur_formal_style == Some("TableStyleLight9") { "TableStyleLight11".into() } else { "TableStyleLight9".into() };
        }
    }

    for &candidate in GALLERY {
        if cur_formal_style == Some(candidate) {
            continue;
        }
        let collides_with_header = match candidate {
            "TableStyleMedium2" | "TableStyleLight9" => cur_fam_color.starts_with("blue") || cur_fam_color.starts_with("teal"),
            "TableStyleMedium4" | "TableStyleMedium7" => cur_fam_color.starts_with("green"),
            "TableStyleMedium6" => cur_fam_color.starts_with("purple"),
            "TableStyleMedium3" => cur_fam_color.starts_with("orange"),
            "TableStyleMedium5" => cur_fam_color.starts_with("teal") || cur_fam_color.starts_with("blue"),
            _ => false,
        };
        if !collides_with_header {
            return candidate.into();
        }
    }
    "TableStyleMedium4".into()
}

/// Remove manual cell-level fills, explicit font colors, and manual table-body borders inside
/// `range` on `sheet_idx` when re-styling to a `TableStyle*` gallery look, because GridCraft's
/// `table_cell_style` lets non-default cell fills/colors override `TableStyle*`.
/// Preserves number formats, alignment, wrap, indent, font family/size, and header/totals bolding.
#[cfg(not(target_arch = "wasm32"))]
fn clear_masking_table_cell_styles(app: &mut SheetApp, sheet_idx: usize, range: RangeRef) {
    use gridcraft_engine::model::{Borders, Color, Fill};
    let Ok(doc) = app.session.doc_mut() else {
        return;
    };
    let wb = Arc::make_mut(&mut doc.wb);
    let mut cell_updates = Vec::new();
    if let Some(sh) = wb.sheet(sheet_idx) {
        for r in range.start.row..=range.end.row {
            for c in range.start.col..=range.end.col {
                let at = CellRef::new(r, c);
                let sid = sh.style_id(at);
                if sid != gridcraft_engine::model::StyleId::DEFAULT {
                    cell_updates.push((at, sid));
                }
            }
        }
    }
    let mut cache = std::collections::HashMap::new();
    let mut new_cells = Vec::with_capacity(cell_updates.len());
    for (at, sid) in cell_updates {
        let new_sid = *cache.entry(sid).or_insert_with(|| {
            wb.styles.derive(sid, |st| {
                st.fill = Fill::default();
                st.font.color = Color::Auto;
                st.borders = Borders::default();
            })
        });
        new_cells.push((at, new_sid));
    }
    if let Some(sh_mut) = wb.sheet_mut(sheet_idx) {
        for (at, new_sid) in new_cells {
            sh_mut.set_style(at, new_sid);
        }
    }
}

/// Style, convert, or cycle the style of a targeted table on `sheet` (works even when the user is
/// currently viewing a different sheet, and when the table came from `create_report` / `copy_table`).
#[cfg(not(target_arch = "wasm32"))]
fn style_table_on_app(app: &mut SheetApp, params: &Value) -> Result<Value, String> {
    let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let tbl_sel = params.get("table").cloned().filter(|v| !v.is_null());
    let range_param = params.get("range").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let explicit_style = params.get("style").or_else(|| params.get("color")).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let explicit_name = params.get("name").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let header_opt = params.get("header").and_then(Value::as_bool);
    let force_restyle = params.get("restyle").and_then(Value::as_bool).unwrap_or(false);

    run_scoped_on_app(app, sheet_opt.as_deref(), Some("Table Style"), true, |app, target_idx| {
        let (sheet_name, target_range, formal_match, cur_header_color) = {
            let doc = app.session.doc().map_err(|e| e.to_string())?;
            let sh = doc.wb.sheet(target_idx).ok_or_else(|| "target sheet unavailable".to_string())?;
            let indicators = detect_sheet_table_indicators(sh);

            let chosen_ind = if let Some(ref sel) = tbl_sel {
                let found = resolve_table_selector(&doc.wb, sh, &app.ai_agent.table_provenance, sel).ok_or_else(|| {
                    let avail: Vec<String> = indicators.iter().map(|t| format!("{} ({})", t.display_label, t.range.a1())).collect();
                    format!("table `{sel}` not found on `{}`. Available: {}", sh.name, if avail.is_empty() { "none".into() } else { avail.join(", ") })
                })?;
                Some(found)
            } else if let Some(ref r_str) = range_param {
                let parsed = RangeRef::parse(split_sheet(r_str).1).ok_or_else(|| format!("invalid range `{r_str}`"))?;
                indicators.iter().find(|t| t.range == parsed || ranges_intersect(t.range, parsed)).cloned()
            } else {
                indicators.first().cloned()
            };

            let range = if let Some(ref r_str) = range_param
                && tbl_sel.is_none()
            {
                RangeRef::parse(split_sheet(r_str).1).ok_or_else(|| format!("invalid range `{r_str}`"))?
            } else if let Some(ref ind) = chosen_ind {
                ind.range
            } else if let Some(ft) = sh.tables.first() {
                ft.range
            } else if let Some(used) = sh.used_range() {
                used
            } else {
                return Err(format!("sheet `{}` is empty; no table to style", sh.name));
            };

            let formal = sh
                .tables
                .iter()
                .find(|ft| ft.range == range || ft.range.intersects(&range))
                .map(|ft| (ft.name.clone(), ft.style.clone(), ft.range));
            let hdr_color = chosen_ind.as_ref().and_then(|ind| table_header_color_label(&doc.wb, target_idx, sh, ind));
            (sh.name.clone(), range, formal, hdr_color)
        };

        let is_restyle = force_restyle || formal_match.is_some() || explicit_style.is_some();
        let target_style = if is_restyle {
            resolve_table_style_name(explicit_style.as_deref(), formal_match.as_ref().map(|(_, s, _)| s.as_str()), cur_header_color.as_deref())
        } else {
            explicit_style.clone().unwrap_or_else(|| "TableStyleMedium2".to_string())
        };

        if let Some((ft_name, _, ft_range)) = formal_match {
            if is_restyle {
                clear_masking_table_cell_styles(app, target_idx, ft_range);
            }
            app.run("table.style", json!({"table": ft_name, "style": target_style}))?;
            let final_name = if let Some(ref new_name) = explicit_name
                && !new_name.eq_ignore_ascii_case(&ft_name)
            {
                let _ = app.run("table.rename", json!({"table": ft_name, "name": new_name}));
                new_name.clone()
            } else {
                ft_name
            };
            if is_restyle
                && let Some(uid) = app.session.doc().ok().and_then(|d| d.wb.sheet(target_idx)).map(|s| s.uid.get())
            {
                app.ai_agent.table_blueprints.remove(&uid);
            }
            return Ok(json!({
                "sheet": sheet_name,
                "table": final_name,
                "range": ft_range.a1(),
                "style": target_style,
                "restyled": true,
            }));
        }

        if is_restyle {
            clear_masking_table_cell_styles(app, target_idx, target_range);
        }
        let mut p = json!({"range": target_range.a1(), "style": target_style, "header": header_opt.unwrap_or(true)});
        if let Some(ref n) = explicit_name {
            p["name"] = json!(n);
        }
        let mut res = app.run("home.formatAsTable", p)?;
        if is_restyle
            && let Some(uid) = app.session.doc().ok().and_then(|d| d.wb.sheet(target_idx)).map(|s| s.uid.get())
        {
            app.ai_agent.table_blueprints.remove(&uid);
        }
        if let Some(obj) = res.as_object_mut() {
            obj.insert("sheet".into(), json!(sheet_name));
            obj.insert("style".into(), json!(target_style));
            obj.insert("restyled".into(), json!(is_restyle));
        }
        Ok(res)
    })
}

/// Handle custom AI-specific control methods directly on `SheetApp` (on the UI thread):
/// - `"ai.capture_blueprint"`: snapshots every sheet's Table 1 styles, number formats, formulas,
///   sparklines, conditional formats, and secondary tables before a turn runs.
/// - `"ai.record_turn_table_metadata"`: updates per-table semantic provenance AND the chronological
///   `SessionActionRecord` ledger using stable `SheetUid`s.
/// - `"ai.exec_scoped"`: runs any single command on a named `sheet` while keeping the user's active tab!
/// - `"ai.style_table"`: creates or restyles a formal/2D table cleanly on any `sheet`.
/// - `"ai.sync_table_format"`, `"ai.deep_clear"`, `"ai.cleanup_orphaned_charts"`,
///   `"ai.batch_execute"`, `"ai.reconcile_table_styles"`, `"ai.ensure_filter"`.
#[cfg(not(target_arch = "wasm32"))]
fn handle_ai_custom_control(app: &mut SheetApp, method: &str, params: &Value) -> Option<Value> {
    match method {
        "ai.capture_blueprint" => {
            app.ai_agent.table_blueprints = capture_table_blueprints_from_app(app);
            snapshot_tables_before_turn_on_app(app);
            Some(json!({"ok": true, "result": {"captured": !app.ai_agent.table_blueprints.is_empty()}}))
        }
        "ai.record_turn_table_metadata" => {
            let prompt = params.get("prompt").and_then(Value::as_str).unwrap_or("");
            let actions = params.get("actions").and_then(Value::as_array).cloned().unwrap_or_default();
            let tracked = record_turn_table_metadata_on_app(app, prompt, &actions);
            Some(json!({"ok": true, "result": {"tracked": tracked}}))
        }
        "ai.exec_scoped" => {
            let Some(cmd) = params.get("command").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                return Some(json!({"ok": false, "error": "missing `command`"}));
            };
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
            let run_params = params.get("params").cloned().filter(|v| !v.is_null()).unwrap_or_else(|| json!({}));
            let no_group = matches!(
                cmd,
                "document.inspect"
                    | "sheet.read"
                    | "cell.get"
                    | "selection.stats"
                    | "history.list"
                    | "app.commands"
                    | "formulas.evaluate"
                    | "formulas.functions"
                    | "pivot.list"
                    | "whatif.scenarioList"
                    | "macro.list"
                    | "find.find"
                    | "edit.undo"
                    | "edit.redo"
            ) || cmd.starts_with("file.");
            let undo_lbl = (!no_group && sheet_opt.is_some()).then_some(cmd);
            let res = run_scoped_on_app(app, sheet_opt, undo_lbl, true, |app, _| app.run(cmd, run_params));
            match res {
                Ok(v) => Some(json!({"ok": true, "result": v})),
                Err(e) => Some(json!({"ok": false, "error": e})),
            }
        }
        "ai.style_table" => match style_table_on_app(app, params) {
            Ok(v) => Some(json!({"ok": true, "result": v})),
            Err(e) => Some(json!({"ok": false, "error": e})),
        },
        "ai.sync_table_format" => {
            let merge_requested = params.get("merge_requested").and_then(Value::as_bool).unwrap_or(false);
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
            let synced = run_scoped_on_app(app, sheet_opt, None, false, |app, idx| {
                Ok(json!(apply_table_blueprint_on_sheet(app, idx, merge_requested)))
            })
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
            Some(json!({"ok": true, "result": {"synced": synced}}))
        }
        "ai.deep_clear" => {
            let all = params.get("all").and_then(Value::as_bool).unwrap_or(false);
            let range_str = params.get("range").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let sheet_prefix = if range_str.is_empty() { None } else { split_sheet(&range_str).0 };
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).or(sheet_prefix);
            let tbl_sel = params.get("table").cloned();
            let res = run_scoped_on_app(app, sheet_opt.as_deref(), Some("Clear"), true, |app, idx| {
                if let Some(tbl) = tbl_sel
                    && range_str.is_empty()
                    && !all
                {
                    let resolved = app.session.active().and_then(|d| {
                        let sh = d.wb.sheet(idx)?;
                        resolve_table_selector(&d.wb, sh, &app.ai_agent.table_provenance, &tbl)
                    });
                    let Some(ind) = resolved else {
                        let avail = app
                            .session
                            .active()
                            .and_then(|d| d.wb.sheet(idx))
                            .map(|sh| {
                                detect_sheet_table_indicators(sh)
                                    .into_iter()
                                    .map(|t| format!("{} ({})", t.display_label, t.range.a1()))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            })
                            .unwrap_or_default();
                        return Err(format!(
                            "table `{tbl}` not found on target sheet. Available tables: {}",
                            if avail.is_empty() { "none".into() } else { avail }
                        ));
                    };
                    deep_clear_on_app(app, Some(ind.range));
                    return Ok(json!({"cleared": true, "table": ind.display_label, "range": ind.range.a1()}));
                }
                if all || range_str.is_empty() || range_str.eq_ignore_ascii_case("all") {
                    deep_clear_on_app(app, None);
                    return Ok(json!({"cleared": true, "all": true}));
                }
                let Some(range) = RangeRef::parse(split_sheet(&range_str).1) else {
                    return Err(format!("invalid range `{range_str}`: pass an A1 range like A1:C20 (or all=true to clear the sheet)"));
                };
                deep_clear_on_app(app, Some(range));
                Ok(json!({"cleared": true, "range": range_str}))
            });
            match res {
                Ok(v) => Some(json!({"ok": true, "result": v})),
                Err(e) => Some(json!({"ok": false, "error": e})),
            }
        }
        "ai.workbook_tables" => Some(json!({"ok": true, "result": workbook_tables_json_on_app(app)})),
        "ai.copy_table" => match copy_tables_on_app(app, params) {
            Ok(v) => Some(json!({"ok": true, "result": v})),
            Err(e) => Some(json!({"ok": false, "error": e})),
        },
        "ai.cleanup_orphaned_charts" => {
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
            let cleaned = run_scoped_on_app(app, sheet_opt, None, false, |app, _| Ok(json!(cleanup_orphaned_charts_on_app(app))))
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Some(json!({"ok": true, "result": {"cleaned": cleaned}}))
        }
        "ai.batch_execute" => {
            let Some(items) = params.get("commands").and_then(Value::as_array) else {
                return Some(json!({"ok": false, "error": "missing `commands` array"}));
            };
            let stop_on_error = params.get("stop_on_error").and_then(Value::as_bool).unwrap_or(false);
            let reconcile_writes = params.get("reconcile_writes").and_then(Value::as_bool).unwrap_or(false);
            let label = params.get("label").and_then(Value::as_str).unwrap_or("AI Agent");
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
            let can_group = (items.len() > 1 || sheet_opt.is_some())
                && !items.iter().any(|item| {
                    let cmd = item.get("command").and_then(Value::as_str).unwrap_or("");
                    matches!(cmd, "edit.undo" | "edit.redo") || cmd.starts_with("file.")
                });
            let undo_lbl = can_group.then_some(label);
            let batch_res = run_scoped_on_app(app, sheet_opt, undo_lbl, false, |app, _| {
                let mut results = Vec::with_capacity(items.len());
                for (index, item) in items.iter().enumerate() {
                    let cmd = item.get("command").and_then(Value::as_str).unwrap_or("");
                    let p = item.get("params").cloned().unwrap_or_else(|| json!({}));
                    let run_params = if p.is_null() { json!({}) } else { p };
                    let written_opt = if reconcile_writes && matches!(cmd, "range.setValues" | "cell.set") {
                        written_range_from_params(&run_params).and_then(|s| RangeRef::parse(split_sheet(&s).1))
                    } else {
                        None
                    };
                    match app.run(cmd, run_params) {
                        Ok(v) => {
                            if reconcile_writes && matches!(cmd, "range.setValues" | "cell.set" | "edit.paste" | "home.paste" | "home.insertCopiedCells")
                            {
                                reconcile_table_styles_on_app(app, written_opt);
                            }
                            results.push(json!({"index": index, "command": cmd, "ok": true, "result": v}));
                        }
                        Err(e) => {
                            results.push(json!({"index": index, "command": cmd, "ok": false, "error": e}));
                            if stop_on_error {
                                break;
                            }
                        }
                    }
                }
                let failed = results.iter().filter(|r| r.get("ok").and_then(Value::as_bool) != Some(true)).count();
                Ok(json!({"ran": results.len(), "failed": failed, "results": results}))
            });
            match batch_res {
                Ok(v) => Some(json!({"ok": true, "result": v})),
                Err(e) => Some(json!({"ok": false, "error": e})),
            }
        }
        "ai.reconcile_table_styles" => {
            let written =
                params.get("range").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).and_then(|s| RangeRef::parse(split_sheet(s).1));
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
            let changed = run_scoped_on_app(app, sheet_opt, None, false, |app, _| Ok(json!(reconcile_table_styles_on_app(app, written))))
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Some(json!({"ok": true, "result": {"reconciled": changed}}))
        }
        "ai.ensure_filter" => {
            let Some(range_str) = params.get("range").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
                return Some(json!({"ok": false, "error": "missing `range`"}));
            };
            let (prefix, body) = split_sheet(range_str);
            let Some(target) = RangeRef::parse(body) else {
                return Some(json!({"ok": false, "error": format!("invalid range `{range_str}`")}));
            };
            let sheet_opt = params.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).or(prefix);
            let res = run_scoped_on_app(app, sheet_opt.as_deref(), Some("Filter"), true, |app, idx| {
                // GridCraft v0.20+ enforces Excel's rule that an AutoFilter overlapping a formal
                // table must span the table's full header + data range.
                let effective = app
                    .session
                    .active()
                    .and_then(|d| d.wb.sheet(idx))
                    .and_then(|sh| {
                        sh.tables
                            .iter()
                            .find(|t| t.header_row && t.range.intersects(&target))
                            .map(|t| t.data_range().map(|dr| RangeRef::new(t.range.start, dr.end)).unwrap_or(t.range))
                    })
                    .unwrap_or(target);
                let already_ok = app
                    .session
                    .active()
                    .and_then(|d| d.wb.sheet(idx))
                    .and_then(|sh| sh.autofilter.as_ref())
                    .is_some_and(|af| af.range == effective);
                if !already_ok {
                    let has_other = app.session.active().and_then(|d| d.wb.sheet(idx)).is_some_and(|sh| sh.autofilter.is_some());
                    if has_other {
                        let _ = app.run("data.filter", json!({}));
                    }
                    app.run("data.filter", json!({"range": effective.a1()}))?;
                }
                Ok(json!({"range": effective.a1()}))
            });
            match res {
                Ok(v) => Some(json!({"ok": true, "result": v})),
                Err(e) => Some(json!({"ok": false, "error": e})),
            }
        }
        _ => None,
    }
}

/// Classify an RGB color into a human-friendly semantic color name for hidden table metadata.
#[cfg(not(target_arch = "wasm32"))]
fn classify_rgb_color_name(rgb: [u8; 3]) -> &'static str {
    let r = f32::from(rgb[0]) / 255.0;
    let g = f32::from(rgb[1]) / 255.0;
    let b = f32::from(rgb[2]) / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let l = (max + min) * 0.5;
    if delta < 0.08 {
        if l < 0.25 {
            return "dark";
        }
        if l > 0.88 {
            return "light";
        }
        return "gray";
    }
    let mut h = if (max - r).abs() < f32::EPSILON {
        60.0 * (((g - b) / delta) % 6.0)
    } else if (max - g).abs() < f32::EPSILON {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    if h < 0.0 {
        h += 360.0;
    }
    if !(18.0..340.0).contains(&h) {
        if l > 0.72 { "pink" } else { "red" }
    } else if h < 40.0 {
        "orange"
    } else if h < 70.0 {
        "yellow"
    } else if h < 162.0 {
        "green"
    } else if h < 195.0 {
        "teal"
    } else if h < 258.0 {
        "blue"
    } else if h < 310.0 {
        "purple"
    } else {
        "pink"
    }
}

/// Detect the header fill color label (e.g. `"green (#1D6F42)"`, `"blue (#4A4AE8)"`) for hidden
/// table metadata, checking explicit cell fill first and formal `TableStyle*` rendering second.
#[cfg(not(target_arch = "wasm32"))]
fn table_header_color_label(
    wb: &gridcraft_engine::model::Workbook,
    sheet_idx: usize,
    sh: &gridcraft_engine::model::Sheet,
    ind: &SheetTableIndicator,
) -> Option<String> {
    let row = ind.header_row.unwrap_or(ind.range.start.row);
    for col in ind.range.start.col..=ind.range.end.col {
        let cell_ref = CellRef::new(row, col);
        let st = wb.styles.get(sh.style_id(cell_ref));
        if st.fill.pattern == gridcraft_engine::model::PatternType::Solid
            && let Some(rgb) = st.fill.fg.resolve(&wb.theme)
            && rgb != [255, 255, 255]
        {
            return Some(format!("{} (#{:02X}{:02X}{:02X})", classify_rgb_color_name(rgb), rgb[0], rgb[1], rgb[2]));
        }
        if ind.is_formal
            && let Some(ft) = sh.tables.iter().find(|t| t.range == ind.range)
        {
            let eff = gridcraft_engine::tables::table_cell_style(wb, sheet_idx, ft, cell_ref);
            if eff.fill.pattern == gridcraft_engine::model::PatternType::Solid
                && let Some(rgb) = eff.fill.fg.resolve(&wb.theme)
                && rgb != [255, 255, 255]
            {
                return Some(format!("{} (#{:02X}{:02X}{:02X})", classify_rgb_color_name(rgb), rgb[0], rgb[1], rgb[2]));
            }
        }
    }
    None
}

/// Describe a table's spatial placement relative to sibling tables on the same sheet (`"left"`, `"right"`, `"top"`, etc.).
#[cfg(not(target_arch = "wasm32"))]
fn table_spatial_position(ind: &SheetTableIndicator, all: &[SheetTableIndicator]) -> String {
    if all.len() <= 1 {
        return "only table".into();
    }
    let min_c = all.iter().map(|t| t.range.start.col).min().unwrap_or(ind.range.start.col);
    let max_c = all.iter().map(|t| t.range.start.col).max().unwrap_or(ind.range.start.col);
    let min_r = all.iter().map(|t| t.range.start.row).min().unwrap_or(ind.range.start.row);
    let max_r = all.iter().map(|t| t.range.start.row).max().unwrap_or(ind.range.start.row);

    let horiz = if max_c > min_c {
        if ind.range.start.col == min_c {
            Some("left")
        } else if ind.range.start.col == max_c {
            Some("right")
        } else {
            Some("middle")
        }
    } else {
        None
    };
    let vert = if max_r > min_r {
        if ind.range.start.row == min_r {
            Some("top")
        } else if ind.range.start.row == max_r {
            Some("bottom")
        } else {
            Some("middle")
        }
    } else {
        None
    };
    match (vert, horiz) {
        (Some(v), Some(h)) => format!("{v}-{h}"),
        (None, Some(h)) => h.to_string(),
        (Some(v), None) => v.to_string(),
        (None, None) => "only table".into(),
    }
}

/// Collect all trimmed text labels from the primary label column of a table (up to `limit` items).
#[cfg(not(target_arch = "wasm32"))]
fn collect_table_item_labels(sh: &gridcraft_engine::model::Sheet, ind: &SheetTableIndicator, limit: usize) -> Vec<String> {
    if ind.data_end_row < ind.data_start_row {
        return Vec::new();
    }
    let mut text_cols = Vec::new();
    for col in ind.range.start.col..=ind.range.end.col {
        let mut text_cnt = 0usize;
        let mut non_empty = 0usize;
        for row in ind.data_start_row..=ind.data_end_row {
            if let Some(cell) = sh.cell(CellRef::new(row, col)) {
                match &cell.value {
                    gridcraft_engine::core::Value::Text(s) if !s.trim().is_empty() => {
                        text_cnt += 1;
                        non_empty += 1;
                    }
                    gridcraft_engine::core::Value::Empty if cell.formula.is_none() => {}
                    _ => non_empty += 1,
                }
            }
        }
        if non_empty > 0 && text_cnt * 2 >= non_empty {
            text_cols.push(col);
        }
    }
    let item_col = text_cols.first().copied().unwrap_or(ind.range.start.col);
    let mut items = Vec::new();
    for row in ind.data_start_row..=ind.data_end_row {
        if let Some(cell) = sh.cell(CellRef::new(row, item_col))
            && let gridcraft_engine::core::Value::Text(s) = &cell.value
        {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                items.push(trimmed.to_string());
                if items.len() >= limit {
                    break;
                }
            }
        }
    }
    items
}

/// Extract compact `(sample_items, distinct_categories)` for hidden table metadata so the LLM
/// recognizes every table by its real content (including both ends of merged tables!).
#[cfg(not(target_arch = "wasm32"))]
fn extract_table_items_and_categories(sh: &gridcraft_engine::model::Sheet, ind: &SheetTableIndicator) -> (Vec<String>, Vec<String>) {
    if ind.data_end_row < ind.data_start_row {
        return (Vec::new(), Vec::new());
    }
    let mut text_cols = Vec::new();
    for col in ind.range.start.col..=ind.range.end.col {
        let mut text_cnt = 0usize;
        let mut non_empty = 0usize;
        for row in ind.data_start_row..=ind.data_end_row {
            if let Some(cell) = sh.cell(CellRef::new(row, col)) {
                match &cell.value {
                    gridcraft_engine::core::Value::Text(s) if !s.trim().is_empty() => {
                        text_cnt += 1;
                        non_empty += 1;
                    }
                    gridcraft_engine::core::Value::Empty if cell.formula.is_none() => {}
                    _ => non_empty += 1,
                }
            }
        }
        if non_empty > 0 && text_cnt * 2 >= non_empty {
            text_cols.push(col);
        }
    }

    let item_col = text_cols.first().copied().unwrap_or(ind.range.start.col);
    let mut all_items = Vec::new();
    for row in ind.data_start_row..=ind.data_end_row {
        if let Some(cell) = sh.cell(CellRef::new(row, item_col))
            && let gridcraft_engine::core::Value::Text(s) = &cell.value
        {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                all_items.push(elide_text(trimmed, 26));
            }
        }
    }
    let sample_items = if all_items.len() <= 6 {
        all_items
    } else {
        let mut out = Vec::with_capacity(6);
        out.extend(all_items.iter().take(3).cloned());
        out.push("...".into());
        out.extend(all_items[all_items.len() - 2..].iter().cloned());
        out
    };

    let mut categories = Vec::new();
    if let Some(&cat_col) = text_cols.get(1) {
        let mut uniq = Vec::new();
        for row in ind.data_start_row..=ind.data_end_row {
            if let Some(cell) = sh.cell(CellRef::new(row, cat_col))
                && let gridcraft_engine::core::Value::Text(s) = &cell.value
            {
                let trimmed = s.trim();
                if !trimmed.is_empty() && !uniq.iter().any(|u: &String| u.eq_ignore_ascii_case(trimmed)) {
                    uniq.push(elide_text(trimmed, 22));
                }
            }
        }
        if uniq.len() <= 6 {
            categories = uniq;
        } else {
            categories.extend(uniq.iter().take(4).cloned());
            categories.push("...".into());
            categories.extend(uniq[uniq.len() - 2..].iter().cloned());
        }
    }

    (sample_items, categories)
}

#[cfg(not(target_arch = "wasm32"))]
fn range_overlap_area(a: RangeRef, b: RangeRef) -> u64 {
    let r0 = a.start.row.max(b.start.row);
    let r1 = a.end.row.min(b.end.row);
    let c0 = a.start.col.max(b.start.col);
    let c1 = a.end.col.min(b.end.col);
    if r0 <= r1 && c0 <= c1 { u64::from(r1 - r0 + 1) * u64::from(c1 - c0 + 1) } else { 0 }
}

#[cfg(not(target_arch = "wasm32"))]
fn find_matching_provenance(list: &[TableProvenance], sheet_uid: u64, range: RangeRef) -> Option<&TableProvenance> {
    if let Some(exact) = list.iter().find(|p| p.sheet_uid == sheet_uid && p.range == range) {
        return Some(exact);
    }
    list.iter()
        .filter(|p| p.sheet_uid == sheet_uid)
        .filter_map(|p| {
            let area = range_overlap_area(p.range, range);
            (area > 0).then_some((area, p))
        })
        .max_by_key(|(area, p)| (*area, p.last_turn))
        .map(|(_, p)| p)
}

/// Snapshot every table across all sheets before an AI turn runs so end-of-turn diffing can
/// automatically classify creations, merges/combinations, copies, and row expansions.
#[cfg(not(target_arch = "wasm32"))]
fn snapshot_tables_before_turn_on_app(app: &mut SheetApp) {
    let Ok(doc) = app.session.doc() else {
        app.ai_agent.pre_turn_tables.clear();
        return;
    };
    let mut snaps = Vec::new();
    for sh in &doc.wb.sheets {
        let uid = sh.uid.get();
        let sheet_name = sh.name.clone();
        for ind in detect_sheet_table_indicators(sh) {
            let data_rows = if ind.data_end_row >= ind.data_start_row { (ind.data_end_row - ind.data_start_row + 1) as usize } else { 0 };
            let title = (!ind.name.eq_ignore_ascii_case(&format!("Table {}", ind.index))).then(|| ind.name.clone());
            snaps.push(PreTurnTableSnap {
                sheet_uid: uid,
                sheet_name: sheet_name.clone(),
                range: ind.range,
                title,
                headers: ind.headers.clone(),
                sample_items: collect_table_item_labels(sh, &ind, 24),
                data_rows,
            });
        }
    }
    app.ai_agent.pre_turn_tables = snaps;
}

/// Diff pre-turn and post-turn tables across every sheet to maintain hidden `TableProvenance`
/// metadata (`created`, `merged/combined from previous tables`, `copied/derived from ...`, `expanded`)
/// AND append turn tool actions to the chronological `SessionActionRecord` ledger.
#[cfg(not(target_arch = "wasm32"))]
fn record_turn_table_metadata_on_app(app: &mut SheetApp, user_prompt: &str, actions: &[Value]) -> usize {
    let cur_tables: Vec<(u64, SheetTableIndicator, Vec<String>, usize)> = {
        let Ok(doc) = app.session.doc() else {
            return 0;
        };
        let mut out = Vec::new();
        for sh in &doc.wb.sheets {
            let uid = sh.uid.get();
            for ind in detect_sheet_table_indicators(sh) {
                let items = collect_table_item_labels(sh, &ind, 32);
                let data_rows = if ind.data_end_row >= ind.data_start_row { (ind.data_end_row - ind.data_start_row + 1) as usize } else { 0 };
                out.push((uid, ind, items, data_rows));
            }
        }
        out
    };

    app.ai_agent.turn_counter = app.ai_agent.turn_counter.saturating_add(1);
    let turn = app.ai_agent.turn_counter;
    let short_prompt = elide_text(user_prompt.trim(), 72);
    let prompt_is_merge = prompt_wants_merge_tables(user_prompt);
    let pre_snaps = std::mem::take(&mut app.ai_agent.pre_turn_tables);
    let mut updated_prov = app.ai_agent.table_provenance.clone();

    let mut sheet_uids: Vec<u64> = cur_tables.iter().map(|(u, _, _, _)| *u).collect();
    sheet_uids.sort_unstable();
    sheet_uids.dedup();

    for uid in sheet_uids {
        let pre_on_sheet: Vec<&PreTurnTableSnap> = pre_snaps.iter().filter(|s| s.sheet_uid == uid).collect();
        let cur_on_sheet: Vec<&(u64, SheetTableIndicator, Vec<String>, usize)> = cur_tables.iter().filter(|(u, _, _, _)| *u == uid).collect();
        let vanished_pre: Vec<&PreTurnTableSnap> = pre_on_sheet
            .iter()
            .copied()
            .filter(|pre| !cur_on_sheet.iter().any(|(_, cur, _, _)| range_overlap_area(pre.range, cur.range) > 0))
            .collect();

        for (_, ind, cur_items, cur_rows) in &cur_on_sheet {
            let cur_rows = *cur_rows;
            let prev_opt = pre_on_sheet
                .iter()
                .copied()
                .filter_map(|pre| {
                    let area = range_overlap_area(pre.range, ind.range);
                    (area > 0).then_some((area, pre))
                })
                .max_by_key(|(area, _)| *area)
                .map(|(_, pre)| pre);

            let absorbed_vanished: Vec<&PreTurnTableSnap> = vanished_pre
                .iter()
                .copied()
                .filter(|v| v.sample_items.iter().any(|vi| cur_items.iter().any(|ci| ci.eq_ignore_ascii_case(vi))))
                .collect();

            let existing_idx = updated_prov
                .iter()
                .enumerate()
                .filter(|(_, p)| p.sheet_uid == uid)
                .filter_map(|(i, p)| {
                    let area = range_overlap_area(p.range, ind.range);
                    (area > 0).then_some((area, p.last_turn, i))
                })
                .max_by_key(|(area, lt, _)| (*area, *lt))
                .map(|(_, _, i)| i);

            let already_tagged_this_turn = existing_idx.is_some_and(|i| updated_prov[i].last_turn == turn);
            if already_tagged_this_turn {
                if let Some(i) = existing_idx {
                    updated_prov[i].range = ind.range;
                    if !short_prompt.is_empty() {
                        updated_prov[i].last_prompt = short_prompt.clone();
                    }
                }
                continue;
            }

            let grew = prev_opt.is_some_and(|p| cur_rows > p.data_rows);
            let table_count_shrank = pre_on_sheet.len() > cur_on_sheet.len();
            let detected_merge = (!absorbed_vanished.is_empty() && (grew || prev_opt.is_none()))
                || (prompt_is_merge && (grew || (prev_opt.is_none() && pre_on_sheet.len() >= 2) || (table_count_shrank && cur_rows >= 4)));

            if detected_merge {
                let mut source_hints = Vec::new();
                if let Some(prev) = prev_opt {
                    let hint = prev
                        .title
                        .clone()
                        .or_else(|| prev.sample_items.first().cloned())
                        .or_else(|| prev.headers.first().cloned())
                        .unwrap_or_else(|| prev.range.a1());
                    source_hints.push(hint);
                }
                for v in if !absorbed_vanished.is_empty() { &absorbed_vanished } else { &vanished_pre } {
                    let hint = v
                        .title
                        .clone()
                        .or_else(|| v.sample_items.first().cloned())
                        .or_else(|| v.headers.first().cloned())
                        .unwrap_or_else(|| v.range.a1());
                    if !source_hints.iter().any(|h| h.eq_ignore_ascii_case(&hint)) {
                        source_hints.push(hint);
                    }
                }
                let src_detail = if source_hints.is_empty() { String::new() } else { format!(" ({})", source_hints.join(" + ")) };
                let origin = format!("merged/combined from previous tables{src_detail} (turn #{turn})");
                let step = if short_prompt.is_empty() {
                    format!("turn #{turn}: merged/combined{src_detail}")
                } else {
                    format!("turn #{turn}: merged/combined ({short_prompt})")
                };
                if let Some(i) = existing_idx {
                    updated_prov[i].range = ind.range;
                    updated_prov[i].origin = origin;
                    updated_prov[i].last_prompt = short_prompt.clone();
                    updated_prov[i].last_turn = turn;
                    updated_prov[i].history.push(step);
                    if updated_prov[i].history.len() > 4 {
                        let drop_n = updated_prov[i].history.len() - 4;
                        updated_prov[i].history.drain(0..drop_n);
                    }
                } else {
                    updated_prov.push(TableProvenance {
                        sheet_uid: uid,
                        range: ind.range,
                        origin,
                        last_prompt: short_prompt.clone(),
                        history: vec![step],
                        last_turn: turn,
                    });
                }
            } else if let Some(prev) = prev_opt {
                let modified = prev.range != ind.range || prev.data_rows != cur_rows || prev.sample_items != *cur_items;
                if modified {
                    let step = if cur_rows != prev.data_rows {
                        format!("turn #{turn}: rows {}->{} ({short_prompt})", prev.data_rows, cur_rows)
                    } else {
                        format!("turn #{turn}: updated ({short_prompt})")
                    };
                    if let Some(i) = existing_idx {
                        updated_prov[i].range = ind.range;
                        updated_prov[i].last_prompt = short_prompt.clone();
                        updated_prov[i].last_turn = turn;
                        updated_prov[i].history.push(step);
                        if updated_prov[i].history.len() > 4 {
                            let drop_n = updated_prov[i].history.len() - 4;
                            updated_prov[i].history.drain(0..drop_n);
                        }
                    } else {
                        updated_prov.push(TableProvenance {
                            sheet_uid: uid,
                            range: ind.range,
                            origin: format!("existing table updated (turn #{turn})"),
                            last_prompt: short_prompt.clone(),
                            history: vec![step],
                            last_turn: turn,
                        });
                    }
                } else if let Some(i) = existing_idx {
                    updated_prov[i].range = ind.range;
                }
            } else {
                let cross_src = pre_snaps.iter().filter(|s| s.sheet_uid != uid).find(|src| {
                    let matched_hdrs = src
                        .headers
                        .iter()
                        .filter(|sh_hdr| {
                            let clean = sh_hdr.trim();
                            !clean.is_empty() && ind.headers.iter().any(|ch| ch.trim().eq_ignore_ascii_case(clean))
                        })
                        .count();
                    let matched_items =
                        src.sample_items.iter().filter(|si| cur_items.iter().any(|ci| ci.eq_ignore_ascii_case(si))).count();
                    matched_hdrs >= 2 || matched_items >= 2 || (matched_hdrs >= 1 && matched_items >= 1)
                });
                let (origin, step) = if let Some(src) = cross_src {
                    let src_lbl = src.title.as_deref().unwrap_or("table");
                    (
                        format!("copied/derived from {} ({src_lbl}) (turn #{turn})", src.sheet_name),
                        format!("turn #{turn}: copied/derived from {} ({short_prompt})", src.sheet_name),
                    )
                } else {
                    (
                        if short_prompt.is_empty() { format!("created (turn #{turn})") } else { format!("created (turn #{turn}: '{short_prompt}')") },
                        format!("turn #{turn}: created ({short_prompt})"),
                    )
                };
                if let Some(i) = existing_idx {
                    updated_prov[i].range = ind.range;
                    updated_prov[i].origin = origin;
                    updated_prov[i].last_prompt = short_prompt.clone();
                    updated_prov[i].last_turn = turn;
                    updated_prov[i].history.push(step);
                    if updated_prov[i].history.len() > 4 {
                        let drop_n = updated_prov[i].history.len() - 4;
                        updated_prov[i].history.drain(0..drop_n);
                    }
                } else {
                    updated_prov.push(TableProvenance {
                        sheet_uid: uid,
                        range: ind.range,
                        origin,
                        last_prompt: short_prompt.clone(),
                        history: vec![step],
                        last_turn: turn,
                    });
                }
            }
        }
    }

    // Prune provenance for tables that no longer exist on any sheet.
    updated_prov.retain(|p| cur_tables.iter().any(|(u, ind, _, _)| *u == p.sheet_uid && range_overlap_area(p.range, ind.range) > 0));
    app.ai_agent.table_provenance = updated_prov;

    if !actions.is_empty()
        && let Ok(doc) = app.session.doc()
    {
        let sheets_meta: Vec<(u64, String)> = doc.wb.sheets.iter().map(|s| (s.uid.get(), s.name.clone())).collect();
        let active_idx = doc.wb.active_sheet();
        let active_pair = sheets_meta.get(active_idx).cloned().unwrap_or((0, "Sheet1".into()));
        let resolve_ref = |name_opt: Option<&str>| -> Option<(Option<u64>, String)> {
            let raw = name_opt.map(str::trim).filter(|s| !s.is_empty())?;
            let clean = raw.trim_matches('\'');
            if let Some((uid, real_name)) = sheets_meta.iter().find(|(_, n)| n.eq_ignore_ascii_case(clean)) {
                Some((Some(*uid), real_name.clone()))
            } else {
                Some((None, clean.to_string()))
            }
        };
        for act in actions {
            let tool = act.get("tool").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if tool.is_empty() {
                continue;
            }
            let (sheet_uid, sheet_fallback) = match resolve_ref(act.get("sheet").and_then(Value::as_str)) {
                Some((uid, name)) => (uid, name),
                None => ((active_pair.0 != 0).then_some(active_pair.0), active_pair.1.clone()),
            };
            let (source_sheet_uid, source_sheet_fallback) = match resolve_ref(act.get("sourceSheet").and_then(Value::as_str)) {
                Some((uid, name)) => (uid, Some(name)),
                None => (None, None),
            };
            let range = act.get("range").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            let detail = act.get("detail").and_then(Value::as_str).unwrap_or("").to_string();
            app.ai_agent.action_ledger.push(SessionActionRecord {
                turn,
                prompt: short_prompt.clone(),
                tool,
                sheet_uid,
                sheet_fallback,
                source_sheet_uid,
                source_sheet_fallback,
                range,
                detail,
            });
        }
        if app.ai_agent.action_ledger.len() > 24 {
            let drop_n = app.ai_agent.action_ledger.len() - 24;
            app.ai_agent.action_ledger.drain(0..drop_n);
        }
    }

    app.ai_agent.table_provenance.len()
}

/// Match a table selector (`2`, `"Table 2"`, `"kedua"`, `"gabungan"`, `"merged"`, `"biru kanan"`,
/// `"buah"`, or any title/header/item/provenance description) using rich hidden table metadata.
#[cfg(not(target_arch = "wasm32"))]
fn resolve_table_selector(
    wb: &gridcraft_engine::model::Workbook,
    sh: &gridcraft_engine::model::Sheet,
    provenance: &[TableProvenance],
    selector: &Value,
) -> Option<SheetTableIndicator> {
    let tables = detect_sheet_table_indicators(sh);
    if tables.is_empty() {
        return None;
    }
    if let Some(n) = selector.as_u64() {
        return tables.into_iter().find(|t| t.index == n as usize);
    }
    let raw = selector.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let low = raw.to_ascii_lowercase();
    // 1. Explicit numeric / ordinal forms ("2", "Table 2", "Tabel 2", "T2", "#2", "kedua", "second", etc.).
    let ordinal_idx: Option<usize> = match low.as_str() {
        "first" | "pertama" | "ke-1" | "ke 1" => Some(1),
        "second" | "kedua" | "ke-2" | "ke 2" => Some(2),
        "third" | "ketiga" | "ke-3" | "ke 3" => Some(3),
        "fourth" | "keempat" | "ke-4" | "ke 4" => Some(4),
        "fifth" | "kelima" | "ke-5" | "ke 5" => Some(5),
        "last" | "terakhir" => Some(tables.len()),
        _ => {
            let stripped = low
                .trim_start_matches("table")
                .trim_start_matches("tabel")
                .trim_start_matches('t')
                .trim_start_matches('#')
                .trim_start_matches("ke-")
                .trim_start_matches("ke ")
                .trim();
            stripped.parse::<usize>().ok()
        }
    };
    if let Some(idx) = ordinal_idx
        && let Some(found) = tables.iter().find(|t| t.index == idx)
    {
        return Some(found.clone());
    }
    // 2. Exact match on table name, display label, or A1 range.
    if let Some(found) = tables
        .iter()
        .find(|t| t.name.eq_ignore_ascii_case(raw) || t.display_label.eq_ignore_ascii_case(raw) || t.range.a1().eq_ignore_ascii_case(raw))
    {
        return Some(found.clone());
    }

    // 3. Semantic hidden-metadata scoring (provenance/origin, header color, position, title, headers, items, categories).
    let uid = sh.uid.get();
    let max_turn = tables.iter().filter_map(|t| find_matching_provenance(provenance, uid, t.range).map(|p| p.last_turn)).max().unwrap_or(0);

    let wants_merged = ["gabung", "gabungan", "satukan", "kombinasi", "merge", "merged", "combine", "combined"].iter().any(|k| low.contains(k));
    let wants_copied = ["salin", "salinan", "disalin", "copy", "copied", "duplikat"].iter().any(|k| low.contains(k));
    let wants_latest = ["terbaru", "baru", "barusan", "tadi", "latest", "newest", "recent", "just"].iter().any(|k| low.contains(k));

    let wanted_color: Option<&str> = if low.contains("hijau") || low.contains("green") {
        Some("green")
    } else if low.contains("biru") || low.contains("blue") {
        Some("blue")
    } else if low.contains("ungu") || low.contains("purple") {
        Some("purple")
    } else if low.contains("pink") || low.contains("merah muda") {
        Some("pink")
    } else if low.contains("merah") || low.contains("red") {
        Some("red")
    } else if low.contains("oranye") || low.contains("jingga") || low.contains("orange") {
        Some("orange")
    } else if low.contains("kuning") || low.contains("yellow") {
        Some("yellow")
    } else if low.contains("toska") || low.contains("teal") || low.contains("cyan") {
        Some("teal")
    } else if low.contains("abu") || low.contains("gray") || low.contains("grey") {
        Some("gray")
    } else {
        None
    };

    let wanted_pos: Option<&str> = if low.contains("kiri") || low.contains("left") {
        Some("left")
    } else if low.contains("kanan") || low.contains("right") {
        Some("right")
    } else if low.contains("atas") || low.contains("top") {
        Some("top")
    } else if low.contains("bawah") || low.contains("bottom") {
        Some("bottom")
    } else if low.contains("tengah") || low.contains("middle") {
        Some("middle")
    } else {
        None
    };

    let stopwords = [
        "table",
        "tabel",
        "yang",
        "dari",
        "sebelumnya",
        "sebelum",
        "tadi",
        "barusan",
        "baru",
        "saja",
        "just",
        "the",
        "of",
        "from",
        "di",
        "pada",
        "ini",
        "itu",
        "ke",
        "dan",
        "atau",
        "nya",
        "sebelah",
        "bagian",
        "warna",
        "berwarna",
    ];
    let tokens: Vec<String> =
        low.split(|c: char| !c.is_alphanumeric() && c != '-').filter(|w| w.len() >= 2 && !stopwords.contains(w)).map(str::to_string).collect();

    let sh_idx = wb.sheets.iter().position(|s| s.uid == sh.uid).unwrap_or(0);
    let mut best: Option<(i32, SheetTableIndicator)> = None;
    for t in &tables {
        let mut score = 0i32;
        let prov = find_matching_provenance(provenance, uid, t.range);
        let pos = table_spatial_position(t, &tables);
        let color_lbl = table_header_color_label(wb, sh_idx, sh, t).unwrap_or_default().to_ascii_lowercase();
        let (items, categories) = extract_table_items_and_categories(sh, t);

        if wants_merged
            && prov.is_some_and(|p| {
                let orig = p.origin.to_ascii_lowercase();
                orig.contains("merged") || orig.contains("combined") || p.history.iter().any(|h| h.to_ascii_lowercase().contains("merged"))
            })
        {
            score += 120;
        }
        if wants_copied && prov.is_some_and(|p| {
            let orig = p.origin.to_ascii_lowercase();
            orig.contains("copied") || orig.contains("derived")
        }) {
            score += 110;
        }
        if wants_latest && max_turn > 0 && prov.is_some_and(|p| p.last_turn == max_turn) {
            score += 70;
        }
        if let Some(wc) = wanted_color
            && color_lbl.starts_with(wc)
        {
            score += 60;
        }
        if let Some(wp) = wanted_pos
            && pos.contains(wp)
        {
            score += 50;
        }

        let name_low = t.name.to_ascii_lowercase();
        let disp_low = t.display_label.to_ascii_lowercase();
        if name_low.contains(&low) || disp_low.contains(&low) {
            score += 80;
        }
        for tok in &tokens {
            if name_low.contains(tok) {
                score += 45;
            }
            if t.headers.iter().any(|h| h.to_ascii_lowercase().contains(tok)) {
                score += 35;
            }
            if items.iter().any(|it| it.to_ascii_lowercase().contains(tok)) || categories.iter().any(|ct| ct.to_ascii_lowercase().contains(tok)) {
                score += 30;
            }
            if let Some(p) = prov
                && (p.origin.to_ascii_lowercase().contains(tok)
                    || p.last_prompt.to_ascii_lowercase().contains(tok)
                    || p.history.iter().any(|h| h.to_ascii_lowercase().contains(tok)))
            {
                score += 25;
            }
        }

        if score > 0 && best.as_ref().is_none_or(|(bs, _)| score > *bs) {
            best = Some((score, t.clone()));
        }
    }
    best.map(|(_, ind)| ind)
}

/// Build a full cross-sheet inventory of every sheet and its hidden semantic table metadata
/// (title, position, header color, columns, sample items, categories, and tracked provenance/history).
#[cfg(not(target_arch = "wasm32"))]
fn workbook_tables_json_on_app(app: &SheetApp) -> Value {
    let Ok(doc) = app.session.doc() else {
        return json!({"activeSheet": "", "sheets": []});
    };
    let active_idx = doc.wb.active_sheet();
    let active_name = doc.wb.sheet(active_idx).map(|s| s.name.clone()).unwrap_or_default();
    let active_uid = doc.wb.sheet(active_idx).map(|s| s.uid.get());
    let prev_info: Option<(u64, String)> = app
        .ai_agent
        .previous_active_sheet
        .as_ref()
        .and_then(|(prev_uid, _)| doc.wb.sheets.iter().find(|s| s.uid.get() == *prev_uid && Some(s.uid.get()) != active_uid))
        .map(|s| (s.uid.get(), s.name.clone()));
    let prev_uid_opt = prev_info.as_ref().map(|(u, _)| *u);
    let prev_name_opt = prev_info.map(|(_, n)| n);

    let mut sheets_out = Vec::with_capacity(doc.wb.sheets.len());
    for (idx, sh) in doc.wb.sheets.iter().enumerate() {
        let uid = sh.uid.get();
        let indicators = detect_sheet_table_indicators(sh);
        let quoted_sh = gridcraft_engine::formula::quote_sheet(&sh.name);
        let tables_json: Vec<Value> = indicators
            .iter()
            .map(|t| {
                let data_rows = if t.data_end_row >= t.data_start_row { (t.data_end_row - t.data_start_row + 1) as usize } else { 0 };
                let title = (!t.name.eq_ignore_ascii_case(&format!("Table {}", t.index))).then(|| t.name.clone());
                let position = table_spatial_position(t, &indicators);
                let header_color = table_header_color_label(&doc.wb, idx, sh, t);
                let (sample_items, categories) = extract_table_items_and_categories(sh, t);
                let prov = find_matching_provenance(&app.ai_agent.table_provenance, uid, t.range);
                let ft = if t.is_formal { sh.tables.iter().find(|ft| ft.range == t.range) } else { None };
                json!({
                    "index": t.index,
                    "id": format!("Table {}", t.index),
                    "name": t.name,
                    "title": title,
                    "displayLabel": t.display_label,
                    "range": t.range.a1(),
                    "sheetRange": format!("{quoted_sh}!{}", t.range.a1()),
                    "position": position,
                    "headerColor": header_color,
                    "formalName": ft.map(|f| f.name.as_str()),
                    "tableStyle": ft.map(|f| f.style.as_str()),
                    "headerRow": t.header_row.map(|r| r + 1),
                    "dataStartRow": t.data_start_row + 1,
                    "dataEndRow": t.data_end_row + 1,
                    "dataRows": data_rows,
                    "totalsRow": t.totals_row.map(|r| r + 1),
                    "hasTotals": t.totals_row.is_some(),
                    "headers": t.headers,
                    "sampleItems": sample_items,
                    "categories": categories,
                    "origin": prov.map(|p| p.origin.as_str()),
                    "history": prov.map(|p| p.history.clone()).unwrap_or_default(),
                    "lastTurn": prov.map(|p| p.last_turn).unwrap_or(0),
                    "isFormal": t.is_formal,
                })
            })
            .collect();
        let charts_json: Vec<Value> = sh
            .charts
            .iter()
            .map(|ch| {
                json!({
                    "id": ch.id,
                    "type": format!("{:?}", ch.kind),
                    "title": ch.title,
                    "at": ch.anchor.cell.a1(),
                })
            })
            .collect();
        let pivots_json: Vec<Value> = sh
            .pivots
            .iter()
            .map(|pv| {
                json!({
                    "name": pv.name,
                    "source": pv.source,
                    "at": pv.anchor.a1(),
                })
            })
            .collect();
        let objects_count = sh.shapes.len() + sh.images.len() + sh.slicers.len() + sh.sparklines.len();
        sheets_out.push(json!({
            "index": idx,
            "uid": uid,
            "name": sh.name,
            "active": idx == active_idx,
            "previousActive": prev_uid_opt == Some(uid),
            "usedRange": sh.used_range().map(|r| r.a1()),
            "tables": tables_json,
            "charts": charts_json,
            "pivots": pivots_json,
            "objectsCount": objects_count,
            "autofilter": sh.autofilter.as_ref().map(|af| af.range.a1()),
            "frozen": sh.freeze.is_some(),
        }));
    }

    let ledger_start = app.ai_agent.action_ledger.len().saturating_sub(12);
    let action_ledger_json: Vec<Value> = app.ai_agent.action_ledger[ledger_start..]
        .iter()
        .map(|rec| {
            let live_sheet = rec
                .sheet_uid
                .and_then(|u| doc.wb.sheets.iter().find(|s| s.uid.get() == u))
                .map(|s| s.name.clone())
                .unwrap_or_else(|| rec.sheet_fallback.clone());
            let live_src = rec
                .source_sheet_uid
                .and_then(|u| doc.wb.sheets.iter().find(|s| s.uid.get() == u))
                .map(|s| s.name.clone())
                .or_else(|| rec.source_sheet_fallback.clone());
            json!({
                "turn": rec.turn,
                "prompt": rec.prompt,
                "tool": rec.tool,
                "sheet": live_sheet,
                "sourceSheet": live_src,
                "range": rec.range,
                "detail": rec.detail,
            })
        })
        .collect();

    json!({
        "workbook": doc.title,
        "activeSheet": active_name,
        "activeIndex": active_idx,
        "previousActiveSheet": prev_name_opt,
        "actionLedger": action_ledger_json,
        "sheets": sheets_out,
    })
}

/// Copy one or more specific tables (`Table 1`, `Table 2`, … or explicit ranges) from a source sheet
/// onto a target sheet (default: current active sheet), shifting relative formulas and preserving
/// cell styles, column widths, row heights, and merges inside one Undo step.
#[cfg(not(target_arch = "wasm32"))]
fn copy_tables_on_app(app: &mut SheetApp, params: &Value) -> Result<Value, String> {
    let source_sheet_param = params
        .get("source_sheet")
        .or_else(|| params.get("from_sheet"))
        .or_else(|| params.get("sheet"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let target_sheet_param =
        params.get("target_sheet").or_else(|| params.get("to_sheet")).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let source_range_param =
        params.get("source_range").or_else(|| params.get("range")).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let target_cell_param = params
        .get("target_cell")
        .or_else(|| params.get("at"))
        .or_else(|| params.get("destination"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let side_by_side = params.get("layout").and_then(Value::as_str).is_some_and(|s| s.eq_ignore_ascii_case("side_by_side"));

    // Parse optional sheet prefix from `source_range` (e.g. `Sheet1!F4:H10`).
    let (range_sheet_prefix, range_body) = source_range_param.map(split_sheet).unwrap_or((None, ""));
    let explicit_src_sheet = source_sheet_param.or(range_sheet_prefix.as_deref());

    // Phase 1: Inspect workbook & snapshot the selected source table(s).
    struct CopiedBlock {
        label: String,
        src_range: RangeRef,
        src_origin: Option<String>,
        formal_table: Option<gridcraft_engine::model::Table>,
        cells: Vec<(u32, u32, gridcraft_engine::model::Cell)>,
        col_widths: Vec<(u32, f32)>,
        row_heights: Vec<(u32, f32)>,
        merges: Vec<RangeRef>,
    }

    let (src_sheet_name, dst_sheet_idx, dst_sheet_uid, dst_sheet_name, dst_was_non_empty, active_is_dst, start_anchor, blocks) = {
        let doc = app.session.doc().map_err(|e| e.to_string())?;
        let wb = &doc.wb;
        let active_idx = wb.active_sheet();

        let find_sheet_idx = |name: &str| -> Option<usize> {
            let clean = name.trim().trim_matches('\'');
            wb.sheets.iter().position(|s| s.name.eq_ignore_ascii_case(clean))
        };

        let dst_idx = match target_sheet_param {
            Some(name) => find_sheet_idx(name).ok_or_else(|| format!("target sheet `{name}` not found"))?,
            None => active_idx,
        };

        let src_idx = match explicit_src_sheet {
            Some(name) => find_sheet_idx(name).ok_or_else(|| {
                let avail: Vec<&str> = wb.sheets.iter().map(|s| s.name.as_str()).collect();
                format!("source sheet `{name}` not found. Available sheets: {}", avail.join(", "))
            })?,
            None => {
                // If copying onto an empty active sheet, prefer `previous_active_sheet` (the sheet the
                // user was just on before switching/adding), then fall back to the first sheet with tables.
                let dst_empty = wb.sheet(dst_idx).and_then(|s| s.used_range()).is_none();
                if dst_empty {
                    let prev_idx = app
                        .ai_agent
                        .previous_active_sheet
                        .as_ref()
                        .and_then(|(prev_uid, _)| wb.sheets.iter().position(|s| s.uid.get() == *prev_uid))
                        .filter(|&i| i != dst_idx && wb.sheet(i).and_then(|s| s.used_range()).is_some());
                    prev_idx
                        .or_else(|| {
                            wb.sheets
                                .iter()
                                .enumerate()
                                .find(|(i, s)| *i != dst_idx && !detect_sheet_table_indicators(s).is_empty())
                                .map(|(i, _)| i)
                        })
                        .or_else(|| wb.sheets.iter().enumerate().find(|(i, s)| *i != dst_idx && s.used_range().is_some()).map(|(i, _)| i))
                        .unwrap_or(active_idx)
                } else {
                    active_idx
                }
            }
        };

        let src_sh = wb.sheet(src_idx).ok_or_else(|| "source sheet unavailable".to_string())?;
        let dst_sh = wb.sheet(dst_idx).ok_or_else(|| "target sheet unavailable".to_string())?;
        let src_uid = src_sh.uid.get();
        let dst_uid = dst_sh.uid.get();
        let dst_was_non_empty = dst_sh.used_range().is_some();

        // Resolve which source ranges to copy: `tables` array, single `table`, explicit `source_range`, or all tables on `src_sh`.
        let mut selected: Vec<(String, RangeRef)> = Vec::new();
        if let Some(arr) = params.get("tables").and_then(Value::as_array)
            && !arr.is_empty()
        {
            for item in arr {
                let ind = resolve_table_selector(wb, src_sh, &app.ai_agent.table_provenance, item).ok_or_else(|| {
                    let avail = detect_sheet_table_indicators(src_sh)
                        .into_iter()
                        .map(|t| format!("{} ({})", t.display_label, t.range.a1()))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!(
                        "table `{item}` not found on sheet `{}`. Available tables: {}",
                        src_sh.name,
                        if avail.is_empty() { "none".into() } else { avail }
                    )
                })?;
                selected.push((ind.display_label, ind.range));
            }
        } else if let Some(single) = params.get("table") {
            let ind = resolve_table_selector(wb, src_sh, &app.ai_agent.table_provenance, single).ok_or_else(|| {
                let avail = detect_sheet_table_indicators(src_sh)
                    .into_iter()
                    .map(|t| format!("{} ({})", t.display_label, t.range.a1()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "table `{single}` not found on sheet `{}`. Available tables: {}",
                    src_sh.name,
                    if avail.is_empty() { "none".into() } else { avail }
                )
            })?;
            selected.push((ind.display_label, ind.range));
        } else if !range_body.is_empty() {
            let r = RangeRef::parse(range_body).ok_or_else(|| format!("invalid source range `{range_body}`"))?;
            selected.push((r.a1(), r));
        } else {
            let all_tbls = detect_sheet_table_indicators(src_sh);
            if all_tbls.is_empty() {
                if let Some(used) = src_sh.used_range() {
                    selected.push((used.a1(), used));
                } else {
                    return Err(format!("sheet `{}` is empty; no tables to copy", src_sh.name));
                }
            } else {
                for t in all_tbls {
                    selected.push((t.display_label, t.range));
                }
            }
        }

        let start_anchor = if let Some(cell_str) = target_cell_param {
            let (_, body) = split_sheet(cell_str);
            RangeRef::parse(body).map(|r| r.start).or_else(|| CellRef::parse(body)).ok_or_else(|| format!("invalid target cell `{cell_str}`"))?
        } else if let Some(dst_used) = dst_sh.used_range() {
            CellRef::new(dst_used.end.row.saturating_add(2), 0)
        } else {
            CellRef::new(0, 0)
        };

        let mut blocks = Vec::with_capacity(selected.len());
        for (label, src_range) in selected {
            let src_origin = find_matching_provenance(&app.ai_agent.table_provenance, src_uid, src_range).map(|p| p.origin.clone());
            let mut cells = Vec::new();
            for r in src_range.start.row..=src_range.end.row {
                for c in src_range.start.col..=src_range.end.col {
                    if let Some(cell) = src_sh.cell(CellRef::new(r, c)) {
                        cells.push((r - src_range.start.row, c - src_range.start.col, cell.clone()));
                    }
                }
            }
            let mut col_widths = Vec::new();
            for c in src_range.start.col..=src_range.end.col {
                if let Some(sz) = src_sh.cols.get(&c).and_then(|info| info.size) {
                    col_widths.push((c - src_range.start.col, sz));
                }
            }
            let mut row_heights = Vec::new();
            for r in src_range.start.row..=src_range.end.row {
                if let Some(sz) = src_sh.rows.get(&r).and_then(|info| info.size) {
                    row_heights.push((r - src_range.start.row, sz));
                }
            }
            let merges: Vec<RangeRef> = src_sh
                .merges
                .iter()
                .copied()
                .filter(|m| {
                    m.start.row >= src_range.start.row
                        && m.end.row <= src_range.end.row
                        && m.start.col >= src_range.start.col
                        && m.end.col <= src_range.end.col
                })
                .collect();
            let formal_table = src_sh.tables.iter().find(|ft| ft.range == src_range).cloned();
            blocks.push(CopiedBlock { label, src_range, src_origin, formal_table, cells, col_widths, row_heights, merges });
        }

        (src_sh.name.clone(), dst_idx, dst_uid, dst_sh.name.clone(), dst_was_non_empty, dst_idx == active_idx, start_anchor, blocks)
    };

    // Phase 2: Write blocks onto target sheet inside one Undo group and recalculate.
    let group_token = app.session.group_begin("Copy Table").ok();
    let mut copied_summary = Vec::new();
    let mut copied_ranges: Vec<(RangeRef, String, Option<String>)> = Vec::new();
    {
        let doc = app.session.doc_mut().map_err(|e| e.to_string())?;
        let wb = Arc::make_mut(&mut doc.wb);
        let mut reserved_names: Vec<String> = wb
            .sheets
            .iter()
            .flat_map(|s| s.tables.iter().map(|t| t.name.to_ascii_lowercase()))
            .chain(wb.names.iter().map(|n| n.name.to_ascii_lowercase()))
            .collect();
        let mut next_tbl_n = 1usize;
        let cloned_meta: Vec<Option<(_, String)>> = blocks
            .iter()
            .map(|blk| {
                blk.formal_table.as_ref().map(|ft| {
                    let id = wb.next_object_id();
                    let base = ft.name.trim();
                    let candidate = if !base.is_empty() && !reserved_names.contains(&base.to_ascii_lowercase()) {
                        base.to_string()
                    } else {
                        loop {
                            let cand = format!("Table{next_tbl_n}");
                            next_tbl_n += 1;
                            if !reserved_names.contains(&cand.to_ascii_lowercase()) {
                                break cand;
                            }
                        }
                    };
                    reserved_names.push(candidate.to_ascii_lowercase());
                    (id, candidate)
                })
            })
            .collect();
        let Some(dst_sh) = wb.sheet_mut(dst_sheet_idx) else {
            if let Some(tok) = group_token {
                let _ = app.session.group_end(tok);
            }
            return Err("target sheet unavailable".into());
        };

        let mut cursor_row = start_anchor.row;
        let mut cursor_col = start_anchor.col;
        for (blk, tbl_meta) in blocks.iter().zip(cloned_meta.iter()) {
            let dr = i64::from(cursor_row) - i64::from(blk.src_range.start.row);
            let dc = i64::from(cursor_col) - i64::from(blk.src_range.start.col);
            for (r_off, c_off, orig_cell) in &blk.cells {
                let dst_at = CellRef::new(cursor_row + *r_off, cursor_col + *c_off);
                let mut cell = orig_cell.clone();
                if let Some(f) = &orig_cell.formula
                    && (dr != 0 || dc != 0)
                {
                    let shifted = gridcraft_engine::formula::parse(&f.text)
                        .map(|expr| gridcraft_engine::formula::print(&gridcraft_engine::formula::adjust::shift_relative(expr, dr, dc)))
                        .unwrap_or_else(|_| f.text.clone());
                    cell.formula = Some(Arc::new(gridcraft_engine::model::Formula::new(&shifted)));
                    cell.value = gridcraft_engine::core::Value::Empty;
                }
                dst_sh.set_cell(dst_at, cell);
            }
            for (c_off, sz) in &blk.col_widths {
                let dst_c = cursor_col + *c_off;
                let entry = dst_sh.cols.entry(dst_c).or_default();
                entry.size = Some(entry.size.map_or(*sz, |cur| cur.max(*sz)));
            }
            for (r_off, sz) in &blk.row_heights {
                dst_sh.rows.entry(cursor_row + *r_off).or_default().size = Some(*sz);
            }
            for m in &blk.merges {
                let shifted_m = RangeRef::new(
                    CellRef::new(cursor_row + (m.start.row - blk.src_range.start.row), cursor_col + (m.start.col - blk.src_range.start.col)),
                    CellRef::new(cursor_row + (m.end.row - blk.src_range.start.row), cursor_col + (m.end.col - blk.src_range.start.col)),
                );
                if !dst_sh.merges.contains(&shifted_m) {
                    dst_sh.merges.push(shifted_m);
                }
            }
            let dst_range = RangeRef::new(
                CellRef::new(cursor_row, cursor_col),
                CellRef::new(cursor_row + blk.src_range.height().saturating_sub(1), cursor_col + blk.src_range.width().saturating_sub(1)),
            );
            if let Some(ft_orig) = &blk.formal_table
                && let Some((new_id, new_name)) = tbl_meta
            {
                let mut new_ft = ft_orig.clone();
                new_ft.id = *new_id;
                new_ft.name = new_name.clone();
                new_ft.range = dst_range;
                new_ft.filter.clear();
                dst_sh.tables.retain(|t| !ranges_intersect(t.range, dst_range));
                dst_sh.tables.push(new_ft);
            }
            copied_ranges.push((dst_range, blk.label.clone(), blk.src_origin.clone()));
            copied_summary.push(json!({
                "table": blk.label,
                "from": format!("{}!{}", gridcraft_engine::formula::quote_sheet(&src_sheet_name), blk.src_range.a1()),
                "to": format!("{}!{}", gridcraft_engine::formula::quote_sheet(&dst_sheet_name), dst_range.a1()),
            }));
            if side_by_side {
                cursor_col = dst_range.end.col.saturating_add(2);
            } else {
                cursor_row = dst_range.end.row.saturating_add(2);
            }
        }
        doc.calc.recalc_all(wb);
        doc.revision = doc.revision.wrapping_add(1);
    }
    if let Some(tok) = group_token {
        let _ = app.session.group_end(tok);
    }

    // Record hidden provenance for each copied table (preserving merged origin note if source was merged).
    let next_turn = app.ai_agent.turn_counter.saturating_add(1);
    for (dst_range, lbl, src_origin) in &copied_ranges {
        let origin = match src_origin {
            Some(so) if so.to_ascii_lowercase().contains("merged") || so.to_ascii_lowercase().contains("combined") => {
                format!("copied from {src_sheet_name} ({lbl}; originally {so})")
            }
            _ => format!("copied from {src_sheet_name} ({lbl})"),
        };
        app.ai_agent.table_provenance.retain(|p| !(p.sheet_uid == dst_sheet_uid && range_overlap_area(p.range, *dst_range) > 0));
        app.ai_agent.table_provenance.push(TableProvenance {
            sheet_uid: dst_sheet_uid,
            range: *dst_range,
            origin: origin.clone(),
            last_prompt: elide_text(&app.ai_agent.last_user_prompt, 72),
            history: vec![format!("turn #{next_turn}: {origin}")],
            last_turn: next_turn,
        });
        if dst_was_non_empty && active_is_dst {
            reconcile_table_styles_on_app(app, Some(*dst_range));
        }
    }

    Ok(json!({
        "sourceSheet": src_sheet_name,
        "targetSheet": dst_sheet_name,
        "copiedCount": copied_summary.len(),
        "copied": copied_summary,
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn find_sheet_table_blocks(sh: &gridcraft_engine::model::Sheet) -> Vec<(RangeRef, bool, Option<usize>)> {
    let indicators = detect_sheet_table_indicators(sh);
    let mut blocks: Vec<(RangeRef, bool, Option<usize>)> = indicators
        .into_iter()
        .map(|ind| {
            let ft_idx = if ind.is_formal { sh.tables.iter().position(|ft| ft.range == ind.range) } else { None };
            (ind.range, ind.totals_row.is_some(), ft_idx)
        })
        .collect();
    // Sort so formal tables and wider/larger tables come first (Table 1 first, secondary tables after)
    blocks.sort_by_key(|(r, _, ft_idx)| {
        (std::cmp::Reverse(ft_idx.is_some()), std::cmp::Reverse(r.width() >= 3), std::cmp::Reverse(r.count()), r.start.row, r.start.col)
    });
    blocks
}

#[cfg(not(target_arch = "wasm32"))]
fn is_summary_row_on_sheet(sh: &gridcraft_engine::model::Sheet, row: u32, c0: u32, c1: u32) -> bool {
    for col in c0..=c1 {
        if let Some(cell) = sh.cell(CellRef::new(row, col))
            && let gridcraft_engine::core::Value::Text(s) = &cell.value
        {
            let low = s.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "total" | "subtotal" | "grand total" | "average") || low.starts_with("total ") || low.starts_with("total ") {
                return true;
            }
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn capture_table_blueprints_from_app(app: &SheetApp) -> std::collections::HashMap<u64, TableStyleBlueprint> {
    let mut map = std::collections::HashMap::new();
    let Ok(doc) = app.session.doc() else {
        return map;
    };
    for sh in &doc.wb.sheets {
        if let Some(bp) = capture_table_blueprint_on_sheet(doc, sh) {
            map.insert(sh.uid.get(), bp);
        }
    }
    map
}

#[cfg(not(target_arch = "wasm32"))]
fn capture_table_blueprint_on_sheet(doc: &gridcraft_engine::DocState, sh: &gridcraft_engine::model::Sheet) -> Option<TableStyleBlueprint> {
    let blocks = find_sheet_table_blocks(sh);
    let &(orig_range, formal_totals, ft_idx) = blocks.first()?;

    let formal_table = ft_idx.and_then(|i| sh.tables.get(i).cloned());

    let mut text_headers = 0usize;
    let mut non_empty_top = 0usize;
    for col in orig_range.start.col..=orig_range.end.col {
        if let Some(cell) = sh.cell(CellRef::new(orig_range.start.row, col)) {
            match &cell.value {
                gridcraft_engine::core::Value::Text(s) if !s.trim().is_empty() => {
                    text_headers += 1;
                    non_empty_top += 1;
                }
                gridcraft_engine::core::Value::Empty if cell.formula.is_none() => {}
                _ => non_empty_top += 1,
            }
        }
    }
    let has_header = orig_range.height() >= 2 && text_headers > 0 && text_headers * 2 >= non_empty_top;
    let header_row = has_header.then_some(orig_range.start.row);
    let data_start_row = if has_header { orig_range.start.row + 1 } else { orig_range.start.row };
    let has_totals = formal_totals
        || (orig_range.end.row > data_start_row && is_summary_row_on_sheet(sh, orig_range.end.row, orig_range.start.col, orig_range.end.col));
    let totals_row = (has_totals && orig_range.end.row > data_start_row).then_some(orig_range.end.row);
    let data_end_row = if totals_row.is_some() { orig_range.end.row - 1 } else { orig_range.end.row };

    let mut col_blueprints = Vec::new();
    for col in orig_range.start.col..=orig_range.end.col {
        let header_text = header_row.and_then(|hr| sh.cell(CellRef::new(hr, col))).map(|c| c.value.display()).unwrap_or_default();
        let header_style = doc.wb.styles.get(sh.style_id(CellRef::new(header_row.unwrap_or(data_start_row), col))).clone();
        let even_data_style = doc.wb.styles.get(sh.style_id(CellRef::new(data_start_row, col))).clone();
        let second_data_row = (data_start_row + 1).min(data_end_row);
        let odd_data_style = doc.wb.styles.get(sh.style_id(CellRef::new(second_data_row, col))).clone();
        let totals_style = totals_row.map(|tr| doc.wb.styles.get(sh.style_id(CellRef::new(tr, col))).clone());

        let data_formula_template =
            sh.cell(CellRef::new(data_start_row, col)).and_then(|c| c.formula.as_ref()).map(|f| (data_start_row, f.text.clone()));

        let mut totals_label = None;
        let mut totals_formula_fn = None;
        if let Some(tr) = totals_row
            && let Some(tcell) = sh.cell(CellRef::new(tr, col))
        {
            if let Some(f) = &tcell.formula {
                if let Some((fn_name, _)) = f.text.split_once('(') {
                    let clean_fn = fn_name.trim().to_ascii_uppercase();
                    if matches!(clean_fn.as_str(), "SUM" | "AVERAGE" | "COUNT" | "MIN" | "MAX" | "SUBTOTAL") {
                        totals_formula_fn = Some(clean_fn);
                    }
                }
            } else if let gridcraft_engine::core::Value::Text(s) = &tcell.value
                && !s.trim().is_empty()
            {
                totals_label = Some(s.to_string());
            }
        }

        let is_numeric_col = data_formula_template.is_some()
            || !matches!(even_data_style.num_fmt.as_str(), "General" | "" | "@")
            || (data_start_row..=data_end_row)
                .any(|r| sh.cell(CellRef::new(r, col)).is_some_and(|c| matches!(c.value, gridcraft_engine::core::Value::Number(_))));

        col_blueprints.push(ColStyleBlueprint {
            header_text,
            header_style,
            even_data_style,
            odd_data_style,
            totals_style,
            data_formula_template,
            totals_label,
            totals_formula_fn,
            is_numeric_col,
        });
    }

    let mut sparkline_templates = Vec::new();
    for sp in &sh.sparklines {
        if sp.cell.row == data_start_row
            && sp.cell.col >= orig_range.start.col
            && sp.cell.col <= orig_range.end.col
            && let Some(src_r) = RangeRef::parse(split_sheet(&sp.source).1)
            && src_r.start.col >= orig_range.start.col
            && src_r.end.col <= orig_range.end.col
        {
            sparkline_templates.push((
                sp.cell.col - orig_range.start.col,
                src_r.start.col - orig_range.start.col,
                src_r.end.col - orig_range.start.col,
                sp.clone(),
            ));
        }
    }

    let mut cond_format_templates = Vec::new();
    for cf in &sh.cond_formats {
        if let Some(r0) = cf.ranges.first()
            && r0.start.col >= orig_range.start.col
            && r0.end.col <= orig_range.end.col
        {
            cond_format_templates.push((r0.start.col - orig_range.start.col, r0.end.col - orig_range.start.col, cf.clone()));
        }
    }

    let mut secondary_tables = Vec::new();
    for &(sec_r, sec_totals, _) in blocks.iter().skip(1) {
        let mut sec_headers = Vec::new();
        let mut first_row_matches_header = false;
        for col in sec_r.start.col..=sec_r.end.col {
            let txt = sh.cell(CellRef::new(sec_r.start.row, col)).map(|c| c.value.display()).unwrap_or_default();
            if col_blueprints.iter().any(|cb| !cb.header_text.is_empty() && cb.header_text.eq_ignore_ascii_case(txt.trim())) {
                first_row_matches_header = true;
            }
            sec_headers.push(txt);
        }
        let sec_start_row = if first_row_matches_header && sec_r.height() >= 2 { sec_r.start.row + 1 } else { sec_r.start.row };
        let sec_has_tot = sec_totals || (sec_r.end.row > sec_start_row && is_summary_row_on_sheet(sh, sec_r.end.row, sec_r.start.col, sec_r.end.col));
        let sec_end_row = if sec_has_tot && sec_r.end.row > sec_start_row { sec_r.end.row - 1 } else { sec_r.end.row };
        let mut data_rows = Vec::new();
        for r in sec_start_row..=sec_end_row {
            let mut row_vals = Vec::new();
            for c in sec_r.start.col..=sec_r.end.col {
                let v = sh.cell(CellRef::new(r, c)).map(|cell| cell.value.clone()).unwrap_or(gridcraft_engine::core::Value::Empty);
                row_vals.push(v);
            }
            data_rows.push(row_vals);
        }
        secondary_tables.push(SecondaryTableSnapshot { range: sec_r, headers: sec_headers, data_rows });
    }

    let data_row_size = sh.rows.get(&data_start_row).and_then(|info| info.size);
    let totals_row_size = totals_row.and_then(|tr| sh.rows.get(&tr).and_then(|info| info.size));

    Some(TableStyleBlueprint {
        formal_table,
        orig_range,
        header_row,
        data_start_row,
        data_end_row,
        totals_row,
        data_row_size,
        totals_row_size,
        col_blueprints,
        sparkline_templates,
        cond_format_templates,
        secondary_tables,
    })
}

/// Shift row numbers inside a row-level formula template (e.g. `SUM(C5:F5)` or `(F5-C5)/C5`)
/// from `from_row` (0-indexed) to `to_row` (0-indexed).
#[cfg(not(target_arch = "wasm32"))]
fn shift_row_formula(formula_text: &str, from_row: u32, to_row: u32) -> String {
    let from_1 = (from_row + 1).to_string();
    let to_1 = (to_row + 1).to_string();
    let bytes = formula_text.as_bytes();
    let mut out = String::with_capacity(formula_text.len() + 4);
    let mut i = 0;
    while i < bytes.len() {
        let prev_ok = if i == 0 {
            true
        } else {
            let p = bytes[i - 1] as char;
            !p.is_ascii_alphanumeric() && p != '_'
        };
        if prev_ok {
            let mut j = i;
            if j < bytes.len() && bytes[j] == b'$' {
                j += 1;
            }
            let col_start = j;
            while j < bytes.len() && (bytes[j] as char).is_ascii_alphabetic() {
                j += 1;
            }
            let col_len = j - col_start;
            if (1..=3).contains(&col_len) {
                let mut k = j;
                if k < bytes.len() && bytes[k] == b'$' {
                    k += 1;
                }
                if formula_text[k..].starts_with(&from_1) {
                    let after_idx = k + from_1.len();
                    let next_ok = if after_idx >= bytes.len() {
                        true
                    } else {
                        let nx = bytes[after_idx] as char;
                        !nx.is_ascii_digit() && nx != '('
                    };
                    if next_ok {
                        out.push_str(&formula_text[i..k]);
                        out.push_str(&to_1);
                        i = after_idx;
                        continue;
                    }
                }
            }
        }
        if let Some(ch) = formula_text[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Apply Table 1's captured style blueprint to the merged/expanded table on the active sheet so
/// 100% of rows and columns match Table 1's font, fill, border, alignment, numberFormat, formulas,
/// conditional formatting, and sparklines!
#[cfg(not(target_arch = "wasm32"))]
fn apply_table_blueprint_on_sheet(app: &mut SheetApp, active_idx: usize, merge_requested: bool) -> bool {
    let sheet_uid = app.session.doc().ok().and_then(|d| d.wb.sheet(active_idx)).map(|s| s.uid.get());
    let Some(bp) = sheet_uid.and_then(|u| app.ai_agent.table_blueprints.get(&u).cloned()) else {
        return false;
    };
    let Ok(doc) = app.session.doc_mut() else {
        return false;
    };
    let wb = Arc::make_mut(&mut doc.wb);
    let Some(sh) = wb.sheet(active_idx) else {
        return false;
    };
    let formal_restyled = match (&bp.formal_table, sh.tables.first()) {
        (Some(old), Some(cur)) => old.style != cur.style,
        (None, Some(_)) => true,
        _ => false,
    };
    if formal_restyled {
        return false;
    }

    let cell_has_val = |sheet: &gridcraft_engine::model::Sheet, r: u32, c: u32| -> bool {
        sheet.cell(CellRef::new(r, c)).is_some_and(|cell| !cell.value.is_empty() || cell.formula.is_some())
    };

    // Determine current bounds of the primary table starting near `bp.orig_range.start`
    let Some(used) = sh.used_range() else {
        return false;
    };
    let start_row = bp.orig_range.start.row.min(used.end.row);
    let start_col = bp.orig_range.start.col.min(used.end.col);
    let mut end_col = bp.orig_range.end.col;
    for c in bp.orig_range.start.col..=used.end.col {
        if cell_has_val(sh, start_row, c) || cell_has_val(sh, bp.data_start_row, c) {
            end_col = end_col.max(c);
        }
    }

    // Scan contiguous non-empty rows starting at `start_row`
    let mut end_row = start_row;
    let mut r_cursor = start_row;
    while r_cursor <= used.end.row {
        let row_non_empty = (start_col..=end_col).any(|c| cell_has_val(sh, r_cursor, c));
        if row_non_empty {
            end_row = r_cursor;
            r_cursor += 1;
        } else {
            // Check if the AI left a 1-row gap before appending rows right under `bp.orig_range`
            let next_row_in_same_cols = r_cursor < used.end.row && (start_col..=end_col).filter(|&c| cell_has_val(sh, r_cursor + 1, c)).count() >= 3;
            if next_row_in_same_cols && r_cursor <= bp.orig_range.end.row + 1 {
                r_cursor += 1;
            } else {
                break;
            }
        }
    }

    // If `merge_requested` is true and the AI did not yet append the secondary table's rows into Table 1,
    // automatically append compatible rows from `bp.secondary_tables`!
    let orig_data_count = bp.data_end_row.saturating_sub(bp.data_start_row) + 1;
    let cur_total_rows = end_row.saturating_sub(start_row) + 1;
    let table_did_not_grow = cur_total_rows <= bp.orig_range.height();

    if merge_requested
        && !bp.secondary_tables.is_empty()
        && table_did_not_grow
        && let Some(sh_mut) = wb.sheet_mut(active_idx)
    {
        let mut insert_row = bp.data_end_row + 1;
        for sec in &bp.secondary_tables {
            for sec_row_vals in &sec.data_rows {
                let non_empty_count = sec_row_vals.iter().filter(|v| !v.is_empty()).count();
                if non_empty_count == 0 {
                    continue;
                }
                for (sec_ci, val) in sec_row_vals.iter().enumerate() {
                    if val.is_empty() {
                        continue;
                    }
                    // Map secondary column to primary table column by header name or position
                    let sec_hdr = sec.headers.get(sec_ci).map(|s| s.trim()).unwrap_or("");
                    let target_col_off = bp
                        .col_blueprints
                        .iter()
                        .position(|cb| !sec_hdr.is_empty() && !cb.header_text.is_empty() && cb.header_text.eq_ignore_ascii_case(sec_hdr))
                        .unwrap_or(sec_ci);
                    let target_col = start_col + target_col_off as u32;
                    if target_col <= end_col {
                        sh_mut.set_cell(CellRef::new(insert_row, target_col), gridcraft_engine::model::Cell::value(val.clone()));
                    }
                }
                end_row = end_row.max(insert_row);
                insert_row += 1;
            }
        }
    }

    // Remove any middle `Total` summary row that got trapped between `data_start_row` and `end_row`
    // when new rows were appended below the original `Totals` row!
    if let Some(sh_mut) = wb.sheet_mut(active_idx) {
        let mut r = bp.data_start_row;
        while r < end_row {
            let is_mid_total = is_summary_row_on_sheet(sh_mut, r, start_col, end_col)
                || (bp.totals_row == Some(r)
                    && (start_col..=end_col).any(|c| {
                        sh_mut
                            .cell(CellRef::new(r, c))
                            .and_then(|cell| cell.formula.as_ref())
                            .is_some_and(|f| f.text.to_ascii_uppercase().starts_with("SUM("))
                    }));
            if is_mid_total {
                for shift_r in r..end_row {
                    for c in start_col..=end_col {
                        let next_cell = sh_mut.cell(CellRef::new(shift_r + 1, c)).cloned().unwrap_or_default();
                        sh_mut.set_cell(CellRef::new(shift_r, c), next_cell);
                    }
                }
                for c in start_col..=end_col {
                    sh_mut.set_cell(CellRef::new(end_row, c), gridcraft_engine::model::Cell::default());
                }
                end_row = end_row.saturating_sub(1);
            } else {
                r += 1;
            }
        }
    }

    // Determine `data_start_row`, `data_end_row`, and `totals_row` on the merged table
    let data_start_row = bp.data_start_row;
    let bottom_is_summary = wb.sheet(active_idx).is_some_and(|s| end_row > data_start_row && is_summary_row_on_sheet(s, end_row, start_col, end_col));

    let (data_end_row, totals_row) = if bottom_is_summary {
        (end_row - 1, Some(end_row))
    } else if bp.totals_row.is_some() {
        let new_tot_row = end_row + 1;
        end_row = new_tot_row;
        (new_tot_row - 1, Some(new_tot_row))
    } else {
        (end_row, None)
    };

    let target_range = RangeRef::new(CellRef::new(start_row, start_col), CellRef::new(end_row, end_col));

    // If tables were merged (or if secondary tables overlapped/were absorbed), clear any leftover cells & styles
    // from `bp.secondary_tables` that lie outside `target_range`!
    let merged_happened = merge_requested || (data_end_row.saturating_sub(data_start_row) + 1) > orig_data_count;
    if merged_happened && let Some(sh_mut) = wb.sheet_mut(active_idx) {
        for sec in &bp.secondary_tables {
            let sec_overlaps = sec.range.end.row >= target_range.start.row && sec.range.start.row <= target_range.end.row + 4;
            if merge_requested || sec_overlaps {
                for r in sec.range.start.row..=sec.range.end.row {
                    for c in sec.range.start.col..=sec.range.end.col {
                        let at = CellRef::new(r, c);
                        if !target_range.contains(at) {
                            sh_mut.set_cell(at, gridcraft_engine::model::Cell::default());
                        }
                    }
                }
            }
        }
    }

    // Intern all blueprint styles into `wb.styles` first so we have their `StyleId`s ready
    let fallback_cb = bp.col_blueprints.last().cloned();
    let mut resolved_col_styles = Vec::new();
    for col in start_col..=end_col {
        let col_off = (col - start_col) as usize;
        let hdr_txt = bp.header_row.and_then(|hr| wb.sheet(active_idx)?.cell(CellRef::new(hr, col))).map(|c| c.value.display()).unwrap_or_default();
        let cb = bp
            .col_blueprints
            .get(col_off)
            .or_else(|| bp.col_blueprints.iter().find(|x| !hdr_txt.is_empty() && x.header_text.eq_ignore_ascii_case(hdr_txt.trim())))
            .or(fallback_cb.as_ref());
        let Some(cb) = cb else {
            continue;
        };
        let hdr_id = wb.styles.intern(cb.header_style.clone());
        let even_id = wb.styles.intern(cb.even_data_style.clone());
        let odd_id = wb.styles.intern(cb.odd_data_style.clone());
        let tot_id = wb.styles.intern(cb.totals_style.clone().unwrap_or_else(|| cb.even_data_style.clone()));
        resolved_col_styles.push((col, cb.clone(), hdr_id, even_id, odd_id, tot_id));
    }

    // Apply styles, number formats, row formulas, totals formulas, formal table, cond_formats, and sparklines!
    if let Some(sh_mut) = wb.sheet_mut(active_idx) {
        let mut header_names = Vec::new();
        for (col, cb, hdr_id, even_id, odd_id, tot_id) in &resolved_col_styles {
            let col = *col;
            // 1. Header Row
            if let Some(hr) = bp.header_row {
                let at = CellRef::new(hr, col);
                let mut cell = sh_mut.cell(at).cloned().unwrap_or_default();
                if cell.value.is_empty() && !cb.header_text.is_empty() {
                    cell.value = gridcraft_engine::core::Value::text(cb.header_text.clone());
                }
                header_names.push(cell.value.display());
                cell.style = *hdr_id;
                sh_mut.set_cell(at, cell);
            } else {
                header_names.push(cb.header_text.clone());
            }

            // 2. Data Rows (`data_start_row..=data_end_row`)
            for row in data_start_row..=data_end_row {
                let at = CellRef::new(row, col);
                let st_id = if (row - data_start_row) % 2 == 0 { *even_id } else { *odd_id };
                let mut cell = sh_mut.cell(at).cloned().unwrap_or_default();

                // If this column has a row formula template (e.g. `=SUM(C5:F5)` or `=(F5-C5)/C5`)
                // and the cell is empty or was previously a Totals formula, populate the shifted row formula!
                let has_old_sum_range = cell.formula.as_ref().is_some_and(|f| {
                    let up = f.text.to_ascii_uppercase();
                    up.starts_with("SUM(") && !cb.data_formula_template.as_ref().is_some_and(|(_, t)| t.to_ascii_uppercase().starts_with("SUM("))
                });
                if (cell.value.is_empty() && cell.formula.is_none()) || has_old_sum_range {
                    if let Some((tmpl_row, tmpl_formula)) = &cb.data_formula_template {
                        let shifted = shift_row_formula(tmpl_formula, *tmpl_row, row);
                        cell.value = gridcraft_engine::core::Value::Empty;
                        cell.formula = Some(Arc::new(gridcraft_engine::model::Formula::new(&shifted)));
                    }
                } else if let Some((tmpl_row, tmpl_formula)) = &cb.data_formula_template
                    && cell.formula.is_some()
                {
                    // Ensure existing formula on shifted rows points to its own `row`
                    let shifted = shift_row_formula(tmpl_formula, *tmpl_row, row);
                    cell.formula = Some(Arc::new(gridcraft_engine::model::Formula::new(&shifted)));
                } else if cb.is_numeric_col
                    && cell.formula.is_none()
                    && let gridcraft_engine::core::Value::Text(s) = &cell.value
                {
                    let cleaned = s.trim().trim_start_matches(['$', '€', '£', '¥']).trim_start_matches("Rp").trim();
                    let is_pct = cleaned.ends_with('%');
                    let num_part = cleaned.trim_end_matches('%').replace(',', "");
                    if let Ok(mut parsed_n) = num_part.trim().parse::<f64>() {
                        if is_pct && cb.even_data_style.num_fmt.as_str().contains('%') && parsed_n.abs() > 1.0 {
                            parsed_n /= 100.0;
                        }
                        cell.value = gridcraft_engine::core::Value::Number(parsed_n);
                    }
                }

                cell.style = st_id;
                sh_mut.set_cell(at, cell);
            }

            // 3. Totals Row (`totals_row`)
            if let Some(tr) = totals_row {
                let at = CellRef::new(tr, col);
                let mut cell = sh_mut.cell(at).cloned().unwrap_or_default();
                if let Some(fn_name) = &cb.totals_formula_fn {
                    let col_let = col_to_letters(col);
                    let f_str = format!("{fn_name}({col_let}{}:{col_let}{})", data_start_row + 1, data_end_row + 1);
                    cell.value = gridcraft_engine::core::Value::Empty;
                    cell.formula = Some(Arc::new(gridcraft_engine::model::Formula::new(&f_str)));
                } else if let Some(lbl) = &cb.totals_label {
                    cell.value = gridcraft_engine::core::Value::text(lbl.clone());
                    cell.formula = None;
                }
                cell.style = *tot_id;
                sh_mut.set_cell(at, cell);
            }
        }

        // 4. Resize formal `Table` in `sh_mut.tables` to cover `target_range` and remove absorbed secondary tables
        let build_table_cols = |existing: &[gridcraft_engine::model::TableColumn], names: &[String]| -> Vec<gridcraft_engine::model::TableColumn> {
            names
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    if let Some(mut ex) = existing.get(i).cloned() {
                        if !n.is_empty() {
                            ex.name = n.clone();
                        }
                        ex
                    } else {
                        gridcraft_engine::model::TableColumn {
                            name: if n.is_empty() { format!("Column{}", i + 1) } else { n.clone() },
                            totals: gridcraft_engine::model::TotalsFn::None,
                            totals_label: None,
                            formula: None,
                            unique_name: None,
                            query_field_id: None,
                            xml: None,
                        }
                    }
                })
                .collect()
        };

        if let Some(mut ft) = bp.formal_table.clone() {
            ft.range = target_range;
            ft.header_row = bp.header_row.is_some();
            ft.totals_row = totals_row.is_some();
            ft.columns = build_table_cols(&ft.columns, &header_names);
            sh_mut.tables = vec![ft];
        } else if !sh_mut.tables.is_empty() {
            let new_cols = build_table_cols(&sh_mut.tables[0].columns, &header_names);
            sh_mut.tables[0].range = target_range;
            sh_mut.tables[0].totals_row = totals_row.is_some();
            sh_mut.tables[0].columns = new_cols;
            if merged_happened {
                sh_mut.tables.truncate(1);
            }
        }

        // 5. Extend Conditional Formatting (`sh_mut.cond_formats`) to cover `data_start_row..=data_end_row`
        if !bp.cond_format_templates.is_empty() {
            let mut new_cfs = Vec::new();
            for (c0_off, c1_off, cf_tmpl) in &bp.cond_format_templates {
                let c0 = (start_col + *c0_off).min(end_col);
                let c1 = (start_col + *c1_off).min(end_col);
                let mut updated = cf_tmpl.clone();
                updated.ranges = vec![RangeRef::new(CellRef::new(data_start_row, c0), CellRef::new(data_end_row, c1))];
                new_cfs.push(updated);
            }
            sh_mut.cond_formats = new_cfs;
        }

        // 6. Extend Sparklines (`sh_mut.sparklines`) to cover every row in `data_start_row..=data_end_row`
        if !bp.sparkline_templates.is_empty() {
            let mut new_sps = Vec::new();
            for (sp_col_off, src_c0_off, src_c1_off, sp_tmpl) in &bp.sparkline_templates {
                let sp_col = start_col + *sp_col_off;
                let src_c0 = start_col + *src_c0_off;
                let src_c1 = start_col + *src_c1_off;
                if sp_col <= end_col && src_c1 <= end_col {
                    for row in data_start_row..=data_end_row {
                        let mut sp = sp_tmpl.clone();
                        sp.cell = CellRef::new(row, sp_col);
                        sp.source = RangeRef::new(CellRef::new(row, src_c0), CellRef::new(row, src_c1)).a1();
                        new_sps.push(sp);
                    }
                }
            }
            sh_mut.sparklines = new_sps;
        }
    }

    doc.calc.recalc_all(wb);
    true
}

/// Compute the full A1 range actually written by `range.setValues` / `cell.set` parameters,
/// expanding a top-left anchor cell (e.g. `"A15"`) by the dimensions of a 2D `values` matrix.
#[cfg(not(target_arch = "wasm32"))]
fn written_range_from_params(params: &Value) -> Option<String> {
    let raw = params.get("range").or_else(|| params.get("cell")).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())?;
    let base = RangeRef::parse(split_sheet(raw).1)?;
    let (mut end_row, mut end_col) = (base.end.row, base.end.col);
    if let Some(rows) = params.get("values").and_then(Value::as_array)
        && !rows.is_empty()
    {
        let nrows = rows.len() as u32;
        let ncols = rows.iter().filter_map(Value::as_array).map(Vec::len).max().unwrap_or(0) as u32;
        if nrows > 0 {
            end_row = end_row.max(base.start.row.saturating_add(nrows - 1));
        }
        if ncols > 0 {
            end_col = end_col.max(base.start.col.saturating_add(ncols - 1));
        }
    }
    Some(RangeRef::new(base.start, CellRef::new(end_row, end_col)).a1())
}

#[cfg(not(target_arch = "wasm32"))]
fn is_total_row_label_for_reconcile(label: &str) -> bool {
    if crate::ai_tools::report_is_total_label(label) {
        return true;
    }
    let low = label.trim().to_ascii_lowercase();
    let extras = ["jumlah", "keseluruhan", "ringkasan", "rata-rata", "summary", "average"];
    extras.iter().any(|word| low == *word || low.starts_with(&format!("{word} ")) || low.starts_with(&format!("{word}:")))
}

#[cfg(not(target_arch = "wasm32"))]
fn row_leftmost_text_label(sh: &gridcraft_engine::model::Sheet, row: u32, c0: u32, c1: u32) -> Option<String> {
    for col in c0..=c1 {
        let Some(cell) = sh.cell(CellRef::new(row, col)) else {
            continue;
        };
        if cell.value.is_empty() && cell.formula.is_none() {
            continue;
        }
        return match &cell.value {
            gridcraft_engine::core::Value::Text(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            _ => None,
        };
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn cell_has_aggregate_formula(cell: &gridcraft_engine::model::Cell) -> bool {
    let Some(f) = &cell.formula else {
        return false;
    };
    let up = f.text.trim().trim_start_matches('=').to_ascii_uppercase();
    ["SUM(", "SUBTOTAL(", "AVERAGE(", "AVG("].iter().any(|prefix| up.starts_with(prefix))
}

#[cfg(not(target_arch = "wasm32"))]
fn classify_reconcile_rows(
    sh: &gridcraft_engine::model::Sheet,
    data_start_row: u32,
    end_row: u32,
    c0: u32,
    c1: u32,
) -> Vec<crate::ai_tools::ReportRowRole> {
    let row_count = (end_row.saturating_sub(data_start_row) + 1) as usize;
    let mut rows_json: Vec<Vec<Value>> = Vec::with_capacity(row_count);
    let mut labels: Vec<Option<String>> = Vec::with_capacity(row_count);

    for r in data_start_row..=end_row {
        let mut row_vals = Vec::with_capacity((c1 - c0 + 1) as usize);
        for c in c0..=c1 {
            let v = match sh.cell(CellRef::new(r, c)) {
                Some(cell) if cell.formula.is_some() => {
                    let txt = cell.formula.as_ref().map(|f| format!("={}", f.text)).unwrap_or_default();
                    Value::String(txt)
                }
                Some(cell) => match &cell.value {
                    gridcraft_engine::core::Value::Text(s) => Value::String(s.to_string()),
                    gridcraft_engine::core::Value::Number(n) => json!(n),
                    gridcraft_engine::core::Value::Bool(b) => Value::Bool(*b),
                    gridcraft_engine::core::Value::Empty => Value::Null,
                    other => Value::String(other.display()),
                },
                None => Value::Null,
            };
            row_vals.push(v);
        }
        rows_json.push(row_vals);
        labels.push(row_leftmost_text_label(sh, r, c0, c1));
    }

    let sections = crate::ai_tools::report_section_flags(&rows_json);
    let mut total_flags: Vec<bool> =
        labels.iter().enumerate().map(|(idx, lbl)| !sections[idx] && lbl.as_deref().is_some_and(is_total_row_label_for_reconcile)).collect();

    // Also catch an unlabelled bottom aggregate row (e.g. `"" | "" | =SUM(...)`) when earlier rows
    // do not use aggregate formulas in those columns.
    if row_count >= 2 && !total_flags[row_count - 1] && !sections[row_count - 1] && labels[row_count - 1].is_none() {
        let last_r = end_row;
        let last_has_agg = (c0..=c1).any(|c| {
            let last_agg = sh.cell(CellRef::new(last_r, c)).is_some_and(cell_has_aggregate_formula);
            let earlier_agg = (data_start_row..last_r).any(|r| sh.cell(CellRef::new(r, c)).is_some_and(cell_has_aggregate_formula));
            last_agg && !earlier_agg
        });
        if last_has_agg {
            total_flags[row_count - 1] = true;
        }
    }

    let last_total = total_flags.iter().rposition(|flag| *flag);
    (0..row_count)
        .map(|idx| {
            if sections[idx] {
                crate::ai_tools::ReportRowRole::Section
            } else if total_flags[idx] {
                if Some(idx) == last_total { crate::ai_tools::ReportRowRole::GrandTotal } else { crate::ai_tools::ReportRowRole::Subtotal }
            } else {
                crate::ai_tools::ReportRowRole::LineItem
            }
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn row_looks_like_total_style(wb: &gridcraft_engine::model::Workbook, sh: &gridcraft_engine::model::Sheet, row: u32, c0: u32, c1: u32) -> bool {
    let width = (c1 - c0 + 1) as usize;
    let mut bold_cnt = 0usize;
    let mut double_bottom = false;
    for col in c0..=c1 {
        let st = wb.styles.get(sh.style_id(CellRef::new(row, col)));
        if st.font.bold {
            bold_cnt += 1;
        }
        if st.borders.bottom.style == gridcraft_engine::model::BorderStyle::Double {
            double_bottom = true;
        }
    }
    double_bottom || (bold_cnt >= 2 && bold_cnt * 2 >= width)
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_reconcile_table_blocks(sh: &gridcraft_engine::model::Sheet, written: Option<RangeRef>) -> Vec<RangeRef> {
    let Some(used) = sh.used_range() else {
        return Vec::new();
    };
    let cell_has_content = |r: u32, c: u32| sh.cell(CellRef::new(r, c)).is_some_and(|cell| !cell.value.is_empty() || cell.formula.is_some());
    let mut out: Vec<RangeRef> = Vec::new();

    // Include any formal Excel table touched/overlapped by `written` (expanding contiguous rows appended below it).
    if let Some(wr) = written {
        for ft in &sh.tables {
            let cols_overlap = wr.start.col <= ft.range.end.col && wr.end.col >= ft.range.start.col;
            let rows_touch = wr.start.row <= ft.range.end.row.saturating_add(1) && wr.end.row >= ft.range.start.row;
            if cols_overlap && rows_touch {
                let mut end_row = ft.range.end.row;
                let mut r = end_row.saturating_add(1);
                while r <= used.end.row && (ft.range.start.col..=ft.range.end.col).any(|c| cell_has_content(r, c)) {
                    end_row = r;
                    r += 1;
                }
                let range = RangeRef::new(ft.range.start, CellRef::new(end_row, ft.range.end.col));
                if !out.contains(&range) {
                    out.push(range);
                }
            }
        }
    }

    let blocks = find_sheet_table_blocks(sh);
    if let Some(wr) = written {
        let expanded =
            RangeRef::new(CellRef::new(wr.start.row.saturating_sub(1), wr.start.col), CellRef::new(wr.end.row.saturating_add(1), wr.end.col));
        for (br, _, _) in blocks {
            if ranges_intersect(br, expanded) && !out.iter().any(|existing| ranges_intersect(*existing, br)) {
                out.push(br);
            }
        }
    } else {
        for (br, _, _) in blocks {
            if !out.contains(&br) {
                out.push(br);
            }
        }
    }
    out
}

/// Reconcile stale table row styles across one or all affected tables on the active sheet after
/// value writes, pastes, or table merges (`write_range`, `set_cell`, `range.setValues`, `edit.paste`):
/// - Never alters custom header row styles.
/// - Clears stale bold / double-border / tall-row-height formatting from rows that used to be a
///   `TOTAL` row and were overwritten by newly appended line items (e.g. adding 5 products after 10,
///   or merging two tables into Table 2).
/// - Propagates existing column formats, alignment, borders, zebra fills, and row heights to newly
///   appended unstyled line items.
/// - Styles any moved/new `GrandTotal` (or `Subtotal`) row using the previous total row's style
///   (preserving custom fills/borders/fonts) or a crisp bold + thin subtle slate fallback.
/// - Extends active `AutoFilter`, formal `Table`, and `CondFormat` ranges to cover the new rows.
#[cfg(not(target_arch = "wasm32"))]
fn reconcile_table_styles_on_app(app: &mut SheetApp, written_range: Option<RangeRef>) -> bool {
    let bp_opt = app
        .session
        .doc()
        .ok()
        .and_then(|d| d.wb.sheet(d.wb.active_sheet()))
        .and_then(|sh| app.ai_agent.table_blueprints.get(&sh.uid.get()).cloned());
    let Ok(doc) = app.session.doc_mut() else {
        return false;
    };
    let wb = Arc::make_mut(&mut doc.wb);
    let active_idx = wb.active_sheet();
    let target_blocks = wb.sheet(active_idx).map(|sh| resolve_reconcile_table_blocks(sh, written_range)).unwrap_or_default();
    let mut any_changed = false;
    for block_range in target_blocks {
        if reconcile_single_table_block_on_wb(wb, active_idx, bp_opt.as_ref(), block_range, written_range) {
            any_changed = true;
        }
    }
    if any_changed {
        doc.revision = doc.revision.wrapping_add(1);
    }
    any_changed
}

#[cfg(not(target_arch = "wasm32"))]
fn reconcile_single_table_block_on_wb(
    wb: &mut gridcraft_engine::model::Workbook,
    active_idx: usize,
    bp_opt: Option<&TableStyleBlueprint>,
    block_range: RangeRef,
    written_range: Option<RangeRef>,
) -> bool {
    use gridcraft_engine::model::{BorderLine, BorderStyle, Color, Style, StyleId};

    // --- Phase 1: Inspect the active sheet (immutable borrow) and compute target styles ---
    struct Plan {
        block_range: RangeRef,
        data_start_row: u32,
        roles: Vec<crate::ai_tools::ReportRowRole>,
        even_styles: Vec<Style>,
        odd_styles: Vec<Style>,
        total_styles: Vec<Style>,
        subtotal_styles: Vec<Style>,
        data_row_size: Option<f32>,
        total_row_size: Option<f32>,
        bp_old_totals_row: Option<u32>,
        reconcile_line_rows: Vec<(u32, bool)>,
        reconcile_grand_total_rows: Vec<u32>,
        reconcile_subtotal_rows: Vec<u32>,
        last_data_row: u32,
        has_grand_total: bool,
    }

    let plan = {
        let Some(sh) = wb.sheet(active_idx) else {
            return false;
        };
        if block_range.height() < 3 || block_range.width() < 2 {
            return false;
        }
        let c0 = block_range.start.col;
        let c1 = block_range.end.col;
        let ncols = (c1 - c0 + 1) as usize;

        let matching_bp = bp_opt.filter(|bp| {
            bp.orig_range.start.col == c0
                && bp.orig_range.end.col == c1
                && bp.orig_range.start.row == block_range.start.row
                && bp.col_blueprints.len() == ncols
        });

        let has_header = if let Some(bp) = matching_bp {
            bp.header_row.is_some()
        } else {
            let mut text_headers = 0usize;
            let mut non_empty_top = 0usize;
            for col in c0..=c1 {
                if let Some(cell) = sh.cell(CellRef::new(block_range.start.row, col)) {
                    match &cell.value {
                        gridcraft_engine::core::Value::Text(s) if !s.trim().is_empty() => {
                            text_headers += 1;
                            non_empty_top += 1;
                        }
                        gridcraft_engine::core::Value::Empty if cell.formula.is_none() => {}
                        _ => non_empty_top += 1,
                    }
                }
            }
            text_headers > 0 && text_headers * 2 >= non_empty_top
        };
        let data_start_row = if has_header { block_range.start.row + 1 } else { block_range.start.row };
        if block_range.end.row <= data_start_row {
            return false;
        }

        // Skip completely unformatted raw data dumps where neither the sheet nor the blueprint has any style.
        let sheet_has_style =
            (block_range.start.row..=block_range.end.row).any(|r| (c0..=c1).any(|c| sh.style_id(CellRef::new(r, c)) != StyleId::DEFAULT));
        let bp_has_style = matching_bp.is_some_and(|bp| {
            bp.col_blueprints.iter().any(|cb| {
                cb.header_style != Style::default()
                    || cb.even_data_style != Style::default()
                    || cb.totals_style.as_ref().is_some_and(|ts| *ts != Style::default())
            })
        });
        if !sheet_has_style && !bp_has_style {
            return false;
        }

        let roles = classify_reconcile_rows(sh, data_start_row, block_range.end.row, c0, c1);
        let row_in_written = |r: u32| written_range.is_none_or(|wr| r >= wr.start.row && r <= wr.end.row);
        let bp_old_totals_row = matching_bp.and_then(|bp| bp.totals_row);

        // Pick clean template data rows (even & odd parity) from existing untouched LineItem rows first.
        let pick_template_row = |want_parity: u32| -> Option<u32> {
            let is_clean = |r: u32, role: crate::ai_tools::ReportRowRole| {
                role == crate::ai_tools::ReportRowRole::LineItem
                    && (r - data_start_row) % 2 == want_parity
                    && bp_old_totals_row != Some(r)
                    && !row_looks_like_total_style(wb, sh, r, c0, c1)
            };
            // 1. Clean row outside `written_range`
            for (idx, &role) in roles.iter().enumerate() {
                let r = data_start_row + idx as u32;
                if is_clean(r, role) && !row_in_written(r) {
                    return Some(r);
                }
            }
            // 2. Clean styled row anywhere in `LineItem`
            for (idx, &role) in roles.iter().enumerate() {
                let r = data_start_row + idx as u32;
                let has_any_style = (c0..=c1).any(|c| sh.style_id(CellRef::new(r, c)) != StyleId::DEFAULT);
                if is_clean(r, role) && has_any_style {
                    return Some(r);
                }
            }
            // 3. Any clean row in `LineItem`
            for (idx, &role) in roles.iter().enumerate() {
                let r = data_start_row + idx as u32;
                if is_clean(r, role) {
                    return Some(r);
                }
            }
            None
        };

        let even_row = pick_template_row(0).or_else(|| pick_template_row(1));
        let odd_row = pick_template_row(1).or(even_row);

        let read_row_styles = |r: u32| -> Vec<Style> { (c0..=c1).map(|c| wb.styles.get(sh.style_id(CellRef::new(r, c))).clone()).collect() };

        let even_styles: Vec<Style> = if let Some(r) = even_row {
            read_row_styles(r)
        } else if let Some(bp) = matching_bp {
            bp.col_blueprints.iter().map(|cb| cb.even_data_style.clone()).collect()
        } else {
            vec![Style::default(); ncols]
        };
        let odd_styles: Vec<Style> = if let Some(r) = odd_row {
            read_row_styles(r)
        } else if let Some(bp) = matching_bp {
            bp.col_blueprints.iter().map(|cb| cb.odd_data_style.clone()).collect()
        } else {
            even_styles.clone()
        };
        let data_row_size = even_row.and_then(|r| sh.rows.get(&r).and_then(|info| info.size)).or_else(|| matching_bp.and_then(|bp| bp.data_row_size));

        // Capture the previous TOTAL row's style BEFORE resetting stale rows so custom fills/borders survive.
        let mut total_proto: Option<(Vec<Style>, Option<f32>)> = None;
        for (idx, &role) in roles.iter().enumerate() {
            let r = data_start_row + idx as u32;
            if role == crate::ai_tools::ReportRowRole::LineItem && (bp_old_totals_row == Some(r) || row_looks_like_total_style(wb, sh, r, c0, c1)) {
                let styles = read_row_styles(r);
                if styles.iter().any(|s| s.font.bold || s.borders.bottom.style == BorderStyle::Double) {
                    total_proto = Some((styles, sh.rows.get(&r).and_then(|info| info.size)));
                    break;
                }
            }
        }
        if total_proto.is_none() {
            for (idx, &role) in roles.iter().enumerate() {
                let r = data_start_row + idx as u32;
                if role == crate::ai_tools::ReportRowRole::GrandTotal && row_looks_like_total_style(wb, sh, r, c0, c1) {
                    total_proto = Some((read_row_styles(r), sh.rows.get(&r).and_then(|info| info.size)));
                    break;
                }
            }
        }
        if total_proto.is_none()
            && let Some(bp) = matching_bp
            && bp.col_blueprints.iter().any(|cb| cb.totals_style.is_some())
        {
            let styles =
                bp.col_blueprints.iter().enumerate().map(|(ci, cb)| cb.totals_style.clone().unwrap_or_else(|| even_styles[ci].clone())).collect();
            total_proto = Some((styles, bp.totals_row_size));
        }

        let last_grand_total_row =
            roles.iter().rposition(|r| *r == crate::ai_tools::ReportRowRole::GrandTotal).map(|idx| data_start_row + idx as u32);

        let subtle_total_line = BorderLine { style: BorderStyle::Thin, color: Color::rgb(0x94, 0xA3, 0xB8) };
        let subtle_sub_line = BorderLine { style: BorderStyle::Thin, color: Color::rgb(0xCB, 0xD5, 0xE1) };

        let (total_styles, total_row_size) = if let Some((mut proto, proto_size)) = total_proto {
            for (ci, st) in proto.iter_mut().enumerate() {
                st.font.bold = true;
                if st.num_fmt.as_str() == "General" && even_styles[ci].num_fmt.as_str() != "General" {
                    let col = c0 + ci as u32;
                    let gt_is_numeric = last_grand_total_row
                        .and_then(|gt| sh.cell(CellRef::new(gt, col)))
                        .is_some_and(|cell| cell.formula.is_some() || matches!(cell.value, gridcraft_engine::core::Value::Number(_)));
                    if gt_is_numeric {
                        st.num_fmt = even_styles[ci].num_fmt.clone();
                        st.align = even_styles[ci].align;
                    }
                }
            }
            let sz = proto_size.or_else(|| data_row_size.map(|s| s.max(32.0)));
            (proto, sz)
        } else {
            let styles = even_styles
                .iter()
                .map(|base| {
                    let mut st = base.clone();
                    st.font.bold = true;
                    st.borders.top = subtle_total_line;
                    st.borders.bottom = subtle_total_line;
                    st
                })
                .collect();
            let sz = data_row_size.map(|s| s.max(32.0));
            (styles, sz)
        };

        let subtotal_styles: Vec<Style> = even_styles
            .iter()
            .map(|base| {
                let mut st = base.clone();
                st.font.bold = true;
                st.borders.top = subtle_sub_line;
                st.borders.bottom = subtle_sub_line;
                st
            })
            .collect();

        let mut reconcile_line_rows: Vec<(u32, bool)> = Vec::new();
        let mut reconcile_grand_total_rows: Vec<u32> = Vec::new();
        let mut reconcile_subtotal_rows: Vec<u32> = Vec::new();

        for (idx, &role) in roles.iter().enumerate() {
            let r = data_start_row + idx as u32;
            let in_written = row_in_written(r);
            match role {
                crate::ai_tools::ReportRowRole::LineItem => {
                    let tmpl_row = if (r - data_start_row).is_multiple_of(2) { &even_styles } else { &odd_styles };
                    let mut has_double_bottom = false;
                    let mut has_extra_border_with_bold = false;
                    let mut bold_excess_cnt = 0usize;
                    let mut has_default_when_styled = false;
                    for (ci, tmpl) in tmpl_row.iter().enumerate().take(ncols) {
                        let sid = sh.style_id(CellRef::new(r, c0 + ci as u32));
                        let cur = wb.styles.get(sid);
                        if cur.borders.bottom.style == BorderStyle::Double && tmpl.borders.bottom.style != BorderStyle::Double {
                            has_double_bottom = true;
                        }
                        if cur.font.bold && !tmpl.font.bold {
                            bold_excess_cnt += 1;
                            if cur.borders.top != tmpl.borders.top || cur.borders.bottom != tmpl.borders.bottom {
                                has_extra_border_with_bold = true;
                            }
                        }
                        if sid == StyleId::DEFAULT && *tmpl != Style::default() {
                            has_default_when_styled = true;
                        }
                    }
                    let stale_total = bp_old_totals_row == Some(r)
                        || has_double_bottom
                        || has_extra_border_with_bold
                        || (bold_excess_cnt >= 2 && bold_excess_cnt * 2 >= ncols)
                        || (bold_excess_cnt >= 1 && in_written && last_grand_total_row.is_some_and(|gt| gt > r));
                    if stale_total {
                        reconcile_line_rows.push((r, true));
                    } else if in_written && has_default_when_styled {
                        reconcile_line_rows.push((r, false));
                    }
                }
                crate::ai_tools::ReportRowRole::GrandTotal => {
                    let needs_bold = (c0..=c1).any(|c| {
                        let cell = sh.cell(CellRef::new(r, c));
                        let has_val = cell.is_some_and(|cl| !cl.value.is_empty() || cl.formula.is_some());
                        has_val && !wb.styles.get(sh.style_id(CellRef::new(r, c))).font.bold
                    });
                    if in_written || needs_bold {
                        reconcile_grand_total_rows.push(r);
                    }
                }
                crate::ai_tools::ReportRowRole::Subtotal => {
                    if in_written {
                        reconcile_subtotal_rows.push(r);
                    }
                }
                crate::ai_tools::ReportRowRole::Section => {}
            }
        }

        let last_data_row = roles
            .iter()
            .rposition(|role| *role != crate::ai_tools::ReportRowRole::GrandTotal)
            .map(|idx| data_start_row + idx as u32)
            .unwrap_or(block_range.end.row);

        Plan {
            block_range,
            data_start_row,
            roles,
            even_styles,
            odd_styles,
            total_styles,
            subtotal_styles,
            data_row_size,
            total_row_size,
            bp_old_totals_row,
            reconcile_line_rows,
            reconcile_grand_total_rows,
            reconcile_subtotal_rows,
            last_data_row,
            has_grand_total: last_grand_total_row.is_some(),
        }
    };

    // --- Phase 2: Intern styles before borrowing the active sheet mutably ---
    let c0 = plan.block_range.start.col;
    let c1 = plan.block_range.end.col;
    let ncols = (c1 - c0 + 1) as usize;
    let even_ids: Vec<StyleId> = plan.even_styles.iter().cloned().map(|s| wb.styles.intern(s)).collect();
    let odd_ids: Vec<StyleId> = plan.odd_styles.iter().cloned().map(|s| wb.styles.intern(s)).collect();
    let total_ids: Vec<StyleId> = plan.total_styles.iter().cloned().map(|s| wb.styles.intern(s)).collect();
    let subtotal_ids: Vec<StyleId> = plan.subtotal_styles.iter().cloned().map(|s| wb.styles.intern(s)).collect();

    let Some(sh_mut) = wb.sheet_mut(active_idx) else {
        return false;
    };
    let mut changed = false;

    for (r, full_replace) in plan.reconcile_line_rows {
        let target_ids = if (r - plan.data_start_row).is_multiple_of(2) { &even_ids } else { &odd_ids };
        for (ci, &target_id) in target_ids.iter().enumerate().take(ncols) {
            let at = CellRef::new(r, c0 + ci as u32);
            let cur_id = sh_mut.style_id(at);
            let should_apply = if full_replace { cur_id != target_id } else { cur_id == StyleId::DEFAULT && target_id != StyleId::DEFAULT };
            if should_apply {
                let mut cell = sh_mut.cell(at).cloned().unwrap_or_default();
                cell.style = target_id;
                sh_mut.set_cell(at, cell);
                changed = true;
            }
        }
        if full_replace {
            let cur_sz = sh_mut.rows.get(&r).and_then(|info| info.size);
            if cur_sz != plan.data_row_size {
                if let Some(sz) = plan.data_row_size {
                    sh_mut.rows.entry(r).or_default().size = Some(sz);
                } else if let Some(info) = sh_mut.rows.get_mut(&r) {
                    info.size = None;
                }
                changed = true;
            }
        } else if let Some(sz) = plan.data_row_size
            && sh_mut.rows.get(&r).and_then(|info| info.size).is_none()
        {
            sh_mut.rows.entry(r).or_default().size = Some(sz);
            changed = true;
        }
    }

    for r in plan.reconcile_grand_total_rows {
        for (ci, &target_id) in total_ids.iter().enumerate().take(ncols) {
            let at = CellRef::new(r, c0 + ci as u32);
            if sh_mut.style_id(at) != target_id {
                let mut cell = sh_mut.cell(at).cloned().unwrap_or_default();
                cell.style = target_id;
                sh_mut.set_cell(at, cell);
                changed = true;
            }
        }
        if let Some(sz) = plan.total_row_size
            && sh_mut.rows.get(&r).and_then(|info| info.size) != Some(sz)
        {
            sh_mut.rows.entry(r).or_default().size = Some(sz);
            changed = true;
        }
    }

    let sub_size = plan.data_row_size.map(|s| s.max(29.33));
    for r in plan.reconcile_subtotal_rows {
        for (ci, &target_id) in subtotal_ids.iter().enumerate().take(ncols) {
            let at = CellRef::new(r, c0 + ci as u32);
            if sh_mut.style_id(at) != target_id {
                let mut cell = sh_mut.cell(at).cloned().unwrap_or_default();
                cell.style = target_id;
                sh_mut.set_cell(at, cell);
                changed = true;
            }
        }
        if let Some(sz) = sub_size
            && sh_mut.rows.get(&r).and_then(|info| info.size) != Some(sz)
        {
            sh_mut.rows.entry(r).or_default().size = Some(sz);
            changed = true;
        }
    }

    // --- Phase 3: Keep AutoFilter, formal Table, and CondFormat ranges aligned with new rows ---
    if let Some(af) = sh_mut.autofilter.as_mut()
        && af.range.start.col == c0
        && af.range.end.col == c1
        && af.range.start.row == plan.block_range.start.row
        && af.range.end.row != plan.last_data_row
    {
        af.range.end.row = plan.last_data_row;
        changed = true;
    }

    for table in &mut sh_mut.tables {
        if table.range.start.col == c0
            && table.range.end.col == c1
            && table.range.start.row == plan.block_range.start.row
            && (table.range.end.row != plan.block_range.end.row || table.totals_row != plan.has_grand_total)
        {
            table.range.end.row = plan.block_range.end.row;
            table.totals_row = plan.has_grand_total;
            changed = true;
        }
    }

    for cf in &mut sh_mut.cond_formats {
        for cr in &mut cf.ranges {
            let covers_table_cols = cr.start.col >= c0 && cr.end.col <= c1;
            let starts_at_data = cr.start.row == plan.data_start_row;
            let ended_before_new_end = cr.end.row < plan.last_data_row && cr.end.row >= plan.data_start_row;
            let matches_old_end = plan.bp_old_totals_row.is_none_or(|old_tr| cr.end.row <= old_tr);
            if covers_table_cols && starts_at_data && ended_before_new_end && matches_old_end {
                cr.end.row = plan.last_data_row;
                changed = true;
            }
        }
    }

    let _ = plan.roles.len();
    changed
}

/// Completely delete data, cell background colors/styles, formal tables, auto-filters, chart widgets,
/// sparklines, conditional formats, shapes, images, slicers, and merges on the active sheet (or within `range_opt`),
/// and reset multi-cell selection so no filter dropdown buttons or selection boxes remain!
#[cfg(not(target_arch = "wasm32"))]
fn deep_clear_on_app(app: &mut SheetApp, range_opt: Option<RangeRef>) {
    app.selected_object = None;
    app.grid.filter_menu = None;
    app.editor = None;
    app.text_box_editor = None;
    let Ok(doc) = app.session.doc_mut() else {
        return;
    };
    let wb = Arc::make_mut(&mut doc.wb);
    let active_idx = wb.active_sheet();
    if let Some(r) = range_opt {
        if let Some(sh) = wb.sheet_mut(active_idx) {
            for row in r.start.row..=r.end.row {
                for col in r.start.col..=r.end.col {
                    sh.set_cell(CellRef::new(row, col), gridcraft_engine::model::Cell::default());
                }
            }
            if sh.autofilter.as_ref().is_some_and(|af| ranges_intersect(af.range, r)) {
                sh.autofilter = None;
            }
            sh.tables.retain(|t| !ranges_intersect(t.range, r));
            sh.cond_formats.retain(|cf| !cf.ranges.iter().any(|cr| ranges_intersect(*cr, r)));
            sh.sparklines.retain(|sp| {
                let src_hits = RangeRef::parse(split_sheet(&sp.source).1).is_some_and(|sr| ranges_intersect(sr, r));
                !r.contains(sp.cell) && !src_hits
            });
            sh.merges.retain(|m| !ranges_intersect(*m, r));
            sh.charts.retain(|ch| {
                let anchor_in_r = r.contains(ch.anchor.cell);
                let series_in_r = ch.series.iter().any(|s| RangeRef::parse(split_sheet(&s.values).1).is_some_and(|sr| ranges_intersect(sr, r)));
                !anchor_in_r && !series_in_r
            });
        }
        doc.calc.recalc_all(wb);
        cleanup_orphaned_charts_on_app(app);
    } else {
        let mut cleared_uid = None;
        if let Some(sh) = wb.sheet_mut(active_idx) {
            let uid = sh.uid;
            cleared_uid = Some(uid.get());
            let name = sh.name.clone();
            let zoom = sh.zoom;
            let show_gridlines = sh.show_gridlines;
            let show_headings = sh.show_headings;
            let mut blank = gridcraft_engine::model::Sheet::new(name);
            blank.uid = uid;
            blank.zoom = zoom;
            blank.show_gridlines = show_gridlines;
            blank.show_headings = show_headings;
            *sh = blank;
        }
        doc.selection = gridcraft_engine::Selection::at(CellRef::default());
        if active_idx < doc.sheet_selections.len() {
            doc.sheet_selections[active_idx] = gridcraft_engine::Selection::at(CellRef::default());
        }
        doc.calc.recalc_all(wb);
        if let Some(u) = cleared_uid {
            app.ai_agent.table_blueprints.remove(&u);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn ranges_intersect(a: RangeRef, b: RangeRef) -> bool {
    a.start.row <= b.end.row && a.end.row >= b.start.row && a.start.col <= b.end.col && a.end.col >= b.start.col
}

/// Remove any chart widgets, formal tables, auto-filters, sparklines, or conditional formats whose source cells
/// are now completely empty — and if the sheet has no data cells left at all, wipe all leftover
/// cell background colors/styles, auto-filters, selection boxes, and chart widgets!
#[cfg(not(target_arch = "wasm32"))]
fn cleanup_orphaned_charts_on_app(app: &mut SheetApp) -> bool {
    let sheet_has_any_data = {
        let Ok(doc) = app.session.doc() else {
            return false;
        };
        let Some(sh) = doc.wb.sheet(doc.wb.active_sheet()) else {
            return false;
        };
        if let Some(ur) = sh.used_range() {
            let mut found = false;
            'outer: for r in ur.start.row..=ur.end.row {
                for c in ur.start.col..=ur.end.col {
                    if let Some(cell) = sh.cell(CellRef::new(r, c))
                        && (!cell.value.is_empty() || cell.formula.is_some())
                    {
                        found = true;
                        break 'outer;
                    }
                }
            }
            found
        } else {
            false
        }
    };

    if !sheet_has_any_data {
        deep_clear_on_app(app, None);
        return true;
    }

    let Ok(doc) = app.session.doc_mut() else {
        return false;
    };
    let wb = Arc::make_mut(&mut doc.wb);
    let active_idx = wb.active_sheet();
    let Some(sh) = wb.sheet_mut(active_idx) else {
        return false;
    };

    let range_has_data = |sheet: &gridcraft_engine::model::Sheet, r: RangeRef| -> bool {
        for row in r.start.row..=r.end.row {
            for col in r.start.col..=r.end.col {
                if let Some(cell) = sheet.cell(CellRef::new(row, col))
                    && (!cell.value.is_empty() || cell.formula.is_some())
                {
                    return true;
                }
            }
        }
        false
    };

    let mut changed = false;
    if sh.autofilter.as_ref().is_some_and(|af| !range_has_data(sh, af.range)) {
        sh.autofilter = None;
        changed = true;
    }

    let mut keep_tables = Vec::new();
    for t in sh.tables.clone() {
        if range_has_data(sh, t.range) {
            keep_tables.push(t);
        } else {
            changed = true;
        }
    }
    if changed {
        sh.tables = keep_tables;
    }

    let mut keep_charts = Vec::new();
    for ch in sh.charts.clone() {
        let has_live_series = ch.series.iter().any(|s| {
            let (_, body) = split_sheet(&s.values);
            body.split([',', ';']).filter_map(|part| RangeRef::parse(part.trim())).any(|r| range_has_data(sh, r))
        });
        if has_live_series {
            keep_charts.push(ch);
        } else {
            changed = true;
        }
    }
    sh.charts = keep_charts;

    if let Some(sel) = app.selected_object
        && sel.kind == gridcraft_engine::model::ObjKind::Chart
        && !sh.charts.iter().any(|c| c.id == sel.id)
    {
        app.selected_object = None;
    }

    changed
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColKind {
    Id,
    Category,
    Numeric,
    Total,
    Rate,
    Empty,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct DetectedCol {
    col: u32,
    letter: String,
    header: String,
    kind: ColKind,
    header_to_end_range: String,
    data_only_range: String,
    avg_abs: f64,
    sample_values: Vec<String>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct DetectedTable {
    name: String,
    full_range: RangeRef,
    header_row: Option<u32>,
    data_start_row: u32,
    data_end_row: u32,
    totals_row: Option<u32>,
    columns: Vec<DetectedCol>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct ComparisonSpec {
    chart_type: String,
    subtype: String,
    cat_col: u32,
    val_cols: Vec<u32>,
    multi_range: String,
    title: String,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct SheetSnapshot {
    wb_title: String,
    active_sheet: String,
    all_sheets: Vec<Value>,
    workbook_tables_digest: String,
    selection: String,
    active_cell: String,
    used_range: Option<RangeRef>,
    tables: Vec<DetectedTable>,
    existing_charts: Vec<Value>,
    markdown_grid: String,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
struct InsertedChartRecord {
    chart_type: String,
    cat_col: u32,
    val_cols: Vec<u32>,
    anchor: String,
}

#[cfg(not(target_arch = "wasm32"))]
struct TurnContext {
    user_prompt: String,
    charts_inserted: Vec<InsertedChartRecord>,
    cleared_existing_charts: bool,
    tool_success_count: usize,
    tool_errors: Vec<String>,
    /// Chronological records of successful mutating actions taken during this turn so the session's
    /// `ActionLedger` tracks exact target/source sheets across future sheet switches & renames.
    turn_actions: Vec<Value>,
    /// Full command-surface access for this turn: run exactly the command the model asked for and
    /// skip the legacy single-purpose shortcuts (raw chart inserts, automatic sheet wipes, post-turn
    /// re-formatting).
    full_tool_access: bool,
    /// Whether the `ui_control` tool may reach UI-only actions this turn.
    allow_ui_tools: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl TurnContext {
    fn new(user_prompt: &str, full_tool_access: bool, allow_ui_tools: bool) -> Self {
        Self {
            user_prompt: user_prompt.to_string(),
            charts_inserted: Vec::new(),
            cleared_existing_charts: false,
            tool_success_count: 0,
            tool_errors: Vec::new(),
            turn_actions: Vec::new(),
            full_tool_access,
            allow_ui_tools,
        }
    }
}

/// Format a compact, information-dense cross-sheet inventory of every sheet and its hidden semantic
/// table metadata (title, spatial position, header color, styles, columns, sample items, categories,
/// tracked provenance/history, plus sheet charts/pivots/objects and the recent session action ledger)
/// strictly for the LLM — nothing is rendered on the spreadsheet grid.
#[cfg(not(target_arch = "wasm32"))]
fn format_workbook_tables_digest(wb_tables: &Value) -> String {
    let Some(sheets) = wb_tables.get("sheets").and_then(Value::as_array) else {
        return String::new();
    };
    if sheets.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "=== WORKBOOK SHEETS & HIDDEN TABLE METADATA (internal for AI only; users describe tables naturally by content, color, position, or origin/history) ===\n",
    );
    for sh in sheets {
        let name = sh.get("name").and_then(Value::as_str).unwrap_or("Sheet");
        let active = sh.get("active").and_then(Value::as_bool).unwrap_or(false);
        let prev_active = sh.get("previousActive").and_then(Value::as_bool).unwrap_or(false);
        let used = sh.get("usedRange").and_then(Value::as_str);
        let active_tag = match (active, prev_active) {
            (true, true) => " [ACTIVE] [PREVIOUS_ACTIVE]",
            (true, false) => " [ACTIVE]",
            (false, true) => " [PREVIOUS_ACTIVE]",
            (false, false) => "",
        };
        let used_tag = match used {
            Some(u) => format!("used: {u}"),
            None => "empty".to_string(),
        };
        let mut sheet_extras: Vec<String> = Vec::new();
        if let Some(charts) = sh.get("charts").and_then(Value::as_array)
            && !charts.is_empty()
        {
            let titles: Vec<String> = charts
                .iter()
                .take(3)
                .map(|c| {
                    let ct = c.get("type").and_then(Value::as_str).unwrap_or("chart");
                    let tt = c.get("title").and_then(Value::as_str).filter(|s| !s.is_empty());
                    match tt {
                        Some(title) => format!("{ct}:\"{title}\""),
                        None => ct.to_string(),
                    }
                })
                .collect();
            sheet_extras.push(format!("charts={} [{}]", charts.len(), titles.join(", ")));
        }
        if let Some(pivots) = sh.get("pivots").and_then(Value::as_array)
            && !pivots.is_empty()
        {
            sheet_extras.push(format!("pivots={}", pivots.len()));
        }
        if let Some(obj_cnt) = sh.get("objectsCount").and_then(Value::as_u64)
            && obj_cnt > 0
        {
            sheet_extras.push(format!("objects={obj_cnt}"));
        }
        if let Some(af) = sh.get("autofilter").and_then(Value::as_str) {
            sheet_extras.push(format!("filter={af}"));
        }
        let extra_suffix = if sheet_extras.is_empty() { String::new() } else { format!(" | {}", sheet_extras.join(", ")) };
        out.push_str(&format!("- Sheet \"{name}\"{active_tag} ({used_tag}){extra_suffix}\n"));
        if let Some(tbls) = sh.get("tables").and_then(Value::as_array) {
            for t in tbls {
                let label = t.get("displayLabel").and_then(Value::as_str).unwrap_or("Table");
                let sheet_range = t.get("sheetRange").and_then(Value::as_str).unwrap_or("");
                let data_rows = t.get("dataRows").and_then(Value::as_u64).unwrap_or(0);
                let has_totals = t.get("hasTotals").and_then(Value::as_bool).unwrap_or(false);
                let tot_txt = if has_totals { " + TOTAL" } else { "" };
                let mut meta_parts: Vec<String> = Vec::new();
                if let Some(pos) = t.get("position").and_then(Value::as_str)
                    && !pos.is_empty()
                    && pos != "only table"
                {
                    meta_parts.push(format!("pos={pos}"));
                }
                if let Some(f_name) = t.get("formalName").and_then(Value::as_str)
                    && !f_name.is_empty()
                {
                    meta_parts.push(format!("formalName={f_name}"));
                }
                if let Some(t_style) = t.get("tableStyle").and_then(Value::as_str)
                    && !t_style.is_empty()
                {
                    meta_parts.push(format!("style={t_style}"));
                }
                if let Some(color) = t.get("headerColor").and_then(Value::as_str)
                    && !color.is_empty()
                {
                    meta_parts.push(format!("headerColor={color}"));
                }
                let hdrs: Vec<&str> =
                    t.get("headers").and_then(Value::as_array).map(|arr| arr.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if !hdrs.is_empty() {
                    meta_parts.push(format!("cols=[{}]", hdrs.join(", ")));
                }
                let items: Vec<&str> =
                    t.get("sampleItems").and_then(Value::as_array).map(|arr| arr.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if !items.is_empty() {
                    meta_parts.push(format!("items=[{}]", items.join(", ")));
                }
                let cats: Vec<&str> =
                    t.get("categories").and_then(Value::as_array).map(|arr| arr.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if !cats.is_empty() {
                    meta_parts.push(format!("categories=[{}]", cats.join(", ")));
                }
                if let Some(origin) = t.get("origin").and_then(Value::as_str)
                    && !origin.is_empty()
                {
                    meta_parts.push(format!("origin=\"{origin}\""));
                }
                let hist: Vec<&str> =
                    t.get("history").and_then(Value::as_array).map(|arr| arr.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if hist.len() > 1 {
                    meta_parts.push(format!("history=[{}]", hist.join("; ")));
                }
                let meta_suffix = if meta_parts.is_empty() { String::new() } else { format!(" | {}", meta_parts.join(" | ")) };
                out.push_str(&format!("  * {label} @ {sheet_range} ({data_rows} rows{tot_txt}){meta_suffix}\n"));
            }
        }
    }
    if let Some(ledger) = wb_tables.get("actionLedger").and_then(Value::as_array)
        && !ledger.is_empty()
    {
        out.push_str("=== RECENT SESSION ACTION LEDGER (chronological; sheet names reflect any renames) ===\n");
        for rec in ledger {
            let turn = rec.get("turn").and_then(Value::as_u64).unwrap_or(0);
            let prompt = rec.get("prompt").and_then(Value::as_str).unwrap_or("");
            let tool = rec.get("tool").and_then(Value::as_str).unwrap_or("");
            let sh = rec.get("sheet").and_then(Value::as_str).unwrap_or("");
            let src = rec.get("sourceSheet").and_then(Value::as_str);
            let rng = rec.get("range").and_then(Value::as_str);
            let detail = rec.get("detail").and_then(Value::as_str).unwrap_or("");
            let from_part = src.map(|s| format!(" from \"{s}\"")).unwrap_or_default();
            let rng_part = rng.map(|r| format!(" range={r}")).unwrap_or_default();
            let detail_part = if detail.is_empty() { String::new() } else { format!(" — {detail}") };
            out.push_str(&format!("- Turn #{turn} (\"{prompt}\"): {tool} on sheet=\"{sh}\"{from_part}{rng_part}{detail_part}\n"));
        }
    }
    out
}

/// Inspect the live workbook and a target worksheet (`target_sheet == None` defaults to the active
/// sheet) to detect all formal Excel tables AND 2D grid tables, classify every column (`Category`,
/// `Numeric`, `Total`, `Rate`, `Id`), and build a coordinate-labelled grid table.
#[cfg(not(target_arch = "wasm32"))]
fn detect_sheet_tables(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context, target_sheet: Option<&str>) -> Option<SheetSnapshot> {
    let doc_info = call_control(control_tx, ctx, "document.inspect", json!({})).ok()?;
    let wb_tables = call_control(control_tx, ctx, "ai.workbook_tables", json!({})).ok();
    let workbook_tables_digest = wb_tables.as_ref().map(format_workbook_tables_digest).unwrap_or_default();
    let wb_title = doc_info.get("title").and_then(Value::as_str).unwrap_or("Workbook").to_string();
    let active_idx = doc_info.get("activeSheet").and_then(Value::as_u64).unwrap_or(0) as usize;
    let all_sheets = doc_info.get("sheets").and_then(Value::as_array).cloned().unwrap_or_default();

    let requested_sheet = target_sheet.map(str::trim).filter(|s| !s.is_empty()).map(|s| s.trim_matches('\'').to_string());
    let target_idx = if let Some(ref req) = requested_sheet {
        all_sheets.iter().position(|s| s.get("name").and_then(Value::as_str).is_some_and(|n| n.eq_ignore_ascii_case(req)))?
    } else {
        active_idx
    };

    let target_sh_meta = all_sheets.get(target_idx).cloned().unwrap_or_else(|| json!({}));
    let active_sheet = target_sh_meta.get("name").and_then(Value::as_str).unwrap_or("Sheet1").to_string();
    let existing_charts = target_sh_meta.get("charts").and_then(Value::as_array).cloned().unwrap_or_default();
    let (selection, active_cell) = if target_idx == active_idx {
        (
            doc_info.get("selection").and_then(Value::as_str).unwrap_or("A1").to_string(),
            doc_info.get("activeCell").and_then(Value::as_str).unwrap_or("A1").to_string(),
        )
    } else {
        ("A1".to_string(), "A1".to_string())
    };

    let raw_params = if requested_sheet.is_some() && target_idx != active_idx {
        json!({"sheet": active_sheet})
    } else {
        json!({})
    };
    let mut fmt_params = raw_params.clone();
    if let Some(obj) = fmt_params.as_object_mut() {
        obj.insert("formatted".into(), json!(true));
    }
    let raw_read = call_control(control_tx, ctx, "sheet.read", raw_params).ok()?;
    let fmt_read = call_control(control_tx, ctx, "sheet.read", fmt_params).ok();

    let used_range_str = raw_read.get("range").and_then(Value::as_str);
    let Some(used_str) = used_range_str else {
        return Some(SheetSnapshot {
            wb_title,
            active_sheet,
            all_sheets,
            workbook_tables_digest,
            selection,
            active_cell,
            used_range: None,
            tables: Vec::new(),
            existing_charts,
            markdown_grid: "(The sheet is empty — no cells have data yet)".into(),
        });
    };
    let used_range = RangeRef::parse(used_str)?;
    let raw_rows = raw_read.get("values").and_then(Value::as_array).cloned().unwrap_or_default();
    let fmt_rows = fmt_read.as_ref().and_then(|v| v.get("values")).and_then(Value::as_array).cloned().unwrap_or_default();

    let cell_raw = |row: u32, col: u32| -> Value {
        if row < used_range.start.row || row > used_range.end.row || col < used_range.start.col || col > used_range.end.col {
            return Value::Null;
        }
        let r_idx = (row - used_range.start.row) as usize;
        let c_idx = (col - used_range.start.col) as usize;
        raw_rows.get(r_idx).and_then(Value::as_array).and_then(|r| r.get(c_idx)).cloned().unwrap_or(Value::Null)
    };

    let cell_fmt = |row: u32, col: u32| -> String {
        if row < used_range.start.row || row > used_range.end.row || col < used_range.start.col || col > used_range.end.col {
            return String::new();
        }
        let r_idx = (row - used_range.start.row) as usize;
        let c_idx = (col - used_range.start.col) as usize;
        if let Some(s) = fmt_rows.get(r_idx).and_then(Value::as_array).and_then(|r| r.get(c_idx)).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
        match cell_raw(row, col) {
            Value::Null => String::new(),
            Value::String(s) => s.trim().to_string(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            other => other.to_string(),
        }
    };

    // 1. Prefer true 2D table indicators from `ai.workbook_tables` (correctly separates side-by-side
    //    AND vertically stacked tables as Table 1, Table 2, …) for the requested/active sheet.
    let mut table_specs: Vec<(String, RangeRef, bool)> = Vec::new();
    if let Some(sheets) = wb_tables.as_ref().and_then(|v| v.get("sheets")).and_then(Value::as_array)
        && let Some(target_entry) = sheets.iter().find(|s| s.get("name").and_then(Value::as_str).is_some_and(|n| n.eq_ignore_ascii_case(&active_sheet)))
        && let Some(tbls) = target_entry.get("tables").and_then(Value::as_array)
    {
        for t in tbls {
            let label = t.get("displayLabel").or_else(|| t.get("name")).and_then(Value::as_str).unwrap_or("Table").to_string();
            let totals = t.get("hasTotals").and_then(Value::as_bool).unwrap_or(false);
            if let Some(r_str) = t.get("range").and_then(Value::as_str)
                && let Some(r) = RangeRef::parse(split_sheet(r_str).1)
            {
                table_specs.push((label, r, totals));
            }
        }
    }

    // Fallback when `ai.workbook_tables` is unavailable: use formal tables from `document.inspect`.
    if table_specs.is_empty()
        && let Some(formal_tables) = target_sh_meta.get("tables").and_then(Value::as_array)
    {
        for ft in formal_tables {
            let name = ft.get("name").and_then(Value::as_str).unwrap_or("Table").to_string();
            let totals = ft.get("totals").and_then(Value::as_bool).unwrap_or(false);
            if let Some(r_str) = ft.get("range").and_then(Value::as_str)
                && let Some(r) = RangeRef::parse(split_sheet(r_str).1)
            {
                table_specs.push((name, r, totals));
            }
        }
    }

    if table_specs.is_empty() {
        table_specs.push(("GridData".to_string(), used_range, false));
    }

    let mut tables = Vec::new();
    for (name, r, formal_totals) in table_specs {
        let mut text_headers = 0usize;
        let mut non_empty_top = 0usize;
        for col in r.start.col..=r.end.col {
            match cell_raw(r.start.row, col) {
                Value::String(s) if !s.trim().is_empty() => {
                    text_headers += 1;
                    non_empty_top += 1;
                }
                Value::Null => {}
                _ => non_empty_top += 1,
            }
        }
        let has_header = r.height() >= 2 && text_headers > 0 && text_headers * 2 >= non_empty_top;
        let header_row = has_header.then_some(r.start.row);
        let data_start_row = if has_header { r.start.row + 1 } else { r.start.row };

        // Check if the bottom row is a Total / Average summary row
        let mut is_bottom_summary = formal_totals;
        if !is_bottom_summary && r.end.row > data_start_row {
            for col in r.start.col..=r.end.col {
                if let Value::String(s) = cell_raw(r.end.row, col) {
                    let low = s.trim().to_ascii_lowercase();
                    if low == "total" || low == "subtotal" || low == "grand total" || low == "average" || low.starts_with("total ") {
                        is_bottom_summary = true;
                        break;
                    }
                }
            }
        }
        let totals_row = (is_bottom_summary && r.end.row > data_start_row).then_some(r.end.row);
        let data_end_row = if totals_row.is_some() { r.end.row - 1 } else { r.end.row };

        // First pass over columns to gather numbers/texts per column
        struct RawColStats {
            col: u32,
            letter: String,
            header: String,
            nums: Vec<f64>,
            texts: Vec<String>,
            samples: Vec<String>,
            has_pct_fmt: bool,
        }
        let mut raw_cols = Vec::new();
        for col in r.start.col..=r.end.col {
            let letter = col_to_letters(col);
            let header = if let Some(hr) = header_row {
                let h = cell_fmt(hr, col);
                if h.is_empty() { format!("Column {letter}") } else { h }
            } else {
                format!("Column {letter}")
            };
            let mut nums = Vec::new();
            let mut texts = Vec::new();
            let mut samples = Vec::new();
            let mut has_pct_fmt = false;
            for row in data_start_row..=data_end_row {
                let fmt_s = cell_fmt(row, col);
                if fmt_s.ends_with('%') {
                    has_pct_fmt = true;
                }
                if !fmt_s.is_empty() && samples.len() < 8 {
                    samples.push(fmt_s);
                }
                match cell_raw(row, col) {
                    Value::Number(n) => {
                        if let Some(f) = n.as_f64() {
                            nums.push(f);
                        }
                    }
                    Value::String(s) => {
                        let t = s.trim();
                        if !t.is_empty() {
                            if let Ok(parsed_n) = t.trim_end_matches('%').replace(',', "").parse::<f64>() {
                                nums.push(parsed_n);
                            } else {
                                texts.push(t.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
            raw_cols.push(RawColStats { col, letter, header, nums, texts, samples, has_pct_fmt });
        }

        let any_text_col = raw_cols.iter().any(|c| !c.texts.is_empty() && c.nums.is_empty());
        let num_col_count = raw_cols.iter().filter(|c| !c.nums.is_empty()).count();
        let max_col_avg = raw_cols
            .iter()
            .filter_map(|c| if c.nums.is_empty() { None } else { Some(c.nums.iter().map(|v| v.abs()).sum::<f64>() / c.nums.len() as f64) })
            .fold(0.0_f64, f64::max);

        let mut columns = Vec::new();
        for rc in raw_cols {
            let h_low = rc.header.trim().to_ascii_lowercase();
            let avg_abs = if rc.nums.is_empty() { 0.0 } else { rc.nums.iter().map(|v| v.abs()).sum::<f64>() / rc.nums.len() as f64 };
            let is_sequential_int = rc.nums.len() >= 2 && rc.nums.iter().enumerate().all(|(i, v)| (*v - (i as f64 + 1.0)).abs() < 1e-6);

            let kind = if rc.nums.is_empty() && rc.texts.is_empty() {
                ColKind::Empty
            } else if !rc.texts.is_empty() && rc.nums.is_empty() {
                ColKind::Category
            } else if !rc.nums.is_empty()
                && (matches!(h_low.as_str(), "no" | "no." | "id" | "#" | "number" | "index" | "code")
                    || (is_sequential_int && any_text_col && num_col_count >= 2))
            {
                ColKind::Id
            } else if !rc.nums.is_empty()
                && num_col_count >= 2
                && (h_low == "total" || h_low == "subtotal" || h_low == "grand total" || h_low.starts_with("total "))
            {
                ColKind::Total
            } else if !rc.nums.is_empty()
                && (rc.has_pct_fmt
                    || h_low.contains('%')
                    || h_low.contains("growth")
                    || h_low.contains("pertumbuhan")
                    || h_low.contains("margin")
                    || h_low.contains("share")
                    || h_low.contains("porsi")
                    || h_low.contains("rasio")
                    || (avg_abs <= 1.5 && max_col_avg >= 20.0))
            {
                ColKind::Rate
            } else if !rc.nums.is_empty() {
                ColKind::Numeric
            } else {
                ColKind::Category
            };

            let top_r = header_row.unwrap_or(data_start_row);
            let header_to_end_range = format!("{}{}:{}{}", rc.letter, top_r + 1, rc.letter, data_end_row + 1);
            let data_only_range = format!("{}{}:{}{}", rc.letter, data_start_row + 1, rc.letter, data_end_row + 1);

            columns.push(DetectedCol {
                col: rc.col,
                letter: rc.letter,
                header: rc.header,
                kind,
                header_to_end_range,
                data_only_range,
                avg_abs,
                sample_values: rc.samples,
            });
        }

        tables.push(DetectedTable { name, full_range: r, header_row, data_start_row, data_end_row, totals_row, columns });
    }

    // Prioritize tables that have both category & numeric columns and more cells first
    tables.sort_by_key(|t| {
        let has_num = t.columns.iter().any(|c| matches!(c.kind, ColKind::Numeric | ColKind::Total | ColKind::Rate));
        let has_cat = t.columns.iter().any(|c| c.kind == ColKind::Category);
        (std::cmp::Reverse(has_num && has_cat), std::cmp::Reverse(has_num), std::cmp::Reverse(t.full_range.count()))
    });

    // Build Markdown Grid Table of `used_range` (up to 45 rows x 14 cols) with exact Column Letters and Row Numbers
    let mut md = String::new();
    let max_r = used_range.end.row.min(used_range.start.row + 44);
    let max_c = used_range.end.col.min(used_range.start.col + 13);
    md.push_str("| Row |");
    for col in used_range.start.col..=max_c {
        md.push_str(&format!(" {} |", col_to_letters(col)));
    }
    md.push('\n');
    md.push_str("|---|");
    for _ in used_range.start.col..=max_c {
        md.push_str("---|");
    }
    md.push('\n');
    for row in used_range.start.row..=max_r {
        let mut row_has_val = false;
        for col in used_range.start.col..=max_c {
            if !cell_fmt(row, col).is_empty() {
                row_has_val = true;
                break;
            }
        }
        if !row_has_val {
            continue;
        }
        md.push_str(&format!("| **{}** |", row + 1));
        for col in used_range.start.col..=max_c {
            let val = cell_fmt(row, col).replace('|', "/");
            md.push_str(&format!(" {val} |"));
        }
        md.push('\n');
    }

    Some(SheetSnapshot {
        wb_title,
        active_sheet,
        all_sheets,
        workbook_tables_digest,
        selection,
        active_cell,
        used_range: Some(used_range),
        tables,
        existing_charts,
        markdown_grid: md,
    })
}

/// Build up to 4 distinct, data-integrated comparison chart specifications for a `DetectedTable`.
#[cfg(not(target_arch = "wasm32"))]
fn build_comparison_visual_plan(table: &DetectedTable) -> Vec<ComparisonSpec> {
    let cat_cols: Vec<&DetectedCol> = table.columns.iter().filter(|c| c.kind == ColKind::Category).collect();
    let primary_cat = cat_cols.first().copied().or_else(|| table.columns.first());
    let Some(cat) = primary_cat else {
        return Vec::new();
    };

    let detail_cols: Vec<&DetectedCol> = table.columns.iter().filter(|c| c.kind == ColKind::Numeric && c.col != cat.col).collect();
    let total_cols: Vec<&DetectedCol> = table.columns.iter().filter(|c| c.kind == ColKind::Total && c.col != cat.col).collect();
    let rate_cols: Vec<&DetectedCol> = table.columns.iter().filter(|c| c.kind == ColKind::Rate && c.col != cat.col).collect();

    let mut all_metrics: Vec<&DetectedCol> = Vec::new();
    all_metrics.extend(detail_cols.iter().copied());
    all_metrics.extend(total_cols.iter().copied());
    all_metrics.extend(rate_cols.iter().copied());
    if all_metrics.is_empty() {
        // Fallback if only ID or other columns exist
        for c in &table.columns {
            if c.col != cat.col && c.kind != ColKind::Empty {
                all_metrics.push(c);
            }
        }
    }
    if all_metrics.is_empty() {
        return Vec::new();
    }

    let make_multi_range = |c_col: &DetectedCol, v_cols: &[&DetectedCol]| -> String {
        let mut parts = vec![c_col.header_to_end_range.clone()];
        for vc in v_cols {
            parts.push(vc.header_to_end_range.clone());
        }
        parts.join(",")
    };
    let join_headers = |v_cols: &[&DetectedCol]| -> String { v_cols.iter().map(|c| c.header.as_str()).collect::<Vec<_>>().join(", ") };

    // Check if `detail_cols` have compatible scale (max/min avg ratio <= 12x) so they look good on one Y-axis
    let detail_compatible = if detail_cols.len() >= 2 {
        let min_a = detail_cols.iter().map(|c| c.avg_abs.max(1e-6)).fold(f64::INFINITY, f64::min);
        let max_a = detail_cols.iter().map(|c| c.avg_abs).fold(0.0_f64, f64::max);
        max_a / min_a <= 12.0
    } else {
        false
    };

    let mut specs = Vec::new();

    if detail_cols.len() >= 2 && detail_compatible {
        specs.push(ComparisonSpec {
            chart_type: "column".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: detail_cols.iter().map(|c| c.col).collect(),
            multi_range: make_multi_range(cat, &detail_cols),
            title: format!("{} by {}", join_headers(&detail_cols), cat.header),
        });

        let pie_col = total_cols.first().copied().or_else(|| detail_cols.last().copied()).unwrap_or(detail_cols[0]);
        specs.push(ComparisonSpec {
            chart_type: "pie".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![pie_col.col],
            multi_range: make_multi_range(cat, &[pie_col]),
            title: format!("{} Share by {}", pie_col.header, cat.header),
        });

        if let Some(&rate_col) = rate_cols.first() {
            specs.push(ComparisonSpec {
                chart_type: "bar".into(),
                subtype: String::new(),
                cat_col: cat.col,
                val_cols: vec![rate_col.col],
                multi_range: make_multi_range(cat, &[rate_col]),
                title: format!("{} by {}", rate_col.header, cat.header),
            });
        } else {
            let first_last = if detail_cols.len() >= 3 { vec![detail_cols[0], detail_cols[detail_cols.len() - 1]] } else { vec![detail_cols[0]] };
            specs.push(ComparisonSpec {
                chart_type: "bar".into(),
                subtype: String::new(),
                cat_col: cat.col,
                val_cols: first_last.iter().map(|c| c.col).collect(),
                multi_range: make_multi_range(cat, &first_last),
                title: format!("{} by {}", join_headers(&first_last), cat.header),
            });
        }

        specs.push(ComparisonSpec {
            chart_type: "line".into(),
            subtype: "markers".into(),
            cat_col: cat.col,
            val_cols: detail_cols.iter().map(|c| c.col).collect(),
            multi_range: make_multi_range(cat, &detail_cols),
            title: format!("{} Trend by {}", join_headers(&detail_cols), cat.header),
        });
    } else if all_metrics.len() >= 2 {
        // When columns have incompatible scales (e.g. Qty vs Price vs Total), lead with Total/summary
        // KPI metrics instead of raw small-scale counts like Qty!
        let mut prioritized: Vec<&DetectedCol> = Vec::with_capacity(all_metrics.len());
        prioritized.extend(total_cols.iter().copied());
        for m in &all_metrics {
            if !prioritized.iter().any(|p| p.col == m.col) {
                prioritized.push(*m);
            }
        }
        let m0 = prioritized[0];
        let m1 = prioritized.get(1).copied().unwrap_or(m0);
        let m2 = prioritized.get(2).copied().unwrap_or(m1);

        specs.push(ComparisonSpec {
            chart_type: "column".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![m0.col],
            multi_range: make_multi_range(cat, &[m0]),
            title: format!("{} by {}", m0.header, cat.header),
        });
        specs.push(ComparisonSpec {
            chart_type: "doughnut".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![m0.col],
            multi_range: make_multi_range(cat, &[m0]),
            title: format!("{} Share by {}", m0.header, cat.header),
        });
        specs.push(ComparisonSpec {
            chart_type: "bar".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![m1.col],
            multi_range: make_multi_range(cat, &[m1]),
            title: format!("{} by {}", m1.header, cat.header),
        });
        specs.push(ComparisonSpec {
            chart_type: "line".into(),
            subtype: "markers".into(),
            cat_col: cat.col,
            val_cols: vec![m2.col],
            multi_range: make_multi_range(cat, &[m2]),
            title: format!("{} Trend by {}", m2.header, cat.header),
        });
    } else {
        let m = all_metrics[0];
        specs.push(ComparisonSpec {
            chart_type: "column".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![m.col],
            multi_range: make_multi_range(cat, &[m]),
            title: format!("{} by {}", m.header, cat.header),
        });
        specs.push(ComparisonSpec {
            chart_type: "doughnut".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![m.col],
            multi_range: make_multi_range(cat, &[m]),
            title: format!("{} Share by {}", m.header, cat.header),
        });
        specs.push(ComparisonSpec {
            chart_type: "bar".into(),
            subtype: String::new(),
            cat_col: cat.col,
            val_cols: vec![m.col],
            multi_range: make_multi_range(cat, &[m]),
            title: format!("{} Ranking by {}", m.header, cat.header),
        });
        specs.push(ComparisonSpec {
            chart_type: "line".into(),
            subtype: "markers".into(),
            cat_col: cat.col,
            val_cols: vec![m.col],
            multi_range: make_multi_range(cat, &[m]),
            title: format!("{} Trend by {}", m.header, cat.header),
        });
    }

    specs
}

/// Compute non-overlapping dashboard anchor cells (`at`) for multiple charts next to and below the table.
#[cfg(not(target_arch = "wasm32"))]
fn dashboard_chart_anchor(table: &DetectedTable, chart_index: usize) -> String {
    let right_col = table.full_range.end.col + 2;
    let right_letter = col_to_letters(right_col);
    let left_letter = col_to_letters(table.full_range.start.col);
    let below_row = table.full_range.end.row + 3;

    match chart_index {
        0 => format!("{right_letter}2"),
        1 => format!("{right_letter}15"),
        2 => {
            if below_row <= 14 {
                format!("{left_letter}{below_row}")
            } else {
                format!("{right_letter}28")
            }
        }
        n => {
            let row = 2 + (n as u32) * 13;
            format!("{right_letter}{row}")
        }
    }
}

/// Format recent sheet switch / sheet rename notices so both fresh and warm persistent models
/// immediately know the user moved to another sheet or renamed a sheet.
#[cfg(not(target_arch = "wasm32"))]
fn format_sheet_events_banner(sheet_events: &[String], active_sheet: &str) -> String {
    if sheet_events.is_empty() {
        return String::new();
    }
    let mut out = String::from("=== SHEET NAVIGATION & RENAME UPDATES ===\n");
    for evt in sheet_events {
        out.push_str("- ");
        out.push_str(evt);
        out.push('\n');
    }
    out.push_str(&format!(
        "Current viewport sheet is \"{active_sheet}\". Default to \"{active_sheet}\" for fresh commands, EXCEPT when the user refers to a table, chart, or item created, copied, or edited earlier on another sheet (e.g. \"yang baru disalin tadi\", \"tabel barusan\", \"sheet sebelumnya\") — resolve the target sheet from RECENT SESSION ACTION LEDGER & HIDDEN TABLE METADATA and pass `sheet: \"<TargetSheet>\"` directly without switching tabs unless asked.\n\n"
    ));
    out
}

/// Format a full workbook & table description from an already-fetched `SheetSnapshot`.
#[cfg(not(target_arch = "wasm32"))]
fn format_live_workbook_context(snap: &SheetSnapshot) -> String {
    let mut out = String::new();
    out.push_str("=== LIVE GRID & TABLE CONTEXT ===\n");
    out.push_str(&format!(
        "Workbook: \"{}\" | Active Sheet: \"{}\" | Active Cell: {} | Selection: {}\n",
        snap.wb_title, snap.active_sheet, snap.active_cell, snap.selection
    ));

    if !snap.workbook_tables_digest.is_empty() {
        out.push_str(&snap.workbook_tables_digest);
    } else if snap.all_sheets.len() > 1 {
        let names: Vec<String> = snap
            .all_sheets
            .iter()
            .map(|s| {
                let n = s.get("name").and_then(Value::as_str).unwrap_or("Sheet");
                let u = s.get("usedRange").and_then(Value::as_str).unwrap_or("empty");
                format!("{n} (used: {u})")
            })
            .collect();
        out.push_str(&format!("All Sheets: {}\n", names.join(", ")));
    }

    if let Some(ur) = snap.used_range {
        out.push_str(&format!("Active Sheet Used Range: {}\n\n", ur.a1()));
    } else {
        out.push_str("Active Sheet Used Range: EMPTY (No cells populated yet)\n");
        return out;
    }

    out.push_str("--- DETECTED TABLES & COLUMNS ON ACTIVE SHEET ---\n");
    for (ti, t) in snap.tables.iter().enumerate() {
        let hdr_str = t.header_row.map(|r| format!("Row {}", r + 1)).unwrap_or_else(|| "None".into());
        let tot_str = t.totals_row.map(|r| format!("Row {} (EXCLUDED from chart ranges)", r + 1)).unwrap_or_else(|| "None".into());
        out.push_str(&format!(
            "Table #{} \"{}\" | Full Range: {} | Header: {} | Data Rows: {}..{} | Totals Row: {}\n",
            ti + 1,
            t.name,
            t.full_range.a1(),
            hdr_str,
            t.data_start_row + 1,
            t.data_end_row + 1,
            tot_str
        ));
        for c in &t.columns {
            let role = match c.kind {
                ColKind::Category => "CATEGORY / TEXT LABEL",
                ColKind::Numeric => "NUMERIC METRIC",
                ColKind::Total => "NUMERIC TOTAL / SUMMARY",
                ColKind::Rate => "NUMERIC RATE / PERCENTAGE",
                ColKind::Id => "ID / ROW NUMBER (Do not chart as series)",
                ColKind::Empty => "EMPTY / SPARKLINE (Do not chart)",
            };
            let preview = c.sample_values.join(", ");
            out.push_str(&format!(
                "  • Col {} (Header: \"{}\") [{}] | Header+Data: {} | Data-Only: {} | Values: [{}]\n",
                c.letter, c.header, role, c.header_to_end_range, c.data_only_range, preview
            ));
        }

        let plan = build_comparison_visual_plan(t);
        if !plan.is_empty() {
            out.push_str("  Recommended Distinct Comparison Visuals (`insert_chart`) for this table:\n");
            for (vi, spec) in plan.iter().take(3).enumerate() {
                let at = dashboard_chart_anchor(t, vi);
                out.push_str(&format!(
                    "    Visual #{}: {{\"name\":\"insert_chart\",\"arguments\":{{\"range\":\"{}\",\"type\":\"{}\",\"title\":\"{}\",\"at\":\"{}\"}}}}\n",
                    vi + 1,
                    spec.multi_range,
                    spec.chart_type,
                    spec.title,
                    at
                ));
            }
        }
        out.push('\n');
    }

    if !snap.existing_charts.is_empty() {
        out.push_str(&format!(
            "Existing Charts on Sheet ({}): {}\n\n",
            snap.existing_charts.len(),
            serde_json::to_string(&snap.existing_charts).unwrap_or_default()
        ));
    }

    out.push_str("--- ACTIVE SHEET CELL VALUES (Markdown Grid by Row & Column Letter) ---\n");
    out.push_str(&snap.markdown_grid);
    out.push_str("=================================\n");
    out
}

/// Build an adaptive workbook digest `(context_text, sheet_is_empty, has_tables, active_sheet)`:
/// - `compact == true` (SLM / fast local / Terminal mode): crisp schema + cross-sheet table
///   indicators (`Table 1`, `Table 2`, …) + 16-row preview.
/// - `compact == false` (large cloud models): full table & grid snapshot.
#[cfg(not(target_arch = "wasm32"))]
fn build_adaptive_workbook_context(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    compact: bool,
    sheet_events: &[String],
) -> (String, bool, bool, String) {
    let Some(snap) = detect_sheet_tables(control_tx, ctx, None) else {
        return ("=== LIVE WORKBOOK CONTEXT ===\n(Could not read workbook state)\n".into(), true, false, "Sheet1".into());
    };
    let is_empty = snap.used_range.is_none();
    let has_tables = !snap.tables.is_empty();
    let active_name = snap.active_sheet.clone();
    let events_banner = format_sheet_events_banner(sheet_events, &active_name);
    if !compact {
        let mut full = events_banner;
        full.push_str(&format_live_workbook_context(&snap));
        return (full, is_empty, has_tables, active_name);
    }

    let mut out = events_banner;
    out.push_str("=== LIVE GRID & TABLE CONTEXT ===\n");
    out.push_str(&format!("Sheet: \"{}\" | Active Cell: {} | Selection: {}\n", snap.active_sheet, snap.active_cell, snap.selection));
    if !snap.workbook_tables_digest.is_empty() {
        out.push_str(&snap.workbook_tables_digest);
    } else if snap.all_sheets.len() > 1 {
        let names: Vec<&str> = snap.all_sheets.iter().filter_map(|s| s.get("name").and_then(Value::as_str)).collect();
        out.push_str(&format!("Sheets: {}\n", names.join(", ")));
    }
    let Some(ur) = snap.used_range else {
        out.push_str("Sheet Status: EMPTY (no data cells yet).\n");
        return (out, true, false, active_name);
    };
    out.push_str(&format!("Used Range: {}\n", ur.a1()));
    for (ti, t) in snap.tables.iter().take(6).enumerate() {
        let cols: Vec<String> = t.columns.iter().map(|c| format!("{}: \"{}\" ({:?})", c.letter, c.header, c.kind)).collect();
        out.push_str(&format!(
            "Table #{} \"{}\" ({}) rows {}..{}{} | Columns: {}\n",
            ti + 1,
            t.name,
            t.full_range.a1(),
            t.data_start_row + 1,
            t.data_end_row + 1,
            t.totals_row.map(|r| format!(", totals row {}", r + 1)).unwrap_or_default(),
            cols.join(", ")
        ));
    }
    if !snap.existing_charts.is_empty() {
        out.push_str(&format!("Existing Charts: {}\n", snap.existing_charts.len()));
    }
    let preview_lines: Vec<&str> = snap.markdown_grid.lines().take(18).collect();
    if !preview_lines.is_empty() {
        out.push_str(&preview_lines.join("\n"));
        out.push('\n');
    }
    (out, false, has_tables, active_name)
}

#[cfg(not(target_arch = "wasm32"))]
fn call_control(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context, method: &str, params: Value) -> Result<Value, String> {
    let Some(tx) = control_tx else {
        return Err("control channel not connected".into());
    };
    let (req, rx) = ControlRequest::new(method, params);
    let state = Arc::clone(&req.state);
    tx.send(req).map_err(|_| "UI control channel closed".to_string())?;
    ctx.request_repaint();
    let reply = rx.recv_timeout(std::time::Duration::from_secs(15)).map_err(|_| {
        ControlRequest::abandon(&state);
        "timed out waiting for UI thread".to_string()
    })?;
    if reply.get("ok").and_then(Value::as_bool) == Some(true) {
        Ok(reply.get("result").cloned().unwrap_or(Value::Null))
    } else {
        Err(reply.get("error").and_then(Value::as_str).unwrap_or("command failed").to_string())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn normalize_chart_type(raw: &str) -> (String, String) {
    let clean = raw.trim().to_ascii_lowercase().replace(['-', '_', ' '], "");
    match clean.as_str() {
        "column" | "columnchart" | "clusteredcolumn" | "verticalbar" => ("column".into(), String::new()),
        "stackedcolumn" | "columnstacked" => ("column".into(), "stacked".into()),
        "stackedcolumn100" | "columnstacked100" => ("column".into(), "stacked100".into()),
        "bar" | "barchart" | "clusteredbar" | "horizontalbar" => ("bar".into(), String::new()),
        "stackedbar" | "barstacked" => ("bar".into(), "stacked".into()),
        "line" | "linechart" => ("line".into(), "markers".into()),
        "linemarkers" | "linewithmarkers" => ("line".into(), "markers".into()),
        "pie" | "piechart" => ("pie".into(), String::new()),
        "doughnut" | "donut" | "doughnutchart" | "donutchart" => ("doughnut".into(), String::new()),
        "area" | "areachart" => ("area".into(), String::new()),
        "scatter" | "scatterplot" | "xy" => ("scatter".into(), String::new()),
        "radar" | "radarchart" => ("radar".into(), String::new()),
        "waterfall" => ("waterfall".into(), String::new()),
        "funnel" => ("funnel".into(), String::new()),
        "treemap" => ("treemap".into(), String::new()),
        "sunburst" => ("sunburst".into(), String::new()),
        "histogram" => ("histogram".into(), String::new()),
        "boxwhisker" | "boxplot" => ("boxWhisker".into(), String::new()),
        "combo" => ("combo".into(), String::new()),
        _ => ("column".into(), String::new()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn prompt_wants_append_chart(prompt: &str) -> bool {
    let low = prompt.to_ascii_lowercase();
    low.contains("tambah") || low.contains("add another") || low.contains("lagi")
}

#[cfg(not(target_arch = "wasm32"))]
fn prompt_wants_merge_tables(prompt: &str) -> bool {
    let low = prompt.to_ascii_lowercase();
    low.contains("gabung")
        || low.contains("satukan")
        || low.contains("jadikan satu")
        || low.contains("kombinasi")
        || low.contains("merge")
        || low.contains("combine")
        || low.contains("join")
}

#[cfg(not(target_arch = "wasm32"))]
fn finalize_turn_table_metadata(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context, turn_ctx: &TurnContext) {
    if turn_ctx.tool_success_count > 0 || !turn_ctx.turn_actions.is_empty() {
        let _ = call_control(
            control_tx,
            ctx,
            "ai.record_turn_table_metadata",
            json!({"prompt": turn_ctx.user_prompt, "actions": turn_ctx.turn_actions}),
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn prompt_wants_delete_all(prompt: &str) -> bool {
    let low = prompt.trim().to_ascii_lowercase();
    if matches!(low.as_str(), "delete" | "delete all" | "remove all" | "delete data" | "delete all data" | "clear" | "clear all" | "reset" | "wipe") {
        return true;
    }
    let has_del = low.contains("clear") || low.contains("delete") || low.contains("remove") || low.contains("wipe") || low.contains("reset");
    let mentions_all = low.contains("all")
        || low.contains("entire")
        || low.contains("whole")
        || low.contains("everything")
        || low.contains("sheet")
        || (low.contains("data") && (low.contains("chart") || low.contains("visual") || low.contains("graph") || low.contains("table")));
    has_del && mentions_all
}

#[cfg(not(target_arch = "wasm32"))]
fn prompt_wants_delete_charts(prompt: &str) -> bool {
    let low = prompt.trim().to_ascii_lowercase();
    let has_del = low.contains("clear") || low.contains("delete") || low.contains("remove");
    let has_chart = low.contains("chart") || low.contains("visual") || low.contains("grafik") || low.contains("diagram");
    has_del && has_chart && !prompt_wants_delete_all(prompt)
}

#[cfg(not(target_arch = "wasm32"))]
fn humanize_tool_start(name: &str, args: &Value) -> String {
    let r = args.get("range").or_else(|| args.get("cell")).and_then(Value::as_str).unwrap_or("");
    match name {
        "inspect_workbook" => "Inspecting the active sheet structure…".into(),
        "read_range" => {
            if r.is_empty() {
                "Reading the active sheet data…".into()
            } else {
                format!("Reading cell {r}…")
            }
        }
        "write_range" => {
            let rows = args.get("values").and_then(Value::as_array).map(Vec::len).unwrap_or(0);
            if rows > 0 && !r.is_empty() {
                format!("Writing {rows} rows to {r}…")
            } else if !r.is_empty() {
                format!("Writing data to {r}…")
            } else {
                "Writing data to the table…".into()
            }
        }
        "set_cell" => {
            if !r.is_empty() {
                format!("Setting cell {r}…")
            } else {
                "Setting the cell value…".into()
            }
        }
        "format_range" => {
            if !r.is_empty() {
                format!("Formatting {r}…")
            } else {
                "Formatting the table…".into()
            }
        }
        "create_table" => {
            if !r.is_empty() {
                format!("Creating a table on {r}…")
            } else {
                "Creating the table…".into()
            }
        }
        "insert_chart" => {
            let title = args.get("title").and_then(Value::as_str).unwrap_or("");
            if !title.is_empty() { format!("Creating chart {title}…") } else { "Creating a comparison chart…".into() }
        }
        "copy_table" | "copy_tables" => {
            let src = args.get("source_sheet").or_else(|| args.get("sheet")).and_then(Value::as_str).unwrap_or("");
            if !src.is_empty() { format!("Copying table(s) from {src}…") } else { "Copying table(s)…".into() }
        }
        "clear_range" => {
            if let Some(tbl) = args.get("table") {
                format!("Clearing table {tbl}…")
            } else if !r.is_empty() {
                format!("Clearing {r}…")
            } else {
                "Clearing data, fills and chart widgets…".into()
            }
        }
        "delete_chart" => "Deleting chart widgets…".into(),
        "evaluate_formula" => "Evaluating the formula…".into(),
        "list_commands" => {
            let search = args.get("search").and_then(Value::as_str).unwrap_or("");
            if search.is_empty() { "Searching GridCraft commands…".into() } else { format!("Searching command \"{search}\"…") }
        }
        "describe_command" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("command");
            format!("Reading command details: {cmd}…")
        }
        "execute_commands" => {
            let n = args.get("commands").and_then(Value::as_array).map(Vec::len).unwrap_or(0);
            format!("Running {n} commands…")
        }
        "list_functions" => "Searching worksheet functions…".into(),
        "get_cell" => {
            if r.is_empty() {
                "Reading the cell…".into()
            } else {
                format!("Reading cell {r}…")
            }
        }
        "select" => {
            if r.is_empty() {
                "Selecting range…".into()
            } else {
                format!("Selecting {r}…")
            }
        }
        "sort_range" => {
            if r.is_empty() {
                "Sorting data…".into()
            } else {
                format!("Sorting {r}…")
            }
        }
        "filter_range" | "filter" => "Filtering table…".into(),
        "undo" => "Undo…".into(),
        "redo" => "Redo…".into(),
        "create_report" => "Building a clean report…".into(),
        "layout_sheet" => "Applying a readable layout…".into(),
        "ui_control" => {
            let method = args.get("method").and_then(Value::as_str).unwrap_or("ui");
            format!("Running UI action {method}…")
        }
        "execute_command" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("command");
            format!("Running command {cmd}…")
        }
        "manage_sheets"
        | "manage_rows_columns"
        | "edit_range"
        | "find_replace"
        | "manage_table"
        | "manage_chart"
        | "manage_pivot"
        | "manage_slicer"
        | "conditional_format"
        | "data_tools"
        | "manage_formulas"
        | "analyze_data"
        | "manage_review"
        | "insert_object"
        | "configure_view"
        | "page_layout"
        | "run_automation" => {
            let act = args.get("action").and_then(Value::as_str).unwrap_or("");
            if act.is_empty() { format!("Running {name}…") } else { format!("Running {name} ({act})…") }
        }
        "insert_sparkline" => "Inserting sparkline…".into(),
        _ => format!("Running {name}…"),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn humanize_tool_done(name: &str, args: &Value, result: &Value) -> String {
    let r = args.get("range").or_else(|| args.get("cell")).or_else(|| result.get("range")).and_then(Value::as_str).unwrap_or("");
    match name {
        "inspect_workbook" => "Checked the active sheet structure".into(),
        "read_range" => {
            if !r.is_empty() {
                format!("Read data on {r}")
            } else {
                "Read the active sheet data".into()
            }
        }
        "write_range" => {
            let rows = args.get("values").and_then(Value::as_array).map(Vec::len).unwrap_or(0);
            if rows > 0 && !r.is_empty() {
                format!("Wrote {rows} rows to {r}")
            } else if !r.is_empty() {
                format!("Wrote data to {r}")
            } else {
                "Wrote data to the table".into()
            }
        }
        "set_cell" => {
            if !r.is_empty() {
                format!("Updated cell {r}")
            } else {
                "Updated the cell".into()
            }
        }
        "format_range" => {
            if !r.is_empty() {
                format!("Formatted {r}")
            } else {
                "Formatted the table".into()
            }
        }
        "create_table" => {
            if !r.is_empty() {
                format!("Created a table on {r}")
            } else {
                "Created the table".into()
            }
        }
        "insert_chart" => {
            let ctype = result.get("type").or_else(|| args.get("type")).and_then(Value::as_str).unwrap_or("chart");
            let title = result.get("title").or_else(|| args.get("title")).and_then(Value::as_str).unwrap_or("Visual");
            let at = result.get("at").or_else(|| args.get("at")).and_then(Value::as_str).unwrap_or("");
            if !at.is_empty() { format!("Created {ctype} chart: {title} (at {at})") } else { format!("Created {ctype} chart: {title}") }
        }
        "copy_table" | "copy_tables" => {
            let count = result.get("copiedCount").and_then(Value::as_u64).unwrap_or(1);
            let src = result.get("sourceSheet").and_then(Value::as_str).unwrap_or("");
            let dst = result.get("targetSheet").and_then(Value::as_str).unwrap_or("");
            if !src.is_empty() && !dst.is_empty() {
                format!("Copied {count} table(s) from {src} to {dst}")
            } else {
                format!("Copied {count} table(s)")
            }
        }
        "clear_range" => {
            if let Some(tbl) = result.get("table").and_then(Value::as_str) {
                let rng = result.get("range").and_then(Value::as_str).unwrap_or("");
                if !rng.is_empty() { format!("Cleared {tbl} ({rng})") } else { format!("Cleared {tbl}") }
            } else if let Some(rng) = result.get("range").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                format!("Cleared range {rng}")
            } else {
                "Cleared data, fills, tables and chart widgets".into()
            }
        }
        "delete_chart" => "Deleted chart widgets".into(),
        "evaluate_formula" => "Formula evaluated".into(),
        "list_commands" => "Searched commands".into(),
        "describe_command" => "Read command details".into(),
        "execute_commands" => {
            let n = args.get("commands").and_then(Value::as_array).map(Vec::len).unwrap_or(0);
            format!("{n} commands executed")
        }
        "list_functions" => "Read worksheet functions".into(),
        "get_cell" => {
            if r.is_empty() {
                "Read the cell".into()
            } else {
                format!("Read cell {r}")
            }
        }
        "select" => {
            if r.is_empty() {
                "Updated selection".into()
            } else {
                format!("Selected {r}")
            }
        }
        "sort_range" => {
            if r.is_empty() {
                "Sorted the data".into()
            } else {
                format!("Sorted {r}")
            }
        }
        "filter_range" | "filter" => "Filtered table".into(),
        "undo" => "Undone".into(),
        "redo" => "Redone".into(),
        "create_report" => "Built a clean report".into(),
        "layout_sheet" => "Layout applied".into(),
        "ui_control" => {
            let method = args.get("method").and_then(Value::as_str).unwrap_or("ui");
            format!("UI action {method} finished")
        }
        "execute_command" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("command");
            format!("Command {cmd} finished")
        }
        "manage_sheets"
        | "manage_rows_columns"
        | "edit_range"
        | "find_replace"
        | "manage_table"
        | "manage_chart"
        | "manage_pivot"
        | "manage_slicer"
        | "conditional_format"
        | "data_tools"
        | "manage_formulas"
        | "analyze_data"
        | "manage_review"
        | "insert_object"
        | "configure_view"
        | "page_layout"
        | "run_automation" => {
            let act = args.get("action").and_then(Value::as_str).unwrap_or("");
            if act.is_empty() { format!("{name} finished") } else { format!("{name} ({act}) finished") }
        }
        "insert_sparkline" => "Sparkline inserted".into(),
        _ => format!("{name} finished"),
    }
}

/// Detect if the user prompt explicitly asked to create N charts/visuals (e.g. "make 3 comparison charts").
#[cfg(not(target_arch = "wasm32"))]
fn requested_chart_count(prompt: &str) -> Option<usize> {
    let low = prompt.to_ascii_lowercase();
    let has_create = low.contains("make")
        || low.contains("bikin")
        || low.contains("tampilkan")
        || low.contains("create")
        || low.contains("generate")
        || low.contains("insert")
        || low.contains("make");
    let has_visual = low.contains("visual") || low.contains("chart") || low.contains("grafik") || low.contains("diagram");
    if !(has_create && has_visual) {
        return None;
    }

    let tokens: Vec<&str> = low.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).collect();
    for (i, &tok) in tokens.iter().enumerate() {
        let next_is_visual = tokens.get(i + 1).is_some_and(|&nx| {
            nx.starts_with("visual")
                || nx.starts_with("chart")
                || nx.starts_with("grafik")
                || nx.starts_with("diagram")
                || nx.starts_with("perbandingan")
        });
        if next_is_visual {
            let n = match tok {
                "1" | "satu" | "one" => Some(1),
                "2" | "dua" | "two" => Some(2),
                "3" | "tiga" | "three" => Some(3),
                "4" | "empat" | "four" => Some(4),
                "5" | "lima" | "five" => Some(5),
                _ => None,
            };
            if let Some(count) = n {
                return Some(count);
            }
        }
    }
    Some(1)
}

/// Smart Chart Integrator & Multi-Visual Engine:
/// - Synchronizes merged/expanded table formatting with Table 1 first so the chart range covers all merged rows.
/// - Automatically binds charts to the active table's real category column and real numeric columns
///   (skipping ID columns, non-numeric text columns like `Category`, empty sparkline columns, and bottom `Total` summary rows).
/// - Guarantees that when multiple comparison visuals are created in a turn, each visual has a distinct chart type,
///   meaningful comparative data series, visible `dataLabels`, and non-overlapping dashboard coordinates!
#[cfg(not(target_arch = "wasm32"))]
fn smart_insert_chart(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    args: &Value,
    turn_ctx: &mut TurnContext,
) -> Result<Value, String> {
    let empty_map = Map::new();
    let a = args.as_object().unwrap_or(&empty_map);
    let raw_range = a
        .get("range")
        .or_else(|| a.get("data_range"))
        .or_else(|| a.get("source"))
        .or_else(|| a.get("dataRange"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let range_sheet_prefix = raw_range.split([',', ';']).next().and_then(|part| split_sheet(part.trim()).0);
    let sheet_opt = a
        .get("sheet")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_matches('\'').to_string())
        .or(range_sheet_prefix);

    let exec = |cmd: &str, p: Value| {
        if let Some(ref sh_name) = sheet_opt {
            call_control(control_tx, ctx, "ai.exec_scoped", json!({"sheet": sh_name, "command": cmd, "params": p}))
        } else {
            call_control(control_tx, ctx, "engine.execute", json!({"command": cmd, "params": p}))
        }
    };

    // Synchronize merged/expanded table formatting on the target sheet BEFORE reading the table for charting!
    let _ = call_control(
        control_tx,
        ctx,
        "ai.sync_table_format",
        json!({"sheet": sheet_opt, "merge_requested": prompt_wants_merge_tables(&turn_ctx.user_prompt)}),
    );

    // 1. Clear leftover charts on the target sheet before the first chart of a "make ... charts" request
    if !turn_ctx.cleared_existing_charts && !prompt_wants_append_chart(&turn_ctx.user_prompt) {
        turn_ctx.cleared_existing_charts = true;
        if let Some(snap) = detect_sheet_tables(control_tx, ctx, sheet_opt.as_deref()) {
            for ch in &snap.existing_charts {
                if let Some(id) = ch.get("id").and_then(Value::as_u64) {
                    let _ = exec("chart.delete", json!({"chart": id}));
                }
            }
        }
    }

    let snap =
        detect_sheet_tables(control_tx, ctx, sheet_opt.as_deref()).ok_or_else(|| "Failed to read target sheet data to create chart.".to_string())?;
    let table = if let Some(tbl_sel) = a.get("table").filter(|v| !v.is_null())
        && let Some(r_str) = resolve_semantic_range(control_tx, ctx, None, sheet_opt.as_deref(), Some(tbl_sel), false)
        && let Some(parsed_r) = RangeRef::parse(split_sheet(&r_str).1)
    {
        snap.tables.iter().find(|t| ranges_intersect(t.full_range, parsed_r)).or_else(|| snap.tables.first())
    } else {
        snap.tables.first()
    };
    let Some(table) = table else {
        return Err(format!("No table or data found on `{}` to visualize.", snap.active_sheet));
    };

    let plan = build_comparison_visual_plan(table);
    if plan.is_empty() {
        return Err(format!("The table on `{}` has no numeric columns to visualize.", snap.active_sheet));
    }

    let raw_type = a
        .get("type")
        .or_else(|| a.get("chart_type"))
        .or_else(|| a.get("kind"))
        .or_else(|| a.get("chartType"))
        .and_then(Value::as_str)
        .unwrap_or("column");
    let (mut req_type, mut req_sub) = normalize_chart_type(raw_type);
    if let Some(s) = a.get("subtype").and_then(Value::as_str)
        && !s.trim().is_empty()
    {
        req_sub = s.trim().to_string();
    }

    let raw_title = a.get("title").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("Chart Title"));

    let cat_col_default = table
        .columns
        .iter()
        .find(|c| c.kind == ColKind::Category)
        .or_else(|| table.columns.first())
        .map(|c| c.col)
        .unwrap_or(table.full_range.start.col);

    let mut chosen_cat_col = cat_col_default;
    let mut chosen_val_cols: Vec<u32> = Vec::new();

    if !raw_range.trim().is_empty() {
        let mut parsed_areas = Vec::new();
        for part in raw_range.split([',', ';']) {
            let (_, body) = split_sheet(part.trim());
            if let Some(r) = RangeRef::parse(body.trim()) {
                parsed_areas.push(r);
            }
        }
        if parsed_areas.len() > 1 {
            // Multi-area range: first area is category if it's a Category column, rest are value columns
            let first_c = parsed_areas[0].start.col;
            if table.columns.iter().any(|c| c.col == first_c && c.kind == ColKind::Category) {
                chosen_cat_col = first_c;
            }
            for area in parsed_areas.iter().skip(1) {
                for col in area.start.col..=area.end.col {
                    if let Some(tc) = table.columns.iter().find(|c| c.col == col)
                        && matches!(tc.kind, ColKind::Numeric | ColKind::Total | ColKind::Rate)
                        && !chosen_val_cols.contains(&col)
                    {
                        chosen_val_cols.push(col);
                    }
                }
            }
        } else if let Some(single) = parsed_areas.first() {
            // Single contiguous range: if it spans a narrow sub-selection of numeric columns, keep those
            let spans_whole_table = single.width() >= table.full_range.width().saturating_sub(1);
            if !spans_whole_table {
                for col in single.start.col..=single.end.col {
                    if let Some(tc) = table.columns.iter().find(|c| c.col == col)
                        && matches!(tc.kind, ColKind::Numeric | ColKind::Total | ColKind::Rate)
                        && !chosen_val_cols.contains(&col)
                    {
                        chosen_val_cols.push(col);
                    }
                }
            }
        }
    }

    // If `chosen_val_cols` is still empty, match column headers or sales/total keywords from `title` or user prompt.
    if chosen_val_cols.is_empty() {
        let search_text = format!("{} {}", raw_title.unwrap_or(""), turn_ctx.user_prompt).to_ascii_lowercase();
        for tc in &table.columns {
            if matches!(tc.kind, ColKind::Numeric | ColKind::Total | ColKind::Rate) {
                let h_low = tc.header.to_ascii_lowercase();
                if !h_low.is_empty() && search_text.contains(&h_low) {
                    chosen_val_cols.push(tc.col);
                }
            }
        }
        if chosen_val_cols.is_empty()
            && ["penjualan", "sales", "revenue", "pendapatan", "omzet", "total"].iter().any(|k| search_text.contains(k))
            && let Some(tot) = table.columns.iter().find(|c| c.kind == ColKind::Total)
        {
            chosen_val_cols.push(tot.col);
        }
    }

    // Single-series charts (`pie`, `doughnut`, `funnel`, `treemap`, `waterfall`) can only plot 1 numeric column!
    let is_single_series_kind = matches!(req_type.as_str(), "pie" | "doughnut" | "funnel" | "treemap" | "sunburst" | "waterfall");
    if is_single_series_kind && chosen_val_cols.len() > 1 {
        let preferred = chosen_val_cols
            .iter()
            .copied()
            .find(|&c| table.columns.iter().any(|tc| tc.col == c && tc.kind == ColKind::Total))
            .or_else(|| chosen_val_cols.last().copied());
        chosen_val_cols = preferred.into_iter().collect();
    }

    // Check if this chart would duplicate a visual already inserted in this turn (same chart_type OR same (chart_type, val_cols))
    let chart_turn_idx = turn_ctx.charts_inserted.len();
    let type_already_used = turn_ctx.charts_inserted.iter().any(|prev| prev.chart_type == req_type);
    let exact_dup =
        turn_ctx.charts_inserted.iter().any(|prev| prev.chart_type == req_type && prev.cat_col == chosen_cat_col && prev.val_cols == chosen_val_cols);

    let mut final_title = raw_title.map(str::to_string);

    if chosen_val_cols.is_empty() || exact_dup || (chart_turn_idx > 0 && type_already_used) {
        // Pick the first spec from `plan` whose `chart_type` (or `(chart_type, val_cols)`) hasn't been used yet!
        let fallback_spec = plan
            .iter()
            .find(|sp| !turn_ctx.charts_inserted.iter().any(|prev| prev.chart_type == sp.chart_type))
            .or_else(|| plan.get(chart_turn_idx % plan.len()))
            .unwrap_or(&plan[0]);

        if chosen_val_cols.is_empty() || exact_dup {
            chosen_cat_col = fallback_spec.cat_col;
            chosen_val_cols = fallback_spec.val_cols.clone();
            final_title = Some(fallback_spec.title.clone());
        }
        if type_already_used || exact_dup {
            req_type = fallback_spec.chart_type.clone();
            req_sub = fallback_spec.subtype.clone();
            if final_title.is_none() || exact_dup {
                final_title = Some(fallback_spec.title.clone());
            }
        }
    }

    // Re-check single-series constraint if `req_type` changed to `pie` / `doughnut`
    if matches!(req_type.as_str(), "pie" | "doughnut" | "funnel" | "treemap" | "sunburst" | "waterfall")
        && chosen_val_cols.len() > 1
        && let Some(last_c) = chosen_val_cols.last().copied()
    {
        chosen_val_cols = vec![last_c];
    }

    // Build the exact multi-area range: `{cat_col_range},{val_col1_range},...`
    let top_row = table.header_row.unwrap_or(table.data_start_row);
    let end_row = table.data_end_row;
    let cat_letter = col_to_letters(chosen_cat_col);
    let mut range_parts = vec![format!("{cat_letter}{}:{cat_letter}{}", top_row + 1, end_row + 1)];
    let mut val_headers = Vec::new();
    for &vc in &chosen_val_cols {
        let vl = col_to_letters(vc);
        range_parts.push(format!("{vl}{}:{vl}{}", top_row + 1, end_row + 1));
        if let Some(tc) = table.columns.iter().find(|c| c.col == vc) {
            val_headers.push(tc.header.clone());
        }
    }
    let multi_range_str = range_parts.join(",");

    let cat_header = table.columns.iter().find(|c| c.col == chosen_cat_col).map(|c| c.header.as_str()).unwrap_or("Category");

    let resolved_title = final_title.unwrap_or_else(|| {
        let joined = val_headers.join(", ");
        match req_type.as_str() {
            "pie" | "doughnut" => format!("{joined} Share by {cat_header}"),
            "line" | "area" => format!("{joined} Trend by {cat_header}"),
            "bar" => format!("{joined} Ranking by {cat_header}"),
            _ => format!("{joined} by {cat_header}"),
        }
    });

    // Pick a clean non-overlapping anchor cell (`at`)
    let raw_at = a.get("at").and_then(Value::as_str).map(str::trim).unwrap_or("");
    let at_already_used = !raw_at.is_empty() && turn_ctx.charts_inserted.iter().any(|prev| prev.anchor.eq_ignore_ascii_case(raw_at));
    let at_overlaps_table = !raw_at.is_empty() && CellRef::parse(raw_at).is_some_and(|c| table.full_range.contains(c));
    let final_anchor =
        if raw_at.is_empty() || at_already_used || at_overlaps_table { dashboard_chart_anchor(table, chart_turn_idx) } else { raw_at.to_string() };

    // Execute `insert.chart` with the exact multi-area range
    let mut insert_params = json!({
        "range": multi_range_str,
        "type": req_type,
        "title": resolved_title,
        "at": final_anchor,
        "width": 430,
        "height": 240
    });
    if !req_sub.is_empty() {
        insert_params["subtype"] = json!(req_sub);
    }

    let insert_res = match exec("insert.chart", insert_params) {
        Ok(v) => v,
        Err(_) => {
            // Fallback if `cat_col` had numeric category labels: insert on first value col, then attach categories via `chart.selectData`
            let vc = chosen_val_cols.first().copied().unwrap_or(chosen_cat_col);
            let vl = col_to_letters(vc);
            let val_range = format!("{vl}{}:{vl}{}", top_row + 1, end_row + 1);
            let v = exec(
                "insert.chart",
                json!({
                    "range": val_range,
                    "type": req_type,
                    "title": resolved_title,
                    "at": final_anchor,
                    "width": 430,
                    "height": 240
                }),
            )?;
            if let Some(cid) = v.get("chart").and_then(Value::as_u64) {
                let cat_data_range = format!("{cat_letter}{}:{cat_letter}{}", table.data_start_row + 1, end_row + 1);
                let _ = exec("chart.selectData", json!({"chart": cid, "categories": cat_data_range}));
            }
            v
        }
    };

    // Enable `dataLabels: true` and distinct visual style via `chart.set` so values are visibly integrated on the chart!
    if let Some(cid) = insert_res.get("chart").and_then(Value::as_u64) {
        let style_id = ((chart_turn_idx % 6) + 1) as u32;
        let _ = exec(
            "chart.set",
            json!({
                "chart": cid,
                "title": resolved_title,
                "at": final_anchor,
                "width": 430,
                "height": 240,
                "dataLabels": true,
                "style": style_id
            }),
        );
    }

    turn_ctx.charts_inserted.push(InsertedChartRecord {
        chart_type: req_type.clone(),
        cat_col: chosen_cat_col,
        val_cols: chosen_val_cols,
        anchor: final_anchor.clone(),
    });

    Ok(json!({
        "sheet": snap.active_sheet,
        "chart": insert_res.get("chart"),
        "type": req_type,
        "range": multi_range_str,
        "title": resolved_title,
        "at": final_anchor,
        "dataLabels": true
    }))
}

/// Post-turn consistency engine:
/// 1. If the user asked to delete/clear all (`"delete"`, `"delete all"`, `"clear"`, `"reset"`),
///    executes `"ai.deep_clear"` so 100% of data, cell background colors, formal tables, sparklines,
///    conditional formats, and chart widgets are removed!
/// 2. If the user asked to delete charts (`"delete chart"` / `"delete visual"`), removes all chart widgets.
/// 3. Otherwise:
///    - Synchronizes merged/expanded table formatting with Table 1's blueprint (`"ai.sync_table_format"`).
///    - Cleans up any orphaned chart widgets or empty formal tables (`"ai.cleanup_orphaned_charts"`).
///    - Auto-completes any remaining requested comparison visuals (`requested_chart_count`).
#[cfg(not(target_arch = "wasm32"))]
fn ensure_post_turn_consistency(
    control_tx: &Option<Sender<ControlRequest>>,
    tx: &Sender<WorkerEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
    turn_ctx: &mut TurnContext,
) {
    if cancel.load(Ordering::SeqCst) {
        return;
    }

    if prompt_wants_delete_all(&turn_ctx.user_prompt) {
        let _ = call_control(control_tx, ctx, "ai.deep_clear", json!({"all": true}));
        return;
    }

    if prompt_wants_delete_charts(&turn_ctx.user_prompt) {
        if let Some(snap) = detect_sheet_tables(control_tx, ctx, None) {
            for ch in &snap.existing_charts {
                if let Some(id) = ch.get("id").and_then(Value::as_u64) {
                    let _ = call_control(control_tx, ctx, "engine.execute", json!({"command": "chart.delete", "params": {"chart": id}}));
                }
            }
        }
        let _ = call_control(control_tx, ctx, "ai.cleanup_orphaned_charts", json!({}));
        return;
    }

    // Synchronize merged/expanded table formatting with Table 1's blueprint
    let _ = call_control(control_tx, ctx, "ai.sync_table_format", json!({"merge_requested": prompt_wants_merge_tables(&turn_ctx.user_prompt)}));

    // Clean up any orphaned chart widgets or empty formal tables left behind after partial clears
    let _ = call_control(control_tx, ctx, "ai.cleanup_orphaned_charts", json!({}));

    let Some(target_count) = requested_chart_count(&turn_ctx.user_prompt) else {
        return;
    };
    while turn_ctx.charts_inserted.len() < target_count {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let next_idx = turn_ctx.charts_inserted.len() + 1;
        let _ = tx.send(WorkerEvent::ToolStart { name: "insert_chart".into(), args: format!("Creating comparison chart #{next_idx}…") });
        ctx.request_repaint();
        match smart_insert_chart(control_tx, ctx, &json!({}), turn_ctx) {
            Ok(v) => {
                turn_ctx.tool_success_count += 1;
                let _ = tx.send(WorkerEvent::ToolDone {
                    name: "insert_chart".into(),
                    summary: humanize_tool_done("insert_chart", &json!({}), &v),
                    is_error: false,
                });
                ctx.request_repaint();
            }
            Err(e) => {
                turn_ctx.tool_errors.push(e.clone());
                let _ =
                    tx.send(WorkerEvent::ToolDone { name: "insert_chart".into(), summary: format!("Failed to create chart: {e}"), is_error: true });
                ctx.request_repaint();
                break;
            }
        }
    }
}

/// Read the live command catalog once and cache it in memory so repeated tool calls, command
/// resolution and prompt builders cost zero cross-thread round-trips.
#[cfg(not(target_arch = "wasm32"))]
fn fetch_command_catalog(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context) -> Vec<crate::ai_tools::CommandInfo> {
    static CATALOG_CACHE: std::sync::OnceLock<Vec<crate::ai_tools::CommandInfo>> = std::sync::OnceLock::new();
    if let Some(cached) = CATALOG_CACHE.get() {
        return cached.clone();
    }
    match call_control(control_tx, ctx, "engine.commands", json!({})) {
        Ok(value) => {
            let parsed = crate::ai_tools::parse_catalog(&value);
            if !parsed.is_empty() {
                let _ = CATALOG_CACHE.set(parsed.clone());
            }
            parsed
        }
        Err(_) => Vec::new(),
    }
}

/// Extract an explicit target worksheet from `sheet` parameter or from a `Sheet!Range` prefix
/// (returns `None` for sheet-level management tools or destinationless copy parameters).
#[cfg(not(target_arch = "wasm32"))]
fn extract_explicit_target_sheet(tool_name: &str, a: &Map<String, Value>) -> Option<String> {
    if matches!(tool_name, "manage_sheets" | "copy_table" | "copy_tables" | "undo" | "redo") {
        return None;
    }
    if let Some(sh) = a.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        return Some(sh.trim_matches('\'').to_string());
    }
    for key in ["range", "cell", "location", "destination"] {
        if let Some(val) = a.get(key).and_then(Value::as_str)
            && let Some((pref, _)) = val.split([',', ';']).next().and_then(|part| split_sheet(part.trim()).0.map(|s| (s, ())))
        {
            return Some(pref);
        }
    }
    None
}

/// Resolve semantic range tokens (`""`, `"table"`, `"header"`, `"totals"`) against a target
/// worksheet (default: active sheet) and optional `table` selector so SLMs and LLMs can operate
/// cleanly across sheets without guessing coordinates.
#[cfg(not(target_arch = "wasm32"))]
fn resolve_semantic_range(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    raw: Option<&str>,
    target_sheet: Option<&str>,
    table_sel: Option<&Value>,
    exclude_totals: bool,
) -> Option<String> {
    let trimmed = raw.map(str::trim).unwrap_or("");
    let (prefix, body) = split_sheet(trimmed);
    let body = body.trim();
    if !body.is_empty()
        && !matches!(
            body.to_ascii_lowercase().as_str(),
            "auto" | "table" | "used" | "active" | "selection" | "header" | "headers" | "total" | "totals"
        )
    {
        return Some(body.to_string());
    }
    let eff_sheet = target_sheet.map(str::trim).filter(|s| !s.is_empty()).or(prefix.as_deref());
    let snap = detect_sheet_tables(control_tx, ctx, eff_sheet)?;
    let keyword = body.to_ascii_lowercase();

    let picked_table = if let Some(sel) = table_sel.filter(|v| !v.is_null()) {
        let by_idx = sel.as_u64().and_then(|n| {
            let p1 = format!("Table {n}");
            let p2 = format!("Table {n} ");
            snap.tables
                .iter()
                .find(|t| t.name.eq_ignore_ascii_case(&p1) || t.name.starts_with(&p2))
                .or_else(|| snap.tables.get((n as usize).saturating_sub(1)))
        });
        by_idx.or_else(|| {
            sel.as_str().map(str::trim).filter(|s| !s.is_empty()).and_then(|s| {
                let low = s.to_ascii_lowercase();
                snap.tables
                    .iter()
                    .find(|t| t.name.eq_ignore_ascii_case(s) || t.full_range.a1().eq_ignore_ascii_case(s) || t.name.to_ascii_lowercase().contains(&low))
            })
        })
        .or_else(|| snap.tables.first())
    } else {
        snap.tables.first()
    };

    if let Some(table) = picked_table {
        let start_col = col_to_letters(table.full_range.start.col);
        let end_col = col_to_letters(table.full_range.end.col);
        match keyword.as_str() {
            "header" | "headers" => {
                let hr = table.header_row.unwrap_or(table.full_range.start.row) + 1;
                return Some(format!("{start_col}{hr}:{end_col}{hr}"));
            }
            "total" | "totals" => {
                let tr = table.totals_row.unwrap_or(table.full_range.end.row) + 1;
                return Some(format!("{start_col}{tr}:{end_col}{tr}"));
            }
            "selection" if eff_sheet.is_none() && snap.selection.contains(':') => return Some(snap.selection),
            _ => {}
        }
        if keyword.is_empty() && eff_sheet.is_none() && table_sel.is_none() && snap.selection.contains(':') {
            return Some(snap.selection);
        }
        let top_r = table.header_row.unwrap_or(table.data_start_row) + 1;
        let bot_r = if exclude_totals { table.data_end_row + 1 } else { table.full_range.end.row + 1 };
        return Some(format!("{start_col}{top_r}:{end_col}{bot_r}"));
    }
    snap.used_range.map(|u| u.a1())
}

/// Resolve a model-supplied column identifier (either a column letter `"C"` or a header name like
/// `"Total"` / `"Harga"` / `"Price"`) to a column letter on the targeted sheet's table.
#[cfg(not(target_arch = "wasm32"))]
fn resolve_column_identifier(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context, raw_col: &str, target_sheet: Option<&str>) -> String {
    let trimmed = raw_col.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.len() <= 3 && trimmed.chars().all(|c| c.is_ascii_alphabetic()) {
        // Check if a header actually has that exact short name (e.g. "ID" or "Qty"); otherwise keep column letters uppercase.
        if let Some(snap) = detect_sheet_tables(control_tx, ctx, target_sheet)
            && let Some(table) = snap.tables.first()
            && let Some(hit) = table.columns.iter().find(|c| c.header.eq_ignore_ascii_case(trimmed))
        {
            return hit.letter.clone();
        }
        return trimmed.to_ascii_uppercase();
    }
    if let Some(snap) = detect_sheet_tables(control_tx, ctx, target_sheet)
        && let Some(table) = snap.tables.first()
    {
        if let Some(exact) = table.columns.iter().find(|c| c.header.eq_ignore_ascii_case(trimmed)) {
            return exact.letter.clone();
        }
        let low = trimmed.to_ascii_lowercase();
        if let Some(partial) =
            table.columns.iter().find(|c| c.header.to_ascii_lowercase().contains(&low) || low.contains(&c.header.to_ascii_lowercase()))
        {
            return partial.letter.clone();
        }
    }
    trimmed.to_string()
}

/// Resolve the command a model asked for, turning unknown or known-unimplemented ids into messages
/// that tell it what to do next (list_commands, describe_command, nearest candidates).
#[cfg(not(target_arch = "wasm32"))]
fn resolve_requested_command(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    raw: &str,
) -> Result<(String, Vec<crate::ai_tools::CommandInfo>), String> {
    let catalog = fetch_command_catalog(control_tx, ctx);
    if catalog.is_empty() {
        if raw.trim().is_empty() {
            return Err("missing `command`: pass a GridCraft command id, e.g. \"home.bold\"".into());
        }
        return Ok((raw.trim().to_string(), catalog));
    }
    if let Some(feature) = crate::ai_tools::known_unimplemented(raw) {
        return Err(format!(
            "`{raw}` ({feature}) is a known-unimplemented Excel catalog entry in GridCraft. Pick a supported alternative from list_commands."
        ));
    }
    let id = crate::ai_tools::resolve_command_id(&catalog, raw)?;
    Ok((id, catalog))
}

/// Interpret descending sort intent across common LLM/SLM argument shapes (`order: "desc"`,
/// `direction: "descending"`, `descending: true`, `ascending: false`).
#[cfg(not(target_arch = "wasm32"))]
fn sort_order_is_descending(a: &Map<String, Value>) -> bool {
    if let Some(order) = a.get("order").or_else(|| a.get("direction")).and_then(Value::as_str) {
        let low = order.trim().to_ascii_lowercase();
        if low.starts_with("desc") || low == "z-a" || low == "largest" || low == "high" {
            return true;
        }
        if low.starts_with("asc") || low == "a-z" || low == "smallest" || low == "low" {
            return false;
        }
    }
    if let Some(desc) = a.get("descending").and_then(Value::as_bool) {
        return desc;
    }
    if let Some(asc) = a.get("ascending").and_then(Value::as_bool) {
        return !asc;
    }
    false
}

/// Normalize filter value criteria across common LLM/SLM argument shapes (`values: ["A"]`,
/// `values: "A"`, `criteria: "A"`, `value: "A"`, `equals: "A"`).
#[cfg(not(target_arch = "wasm32"))]
fn extract_filter_values(a: &Map<String, Value>) -> Option<Value> {
    let raw = a.get("values").or_else(|| a.get("criteria")).or_else(|| a.get("value")).or_else(|| a.get("equals")).or_else(|| a.get("match"))?;
    match raw {
        Value::Array(arr) => {
            let list: Vec<Value> = arr
                .iter()
                .filter_map(|v| match v {
                    Value::String(s) => Some(Value::String(s.clone())),
                    Value::Number(n) => Some(Value::String(n.to_string())),
                    Value::Bool(b) => Some(Value::String(b.to_string())),
                    _ => None,
                })
                .collect();
            Some(Value::Array(list))
        }
        Value::String(s) => Some(Value::Array(vec![Value::String(s.clone())])),
        Value::Number(n) => Some(Value::Array(vec![Value::String(n.to_string())])),
        Value::Bool(b) => Some(Value::Array(vec![Value::String(b.to_string())])),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn execute_mcp_tool(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    name: &str,
    args: &Value,
    turn_ctx: &mut TurnContext,
) -> Result<Value, String> {
    let res = execute_mcp_tool_inner(control_tx, ctx, name, args, turn_ctx)?;
    if !is_read_or_discovery_tool(name) && name != "ui_control" {
        let empty = Map::new();
        let a = args.as_object().unwrap_or(&empty);
        let sheet_from_res = if matches!(name, "copy_table" | "copy_tables") {
            res.get("targetSheet").and_then(Value::as_str).map(str::to_string)
        } else if name == "manage_sheets" {
            res.get("sheet")
                .or_else(|| res.get("name"))
                .or_else(|| a.get("to"))
                .or_else(|| a.get("name"))
                .or_else(|| a.get("sheet"))
                .and_then(Value::as_str)
                .map(|s| s.trim_matches('\'').to_string())
        } else {
            res.get("sheet").and_then(Value::as_str).map(str::to_string).or_else(|| extract_explicit_target_sheet(name, a))
        };
        let src_sheet = if matches!(name, "copy_table" | "copy_tables") {
            res.get("sourceSheet").and_then(Value::as_str).map(str::to_string)
        } else {
            None
        };
        let range_str = res
            .get("range")
            .or_else(|| a.get("range"))
            .or_else(|| a.get("cell"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        turn_ctx.turn_actions.push(json!({
            "tool": name,
            "sheet": sheet_from_res,
            "sourceSheet": src_sheet,
            "range": range_str,
            "detail": humanize_tool_done(name, args, &res),
        }));
    }
    Ok(res)
}

#[cfg(not(target_arch = "wasm32"))]
fn execute_mcp_tool_inner(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    name: &str,
    args: &Value,
    turn_ctx: &mut TurnContext,
) -> Result<Value, String> {
    let empty = Map::new();
    let a = args.as_object().unwrap_or(&empty);
    let eff_sheet = extract_explicit_target_sheet(name, a);
    let exec = |cmd: &str, p: Value| call_control(control_tx, ctx, "engine.execute", json!({"command": cmd, "params": p}));
    let exec_on = |sh: Option<&str>, cmd: &str, p: Value| {
        if let Some(sheet_name) = sh {
            call_control(control_tx, ctx, "ai.exec_scoped", json!({"sheet": sheet_name, "command": cmd, "params": p}))
        } else {
            call_control(control_tx, ctx, "engine.execute", json!({"command": cmd, "params": p}))
        }
    };

    match name {
        "inspect_workbook" => call_control(control_tx, ctx, "document.inspect", json!({})),
        "read_range" => call_control(control_tx, ctx, "sheet.read", args.clone()),
        "write_range" => {
            // Check if the AI called `write_range` with all empty/null values to clear a range
            let all_values_blank = a.get("values").and_then(Value::as_array).is_some_and(|rows| {
                !rows.is_empty()
                    && rows
                        .iter()
                        .all(|r| r.as_array().is_some_and(|cols| cols.iter().all(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))))
            });
            if all_values_blank {
                let r_str = a.get("range").and_then(Value::as_str).unwrap_or("");
                if turn_ctx.full_tool_access {
                    // Blank values mean "clear these cells"; a plain write must not also wipe their
                    // formats, so use Clear Contents instead of the legacy deep clear.
                    return exec_on(eff_sheet.as_deref(), "edit.clearContents", json!({"range": r_str}));
                }
                return call_control(control_tx, ctx, "ai.deep_clear", json!({"range": r_str, "sheet": eff_sheet}));
            }
            let mut res = exec_on(eff_sheet.as_deref(), "range.setValues", args.clone())?;
            let written_r = written_range_from_params(args).unwrap_or_default();
            let _ = call_control(control_tx, ctx, "ai.reconcile_table_styles", json!({"range": written_r, "sheet": eff_sheet}));
            if !turn_ctx.full_tool_access {
                let _ = call_control(
                    control_tx,
                    ctx,
                    "ai.sync_table_format",
                    json!({"sheet": eff_sheet, "merge_requested": prompt_wants_merge_tables(&turn_ctx.user_prompt)}),
                );
            }
            if let Some(ref sh) = eff_sheet
                && let Some(obj) = res.as_object_mut()
            {
                obj.entry("sheet").or_insert_with(|| json!(sh));
            }
            Ok(res)
        }
        "set_cell" => {
            let is_blank = a.get("input").is_some_and(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()));
            if is_blank {
                let c_str = a.get("cell").and_then(Value::as_str).unwrap_or("");
                if turn_ctx.full_tool_access {
                    return exec_on(eff_sheet.as_deref(), "edit.clearContents", json!({"range": c_str}));
                }
                return call_control(control_tx, ctx, "ai.deep_clear", json!({"range": c_str, "sheet": eff_sheet}));
            }
            let mut res = exec_on(eff_sheet.as_deref(), "cell.set", args.clone())?;
            if let Some(cell_r) = written_range_from_params(args) {
                let _ = call_control(control_tx, ctx, "ai.reconcile_table_styles", json!({"range": cell_r, "sheet": eff_sheet}));
            }
            if let Some(ref sh) = eff_sheet
                && let Some(obj) = res.as_object_mut()
            {
                obj.entry("sheet").or_insert_with(|| json!(sh));
            }
            Ok(res)
        }
        "get_cell" => exec_on(eff_sheet.as_deref(), "cell.get", args.clone()),
        "create_table" => call_control(control_tx, ctx, "ai.style_table", args.clone()),
        "insert_chart" => {
            // Normalize common LLM/SLM key aliases (`chart_type` / `kind` -> `type`).
            let mut normalized = args.clone();
            if let Some(obj) = normalized.as_object_mut()
                && !obj.contains_key("type")
                && let Some(alias) = obj.get("chart_type").or_else(|| obj.get("kind")).cloned()
            {
                obj.insert("type".into(), alias);
            }
            if turn_ctx.full_tool_access {
                let norm_map = normalized.as_object().unwrap_or(&empty);
                let mut p = crate::ai_tools::merge_command_params(norm_map);
                let missing_range = p.get("range").and_then(Value::as_str).map(str::trim).unwrap_or("").is_empty();
                if missing_range {
                    // Range omitted (zero-coordinate-bias call): auto-bind the target table's category + numeric columns!
                    return smart_insert_chart(control_tx, ctx, &normalized, turn_ctx);
                }
                if p.get("at").and_then(Value::as_str).map(str::trim).unwrap_or("").is_empty()
                    && let Some(snap) = detect_sheet_tables(control_tx, ctx, eff_sheet.as_deref())
                    && let Some(table) = snap.tables.first()
                    && let Some(obj) = p.as_object_mut()
                {
                    obj.insert("at".into(), json!(dashboard_chart_anchor(table, snap.existing_charts.len())));
                }
                let mut res = exec_on(eff_sheet.as_deref(), "insert.chart", p).map_err(|e| format!("command `insert.chart` failed: {e}"))?;
                if let Some(ref sh) = eff_sheet
                    && let Some(obj) = res.as_object_mut()
                {
                    obj.entry("sheet").or_insert_with(|| json!(sh));
                }
                Ok(res)
            } else {
                smart_insert_chart(control_tx, ctx, &normalized, turn_ctx)
            }
        }
        "copy_table" | "copy_tables" => call_control(control_tx, ctx, "ai.copy_table", args.clone()),
        "clear_range" | "clear" | "clear_all" | "delete_all" => call_control(control_tx, ctx, "ai.deep_clear", args.clone()),
        "delete_chart" => {
            if let Some(cid) = a.get("chart").or_else(|| a.get("id")).and_then(Value::as_u64) {
                let _ = exec_on(eff_sheet.as_deref(), "chart.delete", json!({"chart": cid}));
            } else if let Some(snap) = detect_sheet_tables(control_tx, ctx, eff_sheet.as_deref()) {
                for ch in &snap.existing_charts {
                    if let Some(id) = ch.get("id").and_then(Value::as_u64) {
                        let _ = exec_on(eff_sheet.as_deref(), "chart.delete", json!({"chart": id}));
                    }
                }
            }
            if !turn_ctx.full_tool_access {
                let _ = call_control(control_tx, ctx, "ai.cleanup_orphaned_charts", json!({"sheet": eff_sheet}));
            }
            Ok(json!({"deleted": true, "sheet": eff_sheet}))
        }
        "evaluate_formula" => {
            let f = a.get("formula").and_then(Value::as_str).ok_or("missing `formula`")?;
            let formula = if f.starts_with('=') { f.to_string() } else { format!("={f}") };
            let mut p = json!({"formula": formula});
            if let Some(c) = a.get("cell") {
                p["cell"] = c.clone();
            }
            exec_on(eff_sheet.as_deref(), "formulas.evaluate", p)
        }
        "format_range" => {
            let range = resolve_semantic_range(
                control_tx,
                ctx,
                a.get("range").and_then(Value::as_str),
                eff_sheet.as_deref(),
                a.get("table"),
                false,
            )
            .ok_or_else(|| {
                if let Some(ref s) = eff_sheet {
                    format!("missing `range` and target sheet `{s}` is empty")
                } else {
                    "missing `range` and active sheet is empty".to_string()
                }
            })?;
            let r = json!(range);
            let mut batch: Vec<Value> = Vec::new();
            let mut applied = Vec::new();
            if let Some(v) = a.get("bold").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.bold", "params": {"range": r, "on": v}}));
                applied.push("bold");
            }
            if let Some(v) = a.get("italic").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.italic", "params": {"range": r, "on": v}}));
                applied.push("italic");
            }
            if let Some(v) = a.get("underline").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.underline", "params": {"range": r, "on": v}}));
                applied.push("underline");
            }
            if let Some(v) = a.get("strikethrough").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.strikethrough", "params": {"range": r, "on": v}}));
                applied.push("strikethrough");
            }
            if let Some(v) = a.get("fontName").and_then(Value::as_str) {
                batch.push(json!({"command": "home.fontName", "params": {"range": r, "name": v}}));
                applied.push("fontName");
            }
            if let Some(v) = a.get("fontSize").and_then(Value::as_f64) {
                batch.push(json!({"command": "home.fontSize", "params": {"range": r, "size": v}}));
                applied.push("fontSize");
            }
            if let Some(v) = a.get("fontColor").and_then(Value::as_str) {
                batch.push(json!({"command": "home.fontColor", "params": {"range": r, "color": v}}));
                applied.push("fontColor");
            }
            if let Some(v) = a.get("fillColor").and_then(Value::as_str) {
                batch.push(json!({"command": "home.fillColor", "params": {"range": r, "color": v}}));
                applied.push("fillColor");
            }
            if let Some(v) = a.get("numberFormat").and_then(Value::as_str) {
                batch.push(json!({"command": "home.numberFormat", "params": {"range": r, "format": v}}));
                applied.push("numberFormat");
            }
            if let Some(v) = a.get("horizontalAlign").and_then(Value::as_str) {
                let id = match v {
                    "left" => "home.alignLeft",
                    "center" => "home.alignCenter",
                    "right" => "home.alignRight",
                    _ => "home.justify",
                };
                batch.push(json!({"command": id, "params": {"range": r}}));
                applied.push("horizontalAlign");
            }
            if let Some(v) = a.get("verticalAlign").and_then(Value::as_str) {
                let id = match v {
                    "top" => "home.alignTop",
                    "bottom" => "home.alignBottom",
                    _ => "home.alignMiddle",
                };
                batch.push(json!({"command": id, "params": {"range": r}}));
                applied.push("verticalAlign");
            }
            if let Some(v) = a.get("wrapText").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.wrapText", "params": {"range": r, "on": v}}));
                applied.push("wrapText");
            }
            if let Some(v) = a.get("shrinkToFit").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.shrinkToFit", "params": {"range": r, "on": v}}));
                applied.push("shrinkToFit");
            }
            if let Some(v) = a.get("indent").and_then(Value::as_u64) {
                batch.push(json!({"command": "home.formatCells", "params": {"range": r, "style": {"align": {"indent": v.min(15)}}}}));
                applied.push("indent");
            }
            if let Some(v) = a.get("orientation").filter(|v| !v.is_null()) {
                batch.push(json!({"command": "home.orientation", "params": {"range": r, "angle": v}}));
                applied.push("orientation");
            }
            if let Some(v) = a.get("cellStyle").and_then(Value::as_str) {
                batch.push(json!({"command": "home.cellStyle", "params": {"range": r, "name": v}}));
                applied.push("cellStyle");
            }
            if let Some(v) = a.get("lockCell").and_then(Value::as_bool) {
                batch.push(json!({"command": "home.lockCell", "params": {"range": r, "on": v}}));
                applied.push("lockCell");
            }
            if let Some(b_val) = a.get("borders") {
                if let Some(preset) = b_val.as_str() {
                    batch.push(json!({"command": "home.borders", "params": {"range": r, "preset": preset}}));
                    applied.push("borders");
                } else if let Some(b_obj) = b_val.as_object() {
                    let mut bp = b_obj.clone();
                    bp.insert("range".into(), r.clone());
                    batch.push(json!({"command": "home.borders", "params": bp}));
                    applied.push("borders");
                }
            }
            if !batch.is_empty() {
                call_control(
                    control_tx,
                    ctx,
                    "ai.batch_execute",
                    json!({"commands": batch, "sheet": eff_sheet, "label": "Format Range", "stop_on_error": true}),
                )?;
            }
            Ok(json!({"range": range, "sheet": eff_sheet, "applied": applied}))
        }
        "list_commands" => {
            let catalog = fetch_command_catalog(control_tx, ctx);
            if catalog.is_empty() {
                return call_control(control_tx, ctx, "engine.commands", args.clone());
            }
            let search = a.get("search").and_then(Value::as_str).unwrap_or("");
            let area = a.get("area").and_then(Value::as_str);
            let limit = a.get("limit").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(200).clamp(1, 500);
            let hits = crate::ai_tools::search_commands(&catalog, search, area, limit);
            let commands: Vec<Value> = hits.iter().map(|c| c.to_compact()).collect();
            Ok(json!({
                "count": commands.len(),
                "total": catalog.len(),
                "hint": "Run any id with execute_command {command, params}; describe_command shows its full params.",
                "commands": commands,
            }))
        }
        "describe_command" => {
            let raw = a.get("command").or_else(|| a.get("id")).and_then(Value::as_str).unwrap_or("");
            let (resolved, catalog) = resolve_requested_command(control_tx, ctx, raw)?;
            match catalog.iter().find(|c| c.id == resolved) {
                Some(info) => Ok(info.to_full()),
                None => Err(format!("command `{resolved}` is not in the live catalog")),
            }
        }
        "execute_command" => {
            let raw = a.get("command").or_else(|| a.get("id")).or_else(|| a.get("command_id")).and_then(Value::as_str).unwrap_or("");
            let (resolved, _catalog) = resolve_requested_command(control_tx, ctx, raw)?;
            let params = crate::ai_tools::merge_command_params(a);
            let cmd_sheet = if matches!(
                resolved.as_str(),
                "edit.undo"
                    | "edit.redo"
                    | "sheet.activate"
                    | "sheet.rename"
                    | "sheet.delete"
                    | "sheet.move"
                    | "sheet.copy"
                    | "home.insertSheet"
            ) {
                None
            } else {
                eff_sheet.clone().or_else(|| {
                    params
                        .as_object()
                        .and_then(|pm| extract_explicit_target_sheet(name, pm))
                })
            };
            if (resolved == "insert.chart" || resolved == "insert.recommendedCharts") && !turn_ctx.full_tool_access {
                return smart_insert_chart(control_tx, ctx, &params, turn_ctx);
            }
            if !turn_ctx.full_tool_access
                && matches!(resolved.as_str(), "edit.clear" | "edit.clearAll" | "edit.clearContents" | "edit.clearFormats" | "home.clear")
            {
                let r_str = params.get("range").and_then(Value::as_str).unwrap_or("");
                return call_control(control_tx, ctx, "ai.deep_clear", json!({"range": r_str, "sheet": cmd_sheet, "all": r_str.is_empty()}));
            }
            let written_r = if matches!(resolved.as_str(), "range.setValues" | "cell.set") { written_range_from_params(&params) } else { None };
            let is_paste = matches!(resolved.as_str(), "edit.paste" | "home.paste" | "home.insertCopiedCells");
            let res = exec_on(cmd_sheet.as_deref(), &resolved, params).map_err(|e| format!("command `{resolved}` failed: {e}"))?;
            if let Some(r_str) = written_r {
                let _ = call_control(control_tx, ctx, "ai.reconcile_table_styles", json!({"range": r_str, "sheet": cmd_sheet}));
            } else if is_paste {
                let _ = call_control(control_tx, ctx, "ai.reconcile_table_styles", json!({"sheet": cmd_sheet}));
            }
            if !turn_ctx.full_tool_access {
                let _ = call_control(control_tx, ctx, "ai.cleanup_orphaned_charts", json!({"sheet": cmd_sheet}));
            }
            Ok(json!({"command": resolved, "sheet": cmd_sheet, "result": res}))
        }
        "execute_commands" => {
            let Some(items) = a.get("commands").and_then(Value::as_array) else {
                return Err("missing `commands`: pass an array of {command, params} entries".into());
            };
            if items.len() > 200 {
                return Err("too many commands in one batch (max 200); split the work into smaller batches".into());
            }
            let catalog = fetch_command_catalog(control_tx, ctx);
            let stop_on_error = a.get("stopOnError").and_then(Value::as_bool).unwrap_or(false);
            let mut prepared: Vec<Value> = Vec::with_capacity(items.len());
            let mut pre_errors: Vec<(usize, Value)> = Vec::new();
            for (index, item) in items.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    pre_errors.push((index, json!({"index": index, "ok": false, "error": "entry is not an object"})));
                    if stop_on_error {
                        break;
                    }
                    continue;
                };
                let raw = obj.get("command").or_else(|| obj.get("id")).and_then(Value::as_str).unwrap_or("");
                let resolved = if catalog.is_empty() {
                    raw.trim().to_string()
                } else {
                    match crate::ai_tools::resolve_command_id(&catalog, raw) {
                        Ok(id) => id,
                        Err(e) => {
                            pre_errors.push((index, json!({"index": index, "command": raw, "ok": false, "error": e})));
                            if stop_on_error {
                                break;
                            }
                            continue;
                        }
                    }
                };
                let params = crate::ai_tools::merge_command_params(obj);
                prepared.push(json!({"command": resolved, "params": params}));
            }
            let mut results: Vec<Value> = pre_errors.into_iter().map(|(_, v)| v).collect();
            if !prepared.is_empty() {
                let batch_out = call_control(
                    control_tx,
                    ctx,
                    "ai.batch_execute",
                    json!({"commands": prepared, "sheet": eff_sheet, "stop_on_error": stop_on_error, "reconcile_writes": true, "label": "AI Batch"}),
                )?;
                if let Some(arr) = batch_out.get("results").and_then(Value::as_array) {
                    results.extend(arr.iter().cloned());
                }
            }
            let failed = results.iter().filter(|r| r.get("ok").and_then(Value::as_bool) != Some(true)).count();
            Ok(json!({"ran": results.len(), "failed": failed, "sheet": eff_sheet, "results": results}))
        }
        "list_functions" => {
            let mut p = json!({});
            if let Some(v) = a.get("search") {
                p["search"] = v.clone();
            }
            if let Some(v) = a.get("category") {
                p["category"] = v.clone();
            }
            exec("formulas.functions", p)
        }
        "select" => {
            if let Some(sheet) = a.get("sheet").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                return exec("sheet.activate", json!({"sheet": sheet}));
            }
            let mut p = json!({});
            if let Some(range) = a.get("range").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                p["range"] = json!(range);
            } else if let Some(cell) = a.get("cell").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                p["cell"] = json!(cell);
            }
            exec("selection.set", p)
        }
        "sort_range" => {
            let mut p = json!({});
            let resolved_range = resolve_semantic_range(
                control_tx,
                ctx,
                a.get("range").and_then(Value::as_str),
                eff_sheet.as_deref(),
                a.get("table"),
                true,
            );
            if let Some(ref r_str) = resolved_range {
                p["range"] = json!(r_str);
            }
            if let Some(keys) = a.get("keys").and_then(Value::as_array) {
                let mapped_keys: Vec<Value> = keys
                    .iter()
                    .map(|k| {
                        if let Some(obj) = k.as_object() {
                            let mut copy = obj.clone();
                            if let Some(col_str) = obj.get("column").and_then(Value::as_str) {
                                copy.insert("column".into(), json!(resolve_column_identifier(control_tx, ctx, col_str, eff_sheet.as_deref())));
                            }
                            Value::Object(copy)
                        } else if let Some(s) = k.as_str() {
                            json!(resolve_column_identifier(control_tx, ctx, s, eff_sheet.as_deref()))
                        } else {
                            k.clone()
                        }
                    })
                    .collect();
                p["keys"] = Value::Array(mapped_keys);
                p["header"] = json!(a.get("header").and_then(Value::as_bool).unwrap_or(true));
                let mut res = exec_on(eff_sheet.as_deref(), "data.sort", p)?;
                if let Some(obj) = res.as_object_mut() {
                    if let Some(ref sh) = eff_sheet {
                        obj.entry("sheet").or_insert_with(|| json!(sh));
                    }
                    if let Some(ref r_str) = resolved_range {
                        obj.entry("range").or_insert_with(|| json!(r_str));
                    }
                }
                return Ok(res);
            }
            if let Some(col_str) = a.get("column").and_then(Value::as_str) {
                p["column"] = json!(resolve_column_identifier(control_tx, ctx, col_str, eff_sheet.as_deref()));
            } else if let Some(column) = a.get("column") {
                p["column"] = column.clone();
            }
            let descending = sort_order_is_descending(a);
            let command = if descending { "data.sortDescending" } else { "data.sortAscending" };
            let mut res = exec_on(eff_sheet.as_deref(), command, p)?;
            if let Some(obj) = res.as_object_mut() {
                if let Some(ref sh) = eff_sheet {
                    obj.entry("sheet").or_insert_with(|| json!(sh));
                }
                if let Some(ref r_str) = resolved_range {
                    obj.entry("range").or_insert_with(|| json!(r_str));
                }
            }
            Ok(res)
        }
        "filter_range" | "filter" => {
            let wants_clear = a.get("clear").and_then(Value::as_bool) == Some(true);
            if wants_clear && a.get("column").is_none() {
                let mut res = exec_on(eff_sheet.as_deref(), "data.clearFilter", json!({}))?;
                if let Some(ref sh) = eff_sheet
                    && let Some(obj) = res.as_object_mut()
                {
                    obj.entry("sheet").or_insert_with(|| json!(sh));
                }
                return Ok(res);
            }
            let mut p = json!({});
            let mut resolved_range = resolve_semantic_range(
                control_tx,
                ctx,
                a.get("range").and_then(Value::as_str),
                eff_sheet.as_deref(),
                a.get("table"),
                true,
            );
            if let Some(ref r_str) = resolved_range
                && let Ok(ensured) = call_control(control_tx, ctx, "ai.ensure_filter", json!({"range": r_str, "sheet": eff_sheet}))
                && let Some(eff_r) = ensured.get("range").and_then(Value::as_str)
            {
                resolved_range = Some(eff_r.to_string());
            }
            if let Some(ref r_str) = resolved_range {
                p["range"] = json!(r_str);
            }
            if let Some(col_str) = a.get("column").and_then(Value::as_str) {
                p["column"] = json!(resolve_column_identifier(control_tx, ctx, col_str, eff_sheet.as_deref()));
            } else if let Some(col_v) = a.get("column") {
                p["column"] = col_v.clone();
            }
            if let Some(vals) = extract_filter_values(a) {
                p["values"] = vals;
            }
            for key in ["custom", "top", "blanks", "clear"] {
                if let Some(val) = a.get(key) {
                    p[key] = val.clone();
                }
            }
            let mut res = exec_on(eff_sheet.as_deref(), "data.filterBy", p)?;
            if let Some(obj) = res.as_object_mut() {
                if let Some(ref sh) = eff_sheet {
                    obj.entry("sheet").or_insert_with(|| json!(sh));
                }
                if let Some(ref r_str) = resolved_range {
                    obj.entry("range").or_insert_with(|| json!(r_str));
                }
            }
            Ok(res)
        }
        "undo" => {
            let steps = a.get("steps").cloned().unwrap_or(json!(1));
            exec("edit.undo", json!({"steps": steps}))
        }
        "redo" => {
            let steps = a.get("steps").cloned().unwrap_or(json!(1));
            exec("edit.redo", json!({"steps": steps}))
        }
        "create_report" => create_report_tool(control_tx, ctx, a),
        "layout_sheet" => layout_sheet_tool(control_tx, ctx, a),
        "manage_table" => {
            let act = a.get("action").and_then(Value::as_str).unwrap_or("");
            if matches!(act, "style" | "format_as_table") {
                let mut p = args.clone();
                if let Some(obj) = p.as_object_mut() {
                    obj.insert("restyle".into(), json!(true));
                }
                return call_control(control_tx, ctx, "ai.style_table", p);
            }
            let (cmd_id, params) = gridcraft_engine::resolve_domain_action(name, a)?;
            let res = match exec_on(eff_sheet.as_deref(), cmd_id, params.clone()) {
                Ok(v) => v,
                Err(e) if act != "convert_to_range" && e.to_ascii_lowercase().contains("not in a table") => {
                    let promote_res = call_control(
                        control_tx,
                        ctx,
                        "ai.style_table",
                        json!({"sheet": eff_sheet, "table": a.get("table"), "range": a.get("range"), "restyle": false}),
                    );
                    if promote_res.is_ok() {
                        exec_on(eff_sheet.as_deref(), cmd_id, params).map_err(|e2| format!("{name} ({cmd_id}) failed: {e2}"))?
                    } else {
                        return Err(format!("{name} ({cmd_id}) failed: {e}"));
                    }
                }
                Err(e) => return Err(format!("{name} ({cmd_id}) failed: {e}")),
            };
            Ok(json!({"command": cmd_id, "sheet": eff_sheet, "result": res}))
        }
        "manage_sheets"
        | "manage_rows_columns"
        | "edit_range"
        | "find_replace"
        | "manage_chart"
        | "manage_pivot"
        | "manage_slicer"
        | "conditional_format"
        | "insert_sparkline"
        | "data_tools"
        | "manage_formulas"
        | "analyze_data"
        | "manage_review"
        | "insert_object"
        | "configure_view"
        | "page_layout"
        | "run_automation" => {
            let (cmd_id, params) = gridcraft_engine::resolve_domain_action(name, a)?;
            let res = exec_on(eff_sheet.as_deref(), cmd_id, params).map_err(|e| format!("{name} ({cmd_id}) failed: {e}"))?;
            if matches!(cmd_id, "edit.paste" | "edit.pasteSpecial" | "home.insertCopiedCells" | "range.fill") {
                let _ = call_control(control_tx, ctx, "ai.reconcile_table_styles", json!({"sheet": eff_sheet}));
            }
            Ok(json!({"command": cmd_id, "sheet": eff_sheet, "result": res}))
        }
        "ui_control" => {
            if !turn_ctx.allow_ui_tools {
                return Err(
                    "`ui_control` is disabled in the AI Agent panel (turn on \"Tool UI/dialog\"). Use commands via execute_command instead.".into()
                );
            }
            let method = a.get("method").and_then(Value::as_str).ok_or("missing `method`")?;
            if !crate::ai_tools::ui_method_allowed(method) {
                return Err(format!(
                    "ui method `{method}` is not allowed from the agent. Allowed: {}. Prefer a GridCraft command via execute_command.",
                    crate::ai_tools::UI_METHODS.join(", ")
                ));
            }
            let params = a.get("params").cloned().filter(Value::is_object).unwrap_or_else(|| json!({}));
            call_control(control_tx, ctx, method, params)
        }
        other => Err(format!(
            "unknown tool `{other}`. GridCraft features are commands: find one with list_commands (e.g. {{\"search\":\"sort\"}}) and run it with execute_command."
        )),
    }
}

// ============================================================================
// Layout engine: neutral, geometry-only final pass for `create_report` and `layout_sheet`.
// No fills, font colours, table styles or themes are applied here; only structure, widths,
// row heights, alignment, indent, number formats and functional horizontal borders.
// ============================================================================

/// Batched layout command executor: buffers engine commands and dispatches them in a single UI
/// frame (`ai.batch_execute`) inside one Undo group instead of 50+ per-command frame round-trips.
#[cfg(not(target_arch = "wasm32"))]
struct LayoutExec<'a> {
    control_tx: &'a Option<Sender<ControlRequest>>,
    ctx: &'a egui::Context,
    target_sheet: Option<String>,
    pending: Vec<Value>,
    errors: Vec<String>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> LayoutExec<'a> {
    fn new(control_tx: &'a Option<Sender<ControlRequest>>, ctx: &'a egui::Context, target_sheet: Option<String>) -> Self {
        Self { control_tx, ctx, target_sheet, pending: Vec::new(), errors: Vec::new() }
    }

    fn run(&mut self, command: &str, params: Value) {
        self.pending.push(json!({"command": command, "params": params}));
    }

    fn flush(&mut self, label: &str) {
        if self.pending.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.pending);
        match call_control(
            self.control_tx,
            self.ctx,
            "ai.batch_execute",
            json!({"commands": batch, "sheet": self.target_sheet, "label": label}),
        ) {
            Ok(reply) => {
                if let Some(arr) = reply.get("results").and_then(Value::as_array) {
                    for r in arr {
                        if r.get("ok").and_then(Value::as_bool) != Some(true) {
                            let cmd = r.get("command").and_then(Value::as_str).unwrap_or("cmd");
                            let err = r.get("error").and_then(Value::as_str).unwrap_or("failed");
                            self.errors.push(format!("{cmd}: {err}"));
                        }
                    }
                }
            }
            Err(error) => self.errors.push(error),
        }
    }

    fn read(&mut self, range: &str) -> Vec<Vec<Value>> {
        self.flush("AI Layout");
        match call_control(self.control_tx, self.ctx, "sheet.read", json!({"range": range, "sheet": self.target_sheet})) {
            Ok(reply) => reply
                .get("values")
                .and_then(Value::as_array)
                .map(|rows| rows.iter().map(|row| row.as_array().cloned().unwrap_or_default()).collect())
                .unwrap_or_default(),
            Err(error) => {
                self.errors.push(format!("sheet.read {range}: {error}"));
                Vec::new()
            }
        }
    }

    /// Insert blank rows so the following pass keeps every value/formula where it is semantically.
    fn insert_rows(&mut self, at_row: u32, count: u32) {
        self.run("home.insertRows", json!({"rows": format!("{at_row}:{at_row}"), "count": count}));
    }

    fn merge_across(&mut self, row: u32, first_col: &str, last_col: &str) {
        self.run("home.mergeCells", json!({"range": format!("{first_col}{row}:{last_col}{row}")}));
    }

    fn row_height(&mut self, row: u32, points: f32) {
        self.run("home.rowHeight", json!({"rows": format!("{row}:{row}"), "points": points}));
    }

    fn border(&mut self, range: &str, preset: &str, style: &str) {
        self.run("home.borders", json!({"range": range, "preset": preset, "style": style}));
    }

    fn border_subtle(&mut self, range: &str, preset: &str, color: &str) {
        self.run("home.borders", json!({"range": range, "preset": preset, "style": "thin", "color": color}));
    }

    fn indent(&mut self, range: &str, indent: u8) {
        self.run("home.formatCells", json!({"range": range, "style": {"align": {"indent": indent}}}));
    }

    fn align(&mut self, range: &str, align: &str) {
        let command = match align {
            "Right" => "home.alignRight",
            "Center" => "home.alignCenter",
            _ => "home.alignLeft",
        };
        self.run(command, json!({"range": range}));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct LayoutDataRow {
    /// Final 1-based sheet row.
    sheet_row: u32,
    role: crate::ai_tools::ReportRowRole,
    /// True when a section heading appeared above: line items are indented only inside a section.
    in_section: bool,
    values: Vec<Value>,
}

#[cfg(not(target_arch = "wasm32"))]
fn layout_number_columns(kinds: &[crate::ai_tools::ReportColumnKind]) -> Vec<usize> {
    kinds
        .iter()
        .enumerate()
        .filter(|(_, kind)| {
            matches!(
                kind,
                crate::ai_tools::ReportColumnKind::Money | crate::ai_tools::ReportColumnKind::Quantity | crate::ai_tools::ReportColumnKind::Percent
            )
        })
        .map(|(index, _)| index)
        .collect()
}

/// Apply clean, modern table layout: crisp thin subtle borders (no heavy thick/double black bars),
/// header styling, row hierarchy, alignment, indent, number formats, widths, row heights, optional
/// freeze panes (OFF by default unless `freeze_header` is true) and print fit.
#[cfg(not(target_arch = "wasm32"))]
fn apply_table_layout(
    exec: &mut LayoutExec,
    headers: &[String],
    data_rows: &[LayoutDataRow],
    start_col: u32,
    header_row: u32,
    ncols: usize,
    freeze_header: bool,
) -> Vec<crate::ai_tools::ReportColumnKind> {
    let first_col = crate::ai_tools::column_letters(start_col);
    let last_col = crate::ai_tools::column_letters(start_col + ncols as u32 - 1);
    let last_row = data_rows.iter().map(|row| row.sheet_row).max().unwrap_or(header_row);
    let data_start = header_row + 1;

    // Column kinds use the computed values (formulas already evaluated) and the header text.
    let kinds: Vec<crate::ai_tools::ReportColumnKind> = (0..ncols)
        .map(|col| {
            let values: Vec<Value> = data_rows.iter().filter_map(|row| row.values.get(col).cloned()).collect();
            crate::ai_tools::classify_report_column(headers.get(col).map(String::as_str).unwrap_or(""), &values)
        })
        .collect();

    // The whole block is vertically centred; horizontal alignment follows the column kind so the
    // header and every cell below it form one straight vertical line.
    exec.run("home.alignMiddle", json!({"range": format!("{first_col}{header_row}:{last_col}{last_row}")}));
    exec.border(&format!("{first_col}{header_row}:{last_col}{last_row}"), "none", "thin");
    exec.run("home.bold", json!({"range": format!("{first_col}{data_start}:{last_col}{last_row}"), "on": false}));
    exec.run("home.wrapText", json!({"range": format!("{first_col}{header_row}:{last_col}{header_row}"), "on": false}));

    // Header row: bold, crisp thin subtle bottom border (no heavy medium/black bars), height 25pt.
    let header_range = format!("{first_col}{header_row}:{last_col}{header_row}");
    exec.run("home.bold", json!({"range": header_range, "on": true}));
    exec.run("home.italic", json!({"range": header_range, "on": false}));
    exec.row_height(header_row, 25.0);
    exec.border_subtle(&header_range, "bottom", "#94A3B8");
    for (col, kind) in kinds.iter().enumerate() {
        let letters = crate::ai_tools::column_letters(start_col + col as u32);
        exec.align(&format!("{letters}{header_row}"), kind.header_align());
        exec.align(&format!("{letters}{data_start}:{letters}{last_row}"), kind.data_align());
    }

    // Row hierarchy: section headings bold left, line items regular (indented inside a section),
    // subtotals & grand totals bold with clean thin subtle horizontal dividers (never harsh thick/double bars).
    for row in data_rows {
        let full = format!("{first_col}{}:{last_col}{}", row.sheet_row, row.sheet_row);
        let label = format!("{first_col}{}:{first_col}{}", row.sheet_row, row.sheet_row);
        match row.role {
            crate::ai_tools::ReportRowRole::Section => {
                exec.indent(&label, 0);
                exec.run("home.bold", json!({"range": label, "on": true}));
                exec.row_height(row.sheet_row, 22.0);
            }
            crate::ai_tools::ReportRowRole::LineItem => {
                exec.indent(&label, if row.in_section { 1 } else { 0 });
                exec.row_height(row.sheet_row, 19.0);
            }
            crate::ai_tools::ReportRowRole::Subtotal => {
                exec.indent(&label, 0);
                exec.run("home.bold", json!({"range": full, "on": true}));
                exec.row_height(row.sheet_row, 22.0);
                exec.border_subtle(&full, "top", "#CBD5E1");
            }
            crate::ai_tools::ReportRowRole::GrandTotal => {
                exec.indent(&label, 0);
                exec.run("home.bold", json!({"range": full, "on": true}));
                exec.row_height(row.sheet_row, 24.0);
                exec.border_subtle(&full, "top", "#94A3B8");
                exec.border_subtle(&full, "bottom", "#94A3B8");
            }
        }
    }

    // Number formats on the numeric columns (no `.00` for whole money/quantities, one decimal for
    // percentages), then widths from the FORMATTED display length with a safe +6 padding gap.
    for col in layout_number_columns(&kinds) {
        let letters = crate::ai_tools::column_letters(start_col + col as u32);
        let values: Vec<Value> = data_rows.iter().filter_map(|row| row.values.get(col).cloned()).collect();
        let format = kinds[col].number_format(crate::ai_tools::report_money_has_cents(&values));
        exec.run("home.numberFormat", json!({"range": format!("{letters}{data_start}:{letters}{last_row}"), "format": format}));
    }
    for (col, kind) in kinds.iter().enumerate() {
        let values: Vec<Value> = data_rows.iter().filter_map(|row| row.values.get(col).cloned()).collect();
        let width = crate::ai_tools::report_column_width(headers.get(col).map(String::as_str).unwrap_or(""), &values, *kind);
        let letters = crate::ai_tools::column_letters(start_col + col as u32);
        exec.run("home.columnWidth", json!({"cols": letters, "chars": width}));
    }

    // Only freeze panes (sticky header) when explicitly requested by the user/tool.
    if freeze_header {
        exec.run("view.freezePanes", json!({"cell": format!("A{}", header_row + 1)}));
    }
    exec.run("pageLayout.printArea", json!({"range": format!("{first_col}1:{last_col}{last_row}")}));
    exec.run(
        "pageLayout.pageSetup",
        json!({
            "orientation": if ncols > 6 { "landscape" } else { "portrait" },
            "fitToPage": true,
            "fitWidth": 1,
            "fitHeight": 0
        }),
    );

    kinds
}

/// Style the merged title/subtitle block above the table. No border, no fill, left aligned (never
/// right), bold 15pt title and italic 11pt subtitle; exactly one 10pt blank spacer sits before the
/// header row (created by the caller through row insertion).
#[cfg(not(target_arch = "wasm32"))]
fn apply_title_block(
    exec: &mut LayoutExec,
    title_row: Option<u32>,
    subtitle_row: Option<u32>,
    spacer_row: Option<u32>,
    first_col: &str,
    last_col: &str,
) {
    if let Some(row) = title_row {
        exec.merge_across(row, first_col, last_col);
        exec.align(&format!("{first_col}{row}"), "Left");
        exec.run("home.alignMiddle", json!({"range": format!("{first_col}{row}")}));
        exec.run("home.bold", json!({"range": format!("{first_col}{row}"), "on": true}));
        exec.run("home.italic", json!({"range": format!("{first_col}{row}"), "on": false}));
        exec.run("home.fontSize", json!({"range": format!("{first_col}{row}"), "size": 15}));
        exec.run("home.borders", json!({"range": format!("{first_col}{row}:{last_col}{row}"), "preset": "none"}));
        exec.row_height(row, 27.0);
    }
    if let Some(row) = subtitle_row {
        exec.merge_across(row, first_col, last_col);
        exec.align(&format!("{first_col}{row}"), "Left");
        exec.run("home.alignMiddle", json!({"range": format!("{first_col}{row}")}));
        exec.run("home.bold", json!({"range": format!("{first_col}{row}"), "on": false}));
        exec.run("home.italic", json!({"range": format!("{first_col}{row}"), "on": true}));
        exec.run("home.fontSize", json!({"range": format!("{first_col}{row}"), "size": 11}));
        exec.run("home.borders", json!({"range": format!("{first_col}{row}:{last_col}{row}"), "preset": "none"}));
        exec.row_height(row, 19.0);
    }
    if let Some(row) = spacer_row {
        exec.run("home.borders", json!({"range": format!("{first_col}{row}:{last_col}{row}"), "preset": "none"}));
        exec.row_height(row, 10.0);
    }
}

/// Build a clean report from scratch through the neutral layout engine.
#[cfg(not(target_arch = "wasm32"))]
fn create_report_tool(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context, a: &Map<String, Value>) -> Result<Value, String> {
    let headers: Vec<String> = a
        .get("headers")
        .and_then(Value::as_array)
        .ok_or("missing `headers`")?
        .iter()
        .map(|value| value.as_str().unwrap_or_default().to_string())
        .collect();
    if headers.is_empty() {
        return Err("`headers` is empty".into());
    }
    let rows_in: Vec<Vec<Value>> =
        a.get("rows").and_then(Value::as_array).ok_or("missing `rows`")?.iter().map(|row| row.as_array().cloned().unwrap_or_default()).collect();
    if rows_in.is_empty() {
        return Err("`rows` is empty".into());
    }
    let ncols = headers.len().max(rows_in.iter().map(Vec::len).max().unwrap_or(0)).max(2);
    let title = a.get("title").and_then(Value::as_str).unwrap_or("");
    let subtitle = a.get("subtitle").and_then(Value::as_str).unwrap_or("");
    let freeze = a.get("freeze_header").and_then(Value::as_bool).unwrap_or(false);
    let print = a.get("print_setup").and_then(Value::as_bool).unwrap_or(true);
    let sheet_opt = a.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(|s| s.trim_matches('\'').to_string());
    let last_col = crate::ai_tools::column_letters(ncols as u32 - 1);

    let mut exec = LayoutExec::new(control_tx, ctx, sheet_opt.clone());
    let has_title = !title.is_empty();
    let has_subtitle = !subtitle.is_empty();
    let top_rows = if has_title || has_subtitle { 1 + has_title as u32 + has_subtitle as u32 } else { 0 };
    let padded_header: Vec<Value> = (0..ncols).map(|col| headers.get(col).map(|h| Value::String(h.clone())).unwrap_or(Value::Null)).collect();
    let raw_padded_rows: Vec<Vec<Value>> =
        rows_in.iter().map(|data| (0..ncols).map(|col| data.get(col).cloned().unwrap_or(Value::Null)).collect()).collect();
    let padded_rows = crate::ai_tools::normalize_report_rows_formulas(&raw_padded_rows, top_rows);

    // 1) Values first: header + data rows are written contiguously from A1. Formulas are computed
    //    before the final layout pass so widths use the real display values.
    exec.run("range.setValues", json!({"range": "A1", "values": [padded_header]}));
    exec.run("range.setValues", json!({"range": "A2", "values": padded_rows}));

    // 2) Section spacer rows between a closed section (total row) and the next section heading.
    let labels: Vec<Option<String>> = padded_rows.iter().map(|row| row.first().and_then(Value::as_str).map(str::to_string)).collect();
    let sections = crate::ai_tools::report_section_flags(&padded_rows);
    let roles = crate::ai_tools::report_row_roles(&labels, &sections);
    let spacers = crate::ai_tools::report_spacer_after(&roles, &sections);
    for index in (0..spacers.len()).rev() {
        if spacers[index] {
            exec.insert_rows(2 + index as u32 + 1, 1);
        }
    }

    // 3) Title block above the table: title row, subtitle row and exactly one blank 10pt spacer
    //    before the header row. Inserting rows here keeps every formula reference correct.
    if top_rows > 0 {
        exec.insert_rows(1, top_rows);
    }
    let header_row = 1 + top_rows;
    let data_start = header_row + 1;
    let title_row = has_title.then_some(1);
    let subtitle_row = has_subtitle.then_some(1 + has_title as u32);
    let spacer_row = (has_title || has_subtitle).then_some(1 + has_title as u32 + has_subtitle as u32);
    if has_title || has_subtitle {
        exec.run("range.setValues", json!({"range": "A1", "values": [[if has_title { title } else { subtitle }]]}));
        if has_title && has_subtitle {
            exec.run("range.setValues", json!({"range": "A2", "values": [[subtitle]]}));
        }
    }
    apply_title_block(&mut exec, title_row, subtitle_row, spacer_row, "A", &last_col);

    // 4) Final positions (row mapping) and the computed values read back after all insertions.
    let mut final_rows = Vec::with_capacity(padded_rows.len());
    let mut inserted_before = 0u32;
    let mut last_row = data_start.saturating_sub(1);
    for (index, _) in padded_rows.iter().enumerate() {
        let sheet_row = data_start + index as u32 + inserted_before;
        final_rows.push(sheet_row);
        last_row = sheet_row;
        if spacers.get(index).copied().unwrap_or(false) {
            inserted_before += 1;
            exec.row_height(sheet_row + 1, 10.0);
        }
    }
    let read_values = exec.read(&format!("A{header_row}:{last_col}{last_row}"));
    let data_rows: Vec<LayoutDataRow> = padded_rows
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let offset = (final_rows[index] - header_row) as usize;
            LayoutDataRow {
                sheet_row: final_rows[index],
                role: roles.get(index).copied().unwrap_or(crate::ai_tools::ReportRowRole::LineItem),
                in_section: sections.iter().take(index).any(|flag| *flag),
                values: read_values.get(offset).cloned().unwrap_or_default(),
            }
        })
        .collect();

    let kinds = apply_table_layout(&mut exec, &headers, &data_rows, 0, header_row, ncols, freeze);
    if !print {
        exec.run("pageLayout.printArea", json!({"clear": true}));
    }

    // Optional neutral chart (default GridCraft palette; no report colours are forced).
    let mut chart_value = Value::Null;
    if let Some(chart) = a.get("chart").and_then(Value::as_object) {
        let chart_type = chart.get("type").and_then(Value::as_str).unwrap_or("column");
        let chart_title = chart.get("title").and_then(Value::as_str).unwrap_or(if title.is_empty() { "Chart" } else { title });
        let anchor = chart
            .get("at")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}{}", crate::ai_tools::column_letters(ncols as u32 + 1), header_row));
        let mut ranges = vec![format!("A{data_start}:A{last_row}")];
        for col in layout_number_columns(&kinds).into_iter().take(3) {
            let letters = crate::ai_tools::column_letters(col as u32);
            ranges.push(format!("{letters}{data_start}:{letters}{last_row}"));
        }
        chart_value = json!({"range": ranges.join(","), "type": chart_type, "title": chart_title, "at": anchor});
        exec.run(
            "insert.chart",
            json!({"range": ranges.join(","), "type": chart_type, "title": chart_title, "at": anchor, "width": 520, "height": 320}),
        );
    }
    if sheet_opt.is_none() {
        exec.run("selection.set", json!({"cell": format!("A{header_row}")}));
    }
    exec.flush("Create Report");

    Ok(json!({
        "ok": exec.errors.is_empty(),
        "sheet": sheet_opt,
        "headerRow": header_row,
        "dataStartRow": data_start,
        "lastRow": last_row,
        "columns": ncols,
        "columnKinds": kinds.iter().map(|kind| format!("{kind:?}")).collect::<Vec<_>>(),
        "titleRows": title_row.into_iter().chain(subtitle_row).collect::<Vec<_>>(),
        "spacerRows": (0..spacers.len()).filter(|index| spacers[*index]).map(|index| final_rows[index] + 1).collect::<Vec<_>>(),
        "totalRows": data_rows.iter().filter(|row| matches!(row.role, crate::ai_tools::ReportRowRole::Subtotal | crate::ai_tools::ReportRowRole::GrandTotal)).map(|row| row.sheet_row).collect::<Vec<_>>(),
        "chart": chart_value,
        "errors": exec.errors
    }))
}

/// Repair an existing range (or each detected 2D table on the sheet when `range` is omitted)
/// with the clean layout pass without changing values/formulas: clean thin subtle borders,
/// readable widths, row heights, alignment, number formats, and optional freeze panes (OFF by default).
#[cfg(not(target_arch = "wasm32"))]
fn layout_sheet_tool(control_tx: &Option<Sender<ControlRequest>>, ctx: &egui::Context, a: &Map<String, Value>) -> Result<Value, String> {
    let freeze = a.get("freeze_header").and_then(Value::as_bool).unwrap_or(false);
    let explicit_range = a.get("range").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let range_sheet_prefix = explicit_range.and_then(|r| split_sheet(r).0);
    let sheet_opt = a
        .get("sheet")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_matches('\'').to_string())
        .or(range_sheet_prefix);

    // If `range` is omitted and `table` is specified, resolve only that table's range on `sheet_opt`.
    if explicit_range.is_none()
        && let Some(tbl_v) = a.get("table").filter(|v| !v.is_null())
        && let Some(r_str) = resolve_semantic_range(control_tx, ctx, None, sheet_opt.as_deref(), Some(tbl_v), false)
    {
        let mut sub = a.clone();
        sub.insert("range".into(), json!(r_str));
        if let Some(ref s) = sheet_opt {
            sub.insert("sheet".into(), json!(s));
        }
        return layout_single_range(control_tx, ctx, &sub, sheet_opt, freeze);
    }

    // When `range` is omitted and the target sheet has multiple side-by-side / separate tables,
    // format each detected table in its own exact column range so blank separator columns stay spotless.
    if explicit_range.is_none()
        && let Ok(wb_tables) = call_control(control_tx, ctx, "ai.workbook_tables", json!({}))
        && let Some(target_tbls) = wb_tables
            .get("sheets")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().find(|s| match sheet_opt.as_deref() {
                    Some(req) => s.get("name").and_then(Value::as_str).is_some_and(|n| n.eq_ignore_ascii_case(req)),
                    None => s.get("active").and_then(Value::as_bool) == Some(true),
                })
            })
            .and_then(|s| s.get("tables"))
            .and_then(Value::as_array)
        && target_tbls.len() >= 2
    {
        let mut results = Vec::new();
        for t in target_tbls {
            if let Some(r_str) = t.get("range").and_then(Value::as_str) {
                let mut sub = a.clone();
                sub.insert("range".into(), json!(r_str));
                sub.insert("freeze_header".into(), json!(freeze));
                results.push(layout_single_range(control_tx, ctx, &sub, sheet_opt.clone(), freeze)?);
            }
        }
        return Ok(json!({"ok": true, "sheet": sheet_opt, "tablesFormatted": results.len(), "results": results}));
    }

    layout_single_range(control_tx, ctx, a, sheet_opt, freeze)
}

#[cfg(not(target_arch = "wasm32"))]
fn layout_single_range(
    control_tx: &Option<Sender<ControlRequest>>,
    ctx: &egui::Context,
    a: &Map<String, Value>,
    target_sheet: Option<String>,
    freeze: bool,
) -> Result<Value, String> {
    let mut exec = LayoutExec::new(control_tx, ctx, target_sheet.clone());
    let mut read_params = match a.get("range") {
        Some(range) => json!({"range": split_sheet(range.as_str().unwrap_or("")).1}),
        None => json!({}),
    };
    if let Some(ref s) = target_sheet
        && let Some(obj) = read_params.as_object_mut()
    {
        obj.insert("sheet".into(), json!(s));
    }
    let first = call_control(control_tx, ctx, "sheet.read", read_params)?;
    let range_text = first.get("range").and_then(Value::as_str).unwrap_or("A1").to_string();
    let parsed = RangeRef::parse(split_sheet(&range_text).1).ok_or_else(|| format!("cannot parse range `{range_text}`"))?;
    let start_col = parsed.start.col;
    let first_col = crate::ai_tools::column_letters(start_col);
    let start_row = parsed.start.row + 1;
    let mut end_row = parsed.end.row + 1;
    let mut values: Vec<Vec<Value>> = first
        .get("values")
        .and_then(Value::as_array)
        .map(|rows| rows.iter().map(|row| row.as_array().cloned().unwrap_or_default()).collect())
        .unwrap_or_default();
    if values.is_empty() || values.iter().all(|row| row.iter().all(|c| c.is_null() || c.as_str().is_some_and(|s| s.trim().is_empty()))) {
        return Err(format!("the range `{range_text}` is empty; write data first or pass an existing table range"));
    }
    let ncols = values.iter().map(Vec::len).max().unwrap_or(1).max((parsed.end.col - parsed.start.col + 1) as usize).max(1);
    let last_col = crate::ai_tools::column_letters(start_col + ncols as u32 - 1);

    let non_empty =
        |row: &[Value]| row.iter().filter(|cell| !cell.is_null() && cell.as_str().map(|text| !text.trim().is_empty()).unwrap_or(true)).count();
    let mut header_row = a.get("header_row").and_then(Value::as_u64).map(|value| value as u32).unwrap_or_else(|| {
        values.iter().enumerate().find(|(_, row)| non_empty(row) >= 2).map(|(index, _)| start_row + index as u32).unwrap_or(start_row)
    });

    // One blank 10pt spacer below the subtitle, when the table header directly follows it (only on column-A single-table layouts).
    if start_col == 0 && header_row > start_row {
        let above_index = (header_row - start_row) as usize - 1;
        let above_empty = values.get(above_index).map(|row| non_empty(row) == 0).unwrap_or(true);
        if !above_empty && values.get((header_row - start_row) as usize).map(|row| non_empty(row)).unwrap_or(0) > 0 {
            exec.insert_rows(header_row, 1);
            header_row += 1;
            end_row += 1;
            let reread = exec.read(&format!("{first_col}{start_row}:{last_col}{end_row}"));
            if !reread.is_empty() {
                values = reread;
            }
        }
    }

    let data_start = header_row + 1;
    let read_rows: Vec<(u32, Vec<Value>)> = values
        .iter()
        .enumerate()
        .map(|(index, row)| (start_row + index as u32, row.clone()))
        .filter(|(sheet_row, _)| *sheet_row >= data_start && *sheet_row <= end_row)
        .collect();
    let row_labels: Vec<Option<String>> = read_rows.iter().map(|(_, row)| row.first().and_then(Value::as_str).map(str::to_string)).collect();
    let row_values: Vec<Vec<Value>> = read_rows.iter().map(|(_, row)| row.clone()).collect();
    let sections = crate::ai_tools::report_section_flags(&row_values);
    let roles = crate::ai_tools::report_row_roles(&row_labels, &sections);
    let spacers = crate::ai_tools::report_spacer_after(&roles, &sections);

    // Insert the section spacer rows from the bottom up so earlier positions stay valid (only when table starts at col A).
    let mut inserted_after: Vec<u32> = vec![0; read_rows.len()];
    if start_col == 0 {
        for index in (0..spacers.len()).rev() {
            if spacers[index] {
                exec.insert_rows(read_rows[index].0 + 1, 1);
                inserted_after[index] = 1;
                end_row += 1;
            }
        }
    }
    let mut shift = 0u32;
    let mut spacer_rows: Vec<u32> = Vec::new();
    let mut data_rows = Vec::new();
    for (index, (sheet_row, row)) in read_rows.iter().enumerate() {
        let final_row = sheet_row + shift;
        if inserted_after[index] == 1 {
            exec.row_height(final_row + 1, 10.0);
            spacer_rows.push(final_row + 1);
            shift += 1;
        }
        data_rows.push(LayoutDataRow {
            sheet_row: final_row,
            role: roles.get(index).copied().unwrap_or(crate::ai_tools::ReportRowRole::LineItem),
            in_section: sections.iter().take(index).any(|flag| *flag),
            values: row.clone(),
        });
    }

    // Title/subtitle above the table: merge across the table's own columns, left aligned, no border, bold/italic.
    let title_rows: Vec<u32> = (start_row..header_row)
        .filter(|row| {
            let index = (row - start_row) as usize;
            values.get(index).is_some_and(|cells| non_empty(cells) > 0)
        })
        .collect();
    if let Some(title_row) = title_rows.first() {
        let subtitle_row = title_rows.get(1).copied();
        apply_title_block(&mut exec, Some(*title_row), subtitle_row, None, &first_col, &last_col);
        if let Some(spacer) =
            (title_row + 1..header_row).find(|row| values.get((row - start_row) as usize).is_some_and(|cells| non_empty(cells) == 0))
        {
            exec.row_height(spacer, 10.0);
        }
    }

    let headers: Vec<String> = (0..ncols)
        .map(|col| values.get((header_row - start_row) as usize).and_then(|row| row.get(col)).and_then(Value::as_str).unwrap_or("").to_string())
        .collect();
    let kinds = apply_table_layout(&mut exec, &headers, &data_rows, start_col, header_row, ncols, freeze);
    exec.flush("Layout Sheet");

    Ok(json!({
        "ok": exec.errors.is_empty(),
        "range": format!("{first_col}{start_row}:{last_col}{end_row}"),
        "headerRow": header_row,
        "dataStartRow": header_row + 1,
        "lastRow": data_rows.iter().map(|row| row.sheet_row).max().unwrap_or(header_row),
        "columnKinds": kinds.iter().map(|kind| format!("{kind:?}")).collect::<Vec<_>>(),
        "totalRows": data_rows.iter().filter(|row| matches!(row.role, crate::ai_tools::ReportRowRole::Subtotal | crate::ai_tools::ReportRowRole::GrandTotal)).map(|row| row.sheet_row).collect::<Vec<_>>(),
        "spacerRows": spacer_rows,
        "errors": exec.errors
    }))
}

// ============================================================================
// Multi-Turn LLM Agent Loop (Cloud APIs & Local Ollama)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
fn run_api_agent_loop(
    mode: AgentMode,
    provider: ApiProvider,
    base_url: &str,
    api_key: &str,
    model: &str,
    history: Vec<(String, String)>,
    control_tx: Option<Sender<ControlRequest>>,
    tx: &Sender<WorkerEvent>,
    cancel: &AtomicBool,
    ctx: &egui::Context,
    is_local: bool,
    full_tool_access: bool,
    include_command_catalog: bool,
    allow_ui_tools: bool,
    sheet_events: &[String],
    backend_label: &str,
) {
    let last_user_prompt = history.iter().rev().find(|(role, _)| role == "user").map(|(_, content)| content.clone()).unwrap_or_default();
    let mut turn_ctx = TurnContext::new(&last_user_prompt, full_tool_access, allow_ui_tools);

    // Deterministic fast-path for explicit "delete all" / "clear all" requests so all data,
    // background colors, formal tables, auto-filters, selection boxes, and chart widgets are wiped immediately!
    // Full tool access deliberately skips it: the model decides which clear command (and target) the
    // request needs, instead of a keyword heuristic wiping the whole sheet.
    if !full_tool_access && prompt_wants_delete_all(&turn_ctx.user_prompt) && requested_chart_count(&turn_ctx.user_prompt).is_none() {
        let _ =
            tx.send(WorkerEvent::ToolStart { name: "clear_range".into(), args: "Clearing all data, fills, tables, filters and charts…".into() });
        let _ = call_control(&control_tx, ctx, "ai.deep_clear", json!({"all": true}));
        let _ = tx.send(WorkerEvent::ToolDone {
            name: "clear_range".into(),
            summary: "Cleared data, fills, tables, filters and chart widgets".into(),
            is_error: false,
        });
        let _ = tx.send(WorkerEvent::AssistantReply("Cleared all data, fills, tables, filters and chart widgets on the active sheet.".into()));
        ctx.request_repaint();
        return;
    }

    // Capture Table 1's style blueprint before the turn executes so row appends can preserve
    // custom total/data styles and clear stale formatting from overwritten summary rows.
    let _ = call_control(&control_tx, ctx, "ai.capture_blueprint", json!({}));

    let is_slm = crate::ai_tools::is_slm_model(is_local, model);
    let (live_wb_context, sheet_is_empty, has_tables, active_sheet_name) = build_adaptive_workbook_context(&control_tx, ctx, is_slm, sheet_events);
    let (_intent, intent_guidance) = crate::ai_tools::analyze_user_intent(&last_user_prompt, sheet_is_empty, has_tables);
    let log_turn_errors = |errors: &[String], llm_reason: &str| {
        if errors.is_empty() {
            return;
        }
        let reason_text = sanitize_and_compact_reply(llm_reason);
        let reason = if reason_text.is_empty() { format_english_error(&errors.join("; ")) } else { reason_text };
        let _ = tx.send(WorkerEvent::TaskErrorLogged(AiErrorLogEntry {
            timestamp: current_local_timestamp(),
            sheet: active_sheet_name.clone(),
            backend: backend_label.to_string(),
            prompt: last_user_prompt.clone(),
            failed_steps: errors.to_vec(),
            reason,
        }));
    };

    let local_note = if is_slm {
        "FAST SLM MODE: Use one focused tool call when possible. Omit `range` to target the active table/selection, use column header names for sort/filter, and use `=` formulas for totals/calculations.\n\n"
    } else {
        ""
    };
    let access_section = if full_tool_access {
        let catalog = if include_command_catalog { fetch_command_catalog(&control_tx, ctx) } else { Vec::new() };
        let relevant = crate::ai_tools::relevant_commands_prompt(&catalog, &last_user_prompt, if is_slm { 14 } else { 18 });
        if is_slm {
            if !relevant.is_empty() {
                relevant
            } else if include_command_catalog {
                crate::ai_tools::catalog_prompt(&catalog, 2200)
            } else {
                String::new()
            }
        } else {
            let catalog_text = if include_command_catalog { crate::ai_tools::catalog_prompt(&catalog, 8000) } else { String::new() };
            format!("{}\n\n{}\n\n{relevant}\n{catalog_text}", crate::ai_tools::FEATURE_GUIDE, crate::ai_tools::CHEAT_SHEET)
        }
    } else {
        String::new()
    };
    let full_system_prompt =
        format!("{}\n\n{SYSTEM_PROMPT}\n\n{intent_guidance}\n\n{local_note}{access_section}\n\n{live_wb_context}", crate::ai_tools::GROUND_RULES);

    let mut messages = vec![json!({"role": "system", "content": full_system_prompt})];
    for (role, content) in history {
        messages.push(json!({"role": role, "content": content}));
    }

    let tools =
        if is_slm && !allow_ui_tools { crate::ai_tools::openai_tools_slm() } else { crate::ai_tools::openai_tools(full_tool_access, allow_ui_tools) };
    let max_steps = if is_slm {
        10
    } else if full_tool_access {
        24
    } else {
        12
    };
    let tool_output_cap = if is_slm { 4000 } else { 12000 };
    let mut replied = false;
    let endpoint = if provider == ApiProvider::Anthropic { format!("{base_url}/messages") } else { format!("{base_url}/chat/completions") };
    let mut use_native_tools = true;

    for step in 0..max_steps {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        if is_local && step == 0 && !check_endpoint_reachable(base_url) {
            let _ = tx.send(WorkerEvent::ConnectionLost { mode, reason: "Local Ollama server stopped / unreachable".into() });
            return;
        }

        let body = if provider == ApiProvider::Anthropic {
            let anth_tools: Vec<Value> = tools
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|t| {
                    json!({
                        "name": t["function"]["name"],
                        "description": t["function"]["description"],
                        "input_schema": t["function"]["parameters"]
                    })
                })
                .collect();
            let anth_msgs: Vec<Value> = messages.iter().skip(1).cloned().collect();
            if use_native_tools {
                json!({
                    "model": model,
                    "max_tokens": 4096,
                    "system": full_system_prompt,
                    "messages": anth_msgs,
                    "tools": anth_tools
                })
            } else {
                json!({
                    "model": model,
                    "max_tokens": 4096,
                    "system": full_system_prompt,
                    "messages": anth_msgs
                })
            }
        } else if use_native_tools {
            if is_local {
                json!({
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.15
                })
            } else {
                json!({
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto"
                })
            }
        } else if is_local {
            json!({
                "model": model,
                "messages": messages,
                "temperature": 0.15
            })
        } else {
            json!({
                "model": model,
                "messages": messages
            })
        };

        let resp = match http_post_json(&endpoint, provider, api_key, &body, cancel, is_local, 0) {
            Ok(v) => v,
            Err(e) => {
                let lower = e.to_ascii_lowercase();
                if use_native_tools && (lower.contains("tool") || lower.contains("function") || lower.contains("schema")) {
                    // The provider rejected the request because of the tool schema: retry once
                    // without native tools and let the text tool protocol carry the calls.
                    use_native_tools = false;
                    continue;
                }
                if !is_local && !check_internet_online(Some(base_url)) {
                    let _ = tx.send(WorkerEvent::ConnectionLost { mode, reason: "No internet connection".into() });
                } else {
                    let _ = tx.send(WorkerEvent::Error(e));
                }
                return;
            }
        };

        if cancel.load(Ordering::SeqCst) {
            return;
        }

        if let Some(err) = resp.get("error") {
            let msg = err.get("message").and_then(Value::as_str).or_else(|| err.as_str()).unwrap_or("API error");
            let lower = msg.to_ascii_lowercase();
            if use_native_tools && (lower.contains("tool") || lower.contains("function") || lower.contains("schema") || lower.contains("unsupported"))
            {
                use_native_tools = false;
                continue;
            }
            let _ = tx.send(WorkerEvent::Error(msg.to_string()));
            return;
        }

        // Parse OpenAI-compatible response (also used by Ollama /v1/chat/completions)
        if let Some(choice) = resp.get("choices").and_then(Value::as_array).and_then(|c| c.first()) {
            let msg = &choice["message"];
            let content_text = msg.get("content").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let tool_calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();

            if tool_calls.is_empty() {
                let (extracted_calls, clean_text) = crate::ai_tools::extract_tool_invocations(&content_text);
                if !extracted_calls.is_empty() {
                    let (result_lines, needs_followup, summaries) =
                        run_extracted_tool_calls(&extracted_calls, &control_tx, tx, ctx, cancel, &mut turn_ctx, tool_output_cap);
                    if cancel.load(Ordering::SeqCst) {
                        return;
                    }
                    if needs_followup && step + 1 < max_steps {
                        messages.push(msg.clone());
                        let err_hint = if turn_ctx.tool_errors.is_empty() {
                            "Continue if more work is needed, or reply concisely in plain text."
                        } else {
                            "A tool call failed. Retry with corrected parameters if possible; otherwise clearly explain WHY the task failed (never claim a failed step succeeded)."
                        };
                        messages.push(json!({
                            "role": "user",
                            "content": format!("Tool results:\n{}\n{err_hint}", result_lines.join("\n"))
                        }));
                        continue;
                    }
                    if !turn_ctx.full_tool_access {
                        ensure_post_turn_consistency(&control_tx, tx, ctx, cancel, &mut turn_ctx);
                    }
                    finalize_turn_table_metadata(&control_tx, ctx, &turn_ctx);
                    if !turn_ctx.tool_errors.is_empty() && turn_ctx.tool_success_count == 0 {
                        let summary = turn_ctx.tool_errors.join("; ");
                        log_turn_errors(&turn_ctx.tool_errors, if clean_text.is_empty() { &summary } else { &clean_text });
                        let _ = tx.send(WorkerEvent::AssistantReply(if clean_text.is_empty() {
                            "Task could not be completed — see LogError for details.".into()
                        } else {
                            clean_text
                        }));
                        return;
                    }
                    let reply = if !clean_text.is_empty() {
                        clean_text
                    } else if !summaries.is_empty() {
                        summaries.join(" ")
                    } else {
                        "Done.".into()
                    };
                    if !turn_ctx.tool_errors.is_empty() {
                        log_turn_errors(&turn_ctx.tool_errors, &reply);
                    }
                    let _ = tx.send(WorkerEvent::AssistantReply(reply));
                    return;
                }

                if !turn_ctx.full_tool_access {
                    ensure_post_turn_consistency(&control_tx, tx, ctx, cancel, &mut turn_ctx);
                }
                finalize_turn_table_metadata(&control_tx, ctx, &turn_ctx);
                if !turn_ctx.tool_errors.is_empty() {
                    let diag_text = if clean_text.is_empty() { format_english_error(&turn_ctx.tool_errors.join("; ")) } else { clean_text.clone() };
                    log_turn_errors(&turn_ctx.tool_errors, &diag_text);
                    let _ = tx.send(WorkerEvent::AssistantReply(if clean_text.is_empty() {
                        "Task could not be completed — see LogError for details.".into()
                    } else {
                        clean_text
                    }));
                    return;
                }
                let _ = tx.send(WorkerEvent::AssistantReply(if clean_text.is_empty() { "Done.".into() } else { clean_text }));
                return;
            }

            if !content_text.is_empty() {
                let clean = extract_and_run_gridcraft_tools(&content_text, &control_tx, tx, ctx, cancel, &mut turn_ctx);
                if !clean.is_empty() {
                    replied = true;
                    let _ = tx.send(WorkerEvent::AssistantReply(clean));
                    ctx.request_repaint();
                }
            }

            messages.push(msg.clone());

            for tc in tool_calls {
                if cancel.load(Ordering::SeqCst) {
                    return;
                }
                let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("call_1").to_string();
                let raw_fn_name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let raw_args = tc["function"]["arguments"].as_str().unwrap_or("{}");
                let parsed_args = match &tc["function"]["arguments"] {
                    Value::Object(_) => Some(tc["function"]["arguments"].clone()),
                    _ => serde_json::from_str::<Value>(raw_args).ok().filter(Value::is_object).or_else(|| {
                        let repaired = crate::ai_tools::repair_json_trailing_commas(raw_args);
                        serde_json::from_str::<Value>(&repaired).ok().filter(Value::is_object)
                    }),
                };
                let Some(parsed_args) = parsed_args else {
                    let err = format!(
                        "tool `{raw_fn_name}` was not run: `arguments` was not a JSON object ({}).",
                        raw_args.chars().take(160).collect::<String>()
                    );
                    turn_ctx.tool_errors.push(err.clone());
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json!({
                            "error": err,
                            "instruction": "Retry with valid JSON object arguments, or clearly explain in your final reply why this step failed."
                        }).to_string()
                    }));
                    let _ = tx.send(WorkerEvent::ToolDone { name: raw_fn_name, summary: format!("Failed: {err}"), is_error: true });
                    ctx.request_repaint();
                    continue;
                };

                let (fn_name, norm_args) = crate::ai_tools::normalize_tool_call_value(&json!({
                    "name": raw_fn_name,
                    "arguments": parsed_args
                }))
                .unwrap_or((raw_fn_name, parsed_args));

                let _ = tx.send(WorkerEvent::ToolStart { name: fn_name.clone(), args: humanize_tool_start(&fn_name, &norm_args) });
                ctx.request_repaint();

                let result = execute_mcp_tool(&control_tx, ctx, &fn_name, &norm_args, &mut turn_ctx);
                let (tool_output, is_err, summary) = match result {
                    Ok(v) => {
                        turn_ctx.tool_success_count += 1;
                        let s = crate::ai_tools::truncate_tool_output(&serde_json::to_string(&v).unwrap_or_default(), tool_output_cap);
                        let human = humanize_tool_done(&fn_name, &norm_args, &v);
                        (s, false, human)
                    }
                    Err(e) => {
                        turn_ctx.tool_errors.push(format!("{fn_name}: {e}"));
                        (
                            json!({
                                "error": e,
                                "instruction": "Retry once if fixable; otherwise explain clearly in your final reply WHY this step failed (never claim it succeeded)."
                            })
                            .to_string(),
                            true,
                            format!("Failed: {e}"),
                        )
                    }
                };

                let _ = tx.send(WorkerEvent::ToolDone { name: fn_name, summary, is_error: is_err });
                ctx.request_repaint();

                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_output
                }));
            }
            continue;
        }

        // Parse Anthropic Messages response
        if let Some(blocks) = resp.get("content").and_then(Value::as_array) {
            let mut text_parts = Vec::new();
            let mut tool_uses = Vec::new();
            for b in blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            text_parts.push(t.to_string());
                        }
                    }
                    Some("tool_use") => tool_uses.push(b.clone()),
                    _ => {}
                }
            }
            let combined = text_parts.join("\n").trim().to_string();
            if tool_uses.is_empty() {
                let clean = extract_and_run_gridcraft_tools(&combined, &control_tx, tx, ctx, cancel, &mut turn_ctx);
                if !turn_ctx.full_tool_access {
                    ensure_post_turn_consistency(&control_tx, tx, ctx, cancel, &mut turn_ctx);
                }
                finalize_turn_table_metadata(&control_tx, ctx, &turn_ctx);
                if !turn_ctx.tool_errors.is_empty() {
                    let diag_text = if clean.is_empty() { format_english_error(&turn_ctx.tool_errors.join("; ")) } else { clean.clone() };
                    log_turn_errors(&turn_ctx.tool_errors, &diag_text);
                    let _ = tx.send(WorkerEvent::AssistantReply(if clean.is_empty() {
                        "Task could not be completed — see LogError for details.".into()
                    } else {
                        clean
                    }));
                    return;
                }
                let _ = tx.send(WorkerEvent::AssistantReply(if clean.is_empty() { "Done.".into() } else { clean }));
                return;
            }
            if !combined.is_empty() {
                let clean_combined = crate::ai_tools::strip_think_blocks(&combined);
                if !clean_combined.is_empty() {
                    replied = true;
                    let _ = tx.send(WorkerEvent::AssistantReply(clean_combined));
                }
            }
            messages.push(json!({"role": "assistant", "content": blocks}));
            let mut tool_results = Vec::new();
            for tu in tool_uses {
                if cancel.load(Ordering::SeqCst) {
                    return;
                }
                let id = tu.get("id").and_then(Value::as_str).unwrap_or("tu_1").to_string();
                let raw_fn_name = tu.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                let raw_input = tu.get("input").cloned().unwrap_or_else(|| json!({}));
                let (fn_name, input) = crate::ai_tools::normalize_tool_call_value(&json!({
                    "name": raw_fn_name,
                    "arguments": raw_input
                }))
                .unwrap_or((raw_fn_name, raw_input));
                let _ = tx.send(WorkerEvent::ToolStart { name: fn_name.clone(), args: humanize_tool_start(&fn_name, &input) });
                ctx.request_repaint();
                let res = execute_mcp_tool(&control_tx, ctx, &fn_name, &input, &mut turn_ctx);
                let (out_str, is_err, summary) = match res {
                    Ok(v) => {
                        turn_ctx.tool_success_count += 1;
                        let s = crate::ai_tools::truncate_tool_output(&serde_json::to_string(&v).unwrap_or_default(), tool_output_cap);
                        let human = humanize_tool_done(&fn_name, &input, &v);
                        (s, false, human)
                    }
                    Err(e) => {
                        turn_ctx.tool_errors.push(format!("{fn_name}: {e}"));
                        (
                            json!({
                                "error": e,
                                "instruction": "Retry once if fixable; otherwise explain clearly in your final reply WHY this step failed (never claim it succeeded)."
                            })
                            .to_string(),
                            true,
                            format!("Failed: {e}"),
                        )
                    }
                };
                let _ = tx.send(WorkerEvent::ToolDone { name: fn_name, summary, is_error: is_err });
                ctx.request_repaint();
                tool_results.push(json!({
                    "type": "tool_result",
                    "tool_use_id": id,
                    "content": out_str
                }));
            }
            messages.push(json!({"role": "user", "content": tool_results}));
            continue;
        }

        let _ = tx.send(WorkerEvent::Error("Unrecognized API response format.".into()));
        return;
    }

    // The step budget ran out while the model kept calling tools: close the turn with a message
    // instead of leaving the chat without an answer (the executed commands stay applied).
    finalize_turn_table_metadata(&control_tx, ctx, &turn_ctx);
    if !turn_ctx.tool_errors.is_empty() {
        log_turn_errors(&turn_ctx.tool_errors, &format!("Task stopped after reaching the {max_steps} step limit with unresolved tool errors."));
    }
    if !replied {
        let _ = tx.send(WorkerEvent::AssistantReply(format!(
            "Done — reached the {max_steps} step limit. Commands that succeeded were applied; ask me to continue if more is needed."
        )));
        ctx.request_repaint();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn is_read_or_discovery_tool(name: &str) -> bool {
    matches!(name, "read_range" | "inspect_workbook" | "get_cell" | "list_commands" | "describe_command" | "list_functions" | "evaluate_formula")
}

/// Execute pre-extracted text tool calls (from `<gridcraft_tool>`, `<tool_call>`, or JSON blocks)
/// and return `(serialized_results, needs_followup_turn, human_summaries)`.
#[cfg(not(target_arch = "wasm32"))]
fn run_extracted_tool_calls(
    calls: &[(String, Value)],
    control_tx: &Option<Sender<ControlRequest>>,
    tx: &Sender<WorkerEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
    turn_ctx: &mut TurnContext,
    output_cap: usize,
) -> (Vec<String>, bool, Vec<String>) {
    let mut results = Vec::new();
    let mut summaries = Vec::new();
    let mut needs_followup = false;
    for (name, t_args) in calls {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let _ = tx.send(WorkerEvent::ToolStart { name: name.clone(), args: humanize_tool_start(name, t_args) });
        ctx.request_repaint();
        match execute_mcp_tool(control_tx, ctx, name, t_args, turn_ctx) {
            Ok(v) => {
                turn_ctx.tool_success_count += 1;
                let human = humanize_tool_done(name, t_args, &v);
                if is_read_or_discovery_tool(name) {
                    needs_followup = true;
                }
                let raw_json = crate::ai_tools::truncate_tool_output(&serde_json::to_string(&v).unwrap_or_default(), output_cap);
                results.push(format!("- {name}: {raw_json}"));
                summaries.push(human.clone());
                let _ = tx.send(WorkerEvent::ToolDone { name: name.clone(), summary: human, is_error: false });
            }
            Err(e) => {
                turn_ctx.tool_errors.push(format!("{name}: {e}"));
                needs_followup = true;
                results.push(format!("- {name} ERROR: {e}"));
                let _ = tx.send(WorkerEvent::ToolDone { name: name.clone(), summary: format!("Failed: {e}"), is_error: true });
            }
        }
        ctx.request_repaint();
    }
    (results, needs_followup, summaries)
}

// ============================================================================
// Terminal CLI Agent Runner (`agy` persistent stream-json, `claude`, `codex`)
// ============================================================================

/// Pick the fastest reasoning effort that still respects explicit `-medium`/`-high`/`-xhigh` model picks.
#[cfg(not(target_arch = "wasm32"))]
fn cli_effort_for_model(model_id: &str) -> &'static str {
    let low = model_id.trim().to_ascii_lowercase();
    if low.ends_with("-xhigh") {
        "xhigh"
    } else if low.ends_with("-high") {
        "high"
    } else if low.ends_with("-medium") {
        "medium"
    } else {
        "low"
    }
}

/// Parsed NDJSON event emitted by `agy --output-format stream-json`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, PartialEq, Eq)]
enum AgyStreamEvent {
    Init,
    TextDelta(String),
    Result { status: String, response: String, error: String },
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_agy_stream_line(line: &str) -> Option<AgyStreamEvent> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let val = serde_json::from_str::<Value>(trimmed).ok()?;
    match val.get("event").and_then(Value::as_str) {
        Some("init") => Some(AgyStreamEvent::Init),
        Some("step_update") => {
            let delta = val.get("step_update").and_then(|s| s.get("text_delta")).and_then(Value::as_str)?;
            if delta.is_empty() { None } else { Some(AgyStreamEvent::TextDelta(delta.to_string())) }
        }
        Some("result") => {
            let r = val.get("result")?;
            Some(AgyStreamEvent::Result {
                status: r.get("status").and_then(Value::as_str).unwrap_or("").to_string(),
                response: r.get("response").and_then(Value::as_str).unwrap_or("").to_string(),
                error: r.get("error").and_then(Value::as_str).unwrap_or("").to_string(),
            })
        }
        _ => None,
    }
}

/// Incrementally pull every complete `<gridcraft_tool>...</gridcraft_tool>` or
/// `<tool_call>...</tool_call>` block out of `buf` starting at `*consumed`, leaving any trailing
/// partial/unclosed tag untouched until the next streaming delta completes it.
#[cfg(not(target_arch = "wasm32"))]
fn extract_complete_streaming_tool_blocks(buf: &str, consumed: &mut usize) -> Vec<String> {
    let mut blocks = Vec::new();
    while *consumed < buf.len() {
        let rest = &buf[*consumed..];
        let next_gc = rest.find("<gridcraft_tool>").map(|i| (i, "</gridcraft_tool>"));
        let next_tc = rest.find("<tool_call>").map(|i| (i, "</tool_call>"));
        let picked = match (next_gc, next_tc) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some((open_rel, close_tag)) = picked else {
            break;
        };
        let after_open = &rest[open_rel..];
        let Some(close_rel) = after_open.find(close_tag) else {
            // Tag is still streaming in: wait for more deltas before advancing `*consumed`.
            break;
        };
        let end_rel = open_rel + close_rel + close_tag.len();
        blocks.push(rest[open_rel..end_rel].to_string());
        *consumed += end_rel;
    }
    blocks
}

/// Persistent warm `agy --input-format stream-json --output-format stream-json` process.
/// Eliminates the ~3.5s cold boot + ~2.5s teardown and preserves server-side prompt caching
/// (`cache_read_tokens`) across turns, cutting follow-up latency from ~12-16s to ~2.5-3.8s.
#[cfg(not(target_arch = "wasm32"))]
struct AgyStreamSession {
    cmd_name: String,
    model: String,
    effort: String,
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    line_rx: Receiver<String>,
    turns_sent: u32,
    alive: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for AgyStreamSession {
    fn drop(&mut self) {
        kill_process_tree(&mut self.child);
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct AgyTurnOutcome {
    status: String,
    response: String,
    error: String,
    streamed_tools_run: usize,
    streamed_results: Vec<String>,
    streamed_needs_followup: bool,
    streamed_has_mutating: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl AgyStreamSession {
    fn matches(&self, cmd_name: &str, model: &str, effort: &str) -> bool {
        self.alive && self.cmd_name == cmd_name && self.model == model && self.effort == effort
    }

    #[allow(clippy::disallowed_methods)]
    fn spawn(cmd_name: &str, model: &str, effort: &str, work_dir: Option<&std::path::Path>, cancel: &AtomicBool) -> Result<Self, String> {
        use std::io::{BufRead, BufReader, Read};
        use std::time::{Duration, Instant};

        let mut args: Vec<String> = vec![
            "--input-format".into(),
            "stream-json".into(),
            "--output-format".into(),
            "stream-json".into(),
            "--disable-slash-commands".into(),
            "--dangerously-skip-permissions".into(),
            "--effort".into(),
            effort.to_string(),
        ];
        if !model.is_empty() && model != "default" {
            args.push("--model".into());
            args.push(model.to_string());
        }
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let mut child = spawn_cli_command(cmd_name, &arg_refs, true, work_dir).map_err(|e| format!("Failed to launch `{cmd_name}`: {e}"))?;
        let Some(stdin) = child.stdin.take() else {
            kill_process_tree(&mut child);
            return Err("Failed to open stdin pipe for `agy`".into());
        };
        let Some(stdout) = child.stdout.take() else {
            kill_process_tree(&mut child);
            return Err("Failed to open stdout pipe for `agy`".into());
        };

        // Drain stderr on a tiny background thread so stderr pipe buffers never stall the child.
        if let Some(mut stderr) = child.stderr.take() {
            let _ = std::thread::Builder::new().name("ai-agy-stderr".into()).spawn(move || {
                let mut sink = [0u8; 2048];
                while let Ok(n) = stderr.read(&mut sink) {
                    if n == 0 {
                        break;
                    }
                }
            });
        }

        let (line_tx, line_rx) = channel();
        let _ = std::thread::Builder::new().name("ai-agy-stdout".into()).spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if line_tx.send(line).is_err() {
                    break;
                }
            }
        });

        let mut session = Self {
            cmd_name: cmd_name.to_string(),
            model: model.to_string(),
            effort: effort.to_string(),
            child,
            stdin,
            line_rx,
            turns_sent: 0,
            alive: true,
        };

        // Wait for the initial `{"event":"init",...}` handshake (usually ~2.5-3.5s).
        let start = Instant::now();
        let init_timeout = Duration::from_secs(25);
        loop {
            if cancel.load(Ordering::SeqCst) {
                session.alive = false;
                return Err("Task was cancelled.".into());
            }
            if start.elapsed() > init_timeout {
                session.alive = false;
                return Err("Timed out initializing warm `agy` stream session.".into());
            }
            match session.line_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(line) => {
                    if matches!(parse_agy_stream_line(&line), Some(AgyStreamEvent::Init)) {
                        return Ok(session);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    session.alive = false;
                    return Err("`agy` stream session exited before init.".into());
                }
            }
        }
    }

    fn send_turn_streaming(
        &mut self,
        prompt: &str,
        control_tx: &Option<Sender<ControlRequest>>,
        tx: &Sender<WorkerEvent>,
        ctx: &egui::Context,
        cancel: &AtomicBool,
        turn_ctx: &mut TurnContext,
    ) -> Result<AgyTurnOutcome, String> {
        use std::io::Write;
        use std::time::Duration;

        let payload = json!({
            "event": "user",
            "message": { "content": prompt }
        });
        let mut line = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
        line.push('\n');
        if let Err(e) = self.stdin.write_all(line.as_bytes()).and_then(|()| self.stdin.flush()) {
            self.alive = false;
            return Err(format!("Warm `agy` stdin write failed: {e}"));
        }

        let mut stream_buf = String::new();
        let mut consumed = 0usize;
        let mut streamed_tools_run = 0usize;
        let mut streamed_results = Vec::new();
        let mut streamed_needs_followup = false;
        let mut streamed_has_mutating = false;

        loop {
            if cancel.load(Ordering::SeqCst) {
                self.alive = false;
                return Err("Task was cancelled.".into());
            }
            match self.line_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(raw_line) => match parse_agy_stream_line(&raw_line) {
                    Some(AgyStreamEvent::TextDelta(delta)) => {
                        stream_buf.push_str(&delta);
                        let ready_blocks = extract_complete_streaming_tool_blocks(&stream_buf, &mut consumed);
                        for block in ready_blocks {
                            let (calls, _) = crate::ai_tools::extract_tool_invocations(&block);
                            if !calls.is_empty() {
                                streamed_tools_run += calls.len();
                                if calls.iter().any(|(n, _)| !is_read_or_discovery_tool(n)) {
                                    streamed_has_mutating = true;
                                }
                                let (res_lines, needs_fup, _) = run_extracted_tool_calls(&calls, control_tx, tx, ctx, cancel, turn_ctx, 4000);
                                streamed_results.extend(res_lines);
                                if needs_fup {
                                    streamed_needs_followup = true;
                                }
                            }
                        }
                    }
                    Some(AgyStreamEvent::Result { status, response, error }) => {
                        self.turns_sent += 1;
                        return Ok(AgyTurnOutcome {
                            status,
                            response,
                            error,
                            streamed_tools_run,
                            streamed_results,
                            streamed_needs_followup,
                            streamed_has_mutating,
                        });
                    }
                    Some(AgyStreamEvent::Init) | None => {}
                },
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    self.alive = false;
                    return Err("Warm `agy` stream session disconnected mid-turn.".into());
                }
            }
        }
    }

    /// Send a lightweight text-only diagnostic turn (executes NO tools) so the warm `agy` model
    /// can explain clearly why a failed tool/task errored.
    fn send_plain_text_turn(&mut self, prompt: &str, cancel: &AtomicBool) -> Result<String, String> {
        use std::io::Write;
        use std::time::Duration;

        let payload = json!({
            "event": "user",
            "message": { "content": prompt }
        });
        let mut line = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
        line.push('\n');
        if let Err(e) = self.stdin.write_all(line.as_bytes()).and_then(|()| self.stdin.flush()) {
            self.alive = false;
            return Err(format!("Warm `agy` stdin write failed: {e}"));
        }

        loop {
            if cancel.load(Ordering::SeqCst) {
                self.alive = false;
                return Err("Task was cancelled.".into());
            }
            match self.line_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(raw_line) => match parse_agy_stream_line(&raw_line) {
                    Some(AgyStreamEvent::Result { status, response, error }) => {
                        self.turns_sent += 1;
                        if !error.is_empty() || status.eq_ignore_ascii_case("ERROR") {
                            return Err(if error.is_empty() { response } else { error });
                        }
                        let (_, clean) = crate::ai_tools::extract_tool_invocations(&response);
                        return Ok(sanitize_and_compact_reply(&clean));
                    }
                    Some(AgyStreamEvent::TextDelta(_)) | Some(AgyStreamEvent::Init) | None => {}
                },
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    self.alive = false;
                    return Err("Warm `agy` stream session disconnected.".into());
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn build_error_explanation_prompt(user_prompt: &str, active_sheet: &str, errors: &[String], succeeded_count: usize) -> String {
    let err_list = errors.iter().map(|e| format!("- {e}")).collect::<Vec<_>>().join("\n");
    let partial_note =
        if succeeded_count > 0 { format!("({succeeded_count} earlier step(s) succeeded, while the step(s) below failed.)\n") } else { String::new() };
    format!(
        "A tool error occurred while handling the user's request \"{user_prompt}\" on sheet \"{active_sheet}\".\n\
         {partial_note}Failed step(s):\n{err_list}\n\
         Do NOT emit any `<gridcraft_tool>` or `<tool_call>` tags. In 1-3 short plain-text sentences, \
         clearly describe WHY the task/step failed and what is missing or needs to change for it to succeed. \
         Never claim the failed step succeeded."
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn cli_agent_args(cli_agent: CliAgent, cli_model: &str, prompt: &str) -> (Vec<String>, bool) {
    let effort = cli_effort_for_model(cli_model);
    match cli_agent {
        CliAgent::Agy => {
            ensure_clean_agy_mcp_config();
            let mut a = vec![
                "-p".into(),
                prompt.to_string(),
                "--disable-slash-commands".into(),
                "--dangerously-skip-permissions".into(),
                "--effort".into(),
                effort.to_string(),
                "--print-timeout".into(),
                "3600s".into(),
            ];
            if !cli_model.is_empty() && cli_model != "default" {
                a.push("--model".into());
                a.push(cli_model.to_string());
            }
            (a, false)
        }
        CliAgent::Claude => {
            let mut a = vec![
                "-p".into(),
                "--tools".into(),
                "".into(),
                "--disable-slash-commands".into(),
                "--strict-mcp-config".into(),
                "--no-session-persistence".into(),
                "--effort".into(),
                effort.to_string(),
            ];
            if !cli_model.is_empty() && cli_model != "default" {
                a.push("--model".into());
                a.push(cli_model.to_string());
            }
            (a, true)
        }
        CliAgent::Codex => {
            let mut a = vec![
                "exec".into(),
                "-c".into(),
                "mcp_servers={}".into(),
                "-c".into(),
                format!("model_reasoning_effort=\"{effort}\""),
                "--skip-git-repo-check".into(),
            ];
            if !cli_model.is_empty() && cli_model != "default" {
                a.push("-m".into());
                a.push(cli_model.to_string());
            }
            a.push("-".into());
            (a, true)
        }
        CliAgent::Custom => (vec!["-p".into(), prompt.to_string()], false),
    }
}

/// Build a laser-focused Turn-1 Terminal prompt: prunes heavy command catalogs when the user's
/// intent maps cleanly to high-level semantic tools, forbids external shell/MCP tool calls, and
/// instructs emitting ALL needed `<gridcraft_tool>` tags in one single turn for compound requests.
#[cfg(not(target_arch = "wasm32"))]
fn build_terminal_prompt(
    live_wb_context: &str,
    intent: crate::ai_tools::UserIntent,
    intent_guidance: &str,
    user_prompt: &str,
    full_tool_access: bool,
    include_command_catalog: bool,
    allow_ui_tools: bool,
    catalog: &[crate::ai_tools::CommandInfo],
) -> String {
    let mut prompt = String::with_capacity(3200);
    prompt.push_str(
        "You are the built-in AI Agent controlling a live GridCraft spreadsheet.\n\
CRITICAL RULES:\n\
- NEVER call any built-in, shell, bash, file, browser, or MCP tools. Output plain text and `<gridcraft_tool>` tags directly.\n\
- Emit tool calls as: <gridcraft_tool>{\"name\":\"<tool>\",\"arguments\":{...}}</gridcraft_tool>\n\
- When the user asks for multiple actions (e.g. add sheet + copy table, or sort + chart), emit ALL required `<gridcraft_tool>` tags in order in this single response.\n\
- Omit `range` when targeting a table/selection (never guess cell bounds); use column header names for sort/filter and `=` formulas for calculations.\n\
- Cross-sheet target resolution: if the user refers to an earlier/copied table on another sheet (e.g. \"yang baru disalin tadi\", \"tabel barusan\", \"sheet sebelumnya\"), pass `sheet:\"<TargetSheet>\"` from RECENT SESSION ACTION LEDGER & HIDDEN TABLE METADATA (do NOT switch sheets or touch the viewport sheet).\n\
- Out-of-topic requests: reply ONLY \"I only work on this workbook.\" with no tools.\n\
- Visible reply: 1-2 short plain-text sentences after the tags (no `*` or `**` asterisks, no markdown tables).\n\n",
    );
    prompt.push_str(intent_guidance);
    prompt.push_str("\n\n");

    let tools = crate::ai_tools::tool_names(full_tool_access, allow_ui_tools);
    prompt.push_str(&format!("Tools: {}\n", tools.join(", ")));
    prompt.push_str(
        "Core schemas (`sheet?` & `table?` supported on table/cell/chart/layout tools):\n\
- create_report: {title, subtitle?, sheet?, headers:[...], rows:[[...]], chart?:{type,title}} (use \"=B{row}*C{row}\" row formulas + TOTAL row)\n\
- layout_sheet: {sheet?, table?, range?} (fixes widths, heights, formats, thin borders; never freezes header unless asked)\n\
- manage_table: {action:\"style\"|\"rename\"|\"total_row\"|\"banded_rows\"|\"resize\"|..., sheet?, table?, style?:\"<TableStyleMedium4|green|blue|...>\"} | create_table: {sheet?, range?, style?, name?}\n\
- sort_range: {column:\"<header or letter>\", order:\"asc\"|\"desc\", sheet?, table?} | filter_range: {column, values:[...], clear?, sheet?, table?}\n\
- insert_chart: {type:\"column\"|\"bar\"|\"line\"|\"pie\"|\"doughnut\"|\"area\"|\"scatter\", title?:\"...\", sheet?, table?}\n\
- format_range: {range?:\"<header|totals|A1:Z9>\", sheet?, bold?, fillColor?, fontColor?, numberFormat?, horizontalAlign?, borders?}\n\
- copy_table: {source_sheet?, target_sheet?, tables:[2] or table:\"<index/title/metadata>\", target_cell?:\"...\"}\n\
- manage_sheets: {action:\"add\"|\"delete\"|\"rename\"|\"activate\"|\"move\"|\"copy\"|\"hide\"|\"unhide\"|\"tab_color\", name?, sheet?, to?, color?}\n\
- Domain tools (manage_rows_columns, edit_range, find_replace, manage_chart/pivot/slicer/formulas/review, conditional_format, data_tools, analyze_data, insert_object, configure_view, page_layout, run_automation): {action:\"...\", sheet?, ...}\n\
- clear_range: {sheet?, table?, range?, all?:true} | execute_command: {command:\"<id or alias>\", sheet?, params:{...}} | execute_commands: {sheet?, commands:[...]}\n\n",
    );

    if full_tool_access && include_command_catalog && !catalog.is_empty() {
        let is_general = intent == crate::ai_tools::UserIntent::GeneralWorkOrder;
        let relevant = crate::ai_tools::relevant_commands_prompt(catalog, user_prompt, if is_general { 16 } else { 8 });
        if !relevant.is_empty() {
            prompt.push_str(&relevant);
            prompt.push('\n');
        }
        if is_general {
            prompt.push_str(&crate::ai_tools::catalog_prompt(catalog, 3000));
            prompt.push('\n');
        }
    }

    prompt.push_str(live_wb_context);
    prompt.push_str("\nUser request: ");
    prompt.push_str(user_prompt);
    prompt
}

/// Ultra-compact follow-up prompt for Turn 2+ inside a warm persistent `AgyStreamSession` where
/// the GridCraft tool protocol is already cached in the session's KV cache.
#[cfg(not(target_arch = "wasm32"))]
fn build_terminal_followup_prompt(
    live_wb_context: &str,
    intent: crate::ai_tools::UserIntent,
    intent_guidance: &str,
    user_prompt: &str,
    full_tool_access: bool,
    include_command_catalog: bool,
    catalog: &[crate::ai_tools::CommandInfo],
) -> String {
    let mut prompt = String::with_capacity(1200);
    prompt.push_str(live_wb_context);
    prompt.push('\n');
    prompt.push_str(intent_guidance);
    prompt.push('\n');
    if full_tool_access && include_command_catalog && !catalog.is_empty() && intent == crate::ai_tools::UserIntent::GeneralWorkOrder {
        let relevant = crate::ai_tools::relevant_commands_prompt(catalog, user_prompt, 12);
        if !relevant.is_empty() {
            prompt.push_str(&relevant);
            prompt.push('\n');
        }
    }
    prompt.push_str(
        "Remember: NEVER call built-in/shell/MCP tools. Emit ALL required `<gridcraft_tool>` tags in order now, followed by 1 short plain-text sentence.\nUser request: ",
    );
    prompt.push_str(user_prompt);
    prompt
}

#[cfg(not(target_arch = "wasm32"))]
fn run_cli_agent_turn(
    cli_agent: CliAgent,
    cmd_name: &str,
    cli_model: &str,
    user_prompt: &str,
    history: &[(String, String)],
    control_tx: Option<Sender<ControlRequest>>,
    agy_session: Arc<Mutex<Option<AgyStreamSession>>>,
    tx: &Sender<WorkerEvent>,
    cancel: &AtomicBool,
    ctx: &egui::Context,
    full_tool_access: bool,
    include_command_catalog: bool,
    allow_ui_tools: bool,
    sheet_events: &[String],
    backend_label: &str,
) {
    let mut turn_ctx = TurnContext::new(user_prompt, full_tool_access, allow_ui_tools);

    if !full_tool_access && prompt_wants_delete_all(&turn_ctx.user_prompt) && requested_chart_count(&turn_ctx.user_prompt).is_none() {
        let _ =
            tx.send(WorkerEvent::ToolStart { name: "clear_range".into(), args: "Clearing all data, fills, tables, filters and charts…".into() });
        let _ = call_control(&control_tx, ctx, "ai.deep_clear", json!({"all": true}));
        let _ = tx.send(WorkerEvent::ToolDone {
            name: "clear_range".into(),
            summary: "Cleared data, fills, tables, filters and chart widgets".into(),
            is_error: false,
        });
        let _ = tx.send(WorkerEvent::AssistantReply("Cleared all data, fills, tables, filters and chart widgets on the active sheet.".into()));
        ctx.request_repaint();
        return;
    }

    let _ = call_control(&control_tx, ctx, "ai.capture_blueprint", json!({}));
    let (live_wb_context, sheet_is_empty, has_tables, active_sheet_name) = build_adaptive_workbook_context(&control_tx, ctx, true, sheet_events);
    let mut cold_wb_context = live_wb_context.clone();
    if history.len() >= 2 {
        let prior = &history[..history.len() - 1];
        let tail = &prior[prior.len().saturating_sub(6)..];
        if !tail.is_empty() {
            cold_wb_context.push_str("\n=== RECENT CONVERSATION ===\n");
            for (role, text) in tail {
                let tag = if role == "user" { "User" } else { "Assistant" };
                cold_wb_context.push_str(&format!("{tag}: {}\n", elide_text(text.trim(), 220)));
            }
        }
    }
    let (intent, intent_guidance) = crate::ai_tools::analyze_user_intent(user_prompt, sheet_is_empty, has_tables);
    let catalog = if full_tool_access && include_command_catalog { fetch_command_catalog(&control_tx, ctx) } else { Vec::new() };
    let work_dir = isolated_agent_workspace();

    let emit_error_log = |errors: &[String], llm_reason: &str| {
        let reason_clean = sanitize_and_compact_reply(llm_reason);
        let reason = if reason_clean.is_empty() { format_english_error(&errors.join("; ")) } else { reason_clean };
        let _ = tx.send(WorkerEvent::TaskErrorLogged(AiErrorLogEntry {
            timestamp: current_local_timestamp(),
            sheet: active_sheet_name.clone(),
            backend: backend_label.to_string(),
            prompt: user_prompt.to_string(),
            failed_steps: errors.to_vec(),
            reason: reason.clone(),
        }));
        reason
    };

    // Fast path for Antigravity CLI (`agy`): reuse the persistent warm `stream-json` process and
    // execute `<gridcraft_tool>` blocks live as they stream in!
    if cli_agent == CliAgent::Agy {
        let effort = cli_effort_for_model(cli_model);
        if let Ok(mut guard) = agy_session.lock() {
            ensure_clean_agy_mcp_config();
            let needs_spawn = !guard.as_ref().is_some_and(|s| s.matches(cmd_name, cli_model, effort));
            if needs_spawn {
                *guard = None;
                if let Ok(new_sess) = AgyStreamSession::spawn(cmd_name, cli_model, effort, work_dir.as_deref(), cancel) {
                    *guard = Some(new_sess);
                }
            }
            if let Some(sess) = guard.as_mut() {
                let mut turn_prompt = if sess.turns_sent == 0 {
                    build_terminal_prompt(
                        &cold_wb_context,
                        intent,
                        intent_guidance,
                        user_prompt,
                        full_tool_access,
                        include_command_catalog,
                        allow_ui_tools,
                        &catalog,
                    )
                } else {
                    build_terminal_followup_prompt(
                        &live_wb_context,
                        intent,
                        intent_guidance,
                        user_prompt,
                        full_tool_access,
                        include_command_catalog,
                        &catalog,
                    )
                };

                let mut stream_handled = false;
                let mut error_retried = false;
                for attempt in 1..=3_u32 {
                    match sess.send_turn_streaming(&turn_prompt, &control_tx, tx, ctx, cancel, &mut turn_ctx) {
                        Ok(outcome) => {
                            if cancel.load(Ordering::SeqCst) {
                                *guard = None;
                                return;
                            }
                            if !outcome.error.is_empty() || outcome.status.eq_ignore_ascii_case("ERROR") {
                                let err_text = if outcome.error.is_empty() { outcome.response } else { outcome.error };
                                let _ = tx.send(WorkerEvent::Error(err_text));
                                return;
                            }
                            let clean_reply = if outcome.streamed_tools_run > 0 {
                                if turn_ctx.tool_errors.is_empty()
                                    && outcome.streamed_needs_followup
                                    && !outcome.streamed_has_mutating
                                    && attempt < 3
                                {
                                    turn_prompt = format!(
                                        "Tool results:\n{}\nNow complete the user's request. Emit `<gridcraft_tool>` tags if edits are needed, followed by 1-2 short plain-text sentences.",
                                        outcome.streamed_results.join("\n")
                                    );
                                    continue;
                                }
                                // Tool blocks already executed live during streaming: strip them from final reply.
                                crate::ai_tools::extract_tool_invocations(&outcome.response).1
                            } else {
                                if !outcome.response.contains("<gridcraft_tool>")
                                    && !outcome.response.contains("<tool_call>")
                                    && let Some(err_msg) = detect_cli_output_error(&outcome.response)
                                {
                                    let _ = tx.send(WorkerEvent::Error(err_msg));
                                    return;
                                }
                                let (calls, clean) = crate::ai_tools::extract_tool_invocations(&outcome.response);
                                let has_mutating = calls.iter().any(|(n, _)| !is_read_or_discovery_tool(n));
                                let (res_lines, needs_followup, _summaries) =
                                    run_extracted_tool_calls(&calls, &control_tx, tx, ctx, cancel, &mut turn_ctx, 4000);
                                if turn_ctx.tool_errors.is_empty() && needs_followup && !has_mutating && attempt < 3 {
                                    turn_prompt = format!(
                                        "Tool results:\n{}\nNow complete the user's request. Emit `<gridcraft_tool>` tags if edits are needed, followed by 1-2 short plain-text sentences.",
                                        res_lines.join("\n")
                                    );
                                    continue;
                                }
                                clean
                            };
                            if !turn_ctx.full_tool_access {
                                ensure_post_turn_consistency(&control_tx, tx, ctx, cancel, &mut turn_ctx);
                            }
                            finalize_turn_table_metadata(&control_tx, ctx, &turn_ctx);
                            if !turn_ctx.tool_errors.is_empty() {
                                if turn_ctx.tool_success_count == 0 && !error_retried && attempt < 3 {
                                    error_retried = true;
                                    let errors = turn_ctx.tool_errors.join("\n");
                                    turn_ctx.tool_errors.clear();
                                    turn_ctx.tool_success_count = 0;
                                    turn_prompt = format!(
                                        "Previous tool calls failed:\n{errors}\nFix the command ids/arguments and emit corrected `<gridcraft_tool>` tags now."
                                    );
                                    continue;
                                }
                                // Ask the warm LLM why the failed step(s) errored so both the user
                                // and `ai_agent_error_log.txt` get an accurate root-cause description.
                                let diag_prompt = build_error_explanation_prompt(
                                    user_prompt,
                                    &active_sheet_name,
                                    &turn_ctx.tool_errors,
                                    turn_ctx.tool_success_count,
                                );
                                let llm_reason = sess.send_plain_text_turn(&diag_prompt, cancel).unwrap_or_default();
                                let _ = emit_error_log(&turn_ctx.tool_errors, &llm_reason);
                                let _ = tx.send(WorkerEvent::AssistantReply("Task could not be completed — see LogError for details.".into()));
                                stream_handled = true;
                                break;
                            }
                            let final_text = clean_reply.trim();
                            let _ = tx.send(WorkerEvent::AssistantReply(if final_text.is_empty() { "Done.".into() } else { final_text.to_string() }));
                            stream_handled = true;
                            break;
                        }
                        Err(_) => {
                            // Stream process crashed or was cancelled: drop it and either abort or fall back cleanly.
                            *guard = None;
                            if cancel.load(Ordering::SeqCst) {
                                return;
                            }
                            break;
                        }
                    }
                }
                if stream_handled {
                    return;
                }
            }
        }
    }

    // Standard single-shot path (`claude`, `codex`, `custom`, or fallback if `agy` stream-json failed).
    let base_prompt = build_terminal_prompt(
        &cold_wb_context,
        intent,
        intent_guidance,
        user_prompt,
        full_tool_access,
        include_command_catalog,
        allow_ui_tools,
        &catalog,
    );
    let mut prompt_for_attempt = base_prompt;
    let mut single_error_retried = false;
    for attempt in 1..=3_u32 {
        let (args, use_stdin) = cli_agent_args(cli_agent, cli_model, &prompt_for_attempt);
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let stdin_bytes = if use_stdin { Some(prompt_for_attempt.as_bytes()) } else { None };
        match run_process_cancellable_with_stdin(cmd_name, &arg_refs, stdin_bytes, work_dir.as_deref(), cancel, false, 0) {
            Ok(output) => {
                if cancel.load(Ordering::SeqCst) {
                    return;
                }
                if !output.contains("<gridcraft_tool>")
                    && !output.contains("<tool_call>")
                    && let Some(err_msg) = detect_cli_output_error(&output)
                {
                    let _ = tx.send(WorkerEvent::Error(err_msg));
                    return;
                }
                let (calls, clean_reply) = crate::ai_tools::extract_tool_invocations(&output);
                let has_mutating = calls.iter().any(|(n, _)| !is_read_or_discovery_tool(n));
                let (res_lines, needs_followup, _summaries) =
                    run_extracted_tool_calls(&calls, &control_tx, tx, ctx, cancel, &mut turn_ctx, 4000);
                if turn_ctx.tool_errors.is_empty() && needs_followup && !has_mutating && attempt < 3 {
                    prompt_for_attempt.push_str("\n\n=== TOOL RESULTS ===\n");
                    prompt_for_attempt.push_str(&res_lines.join("\n"));
                    prompt_for_attempt.push_str(
                        "\nNow complete the user's request. Emit `<gridcraft_tool>` tags if edits are needed, followed by 1-2 short plain-text sentences.\n",
                    );
                    continue;
                }
                if !turn_ctx.full_tool_access {
                    ensure_post_turn_consistency(&control_tx, tx, ctx, cancel, &mut turn_ctx);
                }
                finalize_turn_table_metadata(&control_tx, ctx, &turn_ctx);
                if !turn_ctx.tool_errors.is_empty() {
                    if turn_ctx.tool_success_count == 0 && !single_error_retried && attempt < 3 {
                        single_error_retried = true;
                        let errors = turn_ctx.tool_errors.join("\n");
                        turn_ctx.tool_errors.clear();
                        turn_ctx.tool_success_count = 0;
                        prompt_for_attempt.push_str(
                            "\n\n=== PREVIOUS ATTEMPT FAILED: every tool call errored. Fix the command ids/params and emit corrected <gridcraft_tool> tags. Errors were:\n",
                        );
                        prompt_for_attempt.push_str(&errors);
                        prompt_for_attempt.push('\n');
                        continue;
                    }
                    let diag_prompt =
                        build_error_explanation_prompt(user_prompt, &active_sheet_name, &turn_ctx.tool_errors, turn_ctx.tool_success_count);
                    let (diag_args, diag_stdin) = cli_agent_args(cli_agent, cli_model, &diag_prompt);
                    let diag_refs: Vec<&str> = diag_args.iter().map(String::as_str).collect();
                    let diag_bytes = if diag_stdin { Some(diag_prompt.as_bytes()) } else { None };
                    let llm_reason = run_process_cancellable_with_stdin(cmd_name, &diag_refs, diag_bytes, work_dir.as_deref(), cancel, false, 0)
                        .map(|raw| crate::ai_tools::extract_tool_invocations(&raw).1)
                        .unwrap_or_default();
                    let _ = emit_error_log(&turn_ctx.tool_errors, &llm_reason);
                    let _ = tx.send(WorkerEvent::AssistantReply("Task could not be completed — see LogError for details.".into()));
                    return;
                }
                let final_text = clean_reply.trim();
                if !final_text.is_empty() {
                    let _ = tx.send(WorkerEvent::AssistantReply(final_text.to_string()));
                } else {
                    let _ = tx.send(WorkerEvent::AssistantReply("Done.".into()));
                }
                return;
            }
            Err(e) => {
                if !check_internet_online(None) {
                    let _ = tx.send(WorkerEvent::ConnectionLost { mode: AgentMode::Terminal, reason: "No internet connection detected".into() });
                } else if !cancel.load(Ordering::SeqCst) {
                    let _ = tx.send(WorkerEvent::Error(e));
                }
                return;
            }
        }
    }
}

/// Extract and execute `<gridcraft_tool>`, Qwen `<tool_call>`, or standalone fenced JSON tool
/// blocks from an assistant response, returning the remaining human-readable text.
#[cfg(not(target_arch = "wasm32"))]
fn extract_and_run_gridcraft_tools(
    output: &str,
    control_tx: &Option<Sender<ControlRequest>>,
    tx: &Sender<WorkerEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
    turn_ctx: &mut TurnContext,
) -> String {
    let (calls, clean_reply) = crate::ai_tools::extract_tool_invocations(output);
    let (_results, _followup, _summaries) = run_extracted_tool_calls(&calls, control_tx, tx, ctx, cancel, turn_ctx, 4000);
    clean_reply
}

// ============================================================================
// Subprocess & Fast In-Process Local HTTP Helpers
// ============================================================================

/// Parse an `http://host[:port][/path]` URL into `(socket_host_port, host_header, path_and_query)`.
#[cfg(not(target_arch = "wasm32"))]
fn parse_http_url(url: &str) -> Result<(String, String, String), String> {
    let rest = url.strip_prefix("http://").ok_or_else(|| format!("Not a plain http:// URL: {url}"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("Missing host in URL: {url}"));
    }
    let has_port = if authority.starts_with('[') { authority.contains("]:") } else { authority.contains(':') };
    let host_port = if has_port { authority.to_string() } else { format!("{authority}:80") };
    Ok((host_port, authority.to_string(), path.to_string()))
}

/// Decode an HTTP/1.1 `Transfer-Encoding: chunked` body without panicking on partial/malformed inputs.
#[cfg(not(target_arch = "wasm32"))]
fn decode_http_chunked(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len());
    let mut pos = 0usize;
    while pos < data.len() {
        let Some(rel_end) = data[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&data[pos..pos + rel_end]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| format!("Invalid HTTP chunk size `{size_hex}`"))?;
        pos += rel_end + 2;
        if chunk_size == 0 {
            break;
        }
        let end = pos.saturating_add(chunk_size).min(data.len());
        out.extend_from_slice(&data[pos..end]);
        pos = end;
        if data.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

/// Parse a raw HTTP/1.x response into its UTF-8 body string, decoding `chunked` encoding when used.
/// Preserves JSON error payloads on 4xx/5xx so callers can inspect structured provider error messages.
#[cfg(not(target_arch = "wasm32"))]
fn parse_http_response(raw: &[u8]) -> Result<String, String> {
    let (hdr_bytes, body_bytes) = if let Some(idx) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
        (&raw[..idx], &raw[idx + 4..])
    } else if let Some(idx) = raw.windows(2).position(|w| w == b"\n\n") {
        (&raw[..idx], &raw[idx + 2..])
    } else {
        return Err("Incomplete HTTP response from local server".into());
    };

    let hdr_str = String::from_utf8_lossy(hdr_bytes);
    let mut lines = hdr_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status_code: u16 = status_line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if key == "content-length"
                && let Ok(len) = val.parse::<usize>()
            {
                content_length = Some(len);
            }
        }
    }

    let decoded = if is_chunked {
        decode_http_chunked(body_bytes)?
    } else if let Some(len) = content_length {
        body_bytes[..len.min(body_bytes.len())].to_vec()
    } else {
        body_bytes.to_vec()
    };

    let text = String::from_utf8_lossy(&decoded).trim().to_string();
    if status_code >= 400 && !text.starts_with('{') {
        let preview: String = text.chars().take(180).collect();
        return Err(if preview.is_empty() { format!("HTTP {status_code}") } else { format!("HTTP {status_code}: {preview}") });
    }
    Ok(text)
}

/// Pure-Rust, zero-subprocess, zero-tempfile HTTP/1.1 client for local `http://` servers
/// (Ollama, LM Studio, llama.cpp, vLLM). Polls cancellation every 80ms while waiting for tokens.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::disallowed_methods)]
fn local_http_request(
    method: &str,
    url: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&[u8]>,
    cancel: &AtomicBool,
    timeout_secs: u64,
) -> Result<String, String> {
    use std::io::{ErrorKind, Read, Write};
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::{Duration, Instant};

    let (host_port, host_header, path) = parse_http_url(url)?;
    let addrs: Vec<_> = host_port.to_socket_addrs().map_err(|e| format!("Could not resolve `{host_port}`: {e}"))?.collect();
    if addrs.is_empty() {
        return Err(format!("No socket addresses resolved for `{host_port}`"));
    }

    let mut stream_opt = None;
    let mut last_err = String::new();
    for addr in addrs {
        if cancel.load(Ordering::SeqCst) {
            return Err("Task was cancelled.".into());
        }
        match TcpStream::connect_timeout(&addr, Duration::from_secs(3)) {
            Ok(s) => {
                stream_opt = Some(s);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let mut stream = stream_opt.ok_or_else(|| format!("Connection to `{host_port}` failed: {last_err}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(80)));

    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nAccept: application/json\r\n");
    let mut has_content_type = false;
    for (k, v) in extra_headers {
        if k.eq_ignore_ascii_case("content-type") {
            has_content_type = true;
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(bytes) = body {
        if !has_content_type {
            req.push_str("Content-Type: application/json\r\n");
        }
        req.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
    }
    req.push_str("\r\n");

    stream.write_all(req.as_bytes()).map_err(|e| format!("Local HTTP write error: {e}"))?;
    if let Some(bytes) = body {
        stream.write_all(bytes).map_err(|e| format!("Local HTTP body write error: {e}"))?;
    }
    stream.flush().map_err(|e| format!("Local HTTP flush error: {e}"))?;

    let start = Instant::now();
    let max_dur = (timeout_secs > 0).then(|| Duration::from_secs(timeout_secs));
    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 8192];
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err("Task was cancelled.".into());
        }
        if max_dur.is_some_and(|limit| start.elapsed() > limit) {
            return Err(format!("Local HTTP request timed out after {timeout_secs}s."));
        }
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
            Err(e) => {
                if !raw.is_empty() {
                    break;
                }
                return Err(format!("Local HTTP read error: {e}"));
            }
        }
    }

    parse_http_response(&raw)
}

#[cfg(not(target_arch = "wasm32"))]
fn http_post_json(
    url: &str,
    provider: ApiProvider,
    api_key: &str,
    body: &Value,
    cancel: &AtomicBool,
    is_local: bool,
    timeout_secs: u64,
) -> Result<Value, String> {
    let body_bytes = serde_json::to_vec(body).map_err(|e| e.to_string())?;

    // Fast path: plain `http://` (local Ollama / LM Studio / llama.cpp / vLLM) runs directly over
    // a pure-Rust TcpStream with zero subprocess spawning and zero temporary files on disk.
    let out = if url.starts_with("http://") {
        let mut owned_headers: Vec<(&str, String)> = Vec::new();
        if provider == ApiProvider::Anthropic {
            owned_headers.push(("x-api-key", api_key.to_string()));
            owned_headers.push(("anthropic-version", "2023-06-01".to_string()));
        } else if !api_key.is_empty() {
            owned_headers.push(("Authorization", format!("Bearer {api_key}")));
        }
        let header_refs: Vec<(&str, &str)> = owned_headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
        local_http_request("POST", url, &header_refs, Some(&body_bytes), cancel, timeout_secs)?
    } else {
        // HTTPS path: pipe JSON directly via stdin (`--data-binary @-`) — zero temp files on disk!
        let mut args: Vec<String> = vec!["-sS".into()];
        if timeout_secs > 0 {
            args.push("--max-time".into());
            args.push(timeout_secs.to_string());
        }
        args.extend(["-X".into(), "POST".into(), url.to_string(), "-H".into(), "Content-Type: application/json".into()]);

        if provider == ApiProvider::Anthropic {
            args.push("-H".into());
            args.push(format!("x-api-key: {api_key}"));
            args.push("-H".into());
            args.push("anthropic-version: 2023-06-01".into());
        } else if !api_key.is_empty() {
            args.push("-H".into());
            args.push(format!("Authorization: Bearer {api_key}"));
        }

        if provider == ApiProvider::OpenRouter {
            args.push("-H".into());
            args.push("HTTP-Referer: https://github.com/sergioregar/Morbid".into());
            args.push("-H".into());
            args.push("X-Title: GridCraft".into());
        }

        args.push("--data-binary".into());
        args.push("@-".into());

        let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run_process_cancellable_with_stdin(
            curl_bin,
            &arg_refs,
            Some(&body_bytes),
            None,
            cancel,
            is_local,
            if timeout_secs == 0 { 0 } else { timeout_secs.saturating_add(5) },
        )?
    };

    serde_json::from_str::<Value>(&out).map_err(|e| {
        let preview: String = out.chars().take(180).collect();
        format!("Invalid JSON response ({e}): {preview}")
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn configure_no_window(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

#[cfg(not(target_arch = "wasm32"))]
fn kill_process_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let mut tk = std::process::Command::new("taskkill");
        tk.args(["/F", "/T", "/PID", &pid])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        configure_no_window(&mut tk);
        let _ = tk.status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_cli_command(program: &str, args: &[&str], has_stdin: bool, work_dir: Option<&std::path::Path>) -> std::io::Result<std::process::Child> {
    use std::process::{Command, Stdio};

    let make_stdin = || if has_stdin { Stdio::piped() } else { Stdio::null() };

    let mut direct = Command::new(program);
    direct.args(args).stdin(make_stdin()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(dir) = work_dir {
        direct.current_dir(dir);
    }
    configure_no_window(&mut direct);
    match direct.spawn() {
        Ok(child) => Ok(child),
        #[cfg(windows)]
        Err(_) => {
            // Try `<program>.cmd` first on Windows (for npm global scripts like `claude.cmd` and `codex.cmd`)
            let cmd_shim = format!("{program}.cmd");
            let mut shim = Command::new("cmd");
            shim.arg("/c").arg(&cmd_shim).args(args).stdin(make_stdin()).stdout(Stdio::piped()).stderr(Stdio::piped());
            if let Some(dir) = work_dir {
                shim.current_dir(dir);
            }
            configure_no_window(&mut shim);
            shim.spawn()
        }
        #[cfg(not(windows))]
        Err(e) => Err(e),
    }
}

/// Spawn a subprocess, optionally write `stdin_data` to its stdin, read `stdout` and `stderr`
/// concurrently on background threads so OS pipe buffers never deadlock and grandchild processes
/// inheriting pipes never hang `wait_with_output()`.
#[cfg(not(target_arch = "wasm32"))]
// Native-only code: the workspace forbids clock reads on wasm because they trap there.
#[allow(clippy::disallowed_methods)]
fn run_process_cancellable_with_stdin(
    program: &str,
    args: &[&str],
    stdin_data: Option<&[u8]>,
    work_dir: Option<&std::path::Path>,
    cancel: &AtomicBool,
    _is_local: bool,
    timeout_secs: u64,
) -> Result<String, String> {
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    let mut child = spawn_cli_command(program, args, stdin_data.is_some(), work_dir).map_err(|e| format!("Failed to launch `{program}`: {e}"))?;

    if let Some(bytes) = stdin_data
        && let Some(mut sin) = child.stdin.take()
    {
        let data = bytes.to_vec();
        let _ = std::thread::spawn(move || {
            let _ = sin.write_all(&data);
            let _ = sin.flush();
        });
    }

    let stdout_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let stderr_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let stdout_done = Arc::new(AtomicBool::new(false));
    let stderr_done = Arc::new(AtomicBool::new(false));

    if let Some(mut out_pipe) = child.stdout.take() {
        let buf = Arc::clone(&stdout_buf);
        let done = Arc::clone(&stdout_done);
        let _ = std::thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = out_pipe.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if let Ok(mut guard) = buf.lock() {
                    guard.extend_from_slice(&chunk[..n]);
                }
            }
            done.store(true, Ordering::SeqCst);
        });
    } else {
        stdout_done.store(true, Ordering::SeqCst);
    }

    if let Some(mut err_pipe) = child.stderr.take() {
        let buf = Arc::clone(&stderr_buf);
        let done = Arc::clone(&stderr_done);
        let _ = std::thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = err_pipe.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if let Ok(mut guard) = buf.lock() {
                    guard.extend_from_slice(&chunk[..n]);
                }
            }
            done.store(true, Ordering::SeqCst);
        });
    } else {
        stderr_done.store(true, Ordering::SeqCst);
    }

    let start = Instant::now();
    let max_dur = (timeout_secs > 0).then(|| Duration::from_secs(timeout_secs.max(5)));

    loop {
        if cancel.load(Ordering::SeqCst) {
            kill_process_tree(&mut child);
            return Err("Task was cancelled.".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                // Wait up to 200ms for reader threads to drain buffered output, without blocking if a daemon kept the pipe open.
                let drain_start = Instant::now();
                while (!stdout_done.load(Ordering::SeqCst) || !stderr_done.load(Ordering::SeqCst))
                    && drain_start.elapsed() < Duration::from_millis(200)
                {
                    std::thread::sleep(Duration::from_millis(8));
                }
                let stdout = stdout_buf.lock().map(|g| String::from_utf8_lossy(&g).trim().to_string()).unwrap_or_default();
                let stderr = stderr_buf.lock().map(|g| String::from_utf8_lossy(&g).trim().to_string()).unwrap_or_default();

                if status.success() || !stdout.is_empty() {
                    return Ok(if stdout.is_empty() { stderr } else { stdout });
                }
                return Err(if stderr.is_empty() { format!("Process `{program}` exited with status {status}") } else { stderr });
            }
            Ok(None) => {
                if max_dur.is_some_and(|limit| start.elapsed() > limit) {
                    kill_process_tree(&mut child);
                    let partial_out = stdout_buf.lock().map(|g| String::from_utf8_lossy(&g).trim().to_string()).unwrap_or_default();
                    let partial_err = stderr_buf.lock().map(|g| String::from_utf8_lossy(&g).trim().to_string()).unwrap_or_default();
                    if !partial_out.is_empty() && (partial_out.contains("<gridcraft_tool>") || partial_out.contains("<tool_call>")) {
                        return Ok(partial_out);
                    }
                    if !partial_err.is_empty() {
                        return Err(format!("Request timed out after {timeout_secs}s: {partial_err}"));
                    }
                    return Err(format!("Request timed out after {timeout_secs}s waiting for response from `{program}`."));
                }
                let poll_ms = if start.elapsed() < Duration::from_secs(2) { 10 } else { 20 };
                std::thread::sleep(Duration::from_millis(poll_ms));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const VOICE_SCRIPT: &str = r#"import ctypes
import os
import sys
import time
import wave
from ctypes import wintypes

winmm = ctypes.WinDLL("winmm")
WAVE_MAPPER = -1
WAVE_FORMAT_PCM = 1
CALLBACK_NULL = 0


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_void_p),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_void_p),
    ]


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.DWORD),
        ("szPname", wintypes.WCHAR * 32),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
    ]


def list_devices():
    for index in range(winmm.waveInGetNumDevs()):
        caps = WAVEINCAPSW()
        winmm.waveInGetDevCapsW(index, ctypes.byref(caps), ctypes.sizeof(caps))
        print("DEVICE=%d|%s" % (index, caps.szPname))


def record(wav_path, stop_path, device_index, max_seconds=30):
    fmt = WAVEFORMATEX(WAVE_FORMAT_PCM, 1, 16000, 32000, 2, 16, 0)
    handle = ctypes.c_void_p()
    device = WAVE_MAPPER if device_index is None or device_index < 0 else device_index
    result = winmm.waveInOpen(ctypes.byref(handle), device, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
    if result != 0:
        print("ERR=Could not open microphone (waveInOpen code %d)." % result)
        return False
    buffer_size = 16000 * 2 * max_seconds
    buffer = ctypes.create_string_buffer(buffer_size)
    header = WAVEHDR(ctypes.cast(buffer, ctypes.c_char_p), buffer_size, 0, None, 0, 0, None, None)
    winmm.waveInPrepareHeader(handle, ctypes.byref(header), ctypes.sizeof(header))
    winmm.waveInAddBuffer(handle, ctypes.byref(header), ctypes.sizeof(header))
    if winmm.waveInStart(handle) != 0:
        winmm.waveInClose(handle)
        print("ERR=Could not start recording.")
        return False
    started = time.time()
    while time.time() - started < max_seconds:
        if stop_path and os.path.exists(stop_path):
            break
        time.sleep(0.05)
    winmm.waveInStop(handle)
    winmm.waveInReset(handle)
    data = buffer.raw[: header.dwBytesRecorded]
    if len(data) < 3200:
        print("ERR=No audio was recorded. Check the selected microphone.")
        return False
    with wave.open(wav_path, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes(data)
    print("WAV=%s" % wav_path)
    return True


def transcribe(wav_path):
    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except Exception:
        print("ERR=Speech engine not installed. Run `pip install faster-whisper` where Python is installed, then try again.")
        return
    with wave.open(wav_path, "rb") as source:
        frames = source.readframes(source.getnframes())
        rate = source.getframerate()
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    model_name = os.environ.get("GRIDCRAFT_WHISPER_MODEL", "tiny")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio, beam_size=1, vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    print("LANG=%s" % info.language)
    print("TEXT=%s" % text)


def main():
    args = sys.argv[1:]
    if "--list-devices" in args:
        list_devices()
        return
    if "--record" not in args:
        print("ERR=missing --record")
        return
    wav_path = args[args.index("--record") + 1]
    stop_path = None
    if "--stop" in args:
        stop_path = args[args.index("--stop") + 1]
    device_index = None
    if "--device" in args:
        try:
            device_index = int(args[args.index("--device") + 1])
        except ValueError:
            device_index = None
    if not record(wav_path, stop_path, device_index):
        return
    try:
        transcribe(wav_path)
    except Exception as error:
        print("ERR=Speech recognition failed: %s" % error)
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass


main()
"#;

/// Lists the microphone devices Windows exposes (background thread).
#[cfg(not(target_arch = "wasm32"))]
fn run_voice_devices(cancel: &AtomicBool) -> Result<Vec<String>, String> {
    let output = run_voice_script(&["--list-devices".to_string()], cancel, "Microphone list")?;
    parse_voice_devices(&output)
}

/// Records one utterance (until the stop flag file appears or 30 seconds pass) and transcribes it
/// with the local multilingual Whisper model. Returns the detected language and transcript.
#[cfg(not(target_arch = "wasm32"))]
fn run_voice_recognition(
    cancel: &AtomicBool,
    device: Option<usize>,
    wav_path: &std::path::Path,
    stop_path: &std::path::Path,
) -> (String, Result<String, String>) {
    let mut args =
        vec!["--record".to_string(), wav_path.to_string_lossy().to_string(), "--stop".to_string(), stop_path.to_string_lossy().to_string()];
    if let Some(device) = device {
        args.push("--device".to_string());
        args.push(device.to_string());
    }
    match run_voice_script(&args, cancel, "Voice input") {
        Ok(output) => parse_voice_output(&output),
        Err(error) => ("unknown".into(), Err(voice_error_hint(&error))),
    }
}

/// Writes the helper script and runs it with the system Python, returning its stdout.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::disallowed_methods)]
fn run_voice_script(args: &[String], cancel: &AtomicBool, context: &str) -> Result<String, String> {
    let id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let script_path = std::env::temp_dir().join(format!("gridcraft-voice-{id}.py"));
    std::fs::write(&script_path, VOICE_SCRIPT).map_err(|e| format!("{context}: cannot write the speech helper: {e}"))?;
    let script = script_path.to_string_lossy().to_string();
    let mut full_args: Vec<String> = vec![script];
    full_args.extend(args.iter().cloned());
    let arg_refs: Vec<&str> = full_args.iter().map(String::as_str).collect();
    let result = run_process_cancellable_with_stdin("python", &arg_refs, None, None, cancel, true, 900);
    let _ = std::fs::remove_file(&script_path);
    match result {
        Ok(output) => Ok(output),
        Err(error) => Err(format!("{context}: {error}")),
    }
}

/// Parse the helper's stdout (`LANG=`, `TEXT=`, `ERR=` lines) into a transcript.
#[cfg(not(target_arch = "wasm32"))]
fn parse_voice_output(output: &str) -> (String, Result<String, String>) {
    let mut language = String::from("unknown");
    let mut text: Option<String> = None;
    let mut error: Option<String> = None;
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix("LANG=") {
            language = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("TEXT=") {
            let transcript = rest.trim();
            if !transcript.is_empty() {
                text = Some(transcript.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("ERR=") {
            error = Some(rest.trim().to_string());
        }
    }
    if let Some(error) = error {
        return (language, Err(voice_error_hint(&error)));
    }
    match text {
        Some(transcript) => (language, Ok(transcript)),
        None => (language, Err("No speech was recognized. Try again and speak clearly.".into())),
    }
}

/// Parse the helper's `DEVICE=<index>|<name>` lines into device names.
#[cfg(not(target_arch = "wasm32"))]
fn parse_voice_devices(output: &str) -> Result<Vec<String>, String> {
    let mut devices = Vec::new();
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix("DEVICE=") {
            let name = rest.split_once('|').map(|(_, name)| name.trim()).unwrap_or(rest.trim());
            if !name.is_empty() {
                devices.push(name.to_string());
            }
        }
    }
    if devices.is_empty() {
        return Err("No microphone was found. Connect one and press Refresh.".into());
    }
    Ok(devices)
}

/// Appends a voice transcript to whatever the user already typed; it never sends the message.
fn merge_voice_transcript(current: &str, transcript: &str) -> String {
    let transcript = transcript.trim();
    if transcript.is_empty() {
        return current.to_string();
    }
    if current.trim().is_empty() {
        return transcript.to_string();
    }
    let mut merged = current.trim_end().to_string();
    merged.push(' ');
    merged.push_str(transcript);
    merged
}

/// User-facing guidance for the common speech-engine failures.
#[cfg(not(target_arch = "wasm32"))]
fn voice_error_hint(message: &str) -> String {
    let low = message.to_ascii_lowercase();
    if low.contains("no module named 'faster_whisper'") || low.contains("speech engine not installed") {
        return "The local Whisper speech engine is not installed. Run `pip install faster-whisper` in the Python environment, then try again."
            .into();
    }
    if low.contains("failed to launch `python`") || low.contains("cannot find the file") && low.contains("python") {
        return "Python was not found. Install Python (with faster-whisper) or put it on PATH, then try again.".into();
    }
    if low.contains("no microphone") {
        return "No microphone was found. Connect a microphone, choose it in the Mic list, and try again.".into();
    }
    if low.contains("no speech") || low.contains("no audio") {
        return "No speech was recognized. Try again, speak clearly, and pause when finished.".into();
    }
    format!("Voice input failed: {message}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_model_filter_drops_non_chat_endpoints_and_duplicates() {
        let ids = vec![
            "deepseek-chat".to_string(),
            "text-embedding-3-large".to_string(),
            "whisper-1".to_string(),
            "tts-1".to_string(),
            "omni-moderation-latest".to_string(),
            "deepseek-reasoner".to_string(),
            "deepseek-chat".to_string(),
            "  ".to_string(),
        ];
        let kept = filter_chat_models(ids);
        assert_eq!(kept, vec!["deepseek-chat".to_string(), "deepseek-reasoner".to_string()]);
    }

    #[test]
    fn merge_prefers_the_provider_order_and_appends_candidates() {
        let listed = vec!["deepseek-reasoner".to_string(), "deepseek-chat".to_string()];
        let merged = merge_api_models(listed, &["deepseek-chat", "deepseek-flash"]);
        assert_eq!(merged, vec!["deepseek-reasoner", "deepseek-chat", "deepseek-flash"]);
    }

    #[test]
    fn candidate_order_tries_the_users_pick_then_discovered_then_defaults() {
        let discovered = vec!["deepseek-chat".to_string(), "deepseek-reasoner".to_string()];
        let order = build_api_candidate_order(Some("deepseek-reasoner"), &discovered, &["deepseek-chat", "deepseek-flash"]);
        assert_eq!(order, vec!["deepseek-reasoner", "deepseek-chat", "deepseek-flash"]);

        let no_pick = build_api_candidate_order(None, &[], &["deepseek-chat"]);
        assert_eq!(no_pick, vec!["deepseek-chat"]);

        let blank_pick = build_api_candidate_order(Some("   "), &[], &["a", "b"]);
        assert_eq!(blank_pick, vec!["a", "b"]);
    }

    #[test]
    fn deepseek_offers_the_public_chat_models_before_the_builtin_ones() {
        let candidates = ApiProvider::DeepSeek.candidate_models();
        assert_eq!(candidates.first(), Some(&"deepseek-chat"));
        assert!(candidates.contains(&"deepseek-reasoner"));
    }

    #[test]
    fn provider_names_parse_for_control_channel_and_tests() {
        assert_eq!(ApiProvider::from_str_name("deepseek"), Some(ApiProvider::DeepSeek));
        assert_eq!(ApiProvider::from_str_name("DeepSeek"), Some(ApiProvider::DeepSeek));
        assert_eq!(ApiProvider::from_str_name(" openai "), Some(ApiProvider::OpenAI));
        assert_eq!(ApiProvider::from_str_name("claude"), Some(ApiProvider::Anthropic));
        assert_eq!(ApiProvider::from_str_name("gemini"), Some(ApiProvider::Gemini));
        assert_eq!(ApiProvider::from_str_name("openrouter"), Some(ApiProvider::OpenRouter));
        assert_eq!(ApiProvider::from_str_name("custom"), Some(ApiProvider::Custom));
        assert_eq!(ApiProvider::from_str_name(""), None);
        assert_eq!(ApiProvider::from_str_name("brand-new-provider"), None);
    }

    #[test]
    fn switching_provider_resets_the_model_dropdown_to_its_candidates() {
        let mut state = AiAgentState::default();
        state.api_models.clear();
        state.set_provider(ApiProvider::DeepSeek);
        assert_eq!(state.model, "deepseek-chat");
        assert_eq!(state.api_models.first().map(String::as_str), Some("deepseek-chat"));
        assert!(state.api_models.contains(&"deepseek-reasoner".to_string()));
        state.select_api_model("deepseek-reasoner");
        assert_eq!(state.model, "deepseek-reasoner");
    }

    #[test]
    fn ai_chat_sessions_are_per_document() {
        let mut state = AiAgentState::default();
        state.use_document_session(11);
        state.messages.push(ChatEntry::User("hello file one".into()));
        state.chat_input = "draft one".into();
        // Opening/creating another file starts a fresh History and input draft.
        state.use_document_session(22);
        assert!(state.messages.is_empty());
        assert!(state.chat_input.is_empty());
        state.messages.push(ChatEntry::Assistant("reply file two".into()));
        // Switching back restores the earlier file's own conversation.
        state.use_document_session(11);
        assert_eq!(state.messages.len(), 1);
        assert!(matches!(&state.messages[0], ChatEntry::User(text) if text == "hello file one"));
        assert_eq!(state.chat_input, "draft one");
        state.use_document_session(22);
        assert!(matches!(&state.messages[0], ChatEntry::Assistant(text) if text == "reply file two"));
    }

    #[test]
    fn switching_files_stops_a_running_turn_and_parks_its_history() {
        let mut state = AiAgentState::default();
        state.use_document_session(1);
        state.messages.push(ChatEntry::User("task for file one".into()));
        state.running = true;
        state.use_document_session(2);
        assert!(!state.running);
        assert!(state.cancel_flag.load(Ordering::SeqCst));
        assert!(state.messages.is_empty(), "the new file starts with no old messages");
        state.use_document_session(1);
        assert_eq!(state.messages.len(), 2);
        assert!(matches!(state.messages.last(), Some(ChatEntry::System(text)) if text.contains("file changed")));
    }

    #[test]
    fn closed_documents_drop_their_parked_sessions() {
        let mut state = AiAgentState::default();
        state.use_document_session(1);
        state.messages.push(ChatEntry::User("one".into()));
        state.use_document_session(2);
        state.messages.push(ChatEntry::User("two".into()));
        state.retain_document_sessions(&[2]);
        state.use_document_session(1);
        assert!(state.messages.is_empty(), "the closed file's session was forgotten");
    }
    #[test]
    fn voice_script_output_parses_language_and_transcript() {
        let (language, result) = parse_voice_output("LANG=en\nTEXT=make a sales report");
        assert_eq!(language, "en");
        assert!(matches!(result, Ok(text) if text == "make a sales report"));

        let (_, missing_engine) = parse_voice_output("ERR=Speech engine not installed. Run `pip install faster-whisper`");
        let message = match missing_engine {
            Err(message) => message,
            Ok(_) => String::new(),
        };
        assert!(message.contains("pip install faster-whisper"), "unexpected hint: {message}");

        let (_, no_speech) = parse_voice_output("LANG=en\nERR=No speech was recognized");
        assert!(no_speech.is_err());
    }

    #[test]
    fn microphone_list_parses_device_names() {
        let devices = match parse_voice_devices("DEVICE=0|Microphone (Realtek(R) Audio\nDEVICE=1|USB Microphone") {
            Ok(devices) => devices,
            Err(error) => panic!("device list failed: {error}"),
        };
        assert_eq!(devices, vec!["Microphone (Realtek(R) Audio".to_string(), "USB Microphone".to_string()]);
        assert!(parse_voice_devices("").is_err());
    }

    #[test]
    fn voice_transcript_appends_to_the_input_without_sending() {
        // Voice only fills the textbox: this helper never sends anything.
        assert_eq!(merge_voice_transcript("", "  make a report  "), "make a report");
        assert_eq!(merge_voice_transcript("make", "a sales report"), "make a sales report");
        assert_eq!(merge_voice_transcript("draft  ", "add a total"), "draft add a total");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn local_http_parses_urls_chunked_bodies_and_json_errors() {
        assert_eq!(
            parse_http_url("http://127.0.0.1:11434/v1/chat/completions"),
            Ok(("127.0.0.1:11434".into(), "127.0.0.1:11434".into(), "/v1/chat/completions".into()))
        );
        assert_eq!(parse_http_url("http://localhost"), Ok(("localhost:80".into(), "localhost".into(), "/".into())));
        assert_eq!(parse_http_url("http://[::1]:11434/api/tags"), Ok(("[::1]:11434".into(), "[::1]:11434".into(), "/api/tags".into())));

        let chunked_resp = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n9\r\n{\"ok\":tru\r\n2\r\ne}\r\n0\r\n\r\n";
        assert_eq!(parse_http_response(chunked_resp), Ok("{\"ok\":true}".into()));

        // 400 JSON error body is preserved so the loop can inspect `error.message` and retry without native tools.
        let err_json = b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\r\n{\"error\":{\"message\":\"does not support tools\"}}";
        assert_eq!(parse_http_response(err_json), Ok("{\"error\":{\"message\":\"does not support tools\"}}".into()));

        let err_plain = b"HTTP/1.1 502 Bad Gateway\r\n\r\nupstream down";
        assert!(parse_http_response(err_plain).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn terminal_stream_helpers_parse_effort_ndjson_and_incremental_tool_blocks() {
        assert_eq!(cli_effort_for_model("gemini-3.8-flash-low"), "low");
        assert_eq!(cli_effort_for_model("sonnet"), "low");
        assert_eq!(cli_effort_for_model("gemini-4-carbon-medium"), "medium");
        assert_eq!(cli_effort_for_model("gemini-4-neon-high"), "high");
        assert_eq!(cli_effort_for_model("gemini-4-neon-xhigh"), "xhigh");

        assert_eq!(parse_agy_stream_line(r#"{"event":"init","init":{"model":"gemini-3.8-flash-low"}}"#), Some(AgyStreamEvent::Init));
        assert_eq!(
            parse_agy_stream_line(r#"{"event":"step_update","step_update":{"text_delta":"<gridcraft_tool>"}}"#),
            Some(AgyStreamEvent::TextDelta("<gridcraft_tool>".into()))
        );
        assert_eq!(
            parse_agy_stream_line(r#"{"event":"result","result":{"status":"SUCCESS","response":"Done.","error":""}}"#),
            Some(AgyStreamEvent::Result { status: "SUCCESS".into(), response: "Done.".into(), error: String::new() })
        );

        // Incremental streaming across partial chunk boundaries + compound 2-tool response.
        let mut buf = String::from("Working: <gridcraft_tool>{\"name\":\"sort_range\",\"arg");
        let mut consumed = 0usize;
        assert!(extract_complete_streaming_tool_blocks(&buf, &mut consumed).is_empty());
        assert_eq!(consumed, 0);

        buf.push_str("uments\":{\"column\":\"Total\",\"order\":\"desc\"}}</gridcraft_tool>\n<tool_call>{\"name\":\"insert_chart\"");
        let first = extract_complete_streaming_tool_blocks(&buf, &mut consumed);
        assert_eq!(first.len(), 1);
        assert!(first[0].contains("sort_range"));

        buf.push_str(",\"arguments\":{\"type\":\"column\"}}</tool_call> Done.");
        let second = extract_complete_streaming_tool_blocks(&buf, &mut consumed);
        assert_eq!(second.len(), 1);
        assert!(second[0].contains("insert_chart"));

        // Terminal prompt stays lean for focused intents and never leaks a local control port.
        let prompt = build_terminal_prompt(
            "=== LIVE GRID & TABLE CONTEXT ===\nSheet: \"Sales\"",
            crate::ai_tools::UserIntent::SortData,
            "INTENT: Sort active data.",
            "Urutkan dari Total terbesar dan buatkan grafik kolom",
            true,
            true,
            true,
            &[],
        );
        assert!(!prompt.contains("127.0.0.1"));
        assert!(prompt.contains("emit ALL required"));
        assert!(prompt.len() < 3500, "Turn-1 focused terminal prompt should stay compact, got {} chars", prompt.len());

        let followup = build_terminal_followup_prompt(
            "=== LIVE GRID & TABLE CONTEXT ===\nSheet: \"Sales\"",
            crate::ai_tools::UserIntent::ChartVisual,
            "INTENT: Create chart.",
            "Buatkan grafik pie",
            true,
            true,
            &[],
        );
        assert!(followup.len() < prompt.len() / 2, "Warm follow-up prompt should be less than half of Turn 1");

        // Parameter-alias resilience verified against live Flash responses.
        let sort_a = json!({"column": "Total", "ascending": false});
        assert!(sort_order_is_descending(sort_a.as_object().unwrap()));
        let sort_b = json!({"column": "Total", "order": "descending"});
        assert!(sort_order_is_descending(sort_b.as_object().unwrap()));
        let sort_c = json!({"column": "Total", "ascending": true});
        assert!(!sort_order_is_descending(sort_c.as_object().unwrap()));

        let filt_a = json!({"column": "Category", "criteria": "Electronics"});
        assert_eq!(extract_filter_values(filt_a.as_object().unwrap()), Some(json!(["Electronics"])));
        let filt_b = json!({"column": "Category", "values": ["Electronics", "Audio"]});
        assert_eq!(extract_filter_values(filt_b.as_object().unwrap()), Some(json!(["Electronics", "Audio"])));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn chat_enter_submits_prompt_and_keeps_focus_in_input() {
        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());
        app.grid.pane = Some("aiAgent".into());
        app.ai_agent.mode = AgentMode::Ollama;
        app.ai_agent.ollama_status = ConnStatus::Connected("local-test".into());
        app.ai_agent.ollama_url = "http://127.0.0.1:1".into();
        app.ai_agent.ollama_model = "test-slm".into();

        let mut h = egui_kittest::Harness::builder().with_size(vec2(1200.0, 800.0)).build_ui_state(
            |ui, app: &mut SheetApp| {
                let ctx = ui.ctx().clone();
                app.logic(&ctx);
                app.ui(ui);
            },
            app,
        );
        h.run_steps(3);

        let input_id = egui::Id::unique(CHAT_INPUT_ID);
        h.ctx.memory_mut(|m| m.request_focus(input_id));
        h.run_steps(2);
        assert_eq!(h.ctx.memory(|m| m.focused()), Some(input_id), "chat input must start focused");

        h.input_mut().events.push(egui::Event::Text("Tambah 5 produk".into()));
        h.run_steps(2);
        assert_eq!(h.state().ai_agent.chat_input, "Tambah 5 produk");

        h.key_press(egui::Key::Enter);
        h.run_steps(2);

        assert!(h.state().ai_agent.chat_input.is_empty(), "Enter must clear and submit chat input");
        assert!(
            h.state().ai_agent.messages.iter().any(|m| matches!(m, ChatEntry::User(s) if s == "Tambah 5 produk")),
            "Enter must submit the user message to chat history"
        );
        assert_eq!(h.ctx.memory(|m| m.focused()), Some(input_id), "focus must stay in the AI chat input after Enter");
        assert_eq!(
            h.state().session.active().map(|d| d.selection.active),
            Some(CellRef::new(0, 0)),
            "grid must not consume Enter or move active cell away from A1"
        );

        // Continuing to type immediately goes into the chat box, not into cell A1.
        h.input_mut().events.push(egui::Event::Text("lagi".into()));
        h.run_steps(2);
        assert_eq!(h.state().ai_agent.chat_input, "lagi");
        assert!(h.state().editor.is_none(), "typing after Enter must stay in chat, not open cell editor");

        h.state_mut().ai_agent.cancel_task();
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn reconcile_table_styles_clears_stale_total_bold_when_appending_products() {
        use gridcraft_engine::model::{BorderLine, BorderStyle, Color, Fill, NumFmt, Style};

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        // Build a 10-product table on A4:D15 (Row 4 Header, Rows 5..14 Products 1..10, Row 15 TOTAL).
        let mut initial_rows = vec![json!(["Product", "Qty", "Price", "Total"])];
        for i in 1..=10u32 {
            let row_1 = i + 4;
            initial_rows.push(json!([format!("Product {i}"), i, 100 * i, format!("=B{row_1}*C{row_1}")]));
        }
        initial_rows.push(json!(["TOTAL", "=SUM(B5:B14)", "", "=SUM(D5:D14)"]));
        assert!(app.run("range.setValues", json!({"range": "A4:D15", "values": initial_rows})).is_ok());
        assert!(app.run("data.filter", json!({"range": "A4:D14"})).is_ok());

        // Apply custom header green fill (#D9EAD3), data formats & row height, cell C7 highlight (#F4CCCC),
        // and bold + top-thin/bottom-double + custom yellow fill (#FFF2CC) on Row 15 TOTAL.
        let green = Color::from_hex("#D9EAD3").unwrap();
        let yellow = Color::from_hex("#FFF2CC").unwrap();
        let red = Color::from_hex("#F4CCCC").unwrap();
        {
            let doc = app.session.doc_mut().unwrap();
            let wb = Arc::make_mut(&mut doc.wb);
            let mut hdr_style = Style::default();
            hdr_style.font.bold = true;
            hdr_style.fill = Fill::solid(green);
            let hdr_id = wb.styles.intern(hdr_style);

            let data_text_id = wb.styles.intern(Style::default());
            let qty_style = Style { num_fmt: NumFmt::new("#,##0"), ..Default::default() };
            let qty_id = wb.styles.intern(qty_style);
            let money_style = Style { num_fmt: NumFmt::new("$#,##0"), ..Default::default() };
            let money_id = wb.styles.intern(money_style.clone());
            let mut red_money = money_style.clone();
            red_money.fill = Fill::solid(red);
            let red_id = wb.styles.intern(red_money);

            let mut tot_text = Style::default();
            tot_text.font.bold = true;
            tot_text.fill = Fill::solid(yellow);
            tot_text.borders.top = BorderLine::thin();
            tot_text.borders.bottom = BorderLine { style: BorderStyle::Double, color: Color::Auto };
            let tot_text_id = wb.styles.intern(tot_text.clone());

            let mut tot_money = tot_text;
            tot_money.num_fmt = NumFmt::new("$#,##0");
            let tot_money_id = wb.styles.intern(tot_money);

            let sh = wb.sheet_mut(0).unwrap();
            for c in 0..4 {
                let mut cell = sh.cell(CellRef::new(3, c)).cloned().unwrap_or_default();
                cell.style = hdr_id;
                sh.set_cell(CellRef::new(3, c), cell);
            }
            for r in 4..14 {
                for (c, sid) in [(0, data_text_id), (1, qty_id), (2, money_id), (3, money_id)] {
                    let mut cell = sh.cell(CellRef::new(r, c)).cloned().unwrap_or_default();
                    cell.style = if r == 6 && c == 2 { red_id } else { sid };
                    sh.set_cell(CellRef::new(r, c), cell);
                }
                sh.rows.entry(r).or_default().size = Some(25.33);
            }
            for (c, sid) in [(0, tot_text_id), (1, tot_text_id), (2, tot_text_id), (3, tot_money_id)] {
                let mut cell = sh.cell(CellRef::new(14, c)).cloned().unwrap_or_default();
                cell.style = sid;
                sh.set_cell(CellRef::new(14, c), cell);
            }
            sh.rows.entry(14).or_default().size = Some(32.0);
        }

        // Capture pre-turn blueprint just like every AI turn does.
        let _ = handle_ai_custom_control(&mut app, "ai.capture_blueprint", &json!({}));

        // Append 5 more products (Products 11..15 at Rows 15..19) and move TOTAL to Row 20.
        let mut append_rows = Vec::new();
        for i in 11..=15u32 {
            let row_1 = i + 4;
            append_rows.push(json!([format!("Product {i}"), i, 100 * i, format!("=B{row_1}*C{row_1}")]));
        }
        append_rows.push(json!(["TOTAL", "=SUM(B5:B19)", "", "=SUM(D5:D19)"]));
        assert!(app.run("range.setValues", json!({"range": "A15:D20", "values": append_rows})).is_ok());

        // Before reconciling, Row 15 (Product 11) still has the stale TOTAL bold + double border!
        {
            let doc = app.session.doc().unwrap();
            let sh = doc.wb.sheet(0).unwrap();
            let stale = doc.wb.styles.get(sh.style_id(CellRef::new(14, 0)));
            assert!(stale.font.bold, "pre-condition: overwritten Row 15 starts with stale bold");
            assert_eq!(stale.borders.bottom.style, BorderStyle::Double);
        }

        // Run style reconciliation.
        let reply = handle_ai_custom_control(&mut app, "ai.reconcile_table_styles", &json!({"range": "A15:D20"})).unwrap();
        assert_eq!(reply.get("ok").and_then(Value::as_bool), Some(true));

        let doc = app.session.doc().unwrap();
        let sh = doc.wb.sheet(0).unwrap();

        // 1. Header Row 4 keeps its custom green fill and bold.
        let hdr = doc.wb.styles.get(sh.style_id(CellRef::new(3, 0)));
        assert!(hdr.font.bold);
        assert_eq!(hdr.fill, Fill::solid(green));

        // 2. Untouched highlighted cell C7 (Product 3 Price) keeps its custom red fill.
        let c7 = doc.wb.styles.get(sh.style_id(CellRef::new(6, 2)));
        assert_eq!(c7.fill, Fill::solid(red));

        // 3. Row 15 (Product 11, old TOTAL row) is NO LONGER bold, has no double border, no yellow fill,
        //    inherited `$#,##0` on column D, and restored normal data row height.
        let p11_a = doc.wb.styles.get(sh.style_id(CellRef::new(14, 0)));
        let p11_d = doc.wb.styles.get(sh.style_id(CellRef::new(14, 3)));
        assert!(!p11_a.font.bold, "Product 11 col A must no longer be bold");
        assert!(!p11_d.font.bold, "Product 11 col D must no longer be bold");
        assert_eq!(p11_a.borders.bottom.style, BorderStyle::None, "stale double border must be cleared");
        assert_eq!(p11_a.fill, Fill::default(), "stale TOTAL fill must be cleared from Product 11");
        assert_eq!(p11_d.num_fmt.as_str(), "$#,##0", "Product 11 col D must keep currency format");
        assert_eq!(sh.rows.get(&14).and_then(|i| i.size), Some(25.33));

        // 4. Rows 16..19 (Products 12..15) inherit regular data style + `$#,##0` + data height.
        for r in 15..19 {
            let st_a = doc.wb.styles.get(sh.style_id(CellRef::new(r, 0)));
            let st_d = doc.wb.styles.get(sh.style_id(CellRef::new(r, 3)));
            assert!(!st_a.font.bold);
            assert_eq!(st_d.num_fmt.as_str(), "$#,##0");
            assert_eq!(sh.rows.get(&r).and_then(|i| i.size), Some(25.33));
        }

        // 5. Row 20 (new TOTAL) gets bold + top thin + bottom double + preserved yellow fill + `$#,##0` + 32px height.
        let tot_a = doc.wb.styles.get(sh.style_id(CellRef::new(19, 0)));
        let tot_d = doc.wb.styles.get(sh.style_id(CellRef::new(19, 3)));
        assert!(tot_a.font.bold, "new TOTAL col A must be bold");
        assert!(tot_d.font.bold, "new TOTAL col D must be bold");
        assert_eq!(tot_a.borders.top.style, BorderStyle::Thin);
        assert_eq!(tot_a.borders.bottom.style, BorderStyle::Double);
        assert_eq!(tot_a.fill, Fill::solid(yellow), "custom TOTAL fill must move to new TOTAL row");
        assert_eq!(tot_d.num_fmt.as_str(), "$#,##0");
        assert_eq!(sh.rows.get(&19).and_then(|i| i.size), Some(32.0));

        // 6. AutoFilter extended from A4:D14 to A4:D19 (all 15 products, excluding TOTAL row).
        assert_eq!(sh.autofilter.as_ref().map(|af| af.range.a1()), Some("A4:D19".to_string()));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn reconcile_table_styles_handles_plain_bold_only_total_row() {
        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());
        let mut rows = Vec::new();
        for i in 1..=10u32 {
            rows.push(json!([format!("Product {i}"), i * 10]));
        }
        rows.push(json!(["TOTAL", "=SUM(B1:B10)"]));
        assert!(app.run("range.setValues", json!({"range": "A1:B11", "values": rows})).is_ok());
        assert!(app.run("home.bold", json!({"range": "A11:B11", "on": true})).is_ok());

        let _ = handle_ai_custom_control(&mut app, "ai.capture_blueprint", &json!({}));

        let mut more = Vec::new();
        for i in 11..=15u32 {
            more.push(json!([format!("Product {i}"), i * 10]));
        }
        more.push(json!(["TOTAL", "=SUM(B1:B15)"]));
        assert!(app.run("range.setValues", json!({"range": "A11:B16", "values": more})).is_ok());
        let _ = handle_ai_custom_control(&mut app, "ai.reconcile_table_styles", &json!({"range": "A11:B16"}));

        let doc = app.session.doc().unwrap();
        let sh = doc.wb.sheet(0).unwrap();
        assert!(!doc.wb.styles.get(sh.style_id(CellRef::new(10, 0))).font.bold, "Product 11 must not stay bold");
        assert!(!doc.wb.styles.get(sh.style_id(CellRef::new(10, 1))).font.bold, "Product 11 value must not stay bold");
        assert!(doc.wb.styles.get(sh.style_id(CellRef::new(15, 0))).font.bold, "new TOTAL at row 16 must be bold");
        assert!(doc.wb.styles.get(sh.style_id(CellRef::new(15, 1))).font.bold, "new TOTAL value at row 16 must be bold");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn error_log_persists_to_txt_round_trips_and_toggles_log_error_view() {
        let tmp_path = std::env::temp_dir().join(format!("gridcraft_ai_errlog_test_{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&tmp_path);

        let entry = AiErrorLogEntry {
            timestamp: "2026-11-24 18:24:10".into(),
            sheet: "Sheet2".into(),
            backend: "agy · gemini-4-hydrogen-low".into(),
            prompt: "Hilangkan table kedua".into(),
            failed_steps: vec!["layout_sheet: the range `F4:H10` is empty; write data first".into()],
            reason: "Table 2 was already cleared, so calling layout_sheet on the deleted range failed because no cells remained there.".into(),
        };
        assert!(append_error_log_to_file(&tmp_path, &entry).is_ok());

        let raw_txt = std::fs::read_to_string(&tmp_path).unwrap();
        assert!(raw_txt.contains("Prompt    : Hilangkan table kedua"));
        assert!(raw_txt.contains("LLM Reason:"));
        assert!(raw_txt.contains("Table 2 was already cleared"));

        let loaded = load_error_logs_from_file(&tmp_path);
        assert_eq!(loaded, vec![entry.clone()]);

        assert!(clear_error_log_file(&tmp_path).is_ok());
        assert!(load_error_logs_from_file(&tmp_path).is_empty());
        let _ = std::fs::remove_file(&tmp_path);

        // Verify the dedicated `LogError` UI button toggles the error log view inside the AI Agent pane.
        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());
        app.grid.pane = Some("aiAgent".into());
        app.ai_agent.error_logs_loaded = true;
        app.ai_agent.error_logs.push(entry);

        let mut h = egui_kittest::Harness::builder().with_size(vec2(1200.0, 800.0)).build_ui_state(
            |ui, app: &mut SheetApp| {
                let ctx = ui.ctx().clone();
                app.logic(&ctx);
                app.ui(ui);
            },
            app,
        );
        h.run_steps(3);
        assert!(!h.state().ai_agent.show_error_log);
        h.state_mut().ai_agent.show_error_log = true;
        h.run_steps(2);
        assert!(h.state().ai_agent.show_error_log);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn tool_errors_route_to_log_error_with_unread_ping_and_stay_out_of_chat() {
        use egui_kittest::kittest::Queryable;

        let tmp_path = std::env::temp_dir().join(format!("gridcraft_ai_errlog_ping_test_{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&tmp_path);

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());
        app.grid.pane = Some("aiAgent".into());
        app.ai_agent.error_logs_loaded = true;
        app.ai_agent.error_log_path_override = Some(tmp_path.clone());
        app.ai_agent.last_user_prompt = "Buatkan filter untuk setiap kategori".into();
        app.ai_agent.last_prompt_sheet = "WorldCupMatches".into();
        app.ai_agent.last_prompt_backend = "agy · gemini-4-hydrogen-low".into();

        // 1. Self-recovered tool error (exact user screenshot scenario):
        //    `data_tools (auto_filter)` fails, then `list_commands` + `data.filter` succeed.
        let (tx, rx) = channel();
        app.ai_agent.worker_rx = Some(rx);
        app.ai_agent.running = true;
        let _ = tx.send(WorkerEvent::ToolStart { name: "data_tools".into(), args: "Running data_tools (auto_filter)…".into() });
        let _ = tx.send(WorkerEvent::ToolDone {
            name: "data_tools".into(),
            summary: "Failed: unknown action `auto_filter` for `data_tools`".into(),
            is_error: true,
        });
        let _ = tx.send(WorkerEvent::ToolStart { name: "list_commands".into(), args: "Searching commands…".into() });
        let _ = tx.send(WorkerEvent::ToolDone { name: "list_commands".into(), summary: "Searched commands".into(), is_error: false });
        let _ = tx.send(WorkerEvent::ToolStart { name: "execute_command".into(), args: "Running command data.filter…".into() });
        let _ = tx.send(WorkerEvent::ToolDone {
            name: "execute_command".into(),
            summary: "Command data.filter finished".into(),
            is_error: false,
        });
        let _ = tx.send(WorkerEvent::AssistantReply("Filter otomatis telah diaktifkan.".into()));
        let _ = tx.send(WorkerEvent::Finished);

        let ctx = egui::Context::default();
        app.ai_agent.poll(&ctx);

        // Chat transcript must contain ZERO error messages and NO error banner above chat!
        assert!(app.ai_agent.error_notification.is_none(), "tool errors must not spam top banner");
        assert!(
            !app.ai_agent.messages.iter().any(|m| matches!(m, ChatEntry::ToolCall { is_error: true, .. })),
            "chat must not contain error tool rows: {:?}",
            app.ai_agent.messages
        );
        assert!(
            !app.ai_agent.messages.iter().any(|m| match m {
                ChatEntry::ToolCall { summary, .. } | ChatEntry::Assistant(summary) | ChatEntry::System(summary) =>
                    summary.contains("auto_filter") || summary.contains("Failed:"),
                ChatEntry::User(_) => false,
            }),
            "chat must not show failed tool text: {:?}",
            app.ai_agent.messages
        );
        assert!(app.ai_agent.messages.iter().any(|m| matches!(m, ChatEntry::ToolCall { summary, is_error: false, .. } if summary == "Searched commands")));
        assert!(app.ai_agent.messages.iter().any(|m| matches!(m, ChatEntry::Assistant(s) if s.contains("Filter otomatis"))));

        // Error must be logged in `LogError` (and persisted to `.txt`) with unread red ping count = 1!
        assert_eq!(app.ai_agent.error_logs.len(), 1);
        assert_eq!(app.ai_agent.unread_error_count, 1, "LogError must trigger unread red notification ping");
        assert!(app.ai_agent.error_logs[0].failed_steps[0].contains("data_tools: unknown action `auto_filter`"));
        let txt = std::fs::read_to_string(&tmp_path).unwrap_or_default();
        assert!(txt.contains("unknown action `auto_filter`"), "recovered tool error must be persisted in .txt: {txt}");

        // 2. Unrecovered tool error followed by `TaskErrorLogged` merges cleanly into 1 deduplicated entry.
        app.ai_agent.last_user_prompt = "Hapus tabel yang kosong".into();
        let (tx2, rx2) = channel();
        app.ai_agent.worker_rx = Some(rx2);
        app.ai_agent.running = true;
        let _ = tx2.send(WorkerEvent::ToolStart { name: "layout_sheet".into(), args: "Applying layout…".into() });
        let _ = tx2.send(WorkerEvent::ToolDone { name: "layout_sheet".into(), summary: "Failed: range is empty".into(), is_error: true });
        let _ = tx2.send(WorkerEvent::TaskErrorLogged(AiErrorLogEntry {
            timestamp: "2026-11-24 22:30:00".into(),
            sheet: "WorldCupMatches".into(),
            backend: "agy · gemini-4-hydrogen-low".into(),
            prompt: "Hapus tabel yang kosong".into(),
            failed_steps: vec!["layout_sheet: range is empty".into()],
            reason: "The target range had no cells left to format.".into(),
        }));
        let _ = tx2.send(WorkerEvent::Finished);
        app.ai_agent.poll(&ctx);

        assert_eq!(app.ai_agent.error_logs.len(), 2, "preliminary tool error + TaskErrorLogged must merge into 1 entry per turn");
        assert_eq!(app.ai_agent.error_logs[1].reason, "The target range had no cells left to format.");
        assert_eq!(app.ai_agent.unread_error_count, 2);

        // 3. Render pane with red ping badge active, then open LogError -> unread ping clears to 0!
        app.ai_agent.cli_status = ConnStatus::Connected("agy (gemini-4-hydrogen-low)".into());
        app.ai_agent.active_chat_backend = AgentMode::Terminal;
        app.ai_agent.config_expanded = false;
        let mut h = egui_kittest::Harness::builder().with_size(vec2(1200.0, 800.0)).build_ui_state(
            |ui, app: &mut SheetApp| {
                let ctx = ui.ctx().clone();
                app.logic(&ctx);
                app.ui(ui);
            },
            app,
        );
        h.run_steps(3);
        assert_eq!(h.state().ai_agent.unread_error_count, 2);
        let _ = h.get_by_label("LogError, 2 unread errors");

        h.get_by_label("LogError, 2 unread errors").click();
        h.run_steps(2);
        assert!(h.state().ai_agent.show_error_log);
        assert_eq!(h.state().ai_agent.unread_error_count, 0, "opening LogError must clear the unread red ping");

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn sheet_switch_and_rename_tracking_notifies_ai_agent() {
        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());
        assert!(app.run("home.insertSheet", json!({"name": "Sheet2"})).is_ok());
        assert!(app.run("sheet.activate", json!({"sheet": "Sheet1"})).is_ok());

        // Initial sync establishes baseline sheet UIDs & names without emitting spurious events.
        let wb0 = app.session.active().unwrap().wb.clone();
        app.ai_agent.sync_sheet_state(&wb0);
        assert!(app.ai_agent.pending_sheet_events.is_empty());

        // Rename `Sheet1` -> `Penjualan`, then switch active sheet to `Sheet2`.
        assert!(app.run("sheet.rename", json!({"sheet": "Sheet1", "name": "Penjualan"})).is_ok());
        let wb1 = app.session.active().unwrap().wb.clone();
        app.ai_agent.sync_sheet_state(&wb1);

        assert!(app.run("sheet.activate", json!({"sheet": "Sheet2"})).is_ok());
        let wb2 = app.session.active().unwrap().wb.clone();
        app.ai_agent.sync_sheet_state(&wb2);

        let banner = format_sheet_events_banner(&app.ai_agent.pending_sheet_events, "Sheet2");
        assert!(banner.contains("renamed to \"Penjualan\""), "banner must report sheet rename: {banner}");
        assert!(banner.contains("switched active sheet from \"Penjualan\" to \"Sheet2\""), "banner must report sheet switch: {banner}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn detect_2d_side_by_side_tables_and_copy_only_selected_table_across_sheets() {
        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        assert!(app.run("sheet.rename", json!({"sheet": "Sheet1", "name": "Penjualan"})).is_ok());
        assert!(app.run("home.insertSheet", json!({"name": "Sheet2"})).is_ok());
        assert!(app.run("sheet.activate", json!({"sheet": "Penjualan"})).is_ok());

        // Table 1 on A4:C7 (blank column D separates it from Table 2 on E4:G7!).
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "A4:C7",
                    "values": [
                        ["Product", "Qty", "Total"],
                        ["Laptop", 2, 2000],
                        ["Mouse", 5, 250],
                        ["TOTAL", "=SUM(B5:B6)", "=SUM(C5:C6)"]
                    ]
                })
            )
            .is_ok()
        );
        // Table 2 on E4:G7 (side-by-side with Table 1!).
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "E4:G7",
                    "values": [
                        ["Region", "Units", "Revenue"],
                        ["North", 10, 5000],
                        ["South", 8, 4200],
                        ["TOTAL", "=SUM(F5:F6)", "=SUM(G5:G6)"]
                    ]
                })
            )
            .is_ok()
        );
        assert!(app.run("home.bold", json!({"range": "E7:G7", "on": true})).is_ok());

        // Verify 2D detector separates Table 1 (A4:C7) and Table 2 (E4:G7).
        {
            let sh = app.session.doc().unwrap().wb.sheet(0).unwrap();
            let indicators = detect_sheet_table_indicators(sh);
            assert_eq!(indicators.len(), 2, "side-by-side tables must be detected separately: {indicators:?}");
            assert_eq!(indicators[0].index, 1);
            assert_eq!(indicators[0].range.a1(), "A4:C7");
            assert_eq!(indicators[1].index, 2);
            assert_eq!(indicators[1].range.a1(), "E4:G7");
        }

        // Switch to empty `Sheet2` and verify `ai.workbook_tables` still exposes both tables on `Penjualan`.
        assert!(app.run("sheet.activate", json!({"sheet": "Sheet2"})).is_ok());
        let inv = handle_ai_custom_control(&mut app, "ai.workbook_tables", &json!({})).unwrap();
        let digest = format_workbook_tables_digest(inv.get("result").unwrap());
        assert!(digest.contains("Sheet \"Penjualan\""));
        assert!(digest.contains("Table 1 @ Penjualan!A4:C7"));
        assert!(digest.contains("Table 2 @ Penjualan!E4:G7"));
        assert!(digest.contains("Sheet \"Sheet2\" [ACTIVE] (empty)"));

        // Copy ONLY Table 2 from `Penjualan` onto active `Sheet2`!
        let copy_res = handle_ai_custom_control(&mut app, "ai.copy_table", &json!({"source_sheet": "Penjualan", "tables": [2]})).unwrap();
        assert_eq!(copy_res.get("ok").and_then(Value::as_bool), Some(true));

        let doc = app.session.doc().unwrap();
        let sh2 = doc.wb.sheet(1).unwrap();
        assert_eq!(sh2.cell(CellRef::new(0, 0)).unwrap().value.display(), "Region");
        assert_eq!(sh2.cell(CellRef::new(1, 0)).unwrap().value.display(), "North");
        // Verify formula shifted cleanly from `=SUM(G5:G6)` -> `=SUM(C2:C3)` and recalculated to 9200!
        assert_eq!(sh2.cell(CellRef::new(3, 2)).unwrap().value, gridcraft_engine::core::Value::Number(9200.0));
        assert!(doc.wb.styles.get(sh2.style_id(CellRef::new(3, 2))).font.bold, "copied Table 2 TOTAL style must survive");
        // Verify Table 1 was NOT copied onto Sheet2.
        assert_eq!(detect_sheet_table_indicators(sh2).len(), 1);

        // Now switch back to `Penjualan` and delete ONLY Table 2 (`{"table": 2}`) — Table 1 must remain intact!
        assert!(app.run("sheet.activate", json!({"sheet": "Penjualan"})).is_ok());
        let clr = handle_ai_custom_control(&mut app, "ai.deep_clear", &json!({"table": 2})).unwrap();
        assert_eq!(clr.get("ok").and_then(Value::as_bool), Some(true));
        let sh1 = app.session.doc().unwrap().wb.sheet(0).unwrap();
        let remaining = detect_sheet_table_indicators(sh1);
        assert_eq!(remaining.len(), 1, "only Table 1 should remain after clearing Table 2");
        assert_eq!(remaining[0].range.a1(), "A4:C7");
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn run_tool_against_app<F>(app: &mut SheetApp, tool_fn: F) -> Result<Value, String>
    where
        F: FnOnce(Option<Sender<ControlRequest>>, egui::Context) -> Result<Value, String> + Send + 'static,
    {
        let tx = app.ai_agent.control_tx.clone();
        let ctx = egui::Context::default();
        let ctx_bg = ctx.clone();
        let handle = std::thread::spawn(move || tool_fn(tx, ctx_bg));
        for _ in 0..5000 {
            if handle.is_finished() {
                break;
            }
            poll_app(app, &ctx);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        poll_app(app, &ctx);
        handle.join().unwrap_or_else(|_| Err("tool thread panicked".into()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn create_report_and_layout_use_clean_thin_borders_and_no_default_sticky_header() {
        use gridcraft_engine::model::{BorderStyle, Color};

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        // 1. `create_report` with defaults: no sticky header (freeze panes OFF) and clean thin subtle slate borders.
        let report_args = json!({
            "title": "Sales Report",
            "headers": ["Item", "Qty", "Price", "Total"],
            "rows": [
                ["Laptop", 2, 1500, "=B4*C4"],
                ["Mouse", 5, 45, "=B5*C5"],
                ["TOTAL", "=SUM(B4:B5)", "", "=SUM(D4:D5)"]
            ]
        });
        let report_map = report_args.as_object().unwrap().clone();
        let res = run_tool_against_app(&mut app, move |tx, ctx| create_report_tool(&tx, &ctx, &report_map));
        assert!(res.is_ok(), "create_report failed: {res:?}");

        let slate = Color::rgb(0x94, 0xA3, 0xB8);
        {
            let doc = app.session.doc().unwrap();
            let sh = doc.wb.sheet(0).unwrap();
            assert!(sh.freeze.is_none(), "create_report must NOT freeze panes (sticky header) by default");
            // Row 3 (index 2) is header, Row 6 (index 5) is TOTAL.
            let hdr_st = doc.wb.styles.get(sh.style_id(CellRef::new(2, 0)));
            assert_eq!(hdr_st.borders.top.style, BorderStyle::None, "header must not have heavy top bar");
            assert_eq!(hdr_st.borders.bottom.style, BorderStyle::Thin, "header must use crisp thin bottom border");
            assert_eq!(hdr_st.borders.bottom.color, slate, "header border must use subtle slate color");

            let tot_st = doc.wb.styles.get(sh.style_id(CellRef::new(5, 0)));
            assert_eq!(tot_st.borders.top.style, BorderStyle::Thin);
            assert_eq!(tot_st.borders.bottom.style, BorderStyle::Thin, "TOTAL row must use clean thin border, not harsh double line");
            assert_eq!(tot_st.borders.bottom.color, slate);
        }

        // 2. Side-by-side tables on a fresh sheet laid out with `layout_sheet {}`:
        //    no default sticky header AND empty separator Column D stays completely borderless!
        assert!(app.run("home.insertSheet", json!({"name": "Multi"})).is_ok());
        assert!(app.run("sheet.activate", json!({"sheet": "Multi"})).is_ok());
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "A3:C6",
                    "values": [
                        ["Buah", "Berat", "Nilai"],
                        ["Apel", 10, 350000],
                        ["Jeruk", 12, 336000],
                        ["TOTAL", "=SUM(B4:B5)", "=SUM(C4:C5)"]
                    ]
                })
            )
            .is_ok()
        );
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "E3:G6",
                    "values": [
                        ["Item", "Stok", "Nilai"],
                        ["Laptop", 5, 75000000],
                        ["Mouse", 20, 9000000],
                        ["TOTAL", "=SUM(F4:F5)", "=SUM(G4:G5)"]
                    ]
                })
            )
            .is_ok()
        );

        let layout_res = run_tool_against_app(&mut app, move |tx, ctx| layout_sheet_tool(&tx, &ctx, &Map::new()));
        assert!(layout_res.is_ok(), "layout_sheet failed: {layout_res:?}");

        let doc = app.session.doc().unwrap();
        let sh = doc.wb.sheet(1).unwrap();
        assert!(sh.freeze.is_none(), "layout_sheet must NOT freeze panes (sticky header) by default");
        for r in 2..=5 {
            let sep = doc.wb.styles.get(sh.style_id(CellRef::new(r, 3)));
            assert_eq!(sep.borders.top.style, BorderStyle::None, "separator col D row {} must stay borderless", r + 1);
            assert_eq!(sep.borders.bottom.style, BorderStyle::None, "separator col D row {} must stay borderless", r + 1);
        }
        assert_eq!(doc.wb.styles.get(sh.style_id(CellRef::new(2, 0))).borders.bottom.style, BorderStyle::Thin);
        assert_eq!(doc.wb.styles.get(sh.style_id(CellRef::new(2, 4))).borders.bottom.style, BorderStyle::Thin);
        assert_eq!(doc.wb.styles.get(sh.style_id(CellRef::new(5, 4))).borders.bottom.style, BorderStyle::Thin);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hidden_table_metadata_tracks_merged_table_and_resolves_natural_copy_request() {
        use gridcraft_engine::model::{BorderLine, BorderStyle, Color, Fill, Style};

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());
        assert!(app.run("home.insertSheet", json!({"name": "Sheet2"})).is_ok());
        assert!(app.run("sheet.activate", json!({"sheet": "Sheet1"})).is_ok());

        // Table 1 (left, green header, title "Buah-buahan" on Row 1 above blank spacer Row 2).
        assert!(app.run("cell.set", json!({"cell": "A1", "input": "Buah-buahan"})).is_ok());
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "A3:E6",
                    "values": [
                        ["Nama Buah", "Asal", "Harga", "Berat", "Total Nilai"],
                        ["Apel Fuji", "Malang", 35000, 40, "=C4*D4"],
                        ["Jeruk Medan", "Medan", 28000, 55, "=C5*D5"],
                        ["TOTAL", "", "", "=SUM(D4:D5)", "=SUM(E4:E5)"]
                    ]
                })
            )
            .is_ok()
        );
        // Table 2 (middle, blue header, Electronics) + Table 3 (right, Stationery) before merging.
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "G3:K6",
                    "values": [
                        ["Nama Item", "Kategori", "Harga", "Stok", "Total Nilai"],
                        ["Laptop Pro 14", "Komputer", 15000000, 12, "=I4*J4"],
                        ["Smartphone X", "Ponsel", 8500000, 25, "=I5*J5"],
                        ["TOTAL", "", "", "=SUM(J4:J5)", "=SUM(K4:K5)"]
                    ]
                })
            )
            .is_ok()
        );
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "M3:Q6",
                    "values": [
                        ["Nama Item", "Satuan", "Harga", "Stok", "Total Nilai"],
                        ["Kertas A4 80gr", "Rim", 55000, 40, "=O4*P4"],
                        ["Pulpen Gel", "Lusin", 36000, 30, "=O5*P5"],
                        ["TOTAL", "", "", "=SUM(P4:P5)", "=SUM(Q4:Q5)"]
                    ]
                })
            )
            .is_ok()
        );

        // Apply green header (#1D6F42) to Table 1, blue header (#4A4AE8) + old bold/double TOTAL on Table 2 Row 6.
        {
            let doc = app.session.doc_mut().unwrap();
            let wb = Arc::make_mut(&mut doc.wb);
            let mut green_hdr = Style::default();
            green_hdr.font.bold = true;
            green_hdr.fill = Fill::solid(Color::from_hex("#1D6F42").unwrap());
            let green_id = wb.styles.intern(green_hdr);

            let mut blue_hdr = Style::default();
            blue_hdr.font.bold = true;
            blue_hdr.fill = Fill::solid(Color::from_hex("#4A4AE8").unwrap());
            let blue_id = wb.styles.intern(blue_hdr);

            let mut old_tot = Style::default();
            old_tot.font.bold = true;
            old_tot.borders.top = BorderLine::thin();
            old_tot.borders.bottom = BorderLine { style: BorderStyle::Double, color: Color::Auto };
            let old_tot_id = wb.styles.intern(old_tot);

            let sh = wb.sheet_mut(0).unwrap();
            for c in 0..5 {
                let mut cell = sh.cell(CellRef::new(2, c)).cloned().unwrap_or_default();
                cell.style = green_id;
                sh.set_cell(CellRef::new(2, c), cell);
            }
            for c in 6..11 {
                let mut hdr = sh.cell(CellRef::new(2, c)).cloned().unwrap_or_default();
                hdr.style = blue_id;
                sh.set_cell(CellRef::new(2, c), hdr);

                let mut tot = sh.cell(CellRef::new(5, c)).cloned().unwrap_or_default();
                tot.style = old_tot_id;
                sh.set_cell(CellRef::new(5, c), tot);
            }
        }

        // Snapshot pre-turn tables (3 tables on Sheet1), then merge Table 3 into Table 2 and remove Table 3!
        let _ = handle_ai_custom_control(&mut app, "ai.capture_blueprint", &json!({}));
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "G6:K8",
                    "values": [
                        ["Kertas A4 80gr", "Rim", 55000, 40, "=I6*J6"],
                        ["Pulpen Gel", "Lusin", 36000, 30, "=I7*J7"],
                        ["TOTAL", "", "", "=SUM(J4:J7)", "=SUM(K4:K7)"]
                    ]
                })
            )
            .is_ok()
        );
        let _ = handle_ai_custom_control(&mut app, "ai.deep_clear", &json!({"range": "M3:Q6"}));
        // Reconcile with NO explicit range (simulating paste/multi-table reconciliation) — must clean Table 2 Row 6!
        let _ = handle_ai_custom_control(&mut app, "ai.reconcile_table_styles", &json!({}));
        let _ = handle_ai_custom_control(&mut app, "ai.record_turn_table_metadata", &json!({"prompt": "Gabungkan tabel elektronik dan alat tulis"}));

        // Verify Table 2 Row 6 ("Kertas A4 80gr") no longer has stale bold or double border!
        {
            let doc = app.session.doc().unwrap();
            let sh = doc.wb.sheet(0).unwrap();
            let row6_st = doc.wb.styles.get(sh.style_id(CellRef::new(5, 6)));
            assert!(!row6_st.font.bold, "merged row 'Kertas A4 80gr' in Table 2 must not keep stale bold");
            assert_eq!(row6_st.borders.bottom.style, BorderStyle::None, "merged row in Table 2 must not keep stale double border");
        }

        // Verify hidden semantic metadata exposed to the LLM via `ai.workbook_tables`.
        let inv = handle_ai_custom_control(&mut app, "ai.workbook_tables", &json!({})).unwrap();
        let digest = format_workbook_tables_digest(inv.get("result").unwrap());
        assert!(digest.contains("Buah-buahan"), "Table 1 title across blank spacer must be detected: {digest}");
        assert!(digest.contains("pos=left"), "Table 1 spatial position must be present: {digest}");
        assert!(digest.contains("headerColor=green (#1D6F42)"), "Table 1 green header color must be present: {digest}");
        assert!(digest.contains("pos=right"), "Table 2 spatial position must be present: {digest}");
        assert!(digest.contains("headerColor=blue (#4A4AE8)"), "Table 2 blue header color must be present: {digest}");
        assert!(digest.contains("merged/combined"), "Table 2 hidden provenance must mark merged/combined: {digest}");
        assert!(digest.contains("Laptop Pro 14") && digest.contains("Pulpen Gel"), "Table 2 sample items must span merged content: {digest}");

        // Switch to empty `Sheet2` and copy using natural Indonesian description WITHOUT mentioning "Table 2" or "G3:K8"!
        assert!(app.run("sheet.activate", json!({"sheet": "Sheet2"})).is_ok());
        let copy_merged = handle_ai_custom_control(
            &mut app,
            "ai.copy_table",
            &json!({"source_sheet": "Sheet1", "table": "table gabungan dari table yang sebelumnya"}),
        )
        .unwrap();
        assert_eq!(copy_merged.get("ok").and_then(Value::as_bool), Some(true), "natural merged-table copy must succeed: {copy_merged}");

        {
            let doc = app.session.doc().unwrap();
            let sh2 = doc.wb.sheet(1).unwrap();
            assert_eq!(sh2.cell(CellRef::new(0, 0)).unwrap().value.display(), "Nama Item");
            assert_eq!(sh2.cell(CellRef::new(1, 0)).unwrap().value.display(), "Laptop Pro 14");
            assert_eq!(sh2.cell(CellRef::new(3, 0)).unwrap().value.display(), "Kertas A4 80gr");
            assert_eq!(sh2.cell(CellRef::new(4, 0)).unwrap().value.display(), "Pulpen Gel");
            // Total Stok shifted cleanly to `=SUM(D2:D5)` = 12 + 25 + 40 + 30 = 107.
            assert_eq!(sh2.cell(CellRef::new(5, 3)).unwrap().value, gridcraft_engine::core::Value::Number(107.0));
            assert_eq!(detect_sheet_table_indicators(sh2).len(), 1, "only the merged table should be copied to Sheet2");
        }

        // Also verify natural color + position + topic metadata selector resolves Table 1 ("Buah-buahan").
        let resolved_fruit = {
            let doc = app.session.doc().unwrap();
            let sh1 = doc.wb.sheet(0).unwrap();
            resolve_table_selector(&doc.wb, sh1, &app.ai_agent.table_provenance, &json!("tabel buah warna hijau sebelah kiri"))
        };
        assert_eq!(resolved_fruit.map(|t| t.range.a1()), Some("A3:E6".into()));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn qa_every_builtin_ai_agent_tool_works_end_to_end() {
        use std::collections::BTreeSet;

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        let expected_tools: BTreeSet<String> = crate::ai_tools::tool_names(true, true).into_iter().map(str::to_string).collect();
        assert_eq!(expected_tools.len(), 43, "expected 43 built-in AI tools: {expected_tools:?}");

        let res = run_tool_against_app(&mut app, move |tx, ctx| {
            let mut turn_ctx = TurnContext::new("Full QA sweep of all 43 GridCraft AI tools", true, true);
            let mut tested: BTreeSet<String> = BTreeSet::new();

            let mut call = |name: &str, args: Value| -> Result<Value, String> {
                tested.insert(name.to_string());
                execute_mcp_tool(&tx, &ctx, name, &args, &mut turn_ctx).map_err(|e| format!("tool `{name}` failed: {e}"))
            };

            // 1. Discovery, functions, and command aliases (including `sheet.add` from user screenshot!)
            call("inspect_workbook", json!({}))?;
            call("list_commands", json!({"search": "sheet"}))?;
            let desc = call("describe_command", json!({"command": "sheet.add"}))?;
            if desc.get("id").and_then(Value::as_str) != Some("home.insertSheet") {
                return Err(format!("expected sheet.add -> home.insertSheet, got {desc}"));
            }
            call("list_functions", json!({"search": "XLOOKUP"}))?;

            // 2. execute_command with intuitive alias `sheet.add` + execute_commands batch
            call("execute_command", json!({"command": "sheet.add", "params": {"name": "ReportSheet"}}))?;
            let batch = call(
                "execute_commands",
                json!({
                    "commands": [
                        {"command": "sheet.activate", "params": {"sheet": "Sheet1"}},
                        {"command": "cell.set", "params": {"cell": "A1", "input": "Init"}}
                    ],
                    "stopOnError": true
                }),
            )?;
            if batch.get("failed").and_then(Value::as_u64) != Some(0) {
                return Err(format!("execute_commands had failures: {batch}"));
            }

            // 3. create_report & layout_sheet
            call("manage_sheets", json!({"action": "activate", "sheet": "ReportSheet"}))?;
            call(
                "create_report",
                json!({
                    "title": "QA Sales Report",
                    "headers": ["Region", "Product", "Qty", "Price", "Total"],
                    "rows": [
                        ["East", "Laptop", 2, 1500, "=C{row}*D{row}"],
                        ["West", "Mouse", 10, 40, "=C{row}*D{row}"],
                        ["East", "Monitor", 4, 300, "=C{row}*D{row}"],
                        ["TOTAL", "", "=SUM(C2:C4)", "", "=SUM(E2:E4)"]
                    ]
                }),
            )?;
            call("layout_sheet", json!({}))?;

            // 4. Read, write, set/get cell, evaluate_formula, select, format_range, copy_table
            call("read_range", json!({"range": "A3:E7"}))?;
            call("manage_sheets", json!({"action": "add", "name": "CopyDest"}))?;
            call("copy_table", json!({"source_sheet": "ReportSheet", "table": 1}))?;
            call("manage_sheets", json!({"action": "activate", "sheet": "Sheet1"}))?;
            call(
                "write_range",
                json!({
                    "range": "A1",
                    "values": [
                        ["Region", "Item", "Qty", "Price", "Total"],
                        ["North", "Keyboard", 5, 120, "=C2*D2"],
                        ["South", "Headset", 8, 90, "=C3*D3"],
                        ["North", "Webcam", 6, 80, "=C4*D4"]
                    ]
                }),
            )?;
            call("set_cell", json!({"cell": "A5", "input": "TOTAL"}))?;
            call("set_cell", json!({"cell": "E5", "input": "=SUM(E2:E4)"}))?;
            call("get_cell", json!({"cell": "E5"}))?;
            call("evaluate_formula", json!({"formula": "=SUM(E2:E4)"}))?;
            call("select", json!({"range": "A1:E4"}))?;
            call(
                "format_range",
                json!({
                    "range": "A1:E1",
                    "bold": true,
                    "strikethrough": false,
                    "verticalAlign": "middle",
                    "fillColor": "#1D6F42",
                    "fontColor": "#FFFFFF"
                }),
            )?;

            // 5. Table, slicer, sort, filter, chart, delete_chart
            call("create_table", json!({"range": "A1:E4", "name": "QaTbl"}))?;
            call("manage_table", json!({"action": "total_row", "table": "QaTbl", "on": true}))?;
            let sl = call("manage_slicer", json!({"action": "insert", "table": "QaTbl", "column": "Region", "at": "G2"}))?;
            let sl_id = sl.get("result").and_then(|r| r.get("slicer").or_else(|| r.get("id"))).and_then(Value::as_u64).unwrap_or(1);
            call("manage_slicer", json!({"action": "delete", "slicer": sl_id}))?;
            call("manage_table", json!({"action": "total_row", "table": "QaTbl", "on": false}))?;
            call("sort_range", json!({"range": "A1:E4", "column": "Total", "order": "desc"}))?;
            call("filter_range", json!({"range": "A1:E4", "column": "Region", "values": ["North"]}))?;
            call("filter_range", json!({"clear": true}))?;
            let ch = call("insert_chart", json!({"range": "A1:E4", "type": "column", "title": "QA Chart", "at": "G2"}))?;
            let ch_id = ch.get("chart").and_then(Value::as_u64).unwrap_or(1);
            call("manage_chart", json!({"action": "set", "chart": ch_id, "title": "QA Chart Updated"}))?;
            call("delete_chart", json!({"chart": ch_id}))?;

            // 6. All remaining domain tools
            call("manage_rows_columns", json!({"action": "autofit_columns", "cols": "A:E"}))?;
            call("edit_range", json!({"action": "selection_stats"}))?;
            call("find_replace", json!({"action": "find", "what": "Keyboard", "all": true}))?;
            call("manage_pivot", json!({"action": "list"}))?;
            call("conditional_format", json!({"action": "add", "range": "E2:E4", "rule": {"type": "dataBar", "color": "#4A4AE8"}}))?;
            call("insert_sparkline", json!({"range": "C2:E2", "location": "F2", "type": "line"}))?;
            call("data_tools", json!({"action": "outline_settings", "summaryBelow": true}))?;
            call("manage_formulas", json!({"action": "define_name", "name": "QaRange", "refersTo": "=Sheet1!$E$2:$E$4"}))?;
            call("analyze_data", json!({"action": "scenario_list"}))?;
            call("manage_review", json!({"action": "new_comment", "cell": "A1", "text": "QA verified"}))?;
            call("insert_object", json!({"action": "equation", "latex": "a^2 + b^2 = c^2", "at": "H2"}))?;
            call("insert_object", json!({"action": "word_art", "text": "GridCraft QA", "at": "H6"}))?;
            call("configure_view", json!({"action": "zoom", "percent": 110}))?;
            call("page_layout", json!({"action": "orientation", "orientation": "landscape"}))?;
            call("run_automation", json!({"action": "history_list"}))?;

            // 7. undo, redo, clear_range, and real desktop ui_control!
            call("undo", json!({"steps": 1}))?;
            call("redo", json!({"steps": 1}))?;
            call("ui_control", json!({"method": "ui.inspect"}))?;
            call("ui_control", json!({"method": "ui.ribbon", "params": {"tab": "Data"}}))?;
            call("clear_range", json!({"range": "H2:H2"}))?;

            let missing: Vec<String> = expected_tools.difference(&tested).cloned().collect();
            if !missing.is_empty() {
                return Err(format!("untested built-in AI tools: {missing:?}"));
            }
            Ok(json!({"testedCount": tested.len()}))
        });

        assert!(res.is_ok(), "Built-in AI tool QA failed: {res:?}");
        assert_eq!(res.unwrap()["testedCount"], json!(43));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn cross_sheet_copied_table_restyle_and_operations_keep_sheet1_untouched() {
        use gridcraft_engine::model::{Color, Fill, Style};

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        // Populate Sheet1 with a styled sales report table (blue #4A4AE8 header + TOTAL formula).
        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "A1:D5",
                    "values": [
                        ["Region", "Item", "Qty", "Total"],
                        ["North", "Laptop", 2, 2000],
                        ["South", "Mouse", 5, 250],
                        ["North", "Monitor", 4, 1200],
                        ["TOTAL", "", "=SUM(C2:C4)", "=SUM(D2:D4)"]
                    ]
                })
            )
            .is_ok()
        );
        {
            let doc = app.session.doc_mut().unwrap();
            let wb = Arc::make_mut(&mut doc.wb);
            let mut blue_hdr = Style::default();
            blue_hdr.font.bold = true;
            blue_hdr.fill = Fill::solid(Color::from_hex("#4A4AE8").unwrap());
            let blue_id = wb.styles.intern(blue_hdr);
            let sh1 = wb.sheet_mut(0).unwrap();
            for c in 0..4 {
                let mut cell = sh1.cell(CellRef::new(0, c)).cloned().unwrap_or_default();
                cell.style = blue_id;
                sh1.set_cell(CellRef::new(0, c), cell);
            }
        }
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }

        // Turn 1: Add Sheet2 and copy Table from previous sheet (`copy_table {}` without source_sheet).
        let t1_res = run_tool_against_app(&mut app, move |tx, ctx| {
            let _ = call_control(&tx, &ctx, "ai.capture_blueprint", json!({}));
            let mut turn_ctx = TurnContext::new("Buatkan Sheet2 lalu salin tabel dari sheet sebelumnya", true, false);
            execute_mcp_tool(&tx, &ctx, "manage_sheets", &json!({"action": "add", "name": "Sheet2"}), &mut turn_ctx)?;
            execute_mcp_tool(&tx, &ctx, "copy_table", &json!({}), &mut turn_ctx)?;
            turn_ctx.tool_success_count += 2;
            finalize_turn_table_metadata(&tx, &ctx, &turn_ctx);
            Ok(json!({"ok": true}))
        });
        assert!(t1_res.is_ok(), "Turn 1 failed: {t1_res:?}");

        // Sync sheet state after Sheet2 creation, then user switches back to Sheet1.
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
            assert!(app.run("sheet.activate", json!({"sheet": "Sheet1"})).is_ok());
            let wb2 = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb2);
        }
        let sheet_events = std::mem::take(&mut app.ai_agent.pending_sheet_events);
        let banner = format_sheet_events_banner(&sheet_events, "Sheet1");
        assert!(banner.contains("switched active sheet"), "banner should report switch back to Sheet1: {banner}");
        assert!(!banner.contains("Always act on"), "banner must not forbid non-active follow-ups: {banner}");

        let (context_txt, is_empty, has_tbls, active_name) = run_tool_against_app(&mut app, move |tx, ctx| {
            let (txt, empty, has_t, act) = build_adaptive_workbook_context(&tx, &ctx, true, &sheet_events);
            Ok(json!({"text": txt, "is_empty": empty, "has_tables": has_t, "active": act}))
        })
        .map(|v| {
            (
                v["text"].as_str().unwrap_or("").to_string(),
                v["is_empty"].as_bool().unwrap_or(true),
                v["has_tables"].as_bool().unwrap_or(false),
                v["active"].as_str().unwrap_or("").to_string(),
            )
        })
        .unwrap();
        assert!(!is_empty && has_tbls && active_name == "Sheet1");
        assert!(context_txt.contains("RECENT SESSION ACTION LEDGER"), "context must include action ledger: {context_txt}");
        assert!(context_txt.contains("copy_table on sheet=\"Sheet2\" from \"Sheet1\""), "ledger must record copy destination & source: {context_txt}");
        assert!(context_txt.contains("copied from Sheet1"), "Sheet2 table must carry copy provenance: {context_txt}");

        // Turn 2 & 3 (while active viewport stays on Sheet1): restyle, sort, filter, chart, and layout Sheet2!
        let t2_res = run_tool_against_app(&mut app, move |tx, ctx| {
            let _ = call_control(&tx, &ctx, "ai.capture_blueprint", json!({}));
            let mut turn_ctx = TurnContext::new("oke ganti style table yang baru disalin tadi", true, false);
            execute_mcp_tool(&tx, &ctx, "manage_table", &json!({"action": "style", "sheet": "Sheet2"}), &mut turn_ctx)?;
            execute_mcp_tool(&tx, &ctx, "sort_range", &json!({"sheet": "Sheet2", "column": "Total", "order": "desc"}), &mut turn_ctx)?;
            execute_mcp_tool(
                &tx,
                &ctx,
                "filter_range",
                &json!({"sheet": "Sheet2", "column": "Region", "values": ["North"]}),
                &mut turn_ctx,
            )?;
            execute_mcp_tool(&tx, &ctx, "filter_range", &json!({"sheet": "Sheet2", "clear": true}), &mut turn_ctx)?;
            execute_mcp_tool(&tx, &ctx, "insert_chart", &json!({"sheet": "Sheet2", "type": "bar"}), &mut turn_ctx)?;
            execute_mcp_tool(&tx, &ctx, "layout_sheet", &json!({"sheet": "Sheet2"}), &mut turn_ctx)?;
            turn_ctx.tool_success_count += 6;
            finalize_turn_table_metadata(&tx, &ctx, &turn_ctx);
            Ok(json!({"ok": true}))
        });
        assert!(t2_res.is_ok(), "Cross-sheet operations failed: {t2_res:?}");

        {
            let doc = app.session.doc().unwrap();
            assert_eq!(doc.wb.active_sheet(), 0, "user viewport must stay on Sheet1");
            let sh1 = doc.wb.sheet(0).unwrap();
            let sh2 = doc.wb.sheet(1).unwrap();

            // Sheet1 must remain 100% untouched!
            assert!(sh1.tables.is_empty(), "Sheet1 must NOT be promoted/restyled when targeting Sheet2");
            assert!(sh1.charts.is_empty(), "Sheet1 must NOT receive charts meant for Sheet2");
            assert_eq!(sh1.cell(CellRef::new(1, 1)).unwrap().value.display(), "Laptop");
            assert_eq!(sh1.cell(CellRef::new(2, 1)).unwrap().value.display(), "Mouse");
            let sh1_hdr_rgb = doc.wb.styles.get(sh1.style_id(CellRef::new(0, 0))).fill.fg.resolve(&doc.wb.theme);
            assert_eq!(sh1_hdr_rgb, Some([0x4A, 0x4A, 0xE8]), "Sheet1 blue header must remain intact");

            // Sheet2 must be promoted + restyled cleanly, sorted descending by Total (2000, 1200, 250), and have 1 chart!
            assert_eq!(sh2.tables.len(), 1, "Sheet2 should hold the formally styled copied table");
            let sh2_inds = detect_sheet_table_indicators(sh2);
            let sh2_color = table_header_color_label(&doc.wb, 1, sh2, &sh2_inds[0]).unwrap_or_default();
            assert!(!sh2_color.is_empty() && !sh2_color.contains("#4A4AE8"), "Sheet2 header style must visibly change from #4A4AE8: {sh2_color}");
            assert_eq!(sh2.cell(CellRef::new(1, 1)).unwrap().value.display(), "Laptop");
            assert_eq!(sh2.cell(CellRef::new(2, 1)).unwrap().value.display(), "Monitor", "Sheet2 must be sorted descending (1200 before 250)");
            assert_eq!(sh2.cell(CellRef::new(3, 1)).unwrap().value.display(), "Mouse");
            assert_eq!(sh2.charts.len(), 1, "Sheet2 must receive the cross-sheet bar chart");
        }

        // Verify cross-sheet purple restyle + single Undo reverts ONLY Sheet2 while keeping Sheet1 active!
        let restyle_and_undo = run_tool_against_app(&mut app, move |tx, ctx| {
            let mut turn_ctx = TurnContext::new("ganti warna ungu lalu undo", true, false);
            execute_mcp_tool(&tx, &ctx, "manage_table", &json!({"action": "style", "sheet": "Sheet2", "style": "purple"}), &mut turn_ctx)?;
            Ok(json!({"ok": true}))
        });
        assert!(restyle_and_undo.is_ok());
        {
            let doc = app.session.doc().unwrap();
            let sh2 = doc.wb.sheet(1).unwrap();
            assert_eq!(sh2.tables[0].style, "TableStyleMedium6");
        }
        let undo_res = run_tool_against_app(&mut app, move |tx, ctx| {
            let mut turn_ctx = TurnContext::new("undo", true, false);
            execute_mcp_tool(&tx, &ctx, "undo", &json!({"steps": 1}), &mut turn_ctx)
        });
        assert!(undo_res.is_ok());
        {
            let doc = app.session.doc().unwrap();
            assert_eq!(doc.wb.active_sheet(), 0, "Edit Undo after cross-sheet command must keep user on Sheet1");
            assert_eq!(doc.wb.sheet(1).unwrap().tables[0].style, "TableStyleMedium4", "Undo must revert Sheet2's table style");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn action_ledger_and_previous_sheet_survive_sheet_renames() {
        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        assert!(app.run("sheet.rename", json!({"sheet": "Sheet1", "name": "Alpha"})).is_ok());
        assert!(
            app.run(
                "range.setValues",
                json!({"range": "A1:B2", "values": [["ColA", "ValA"], ["RowAlpha", 10]]})
            )
            .is_ok()
        );
        assert!(app.run("home.insertSheet", json!({"name": "Beta"})).is_ok());
        assert!(
            app.run(
                "range.setValues",
                json!({"range": "A1:B2", "values": [["ColB", "ValB"], ["RowBeta", 20]]})
            )
            .is_ok()
        );
        // Track active sheet = Beta, then add empty Sheet3 -> `previous_active_sheet` must be Beta (NOT Alpha!).
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }
        assert!(app.run("home.insertSheet", json!({"name": "Sheet3"})).is_ok());
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }

        let copy_res = run_tool_against_app(&mut app, move |tx, ctx| {
            let _ = call_control(&tx, &ctx, "ai.capture_blueprint", json!({}));
            let mut turn_ctx = TurnContext::new("salin table dari sheet sebelumnya", true, false);
            let v = execute_mcp_tool(&tx, &ctx, "copy_table", &json!({}), &mut turn_ctx)?;
            turn_ctx.tool_success_count += 1;
            finalize_turn_table_metadata(&tx, &ctx, &turn_ctx);
            Ok(v)
        })
        .unwrap();
        assert_eq!(copy_res["sourceSheet"], json!("Beta"), "omitted source_sheet must prefer previous_active_sheet (`Beta`)");
        assert_eq!(app.session.doc().unwrap().wb.sheet(2).unwrap().cell(CellRef::new(1, 0)).unwrap().value.display(), "RowBeta");

        // Rename `Sheet3` -> `Rekapitulasi` and verify the Action Ledger resolves the live new name via SheetUid!
        assert!(app.run("sheet.rename", json!({"sheet": "Sheet3", "name": "Rekapitulasi"})).is_ok());
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }
        let inv = handle_ai_custom_control(&mut app, "ai.workbook_tables", &json!({})).unwrap();
        let digest = format_workbook_tables_digest(inv.get("result").unwrap());
        assert!(digest.contains("copy_table on sheet=\"Rekapitulasi\" from \"Beta\""), "Action Ledger must reflect renamed sheet: {digest}");
    }

    /// Live end-to-end QA driving real `agy` Gemini across the exact multi-turn cross-sheet scenario
    /// reported by the user:
    /// 1) Create a new sheet and copy a table from `Sheet1` (`Sheet2` gets the copy)
    /// 2) User switches back to `Sheet1` and prompts: "oke ganti style table yang baru disalin tadi"
    /// 3) Follow up from `Sheet1` to sort and chart that copied table on `Sheet2`
    #[cfg(not(target_arch = "wasm32"))]
    #[ignore]
    #[test]
    fn live_agy_gemini_cross_sheet_anaphoric_qa() {
        use gridcraft_engine::model::{Color, Fill, Style};

        let mut session = gridcraft_engine::Session::new();
        session.new_workbook();
        let mut app = SheetApp::new(session, Default::default());

        assert!(
            app.run(
                "range.setValues",
                json!({
                    "range": "A1:E5",
                    "values": [
                        ["Produk", "Kategori", "Qty", "Harga", "Total"],
                        ["Laptop Pro", "Elektronik", 2, 15000000, "=C2*D2"],
                        ["Mouse Pro", "Aksesoris", 10, 450000, "=C3*D3"],
                        ["Monitor 27", "Elektronik", 3, 3500000, "=C4*D4"],
                        ["TOTAL", "", "=SUM(C2:C4)", "", "=SUM(E2:E4)"]
                    ]
                })
            )
            .is_ok()
        );
        {
            let doc = app.session.doc_mut().unwrap();
            let wb = Arc::make_mut(&mut doc.wb);
            let mut blue_hdr = Style::default();
            blue_hdr.font.bold = true;
            blue_hdr.fill = Fill::solid(Color::from_hex("#4A4AE8").unwrap());
            let blue_id = wb.styles.intern(blue_hdr);
            let sh1 = wb.sheet_mut(0).unwrap();
            for c in 0..5 {
                let mut cell = sh1.cell(CellRef::new(0, c)).cloned().unwrap_or_default();
                cell.style = blue_id;
                sh1.set_cell(CellRef::new(0, c), cell);
            }
        }
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }

        let ctx = egui::Context::default();
        app.ai_agent.mode = AgentMode::Terminal;
        app.ai_agent.active_chat_backend = AgentMode::Terminal;
        app.ai_agent.cli_agent = CliAgent::Agy;
        app.ai_agent.cli_model = "gemini-4-hydrogen-low".into();
        app.ai_agent.cli_status = ConnStatus::Connected("agy (gemini-4-hydrogen-low)".into());
        app.ai_agent.full_tool_access = true;
        app.ai_agent.include_command_catalog = false;

        let pump = |app: &mut SheetApp, ctx: &egui::Context| {
            for _ in 0..8000 {
                if !app.ai_agent.running {
                    break;
                }
                poll_app(app, ctx);
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            poll_app(app, ctx);
            assert!(!app.ai_agent.running, "live agy turn timed out");
            assert!(app.ai_agent.error_notification.is_none(), "live agy turn errored: {:?}", app.ai_agent.error_notification);
        };

        // Turn 1: Create new sheet and copy Sheet1's table onto it.
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }
        send_chat_prompt(
            &mut app.ai_agent,
            "buatkan sheet baru setelah itu salin table yang ada di sheet sebelumnya".into(),
            ctx.clone(),
        );
        pump(&mut app, &ctx);
        {
            let doc = app.session.doc().unwrap();
            assert_eq!(doc.wb.sheets.len(), 2, "Turn 1 must create a second sheet");
            assert!(!detect_sheet_table_indicators(doc.wb.sheet(1).unwrap()).is_empty(), "Turn 1 must copy the table onto sheet 2");
        }
        eprintln!("[LIVE QA Turn 1] messages={:?}", app.ai_agent.messages.last());

        // User switches viewport back to Sheet1!
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
            assert!(app.run("sheet.activate", json!({"sheet": "Sheet1"})).is_ok());
            let wb2 = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb2);
        }

        // Turn 2: From Sheet1, ask Gemini to restyle the recently copied table on the other sheet!
        send_chat_prompt(&mut app.ai_agent, "oke ganti style table yang baru disalin tadi".into(), ctx.clone());
        pump(&mut app, &ctx);
        eprintln!("[LIVE QA Turn 2] messages={:?}", app.ai_agent.messages.last());
        {
            let doc = app.session.doc().unwrap();
            assert_eq!(doc.wb.active_sheet(), 0, "Turn 2 must keep user's viewport on Sheet1");
            let sh1 = doc.wb.sheet(0).unwrap();
            let sh2 = doc.wb.sheet(1).unwrap();
            assert!(sh1.tables.is_empty(), "Turn 2 must NOT restyle/promote Sheet1's table");
            assert_eq!(
                doc.wb.styles.get(sh1.style_id(CellRef::new(0, 0))).fill.fg.resolve(&doc.wb.theme),
                Some([0x4A, 0x4A, 0xE8]),
                "Turn 2 must NOT alter Sheet1's blue header fill"
            );
            let sh2_inds = detect_sheet_table_indicators(sh2);
            let sh2_color = sh2_inds.first().and_then(|ind| table_header_color_label(&doc.wb, 1, sh2, ind)).unwrap_or_default();
            assert!(
                !sh2.tables.is_empty() && !sh2_color.contains("#4A4AE8"),
                "Turn 2 must restyle Sheet2's copied table away from #4A4AE8 (style={:?}, color={sh2_color})",
                sh2.tables.first().map(|t| &t.style)
            );
        }

        // Turn 3: Still from Sheet1, sort that copied table descending by Total and add a bar/column chart there!
        {
            let wb = app.session.active().unwrap().wb.clone();
            app.ai_agent.sync_sheet_state(&wb);
        }
        send_chat_prompt(
            &mut app.ai_agent,
            "urutkan table yang baru disalin tadi dari Total terbesar dan buatkan grafik kolom di sheet itu".into(),
            ctx.clone(),
        );
        pump(&mut app, &ctx);
        eprintln!("[LIVE QA Turn 3] messages={:?}", app.ai_agent.messages.last());
        {
            let doc = app.session.doc().unwrap();
            assert_eq!(doc.wb.active_sheet(), 0, "Turn 3 must keep user's viewport on Sheet1");
            let sh1 = doc.wb.sheet(0).unwrap();
            let sh2 = doc.wb.sheet(1).unwrap();
            assert!(sh1.charts.is_empty(), "Turn 3 must NOT insert chart onto Sheet1");
            assert_eq!(sh1.cell(CellRef::new(1, 0)).unwrap().value.display(), "Laptop Pro");
            assert_eq!(sh1.cell(CellRef::new(2, 0)).unwrap().value.display(), "Mouse Pro", "Turn 3 must NOT sort Sheet1");
            assert!(!sh2.charts.is_empty(), "Turn 3 must insert chart on Sheet2");
            assert_eq!(sh2.cell(CellRef::new(1, 0)).unwrap().value.display(), "Laptop Pro");
            assert_eq!(sh2.cell(CellRef::new(2, 0)).unwrap().value.display(), "Monitor 27", "Turn 3 must sort Sheet2 descending by Total");
            assert_eq!(sh2.cell(CellRef::new(3, 0)).unwrap().value.display(), "Mouse Pro");
        }
    }
}
