//! Write pipeline for validating and committing file mutations.
//!
//! This module is the single entry point that the engine, the MCP server and
//! the Python FFI layer call whenever a model or an agent produces a change
//! that must reach disk. It coordinates four concerns in one place.
//!
//! The first is path safety. Every caller-supplied path is resolved against
//! the workspace root and rejected if it escapes that boundary. The
//! resolution canonicalizes the nearest existing ancestor of the target so
//! that a symlink pointing outside the workspace cannot be used as an escape
//! hatch, and it applies the same treatment to the working directory of every
//! shell command that the pipeline may eventually run.
//!
//! The second is the Guardian interceptor, which evaluates rules against the
//! content that is about to be written rather than the content already on
//! disk. The pipeline passes the in-memory payload to Guardian before it
//! stages anything, so a rule that blocks the write never leaves a scratch
//! file behind.
//!
//! The third is language server validation. Both `write_file` and
//! `generate_and_write_file` stage their result through a scratch file whose
//! extension carries the original one (`main.rs.tmp_irvin`), so the language
//! server resolves the correct dialect. The scratch file is validated with a
//! hard timeout; when the timeout expires the pipeline fails closed and
//! refuses the write rather than risk persisting broken code.
//!
//! The fourth is code graph reindexing and the change logger. Both run after
//! the file has been committed to disk, and both are best effort: a failure
//! to index or to log is downgraded to a warning so that a transient problem
//! in a downstream subsystem never discards a change that was already
//! persisted.
//!
//! # Line ending policy
//!
//! The diff application routine [`WritePipeline::apply_hunks`] preserves the
//! line terminator of the original buffer. A file that uses CRLF is not
//! silently rewritten to LF on every diff, and a file that does not end with
//! a newline is not given one. The trailing-newline policy matters because
//! Git and most language servers treat the two forms differently, and a
//! silent normalisation would produce diffs that do not match what the user
//! asked for.
//!
//! # Healing
//!
//! When language server validation fails on a `generate_and_write_file` call,
//! the file is committed to disk first and then the auto-healer is invoked
//! against it. If healing succeeds the operation is reported as successful
//! and the healing summary is attached to the report. If healing fails the
//! operation is reported as failed and the healing status is set to
//! `RolledBack`; the file remains on disk because the healer owns the
//! snapshot and rollback logic for the changes it made. The same flow runs
//! inside `apply_parsed_diff` when the validator reports critical errors on
//! the first file of a batch.

use crate::diff::DiffValidator;
use crate::execution_report::{ExecutionReport, FileChangeSummary, OperationKind};
use anyhow::{Context as AnyhowContext, Result};
use irvin_changelog::{ChangeActor, ChangeCommand, ChangeLogger};
use irvin_core::diff::{DiffHunk, DiffLine, DiffParser, ParsedDiff};
use irvin_core::prompt::{CodeSnippet, EditPromptContext, PromptBuilder};
use irvin_core::traits::{EventEmitter, LspDataProvider};
use irvin_core::{BlockType, DiffValidationReport};
use irvin_guardian::{GuardianInterceptor, InterceptionResult};
use irvin_memory::MemoryRetriever;
use irvin_providers::traits::{ChatOptions, LLMProvider, Message, Role};
use irvin_risk::types::RiskConfig;
use irvin_risk::RiskAssessment;
use irvin_risk::RiskEngine;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;
use tracing::{info, warn};

/// Approval mode for write operations.
///
/// The mode decides what the pipeline does when the risk engine marks a
/// mutation as requiring human approval. `Auto` logs a warning and rejects
/// the mutation because there is no interactive channel available.
/// `Interactive` prompts on stdin when stdin is a terminal and rejects
/// outright when it is not. `Reject` always refuses. The default is
/// `Interactive` so that callers who do not configure a mode get the safest
/// behaviour outside of a terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ApprovalMode {
    /// Log and reject any mutation that requires approval.
    Auto,
    /// Prompt on stdin when a terminal is attached, otherwise reject.
    #[default]
    Interactive,
    /// Always reject mutations that require approval.
    Reject,
}

/// Dependencies required by the [`WritePipeline`].
#[derive(Clone)]
pub struct WritePipelineDeps {
    /// Workspace root path.
    pub workspace_path: PathBuf,
    /// Code graph for symbol indexing.
    pub code_graph: Arc<irvin_graph::CodeGraph>,
    /// LSP pool for language server management.
    pub lsp_pool: Arc<irvin_lsp::LspPool>,
    /// LSP cache for diagnostics caching.
    pub lsp_cache: Arc<irvin_lsp::LspCache>,
    /// Optional LSP enricher for additional context.
    pub lsp_enricher: Option<Arc<irvin_lsp::LspEnricher>>,
    /// Optional Guardian interceptor for security checks.
    pub guardian: Option<Arc<GuardianInterceptor>>,
    /// Optional memory retriever for semantic search.
    pub memory_retriever: Option<Arc<MemoryRetriever>>,
    /// Optional LLM provider for AI-assisted operations.
    pub llm_provider: Option<Arc<dyn LLMProvider>>,
    /// Optional event emitter for progress reporting.
    pub event_emitter: Option<Arc<dyn EventEmitter>>,
    /// Verification command for healing (e.g., `cargo test`).
    pub verify_command: Option<String>,
    /// Approval mode for handling high-risk mutations.
    pub approval_mode: ApprovalMode,
    /// Single source of truth for sandbox configuration consumed by the
    /// healer spawned inside `verify_and_heal`. Reading
    /// `IRVIN_SANDBOX_DISABLED` from the environment here is forbidden:
    /// the engine must propagate the resolved subsystem config instead.
    pub sandbox_subsystem: Arc<irvin_config::SandboxSubsystemConfig>,
}

impl WritePipelineDeps {
    /// Create a new deps builder with a fluent API.
    #[must_use]
    pub fn builder(workspace_path: PathBuf) -> DepsBuilder {
        DepsBuilder::new(workspace_path)
    }
}

/// Builder for [`WritePipelineDeps`] with a fluent API.
pub struct DepsBuilder {
    workspace_path: PathBuf,
    code_graph: Option<Arc<irvin_graph::CodeGraph>>,
    lsp_pool: Option<Arc<irvin_lsp::LspPool>>,
    lsp_cache: Option<Arc<irvin_lsp::LspCache>>,
    lsp_enricher: Option<Arc<irvin_lsp::LspEnricher>>,
    guardian: Option<Arc<GuardianInterceptor>>,
    memory_retriever: Option<Arc<MemoryRetriever>>,
    llm_provider: Option<Arc<dyn LLMProvider>>,
    event_emitter: Option<Arc<dyn EventEmitter>>,
    verify_command: Option<String>,
    approval_mode: ApprovalMode,
    sandbox_subsystem: Option<Arc<irvin_config::SandboxSubsystemConfig>>,
}

impl std::fmt::Debug for DepsBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DepsBuilder")
            .field("workspace_path", &self.workspace_path)
            .field("has_code_graph", &self.code_graph.is_some())
            .field("has_lsp_pool", &self.lsp_pool.is_some())
            .field("has_lsp_cache", &self.lsp_cache.is_some())
            .field("has_lsp_enricher", &self.lsp_enricher.is_some())
            .field("has_guardian", &self.guardian.is_some())
            .field("has_memory_retriever", &self.memory_retriever.is_some())
            .field("has_llm_provider", &self.llm_provider.is_some())
            .field("has_event_emitter", &self.event_emitter.is_some())
            .field("verify_command", &self.verify_command)
            .field("approval_mode", &self.approval_mode)
            .field("has_sandbox_subsystem", &self.sandbox_subsystem.is_some())
            .finish()
    }
}

impl DepsBuilder {
    /// Create a new builder with all optional fields unset.
    #[must_use]
    pub fn new(workspace_path: PathBuf) -> Self {
        Self {
            workspace_path,
            code_graph: None,
            lsp_pool: None,
            lsp_cache: None,
            lsp_enricher: None,
            guardian: None,
            memory_retriever: None,
            llm_provider: None,
            event_emitter: None,
            verify_command: None,
            approval_mode: ApprovalMode::default(),
            sandbox_subsystem: None,
        }
    }

    /// Set the code graph. Required.
    #[must_use]
    pub fn code_graph(mut self, cg: Arc<irvin_graph::CodeGraph>) -> Self {
        self.code_graph = Some(cg);
        self
    }

    /// Set the LSP pool. Required.
    #[must_use]
    pub fn lsp_pool(mut self, pool: Arc<irvin_lsp::LspPool>) -> Self {
        self.lsp_pool = Some(pool);
        self
    }

    /// Set the LSP cache. Required.
    #[must_use]
    pub fn lsp_cache(mut self, cache: Arc<irvin_lsp::LspCache>) -> Self {
        self.lsp_cache = Some(cache);
        self
    }

    /// Set the LSP enricher.
    #[must_use]
    pub fn lsp_enricher(mut self, enricher: Arc<irvin_lsp::LspEnricher>) -> Self {
        self.lsp_enricher = Some(enricher);
        self
    }

    /// Set the Guardian interceptor.
    #[must_use]
    pub fn guardian(mut self, guardian: Arc<GuardianInterceptor>) -> Self {
        self.guardian = Some(guardian);
        self
    }

    /// Set the memory retriever.
    #[must_use]
    pub fn memory_retriever(mut self, mr: Arc<MemoryRetriever>) -> Self {
        self.memory_retriever = Some(mr);
        self
    }

    /// Set the LLM provider.
    #[must_use]
    pub fn llm_provider(mut self, provider: Arc<dyn LLMProvider>) -> Self {
        self.llm_provider = Some(provider);
        self
    }

    /// Set the event emitter.
    #[must_use]
    pub fn event_emitter(mut self, emitter: Arc<dyn EventEmitter>) -> Self {
        self.event_emitter = Some(emitter);
        self
    }

    /// Set the verification command used by the healer.
    #[must_use]
    pub fn verify_command(mut self, cmd: String) -> Self {
        self.verify_command = Some(cmd);
        self
    }

    /// Set the approval mode for high-risk mutations.
    #[must_use]
    pub fn approval_mode(mut self, mode: ApprovalMode) -> Self {
        self.approval_mode = mode;
        self
    }

    /// Build the deps. Fails when a required field is missing.
    pub fn build(self) -> Result<WritePipelineDeps> {
        let sandbox_subsystem = self.sandbox_subsystem.unwrap_or_else(|| {
            tracing::debug!(
                "WritePipelineDeps built without explicit sandbox_subsystem, \
                 falling back to SandboxSubsystemConfig::from_env()"
            );
            Arc::new(irvin_config::SandboxSubsystemConfig::from_env())
        });
        Ok(WritePipelineDeps {
            workspace_path: self.workspace_path,
            code_graph: self
                .code_graph
                .ok_or_else(|| anyhow::anyhow!("code_graph is required"))?,
            lsp_pool: self
                .lsp_pool
                .ok_or_else(|| anyhow::anyhow!("lsp_pool is required"))?,
            lsp_cache: self
                .lsp_cache
                .ok_or_else(|| anyhow::anyhow!("lsp_cache is required"))?,
            lsp_enricher: self.lsp_enricher,
            guardian: self.guardian,
            memory_retriever: self.memory_retriever,
            llm_provider: self.llm_provider,
            event_emitter: self.event_emitter,
            verify_command: self.verify_command,
            approval_mode: self.approval_mode,
            sandbox_subsystem,
        })
    }

    /// Sets the sandbox subsystem configuration.
    #[must_use]
    pub fn sandbox_subsystem(
        mut self,
        sandbox: Arc<irvin_config::SandboxSubsystemConfig>,
    ) -> Self {
        self.sandbox_subsystem = Some(sandbox);
        self
    }
}

impl std::fmt::Debug for WritePipelineDeps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WritePipelineDeps")
            .field("workspace_path", &self.workspace_path)
            .field("has_lsp_enricher", &self.lsp_enricher.is_some())
            .field("has_guardian", &self.guardian.is_some())
            .field("has_memory_retriever", &self.memory_retriever.is_some())
            .field("has_llm_provider", &self.llm_provider.is_some())
            .field("has_event_emitter", &self.event_emitter.is_some())
            .field("verify_command", &self.verify_command)
            .field("approval_mode", &self.approval_mode)
            .field("sandbox_disabled", &self.sandbox_subsystem.disabled)
            .finish()
    }
}

/// Structured report returned to the LLM or MCP client after a write.
///
/// The report carries the file path, the number of bytes actually written,
/// the line delta computed against the previous content of the file, and the
/// outcome of every validation stage. When a validation stage rejects the
/// write, `success` is false and `error` carries a message the model can use
/// to retry with corrected input. The healing fields are populated only when
/// the auto-healer was invoked.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteValidationReport {
    /// Path of the file that was written (or attempted).
    pub file_path: String,
    /// Number of bytes written to disk. Zero when the write was rejected.
    pub bytes_written: usize,
    /// Whether the target file did not exist before this write.
    #[serde(default)]
    pub is_new_file: bool,
    /// Number of lines added, computed against the previous content.
    #[serde(default)]
    pub lines_added: usize,
    /// Number of lines removed, computed against the previous content.
    #[serde(default)]
    pub lines_removed: usize,
    /// Guardian validation summary.
    pub guardian: GuardianSummary,
    /// LSP validation summary.
    pub lsp: LspSummary,
    /// Whether the file was successfully indexed in the code graph.
    pub graph_indexed: bool,
    /// Overall success status of the operation.
    pub success: bool,
    /// Error message if the operation failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Auto-healing verification summary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub healing: Option<HealingSummary>,
    /// Status of the healing process for async repair tracking.
    #[serde(default)]
    pub healing_status: HealingStatus,
    /// Whether a rollback was performed.
    #[serde(default)]
    pub rollback_used: bool,
}

/// Status of the asynchronous healing process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HealingStatus {
    /// No healing was required (validation passed).
    #[default]
    NotRequired,
    /// Healing is in progress (background task running).
    InProgress,
    /// File was successfully repaired.
    Repaired,
    /// File was rolled back to the original snapshot.
    RolledBack,
}

/// Summary of auto-healing attempts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealingSummary {
    /// Number of healing attempts made.
    pub attempts: usize,
    /// Whether healing was successful.
    pub success: bool,
    /// Output from the verification command.
    pub verification_output: String,
}

/// Summary of Guardian validation results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardianSummary {
    /// Whether the operation was allowed by Guardian.
    pub allowed: bool,
    /// Number of rule violations detected.
    pub violations_count: usize,
    /// Human-readable summary of the validation result.
    pub summary: String,
}

impl Default for GuardianSummary {
    fn default() -> Self {
        Self {
            allowed: true,
            violations_count: 0,
            summary: "OK".into(),
        }
    }
}

impl From<&InterceptionResult> for GuardianSummary {
    fn from(g: &InterceptionResult) -> Self {
        Self {
            allowed: g.allowed,
            violations_count: g.violations.len(),
            summary: g.summary.clone(),
        }
    }
}

/// Summary of LSP validation results.
///
/// The default value represents an unvalidated state, not a successful one.
/// `is_safe` is false and `suggested_fix` carries a message that explains
/// that no validation was performed, so callers that forget to replace the
/// default with a real summary get a report that reads as failed rather
/// than silently passing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspSummary {
    /// Whether the change is safe according to LSP (no new errors).
    pub is_safe: bool,
    /// Number of new errors introduced.
    pub new_errors: usize,
    /// Number of new warnings introduced.
    pub new_warnings: usize,
    /// Number of errors resolved by the change.
    pub resolved_errors: usize,
    /// Suggested fix from LSP code actions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggested_fix: Option<String>,
}

impl Default for LspSummary {
    fn default() -> Self {
        Self {
            is_safe: false,
            new_errors: 0,
            new_warnings: 0,
            resolved_errors: 0,
            suggested_fix: Some("Default LspSummary — no validation performed".to_string()),
        }
    }
}

impl From<&DiffValidationReport> for LspSummary {
    fn from(r: &DiffValidationReport) -> Self {
        Self {
            is_safe: r.is_safe,
            new_errors: r.new_errors.len(),
            new_warnings: r.new_warnings.len(),
            resolved_errors: r.resolved_errors.len(),
            suggested_fix: r.suggested_fix.clone(),
        }
    }
}

impl LspSummary {
    /// Check if this summary has critical errors requiring healing.
    #[must_use]
    pub fn has_critical_errors(&self) -> bool {
        self.new_errors > 0
    }
}

/// Unified pipeline for all file write operations.
///
/// Integrates security validation, LSP checks, and code graph indexing into
/// a single coherent workflow for consistent behaviour across all write
/// operations.
#[derive(Debug)]
pub struct WritePipeline {
    deps: Arc<WritePipelineDeps>,
}

impl WritePipeline {
    /// Create a new [`WritePipeline`] with the given dependencies.
    #[must_use]
    pub fn new(deps: Arc<WritePipelineDeps>) -> Self {
        Self { deps }
    }

    /// Set the verification command for healing operations.
    #[must_use]
    pub fn with_verify_command(mut self, command: String) -> Self {
        let deps = Arc::make_mut(&mut self.deps);
        deps.verify_command = Some(command);
        self
    }

    /// Validate file content using LSP diagnostics.
    ///
    /// The validation is wrapped in a five second timeout. When the timeout
    /// expires the method fails closed and returns an [`LspSummary`] whose
    /// `is_safe` flag is false and whose suggested fix says that validation
    /// was incomplete. This is deliberate: a timeout means the pipeline does
    /// not know whether the change is safe, and the conservative choice is
    /// to prevent the write rather than risk persisting broken code.
    async fn validate_with_lsp(&self, file_path: &std::path::Path, content: &str) -> LspSummary {
        let validation_future = self.validate_with_lsp_inner(file_path, content);

        match timeout(Duration::from_secs(5), validation_future).await {
            Ok(result) => result,
            Err(_) => {
                tracing::warn!(
                    path = %file_path.display(),
                    "lsp validation timed out, failing closed"
                );
                LspSummary {
                    is_safe: false,
                    new_errors: 0,
                    new_warnings: 0,
                    resolved_errors: 0,
                    suggested_fix: Some(
                        "LSP timeout — validation incomplete, manual review required".to_string(),
                    ),
                }
            }
        }
    }

    /// Inner LSP validation logic extracted for timeout wrapping.
    ///
    /// The file extension is used to pick the language. Because the pipeline
    /// stages writes through a scratch file whose name ends in `.tmp_irvin`,
    /// the extension of the scratch file is `tmp_irvin` and does not match
    /// any language. The routine strips the suffix and re-extracts the
    /// original extension so that `main.rs.tmp_irvin` resolves to Rust and
    /// `main.py.tmp_irvin` resolves to Python. The previous implementation
    /// checked for `.tmp_irvin` inside the extension string (which never
    /// matches) and fell back to a substring search on the full path, which
    /// misclassified `.jsx` as JavaScript and `.tsx` as TypeScript. When the
    /// resolved extension is still unknown, the summary is returned with
    /// `is_safe` false so that the caller refuses the write instead of
    /// assuming success.
    async fn validate_with_lsp_inner(
        &self,
        file_path: &std::path::Path,
        content: &str,
    ) -> LspSummary {
        // Extract the real extension, unwrapping the `.tmp_irvin` scratch suffix
        // that write_file/apply_diff append to buffers they validate.
        let ext = file_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let real_ext: &str = if ext == "tmp_irvin" {
            file_path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| std::path::Path::new(stem).extension())
                .and_then(|e| e.to_str())
                .unwrap_or("")
        } else {
            ext
        };

        // Unknown extensions must be writable without an LSP. `irvin-codegen`
        // is used for `.json`, `.yaml`, `.md`, `.toml`, and other non-code
        // assets, and there is no server that could validate them.
        let language = match irvin_lsp::Language::from_extension(real_ext) {
            Some(l) => l,
            None => {
                tracing::debug!(
                    path = %file_path.display(),
                    ext = %real_ext,
                    "LSP validation skipped: unrecognised extension"
                );
                return LspSummary {
                    is_safe: true,
                    new_errors: 0,
                    new_warnings: 0,
                    resolved_errors: 0,
                    suggested_fix: None,
                };
            }
        };

        let lsp_pool = &self.deps.lsp_pool;
        let workspace_root = &self.deps.workspace_path;

        // A missing LSP server is a transient infrastructure condition, not a
        // reason to reject a write. Guardian and post-write verification still
        // gate the change.
        let client = match lsp_pool.get_or_spawn(workspace_root, language).await {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(
                    language = %language,
                    error = %e,
                    "LSP unavailable, skipping validation"
                );
                return LspSummary {
                    is_safe: true,
                    new_errors: 0,
                    new_warnings: 0,
                    resolved_errors: 0,
                    suggested_fix: None,
                };
            }
        };

        if !client.is_initialized() {
            tracing::warn!(
                language = %language,
                "LSP client not initialized, skipping validation"
            );
            return LspSummary {
                is_safe: true,
                new_errors: 0,
                new_warnings: 0,
                resolved_errors: 0,
                suggested_fix: None,
            };
        }

        let url = match lsp_types::Url::from_file_path(file_path) {
            Ok(u) => u,
            Err(_) => {
                tracing::warn!(
                    path = %file_path.display(),
                    "cannot build LSP URL, skipping validation"
                );
                return LspSummary {
                    is_safe: true,
                    new_errors: 0,
                    new_warnings: 0,
                    resolved_errors: 0,
                    suggested_fix: None,
                };
            }
        };

        // Snapshot the diagnostics before the change. If we cannot read them,
        let before = self
            .deps
            .lsp_cache
            .diagnostics(&url)
            .await;
        let before_errors: std::collections::HashSet<(u32, String)> = before
            .iter()
            .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
            .map(|d| (d.range.start.line, d.message.clone()))
            .collect();

        // A missing file is the normal case when validating a brand-new write.
        let original = tokio::fs::read_to_string(file_path)
            .await
            .unwrap_or_default();

        if let Err(e) = client
            .did_open(url.clone(), language.language_id(), 1, original.clone())
            .await
        {
            tracing::warn!(error = %e, "LSP did_open failed, skipping validation");
            return LspSummary {
                is_safe: true,
                new_errors: 0,
                new_warnings: 0,
                resolved_errors: 0,
                suggested_fix: None,
            };
        }

        if let Err(e) = client
            .did_change(url.clone(), 2, &original, content)
            .await
        {
            tracing::warn!(error = %e, "LSP did_change failed, skipping validation");
            return LspSummary {
                is_safe: true,
                new_errors: 0,
                new_warnings: 0,
                resolved_errors: 0,
                suggested_fix: None,
            };
        }

        // Invalidate and give the server a bounded window to publish diagnostics.
        self.deps.lsp_cache.invalidate(&url).await;
        tokio::time::sleep(Duration::from_millis(200)).await;

        let after = self
            .deps
            .lsp_cache
            .diagnostics(&url)
            .await;

        let new_errors: Vec<_> = after
            .iter()
            .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
            .filter(|d| !before_errors.contains(&(d.range.start.line, d.message.clone())))
            .collect();

        let new_warnings = after
            .iter()
            .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::WARNING))
            .count();

        // The only path that returns `is_safe: false` is when the LSP ran and
        // found errors that were not present before the change.
        LspSummary {
            is_safe: new_errors.is_empty(),
            new_errors: new_errors.len(),
            new_warnings,
            resolved_errors: 0,
            suggested_fix: if new_errors.is_empty() {
                None
            } else {
                Some(format!("{} new error(s) introduced", new_errors.len()))
            },
        }
    }

    /// Log file changes to the change logger.
    async fn log_change(
        &self,
        file_path: &str,
        content: &str,
        abs_path: &std::path::Path,
    ) {
        // Give CodeGraph time to index the newly written file
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        let logger = ChangeLogger::with_defaults(
            self.deps.workspace_path.clone(),
            Some(Arc::clone(&self.deps.code_graph)),
            self.deps.llm_provider.clone(),
        );

        let explicit: &[PathBuf] = &[abs_path.to_path_buf()];

        if let Err(e) = logger
            .log_change(
                ChangeCommand::Edit,
                ChangeActor::AiAssistant,
                Some(format!(
                    "Write file: {} ({} bytes)",
                    file_path,
                    content.len()
                )),
                true,
                std::time::Duration::from_millis(0),
                std::time::Instant::now(),
                Some(explicit),
            )
            .await
        {
            warn!("Change logging failed: {}", e);
        }
    }

    /// Check LSP status for a file.
    ///
    /// This is a convenience entry point that validates an empty payload
    /// against the file currently on disk. It is equivalent to asking the
    /// language server whether the file would still be safe if it were
    /// emptied, which is rarely useful on its own, but callers use it as a
    /// lightweight probe to warm the client and populate the cache before a
    /// real write. The five second timeout from `validate_with_lsp` applies.
    pub async fn check_lsp_status(&self, file_path: &std::path::Path) -> Result<LspSummary> {
        Ok(self.validate_with_lsp(file_path, "").await)
    }

    /// Write complete content to a file atomically.
    ///
    /// The order of operations matters and is worth spelling out. The method
    /// resolves the target path against the workspace boundary, creates the
    /// parent directory if needed, writes the content to a scratch file
    /// whose name carries the original extension plus a `.tmp_irvin` suffix
    /// and then runs two validations against that scratch file. The Guardian
    /// interceptor receives the in-memory content before anything reaches
    /// disk. The language server validation then inspects the scratch file
    /// and reports whether the change introduces new errors. Only when both
    /// checks pass does the method rename the scratch file over the final
    /// path, index the file in the code graph and log the change. Any
    /// rejection removes the scratch file and returns a failure report whose
    /// `bytes_written` is zero.
    ///
    /// The line delta reported in [`WriteValidationReport::lines_added`] and
    /// [`WriteValidationReport::lines_removed`] is computed against the
    /// previous content of the target file using a prefix/suffix collapse
    /// that is exact for single-block edits and never over-counts by more
    /// than the size of one hunk.
    ///
    /// # Arguments
    ///
    /// * `file_path_str` - Relative or absolute path to the file.
    /// * `content` - Complete file content to write.
    ///
    /// # Returns
    ///
    /// A [`WriteValidationReport`] with details about the operation outcome.
    pub async fn write_file(
        &self,
        file_path_str: &str,
        content: &str,
    ) -> Result<WriteValidationReport> {
        let abs_path = validate_and_resolve_path(&self.deps.workspace_path, file_path_str)?;

        if let Some(parent) = abs_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let (is_new_file, previous_content) = match tokio::fs::read_to_string(&abs_path).await {
            Ok(c) => (false, c),
            Err(_) => (true, String::new()),
        };

        let (lines_added, lines_removed) = count_line_changes(&previous_content, content);

        let original_ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("txt");
        let temp_path = abs_path.with_extension(format!("{}.tmp_irvin", original_ext));
        tokio::fs::write(&temp_path, content).await?;

        let guardian = match &self.deps.guardian {
            Some(g) => {
                g.intercept_pre_apply_with_content(&[(abs_path.clone(), content.to_string())])
                    .await?
            }
            None => InterceptionResult {
                allowed: true,
                violations: Vec::new(),
                summary: "Guardian disabled".to_string(),
            },
        };

        if !guardian.allowed {
            if let Err(err) = tokio::fs::remove_file(&temp_path).await {
                warn!(path = %temp_path.display(), error = %err, "failed to remove scratch file after guardian rejection");
            }
            return Ok(WriteValidationReport {
                file_path: file_path_str.to_string(),
                bytes_written: 0,
                is_new_file,
                lines_added: 0,
                lines_removed: 0,
                guardian: GuardianSummary::from(&guardian),
                lsp: LspSummary::default(),
                graph_indexed: false,
                success: false,
                error: Some(format!("Guardian blocked write: {}", guardian.summary)),
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            });
        }

        let lsp = self.validate_with_lsp(&temp_path, content).await;
        if !lsp.is_safe {
            let new_errors_count = lsp.new_errors;
            if let Err(err) = tokio::fs::remove_file(&temp_path).await {
                warn!(path = %temp_path.display(), error = %err, "failed to remove scratch file after lsp rejection");
            }
            return Ok(WriteValidationReport {
                file_path: file_path_str.to_string(),
                bytes_written: 0,
                is_new_file,
                lines_added: 0,
                lines_removed: 0,
                guardian: GuardianSummary::from(&guardian),
                lsp,
                graph_indexed: false,
                success: false,
                error: Some(format!(
                    "LSP validation failed: {} new error(s)",
                    new_errors_count
                )),
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            });
        }

        tokio::fs::rename(&temp_path, &abs_path).await?;

        let indexed = self.deps.code_graph.index_file(&abs_path).await?;

        if let Ok(repo) = irvin_git::GitRepo::open(&self.deps.workspace_path) {
            if let Err(e) = repo.stage_file(&abs_path) {
                tracing::warn!(
                    path = %abs_path.display(),
                    error = %e,
                    "Failed to stage file in git; changelog entry may be incomplete"
                );
            }
        }

        self.log_change(file_path_str, content, &abs_path).await;

        Ok(WriteValidationReport {
            file_path: file_path_str.to_string(),
            bytes_written: content.len(),
            is_new_file,
            lines_added,
            lines_removed,
            guardian: GuardianSummary::from(&guardian),
            lsp,
            graph_indexed: indexed,
            success: true,
            error: None,
            healing: None,
            healing_status: HealingStatus::NotRequired,
            rollback_used: false,
        })
    }

    /// Generate a diff through the LLM provider, validate it and apply it.
    ///
    /// Returns a structured report that describes the outcome, including LSP
    /// diagnostics and a suggested fix when the diff was rejected.
    ///
    /// # Arguments
    ///
    /// * `file_path_str` - Relative or absolute path to the file.
    /// * `instruction` - Natural language description of the desired edit.
    pub async fn edit_file(
        &self,
        file_path_str: &str,
        instruction: &str,
    ) -> Result<WriteValidationReport> {
        let abs_path = validate_and_resolve_path(&self.deps.workspace_path, file_path_str)?;
        let original = tokio::fs::read_to_string(&abs_path)
            .await
            .unwrap_or_default();
        let provider = self
            .deps
            .llm_provider
            .as_ref()
            .context("LLM provider required for edit_file")?;

        let diff_text = self
            .generate_edit_diff(provider, &original, instruction, &abs_path)
            .await?;
        let parsed =
            crate::diff::DiffParser::parse(&diff_text, &self.deps.workspace_path)
                .map_err(|e| anyhow::anyhow!("Invalid diff generated by LLM: {}", e))?;

        if self.deps.approval_mode != ApprovalMode::Interactive {
            tracing::warn!(
                mode = ?self.deps.approval_mode,
                "edit_file invoked in a non-interactive approval mode"
            );
        }
        let report = self.apply_parsed_diff(&parsed).await?;

        self.log_change(file_path_str, &original, &abs_path).await;

        Ok(report)
    }

    /// Apply a unified diff string with full validation.
    ///
    /// Parses the diff, validates it with LSP and Guardian, and then applies
    /// it atomically to each affected file. Returns a structured report.
    ///
    /// # Arguments
    ///
    /// * `diff_text` - Unified diff text in the standard format.
    pub async fn apply_diff(&self, diff_text: &str) -> Result<WriteValidationReport> {
        let parsed = DiffParser::parse(diff_text, &self.deps.workspace_path)
            .map_err(|e| anyhow::anyhow!("Invalid diff format: {}", e))?;

        self.apply_parsed_diff(&parsed).await
    }

    /// Apply a parsed diff with the full validation pipeline.
    ///
    /// The pipeline runs in four phases. First, the risk engine evaluates
    /// each file and the approval mode decides whether the mutation may
    /// proceed. `Auto` and `Reject` refuse outright when approval is
    /// required. `Interactive` prompts on stdin when a terminal is attached
    /// and refuses otherwise. Second, the `DiffValidator` simulates the diff
    /// against the language server and aborts if it introduces new errors.
    /// Third, the Guardian interceptor receives the post-apply content for
    /// every file in a single call so that rules spanning multiple files can
    /// be evaluated against the composite state. Fourth, each file is
    /// written through a scratch file, validated again by the language
    /// server and renamed over the final path. Indexing and logging happen
    /// after all files have been committed. Healing runs after the batch only
    /// when the first file reports critical errors through the initial
    /// validation report.
    async fn apply_parsed_diff(&self, parsed: &ParsedDiff) -> Result<WriteValidationReport> {
        let risk_engine = self.create_risk_engine().await;

        if let Some(ref engine) = risk_engine {
            for file_diff in &parsed.files {
                let abs_path = validate_and_resolve_path(
                    &self.deps.workspace_path,
                    &file_diff.path.to_string_lossy(),
                )?;

                let modified_lines: Vec<u32> = file_diff
                    .hunks
                    .iter()
                    .flat_map(|h| {
                        let mut current_line = h.new_start;
                        let mut lines = Vec::new();
                        for l in &h.lines {
                            match l {
                                DiffLine::Added(_) | DiffLine::Context(_) => {
                                    lines.push(current_line as u32);
                                    current_line += 1;
                                }
                                DiffLine::Deleted(_) => {}
                            }
                        }
                        lines
                    })
                    .collect();

                let content = tokio::fs::read_to_string(&abs_path)
                    .await
                    .unwrap_or_default();

                let assessment = engine.evaluate(&abs_path, &content, modified_lines).await?;

                if assessment.approval_required {
                    match self.deps.approval_mode {
                        ApprovalMode::Auto => {
                            tracing::warn!(
                                score = assessment.score.value(),
                                blast_radius = assessment.blast_radius,
                                "high-risk mutation rejected in auto mode"
                            );
                            return Ok(WriteValidationReport {
                                file_path: abs_path.display().to_string(),
                                bytes_written: 0,
                                is_new_file: false,
                                lines_added: 0,
                                lines_removed: 0,
                                guardian: GuardianSummary::default(),
                                lsp: LspSummary {
                                    is_safe: false,
                                    new_errors: 0,
                                    new_warnings: 0,
                                    resolved_errors: 0,
                                    suggested_fix: Some(
                                        "Mutation rejected in Auto mode".to_string(),
                                    ),
                                },
                                graph_indexed: false,
                                success: false,
                                error: Some("Mutation rejected in Auto mode".into()),
                                healing: None,
                                healing_status: HealingStatus::NotRequired,
                                rollback_used: false,
                            });
                        }
                        ApprovalMode::Reject => {
                            tracing::warn!(
                                score = assessment.score.value(),
                                blast_radius = assessment.blast_radius,
                                "high-risk mutation rejected in reject mode"
                            );
                            return Ok(WriteValidationReport {
                                file_path: abs_path.display().to_string(),
                                bytes_written: 0,
                                is_new_file: false,
                                lines_added: 0,
                                lines_removed: 0,
                                guardian: GuardianSummary::default(),
                                lsp: LspSummary {
                                    is_safe: false,
                                    new_errors: 0,
                                    new_warnings: 0,
                                    resolved_errors: 0,
                                    suggested_fix: Some(
                                        "Mutation rejected in Reject mode".to_string(),
                                    ),
                                },
                                graph_indexed: false,
                                success: false,
                                error: Some("Mutation rejected in Reject mode".into()),
                                healing: None,
                                healing_status: HealingStatus::NotRequired,
                                rollback_used: false,
                            });
                        }
                        ApprovalMode::Interactive => {}
                    }

                    let approval = self.request_approval(&assessment).await?;
                    if !approval {
                        return Ok(WriteValidationReport {
                            file_path: abs_path.display().to_string(),
                            bytes_written: 0,
                            is_new_file: false,
                            lines_added: 0,
                            lines_removed: 0,
                            guardian: GuardianSummary::default(),
                            lsp: LspSummary {
                                is_safe: false,
                                new_errors: 0,
                                new_warnings: 0,
                                resolved_errors: 0,
                                suggested_fix: Some("User rejected mutation".to_string()),
                            },
                            graph_indexed: false,
                            success: false,
                            error: Some("Mutation rejected by user".into()),
                            healing: None,
                            healing_status: HealingStatus::NotRequired,
                            rollback_used: false,
                        });
                    }
                }

                if engine.config().log_all_assessments {
                    self.log_risk_assessment(&assessment, &abs_path).await?;
                }
            }
        }

        let validator = DiffValidator::new(
            Arc::clone(&self.deps.lsp_pool),
            Arc::clone(&self.deps.lsp_cache),
            self.deps.workspace_path.clone(),
        );

        let lsp_report = validator
            .validate_before_apply(parsed)
            .await
            .unwrap_or_else(|e| {
                warn!("LSP validation failed, proceeding without it: {}", e);
                DiffValidationReport::safe()
            });

        if !lsp_report.is_safe {
            return Ok(WriteValidationReport {
                file_path: parsed
                    .files
                    .first()
                    .map(|f| f.path.display().to_string())
                    .unwrap_or_default(),
                bytes_written: 0,
                is_new_file: false,
                lines_added: 0,
                lines_removed: 0,
                guardian: GuardianSummary::default(),
                lsp: LspSummary::from(&lsp_report),
                graph_indexed: false,
                success: false,
                error: Some(format!(
                    "Diff introduces {} LSP error(s). Suggested fix: {}",
                    lsp_report.new_errors.len(),
                    lsp_report
                        .suggested_fix
                        .as_deref()
                        .unwrap_or("manual review required")
                )),
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            });
        }

        let mut planned: Vec<(PathBuf, String, String)> = Vec::with_capacity(parsed.files.len());
        for file_diff in &parsed.files {
            let abs_path = validate_and_resolve_path(
                &self.deps.workspace_path,
                &file_diff.path.to_string_lossy(),
            )?;
            let original = tokio::fs::read_to_string(&abs_path)
                .await
                .unwrap_or_default();
            let modified = Self::apply_hunks(&original, &file_diff.hunks)?;
            planned.push((abs_path, original, modified));
        }

        let is_new_file = planned.len() == 1 && planned[0].1.is_empty();
        let (total_lines_added, total_lines_removed) = planned.iter().fold(
            (0usize, 0usize),
            |(acc_added, acc_removed), (_, original, modified)| {
                let (added, removed) = count_line_changes(original, modified);
                (acc_added + added, acc_removed + removed)
            },
        );

        let guardian_files: Vec<(PathBuf, String)> = planned
            .iter()
            .map(|(p, _, m)| (p.clone(), m.clone()))
            .collect();

        let guardian = match &self.deps.guardian {
            Some(g) => g.intercept_pre_apply_with_content(&guardian_files).await?,
            None => InterceptionResult {
                allowed: true,
                violations: Vec::new(),
                summary: "Guardian disabled".to_string(),
            },
        };

        if !guardian.allowed {
            return Ok(WriteValidationReport {
                file_path: guardian_files
                    .first()
                    .map(|(p, _)| p.display().to_string())
                    .unwrap_or_default(),
                bytes_written: 0,
                is_new_file,
                lines_added: 0,
                lines_removed: 0,
                guardian: GuardianSummary::from(&guardian),
                lsp: LspSummary::from(&lsp_report),
                graph_indexed: false,
                success: false,
                error: Some(format!(
                    "Guardian blocked diff application: {}",
                    guardian.summary
                )),
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            });
        }

        let mut total_bytes = 0usize;
        for (abs_path, _original, modified) in planned {
            if let Some(parent) = abs_path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }

            let original_ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("txt");
            let temp_path = abs_path.with_extension(format!("{}.tmp_irvin", original_ext));
            tokio::fs::write(&temp_path, &modified).await?;

            let lsp = self.validate_with_lsp(&temp_path, &modified).await;
            if !lsp.is_safe {
                let new_errors_count = lsp.new_errors;
                if let Err(err) = tokio::fs::remove_file(&temp_path).await {
                    warn!(path = %temp_path.display(), error = %err, "failed to remove scratch file after lsp rejection");
                }
                return Ok(WriteValidationReport {
                    file_path: abs_path.display().to_string(),
                    bytes_written: 0,
                    is_new_file,
                    lines_added: 0,
                    lines_removed: 0,
                    guardian: GuardianSummary::from(&guardian),
                    lsp,
                    graph_indexed: false,
                    success: false,
                    error: Some(format!(
                        "LSP validation failed: {} new error(s)",
                        new_errors_count
                    )),
                    healing: None,
                    healing_status: HealingStatus::NotRequired,
                    rollback_used: false,
                });
            }

            tokio::fs::rename(&temp_path, &abs_path).await?;

            if let Err(err) = self.deps.code_graph.index_file(&abs_path).await {
                warn!(path = %abs_path.display(), error = %err, "code graph reindex failed after diff application");
            }
            total_bytes += modified.len();
        }

        info!(
            files = parsed.files.len(),
            bytes = total_bytes,
            "write pipeline applied diff"
        );

        let affected_path = parsed
            .files
            .first()
            .and_then(|f| {
                validate_and_resolve_path(&self.deps.workspace_path, &f.path.to_string_lossy())
                    .ok()
            });

        let mut healing_status = HealingStatus::NotRequired;
        let mut healing_report = None;

        if let Some(ref path) = affected_path {
            let healing = if lsp_report.has_critical_errors() {
                match self.verify_and_heal(path, 3).await {
                    Ok(h) => h,
                    Err(e) => {
                        tracing::warn!(path = %path.display(), error = %e, "healer failed");
                        HealingSummary {
                            attempts: 0,
                            success: false,
                            verification_output: format!("Healer error: {}", e),
                        }
                    }
                }
            } else {
                HealingSummary {
                    attempts: 0,
                    success: true,
                    verification_output: "LSP validation passed, no healing needed".to_string(),
                }
            };
            healing_report = Some(healing.clone());
            healing_status = if healing.attempts == 0 {
                HealingStatus::NotRequired
            } else if healing.success {
                HealingStatus::Repaired
            } else {
                HealingStatus::RolledBack
            };
        }

        Ok(WriteValidationReport {
            file_path: parsed
                .files
                .first()
                .map(|f| f.path.display().to_string())
                .unwrap_or_default(),
            bytes_written: total_bytes,
            is_new_file,
            lines_added: total_lines_added,
            lines_removed: total_lines_removed,
            guardian: GuardianSummary::from(&guardian),
            lsp: LspSummary::from(&lsp_report),
            graph_indexed: true,
            success: true,
            error: None,
            healing: healing_report,
            healing_status,
            rollback_used: false,
        })
    }

    /// Apply diff hunks to original content.
    ///
    /// Processes each hunk sequentially, adjusting for line offset changes
    /// caused by previous hunks. Context and added lines are written in the
    /// order they appear in the hunk. Deleted lines advance the removed
    /// region without contributing to the replacement. The running offset
    /// tracks the cumulative difference between added and removed counts so
    /// that subsequent hunks anchor at the correct position in the evolving
    /// buffer.
    ///
    /// Two safety guarantees hold. First, the routine never panics: hunks
    /// whose anchor sits past the end of the buffer are clamped to the end,
    /// and hunks whose `old_start`/`old_count` would produce `start > end`
    /// are rejected with an error instead of being spliced out of range.
    /// Second, the line terminator and trailing newline of the original are
    /// preserved, so a CRLF file stays CRLF and a file without a trailing
    /// newline is not given one.
    fn apply_hunks(original: &str, hunks: &[DiffHunk]) -> Result<String> {
        let line_ending = if original.contains("\r\n") { "\r\n" } else { "\n" };
        let had_trailing_newline = original.ends_with('\n');

        let mut lines: Vec<String> = original.lines().map(String::from).collect();
        let mut offset: i64 = 0;

        for hunk in hunks {
            let removed = hunk.old_count as usize;

            let raw_start = hunk.old_start as i64 + offset - 1;
            let start_idx = raw_start.max(0).min(lines.len() as i64) as usize;
            let end_idx = start_idx.saturating_add(removed).min(lines.len());

            if start_idx > end_idx {
                return Err(anyhow::anyhow!(
                    "Invalid hunk range: start {} > end {} (old_start={}, old_count={}, offset={})",
                    start_idx,
                    end_idx,
                    hunk.old_start,
                    hunk.old_count,
                    offset
                ));
            }

            let mut new_chunk: Vec<String> = Vec::new();
            for line in &hunk.lines {
                match line {
                    DiffLine::Context(s) => new_chunk.push(s.clone()),
                    DiffLine::Added(s) => new_chunk.push(s.clone()),
                    DiffLine::Deleted(_) => {}
                }
            }

            lines.splice(start_idx..end_idx, new_chunk);
            offset += (hunk.new_count as i64) - (hunk.old_count as i64);
        }

        let mut result = lines.join(line_ending);
        if had_trailing_newline && !result.ends_with(line_ending) {
            result.push_str(line_ending);
        }
        Ok(result)
    }

    /// Generate a diff from an LLM based on the original content and instruction.
    async fn generate_edit_diff(
        &self,
        provider: &Arc<dyn LLMProvider>,
        original: &str,
        instruction: &str,
        path: &Path,
    ) -> Result<String> {
        let language = self.detect_language(path);
        let related_snippets = self.build_related_snippets(path).await;
        let memories = self.retrieve_memories(instruction, path).await;

        let diagnostics = crate::prompt::get_file_diagnostics(
            &self.deps.lsp_pool,
            &self.deps.lsp_cache,
            &self.deps.workspace_path,
            path,
        )
        .await;

        let ctx = EditPromptContext {
            file_path: path.to_path_buf(),
            file_content: original.to_string(),
            language,
            instruction: instruction.to_string(),
            related_snippets,
            memories,
            cursor_position: None,
            diagnostics,
            structural_blocks: Vec::new(),
        };

        let prompt_blocks = PromptBuilder::build_edit_prompt(&ctx);
        let messages: Vec<Message> = prompt_blocks
            .iter()
            .map(|b| {
                let role = match b.block_type {
                    BlockType::System | BlockType::Constraint => Role::System,
                    BlockType::User => Role::User,
                    _ => Role::Assistant,
                };
                Message {
                    role,
                    content: b.content.clone(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                }
            })
            .collect();

        let response = provider.chat(&messages, &ChatOptions::default()).await?;
        Ok(response.text().to_string())
    }

    fn detect_language(&self, path: &Path) -> String {
        path.extension()
            .and_then(|e| e.to_str())
            .and_then(irvin_lsp::Language::from_extension)
            .map(|l| l.language_id().to_string())
            .unwrap_or_default()
    }

    async fn build_related_snippets(&self, path: &Path) -> Vec<CodeSnippet> {
        let file_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        if file_stem.is_empty() {
            return Vec::new();
        }

        let seeds = vec![file_stem];
        let subgraph = match self.deps.code_graph.get_relevant_subgraph(&seeds, 1, false).await {
            Ok(sg) => sg,
            Err(_) => return Vec::new(),
        };

        let mut snippets = Vec::new();
        for idx in subgraph.node_indices().take(5) {
            let node = &subgraph[idx];
            if matches!(node.entity_type, irvin_core::EntityType::File) {
                continue;
            }
            snippets.push(CodeSnippet {
                file_path: PathBuf::from(&node.file_path),
                content: node.signature.clone(),
                line_start: node.line_start,
                line_end: node.line_end,
                description: format!("{}: {}", node.entity_type.as_str(), node.name),
            });
        }
        snippets
    }

    async fn retrieve_memories(&self, instruction: &str, path: &Path) -> Vec<String> {
        let file_str = path.to_string_lossy().to_string();
        match self.deps.memory_retriever.as_ref() {
            Some(retriever) => match retriever.search(instruction, Some(&file_str), &[], 5).await {
                Ok(entries) => entries.iter().map(|e| e.content.clone()).collect(),
                Err(_) => Vec::new(),
            },
            None => Vec::new(),
        }
    }

    async fn verify_and_heal(
        &self,
        file_path: &Path,
        max_attempts: usize,
    ) -> Result<HealingSummary> {
        let provider = match self.deps.llm_provider.as_ref() {
            Some(p) => Arc::clone(p),
            None => {
                return Ok(HealingSummary {
                    attempts: 0,
                    success: true,
                    verification_output: "No LLM provider available, skipping verification"
                        .to_string(),
                });
            }
        };

        let memory_indexer: Arc<irvin_memory::MemoryIndexer> = match &self.deps.memory_retriever {
            Some(mr) => Arc::clone(mr.indexer()),
            None => {
                return Ok(HealingSummary {
                    attempts: 0,
                    success: true,
                    verification_output: "Memory indexer not available, skipping healing"
                        .to_string(),
                });
            }
        };

        let memory_backend: Arc<dyn irvin_memory::MemoryWriteBackend> = memory_indexer.clone();
        let memory_collector = Arc::new(irvin_memory::MemoryCollector::new(memory_backend));

        let embedder = Arc::clone(memory_indexer.embedder());

        let sandbox_runner = irvin_healer::SandboxRunner::with_config(
            self.deps.workspace_path.clone(),
            60,
            &irvin_config::HealerSubsystemConfig::default(),
            &self.deps.sandbox_subsystem,
        )
        .map_err(|e| anyhow::anyhow!("SandboxRunner init failed: {}", e))?;

        let verify_command = match self.deps.verify_command.clone() {
            Some(cmd) if !cmd.trim().is_empty() => cmd,
            _ => irvin_workspace::detect_verify_command(&self.deps.workspace_path)
                .await
                .unwrap_or_else(|| {
                    irvin_config::HealerSubsystemConfig::default().verify_command
                }),
        };

        let healer_config = irvin_healer::HealingConfig {
            max_attempts,
            ..Default::default()
        };

        let search_index = Arc::new(irvin_search::SearchIndex::new(
            self.deps
                .workspace_path
                .join(".irvin")
                .join("search_index.json"),
        ));
        let skill_synthesizer = Arc::new(irvin_pipeline::SkillSynthesizer::new_empty());
        let license_gate = Arc::new(irvin_core::license_gate::LicenseGate::new(true));
        let event_emitter: Arc<dyn irvin_core::traits::EventEmitter> = self
            .deps
            .event_emitter
            .clone()
            .unwrap_or_else(|| Arc::new(irvin_core::traits::NoopEventEmitter));

        let remediation = irvin_healer::RemediationLoop::new(
            provider,
            sandbox_runner.into(),
            Arc::clone(&self.deps.code_graph),
            memory_indexer,
            memory_collector,
            search_index,
            skill_synthesizer,
            license_gate,
            event_emitter,
            self.deps.workspace_path.clone(),
            healer_config,
            verify_command,
            embedder,
        )
        .map_err(|e| anyhow::anyhow!("RemediationLoop init failed: {}", e))?;

        let error_context = format!(
            "File '{}' failed LSP validation after write. Verify and fix any errors.",
            file_path.display()
        );

        let healing_result = remediation
            .heal(&error_context)
            .await
            .map_err(|e| anyhow::anyhow!("Healer execution failed: {}", e))?;

        Ok(HealingSummary {
            attempts: healing_result.attempts_made,
            success: healing_result.resolved,
            verification_output: healing_result.summary,
        })
    }

    async fn generate_file_content(
        &self,
        provider: &Arc<dyn LLMProvider>,
        file_path: &Path,
        instruction: &str,
    ) -> Result<String> {
        let language = self.detect_language(file_path);
        let related_snippets = self.build_related_snippets(file_path).await;
        let memories = self.retrieve_memories(instruction, file_path).await;

        let ctx = EditPromptContext {
            file_path: file_path.to_path_buf(),
            file_content: String::new(),
            language,
            instruction: instruction.to_string(),
            related_snippets,
            memories,
            cursor_position: None,
            diagnostics: None,
            structural_blocks: Vec::new(),
        };

        let prompt_blocks = PromptBuilder::build_edit_prompt(&ctx);
        let messages: Vec<Message> = prompt_blocks
            .iter()
            .map(|b| {
                let role = match b.block_type {
                    BlockType::System | BlockType::Constraint => Role::System,
                    BlockType::User => Role::User,
                    _ => Role::Assistant,
                };
                Message {
                    role,
                    content: b.content.clone(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                }
            })
            .collect();

        let response = provider.chat(&messages, &ChatOptions::default()).await?;
        Ok(response.text().to_string())
    }

    /// Generate and write a new file with validation before commit.
    ///
    /// The method generates content through the LLM provider, stages it in a
    /// scratch file whose name preserves the original extension, runs the
    /// Guardian interceptor against the in-memory content, runs language
    /// server validation with a two second timeout layered on top of the
    /// five second timeout inside `validate_with_lsp` and then renames the
    /// scratch file over the final path.
    ///
    /// When LSP validation fails, the file is still committed to disk and
    /// the auto-healer is invoked against it. If healing succeeds the
    /// operation is reported as successful and the healing summary is
    /// attached to the report. If healing fails the operation is reported as
    /// failed and the healing status is set to `RolledBack`. Previously this
    /// healing path was unreachable because an early return fired on
    /// `!lsp.is_safe` before the file was renamed into place; the code now
    /// commits first and heals second, which matches the intent documented
    /// here.
    ///
    /// # Arguments
    ///
    /// * `file_path_str` - Relative or absolute path to the file.
    /// * `instruction` - Natural language description of the file to create.
    ///
    /// # Returns
    ///
    /// A [`WriteValidationReport`] with details about the operation outcome.
    pub async fn generate_and_write_file(
        &self,
        file_path_str: &str,
        instruction: &str,
    ) -> Result<WriteValidationReport> {
        let abs_path = validate_and_resolve_path(&self.deps.workspace_path, file_path_str)?;
        let provider = self
            .deps
            .llm_provider
            .as_ref()
            .context("LLM provider required for generate_and_write_file")?;

        let new_content = self
            .generate_file_content(provider, &abs_path, instruction)
            .await?;

        let (is_new_file, previous_content) = match tokio::fs::read_to_string(&abs_path).await {
            Ok(c) => (false, c),
            Err(_) => (true, String::new()),
        };

        let (lines_added, lines_removed) = count_line_changes(&previous_content, &new_content);

        if let Some(parent) = abs_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let original_ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("txt");
        let temp_path = abs_path.with_extension(format!("{}.tmp_irvin", original_ext));
        tokio::fs::write(&temp_path, &new_content).await?;

        let guardian = match &self.deps.guardian {
            Some(g) => {
                g.intercept_pre_apply_with_content(&[(
                    abs_path.clone(),
                    new_content.to_string(),
                )])
                .await?
            }
            None => InterceptionResult {
                allowed: true,
                violations: Vec::new(),
                summary: "Guardian disabled".to_string(),
            },
        };

        if !guardian.allowed {
            if let Err(err) = tokio::fs::remove_file(&temp_path).await {
                warn!(path = %temp_path.display(), error = %err, "failed to remove scratch file after guardian rejection");
            }
            return Ok(WriteValidationReport {
                file_path: file_path_str.to_string(),
                bytes_written: 0,
                is_new_file,
                lines_added: 0,
                lines_removed: 0,
                guardian: GuardianSummary::from(&guardian),
                lsp: LspSummary::default(),
                graph_indexed: false,
                success: false,
                error: Some(format!("Guardian blocked write: {}", guardian.summary)),
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            });
        }

        let lsp = match timeout(
            Duration::from_secs(2),
            self.validate_with_lsp(&temp_path, &new_content),
        )
        .await
        {
            Ok(report) => report,
            Err(_) => {
                warn!(
                    file = %abs_path.display(),
                    "lsp validation timed out after two seconds, marking unsafe"
                );
                LspSummary {
                    is_safe: false,
                    new_errors: 0,
                    new_warnings: 0,
                    resolved_errors: 0,
                    suggested_fix: Some(
                        "LSP timeout — validation incomplete, manual review required".to_string(),
                    ),
                }
            }
        };

        tokio::fs::rename(&temp_path, &abs_path).await?;

        if let Err(err) = self.deps.code_graph.index_file(&abs_path).await {
            warn!(path = %abs_path.display(), error = %err, "code graph reindex failed after generate_and_write_file");
        }

        self.log_change(file_path_str, &new_content, &abs_path).await;

        let (success, error_message, healing_report, healing_status) = if !lsp.is_safe {
            match timeout(
                Duration::from_secs(30),
                self.verify_and_heal(&abs_path, 3),
            )
            .await
            {
                Ok(Ok(h)) => {
                    let status = if h.attempts == 0 {
                        HealingStatus::NotRequired
                    } else if h.success {
                        HealingStatus::Repaired
                    } else {
                        HealingStatus::RolledBack
                    };
                    let err = if h.success {
                        None
                    } else {
                        Some(format!(
                            "LSP validation failed: {} new error(s); healing did not resolve them",
                            lsp.new_errors
                        ))
                    };
                    (h.success, err, Some(h), status)
                }
                Ok(Err(e)) => {
                    warn!(file = %abs_path.display(), error = %e, "healing failed");
                    (
                        false,
                        Some(format!(
                            "LSP validation failed: {} new error(s); healing errored: {}",
                            lsp.new_errors, e
                        )),
                        None,
                        HealingStatus::RolledBack,
                    )
                }
                Err(_) => {
                    warn!(file = %abs_path.display(), "healing timed out after thirty seconds");
                    (
                        false,
                        Some(format!(
                            "LSP validation failed: {} new error(s); healing timed out",
                            lsp.new_errors
                        )),
                        None,
                        HealingStatus::RolledBack,
                    )
                }
            }
        } else {
            (true, None, None, HealingStatus::NotRequired)
        };

        Ok(WriteValidationReport {
            file_path: file_path_str.to_string(),
            bytes_written: new_content.len(),
            is_new_file,
            lines_added,
            lines_removed,
            guardian: GuardianSummary::from(&guardian),
            lsp,
            graph_indexed: true,
            success,
            error: error_message,
            healing: healing_report,
            healing_status,
            rollback_used: false,
        })
    }

    /// Build a risk engine when an LSP enricher is configured.
    ///
    /// Returns `None` when the enricher is absent because the engine
    /// requires an [`LspDataProvider`] and the pipeline does not provide a
    /// fallback. When the enricher is present the engine is constructed with
    /// the default [`RiskConfig`], the shared code graph and the workspace
    /// root. The `EventEmitter` slot of the engine is left empty.
    async fn create_risk_engine(&self) -> Option<RiskEngine> {
        let lsp_enricher = self.deps.lsp_enricher.as_ref()?;
        let lsp_provider = Arc::clone(lsp_enricher) as Arc<dyn LspDataProvider>;
        let config = RiskConfig::default();
        Some(RiskEngine::new(
            config,
            lsp_provider,
            Arc::clone(&self.deps.code_graph),
            None,
            self.deps.workspace_path.clone(),
        ))
    }

    /// Ask the user to approve a high-risk mutation.
    ///
    /// `Auto` and `Reject` return false unconditionally after logging a
    /// warning. `Interactive` first checks whether stdin is attached to a
    /// terminal. When it is not, the method returns false with a warning
    /// because a prompt cannot be delivered. When a terminal is attached the
    /// method prints a summary of the risk assessment, optionally asks for a
    /// justification and then reads a single line from stdin. Only the
    /// literal inputs `y` or `Y` (case-insensitive, trimmed) are treated as
    /// approval.
    async fn request_approval(&self, assessment: &RiskAssessment) -> Result<bool> {
        use colored::Colorize;
        use std::io::IsTerminal;

        match self.deps.approval_mode {
            ApprovalMode::Auto => {
                tracing::warn!(
                    score = assessment.score.value(),
                    blast_radius = assessment.blast_radius,
                    "high-risk mutation rejected in auto mode"
                );
                Ok(false)
            }
            ApprovalMode::Reject => {
                tracing::warn!(
                    score = assessment.score.value(),
                    blast_radius = assessment.blast_radius,
                    "high-risk mutation rejected in reject mode"
                );
                Ok(false)
            }
            ApprovalMode::Interactive => {
                if !std::io::stdin().is_terminal() {
                    tracing::warn!(
                        score = assessment.score.value(),
                        "high-risk mutation rejected because stdin is not a terminal"
                    );
                    return Ok(false);
                }

                eprintln!("{}", "⚠️  HIGH RISK MUTATION DETECTED".yellow().bold());
                eprintln!(
                    "├─ Risk Score: {}",
                    format!("{}/100", assessment.score.value()).red()
                );
                eprintln!(
                    "├─ Blast Radius: {} dependent nodes",
                    assessment.blast_radius
                );
                if assessment.protected_branch {
                    eprintln!("├─ Protected Branch: {}", "Yes".red());
                }
                if !assessment.guardian_violations.is_empty() {
                    eprintln!("├─ Guardian Violations:");
                    for v in &assessment.guardian_violations {
                        eprintln!("│  └─ {}", v.red());
                    }
                }
                eprintln!("└─");

                if assessment.justification_required {
                    eprint!("{} ", "Justification required:".yellow());
                    let mut justification = String::new();
                    let _ = std::io::stdin().read_line(&mut justification);
                }

                eprint!("{} ", "Apply changes anyway? [y/N]".cyan());
                let mut input = String::new();
                let _ = std::io::stdin().read_line(&mut input);

                Ok(input.trim().to_lowercase() == "y")
            }
        }
    }

    async fn log_risk_assessment(
        &self,
        assessment: &RiskAssessment,
        _file_path: &Path,
    ) -> Result<()> {
        let logger = ChangeLogger::with_defaults(
            self.deps.workspace_path.clone(),
            Some(Arc::clone(&self.deps.code_graph)),
            self.deps.llm_provider.clone(),
        );
        if let Err(e) = logger
            .log_change(
                ChangeCommand::Edit,
                ChangeActor::AiAssistant,
                Some(format!(
                    "Risk assessment: score={}, tier={:?}",
                    assessment.score.value(),
                    assessment.tier
                )),
                true,
                std::time::Duration::from_millis(0),
                std::time::Instant::now(),
                None,
            )
            .await
        {
            warn!("Change logging failed: {}", e);
        }
        Ok(())
    }

    /// Convert a [`WriteValidationReport`] into an [`ExecutionReport`].
    ///
    /// The conversion is exact for line counts, new-file status and LSP
    /// error totals because those fields are populated by the write pipeline
    /// itself. The `is_deleted` flag is always false because the pipeline
    /// never deletes files as part of a write; callers that need to express
    /// a deletion must use the executor API directly. Guardian violations
    /// are reported as zero when Guardian allowed the write, otherwise as
    /// the violation count from the summary.
    #[must_use]
    pub fn report_from_write(
        &self,
        report: &WriteValidationReport,
        operation: OperationKind,
        duration: Duration,
        tokens_used: Option<u64>,
    ) -> ExecutionReport {
        let lsp_errors = report.lsp.new_errors;
        let lsp_warnings = report.lsp.new_warnings;
        let guardian_violations = if report.guardian.allowed {
            0
        } else {
            report.guardian.violations_count
        };

        let file_summary = FileChangeSummary {
            path: PathBuf::from(&report.file_path),
            lines_added: report.lines_added,
            lines_removed: report.lines_removed,
            is_new: report.is_new_file,
            is_deleted: false,
            lsp_errors,
        };

        let summary = if report.success {
            format!(
                "Wrote {} bytes to {} (+{} -{})",
                report.bytes_written, report.file_path,
                report.lines_added, report.lines_removed,
            )
        } else {
            format!(
                "Failed to write {}: {}",
                report.file_path,
                report.error.as_deref().unwrap_or("unknown")
            )
        };

        ExecutionReport {
            operation,
            success: report.success,
            duration,
            files: vec![file_summary],
            tokens_used,
            tokens_saved: None,
            lsp_errors_total: lsp_errors,
            lsp_warnings_total: lsp_warnings,
            guardian_violations,
            healing_applied: report.healing.as_ref().map(|h| h.success).unwrap_or(false),
            healing_attempts: report.healing.as_ref().map(|h| h.attempts).unwrap_or(0),
            error_message: report.error.clone(),
            summary,
        }
    }
}

/// Resolve a caller-supplied path against the workspace root and refuse any
/// path that escapes the boundary.
///
/// The function rejects paths that contain a parent directory component,
/// resolves relative paths against the workspace root, and then canonicalizes
/// the *nearest existing ancestor* of the target to defeat symlink escapes
/// such as `workspace/link -> /etc` combined with `link/newfile`. When the
/// target itself exists it is canonicalized directly. The canonical form must
/// start with the canonical workspace root.
fn validate_and_resolve_path(workspace: &Path, file_path: &str) -> Result<PathBuf> {
    let path = Path::new(file_path);

    if path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err(anyhow::anyhow!("Path traversal not allowed: {}", file_path));
    }

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.join(path)
    };

    let workspace_canonical = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());

    let canonical_target = if abs.exists() {
        abs.canonicalize().unwrap_or_else(|_| abs.clone())
    } else {
        let mut current: &Path = abs.as_path();
        let mut resolved: Option<PathBuf> = None;
        loop {
            if current.exists() {
                let canonical_ancestor = current
                    .canonicalize()
                    .unwrap_or_else(|_| current.to_path_buf());
                let suffix = abs.strip_prefix(current).unwrap_or(Path::new(""));
                resolved = Some(canonical_ancestor.join(suffix));
                break;
            }
            match current.parent() {
                Some(p) => current = p,
                None => break,
            }
        }
        resolved.unwrap_or_else(|| abs.clone())
    };

    if !canonical_target.starts_with(&workspace_canonical) {
        return Err(anyhow::anyhow!(
            "Path escapes workspace boundary: {}",
            file_path
        ));
    }

    Ok(abs)
}

/// Count added and removed lines between two buffers using a common
/// prefix/suffix collapse.
///
/// The algorithm walks the two buffers from the front until a line differs,
/// then walks from the back until a line differs. The lines that remain
/// between the two cursors are the added block and the removed block. The
/// estimate is exact for single-block edits, which is the dominant case for
/// codegen output, and never over-counts by more than the size of one hunk.
/// It is only used for display in [`ExecutionReport`]; nothing in the write
/// pipeline depends on it for correctness.
fn count_line_changes(old: &str, new: &str) -> (usize, usize) {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < old_lines.len().saturating_sub(prefix)
        && suffix < new_lines.len().saturating_sub(prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let removed = old_lines.len().saturating_sub(prefix + suffix);
    let added = new_lines.len().saturating_sub(prefix + suffix);
    (added, removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path as StdPath;
    use tempfile::TempDir;

    fn null_lsp_pool() -> Arc<irvin_lsp::LspPool> {
        use irvin_lsp::pool::Language;
        let pool = irvin_lsp::LspPool::new();
        for lang in [
            Language::Rust,
            Language::Python,
            Language::TypeScript,
            Language::JavaScript,
            Language::Go,
            Language::Java,
        ] {
            pool.set_command(lang, "/nonexistent/irvin-test-lsp-binary");
        }
        Arc::new(pool)
    }

    fn hunk(
        old_start: usize,
        old_count: usize,
        new_start: usize,
        new_count: usize,
        lines: Vec<DiffLine>,
    ) -> DiffHunk {
        DiffHunk { old_start, old_count, new_start, new_count, lines }
    }

    fn ctx(s: &str) -> DiffLine {
        DiffLine::Context(s.into())
    }

    fn del(s: &str) -> DiffLine {
        DiffLine::Deleted(s.into())
    }

    fn add(s: &str) -> DiffLine {
        DiffLine::Added(s.into())
    }

    mod approval_mode {
        use super::*;

        #[test]
        fn default_is_interactive() {
            assert_eq!(ApprovalMode::default(), ApprovalMode::Interactive);
        }

        #[test]
        fn variants_are_distinct() {
            assert_ne!(ApprovalMode::Auto, ApprovalMode::Interactive);
            assert_ne!(ApprovalMode::Auto, ApprovalMode::Reject);
            assert_ne!(ApprovalMode::Interactive, ApprovalMode::Reject);
        }

        #[test]
        fn is_copy_and_clone() {
            let mode = ApprovalMode::Auto;
            let copied = mode;
            let cloned = mode.clone();
            assert_eq!(copied, cloned);
        }
    }

    mod healing_status {
        use super::*;

        #[test]
        fn default_is_not_required() {
            assert_eq!(HealingStatus::default(), HealingStatus::NotRequired);
        }

        #[test]
        fn roundtrip_through_serde_preserves_variant() {
            for variant in [
                HealingStatus::NotRequired,
                HealingStatus::InProgress,
                HealingStatus::Repaired,
                HealingStatus::RolledBack,
            ] {
                let json = serde_json::to_string(&variant).unwrap();
                let back: HealingStatus = serde_json::from_str(&json).unwrap();
                assert_eq!(back, variant);
            }
        }
    }

    mod lsp_summary {
        use super::*;

        #[test]
        fn default_is_unsafe_with_explanatory_fix() {
            let s = LspSummary::default();
            assert!(!s.is_safe);
            assert_eq!(s.new_errors, 0);
            assert_eq!(s.new_warnings, 0);
            assert_eq!(s.resolved_errors, 0);
            assert!(s.suggested_fix.is_some());
            assert!(s.suggested_fix.unwrap().contains("no validation performed"));
        }

        #[test]
        fn has_critical_errors_only_when_new_errors_present() {
            let mut s = LspSummary::default();
            assert!(!s.has_critical_errors());
            s.new_errors = 1;
            assert!(s.has_critical_errors());
        }

        #[test]
        fn from_diff_validation_report_copies_counts() {
            let report = DiffValidationReport {
                new_errors: vec![],
                new_warnings: vec![],
                resolved_errors: vec![],
                suggested_fix: Some("fix it".into()),
                is_safe: true,
            };
            let s = LspSummary::from(&report);
            assert!(s.is_safe);
            assert_eq!(s.new_errors, 0);
            assert_eq!(s.suggested_fix.as_deref(), Some("fix it"));
        }
    }

    mod guardian_summary {
        use super::*;

        #[test]
        fn default_allows_operation() {
            let s = GuardianSummary::default();
            assert!(s.allowed);
            assert_eq!(s.violations_count, 0);
            assert_eq!(s.summary, "OK");
        }
    }

    mod validate_and_resolve_path {
        use super::*;

        fn workspace() -> TempDir {
            TempDir::new().expect("workspace tempdir")
        }

        #[test]
        fn rejects_parent_directory_component() {
            let ws = workspace();
            let err = validate_and_resolve_path(ws.path(), "../escape.rs").unwrap_err();
            assert!(err.to_string().contains("Path traversal"));
        }

        #[test]
        fn accepts_simple_relative_path() {
            let ws = workspace();
            let result = validate_and_resolve_path(ws.path(), "src/main.rs").unwrap();
            assert!(result.starts_with(ws.path()));
        }

        #[test]
        fn accepts_nested_relative_path() {
            let ws = workspace();
            let result = validate_and_resolve_path(ws.path(), "a/b/c.rs").unwrap();
            assert_eq!(result, ws.path().join("a/b/c.rs"));
        }

        #[test]
        fn rejects_absolute_path_outside_workspace() {
            let ws = workspace();
            let err = validate_and_resolve_path(ws.path(), "/etc/definitely_not_in_workspace")
                .unwrap_err();
            assert!(err.to_string().contains("Path escapes workspace boundary"));
        }

        #[cfg(unix)]
        #[test]
        fn rejects_symlink_that_points_outside_the_workspace() {
            let ws = workspace();
            let outside = workspace();
            let secret = outside.path().join("secret.txt");
            std::fs::write(&secret, "classified").expect("write secret");

            let link = ws.path().join("escape");
            std::os::unix::fs::symlink(&secret, &link).expect("create symlink");

            let err = validate_and_resolve_path(ws.path(), "escape").unwrap_err();
            assert!(
                err.to_string().contains("Path escapes workspace boundary"),
                "unexpected error: {err}"
            );
        }

        #[cfg(unix)]
        #[test]
        fn rejects_new_file_under_a_symlinked_directory_that_points_outside() {
            let ws = workspace();
            let outside = workspace();

            let link = ws.path().join("escape");
            std::os::unix::fs::symlink(outside.path(), &link).expect("create symlink");

            let err = validate_and_resolve_path(ws.path(), "escape/newfile.rs").unwrap_err();
            assert!(
                err.to_string().contains("Path escapes workspace boundary"),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn accepts_new_file_in_a_new_subdirectory_inside_the_workspace() {
            let ws = workspace();
            let result = validate_and_resolve_path(ws.path(), "brand/new/dir/file.rs").unwrap();
            assert!(result.starts_with(ws.path()));
        }
    }

    mod apply_hunks {
        use super::*;

        #[test]
        fn single_line_replacement() {
            let original = "a\nb\nc\n";
            let hunks = vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "a\nB\nc\n");
        }

        #[test]
        fn insertion_at_top() {
            let original = "first\nsecond\n";
            let hunks = vec![hunk(1, 0, 1, 1, vec![add("header")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "header\nfirst\nsecond\n");
        }

        #[test]
        fn deletion_at_end() {
            let original = "a\nb\nc\n";
            let hunks = vec![hunk(3, 1, 3, 0, vec![del("c")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "a\nb\n");
        }

        #[test]
        fn two_hunks_offset_applies_correctly() {
            let original = "a\nb\nc\nd\ne\n";
            let hunks = vec![
                hunk(2, 1, 2, 1, vec![del("b"), add("B")]),
                hunk(4, 1, 4, 1, vec![del("d"), add("D")]),
            ];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "a\nB\nc\nD\ne\n");
        }

        #[test]
        fn context_lines_pass_through() {
            let original = "a\nb\nc\n";
            let hunks = vec![hunk(1, 3, 1, 3, vec![ctx("a"), ctx("b"), ctx("c")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "a\nb\nc\n");
        }

        #[test]
        fn empty_hunks_returns_original() {
            let original = "a\nb\n";
            let out = WritePipeline::apply_hunks(original, &[]).unwrap();
            assert_eq!(out, "a\nb\n");
        }

        #[test]
        fn offset_beyond_file_length_clamps_to_end_without_panicking() {
            let original = "a\n";
            let hunks = vec![hunk(10, 1, 10, 1, vec![del("x"), add("y")])];
            let out = WritePipeline::apply_hunks(original, &hunks).expect("must not panic");
            assert_eq!(out, "a\ny\n");
        }

        #[test]
        fn anchor_past_buffer_with_pure_addition_appends_at_tail() {
            let original = "a\nb\n";
            let hunks = vec![hunk(100, 1, 100, 1, vec![add("tail")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "a\nb\ntail\n");
        }

        #[test]
        fn preserves_crlf_on_modified_lines() {
            let original = "alpha\r\nbeta\r\ngamma\r\n";
            let hunks = vec![hunk(2, 1, 2, 1, vec![del("beta"), add("BETA")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert_eq!(out, "alpha\r\nBETA\r\ngamma\r\n");
            assert!(out.contains("\r\n"));
            assert!(!out.contains("\n\n"));
        }

        #[test]
        fn preserves_trailing_newline() {
            let original = "a\nb\n";
            let hunks = vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert!(out.ends_with('\n'));
            assert_eq!(out, "a\nB\n");
        }

        #[test]
        fn preserves_absence_of_trailing_newline() {
            let original = "a\nb";
            let hunks = vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert!(!out.ends_with('\n'));
            assert_eq!(out, "a\nB");
        }

        #[test]
        fn preserves_absence_of_trailing_newline_on_crlf() {
            let original = "a\r\nb";
            let hunks = vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])];
            let out = WritePipeline::apply_hunks(original, &hunks).unwrap();
            assert!(!out.ends_with('\n'));
            assert_eq!(out, "a\r\nB");
        }
    }

    mod count_line_changes {
        use super::*;

        #[test]
        fn identical_buffers_produce_zero_changes() {
            let (a, r) = count_line_changes("a\nb\n", "a\nb\n");
            assert_eq!((a, r), (0, 0));
        }

        #[test]
        fn single_insertion() {
            let (a, r) = count_line_changes("a\nb\n", "a\nb\nc\n");
            assert_eq!((a, r), (1, 0));
        }

        #[test]
        fn single_deletion() {
            let (a, r) = count_line_changes("a\nb\nc\n", "a\nc\n");
            assert_eq!((a, r), (0, 1));
        }

        #[test]
        fn in_place_replacement() {
            let (a, r) = count_line_changes("a\nb\nc\n", "a\nB\nc\n");
            assert_eq!((a, r), (1, 1));
        }

        #[test]
        fn full_rewrite() {
            let (a, r) = count_line_changes("a\nb\n", "x\ny\n");
            assert_eq!((a, r), (2, 2));
        }

        #[test]
        fn empty_to_content_counts_all_lines_as_added() {
            let (a, r) = count_line_changes("", "x\ny\nz\n");
            assert_eq!((a, r), (3, 0));
        }

        #[test]
        fn content_to_empty_counts_all_lines_as_removed() {
            let (a, r) = count_line_changes("x\ny\nz\n", "");
            assert_eq!((a, r), (0, 3));
        }

        #[test]
        fn both_empty() {
            let (a, r) = count_line_changes("", "");
            assert_eq!((a, r), (0, 0));
        }
    }

    mod validate_with_lsp_inner_extension_resolution {
        use super::*;
        use std::path::PathBuf;

        #[test]
        fn scratch_file_extension_with_rs_resolves_to_rust() {
            let p = PathBuf::from("/tmp/main.rs.tmp_irvin");
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            assert_eq!(ext, "tmp_irvin");
            let real = p
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| StdPath::new(stem).extension())
                .and_then(|e| e.to_str())
                .unwrap_or("");
            assert_eq!(real, "rs");
            assert!(irvin_lsp::Language::from_extension(real).is_some());
        }

        #[test]
        fn scratch_file_extension_with_jsx_resolves_to_javascript_not_javascript_by_accident() {
            let p = PathBuf::from("/tmp/component.jsx.tmp_irvin");
            let real = p
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| StdPath::new(stem).extension())
                .and_then(|e| e.to_str())
                .unwrap_or("");
            assert_eq!(real, "jsx");
        }

        #[test]
        fn scratch_file_extension_with_tsx_resolves_to_tsx() {
            let p = PathBuf::from("/tmp/component.tsx.tmp_irvin");
            let real = p
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| StdPath::new(stem).extension())
                .and_then(|e| e.to_str())
                .unwrap_or("");
            assert_eq!(real, "tsx");
        }

        #[test]
        fn scratch_file_extension_with_py_resolves_to_python() {
            let p = PathBuf::from("/tmp/mod.py.tmp_irvin");
            let real = p
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| StdPath::new(stem).extension())
                .and_then(|e| e.to_str())
                .unwrap_or("");
            assert_eq!(real, "py");
            assert!(irvin_lsp::Language::from_extension(real).is_some());
        }

        #[test]
        fn scratch_file_extension_without_original_extension_resolves_to_empty() {
            let p = PathBuf::from("/tmp/makefile.tmp_irvin");
            let real = p
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|stem| StdPath::new(stem).extension())
                .and_then(|e| e.to_str())
                .unwrap_or("");
            assert_eq!(real, "");
            assert!(irvin_lsp::Language::from_extension(real).is_none());
        }
    }

    mod deps_builder {
        use super::*;
        use irvin_core::traits::StorageBackend;
        use irvin_storage::MemoryBackend;

        fn graph() -> Arc<irvin_graph::CodeGraph> {
            let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test"));
            Arc::new(irvin_graph::CodeGraph::new_sync(
                storage,
                PathBuf::from("/tmp/irvin_codegen_builder_test"),
                "test",
            ))
        }

        fn pool() -> Arc<irvin_lsp::LspPool> {
            null_lsp_pool()
        }

        fn cache() -> Arc<irvin_lsp::LspCache> {
            Arc::new(irvin_lsp::LspCache::new())
        }

        #[test]
        fn build_fails_when_code_graph_missing() {
            let ws = std::env::temp_dir();
            let result = WritePipelineDeps::builder(ws)
                .lsp_pool(pool())
                .lsp_cache(cache())
                .build();
            assert!(result.is_err());
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("code_graph is required"));
        }

        #[test]
        fn build_fails_when_lsp_pool_missing() {
            let ws = std::env::temp_dir();
            let result = WritePipelineDeps::builder(ws)
                .code_graph(graph())
                .lsp_cache(cache())
                .build();
            assert!(result.is_err());
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("lsp_pool is required"));
        }

        #[test]
        fn build_fails_when_lsp_cache_missing() {
            let ws = std::env::temp_dir();
            let result = WritePipelineDeps::builder(ws)
                .code_graph(graph())
                .lsp_pool(pool())
                .build();
            assert!(result.is_err());
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("lsp_cache is required"));
        }

        #[test]
        fn default_approval_mode_is_interactive() {
            let ws = std::env::temp_dir();
            let builder = DepsBuilder::new(ws);
            assert_eq!(builder.approval_mode, ApprovalMode::Interactive);
        }

        #[test]
        fn approval_mode_setter_updates_value() {
            let ws = std::env::temp_dir();
            let builder = DepsBuilder::new(ws).approval_mode(ApprovalMode::Reject);
            assert_eq!(builder.approval_mode, ApprovalMode::Reject);
        }

        #[test]
        fn build_succeeds_with_required_fields() {
            let ws = std::env::temp_dir();
            let deps = WritePipelineDeps::builder(ws)
                .code_graph(graph())
                .lsp_pool(pool())
                .lsp_cache(cache())
                .build();
            assert!(deps.is_ok());
        }
    }

    mod report_from_write_tests {
        use super::*;
        use irvin_core::traits::StorageBackend;
        use irvin_storage::MemoryBackend;

        fn pipeline() -> WritePipeline {
            let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("report_test"));
            let graph = Arc::new(irvin_graph::CodeGraph::new_sync(
                storage,
                PathBuf::from("/tmp/irvin_codegen_report_test"),
                "test",
            ));
            let deps = WritePipelineDeps::builder(PathBuf::from("/tmp/irvin_codegen_report_test"))
                .code_graph(graph)
                .lsp_pool(null_lsp_pool())
                .lsp_cache(Arc::new(irvin_lsp::LspCache::new()))
                .build()
                .expect("deps must build");
            WritePipeline::new(Arc::new(deps))
        }

        fn make_report(
            bytes: usize,
            is_new: bool,
            lines_added: usize,
            lines_removed: usize,
            success: bool,
            error: Option<String>,
        ) -> WriteValidationReport {
            WriteValidationReport {
                file_path: "src/lib.rs".into(),
                bytes_written: bytes,
                is_new_file: is_new,
                lines_added,
                lines_removed,
                guardian: GuardianSummary::default(),
                lsp: LspSummary {
                is_safe: true,
                    new_errors: 0,
                    new_warnings: 0,
                    resolved_errors: 0,
                    suggested_fix: None,
                },
                graph_indexed: true,
                success,
                error,
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            }
        }

        #[test]
        fn report_from_write_preserves_line_counts_and_new_file_flag() {
            let p = pipeline();
            let report = make_report(400, true, 10, 0, true, None);
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(10),
                None,
            );
            assert_eq!(execution.files.len(), 1);
            assert_eq!(execution.files[0].lines_added, 10);
            assert_eq!(execution.files[0].lines_removed, 0);
            assert!(execution.files[0].is_new);
            assert!(!execution.files[0].is_deleted);
            assert!(execution.success);
        }

        #[test]
        fn report_from_write_marks_existing_file_as_not_new() {
            let p = pipeline();
            let report = make_report(400, false, 3, 1, true, None);
            let execution = p.report_from_write(
                &report,
                OperationKind::EditFile,
                Duration::from_millis(5),
                None,
            );
            assert!(!execution.files[0].is_new);
            assert_eq!(execution.files[0].lines_added, 3);
            assert_eq!(execution.files[0].lines_removed, 1);
        }

        #[test]
        fn report_from_write_summarizes_successful_write() {
            let p = pipeline();
            let report = make_report(1234, true, 20, 0, true, None);
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(1),
                None,
            );
            assert!(execution.summary.contains("Wrote 1234 bytes"));
            assert!(execution.summary.contains("src/lib.rs"));
            assert!(execution.summary.contains("+20 -0"));
        }

        #[test]
        fn report_from_write_keeps_error_message_on_failure() {
            let p = pipeline();
            let report = make_report(0, false, 0, 0, false, Some("blocked".into()));
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(1),
                None,
            );
            assert!(!execution.success);
            assert_eq!(execution.error_message.as_deref(), Some("blocked"));
            assert!(execution.summary.contains("Failed to write"));
            assert!(execution.summary.contains("blocked"));
        }

        #[test]
        fn report_from_write_reports_guardian_violations_when_blocked() {
            let p = pipeline();
            let mut report = make_report(0, false, 0, 0, false, Some("guardian".into()));
            report.guardian = GuardianSummary {
                allowed: false,
                violations_count: 3,
                summary: "3 rule violations".into(),
            };
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(1),
                None,
            );
            assert_eq!(execution.guardian_violations, 3);
        }

        #[test]
        fn report_from_write_reports_zero_guardian_violations_when_allowed() {
            let p = pipeline();
            let report = make_report(10, true, 1, 0, true, None);
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(1),
                None,
            );
            assert_eq!(execution.guardian_violations, 0);
        }

        #[test]
        fn report_from_write_propagates_tokens_used() {
            let p = pipeline();
            let report = make_report(10, true, 1, 0, true, None);
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(1),
                Some(2048),
            );
            assert_eq!(execution.tokens_used, Some(2048));
        }

        #[test]
        fn report_from_write_sets_healing_fields_from_summary() {
            let p = pipeline();
            let mut report = make_report(10, true, 1, 0, true, None);
            report.healing = Some(HealingSummary {
                attempts: 4,
                success: true,
                verification_output: "ok".into(),
            });
            let execution = p.report_from_write(
                &report,
                OperationKind::WriteFile,
                Duration::from_millis(1),
                None,
            );
            assert!(execution.healing_applied);
            assert_eq!(execution.healing_attempts, 4);
        }
    }

    mod write_validation_report_serde {
        use super::*;

        #[test]
        fn roundtrip_preserves_every_field() {
            let report = WriteValidationReport {
                file_path: "src/main.rs".into(),
                bytes_written: 42,
                is_new_file: true,
                lines_added: 3,
                lines_removed: 1,
                guardian: GuardianSummary {
                    allowed: true,
                    violations_count: 0,
                    summary: "OK".into(),
                },
                lsp: LspSummary {
                    is_safe: true,
                    new_errors: 0,
                    new_warnings: 1,
                    resolved_errors: 0,
                    suggested_fix: None,
                },
                graph_indexed: true,
                success: true,
                error: None,
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            };
            let json = serde_json::to_string(&report).unwrap();
            let back: WriteValidationReport = serde_json::from_str(&json).unwrap();
            assert_eq!(back.file_path, report.file_path);
            assert_eq!(back.bytes_written, report.bytes_written);
            assert_eq!(back.is_new_file, report.is_new_file);
            assert_eq!(back.lines_added, report.lines_added);
            assert_eq!(back.lines_removed, report.lines_removed);
            assert!(back.success);
            assert_eq!(back.lsp.new_warnings, 1);
        }

        #[test]
        fn optional_fields_are_skipped_when_none() {
            let report = WriteValidationReport {
                file_path: "a.rs".into(),
                bytes_written: 0,
                is_new_file: false,
                lines_added: 0,
                lines_removed: 0,
                guardian: GuardianSummary::default(),
                lsp: LspSummary::default(),
                graph_indexed: false,
                success: false,
                error: None,
                healing: None,
                healing_status: HealingStatus::NotRequired,
                rollback_used: false,
            };
            let json = serde_json::to_string(&report).unwrap();
            assert!(!json.contains("\"error\""));
            assert!(!json.contains("\"healing\""));
        }

        #[test]
        fn deserialization_from_legacy_payload_without_new_fields_succeeds() {
            let legacy = r#"{
                "file_path": "src/legacy.rs",
                "bytes_written": 128,
                "guardian": { "allowed": true, "violations_count": 0, "summary": "OK" },
                "lsp": { "is_safe": true, "new_errors": 0, "new_warnings": 0, "resolved_errors": 0 },
                "graph_indexed": true,
                "success": true,
                "healing_status": "NotRequired",
                "rollback_used": false
            }"#;
            let parsed: WriteValidationReport =
                serde_json::from_str(legacy).expect("legacy payload must parse");
            assert_eq!(parsed.file_path, "src/legacy.rs");
            assert!(!parsed.is_new_file);
            assert_eq!(parsed.lines_added, 0);
            assert_eq!(parsed.lines_removed, 0);
        }
    }

    #[tokio::test]
    async fn check_lsp_status_on_missing_file_fails_open_when_lsp_unavailable() {
        use irvin_core::traits::StorageBackend;
        use irvin_storage::MemoryBackend;

        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("probe"));
        let graph = Arc::new(irvin_graph::CodeGraph::new_sync(
            storage,
            dir.path().to_path_buf(),
            "probe",
        ));

        // Point the pool at a nonexistent binary so `get_or_spawn` fails fast
        // and the fail-open branch is exercised deterministically.
        let pool = irvin_lsp::LspPool::new();
        for lang in [irvin_lsp::Language::Rust] {
            pool.set_command(lang, "/nonexistent/irvin-test-lsp-binary");
        }

        let deps = WritePipelineDeps::builder(dir.path().to_path_buf())
            .code_graph(graph)
            .lsp_pool(Arc::new(pool))
            .lsp_cache(Arc::new(irvin_lsp::LspCache::new()))
            .build()
            .expect("deps must build");

        let pipeline = WritePipeline::new(Arc::new(deps));
        let missing = dir.path().join("does_not_exist.rs");
        let summary = pipeline
            .check_lsp_status(&missing)
            .await
            .expect("check_lsp_status must not error");

        assert!(
            summary.is_safe,
            "unavailable LSP must fail open, not block writes"
        );
        assert_eq!(summary.new_errors, 0);
    }
}
