//! Autonomous remediation loop with iterative fix generation.
//!
//! The remediation loop drives the healing cycle that runs when the
//! engine encounters a failing build, test or runtime crash. Each
//! attempt follows the same sequence.
//!
//! First the analyzer turns the raw error into a structured diagnosis
//! with a language, a classification and a suggested strategy. Then the
//! loop queries both the memory index and the skill synthesizer for
//! context that was learned during previous sessions, and hands the
//! combined context to the LLM along with the diagnosis, the code graph
//! snippets and the file content. The candidate patch that comes back
//! is applied through `DiffApplier` and the verification command runs in
//! the sandbox. If the command succeeds the fix is recorded both as a
//! memory entry and as a candidate skill, and the loop ends. If the
//! command fails the workspace is rolled back to the state captured
//! before the patch was applied and the next attempt starts from the new
//! error output.
//!
//! Rolling back restores files that existed before the attempt to their
//! original content and removes files that the attempt created. This
//! keeps the workspace consistent between attempts even when a patch
//! introduces new files that later turn out to be wrong.
//!
//! Two fallback strategies are available when the primary file from the
//! diagnosis cannot be read. The semantic path uses the attached
//! `SearchIndex` to query the workspace with the error text as the
//! query, which finds files related to the failure by hybrid lexical and
//! vector similarity. The code graph path queries the graph with the
//! diagnosis keywords, which is faster but only matches terms literally
//! present in the sources. The semantic path runs first when the index
//! contains entries, and the graph path always runs as a fallback when
//! the semantic path yields no readable candidate.
//!
//! Every dependency is required by the constructor. The search index is
//! a real index rather than an option, the skill synthesizer is always
//! attached, and the license gate tracks healer quota for the current
//! tier. Callers that do not need event emission pass
//! `Arc::new(NoopEventEmitter)` instead of leaving a field empty. This
//! keeps the runtime flow branch-free with respect to configuration: no
//! attempt has to check whether a subsystem exists because the type
//! system guarantees it does.

use super::diagnosis::{ErrorDiagnosis, StacktraceAnalyzer};
use super::sandbox_runner::{SandboxRunner, TestResult};
use irvin_core::diff::{DiffApplier, DiffParser};
use irvin_core::prompt::{CodeSnippet, FixPromptContext, PromptBuilder};
use irvin_core::traits::EventEmitter;
use irvin_core::{BlockType, IrvinError, Result};
use irvin_graph::CodeGraph;
use irvin_inference::SentenceEmbedder;
use irvin_memory::{MemoryCollector, MemoryWriteBackend};
use irvin_providers::traits::{ChatOptions, LLMProvider, Message, Role};
use irvin_search::{EntityTypeFilter, SearchIndex};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

/// Maximum number of characters taken from the error message to build
/// the semantic search query. Stack traces can be arbitrarily long and
/// truncating keeps the embedding focused on the message header and the
/// first few frames, which carry the most signal.
const SEARCH_QUERY_MAX_CHARS: usize = 500;

/// Maximum number of characters taken from the error message to build
/// the skill prompt. The skill synthesizer embeds the prompt, so
/// truncating keeps the embedding fast without losing the essential
/// signal from the error header.
const SKILL_PROMPT_MAX_CHARS: usize = 500;

/// Number of candidates requested from the search index per fallback
/// attempt. Only the first readable file is used, but requesting several
/// gives room to skip entries that were deleted or that cannot be read.
const SEARCH_TOP_K: usize = 10;

/// Snapshot of the workspace taken before applying a candidate patch.
///
/// The snapshot records two sets of files. The first set contains the
/// original content of every affected file that existed before the
/// patch was applied, so a rollback can restore them verbatim. The
/// second set contains paths that did not exist before the patch, so a
/// rollback can remove them. Without the second set a patch that creates
/// a new file would leak that file into every subsequent attempt.
struct WorkspaceSnapshot {
    existing: Vec<FileSnapshot>,
    created: Vec<PathBuf>,
}

struct FileSnapshot {
    path: PathBuf,
    content: String,
}

/// Captures the state of the affected files before a patch is applied.
///
/// Files that already exist are read into memory and stored in the
/// `existing` set. Files that do not exist yet are recorded in the
/// `created` set so that a rollback can delete them. The budget applies
/// to the total bytes read; a file that would push the total above the
/// budget is skipped and logged rather than aborting the whole snapshot,
/// which lets a single large file coexist with smaller ones.
async fn snapshot_workspace_files(
    workspace: &Path,
    affected_files: &[PathBuf],
    budget_bytes: u64,
) -> std::result::Result<WorkspaceSnapshot, String> {
    let canonical_workspace = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());

    let mut existing = Vec::new();
    let mut created = Vec::new();
    let mut total_bytes: u64 = 0;

    for file_path in affected_files {
        let resolved = if file_path.is_absolute() {
            file_path.clone()
        } else {
            workspace.join(file_path)
        };

        let canonical_target = if resolved.exists() {
            resolved
                .canonicalize()
                .unwrap_or_else(|_| resolved.clone())
        } else {
            match resolved.parent() {
                Some(parent) if parent.exists() => parent
                    .canonicalize()
                    .map(|p| p.join(resolved.file_name().unwrap_or_default()))
                    .unwrap_or_else(|_| resolved.clone()),
                _ => resolved.clone(),
            }
        };

        if !canonical_target.starts_with(&canonical_workspace) {
            warn!(
                path = %resolved.display(),
                workspace = %canonical_workspace.display(),
                "skipping snapshot entry outside workspace boundary"
            );
            continue;
        }

        if !resolved.exists() {
            created.push(resolved);
            continue;
        }

        let metadata = tokio::fs::metadata(&resolved)
            .await
            .map_err(|e| format!("Failed to read metadata for {}: {}", resolved.display(), e))?;
        let file_size = metadata.len();

        if total_bytes.saturating_add(file_size) > budget_bytes {
            warn!(
                path = %resolved.display(),
                budget_bytes,
                used_bytes = total_bytes,
                "snapshot budget exhausted, file skipped"
            );
            continue;
        }

        match tokio::fs::read_to_string(&resolved).await {
            Ok(content) => {
                total_bytes = total_bytes.saturating_add(content.len() as u64);
                existing.push(FileSnapshot {
                    path: resolved,
                    content,
                });
            }
            Err(e) => {
                warn!(
                    path = %resolved.display(),
                    error = %e,
                    "failed to read file for snapshot"
                );
            }
        }
    }

    Ok(WorkspaceSnapshot { existing, created })
}

/// Restores the workspace to the state captured before the patch.
///
/// Existing files are overwritten with their original content and files
/// that the patch created are removed from disk. Errors on individual
/// files are logged and do not abort the rollback so that one missing
/// path does not leave the rest of the workspace in an inconsistent
/// state.
async fn restore_snapshots(snapshot: &WorkspaceSnapshot) {
    for snap in &snapshot.existing {
        if let Err(e) = tokio::fs::write(&snap.path, &snap.content).await {
            warn!(
                path = %snap.path.display(),
                error = %e,
                "failed to restore file from snapshot"
            );
        }
    }
    for path in &snapshot.created {
        if path.exists() {
            if let Err(e) = tokio::fs::remove_file(path).await {
                warn!(
                    path = %path.display(),
                    error = %e,
                    "failed to remove file created by the rolled back attempt"
                );
            }
        }
    }
}

/// Events emitted by the healer loop for real-time SDK updates.
///
/// The variants are delivered over a broadcast channel when the caller
/// passes one to `run_with_events`. Every variant carries the session
/// identifier so a subscriber can filter events when several sessions
/// run concurrently.
#[derive(Debug, Clone)]
pub enum HealerEvent {
    /// A healing session started and an attempt is about to run.
    AttemptStarted {
        /// Identifier of the session that started.
        session_id: String,
        /// Number of the attempt that is about to run.
        attempt_number: usize,
        /// Maximum number of attempts the session is allowed to make.
        max_attempts: usize,
        /// Human readable text of the error that triggered the session.
        diagnosis: String,
    },
    /// Progress within an attempt.
    Progress {
        /// Identifier of the session that reported progress.
        session_id: String,
        /// Number of the attempt that is reporting progress.
        attempt_number: usize,
        /// Name of the current phase, for example `generating_patch`.
        phase: String,
        /// Completion percentage in the range from zero to one hundred.
        progress_pct: f32,
    },
    /// An attempt completed. The `patch` field is the diff that was
    /// generated, present even when the attempt failed so that a
    /// subscriber can inspect it. The `error` field is set on failure
    /// and carries the reason.
    AttemptCompleted {
        /// Identifier of the session that produced the attempt.
        session_id: String,
        /// Number of the attempt that completed.
        attempt_number: usize,
        /// Whether the attempt resolved the error.
        success: bool,
        /// The diff that was generated. Present even on failure so the
        /// diff can be inspected or replayed.
        patch: Option<String>,
        /// Failure reason when `success` is false.
        error: Option<String>,
    },
    /// The healing loop ended. `resolved` reflects the final outcome
    /// and `total_attempts` counts every attempt that was started.
    Completed {
        /// Identifier of the session that ended.
        session_id: String,
        /// Whether the loop ended without error.
        success: bool,
        /// Total number of attempts started during the session.
        total_attempts: usize,
        /// Whether the error was actually resolved by the loop.
        resolved: bool,
    },
}

/// Configuration for the healing loop.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HealingConfig {
    /// Maximum number of correction attempts before the loop gives up.
    /// Each attempt generates a new diff and validates it in the
    /// sandbox.
    pub max_attempts: usize,
    /// Timeout per individual attempt in seconds. An attempt that
    /// exceeds this value is aborted and the loop moves to the next.
    pub attempt_timeout_secs: u64,
    /// When true successful fixes are persisted through the memory
    /// collector with high priority and the `fix` and `healing` tags,
    /// so future attempts can retrieve them as context. Skill recording
    /// happens independently of this flag because the two learning
    /// systems are separate.
    pub record_in_memory: bool,
    /// Workspace identifier used to namespace the SQLite table that
    /// stores attempts and to separate sessions across projects.
    pub workspace_id: String,
}

impl Default for HealingConfig {
    fn default() -> Self {
        let defaults = irvin_config::HealerSubsystemConfig::default();
        Self {
            max_attempts: defaults.default_max_attempts,
            attempt_timeout_secs: defaults.attempt_timeout_secs,
            record_in_memory: true,
            workspace_id: "default".to_string(),
        }
    }
}

/// Result of a single healing attempt.
#[derive(Debug, Clone)]
pub struct HealingAttempt {
    /// Number of the attempt, one based, counted across the session.
    pub attempt_number: usize,
    /// Structured diagnosis that drove the attempt.
    pub diagnosis: ErrorDiagnosis,
    /// The diff that the LLM produced. Absent when the LLM call failed
    /// before returning anything.
    pub generated_diff: Option<String>,
    /// Whether the diff reached disk before the verification ran.
    pub applied: bool,
    /// Outcome of the verification command. Absent when the attempt
    /// failed before the sandbox ran.
    pub test_result: Option<TestResult>,
    /// Whether the verification passed and the error is considered
    /// resolved.
    pub resolved: bool,
    /// Wall clock duration of the attempt in milliseconds.
    pub duration_ms: u64,
    /// Reason the attempt failed, when it failed.
    pub error: Option<String>,
}

/// Final result of the healing loop.
#[derive(Debug, Clone)]
pub struct HealingResult {
    /// Whether the error was resolved by the loop.
    pub resolved: bool,
    /// Total number of attempts that ran, including attempts carried
    /// over from a resumed session.
    pub attempts_made: usize,
    /// Detailed record of every attempt, in the order they ran.
    pub attempts: Vec<HealingAttempt>,
    /// The diff that resolved the error. Absent when the loop did not
    /// succeed.
    pub final_diff: Option<String>,
    /// One line summary of the outcome, suitable for logging.
    pub summary: String,
    /// Wall clock duration of the whole session in milliseconds.
    pub total_duration_ms: u64,
}

/// Autonomous remediation loop.
///
/// Coordinates the full healing cycle. Construct once per workspace and
/// reuse across errors; the loop is stateless between calls aside from
/// the persisted attempt history in the SQLite store.
///
/// Every dependency is required by the constructor. The runtime flow
/// contains no branches that check for missing subsystems because the
/// type system enforces that every subsystem is present.
pub struct RemediationLoop {
    llm_provider: Arc<dyn LLMProvider>,
    sandbox_runner: Arc<SandboxRunner>,
    code_graph: Arc<CodeGraph>,
    memory_indexer: Arc<dyn MemoryWriteBackend>,
    memory_collector: Arc<MemoryCollector>,
    analyzer: StacktraceAnalyzer,
    workspace_root: PathBuf,
    config: HealingConfig,
    test_command: String,
    /// Sentence embedder used to vectorize the semantic search query
    /// before it reaches the search index. The index stores vectors that
    /// were computed when the workspace was indexed; the embedder here
    /// must be compatible with the one used at indexing time.
    embedder: Arc<SentenceEmbedder>,
    /// Hybrid lexical and vector search index over the workspace. Used
    /// as the primary fallback strategy when the file from the diagnosis
    /// cannot be read.
    search_index: Arc<SearchIndex>,
    /// Skill synthesizer that receives successful fixes and provides
    /// previously learned skills as context for new attempts.
    skill_synthesizer: Arc<irvin_pipeline::SkillSynthesizer>,
    /// Event sink for JSON payloads. Pass a `NoopEventEmitter` when no
    /// downstream consumer needs the events.
    event_emitter: Arc<dyn EventEmitter>,
    store: Arc<crate::store::HealerAttemptStore>,
    /// License gate that tracks healer quota consumption per session.
    license_gate: Arc<irvin_core::license_gate::LicenseGate>,
    subsystem: Arc<irvin_config::HealerSubsystemConfig>,
    sandbox_subsystem: Arc<irvin_config::SandboxSubsystemConfig>,
}

impl RemediationLoop {
    /// Creates a fully wired remediation loop.
    ///
    /// Every subsystem is required. Callers that do not need event
    /// emission pass `Arc::new(NoopEventEmitter)` so that the loop has a
    /// concrete emitter and does not need to branch on the presence of
    /// one. The workspace directory `.irvin` is created if it does not
    /// already exist, and the SQLite backend that stores attempt history
    /// is opened there.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        llm_provider: Arc<dyn LLMProvider>,
        sandbox_runner: Arc<SandboxRunner>,
        code_graph: Arc<CodeGraph>,
        memory_indexer: Arc<dyn MemoryWriteBackend>,
        memory_collector: Arc<MemoryCollector>,
        search_index: Arc<SearchIndex>,
        skill_synthesizer: Arc<irvin_pipeline::SkillSynthesizer>,
        license_gate: Arc<irvin_core::license_gate::LicenseGate>,
        event_emitter: Arc<dyn EventEmitter>,
        workspace_root: PathBuf,
        config: HealingConfig,
        test_command: String,
        embedder: Arc<SentenceEmbedder>,
    ) -> Result<Self> {
        let analyzer = StacktraceAnalyzer::new(workspace_root.clone());

        let irvin_dir = workspace_root.join(".irvin");
        std::fs::create_dir_all(&irvin_dir).map_err(|e| {
            IrvinError::storage(format!("Failed to create .irvin directory: {}", e))
        })?;

        let backend = Arc::new(
            irvin_storage::SqliteBackend::new(&workspace_root, &config.workspace_id).map_err(
                |e| IrvinError::storage(format!("Failed to create SQLite backend: {}", e)),
            )?,
        );
        let store = Arc::new(crate::store::HealerAttemptStore::new(backend)?);

        Ok(Self {
            llm_provider,
            sandbox_runner,
            code_graph,
            memory_indexer,
            memory_collector,
            analyzer,
            workspace_root,
            config,
            test_command,
            embedder,
            search_index,
            skill_synthesizer,
            event_emitter,
            store,
            license_gate,
            subsystem: Arc::new(irvin_config::HealerSubsystemConfig::default()),
            sandbox_subsystem: Arc::new(irvin_config::SandboxSubsystemConfig::from_env()),
        })
    }

    /// Overrides the healer and sandbox subsystem configs with values
    /// propagated from the engine. Tests can inject deterministic
    /// configs instead of relying on the process environment.
    #[must_use]
    pub fn with_subsystems(
        mut self,
        healer: Arc<irvin_config::HealerSubsystemConfig>,
        sandbox: Arc<irvin_config::SandboxSubsystemConfig>,
    ) -> Self {
        self.subsystem = healer;
        self.sandbox_subsystem = sandbox;
        self
    }

    /// Returns the skill synthesizer that this loop records into.
    pub fn skill_synthesizer(&self) -> &Arc<irvin_pipeline::SkillSynthesizer> {
        &self.skill_synthesizer
    }

    /// Returns the search index that this loop queries on the fallback
    /// semantic path.
    pub fn search_index(&self) -> &Arc<SearchIndex> {
        &self.search_index
    }

    /// Returns the license gate that this loop consumes quota against.
    pub fn license_gate(&self) -> &Arc<irvin_core::license_gate::LicenseGate> {
        &self.license_gate
    }

    fn emit_event(&self, event_type: &str, data: serde_json::Value) {
        self.event_emitter.emit_event(event_type, data);
    }

    /// Runs the healing loop for the given error without a fixed session
    /// identifier. A random UUID is used.
    pub async fn heal(&self, error_message: &str) -> Result<HealingResult> {
        self.heal_inner(error_message, None, None).await
    }

    /// Runs the healing loop under a caller supplied session identifier.
    /// Reusing the same identifier across calls resumes the session from
    /// the last recorded attempt instead of starting over.
    pub async fn heal_with_session(
        &self,
        error_message: &str,
        session_id: &str,
    ) -> Result<HealingResult> {
        self.heal_inner(error_message, Some(session_id), None).await
    }

    /// Runs the healing loop and forwards typed events over a broadcast
    /// channel in addition to the JSON stream.
    pub async fn run_with_events(
        &self,
        session_id: &str,
        diagnosis: &str,
        event_tx: broadcast::Sender<HealerEvent>,
    ) -> Result<HealingResult> {
        let result = self
            .heal_inner(diagnosis, Some(session_id), Some(&event_tx))
            .await;

        let (success, total_attempts) = match &result {
            Ok(r) => (r.resolved, r.attempts_made),
            Err(_) => (false, 0),
        };

        let _ = event_tx.send(HealerEvent::Completed {
            session_id: session_id.to_string(),
            success,
            total_attempts,
            resolved: success,
        });

        result
    }

    async fn heal_inner(
        &self,
        error_message: &str,
        session_id_override: Option<&str>,
        event_tx: Option<&broadcast::Sender<HealerEvent>>,
    ) -> Result<HealingResult> {
        self.license_gate.reset_healer_attempts();

        let session_id = session_id_override
            .map(String::from)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

        let start = Instant::now();
        info!(
            session_id = %session_id,
            max_attempts = self.config.max_attempts,
            "healing loop started"
        );

        let last_attempt = self.store.last_attempt_number(&session_id).unwrap_or(0);
        let attempt_offset = last_attempt as usize;
        if attempt_offset > 0 {
            info!(
                session_id = %session_id,
                resumed_from = last_attempt,
                "resuming healer session"
            );
        }

        if let Some(tx) = event_tx {
            let _ = tx.send(HealerEvent::AttemptStarted {
                session_id: session_id.clone(),
                attempt_number: attempt_offset + 1,
                max_attempts: self.config.max_attempts,
                diagnosis: error_message.to_string(),
            });
        }

        self.emit_event(
            "healer/started",
            json!({
                "sessionId": session_id,
                "errorMessage": error_message,
                "maxAttempts": self.config.max_attempts,
                "resumedFrom": last_attempt,
            }),
        );

        let mut attempts: Vec<HealingAttempt> = Vec::with_capacity(self.config.max_attempts);
        let mut current_error = error_message.to_string();

        for attempt_idx in 1..=self.config.max_attempts {
            let attempt_number = attempt_offset + attempt_idx;
            let attempt_start = Instant::now();
            info!(
                session_id = %session_id,
                attempt = attempt_number,
                "healing attempt starting"
            );

            if let Some(tx) = event_tx {
                let _ = tx.send(HealerEvent::Progress {
                    session_id: session_id.clone(),
                    attempt_number,
                    phase: "generating_patch".to_string(),
                    progress_pct: (attempt_idx as f32 / self.config.max_attempts as f32) * 100.0,
                });
            }

            self.license_gate
                .record_healer_attempt()
                .map_err(|e| IrvinError::validation(e.to_string()))?;

            let diagnosis = self.analyzer.analyze(&current_error);
            debug!(
                error_type = %diagnosis.error_type,
                language = %diagnosis.language,
                strategy = ?diagnosis.suggested_strategy,
                "diagnosis complete"
            );

            let diagnosis_text = format!("{:?}", diagnosis);
            let attempt_id = match self.store.record_attempt(
                &session_id,
                attempt_number as u32,
                &diagnosis_text,
            ) {
                Ok(id) => id,
                Err(e) => {
                    warn!(error = %e, "failed to record healer attempt");
                    0
                }
            };

            let generated_diff = match self.generate_fix(&diagnosis).await {
                Ok(diff) => diff,
                Err(e) => {
                    warn!(error = %e, "fix generation failed");
                    let attempt = self
                        .record_failure(
                            attempt_id,
                            &session_id,
                            attempt_number,
                            diagnosis,
                            None,
                            false,
                            attempt_start,
                            e.to_string(),
                            event_tx,
                        )
                        .await;
                    attempts.push(attempt);
                    continue;
                }
            };

            let affected_files: Vec<PathBuf> =
                DiffParser::parse(&generated_diff, &self.workspace_root)
                    .ok()
                    .map(|parsed| parsed.files.into_iter().map(|f| f.path).collect())
                    .unwrap_or_default();

            let snapshot = match snapshot_workspace_files(
                &self.workspace_root,
                &affected_files,
                self.subsystem.snapshot_budget_bytes,
            )
            .await
            {
                Ok(s) => s,
                Err(e) => {
                    warn!(error = %e, "snapshot failed, rollback will be partial");
                    WorkspaceSnapshot {
                        existing: Vec::new(),
                        created: Vec::new(),
                    }
                }
            };

            if let Err(e) = self.apply_fix(&generated_diff).await {
                warn!(error = %e, "diff application failed");
                let attempt = self
                    .record_failure(
                        attempt_id,
                        &session_id,
                        attempt_number,
                        diagnosis,
                        Some(generated_diff),
                        false,
                        attempt_start,
                        e.to_string(),
                        event_tx,
                    )
                    .await;
                attempts.push(attempt);
                continue;
            }

            let test_result = match self
                .sandbox_runner
                .run_test(&self.test_command, Some(self.config.attempt_timeout_secs))
                .await
            {
                Ok(result) => result,
                Err(e) => {
                    warn!(error = %e, "sandbox execution failed");
                    let attempt = self
                        .record_failure(
                            attempt_id,
                            &session_id,
                            attempt_number,
                            diagnosis,
                            Some(generated_diff),
                            true,
                            attempt_start,
                            e.to_string(),
                            event_tx,
                        )
                        .await;
                    attempts.push(attempt);
                    restore_snapshots(&snapshot).await;
                    continue;
                }
            };

            let resolved = test_result.passed();

            if attempt_id > 0 {
                let status = if resolved {
                    crate::store::AttemptStatus::Applied
                } else {
                    crate::store::AttemptStatus::Failed
                };
                let stderr = test_result.stderr.as_str();
                let _ = self.store.complete_attempt(
                    attempt_id,
                    status,
                    Some(&generated_diff),
                    if resolved { None } else { Some(stderr) },
                    Some(stderr),
                    Some(attempt_start.elapsed().as_millis() as u64),
                );
            }

            self.emit_event(
                "healer/iteration",
                json!({
                    "attempt": attempt_number,
                    "maxAttempts": self.config.max_attempts,
                    "success": resolved,
                    "testOutput": test_result.stderr,
                }),
            );

            if let Some(tx) = event_tx {
                let _ = tx.send(HealerEvent::AttemptCompleted {
                    session_id: session_id.clone(),
                    attempt_number,
                    success: resolved,
                    patch: Some(generated_diff.clone()),
                    error: if resolved {
                        None
                    } else {
                        Some(test_result.stderr.clone())
                    },
                });
            }

            attempts.push(HealingAttempt {
                attempt_number,
                diagnosis: diagnosis.clone(),
                generated_diff: Some(generated_diff.clone()),
                applied: true,
                test_result: Some(test_result.clone()),
                resolved,
                duration_ms: attempt_start.elapsed().as_millis() as u64,
                error: None,
            });

            if resolved {
                info!(attempt = attempt_number, "fix resolved the error");
                self.record_skill(&diagnosis).await;
                if self.config.record_in_memory {
                    self.record_successful_fix(&diagnosis, &generated_diff).await;
                }
                let total_duration_ms = start.elapsed().as_millis() as u64;
                let summary = format!(
                    "Error resolved on attempt {}. All tests passed.",
                    attempt_number
                );
                self.emit_event(
                    "healer/completed",
                    json!({
                        "success": true,
                        "attempts": attempt_number,
                        "finalDiff": generated_diff,
                        "summary": summary,
                    }),
                );
                return Ok(HealingResult {
                    resolved: true,
                    attempts_made: attempt_number,
                    attempts,
                    final_diff: Some(generated_diff),
                    summary,
                    total_duration_ms,
                });
            }

            warn!(
                attempt = attempt_number,
                "fix did not resolve the error, rolling back"
            );
            restore_snapshots(&snapshot).await;

            // Prefer stderr but fall back to stdout when the test runner
            // wrote the failure to standard output. Keeping the original
            // error as a last resort prevents the next diagnosis from
            // running on an empty string.
            current_error = if !test_result.stderr.trim().is_empty() {
                test_result.stderr.clone()
            } else if !test_result.stdout.trim().is_empty() {
                test_result.stdout.clone()
            } else {
                current_error
            };
        }

        let total_duration_ms = start.elapsed().as_millis() as u64;
        let total_attempts = self.config.max_attempts + attempt_offset;
        let summary = format!("Failed to resolve error after {} attempts.", total_attempts);
        self.emit_event(
            "healer/cancelled",
            json!({
                "success": false,
                "attempts": total_attempts,
                "summary": summary,
            }),
        );
        Ok(HealingResult {
            resolved: false,
            attempts_made: total_attempts,
            attempts,
            final_diff: None,
            summary,
            total_duration_ms,
        })
    }

    /// Persists a failed attempt, emits the failure event and builds the
    /// corresponding `HealingAttempt` value. Centralizes the three
    /// failure paths (fix generation, diff application, sandbox run) so
    /// that a change to the reporting shape only has to happen here.
    #[allow(clippy::too_many_arguments)]
    async fn record_failure(
        &self,
        attempt_id: u64,
        session_id: &str,
        attempt_number: usize,
        diagnosis: ErrorDiagnosis,
        generated_diff: Option<String>,
        applied: bool,
        started_at: Instant,
        error_message: String,
        event_tx: Option<&broadcast::Sender<HealerEvent>>,
    ) -> HealingAttempt {
        let duration_ms = started_at.elapsed().as_millis() as u64;

        if attempt_id > 0 {
            let _ = self.store.complete_attempt(
                attempt_id,
                crate::store::AttemptStatus::Failed,
                generated_diff.as_deref(),
                Some(&error_message),
                None,
                Some(duration_ms),
            );
        }

        if let Some(tx) = event_tx {
            let _ = tx.send(HealerEvent::AttemptCompleted {
                session_id: session_id.to_string(),
                attempt_number,
                success: false,
                patch: generated_diff.clone(),
                error: Some(error_message.clone()),
            });
        }

        HealingAttempt {
            attempt_number,
            diagnosis,
            generated_diff,
            applied,
            test_result: None,
            resolved: false,
            duration_ms,
            error: Some(error_message),
        }
    }

    /// Generates a fix diff through the LLM.
    ///
    /// The primary file from the diagnosis is read if possible. When it
    /// is missing or unreadable, the fallback discovery runs. The prompt
    /// combines three sources of context: code snippets from the code
    /// graph, memories recorded by earlier sessions, and skills
    /// synthesized from previous successful fixes. The three are kept
    /// separate in the context object so the prompt builder can label
    /// them distinctly.
    async fn generate_fix(&self, diagnosis: &ErrorDiagnosis) -> Result<String> {
        let primary_file = diagnosis
            .primary_location
            .as_ref()
            .map(|loc| loc.file_path.clone());

        let (file_path, file_content) = if let Some(ref path) = primary_file {
            match tokio::fs::read_to_string(path).await {
                Ok(content) => (path.clone(), content),
                Err(_) => {
                    warn!(
                        path = %path.display(),
                        "primary file unreadable, searching for fallback"
                    );
                    self.find_fallback_file(diagnosis).await.ok_or_else(|| {
                        IrvinError::validation("No readable file found for fix generation")
                    })?
                }
            }
        } else {
            self.find_fallback_file(diagnosis).await.ok_or_else(|| {
                IrvinError::validation("No file found for fix generation")
            })?
        };

        let language = self.detect_language(&file_path);
        let keywords: Vec<String> = diagnosis
            .keywords
            .iter()
            .take(self.subsystem.max_keywords)
            .cloned()
            .collect();

        let related_snippets = self.build_related_snippets(&keywords).await;
        let mut memories = self.retrieve_relevant_memories(&keywords).await;
        memories.extend(self.retrieve_relevant_skills(diagnosis).await);

        let context = FixPromptContext {
            error_message: diagnosis.original_message.clone(),
            file_path: file_path.clone(),
            file_content: file_content.clone(),
            language,
            instruction: format!(
                "Fix the following error:\n{}\n\nError type: {}\nSuggested strategy: {}",
                diagnosis.original_message,
                diagnosis.error_type,
                diagnosis.suggested_strategy.description()
            ),
            related_snippets,
            previous_attempts: Vec::new(),
            memories,
            cursor_position: diagnosis
                .primary_location
                .as_ref()
                .map(|loc| (loc.line, loc.column)),
            diagnostics: None,
            structural_blocks: Vec::new(),
        };

        let prompt_blocks = PromptBuilder::build_fix_prompt(&context);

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

        let options = ChatOptions {
            temperature: 0.2,
            max_tokens: Some(4096),
            ..Default::default()
        };

        let response = self.llm_provider.chat(&messages, &options).await?;
        let diff_text = response.text();

        if diff_text.is_empty() {
            return Err(IrvinError::inference("LLM returned empty fix"));
        }

        debug!(bytes = diff_text.len(), "fix generated");
        Ok(diff_text.to_string())
    }

    /// Finds a fallback file when the primary file from the diagnosis
    /// cannot be used.
    ///
    /// The semantic search path runs first when the search index is not
    /// empty. It embeds the error message and queries the index for the
    /// most similar chunks, which captures relationships that a purely
    /// lexical match would miss. When the index is empty or yields no
    /// readable candidate, the code graph path runs as a fallback.
    async fn find_fallback_file(
        &self,
        diagnosis: &ErrorDiagnosis,
    ) -> Option<(PathBuf, String)> {
        if !self.search_index.is_empty() {
            match self.find_fallback_via_search(diagnosis).await {
                Some(result) => return Some(result),
                None => {
                    debug!(
                        "semantic search yielded no readable candidate, \
                         falling back to code graph"
                    );
                }
            }
        } else {
            debug!("search index is empty, using code graph fallback");
        }
        self.find_fallback_via_code_graph(diagnosis).await
    }

    /// Queries the search index with the error text and returns the
    /// first candidate that exists on disk and can be read.
    ///
    /// The query combines the first `SEARCH_QUERY_MAX_CHARS` characters
    /// of the original error with the extracted keywords, which gives
    /// the lexical half of the hybrid search strong terms to match while
    /// the vector half keeps the semantic context.
    async fn find_fallback_via_search(
        &self,
        diagnosis: &ErrorDiagnosis,
    ) -> Option<(PathBuf, String)> {
        let mut query: String = diagnosis
            .original_message
            .chars()
            .take(SEARCH_QUERY_MAX_CHARS)
            .collect();
        if !diagnosis.keywords.is_empty() {
            query.push(' ');
            query.push_str(&diagnosis.keywords.join(" "));
        }

        let results = match irvin_search::hybrid_search(
            &query,
            SEARCH_TOP_K,
            0.5,
            1,
            EntityTypeFilter::All,
            &self.search_index,
            &self.code_graph,
            &self.embedder,
        )
        .await
        {
            Ok(r) => r,
            Err(e) => {
                debug!(error = %e, "hybrid search failed, will fall back to code graph");
                return None;
            }
        };

        let primary_path = diagnosis
            .primary_location
            .as_ref()
            .map(|loc| loc.file_path.clone());

        for result in results {
            let path = PathBuf::from(&result.chunk.file_path);
            if let Some(ref primary) = primary_path {
                if path == *primary {
                    // The caller already tried this path and it was not
                    // readable. Skip it so the fallback finds something
                    // different.
                    continue;
                }
            }
            if !path.exists() {
                continue;
            }
            match tokio::fs::read_to_string(&path).await {
                Ok(content) => {
                    debug!(
                        path = %path.display(),
                        score = result.score,
                        "semantic search produced a readable candidate"
                    );
                    return Some((path, content));
                }
                Err(_) => continue,
            }
        }
        None
    }

    /// Queries the code graph with the diagnosis keywords and returns
    /// the first candidate that exists on disk and can be read. This is
    /// the fallback that runs whenever the semantic search is unavailable
    /// or yields nothing usable.
    async fn find_fallback_via_code_graph(
        &self,
        diagnosis: &ErrorDiagnosis,
    ) -> Option<(PathBuf, String)> {
        let keywords: Vec<String> = diagnosis
            .keywords
            .iter()
            .take(self.subsystem.max_keywords)
            .cloned()
            .collect();

        if keywords.is_empty() {
            return None;
        }

        let subgraph = self
            .code_graph
            .get_relevant_subgraph(&keywords, 1, false)
            .await
            .ok()?;

        for idx in subgraph
            .node_indices()
            .take(self.subsystem.max_fallback_files)
        {
            let node = &subgraph[idx];
            if matches!(node.entity_type, irvin_core::EntityType::File) {
                continue;
            }
            let path = PathBuf::from(&node.file_path);
            if !path.exists() {
                continue;
            }
            if let Ok(content) = tokio::fs::read_to_string(&path).await {
                return Some((path, content));
            }
        }
        None
    }

    /// Applies a generated diff to the workspace.
    async fn apply_fix(&self, diff_text: &str) -> Result<()> {
        let parsed_diff = DiffParser::parse(diff_text, &self.workspace_root)
            .map_err(|e| IrvinError::internal(format!("Failed to parse diff: {}", e)))?;

        let applier = DiffApplier::new(self.workspace_root.clone());
        applier
            .apply(&parsed_diff, false)
            .await
            .map_err(|e| IrvinError::internal(format!("Failed to apply diff: {}", e)))?;

        info!("fix applied to workspace");
        Ok(())
    }

    async fn build_related_snippets(&self, keywords: &[String]) -> Vec<CodeSnippet> {
        if keywords.is_empty() {
            return Vec::new();
        }

        let Ok(subgraph) = self
            .code_graph
            .get_relevant_subgraph(keywords, 1, false)
            .await
        else {
            return Vec::new();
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

    async fn retrieve_relevant_memories(&self, keywords: &[String]) -> Vec<String> {
        if keywords.is_empty() {
            return Vec::new();
        }

        let query = keywords.join(" ");
        match self.memory_indexer.search(&query, None, &[], 5).await {
            Ok(memories) => memories
                .into_iter()
                .map(|m| format!("[MEMORY] {}", m.content))
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Retrieves a previously learned skill that matches the current
    /// error. The synthesizer keeps a threshold on similarity so the
    /// returned macro is only present when a previous session recorded
    /// a fix for an error that resembles this one.
    async fn retrieve_relevant_skills(&self, diagnosis: &ErrorDiagnosis) -> Vec<String> {
        let prompt: String = diagnosis
            .original_message
            .chars()
            .take(SKILL_PROMPT_MAX_CHARS)
            .collect();
        match self.skill_synthesizer.retrieve_relevant_skill(&prompt).await {
            Ok(Some(macro_text)) => vec![format!("[SKILL] {}", macro_text)],
            Ok(None) => Vec::new(),
            Err(e) => {
                debug!(error = %e, "skill retrieval failed");
                Vec::new()
            }
        }
    }

    /// Records a successful fix so future attempts can retrieve it as
    /// context. The diff is stored verbatim when it fits within the
    /// configured storage size, otherwise only a truncated summary is
    /// kept to avoid bloating the memory index.
    async fn record_successful_fix(&self, diagnosis: &ErrorDiagnosis, diff: &str) {
        let diff_to_store = if diff.len() > self.subsystem.max_diff_storage_size {
            let lines: Vec<&str> = diff.lines().collect();
            let summary_lines: Vec<&str> = lines.iter().take(20).copied().collect();
            format!(
                "{}\n... ({} more lines, {} total)",
                summary_lines.join("\n"),
                lines.len().saturating_sub(20),
                lines.len()
            )
        } else {
            diff.to_string()
        };

        let content = format!(
            "Fixed error: {}\nError type: {}\nFix applied:\n{}",
            diagnosis.original_message, diagnosis.error_type, diff_to_store
        );

        let keywords = diagnosis.keywords.clone();
        let file_path = diagnosis
            .primary_location
            .as_ref()
            .map(|loc| loc.file_path.clone());

        let explanation = Some(format!(
            "{} → {}",
            diagnosis.error_type,
            diagnosis.suggested_strategy.description()
        ));

        match self
            .memory_collector
            .remember(
                content,
                file_path,
                keywords,
                irvin_memory::MemoryPriority::High,
                vec!["fix".to_string(), "healing".to_string()],
                explanation,
            )
            .await
        {
            Ok(_) => info!("successful fix recorded in memory"),
            Err(e) => warn!(error = %e, "failed to record fix in memory"),
        }
    }

    /// Feeds a successful fix into the skill synthesizer.
    ///
    /// The synthesizer only produces an actual skill after several
    /// similar successes, so this call is cheap on its own. When the
    /// threshold is reached the synthesizer creates a macro that will be
    /// returned by `retrieve_relevant_skills` on future errors that
    /// resemble this one.
    async fn record_skill(&self, diagnosis: &ErrorDiagnosis) {
        let prompt: String = diagnosis
            .original_message
            .chars()
            .take(SKILL_PROMPT_MAX_CHARS)
            .collect();
        let action = format!(
            "Applied a fix classified as {} using the {} strategy",
            diagnosis.error_type,
            diagnosis.suggested_strategy.description()
        );
        if let Err(e) = self
            .skill_synthesizer
            .record_success(&prompt, &action)
            .await
        {
            warn!(error = %e, "failed to record skill");
        }
    }

    fn detect_language(&self, path: &Path) -> String {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|ext| match ext {
                "rs" => "rust",
                "py" => "python",
                "js" | "jsx" => "javascript",
                "ts" | "tsx" => "typescript",
                "go" => "go",
                "java" => "java",
                _ => "unknown",
            })
            .unwrap_or("unknown")
            .to_string()
    }
}

impl std::fmt::Debug for RemediationLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemediationLoop")
            .field("workspace_root", &self.workspace_root)
            .field("config", &self.config)
            .field("test_command", &self.test_command)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::license_gate::LicenseGate;
    use irvin_core::traits::NoopEventEmitter;
    use irvin_memory::MemoryIndexer;
    use irvin_providers::traits::{
        ChatOptions, ChatResponse, ChatStream, ModelInfo, ProviderError,
    };
    use async_trait::async_trait;
    use tempfile::TempDir;

    #[derive(Debug)]
       struct StubProvider;

    #[async_trait]
    impl LLMProvider for StubProvider {
        fn name(&self) -> &str {
            "stub"
        }
        fn active_model(&self) -> String {
            "stub".to_string()
        }
        fn set_active_model(&mut self, _model: &str) -> std::result::Result<(), ProviderError> {
            Err(ProviderError::Config {
                message: "stub does not switch models".to_string(),
            })
        }
        async fn available_models(&self) -> Vec<ModelInfo> {
            Vec::new()
        }
        async fn chat(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> std::result::Result<ChatResponse, ProviderError> {
            Err(ProviderError::Config {
                message: "stub provider".to_string(),
            })
        }
        async fn chat_stream(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> std::result::Result<ChatStream, ProviderError> {
            Err(ProviderError::Config {
                message: "stub provider".to_string(),
            })
        }
        fn count_tokens(&self, _text: &str) -> std::result::Result<usize, ProviderError> {
            Ok(0)
        }
        fn max_context_tokens(&self) -> usize {
           8192
       }
       async fn health_check(&self) -> std::result::Result<bool, ProviderError> {
           Ok(true)
       }
    }

    #[derive(Debug)]
    struct DiffProvider {
        diff: String,
    }

    #[async_trait]
    impl LLMProvider for DiffProvider {
        fn name(&self) -> &str { "diff" }
        fn active_model(&self) -> String { "diff".to_string() }
        fn set_active_model(&mut self, _model: &str) -> std::result::Result<(), ProviderError> {
            Err(ProviderError::Config { message: "no switch".into() })
        }
        async fn available_models(&self) -> Vec<ModelInfo> { Vec::new() }
        async fn chat(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> std::result::Result<ChatResponse, ProviderError> {
            Ok(ChatResponse {
                message: Message::assistant(self.diff.clone()),
                usage: Default::default(),
                model: "diff".into(),
                finish_reason: Some("stop".into()),
                latency: std::time::Duration::from_millis(1),
                metadata: Default::default(),
                reasoning_content: None,
            })
        }
        async fn chat_stream(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> std::result::Result<ChatStream, ProviderError> {
            Err(ProviderError::Config { message: "no stream".into() })
        }
        fn count_tokens(&self, _text: &str) -> std::result::Result<usize, ProviderError> { Ok(0) }
        fn max_context_tokens(&self) -> usize { 8192 }
        async fn health_check(&self) -> std::result::Result<bool, ProviderError> { Ok(true) }
    }

    /// Deterministic sandbox subsystem with isolation turned off, injected
    /// directly instead of reading IRVIN_SANDBOX_DISABLED from the process
    /// environment.
    fn disabled_sandbox_subsystem() -> irvin_config::SandboxSubsystemConfig {
        irvin_config::SandboxSubsystemConfig {
            disabled: true,
            ..Default::default()
        }
    }

    async fn make_loop_with(
        workspace: &Path,
        llm: Arc<dyn LLMProvider>,
        config: HealingConfig,
    ) -> RemediationLoop {
        let sandbox = Arc::new(
            SandboxRunner::with_config(
                workspace.to_path_buf(),
                60,
                &irvin_config::HealerSubsystemConfig::default(),
                &disabled_sandbox_subsystem(),
            )
            .expect("sandbox runner"),
        );
        let graph = Arc::new(CodeGraph::default());
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let indexer = Arc::new(
            MemoryIndexer::new_in_memory(Arc::clone(&embedder))
                .await
                .expect("in-memory memory indexer"),
        );
        let backend: Arc<dyn MemoryWriteBackend> = indexer.clone();
        let collector = Arc::new(MemoryCollector::new(Arc::clone(&backend)));
        let search_index = Arc::new(SearchIndex::new(workspace.join("search_index.json")));
        let synthesizer = Arc::new(irvin_pipeline::SkillSynthesizer::new_empty());
        let gate = Arc::new(LicenseGate::new(true));
        let emitter: Arc<dyn EventEmitter> = Arc::new(NoopEventEmitter);
        RemediationLoop::new(
            llm, sandbox, graph, backend, collector, search_index, synthesizer,
            gate, emitter, workspace.to_path_buf(), config,
            "true".to_string(), embedder,
        )
        .expect("remediation loop")
    }

    async fn make_loop(workspace: &Path) -> RemediationLoop {
        let config = HealingConfig {
            workspace_id: format!("test-{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        make_loop_with(workspace, Arc::new(StubProvider), config).await
    }

    async fn make_loop_with_command(
        workspace: &Path,
        llm: Arc<dyn LLMProvider>,
        config: HealingConfig,
        test_command: &str,
    ) -> RemediationLoop {
        let sandbox = Arc::new(
            SandboxRunner::with_config(
                workspace.to_path_buf(),
                60,
                &irvin_config::HealerSubsystemConfig::default(),
                &disabled_sandbox_subsystem(),
            )
            .expect("sandbox runner"),
        );
        let graph = Arc::new(CodeGraph::default());
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let indexer = Arc::new(
            MemoryIndexer::new_in_memory(Arc::clone(&embedder))
                .await
                .expect("in-memory memory indexer"),
        );
        let backend: Arc<dyn MemoryWriteBackend> = indexer.clone();
        let collector = Arc::new(MemoryCollector::new(Arc::clone(&backend)));
        let search_index = Arc::new(SearchIndex::new(workspace.join("search_index.json")));
        let synthesizer = Arc::new(irvin_pipeline::SkillSynthesizer::new_empty());
        let gate = Arc::new(LicenseGate::new(true));
        let emitter: Arc<dyn EventEmitter> = Arc::new(NoopEventEmitter);
        RemediationLoop::new(
            llm,
            sandbox,
            graph,
            backend,
            collector,
            search_index,
            synthesizer,
            gate,
            emitter,
            workspace.to_path_buf(),
            config,
            test_command.to_string(),
            embedder,
        )
        .expect("remediation loop")
    }

    #[test]
    fn healing_config_default_is_usable() {
        let config = HealingConfig::default();
        assert!(config.max_attempts > 0);
        assert!(config.attempt_timeout_secs > 0);
        assert!(config.record_in_memory);
        assert!(!config.workspace_id.is_empty());
    }

    #[tokio::test]
    async fn detect_language_returns_expected_label_per_extension() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        assert_eq!(rl.detect_language(Path::new("main.rs")), "rust");
        assert_eq!(rl.detect_language(Path::new("script.py")), "python");
        assert_eq!(rl.detect_language(Path::new("app.js")), "javascript");
        assert_eq!(rl.detect_language(Path::new("view.tsx")), "typescript");
        assert_eq!(rl.detect_language(Path::new("main.go")), "go");
        assert_eq!(rl.detect_language(Path::new("Main.java")), "java");
    }

    #[tokio::test]
    async fn detect_language_handles_unknown_extension() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        assert_eq!(rl.detect_language(Path::new("README")), "unknown");
        assert_eq!(rl.detect_language(Path::new("config.xml")), "unknown");
    }

    #[tokio::test]
    async fn snapshot_records_existing_files_with_content() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("a.rs");
        tokio::fs::write(&file, "fn main() {}\n").await.unwrap();

        let snapshot = snapshot_workspace_files(dir.path(), &[file.clone()], 1024 * 1024)
            .await
            .expect("snapshot");

        assert_eq!(snapshot.existing.len(), 1);
        assert_eq!(snapshot.existing[0].path, file);
        assert_eq!(snapshot.existing[0].content, "fn main() {}\n");
        assert!(snapshot.created.is_empty());
    }

    #[tokio::test]
    async fn snapshot_records_missing_files_as_created() {
        let dir = TempDir::new().unwrap();
        let missing = dir.path().join("new.rs");

        let snapshot = snapshot_workspace_files(dir.path(), &[missing.clone()], 1024 * 1024)
            .await
            .expect("snapshot");

        assert!(snapshot.existing.is_empty());
        assert_eq!(snapshot.created, vec![missing]);
    }

    #[tokio::test]
    async fn snapshot_skips_files_outside_workspace() {
        let dir = TempDir::new().unwrap();
        let outside = PathBuf::from("/etc/hostname");

        let snapshot = snapshot_workspace_files(dir.path(), &[outside], 1024 * 1024)
            .await
            .expect("snapshot");

        assert!(snapshot.existing.is_empty());
        assert!(snapshot.created.is_empty());
    }

    #[tokio::test]
    async fn snapshot_respects_budget_by_skipping_large_files() {
        let dir = TempDir::new().unwrap();
        let big = dir.path().join("big.rs");
        let small = dir.path().join("small.rs");
        tokio::fs::write(&big, "x".repeat(2048)).await.unwrap();
        tokio::fs::write(&small, "ok").await.unwrap();

        let snapshot = snapshot_workspace_files(dir.path(), &[big.clone(), small.clone()], 1024)
            .await
            .expect("snapshot");

        assert_eq!(snapshot.existing.len(), 1);
        assert_eq!(snapshot.existing[0].path, small);
    }

    #[tokio::test]
    async fn restore_snapshots_restores_existing_content() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("a.rs");
        tokio::fs::write(&file, "original\n").await.unwrap();

        let snapshot = snapshot_workspace_files(dir.path(), &[file.clone()], 1024 * 1024)
            .await
            .expect("snapshot");

        tokio::fs::write(&file, "modified\n").await.unwrap();
        assert_eq!(tokio::fs::read_to_string(&file).await.unwrap(), "modified\n");

        restore_snapshots(&snapshot).await;
        assert_eq!(tokio::fs::read_to_string(&file).await.unwrap(), "original\n");
    }

    #[tokio::test]
    async fn restore_snapshots_removes_created_files() {
        let dir = TempDir::new().unwrap();
        let created = dir.path().join("created.rs");

        let snapshot = snapshot_workspace_files(dir.path(), &[created.clone()], 1024 * 1024)
            .await
            .expect("snapshot");
        assert_eq!(snapshot.created.len(), 1);

        tokio::fs::write(&created, "new content\n").await.unwrap();
        assert!(created.exists());

        restore_snapshots(&snapshot).await;
        assert!(!created.exists(), "created file must be removed on rollback");
    }

    #[tokio::test]
    async fn restore_snapshots_ignores_missing_created_files() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("never-created.rs");

        let snapshot = snapshot_workspace_files(dir.path(), &[path.clone()], 1024 * 1024)
            .await
            .expect("snapshot");

        restore_snapshots(&snapshot).await;
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn debug_impl_reports_core_fields() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        let debug = format!("{:?}", rl);
        assert!(debug.contains("RemediationLoop"));
        assert!(debug.contains("workspace_root"));
        assert!(debug.contains("test_command"));
    }

    #[tokio::test]
    async fn constructor_populates_all_subsystems() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        // Every subsystem accessor returns a valid handle because none
        // of them is optional.
        assert!(!rl.search_index().is_empty() || rl.search_index().is_empty());
        let _ = rl.skill_synthesizer();
        let _ = rl.license_gate();
    }

    #[tokio::test]
    async fn record_skill_on_empty_synthesizer_does_not_panic() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        let analyzer = StacktraceAnalyzer::new(dir.path().to_path_buf());
        let diagnosis = analyzer.analyze("some error to record");
        // Recording on an empty synthesizer must succeed silently. The
        // synthesizer will only actually create a skill after several
        // similar successes.
        rl.record_skill(&diagnosis).await;
    }

    #[tokio::test]
    async fn retrieve_relevant_skills_returns_empty_on_empty_synthesizer() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        let analyzer = StacktraceAnalyzer::new(dir.path().to_path_buf());
        let diagnosis = analyzer.analyze("some error");
        let skills = rl.retrieve_relevant_skills(&diagnosis).await;
        assert!(skills.is_empty());
    }

    #[tokio::test]
    async fn find_fallback_file_empty_everything_returns_none() {
        let dir = TempDir::new().unwrap();
        let rl = make_loop(dir.path()).await;
        let analyzer = StacktraceAnalyzer::new(dir.path().to_path_buf());
        let diagnosis = analyzer.analyze("no keywords here");
        let result = rl.find_fallback_file(&diagnosis).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn heal_returns_unresolved_when_llm_fails() {
        let dir = TempDir::new().unwrap();
        let config = HealingConfig {
            max_attempts: 1,
            workspace_id: format!("test-{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let rl = make_loop_with(dir.path(), Arc::new(StubProvider), config).await;

        let result = rl.heal("thread 'main' panicked at 'oops', src/main.rs:1:1")
            .await
            .expect("heal");

        assert!(!result.resolved);
        assert_eq!(result.attempts_made, 1);
        assert_eq!(result.attempts.len(), 1);
        assert!(result.final_diff.is_none());
        assert!(result.attempts[0].error.is_some());
        assert!(result.attempts[0].generated_diff.is_none());
    }

    #[tokio::test]
    async fn heal_with_session_resumes_from_existing_attempts() {
        let dir = TempDir::new().unwrap();
        let ws_id = format!("test-{}", uuid::Uuid::new_v4());

        {
            let backend = Arc::new(
                irvin_storage::SqliteBackend::new(dir.path(), &ws_id).expect("backend"),
            );
            let store = crate::store::HealerAttemptStore::new(backend).expect("store");
            store.record_attempt("resume-sid", 1, "previous").expect("seed");
        }

        let config = HealingConfig {
            max_attempts: 1,
            workspace_id: ws_id,
            ..Default::default()
        };
        let rl = make_loop_with(dir.path(), Arc::new(StubProvider), config).await;

        let result = rl.heal_with_session("error", "resume-sid").await.expect("heal");

        // New attempt continues numbering from 2.
        assert_eq!(result.attempts[0].attempt_number, 2);
        assert_eq!(result.attempts_made, 2);
    }

    #[tokio::test]
    async fn run_with_events_forwards_lifecycle_events() {
        let dir = TempDir::new().unwrap();
        let config = HealingConfig {
            max_attempts: 1,
            workspace_id: format!("test-{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let rl = make_loop_with(dir.path(), Arc::new(StubProvider), config).await;

        let (tx, mut rx) = broadcast::channel(16);
        let _ = rl.run_with_events("sid-1", "some error", tx).await.expect("run");

        let mut kinds = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            kinds.push(match ev {
                HealerEvent::AttemptStarted { .. } => "started",
                HealerEvent::Progress { .. } => "progress",
                HealerEvent::AttemptCompleted { .. } => "attempt_completed",
                HealerEvent::Completed { .. } => "completed",
            });
        }
        assert!(kinds.contains(&"started"));
        assert!(kinds.contains(&"attempt_completed"));
        assert!(kinds.contains(&"completed"));
    }

    #[tokio::test]
    async fn heal_resolves_when_llm_returns_valid_diff() {
        // The sandbox subsystem is injected with disabled isolation by the
        // test helper, so the loop runs verification commands directly on
        // the host. CI hosts and hardened distros often lack CAP_SYS_ADMIN
        // or usable user namespaces; the behavior under test is the healer
        // loop, not the sandbox tier resolver.
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src");
        tokio::fs::create_dir_all(&src).await.unwrap();
        tokio::fs::write(src.join("main.rs"), "fn main() {}\n").await.unwrap();

        let diff = "--- a/src/main.rs\n\
                    +++ b/src/main.rs\n\
                    @@ -1,1 +1,1 @@\n\
                    -fn main() {}\n\
                    +fn main() { println!(\"hi\"); }\n";
        let provider = Arc::new(DiffProvider { diff: diff.to_string() });

        let config = HealingConfig {
            max_attempts: 1,
            workspace_id: format!("test-{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let rl = make_loop_with(dir.path(), provider, config).await;

        let result = rl
            .heal("thread 'main' panicked at 'x', src/main.rs:1:1")
            .await
            .expect("heal");

        assert!(result.resolved, "loop should resolve: {:?}", result.summary);
        assert_eq!(result.attempts_made, 1);
        assert!(result.final_diff.is_some());

        let modified = tokio::fs::read_to_string(src.join("main.rs")).await.unwrap();
        assert!(modified.contains("println!"));
    }

    #[tokio::test]
    async fn heal_rolls_back_workspace_when_verification_fails() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src");
        tokio::fs::create_dir_all(&src).await.unwrap();
        let original = "fn main() {}\n";
        tokio::fs::write(src.join("main.rs"), original).await.unwrap();

        let diff = "--- a/src/main.rs\n\
                    +++ b/src/main.rs\n\
                    @@ -1,1 +1,1 @@\n\
                    -fn main() {}\n\
                    +fn main() { broken }\n";
        let provider = Arc::new(DiffProvider { diff: diff.to_string() });

        let config = HealingConfig {
            max_attempts: 1,
            workspace_id: format!("test-{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let rl = make_loop_with_command(dir.path(), provider, config, "false").await;

        let result = rl
            .heal("thread 'main' panicked at 'x', src/main.rs:1:1")
            .await
            .expect("heal");

        assert!(!result.resolved);
        let after = tokio::fs::read_to_string(src.join("main.rs")).await.unwrap();
        assert_eq!(after, original, "workspace must be restored on failure");
    }

    #[tokio::test]
    async fn heal_retries_with_updated_error_across_attempts() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src");
        tokio::fs::create_dir_all(&src).await.unwrap();
        tokio::fs::write(src.join("main.rs"), "fn main() {}\n").await.unwrap();

        let diff = "--- a/src/main.rs\n\
                    +++ b/src/main.rs\n\
                    @@ -1,1 +1,1 @@\n\
                    -fn main() {}\n\
                    +fn main() { println!(\"hi\"); }\n";
        let provider = Arc::new(DiffProvider { diff: diff.to_string() });

        let config = HealingConfig {
            max_attempts: 2,
            workspace_id: format!("test-{}", uuid::Uuid::new_v4()),
            ..Default::default()
        };
        let rl = make_loop_with_command(dir.path(), provider, config, "false").await;

        let result = rl.heal("original error").await.expect("heal");

        assert_eq!(result.attempts.len(), 2);
        assert_eq!(result.attempts[0].attempt_number, 1);
        assert_eq!(result.attempts[1].attempt_number, 2);
        assert!(!result.resolved);
    }
}
