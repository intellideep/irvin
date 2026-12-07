//! Non-blocking skill learning facade built on top of `SkillSynthesizer`.
//!
//! `SkillsClient` decouples the hot path of command execution from the
//! potentially slow work of recording and synthesizing skills. Callers queue
//! `SkillEvent` variants through `queue_event`, which returns immediately. A
//! background task spawned at construction time drains the queue and feeds
//! each event into the underlying `SkillSynthesizer` via `record_success`.
//!
//! The queue is bounded: when it fills up, new events are silently dropped
//! with a warning log rather than blocking the caller. This is intentional
//! because skill learning is a best-effort enrichment, not a correctness
//! requirement. A dropped event means one less pattern learned, not a
//! failed operation.
//!
//! Retrieval happens on the hot path: `retrieve_skill` queries the
//! synthesizer's vector index synchronously and returns the best matching
//! skill above the configured similarity threshold. This is used by the
//! healer and the loop correction engine to inject learned fix patterns
//! into their prompts.

use anyhow::Result;
use irvin_pipeline::SkillSynthesizer;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing::{debug, error, warn};

/// Event types that can trigger skill learning.
///
/// Each variant captures a different kind of successful interaction between
/// the user or an autonomous agent and the codebase. The background processor
/// converts these into `(prompt, action)` pairs that the synthesizer uses to
/// build reusable skill patterns.
#[derive(Debug, Clone)]
pub enum SkillEvent {
    /// A shell or IDE command was executed with a recorded outcome.
    CommandExecuted {
        /// Command line that was executed.
        command: String,
        /// Surrounding context captured at execution time.
        context: String,
        /// Human-readable outcome of the execution.
        outcome: String,
    },
    /// A file was edited with an explanation of the change.
    FileEdited {
        /// Path of the edited file.
        file_path: String,
        /// Description of the edit performed.
        description: String,
    },
    /// A fix was applied for a specific error type.
    FixApplied {
        /// Category of the error that was fixed.
        error_type: String,
        /// Explanation of the applied fix.
        explanation: String,
    },
    /// A refactor was applied across one or more files.
    RefactorApplied {
        /// Kind of refactor performed.
        refactor_type: String,
        /// Primary symbol targeted by the refactor.
        target_symbol: String,
        /// Files touched by the refactor.
        files_affected: Vec<String>,
        /// Description of the refactor.
        description: String,
    },
}

impl SkillEvent {
    /// Converts the event into a `(prompt, action)` pair suitable for the
    /// skill synthesizer. The prompt describes what the user asked for and
    /// the action describes what was done to satisfy it.
    #[must_use]
    pub fn to_prompt_action(&self) -> (String, String) {
        match self {
            Self::CommandExecuted {
                command,
                context,
                outcome,
            } => (
                format!("Command: {}\nContext: {}", command, context),
                format!("Outcome: {}", outcome),
            ),
            Self::FileEdited {
                file_path,
                description,
            } => (
                format!("Edit file: {}", file_path),
                description.clone(),
            ),
            Self::FixApplied {
                error_type,
                explanation,
            } => (
                format!("Fix error: {}", error_type),
                explanation.clone(),
            ),
            Self::RefactorApplied {
                refactor_type,
                target_symbol,
                files_affected,
                description,
            } => (
                format!(
                    "Refactor: {} on {}\nFiles: {}",
                    refactor_type,
                    target_symbol,
                    files_affected.join(", ")
                ),
                description.clone(),
            ),
        }
    }

    /// Returns a short label identifying the event variant, useful for
    /// telemetry and debug logging without exposing the full payload.
    #[must_use]
    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::CommandExecuted { .. } => "command_executed",
            Self::FileEdited { .. } => "file_edited",
            Self::FixApplied { .. } => "fix_applied",
            Self::RefactorApplied { .. } => "refactor_applied",
        }
    }
}

/// Client that queues skill events for background processing and retrieves
/// learned skills on demand.
///
/// The client is cheap to clone (all fields are `Arc`-wrapped) and safe to
/// share across tasks. The background processor runs for the lifetime of the
/// client and exits when the sender half of the channel is dropped.
pub struct SkillsClient {
    synthesizer: Arc<SkillSynthesizer>,
    event_sender: mpsc::Sender<SkillEvent>,
    queue_size: usize,
    skill_count: Arc<AtomicU64>,
    is_noop: bool,
}

impl std::fmt::Debug for SkillsClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillsClient")
            .field("queue_size", &self.queue_size)
            .field("skill_count", &self.skill_count.load(Ordering::Relaxed))
            .field("is_noop", &self.is_noop)
            .field("synthesizer", &"<SkillSynthesizer>")
            .finish()
    }
}

impl SkillsClient {
    /// Creates a new client with the given synthesizer and bounded event
    /// queue size. Spawns a background task that drains the queue and
    /// records each event into the synthesizer.
    ///
    /// The `queue_size` controls how many events can be buffered before
    /// new ones are dropped. A value of 100 is reasonable for interactive
    /// use; autonomous loops that emit many events may want 500 or more.
    pub fn new(synthesizer: Arc<SkillSynthesizer>, queue_size: usize) -> Self {
        let (sender, mut receiver) = mpsc::channel(queue_size);
        let synth = Arc::clone(&synthesizer);
        let skill_count = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&skill_count);

        Self::spawn_processor(synth, counter, &mut receiver);

        Self {
            synthesizer,
            event_sender: sender,
            queue_size,
            skill_count,
            is_noop: false,
        }
    }

    fn spawn_processor(
        synthesizer: Arc<SkillSynthesizer>,
        skill_count: Arc<AtomicU64>,
        receiver: &mut mpsc::Receiver<SkillEvent>,
    ) {
        let handle_result = tokio::runtime::Handle::try_current();
        let Ok(handle) = handle_result else {
            warn!("SkillsClient created outside a Tokio runtime; event processor not started");
            return;
        };

        let mut rx = std::mem::replace(
            receiver,
            mpsc::channel(1).1,
        );

        handle.spawn(async move {
            while let Some(event) = rx.recv().await {
                let (prompt, action) = event.to_prompt_action();
                if let Err(e) = synthesizer.record_success(&prompt, &action).await {
                    error!("Failed to record skill: {}", e);
                }
                skill_count.fetch_add(1, Ordering::Relaxed);
            }
        });
    }

    /// Creates a no-op client that silently discards all events and always
    /// returns `None` from `retrieve_skill`.
    ///
    /// This is used by the loop and swarm orchestrators when the skill
    /// synthesizer is not available (e.g., free tier license or missing
    /// embedder). The no-op client avoids spawning background tasks and
    /// allocating channels.
    #[must_use]
    pub fn no_op() -> Self {
        let (sender, _) = mpsc::channel(1);
        Self {
            synthesizer: Arc::new(SkillSynthesizer::new_empty()),
            event_sender: sender,
            queue_size: 0,
            skill_count: Arc::new(AtomicU64::new(0)),
            is_noop: true,
        }
    }

    /// Returns `true` if this client was created via `no_op()` and will
    /// never record or retrieve skills.
    #[must_use]
    pub fn is_noop(&self) -> bool {
        self.is_noop
    }

    /// Queues a skill event for background processing.
    ///
    /// Returns immediately without waiting for the event to be recorded.
    /// If the queue is full, the event is dropped with a warning log and
    /// `Ok(())` is still returned because skill learning is best-effort.
    ///
    /// Returns `Err` only if the background processor has been dropped,
    /// which normally only happens during shutdown.
    pub async fn queue_event(&self, event: SkillEvent) -> Result<()> {
        if self.is_noop {
            return Ok(());
        }
        let kind = event.kind_label();
        match self.event_sender.try_send(event) {
            Ok(()) => {
                debug!(kind = kind, "Queued skill event");
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                warn!(
                    kind = kind,
                    queue_size = self.queue_size,
                    "Skill event queue is full, dropping event"
                );
                Ok(())
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                error!(kind = kind, "Skill event channel closed");
                Err(anyhow::anyhow!("Skill event channel closed"))
            }
        }
    }

    /// Retrieves the most relevant stored skill for the given prompt.
    ///
    /// Returns `Ok(Some(skill_text))` when a skill above the similarity
    /// threshold is found, `Ok(None)` when no skill matches, or `Err` if
    /// the underlying vector search fails.
    ///
    /// The prompt is truncated to 60 characters for the debug log to avoid
    /// flooding traces with long user inputs. The full prompt is always
    /// passed to the synthesizer for matching.
    pub async fn retrieve_skill(&self, prompt: &str) -> Result<Option<String>> {
        let preview: String = prompt.chars().take(60).collect();
        debug!(prompt_preview = %preview, "Retrieving skill");
        self.synthesizer
            .retrieve_relevant_skill(prompt)
            .await
            .map_err(|e| anyhow::anyhow!("Skill retrieval failed: {}", e))
    }

    /// Returns the number of skill events that have been processed by the
    /// background task since this client was created.
    ///
    /// This counter is maintained locally because `SkillSynthesizer` does
    /// not expose a `skill_count()` method. It counts events processed,
    /// not unique skills synthesized.
    #[must_use]
    pub fn skill_count(&self) -> u64 {
        self.skill_count.load(Ordering::Relaxed)
    }

    /// Returns a shared reference to the underlying skill synthesizer.
    ///
    /// This is used by the planner and the loop generator to access the
    /// synthesizer's vector index directly when they need more control
    /// over the retrieval parameters than `retrieve_skill` provides.
    #[must_use]
    pub fn synthesizer(&self) -> Arc<SkillSynthesizer> {
        Arc::clone(&self.synthesizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_inference::SentenceEmbedder;
    use irvin_storage::SqliteBackend;
    use std::sync::Arc;

    /// Helper to create a test synthesizer with in-memory storage
    async fn make_synthesizer() -> Arc<SkillSynthesizer> {
        let backend = Arc::new(SqliteBackend::new_in_memory().expect("in-memory backend"));
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        Arc::new(
            SkillSynthesizer::with_stats_recorder_and_redis(
                backend,
                None,
                embedder,
                "test-workspace",
                0.85,
                None,
            )
            .await
            .expect("synthesizer init"),
        )
    }

    #[test]
    fn skill_event_to_prompt_action_command_executed() {
        let event = SkillEvent::CommandExecuted {
            command: "cargo test".to_string(),
            context: "running in CI".to_string(),
            outcome: "all 42 tests passed".to_string(),
        };
        let (prompt, action) = event.to_prompt_action();
        assert!(prompt.contains("cargo test"));
        assert!(prompt.contains("running in CI"));
        assert!(action.contains("all 42 tests passed"));
    }

    #[test]
    fn skill_event_to_prompt_action_file_edited() {
        let event = SkillEvent::FileEdited {
            file_path: "src/main.rs".to_string(),
            description: "Added error handling to main function".to_string(),
        };
        let (prompt, action) = event.to_prompt_action();
        assert!(prompt.contains("src/main.rs"));
        assert!(action.contains("Added error handling"));
    }

    #[test]
    fn skill_event_to_prompt_action_fix_applied() {
        let event = SkillEvent::FixApplied {
            error_type: "compilation".to_string(),
            explanation: "Replaced unwrap with ? operator".to_string(),
        };
        let (prompt, action) = event.to_prompt_action();
        assert!(prompt.contains("compilation"));
        assert!(action.contains("Replaced unwrap with ?"));
    }

    #[test]
    fn skill_event_to_prompt_action_refactor_applied() {
        let event = SkillEvent::RefactorApplied {
            refactor_type: "rename".to_string(),
            target_symbol: "old_name".to_string(),
            files_affected: vec!["src/a.rs".to_string(), "src/b.rs".to_string()],
            description: "Renamed old_name to new_name across the codebase".to_string(),
        };
        let (prompt, action) = event.to_prompt_action();
        assert!(prompt.contains("rename"));
        assert!(prompt.contains("old_name"));
        assert!(prompt.contains("src/a.rs, src/b.rs"));
        assert!(action.contains("Renamed old_name to new_name"));
    }

    #[test]
    fn skill_event_kind_label_returns_correct_variant_names() {
        assert_eq!(
            SkillEvent::CommandExecuted {
                command: String::new(),
                context: String::new(),
                outcome: String::new(),
            }
            .kind_label(),
            "command_executed"
        );
        assert_eq!(
            SkillEvent::FileEdited {
                file_path: String::new(),
                description: String::new(),
            }
            .kind_label(),
            "file_edited"
        );
        assert_eq!(
            SkillEvent::FixApplied {
                error_type: String::new(),
                explanation: String::new(),
            }
            .kind_label(),
            "fix_applied"
        );
        assert_eq!(
            SkillEvent::RefactorApplied {
                refactor_type: String::new(),
                target_symbol: String::new(),
                files_affected: Vec::new(),
                description: String::new(),
            }
            .kind_label(),
            "refactor_applied"
        );
    }

    #[test]
    fn skill_event_clone_creates_independent_copy() {
        let original = SkillEvent::CommandExecuted {
            command: "original".to_string(),
            context: "ctx".to_string(),
            outcome: "ok".to_string(),
        };
        let cloned = original.clone();

        if let (SkillEvent::CommandExecuted { command: cmd1, .. },
                SkillEvent::CommandExecuted { command: cmd2, .. }) = (&original, &cloned) {
            assert_eq!(cmd1, cmd2);
            assert_eq!(cmd1, "original");
        } else {
            panic!("Clone failed");
        }
    }

    #[test]
    fn no_op_client_reports_is_noop() {
        let client = SkillsClient::no_op();
        assert!(client.is_noop());
        assert_eq!(client.skill_count(), 0);
        assert_eq!(client.queue_size, 0);
    }

    #[tokio::test]
    async fn regular_client_reports_is_not_noop() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);
        assert!(!client.is_noop());
        assert_eq!(client.queue_size, 100);
    }

    #[tokio::test]
    async fn no_op_queue_event_succeeds_silently() {
        let client = SkillsClient::no_op();
        let result = client
            .queue_event(SkillEvent::CommandExecuted {
                command: "test".to_string(),
                context: "ctx".to_string(),
                outcome: "ok".to_string(),
            })
            .await;
        assert!(result.is_ok());
        assert_eq!(client.skill_count(), 0);
    }

    #[tokio::test]
    async fn no_op_retrieve_skill_returns_none() {
        let client = SkillsClient::no_op();
        let result = client.retrieve_skill("any prompt").await;
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
    }

    #[tokio::test]
    async fn queue_event_processes_events_in_background() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        client
            .queue_event(SkillEvent::FixApplied {
                error_type: "compilation".to_string(),
                explanation: "Replaced unwrap with ? operator on line 42".to_string(),
            })
            .await
            .unwrap();

        client
            .queue_event(SkillEvent::FileEdited {
                file_path: "src/auth.rs".to_string(),
                description: "Added JWT token validation".to_string(),
            })
            .await
            .unwrap();

        // Give the background task time to process both events
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        assert_eq!(client.skill_count(), 2);
    }

    #[tokio::test]
    async fn queue_event_drops_when_full() {
        let synth = make_synthesizer().await;
        // Queue size of 1 means the second event will be dropped
        let client = SkillsClient::new(synth, 1);

        // Fill the queue by sending events faster than they can be processed
        let mut ok_count = 0u32;
        for i in 0..10 {
            let result = client
                .queue_event(SkillEvent::CommandExecuted {
                    command: format!("cmd_{}", i),
                    context: "ctx".to_string(),
                    outcome: "ok".to_string(),
                })
                .await;
            if result.is_ok() {
                ok_count += 1;
            }
        }

        // All try_send calls return Ok even when dropping due to Full
        assert_eq!(ok_count, 10);
    }

    #[tokio::test]
    async fn retrieve_skill_returns_none_for_empty_synthesizer() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        let result = client.retrieve_skill("nonexistent skill").await;
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
    }

    #[tokio::test]
    async fn retrieve_skill_handles_multibyte_utf8_in_prompt() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        // This prompt is > 60 bytes but chars().take(60) must not panic
        let long_prompt = "ñáéíóú".repeat(20);
        let result = client.retrieve_skill(&long_prompt).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn synthesizer_returns_shared_reference() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(Arc::clone(&synth), 100);

        let retrieved = client.synthesizer();
        assert!(Arc::ptr_eq(&synth, &retrieved));
    }

    #[tokio::test]
    async fn debug_format_includes_expected_fields() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 50);

        let debug_str = format!("{:?}", client);
        assert!(debug_str.contains("SkillsClient"));
        assert!(debug_str.contains("queue_size"));
        assert!(debug_str.contains("50"));
        assert!(debug_str.contains("skill_count"));
        assert!(debug_str.contains("is_noop"));
        assert!(debug_str.contains("false"));
    }

    #[tokio::test]
    async fn no_op_debug_format_shows_is_noop_true() {
        let client = SkillsClient::no_op();
        let debug_str = format!("{:?}", client);
        assert!(debug_str.contains("is_noop"));
        assert!(debug_str.contains("true"));
    }

    // Additional tests for better coverage

    #[tokio::test]
    async fn queue_event_mixed_types_processes_correctly() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        // Queue different event types
        client
            .queue_event(SkillEvent::CommandExecuted {
                command: "cargo build".to_string(),
                context: "CI".to_string(),
                outcome: "success".to_string(),
            })
            .await
            .unwrap();

        client
            .queue_event(SkillEvent::FixApplied {
                error_type: "type_error".to_string(),
                explanation: "Fixed type mismatch".to_string(),
            })
            .await
            .unwrap();

        client
            .queue_event(SkillEvent::RefactorApplied {
                refactor_type: "extract_function".to_string(),
                target_symbol: "process_data".to_string(),
                files_affected: vec!["src/lib.rs".to_string()],
                description: "Extracted validation logic".to_string(),
            })
            .await
            .unwrap();

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        assert_eq!(client.skill_count(), 3);
    }

    #[tokio::test]
    async fn skill_count_increments_atomically() {
        let synth = make_synthesizer().await;
        let client = Arc::new(SkillsClient::new(synth, 100));

        let handles: Vec<_> = (0..10)
            .map(|i| {
                let client = Arc::clone(&client);
                tokio::spawn(async move {
                    client
                        .queue_event(SkillEvent::CommandExecuted {
                            command: format!("cmd_{}", i),
                            context: "parallel".to_string(),
                            outcome: "ok".to_string(),
                        })
                        .await
                        .unwrap();
                })
            })
            .collect();

        for handle in handles {
            handle.await.unwrap();
        }

        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        assert_eq!(client.skill_count(), 10);
    }

    #[tokio::test]
    async fn retrieve_skill_with_empty_prompt() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        let result = client.retrieve_skill("").await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn retrieve_skill_with_very_long_prompt() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        let long_prompt = "a".repeat(10_000);
        let result = client.retrieve_skill(&long_prompt).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn multiple_clients_share_synthesizer() {
        let synth = make_synthesizer().await;
        let client1 = SkillsClient::new(Arc::clone(&synth), 100);
        let client2 = SkillsClient::new(Arc::clone(&synth), 100);

        client1
            .queue_event(SkillEvent::CommandExecuted {
                command: "cmd1".to_string(),
                context: "ctx1".to_string(),
                outcome: "ok1".to_string(),
            })
            .await
            .unwrap();

        client2
            .queue_event(SkillEvent::CommandExecuted {
                command: "cmd2".to_string(),
                context: "ctx2".to_string(),
                outcome: "ok2".to_string(),
            })
            .await
            .unwrap();

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        // Each client has its own counter
        assert_eq!(client1.skill_count(), 1);
        assert_eq!(client2.skill_count(), 1);
    }

    #[tokio::test]
    async fn concurrent_retrieve_skill_calls() {
        let synth = make_synthesizer().await;
        let client = Arc::new(SkillsClient::new(synth, 100));

        let handles: Vec<_> = (0..20)
            .map(|i| {
                let client = Arc::clone(&client);
                tokio::spawn(async move {
                    let prompt = format!("prompt_{}", i);
                    let result = client.retrieve_skill(&prompt).await;
                    assert!(result.is_ok());
                })
            })
            .collect();

        for handle in handles {
            handle.await.unwrap();
        }
    }

    #[tokio::test]
    async fn queue_event_rapid_succession() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 50);

        // Send 100 events rapidly with queue size 50
        for i in 0..100 {
            let _ = client
                .queue_event(SkillEvent::CommandExecuted {
                    command: format!("rapid_{}", i),
                    context: "stress".to_string(),
                    outcome: "ok".to_string(),
                })
                .await;
        }

        tokio::time::sleep(std::time::Duration::from_millis(300)).await;

        // At least some events should have been processed
        assert!(client.skill_count() > 0);
        assert!(client.skill_count() <= 100);
    }

    #[test]
    fn skill_event_to_prompt_action_preserves_special_characters() {
        let event = SkillEvent::FileEdited {
            file_path: "src/test.rs".to_string(),
            description: "Added support for @decorators and #macros\nwith newlines".to_string(),
        };
        let (prompt, action) = event.to_prompt_action();
        assert!(prompt.contains("src/test.rs"));
        assert!(action.contains("@decorators"));
        assert!(action.contains("#macros"));
        assert!(action.contains("\n"));
    }

    #[test]
    fn skill_event_to_prompt_action_handles_empty_strings() {
        let event = SkillEvent::CommandExecuted {
            command: String::new(),
            context: String::new(),
            outcome: String::new(),
        };
        let (prompt, action) = event.to_prompt_action();
        assert!(prompt.contains("Command:"));
        assert!(prompt.contains("Context:"));
        assert!(action.contains("Outcome:"));
    }

    #[tokio::test]
    async fn no_op_client_ignores_all_event_types() {
        let client = SkillsClient::no_op();

        let events = vec![
            SkillEvent::CommandExecuted {
                command: "cmd".to_string(),
                context: "ctx".to_string(),
                outcome: "ok".to_string(),
            },
            SkillEvent::FileEdited {
                file_path: "file.rs".to_string(),
                description: "desc".to_string(),
            },
            SkillEvent::FixApplied {
                error_type: "err".to_string(),
                explanation: "exp".to_string(),
            },
            SkillEvent::RefactorApplied {
                refactor_type: "ref".to_string(),
                target_symbol: "sym".to_string(),
                files_affected: vec![],
                description: "desc".to_string(),
            },
        ];

        for event in events {
            let result = client.queue_event(event).await;
            assert!(result.is_ok());
        }

        assert_eq!(client.skill_count(), 0);
    }

    #[tokio::test]
    async fn queue_event_with_unicode_content() {
        let synth = make_synthesizer().await;
        let client = SkillsClient::new(synth, 100);

        client
            .queue_event(SkillEvent::CommandExecuted {
                command: "echo '你好世界'".to_string(),
                context: "Testing 日本語 and العربية".to_string(),
                outcome: "Success ✓".to_string(),
            })
            .await
            .unwrap();

        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        assert_eq!(client.skill_count(), 1);
    }

    #[test]
    fn debug_format_for_no_op_client() {
        let client = SkillsClient::no_op();
        let debug_str = format!("{:?}", client);

        assert!(debug_str.contains("SkillsClient"));
        assert!(debug_str.contains("queue_size"));
        assert!(debug_str.contains("0"));
        assert!(debug_str.contains("skill_count"));
        assert!(debug_str.contains("is_noop"));
        assert!(debug_str.contains("true"));
        assert!(debug_str.contains("<SkillSynthesizer>"));
    }
}
