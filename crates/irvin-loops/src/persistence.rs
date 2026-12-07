//! Atomic persistence for loop state using the centralized SQLite backend.
//!
//! The loop store provides durable storage for autonomous loop state so that
//! loops survive process restarts and can be resumed from their last
//! persisted position. Each loop is identified by a unique string ID and is
//! stored as a single row in the loops table. The loop configuration and
//! iteration history are serialised as JSON blobs alongside the scalar
//! fields, which keeps the schema stable while allowing the configuration
//! and history structures to evolve independently.
//!
//! All database operations run inside spawn_blocking tasks so that the
//! synchronous SQLite calls never block the async runtime. The writer
//! connection is used for both reads and writes to guarantee read-your-writes
//! consistency within a single process. Fields that are not persisted by the
//! current schema, such as metadata, agent state, and per-status iteration
//! counters, are reconstructed with default values on load.

use super::types::{IterationRecord, LoopConfig, LoopState};
use irvin_core::{IrvinError, Result as IrvinResult};
use irvin_storage::SqliteBackend;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::info;

/// Namespaced table name to avoid collisions with the `loops` table already
/// defined in the `irvin-storage` MASTER_SCHEMA.
const TABLE: &str = "irvin_loops";

/// Durable store for autonomous loop state backed by the shared SQLite
/// database. The store exposes the standard create-read-update-delete
/// operations plus specialised queries for listing all loops and finding
/// loops that are still active.
#[derive(Debug)]
pub struct LoopStore {
    backend: Arc<SqliteBackend>,
}

impl LoopStore {
    /// Creates a new loop store on top of the given SQLite backend.
    /// Ensures the `irvin_loops` table exists before returning.
    pub fn new(backend: Arc<SqliteBackend>) -> IrvinResult<Self> {
        Self::ensure_schema(&backend)?;
        info!("LoopStore initialized with centralized SQLite backend");
        Ok(Self { backend })
    }

    /// Creates the `irvin_loops` table if it does not already exist.
    /// Safe to call on every startup; uses IF NOT EXISTS.
    fn ensure_schema(backend: &Arc<SqliteBackend>) -> IrvinResult<()> {
        let conn = backend.writer();
        let guard = conn.lock();
        guard
            .execute(
                &format!(
                    "CREATE TABLE IF NOT EXISTS {TABLE} (
                        loop_id           TEXT PRIMARY KEY,
                        goal              TEXT NOT NULL,
                        status            TEXT NOT NULL,
                        current_iteration INTEGER NOT NULL DEFAULT 0,
                        max_iterations    INTEGER NOT NULL DEFAULT 10,
                        total_tokens_used INTEGER NOT NULL DEFAULT 0,
                        config_json       TEXT NOT NULL DEFAULT '{{}}',
                        history_json      TEXT NOT NULL DEFAULT '[]',
                        branch_name       TEXT,
                        original_branch   TEXT,
                        workspace_path    TEXT NOT NULL,
                        created_at        INTEGER NOT NULL DEFAULT 0,
                        updated_at        INTEGER NOT NULL DEFAULT 0
                    )"
                ),
                [],
            )
            .map_err(|e| {
                IrvinError::storage(format!("Failed to create {TABLE} table: {e}"))
            })?;
        Ok(())
    }

    /// Persists a loop state to the database, inserting a new row or
    /// replacing the existing one when the loop ID already exists. The
    /// configuration and iteration history are serialised to JSON before
    /// storage. Fields that are not part of the schema, such as metadata
    /// and agent state, are not persisted and will be reconstructed with
    /// default values on the next load.
    pub async fn save(&self, state: &LoopState) -> IrvinResult<()> {
        let conn = self.backend.writer();
        let state = state.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let config_json =
                serde_json::to_string(&state.config).unwrap_or_else(|_| "{}".to_string());
            let history_json =
                serde_json::to_string(&state.history).unwrap_or_else(|_| "[]".to_string());
            guard
                .execute(
                    &format!(
                        "INSERT OR REPLACE INTO {TABLE} \
                         (loop_id, goal, status, current_iteration, max_iterations, \
                          total_tokens_used, config_json, history_json, \
                          branch_name, original_branch, workspace_path, \
                          created_at, updated_at) \
                         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)"
                    ),
                    rusqlite::params![
                        state.id,
                        state.goal,
                        state.status.to_string(),
                        state.current_iteration as i64,
                        state.max_iterations as i64,
                        state.total_tokens_used as i64,
                        config_json,
                        history_json,
                        state.branch_name,
                        state.original_branch,
                        state.workspace_path.display().to_string(),
                        state.created_at as i64,
                        state.updated_at as i64,
                    ],
                )
                .map_err(|e| IrvinError::storage(format!("Failed to save loop: {e}")))?;
            Ok::<(), IrvinError>(())
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Loop save task panicked: {e}")))?
    }

    /// Loads a loop state by its unique identifier. Returns None when no
    /// loop with the given ID exists in the database. Deserialisation
    /// errors in the configuration or history JSON fall back to default
    /// values rather than failing the entire load, so that a corrupted
    /// JSON blob does not prevent the loop from being recovered.
    pub async fn load(&self, loop_id: &str) -> IrvinResult<Option<LoopState>> {
        let conn = self.backend.writer();
        let loop_id = loop_id.to_string();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let result = guard.query_row(
                &format!(
                    "SELECT goal, status, current_iteration, max_iterations, \
                            total_tokens_used, config_json, history_json, \
                            branch_name, original_branch, workspace_path, \
                            created_at, updated_at \
                     FROM {TABLE} WHERE loop_id = ?1"
                ),
                [&loop_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, Option<String>>(7)?,
                        row.get::<_, Option<String>>(8)?,
                        row.get::<_, String>(9)?,
                        row.get::<_, i64>(10)?,
                        row.get::<_, i64>(11)?,
                    ))
                },
            );
            match result {
                Ok((
                    goal,
                    status,
                    iter,
                    max_iter,
                    tokens,
                    config_json,
                    history_json,
                    branch,
                    original,
                    ws_path,
                    created,
                    updated,
                )) => Ok(Some(build_loop_state(
                    loop_id,
                    goal,
                    &status,
                    iter,
                    max_iter,
                    tokens,
                    &config_json,
                    &history_json,
                    branch,
                    original,
                    ws_path,
                    created,
                    updated,
                ))),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(IrvinError::storage(format!("Failed to load loop: {e}"))),
            }
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Loop load task panicked: {e}")))?
    }

    /// Deletes a loop from the database by its unique identifier. Deleting
    /// a loop that does not exist is a no-op and does not return an error.
    pub async fn delete(&self, loop_id: &str) -> IrvinResult<()> {
        let conn = self.backend.writer();
        let loop_id = loop_id.to_string();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard
                .execute(
                    &format!("DELETE FROM {TABLE} WHERE loop_id = ?1"),
                    [&loop_id],
                )
                .map_err(|e| IrvinError::storage(format!("Failed to delete loop: {e}")))?;
            Ok::<(), IrvinError>(())
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Loop delete task panicked: {e}")))?
    }

    /// Returns every persisted loop ordered by the most recently updated
    /// first. This is the primary listing endpoint used by the orchestrator
    /// to display loop history and by the resume logic to discover loops
    /// that were interrupted by a process restart.
    pub async fn list_all(&self) -> IrvinResult<Vec<LoopState>> {
        let conn = self.backend.writer();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let mut stmt = guard
                .prepare(&format!(
                    "SELECT loop_id, goal, status, current_iteration, max_iterations, \
                            total_tokens_used, config_json, history_json, \
                            branch_name, original_branch, workspace_path, \
                            created_at, updated_at \
                     FROM {TABLE} ORDER BY updated_at DESC"
                ))
                .map_err(|e| {
                    IrvinError::storage(format!("Failed to prepare loop list: {e}"))
                })?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, i64>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, String>(7)?,
                        row.get::<_, Option<String>>(8)?,
                        row.get::<_, Option<String>>(9)?,
                        row.get::<_, String>(10)?,
                        row.get::<_, i64>(11)?,
                        row.get::<_, i64>(12)?,
                    ))
                })
                .map_err(|e| IrvinError::storage(format!("Failed to query loops: {e}")))?;
            let mut results = Vec::new();
            for row in rows {
                let (
                    id,
                    goal,
                    status,
                    iter,
                    max_iter,
                    tokens,
                    config_json,
                    history_json,
                    branch,
                    original,
                    ws_path,
                    created,
                    updated,
                ) = row.map_err(|e| IrvinError::storage(format!("Row parse error: {e}")))?;
                results.push(build_loop_state(
                    id,
                    goal,
                    &status,
                    iter,
                    max_iter,
                    tokens,
                    &config_json,
                    &history_json,
                    branch,
                    original,
                    ws_path,
                    created,
                    updated,
                ));
            }
            Ok::<Vec<LoopState>, IrvinError>(results)
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Loop list task panicked: {e}")))?
    }

    /// Returns only loops whose status is Running or Paused, ordered by the
    /// most recently updated first. This query is used by the resume logic
    /// after a process restart to discover loops that were interrupted
    /// mid-execution and need to be picked up again.
    pub async fn find_active(&self) -> IrvinResult<Vec<LoopState>> {
        let conn = self.backend.writer();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let mut stmt = guard
                .prepare(&format!(
                    "SELECT loop_id, goal, status, current_iteration, max_iterations, \
                            total_tokens_used, config_json, history_json, \
                            branch_name, original_branch, workspace_path, \
                            created_at, updated_at \
                     FROM {TABLE} \
                     WHERE status LIKE '%Running%' OR status LIKE '%Paused%' \
                     ORDER BY updated_at DESC"
                ))
                .map_err(|e| {
                    IrvinError::storage(format!(
                        "Failed to prepare active loops: {e}"
                    ))
                })?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, i64>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, String>(7)?,
                        row.get::<_, Option<String>>(8)?,
                        row.get::<_, Option<String>>(9)?,
                        row.get::<_, String>(10)?,
                        row.get::<_, i64>(11)?,
                        row.get::<_, i64>(12)?,
                    ))
                })
                .map_err(|e| {
                    IrvinError::storage(format!("Failed to query active loops: {e}"))
                })?;
            let mut results = Vec::new();
            for row in rows {
                let (
                    id,
                    goal,
                    status,
                    iter,
                    max_iter,
                    tokens,
                    config_json,
                    history_json,
                    branch,
                    original,
                    ws_path,
                    created,
                    updated,
                ) = row.map_err(|e| IrvinError::storage(format!("Row parse error: {e}")))?;
                results.push(build_loop_state(
                    id,
                    goal,
                    &status,
                    iter,
                    max_iter,
                    tokens,
                    &config_json,
                    &history_json,
                    branch,
                    original,
                    ws_path,
                    created,
                    updated,
                ));
            }
            Ok::<Vec<LoopState>, IrvinError>(results)
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Loop find_active task panicked: {e}")))?
    }
}

/// Reconstructs a LoopState from the raw column values returned by a
/// database query. Configuration and history JSON blobs that fail to
/// deserialise fall back to their default representations so that a
/// corrupted row does not prevent the loop from being loaded. Fields that
/// are not stored in the schema, such as metadata and agent state, are
/// initialised with their default values.
fn build_loop_state(
    id: String,
    goal: String,
    status_str: &str,
    current_iteration: i64,
    max_iterations: i64,
    total_tokens_used: i64,
    config_json: &str,
    history_json: &str,
    branch_name: Option<String>,
    original_branch: Option<String>,
    workspace_path: String,
    created_at: i64,
    updated_at: i64,
) -> LoopState {
    let config: LoopConfig = serde_json::from_str(config_json).unwrap_or_default();
    let history: Vec<IterationRecord> = serde_json::from_str(history_json).unwrap_or_default();
    LoopState {
        id,
        goal,
        status: status_str.parse().unwrap_or_default(),
        current_iteration: current_iteration as usize,
        max_iterations: max_iterations as usize,
        history,
        created_at: created_at as u64,
        updated_at: updated_at as u64,
        branch_name: branch_name.unwrap_or_default(),
        original_branch: original_branch.unwrap_or_default(),
        workspace_path: std::path::PathBuf::from(workspace_path),
        llm_budget_tokens: config.max_llm_tokens_per_loop,
        total_tokens_used: total_tokens_used as usize,
        config: config.clone(),
        metadata: HashMap::new(),
        successful_iterations: 0,
        failed_iterations: 0,
        agent_id: config.agent_id.clone(),
        agent_state: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LoopStatus, TaskOutcome};
    use std::path::PathBuf;

    async fn make_store() -> LoopStore {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory sqlite backend for tests"),
        );
        LoopStore::new(backend).expect("loop store creation must succeed")
    }

    fn make_loop_state(goal: &str) -> LoopState {
        LoopState::new(
            goal.to_string(),
            LoopConfig::default(),
            PathBuf::from("/tmp/test-workspace"),
        )
    }

    fn make_iteration_record(iteration: usize, score: u8) -> IterationRecord {
        IterationRecord {
            iteration,
            plan_id: format!("plan-{}", iteration),
            outcomes: Vec::new(),
            verification_output: "ok".to_string(),
            integrity_score: 0.9,
            score,
            timestamp_start: 1000,
            timestamp_end: 2000,
            llm_tokens_used: 500,
            files_changed: Vec::new(),
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        }
    }

    mod constructor {
        use super::*;

        #[tokio::test]
        async fn creates_store_successfully() {
            let store = make_store().await;
            let _ = format!("{:?}", store);
        }
    }

    mod save_and_load {
        use super::*;

        #[tokio::test]
        async fn roundtrip_preserves_core_fields() {
            let store = make_store().await;
            let mut state = make_loop_state("Implement auth module");
            state.status = LoopStatus::Running;
            state.current_iteration = 3;
            state.total_tokens_used = 4200;
            state.branch_name = "irvin/loop/abc".to_string();
            state.original_branch = "main".to_string();

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.id, state.id);
            assert_eq!(loaded.goal, "Implement auth module");
            assert_eq!(loaded.status, LoopStatus::Running);
            assert_eq!(loaded.current_iteration, 3);
            assert_eq!(loaded.total_tokens_used, 4200);
            assert_eq!(loaded.branch_name, "irvin/loop/abc");
            assert_eq!(loaded.original_branch, "main");
            assert_eq!(loaded.created_at, state.created_at);
            assert_eq!(loaded.updated_at, state.updated_at);
        }

        #[tokio::test]
        async fn roundtrip_preserves_config() {
            let store = make_store().await;
            let mut config = LoopConfig::default();
            config.max_iterations = 25;
            config.evaluation_threshold = 90;
            config.enable_auto_correction = false;

            let mut state = make_loop_state("Custom config loop");
            state.config = config;
            state.max_iterations = 25;

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.config.max_iterations, 25);
            assert_eq!(loaded.config.evaluation_threshold, 90);
            assert!(!loaded.config.enable_auto_correction);
        }

        #[tokio::test]
        async fn roundtrip_preserves_history() {
            let store = make_store().await;
            let mut state = make_loop_state("History loop");
            state.history.push(make_iteration_record(1, 70));
            state.history.push(make_iteration_record(2, 85));
            state.current_iteration = 2;

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.history.len(), 2);
            assert_eq!(loaded.history[0].score, 70);
            assert_eq!(loaded.history[1].score, 85);
        }

        #[tokio::test]
        async fn roundtrip_preserves_iteration_outcomes() {
            let store = make_store().await;
            let mut state = make_loop_state("Outcomes loop");
            let mut record = make_iteration_record(1, 60);
            record.outcomes.push(TaskOutcome::success(
                "task-1".to_string(),
                "done".to_string(),
                100,
                vec![PathBuf::from("src/lib.rs")],
            ));
            record.outcomes.push(TaskOutcome::failure(
                "task-2".to_string(),
                "compilation error".to_string(),
                200,
            ));
            state.history.push(record);

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.history[0].outcomes.len(), 2);
            assert!(loaded.history[0].outcomes[0].success);
            assert!(!loaded.history[0].outcomes[1].success);
            assert_eq!(
                loaded.history[0].outcomes[1].error.as_deref(),
                Some("compilation error")
            );
        }

        #[tokio::test]
        async fn save_overwrites_existing_loop() {
            let store = make_store().await;
            let mut state = make_loop_state("First version");
            state.current_iteration = 1;

            store.save(&state).await.expect("first save");
            state.goal = "Updated goal".to_string();
            state.current_iteration = 5;
            store.save(&state).await.expect("second save");

            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.goal, "Updated goal");
            assert_eq!(loaded.current_iteration, 5);
        }

        #[tokio::test]
        async fn load_returns_none_for_missing_loop() {
            let store = make_store().await;
            let result = store.load("nonexistent-id").await.expect("load must succeed");
            assert!(result.is_none());
        }

        #[tokio::test]
        async fn metadata_is_not_persisted() {
            let store = make_store().await;
            let mut state = make_loop_state("Metadata loop");
            state
                .metadata
                .insert("verify_command".to_string(), "cargo test".to_string());

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert!(loaded.metadata.is_empty());
        }

        #[tokio::test]
        async fn agent_state_is_not_persisted() {
            let store = make_store().await;
            let mut state = make_loop_state("Agent loop");
            state.agent_id = Some("agent-1".to_string());

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert!(loaded.agent_state.is_none());
        }

        #[tokio::test]
        async fn iteration_counters_reset_on_load() {
            let store = make_store().await;
            let mut state = make_loop_state("Counter loop");
            state.successful_iterations = 5;
            state.failed_iterations = 2;

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.successful_iterations, 0);
            assert_eq!(loaded.failed_iterations, 0);
        }

        #[tokio::test]
        async fn workspace_path_survives_roundtrip() {
            let store = make_store().await;
            let mut state = make_loop_state("Path loop");
            state.workspace_path = PathBuf::from("/custom/workspace/path");

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.workspace_path, PathBuf::from("/custom/workspace/path"));
        }

        #[tokio::test]
        async fn llm_budget_derived_from_config_on_load() {
            let store = make_store().await;
            let mut config = LoopConfig::default();
            config.max_llm_tokens_per_loop = Some(500_000);

            let mut state = make_loop_state("Budget loop");
            state.config = config;

            store.save(&state).await.expect("save must succeed");
            let loaded = store
                .load(&state.id)
                .await
                .expect("load must succeed")
                .expect("loop must exist");

            assert_eq!(loaded.llm_budget_tokens, Some(500_000));
        }
    }

    mod delete {
        use super::*;

        #[tokio::test]
        async fn deletes_existing_loop() {
            let store = make_store().await;
            let state = make_loop_state("To be deleted");
            store.save(&state).await.expect("save must succeed");

            store.delete(&state.id).await.expect("delete must succeed");
            let loaded = store.load(&state.id).await.expect("load must succeed");
            assert!(loaded.is_none());
        }

        #[tokio::test]
        async fn deleting_nonexistent_loop_is_noop() {
            let store = make_store().await;
            let result = store.delete("nonexistent-id").await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn delete_does_not_affect_other_loops() {
            let store = make_store().await;
            let state_a = make_loop_state("Loop A");
            let state_b = make_loop_state("Loop B");

            store.save(&state_a).await.expect("save A");
            store.save(&state_b).await.expect("save B");

            store.delete(&state_a.id).await.expect("delete A");

            let loaded_b = store
                .load(&state_b.id)
                .await
                .expect("load must succeed")
                .expect("loop B must still exist");
            assert_eq!(loaded_b.goal, "Loop B");
        }
    }

    mod list_all {
        use super::*;

        #[tokio::test]
        async fn returns_empty_list_when_no_loops() {
            let store = make_store().await;
            let loops = store.list_all().await.expect("list must succeed");
            assert!(loops.is_empty());
        }

        #[tokio::test]
        async fn returns_all_saved_loops() {
            let store = make_store().await;
            let state_a = make_loop_state("Loop A");
            let state_b = make_loop_state("Loop B");
            let state_c = make_loop_state("Loop C");

            store.save(&state_a).await.expect("save A");
            store.save(&state_b).await.expect("save B");
            store.save(&state_c).await.expect("save C");

            let loops = store.list_all().await.expect("list must succeed");
            assert_eq!(loops.len(), 3);
        }

        #[tokio::test]
        async fn orders_by_most_recently_updated() {
            let store = make_store().await;

            let mut state_a = make_loop_state("Old loop");
            state_a.updated_at = 1000;
            store.save(&state_a).await.expect("save old");

            let mut state_b = make_loop_state("New loop");
            state_b.updated_at = 2000;
            store.save(&state_b).await.expect("save new");

            let loops = store.list_all().await.expect("list must succeed");
            assert_eq!(loops.len(), 2);
            assert_eq!(loops[0].goal, "New loop");
            assert_eq!(loops[1].goal, "Old loop");
        }

        #[tokio::test]
        async fn deleted_loops_do_not_appear_in_list() {
            let store = make_store().await;
            let state_a = make_loop_state("Keep me");
            let state_b = make_loop_state("Delete me");

            store.save(&state_a).await.expect("save A");
            store.save(&state_b).await.expect("save B");
            store.delete(&state_b.id).await.expect("delete B");

            let loops = store.list_all().await.expect("list must succeed");
            assert_eq!(loops.len(), 1);
            assert_eq!(loops[0].goal, "Keep me");
        }
    }

    mod find_active {
        use super::*;

        #[tokio::test]
        async fn returns_empty_when_no_active_loops() {
            let store = make_store().await;
            let mut state = make_loop_state("Completed loop");
            state.status = LoopStatus::Completed;
            store.save(&state).await.expect("save must succeed");

            let active = store.find_active().await.expect("find must succeed");
            assert!(active.is_empty());
        }

        #[tokio::test]
        async fn finds_running_loops() {
            let store = make_store().await;
            let mut state = make_loop_state("Running loop");
            state.status = LoopStatus::Running;
            store.save(&state).await.expect("save must succeed");

            let active = store.find_active().await.expect("find must succeed");
            assert_eq!(active.len(), 1);
            assert_eq!(active[0].goal, "Running loop");
        }

        #[tokio::test]
        async fn finds_paused_loops() {
            let store = make_store().await;
            let mut state = make_loop_state("Paused loop");
            state.status = LoopStatus::Paused;
            store.save(&state).await.expect("save must succeed");

            let active = store.find_active().await.expect("find must succeed");
            assert_eq!(active.len(), 1);
            assert_eq!(active[0].goal, "Paused loop");
        }

        #[tokio::test]
        async fn excludes_terminal_statuses() {
            let store = make_store().await;

            let mut completed = make_loop_state("Completed");
            completed.status = LoopStatus::Completed;
            store.save(&completed).await.expect("save completed");

            let mut failed = make_loop_state("Failed");
            failed.status = LoopStatus::Failed;
            store.save(&failed).await.expect("save failed");

            let mut cancelled = make_loop_state("Cancelled");
            cancelled.status = LoopStatus::Cancelled;
            store.save(&cancelled).await.expect("save cancelled");

            let mut running = make_loop_state("Running");
            running.status = LoopStatus::Running;
            store.save(&running).await.expect("save running");

            let active = store.find_active().await.expect("find must succeed");
            assert_eq!(active.len(), 1);
            assert_eq!(active[0].goal, "Running");
        }

        #[tokio::test]
        async fn returns_mixed_active_statuses() {
            let store = make_store().await;

            let mut running = make_loop_state("Running");
            running.status = LoopStatus::Running;
            running.updated_at = 2000;
            store.save(&running).await.expect("save running");

            let mut paused = make_loop_state("Paused");
            paused.status = LoopStatus::Paused;
            paused.updated_at = 1000;
            store.save(&paused).await.expect("save paused");

            let active = store.find_active().await.expect("find must succeed");
            assert_eq!(active.len(), 2);
            assert_eq!(active[0].goal, "Running");
            assert_eq!(active[1].goal, "Paused");
        }
    }

    mod build_loop_state_helper {
        use super::*;

        #[test]
        fn reconstructs_state_from_raw_columns() {
            let config = LoopConfig::default();
            let config_json = serde_json::to_string(&config).unwrap();
            let history_json = "[]".to_string();

            let state = build_loop_state(
                "test-id".to_string(),
                "test goal".to_string(),
                &LoopStatus::Running.to_string(),
                3,
                10,
                5000,
                &config_json,
                &history_json,
                Some("feature-branch".to_string()),
                Some("main".to_string()),
                "/workspace".to_string(),
                1000,
                2000,
            );

            assert_eq!(state.id, "test-id");
            assert_eq!(state.goal, "test goal");
            assert_eq!(state.status, LoopStatus::Running);
            assert_eq!(state.current_iteration, 3);
            assert_eq!(state.max_iterations, 10);
            assert_eq!(state.total_tokens_used, 5000);
            assert_eq!(state.branch_name, "feature-branch");
            assert_eq!(state.original_branch, "main");
            assert_eq!(state.created_at, 1000);
            assert_eq!(state.updated_at, 2000);
            assert!(state.history.is_empty());
            assert!(state.metadata.is_empty());
            assert!(state.agent_state.is_none());
        }

        #[test]
        fn falls_back_to_default_config_on_invalid_json() {
            let state = build_loop_state(
                "id".to_string(),
                "goal".to_string(),
                "Idle",
                0,
                10,
                0,
                "not-valid-json",
                "[]",
                None,
                None,
                "/tmp".to_string(),
                0,
                0,
            );

            assert_eq!(state.config.max_iterations, LoopConfig::default().max_iterations);
        }

        #[test]
        fn falls_back_to_empty_history_on_invalid_json() {
            let config_json = serde_json::to_string(&LoopConfig::default()).unwrap();
            let state = build_loop_state(
                "id".to_string(),
                "goal".to_string(),
                "Idle",
                0,
                10,
                0,
                &config_json,
                "not-valid-json",
                None,
                None,
                "/tmp".to_string(),
                0,
                0,
            );

            assert!(state.history.is_empty());
        }

        #[test]
        fn defaults_branch_names_when_null() {
            let config_json = serde_json::to_string(&LoopConfig::default()).unwrap();
            let state = build_loop_state(
                "id".to_string(),
                "goal".to_string(),
                "Idle",
                0,
                10,
                0,
                &config_json,
                "[]",
                None,
                None,
                "/tmp".to_string(),
                0,
                0,
            );

            assert_eq!(state.branch_name, "");
            assert_eq!(state.original_branch, "");
        }

        #[test]
        fn parses_status_with_emoji_prefix() {
            let config_json = serde_json::to_string(&LoopConfig::default()).unwrap();
            let state = build_loop_state(
                "id".to_string(),
                "goal".to_string(),
                "\u{1F535} Running",
                0,
                10,
                0,
                &config_json,
                "[]",
                None,
                None,
                "/tmp".to_string(),
                0,
                0,
            );

            assert_eq!(state.status, LoopStatus::Running);
        }

        #[test]
        fn unknown_status_falls_back_to_default() {
            let config_json = serde_json::to_string(&LoopConfig::default()).unwrap();
            let state = build_loop_state(
                "id".to_string(),
                "goal".to_string(),
                "unknown-status",
                0,
                10,
                0,
                &config_json,
                "[]",
                None,
                None,
                "/tmp".to_string(),
                0,
                0,
            );

            assert_eq!(state.status, LoopStatus::default());
        }
    }
}
