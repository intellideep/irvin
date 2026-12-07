//! Persistence layer for plan state using centralized SQLite backend.

use crate::types::Plan;
use anyhow::Result;
use dashmap::DashMap;
use irvin_storage::SqliteBackend;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

/// Persistent storage for execution plans using SQLite.
///
/// Besides the rows themselves, the store owns a per-plan
/// [`CancellationToken`] registry. The executor registers a token before
/// running and cancels it on abort, which lets an abort interrupt an
/// execution that is already in progress (the executor checks
/// `is_cancelled()` at every task boundary). Tokens are lazily created so
/// stores used purely for persistence pay nothing.
#[derive(Debug)]
pub struct PlanStore {
    backend: Arc<SqliteBackend>,
    cancellations: Arc<DashMap<String, CancellationToken>>,
}

impl Clone for PlanStore {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            cancellations: Arc::clone(&self.cancellations),
        }
    }
}

impl PlanStore {
    /// Creates a new `PlanStore` with the given SQLite backend.
    pub fn new(backend: Arc<SqliteBackend>) -> Result<Self> {
        info!("PlanStore initialized with centralized SQLite backend");
        Ok(Self {
            backend,
            cancellations: Arc::new(DashMap::new()),
        })
    }

    /// Return the cancellation token for `plan_id`, creating it on demand.
    ///
    /// The same token is shared by every caller for the lifetime of the
    /// entry, so an executor built from it observes later `cancel` calls.
    #[must_use]
    pub fn cancellation_token(&self, plan_id: &str) -> CancellationToken {
        self.cancellations
            .entry(plan_id.to_string())
            .or_insert_with(CancellationToken::new)
            .clone()
    }

    /// Signal cancellation for `plan_id`.
    ///
    /// Removes the registry entry and fires its token so any executor still
    /// holding a clone sees `is_cancelled() == true`. Cancelling a plan that
    /// was never registered is a no-op.
    pub fn cancel(&self, plan_id: &str) {
        if let Some((_, token)) = self.cancellations.remove(plan_id) {
            token.cancel();
        }
    }

    /// Whether a cancellation has been requested for `plan_id`.
    #[must_use]
    pub fn is_cancelled(&self, plan_id: &str) -> bool {
        self.cancellations
            .get(plan_id)
            .map(|token| token.is_cancelled())
            .unwrap_or(false)
    }

    /// Persists a plan to the database.
    pub async fn save(&self, plan: &Plan) -> Result<()> {
        let conn = self.backend.writer();
        let plan_id = plan.id.clone();
        let plan = plan.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let tasks_json = serde_json::to_string(&plan.tasks).unwrap_or_else(|e| {
                warn!(plan_id = %plan.id, error = %e, "Failed to serialize tasks");
                "{}".to_string()
            });
            let execution_order_json = serde_json::to_string(&plan.execution_order).unwrap_or_else(|e| {
                warn!(plan_id = %plan.id, error = %e, "Failed to serialize execution_order");
                "[]".to_string()
            });
            let metadata_json = serde_json::to_string(&plan.metadata).unwrap_or_else(|e| {
                warn!(plan_id = %plan.id, error = %e, "Failed to serialize metadata");
                "{}".to_string()
            });
            guard.execute(
                "INSERT OR REPLACE INTO plans(plan_id, goal, status, tasks_json, execution_order_json, \
                 current_index, git_branch, total_tasks, completed_tasks, failed_tasks, \
                 created_at, updated_at, estimated_seconds, metadata_json) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                rusqlite::params![
                    plan.id,
                    plan.goal,
                    plan.status.to_string(),
                    tasks_json,
                    execution_order_json,
                    plan.current_index as i64,
                    plan.git_branch,
                    plan.total_tasks as i64,
                    plan.completed_tasks as i64,
                    plan.failed_tasks as i64,
                    plan.created_at as i64,
                    plan.updated_at as i64,
                    plan.estimated_seconds as i64,
                    metadata_json,
                ],
            )
        })
        .await??;
        debug!(plan_id = %plan_id, "Plan persisted");
        Ok(())
    }

    /// Loads a plan from the database by its ID.
    pub async fn load(&self, plan_id: &str) -> Result<Option<Plan>> {
        let reader_pool = self.backend.reader_pool();
        let plan_id = plan_id.to_string();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let result = conn.query_row(
                    "SELECT goal, status, tasks_json, execution_order_json, \
                     current_index, git_branch, total_tasks, completed_tasks, failed_tasks, \
                     created_at, updated_at, estimated_seconds, metadata_json \
                     FROM plans WHERE plan_id = ?1",
                    [&plan_id],
                    |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, String>(2)?,
                            row.get::<_, String>(3)?,
                            row.get::<_, i64>(4)?,
                            row.get::<_, Option<String>>(5)?,
                            row.get::<_, i64>(6)?,
                            row.get::<_, i64>(7)?,
                            row.get::<_, i64>(8)?,
                            row.get::<_, i64>(9)?,
                            row.get::<_, i64>(10)?,
                            row.get::<_, i64>(11)?,
                            row.get::<_, Option<String>>(12)?,
                        ))
                    },
                );
                match result {
                    Ok((goal, status, tasks_json, execution_order_json, current_index,
                        git_branch, total_tasks, completed_tasks, failed_tasks,
                        created_at, updated_at, estimated_seconds, metadata_json)) => {
                        let tasks: std::collections::HashMap<String, crate::types::Task> =
                            match serde_json::from_str(&tasks_json) {
                                Ok(t) => t,
                                Err(e) => {
                                    warn!(plan_id = %plan_id, error = %e, "Failed to deserialize tasks, using empty");
                                    std::collections::HashMap::new()
                                }
                            };
                        let execution_order: Vec<String> =
                            match serde_json::from_str(&execution_order_json) {
                                Ok(o) => o,
                                Err(e) => {
                                    warn!(plan_id = %plan_id, error = %e, "Failed to deserialize execution_order, using empty");
                                    Vec::new()
                                }
                            };
                        let metadata: std::collections::HashMap<String, String> =
                            match serde_json::from_str(&metadata_json.unwrap_or_else(|| "{}".to_string())) {
                                Ok(m) => m,
                                Err(e) => {
                                    warn!(plan_id = %plan_id, error = %e, "Failed to deserialize metadata, using empty");
                                    std::collections::HashMap::new()
                                }
                            };
                        Ok(Some(Plan {
                            id: plan_id,
                            goal,
                            status: status.parse().unwrap_or_default(),
                            tasks,
                            execution_order,
                            current_index: current_index as usize,
                            git_branch,
                            total_tasks: total_tasks as usize,
                            completed_tasks: completed_tasks as usize,
                            failed_tasks: failed_tasks as usize,
                            created_at: created_at as u64,
                            updated_at: updated_at as u64,
                            estimated_seconds: estimated_seconds as u64,
                            metadata,
                        }))
                    }
                    Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                    Err(e) => Err(e.into()),
                }
            })
        })
        .await?
    }

    /// Deletes a plan from the database by its ID.
    pub async fn delete(&self, plan_id: &str) -> Result<()> {
        let conn = self.backend.writer();
        let plan_id = plan_id.to_string();
        let plan_id_for_log = plan_id.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute("DELETE FROM plans WHERE plan_id = ?1", [&plan_id])
        })
        .await??;
        info!(plan_id = %plan_id_for_log, "Plan deleted");
        Ok(())
    }

    /// Finds the active plan (executing or pending_approval).
    pub async fn find_active(&self) -> Result<Option<Plan>> {
        let reader_pool = self.backend.reader_pool();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT plan_id, goal, status, tasks_json, execution_order_json, \
                     current_index, git_branch, total_tasks, completed_tasks, failed_tasks, \
                     created_at, updated_at, estimated_seconds, metadata_json \
                     FROM plans WHERE status LIKE '%Executing%' OR status LIKE '%Pending Approval%' \
                     ORDER BY updated_at DESC LIMIT 1",
                )?;
                let result = stmt.query_row([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, i64>(5)?,
                        row.get::<_, Option<String>>(6)?,
                        row.get::<_, i64>(7)?,
                        row.get::<_, i64>(8)?,
                        row.get::<_, i64>(9)?,
                        row.get::<_, i64>(10)?,
                        row.get::<_, i64>(11)?,
                        row.get::<_, i64>(12)?,
                        row.get::<_, Option<String>>(13)?,
                    ))
                });
                match result {
                    Ok((id, goal, status, tasks_json, execution_order_json, current_index,
                        git_branch, total_tasks, completed_tasks, failed_tasks,
                        created_at, updated_at, estimated_seconds, metadata_json)) => {
                        let tasks: std::collections::HashMap<String, crate::types::Task> =
                            match serde_json::from_str(&tasks_json) {
                                Ok(t) => t,
                                Err(e) => {
                                    warn!(plan_id = %id, error = %e, "Failed to deserialize tasks in find_active, using empty");
                                    std::collections::HashMap::new()
                                }
                            };
                        let execution_order: Vec<String> =
                            match serde_json::from_str(&execution_order_json) {
                                Ok(o) => o,
                                Err(e) => {
                                    warn!(plan_id = %id, error = %e, "Failed to deserialize execution_order in find_active, using empty");
                                    Vec::new()
                                }
                            };
                        let metadata: std::collections::HashMap<String, String> =
                            match serde_json::from_str(&metadata_json.unwrap_or_else(|| "{}".to_string())) {
                                Ok(m) => m,
                                Err(e) => {
                                    warn!(plan_id = %id, error = %e, "Failed to deserialize metadata in find_active, using empty");
                                    std::collections::HashMap::new()
                                }
                            };
                        Ok(Some(Plan {
                            id,
                            goal,
                            status: status.parse().unwrap_or_default(),
                            tasks,
                            execution_order,
                            current_index: current_index as usize,
                            git_branch,
                            total_tasks: total_tasks as usize,
                            completed_tasks: completed_tasks as usize,
                            failed_tasks: failed_tasks as usize,
                            created_at: created_at as u64,
                            updated_at: updated_at as u64,
                            estimated_seconds: estimated_seconds as u64,
                            metadata,
                        }))
                    }
                    Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                    Err(e) => Err(e.into()),
                }
            })
        })
        .await?
    }

    /// Test-only: overwrite `updated_at` for deterministic ordering in `find_active`.
    #[cfg(test)]
    pub async fn test_set_updated_at(&self, plan_id: &str, ts: i64) {
        let conn = self.backend.writer();
        let plan_id = plan_id.to_string();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard
                .execute(
                    "UPDATE plans SET updated_at = ?2 WHERE plan_id = ?1",
                    rusqlite::params![plan_id, ts],
                )
                .unwrap();
        })
        .await
        .unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Plan, PlanStatus, Task, TaskKind, TaskStatus};
    use irvin_storage::SqliteBackend;
    use std::collections::HashMap;
    use tempfile::TempDir;

    fn create_test_backend() -> Arc<SqliteBackend> {
        let temp_dir = TempDir::new().unwrap();
        let backend = SqliteBackend::new(temp_dir.path(), "test").unwrap();
        Arc::new(backend)
    }

    fn create_test_plan(id: &str, goal: &str, status: PlanStatus) -> Plan {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        Plan {
            id: id.to_string(),
            goal: goal.to_string(),
            status,
            tasks: HashMap::new(),
            execution_order: Vec::new(),
            current_index: 0,
            git_branch: None,
            total_tasks: 0,
            completed_tasks: 0,
            failed_tasks: 0,
            created_at: now,
            updated_at: now,
            estimated_seconds: 0,
            metadata: HashMap::new(),
        }
    }

    #[test]
    fn test_plan_store_creation() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();
        assert!(store.cancellations.is_empty());
    }

    #[test]
    fn test_cancellation_token_lifecycle() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let plan_id = "test-plan-123";

        // No token exists yet
        assert!(!store.is_cancelled(plan_id));

        // Create and clone the token
        let token1 = store.cancellation_token(plan_id);
        assert!(!token1.is_cancelled());

        let token2 = store.cancellation_token(plan_id);
        assert!(!token2.is_cancelled());

        // While active, is_cancelled reflects the token state
        assert!(!store.is_cancelled(plan_id));

        // Cancel: removes the entry AND fires every held clone
        store.cancel(plan_id);

        // After cancel, the entry is gone from the registry
        assert!(!store.is_cancelled(plan_id));

        assert!(token1.is_cancelled());
        assert!(token2.is_cancelled());
    }

    #[test]
    fn test_cancel_nonexistent_plan() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        store.cancel("nonexistent-plan");

        assert!(!store.is_cancelled("nonexistent-plan"));
    }

    #[tokio::test]
    async fn test_save_and_load_plan() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("plan-1", "Test goal", PlanStatus::Executing);
        plan.git_branch = Some("feature/test".to_string());
        plan.total_tasks = 5;
        plan.completed_tasks = 2;
        plan.metadata.insert("key".to_string(), "value".to_string());

        store.save(&plan).await.unwrap();

        let loaded = store.load("plan-1").await.unwrap().unwrap();

        assert_eq!(loaded.id, "plan-1");
        assert_eq!(loaded.goal, "Test goal");
        assert_eq!(loaded.status, PlanStatus::Executing);
        assert_eq!(loaded.git_branch, Some("feature/test".to_string()));
        assert_eq!(loaded.total_tasks, 5);
        assert_eq!(loaded.completed_tasks, 2);
        assert_eq!(loaded.metadata.get("key"), Some(&"value".to_string()));
    }

    #[tokio::test]
    async fn test_load_nonexistent_plan() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let result = store.load("nonexistent").await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_delete_plan() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let plan = create_test_plan("plan-to-delete", "Delete me", PlanStatus::PendingApproval);
        store.save(&plan).await.unwrap();

        assert!(store.load("plan-to-delete").await.unwrap().is_some());

        store.delete("plan-to-delete").await.unwrap();

        assert!(store.load("plan-to-delete").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_find_active_executing() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let plan1 = create_test_plan("plan-1", "Completed", PlanStatus::Completed);
        let plan2 = create_test_plan("plan-2", "Executing", PlanStatus::Executing);
        let plan3 = create_test_plan("plan-3", "Failed", PlanStatus::Failed);

        store.save(&plan1).await.unwrap();
        store.save(&plan2).await.unwrap();
        store.save(&plan3).await.unwrap();

        let active = store.find_active().await.unwrap().unwrap();
        assert_eq!(active.id, "plan-2");
        assert_eq!(active.status, PlanStatus::Executing);
    }

    #[tokio::test]
    async fn test_find_active_pending_approval() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let plan1 = create_test_plan("plan-1", "Completed", PlanStatus::Completed);
        let plan2 = create_test_plan("plan-2", "Pending", PlanStatus::PendingApproval);

        store.save(&plan1).await.unwrap();
        store.save(&plan2).await.unwrap();

        let active = store.find_active().await.unwrap().unwrap();
        assert_eq!(active.id, "plan-2");
        assert_eq!(active.status, PlanStatus::PendingApproval);
    }

    #[tokio::test]
    async fn test_find_active_none() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let plan1 = create_test_plan("plan-1", "Completed", PlanStatus::Completed);
        let plan2 = create_test_plan("plan-2", "Failed", PlanStatus::Failed);

        store.save(&plan1).await.unwrap();
        store.save(&plan2).await.unwrap();

        let active = store.find_active().await.unwrap();
        assert!(active.is_none());
    }

    #[tokio::test]
    async fn test_save_with_tasks() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("plan-with-tasks", "Has tasks", PlanStatus::Executing);

        let task = Task {
            id: "task-1".to_string(),
            description: "Test task".to_string(),
            kind: TaskKind::ShellCommand {
                command: "echo test".to_string(),
                cwd: std::path::PathBuf::from("/tmp"),
                timeout_seconds: Some(60),
            },
            dependencies: vec![],
            status: TaskStatus::Pending,
            result: None,
            attempts: 0,
            max_attempts: 3,
            started_at: None,
            completed_at: None,
        };

        plan.tasks.insert("task-1".to_string(), task);
        plan.execution_order.push("task-1".to_string());
        plan.total_tasks = 1;

        store.save(&plan).await.unwrap();

        let loaded = store.load("plan-with-tasks").await.unwrap().unwrap();
        assert_eq!(loaded.tasks.len(), 1);
        assert_eq!(loaded.execution_order.len(), 1);
        assert_eq!(loaded.execution_order[0], "task-1");

        let loaded_task = loaded.tasks.get("task-1").unwrap();
        assert_eq!(loaded_task.description, "Test task");
        assert_eq!(loaded_task.status, TaskStatus::Pending);
    }

    #[tokio::test]
    async fn test_update_plan() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("plan-update", "Update test", PlanStatus::PendingApproval);
        store.save(&plan).await.unwrap();

        plan.status = PlanStatus::Executing;
        plan.completed_tasks = 3;
        store.save(&plan).await.unwrap();

        let loaded = store.load("plan-update").await.unwrap().unwrap();
        assert_eq!(loaded.status, PlanStatus::Executing);
        assert_eq!(loaded.completed_tasks, 3);
    }

    #[tokio::test]
    async fn test_concurrent_saves() {
        let backend = create_test_backend();
        let store = Arc::new(PlanStore::new(backend).unwrap());

        let mut handles = vec![];
        for i in 0..10 {
            let store = Arc::clone(&store);
            let handle = tokio::spawn(async move {
                let plan = create_test_plan(
                    &format!("plan-{}", i),
                    &format!("Goal {}", i),
                    PlanStatus::Executing,
                );
                store.save(&plan).await.unwrap();
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.await.unwrap();
        }

        for i in 0..10 {
            let plan_id = format!("plan-{}", i);
            let loaded = store.load(&plan_id).await.unwrap();
            assert!(loaded.is_some());
            assert_eq!(loaded.unwrap().goal, format!("Goal {}", i));
        }
    }

    #[tokio::test]
    async fn test_plan_with_metadata() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("plan-meta", "Metadata test", PlanStatus::Executing);
        plan.metadata.insert("verify_command".to_string(), "cargo test".to_string());
        plan.metadata.insert("timeout".to_string(), "300".to_string());

        store.save(&plan).await.unwrap();

        let loaded = store.load("plan-meta").await.unwrap().unwrap();
        assert_eq!(loaded.metadata.len(), 2);
        assert_eq!(loaded.metadata.get("verify_command"), Some(&"cargo test".to_string()));
        assert_eq!(loaded.metadata.get("timeout"), Some(&"300".to_string()));
    }

    #[tokio::test]
    async fn load_handles_corrupt_tasks_json() {
        let backend = create_test_backend();
        inject_raw_plan(
            &backend,
            "plan-bad-tasks",
            "goal",
            "Executing",
            "NOT VALID JSON {{{",
            "[]",
            "{}",
        )
        .await;

        let store = PlanStore::new(backend).unwrap();
        let loaded = store.load("plan-bad-tasks").await.unwrap().unwrap();
        assert!(
            loaded.tasks.is_empty(),
            "corrupt tasks_json must fall back to empty HashMap"
        );
    }

    #[tokio::test]
    async fn load_handles_corrupt_execution_order_json() {
        let backend = create_test_backend();
        inject_raw_plan(
            &backend,
            "plan-bad-order",
            "goal",
            "Executing",
            "{}",
            "not-an-array",
            "{}",
        )
        .await;

        let store = PlanStore::new(backend).unwrap();
        let loaded = store.load("plan-bad-order").await.unwrap().unwrap();
        assert!(
            loaded.execution_order.is_empty(),
            "corrupt execution_order_json must fall back to empty Vec"
        );
    }

    #[tokio::test]
    async fn load_handles_corrupt_metadata_json() {
        let backend = create_test_backend();
        inject_raw_plan(
            &backend,
            "plan-bad-meta",
            "goal",
            "Executing",
            "{}",
            "[]",
            "{invalid",
        )
        .await;

        let store = PlanStore::new(backend).unwrap();
        let loaded = store.load("plan-bad-meta").await.unwrap().unwrap();
        assert!(
            loaded.metadata.is_empty(),
            "corrupt metadata_json must fall back to empty HashMap"
        );
    }

    #[tokio::test]
    async fn load_handles_invalid_status_string() {
        let backend = create_test_backend();
        inject_raw_plan(&backend, "plan-bad-status", "g", "NotARealStatus", "{}", "[]", "{}").await;

        let store = PlanStore::new(backend).unwrap();
        let loaded = store.load("plan-bad-status").await.unwrap().unwrap();
        assert_eq!(
            loaded.status,
            PlanStatus::default(),
            "unknown status must fall back to PlanStatus::default()"
        );
    }

    #[test]
    fn cancellation_token_is_idempotent() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();
        let plan_id = "idempotent-plan";

        let token_a = store.cancellation_token(plan_id);
        let token_b = store.cancellation_token(plan_id);

        token_a.cancel();
        assert!(
            token_b.is_cancelled(),
            "second call to cancellation_token must return the same underlying token"
        );
        assert!(store.is_cancelled(plan_id));
    }

    #[tokio::test]
    async fn save_and_load_do_not_touch_cancellation_registry() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let token = store.cancellation_token("plan-x");
        assert!(!token.is_cancelled());

        let plan = create_test_plan("plan-x", "goal", PlanStatus::Executing);
        store.save(&plan).await.unwrap();
        let _ = store.load("plan-x").await.unwrap();

        assert!(
            !token.is_cancelled(),
            "save/load must not interfere with the in-memory cancellation registry"
        );
        assert!(store.is_cancelled("plan-x") == false);
    }

    #[tokio::test]
    async fn find_active_returns_most_recent_when_multiple_executing() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let older = create_test_plan("plan-older", "old goal", PlanStatus::Executing);
        store.save(&older).await.unwrap();
        store.test_set_updated_at("plan-older", 1_000).await;

        let newer = create_test_plan("plan-newer", "new goal", PlanStatus::Executing);
        store.save(&newer).await.unwrap();
        store.test_set_updated_at("plan-newer", 9_999).await;

        let active = store.find_active().await.unwrap().unwrap();
        assert_eq!(active.id, "plan-newer");
    }

    #[tokio::test]
    async fn find_active_ignores_completed_failed_and_cancelled() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        for (id, status) in [
            ("p1", PlanStatus::Completed),
            ("p2", PlanStatus::Failed),
            ("p3", PlanStatus::Cancelled),
            ("p4", PlanStatus::Generating),
            ("p5", PlanStatus::Paused),
        ] {
            let plan = create_test_plan(id, "x", status);
            store.save(&plan).await.unwrap();
        }

        let active = store.find_active().await.unwrap();
        assert!(
            active.is_none(),
            "terminal/non-runnable statuses must not be returned by find_active"
        );
    }

    #[tokio::test]
    async fn save_overwrites_existing_plan_completely() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("overwrite-me", "first goal", PlanStatus::Executing);
        plan.git_branch = Some("feature/first".to_string());
        plan.total_tasks = 5;
        plan.metadata.insert("k".to_string(), "v".to_string());
        store.save(&plan).await.unwrap();

        let mut plan2 = create_test_plan("overwrite-me", "second goal", PlanStatus::Completed);
        plan2.git_branch = None;
        plan2.total_tasks = 99;
        plan2.metadata.clear();
        plan2.metadata.insert("new".to_string(), "value".to_string());
        store.save(&plan2).await.unwrap();

        let loaded = store.load("overwrite-me").await.unwrap().unwrap();
        assert_eq!(loaded.goal, "second goal");
        assert_eq!(loaded.status, PlanStatus::Completed);
        assert!(loaded.git_branch.is_none(), "git_branch must be cleared");
        assert_eq!(loaded.total_tasks, 99);
        assert_eq!(loaded.metadata.len(), 1);
        assert_eq!(loaded.metadata.get("new"), Some(&"value".to_string()));
        assert!(
            loaded.metadata.get("k").is_none(),
            "previous metadata key must be gone"
        );
    }

    #[tokio::test]
    async fn delete_nonexistent_plan_is_noop() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();
        store.delete("never-existed").await.unwrap();
    }

    #[tokio::test]
    async fn roundtrip_all_task_kinds() {
        use crate::types::TaskKind;
        use std::path::PathBuf;

        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("all-kinds", "roundtrip", PlanStatus::Executing);
        let kinds: Vec<TaskKind> = vec![
            TaskKind::GitBranch { name: "feature/x".into() },
            TaskKind::FileMove {
                source: PathBuf::from("a.rs"),
                target: PathBuf::from("b.rs"),
            },
            TaskKind::FileDelete { path: PathBuf::from("old.rs") },
            TaskKind::EditFile {
                file_path: PathBuf::from("src/lib.rs"),
                description: "add fn".into(),
            },
            TaskKind::CreateFile {
                file_path: PathBuf::from("new.rs"),
                content: "fn main(){}".into(),
                is_creation: true,
            },
            TaskKind::Refactor { args: "rename".into(), auto_apply: true },
            TaskKind::UpdateImports {
                moved_file: PathBuf::from("x.rs"),
                target_file: PathBuf::from("y.rs"),
            },
            TaskKind::Verify { timeout_seconds: Some(120) },
            TaskKind::Fix { max_attempts: 3 },
            TaskKind::GitCommit { message: "feat: x".into() },
            TaskKind::ShellCommand {
                command: "echo hi".into(),
                cwd: PathBuf::from("/tmp"),
                timeout_seconds: Some(30),
            },
            TaskKind::SubPlan { plan_id: "child-123".into() },
        ];

        for (i, kind) in kinds.into_iter().enumerate() {
            let task = Task {
                id: format!("t{}", i),
                description: format!("task {}", i),
                kind,
                dependencies: vec![],
                status: TaskStatus::Pending,
                result: None,
                attempts: 0,
                max_attempts: 3,
                started_at: None,
                completed_at: None,
            };
            plan.tasks.insert(task.id.clone(), task);
            plan.execution_order.push(format!("t{}", i));
        }
        plan.total_tasks = plan.tasks.len();
        store.save(&plan).await.unwrap();

        let loaded = store.load("all-kinds").await.unwrap().unwrap();
        assert_eq!(loaded.tasks.len(), 12, "all 12 TaskKind variants must survive the roundtrip");
        assert_eq!(loaded.execution_order.len(), 12);

        assert!(matches!(
            loaded.tasks.get("t0").unwrap().kind,
            TaskKind::GitBranch { ref name } if name == "feature/x"
        ));
        assert!(matches!(
            loaded.tasks.get("t8").unwrap().kind,
            TaskKind::Fix { max_attempts: 3 }
        ));
        assert!(matches!(
            loaded.tasks.get("t11").unwrap().kind,
            TaskKind::SubPlan { ref plan_id } if plan_id == "child-123"
        ));
    }

    #[tokio::test]
    async fn plan_with_special_characters_roundtrips() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan(
            "unicode-plan",
            "Añadir función 🚀 con acentos: áéíóú ñ y emojis 🎉",
            PlanStatus::Executing,
        );
        plan.metadata.insert(
            "quote".to_string(),
            "He said \"hello\" and then 'bye'".to_string(),
        );
        plan.metadata.insert("newline".to_string(), "line1\nline2\nline3".to_string());
        plan.metadata.insert("tab".to_string(), "col1\tcol2\tcol3".to_string());
        plan.metadata.insert(
            "chinese".to_string(),
            "添加新功能 — 测试 Unicode 的完整往返".to_string(),
        );
        store.save(&plan).await.unwrap();

        let loaded = store.load("unicode-plan").await.unwrap().unwrap();
        assert_eq!(loaded.goal, plan.goal);
        assert_eq!(loaded.metadata.get("quote"), plan.metadata.get("quote"));
        assert_eq!(loaded.metadata.get("newline"), plan.metadata.get("newline"));
        assert_eq!(loaded.metadata.get("tab"), plan.metadata.get("tab"));
        assert_eq!(loaded.metadata.get("chinese"), plan.metadata.get("chinese"));
    }

    #[tokio::test]
    async fn save_large_plan_with_many_tasks() {
        let backend = create_test_backend();
        let store = PlanStore::new(backend).unwrap();

        let mut plan = create_test_plan("big-plan", "lots of tasks", PlanStatus::Executing);
        for i in 0..500 {
            let id = format!("task-{}", i);
            let task = Task {
                id: id.clone(),
                description: format!("Task number {} with a moderately long description", i),
                kind: TaskKind::ShellCommand {
                    command: format!("echo {}", i),
                    cwd: std::path::PathBuf::from("/tmp"),
                    timeout_seconds: Some(60),
                },
                dependencies: if i > 0 {
                    vec![format!("task-{}", i - 1)]
                } else {
                    vec![]
                },
                status: TaskStatus::Pending,
                result: None,
                attempts: 0,
                max_attempts: 3,
                started_at: None,
                completed_at: None,
            };
            plan.tasks.insert(id.clone(), task);
            plan.execution_order.push(id);
        }
        plan.total_tasks = 500;
        store.save(&plan).await.unwrap();

        let loaded = store.load("big-plan").await.unwrap().unwrap();
        assert_eq!(loaded.tasks.len(), 500);
        assert_eq!(loaded.execution_order.len(), 500);
        assert_eq!(loaded.total_tasks, 500);
        assert_eq!(
            loaded.tasks.get("task-250").unwrap().dependencies,
            vec!["task-249".to_string()]
        );
    }

    async fn inject_raw_plan(
        backend: &Arc<SqliteBackend>,
        plan_id: &str,
        goal: &str,
        status: &str,
        tasks_json: &str,
        execution_order_json: &str,
        metadata_json: &str,
    ) {
        let conn = backend.writer();
        let plan_id = plan_id.to_string();
        let goal = goal.to_string();
        let status = status.to_string();
        let tasks_json = tasks_json.to_string();
        let exec_json = execution_order_json.to_string();
        let meta_json = metadata_json.to_string();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard
                .execute(
                    "INSERT INTO plans(plan_id, goal, status, tasks_json, execution_order_json, \
                     current_index, git_branch, total_tasks, completed_tasks, failed_tasks, \
                     created_at, updated_at, estimated_seconds, metadata_json) \
                     VALUES (?1, ?2, ?3, ?4, ?5, 0, NULL, 0, 0, 0, 0, 0, 0, ?6)",
                    rusqlite::params![plan_id, goal, status, tasks_json, exec_json, meta_json],
                )
                .unwrap();
        })
        .await
        .unwrap();
    }

    #[test]
    fn test_plan_store_clone_shares_cancellation_registry() {
        let backend = create_test_backend();
        let store1 = PlanStore::new(backend).unwrap();
        let store2 = store1.clone();

        let token1 = store1.cancellation_token("shared-plan");
        let token2 = store2.cancellation_token("shared-plan");

        store1.cancel("shared-plan");
        assert!(token1.is_cancelled());
        assert!(token2.is_cancelled(), "Cloned store must share the cancellation registry");
    }

    #[tokio::test]
    async fn find_active_handles_corrupt_json() {
        let backend = create_test_backend();

        inject_raw_plan(
            &backend,
            "corrupt-active",
            "goal",
            "Executing",
            "NOT VALID JSON {{{",
            "not-an-array",
            "{invalid",
        )
        .await;

        let store = PlanStore::new(backend).unwrap();
        let loaded = store.find_active().await.unwrap().unwrap();

        assert_eq!(loaded.id, "corrupt-active");
        assert_eq!(loaded.status, PlanStatus::Executing);
        assert!(
            loaded.tasks.is_empty(),
            "corrupt tasks_json must fall back to empty HashMap in find_active"
        );
        assert!(
            loaded.execution_order.is_empty(),
            "corrupt execution_order_json must fall back to empty Vec in find_active"
        );
        assert!(
            loaded.metadata.is_empty(),
            "corrupt metadata_json must fall back to empty HashMap in find_active"
        );
    }
}
