//! Persistent storage for swarm state and inter-agent conflicts.
//!
//! [`SwarmStore`] writes swarm lifecycle records and conflict records to the
//! centralized SQLite backend shared by every subsystem. Read operations use
//! the backend's WAL-mode reader pool so they never contend with writers,
//! while write operations go through the single writer connection wrapped in
//! `spawn_blocking` to keep the async runtime responsive.
//!
//! The same store type handles both swarm records and conflict records because
//! they share the same database and the same lifecycle: a conflict is always
//! scoped to a swarm, and resolving a conflict is part of the swarm's merge
//! phase. The [`ConflictStore`] type alias exists only for callers that want
//! to be explicit about which aspect of the store they are using.

use anyhow::{Context, Result};
use irvin_storage::SqliteBackend;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tracing::info;

/// Record representing a swarm's state for persistence.
///
/// Stored in the `swarms` SQLite table. The `report_json` field carries
/// the serialized `SwarmReport` produced at the end of the run so that
/// historical swarms can be inspected without re-running them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmRecord {
    /// Unique identifier for the swarm run.
    pub swarm_id: String,
    /// The user-supplied goal the swarm is working toward.
    pub goal: String,
    /// Current lifecycle status (`running`, `completed`, `failed`, `cancelled`).
    pub status: String,
    /// Maximum number of concurrent agents configured for this swarm.
    pub max_agents: usize,
    /// Unix timestamp (seconds) when the swarm was created.
    pub created_at: u64,
    /// Unix timestamp (seconds) when the swarm reached a terminal state.
    pub completed_at: Option<u64>,
    /// Serialized `SwarmReport` JSON, populated on completion or failure.
    pub report_json: Option<String>,
}

impl SwarmRecord {
    /// Build a new record in the `running` state with the current timestamp.
    pub fn new(swarm_id: String, goal: String, max_agents: usize) -> Self {
        Self {
            swarm_id,
            goal,
            status: "running".to_string(),
            max_agents,
            created_at: now_unix_secs(),
            completed_at: None,
            report_json: None,
        }
    }

    /// Whether the swarm is still active (running or paused).
    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(self.status.as_str(), "running" | "paused")
    }

    /// Whether the swarm reached a terminal state.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status.as_str(),
            "completed" | "failed" | "cancelled"
        )
    }
}

/// Record of a conflict between agents for persistence.
///
/// Stored in the `swarm_conflicts` SQLite table. Each record tracks a
/// single semantic conflict detected during the merge phase, along with
/// its resolution status and the files involved.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConflictRecord {
    /// Unique identifier for this conflict instance (UUID v4).
    pub id: String,
    /// Swarm session that produced this conflict.
    pub swarm_id: String,
    /// Agent that triggered the conflict.
    pub agent_id: String,
    /// Kind of semantic conflict detected.
    pub conflict_kind: crate::types::ConflictKind,
    /// Name of the symbol involved in the conflict.
    pub symbol_name: String,
    /// File paths affected by the conflict.
    pub file_paths: Vec<String>,
    /// Resolution applied to the conflict, or `Unresolved` if still pending.
    pub resolution: crate::types::ConflictResolution,
    /// Unix timestamp (seconds) when the conflict was detected.
    pub detected_at: i64,
    /// Unix timestamp (seconds) when the conflict was resolved, if applicable.
    pub resolved_at: Option<i64>,
}

impl ConflictRecord {
    /// Build a new unresolved conflict record with the current timestamp.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        swarm_id: String,
        agent_id: String,
        conflict_kind: crate::types::ConflictKind,
        symbol_name: String,
        file_paths: Vec<String>,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            swarm_id,
            agent_id,
            conflict_kind,
            symbol_name,
            file_paths,
            resolution: crate::types::ConflictResolution::Unresolved,
            detected_at: chrono::Utc::now().timestamp(),
            resolved_at: None,
        }
    }

    /// Whether the conflict has been resolved by any mechanism.
    #[must_use]
    pub fn is_resolved(&self) -> bool {
        !matches!(
            self.resolution,
            crate::types::ConflictResolution::Unresolved
        )
    }
}

/// Conflict persistence shares the same SQLite backend as swarm state.
///
/// The alias exists for callers that want to be explicit about which aspect
/// of the store they are injecting. Both swarm records and conflict records
/// live in the same database and share the same connection pool.
pub type ConflictStore = SwarmStore;

/// Persistent store for swarm state and conflicts using the centralized
/// SQLite backend.
///
/// The store is cheap to clone (it holds an `Arc<SqliteBackend>`) and safe
/// to share across tasks. Write operations serialize through the backend's
/// single writer connection; read operations fan out through the WAL-mode
/// reader pool for concurrent access.
#[derive(Debug)]
pub struct SwarmStore {
    backend: Arc<SqliteBackend>,
}

impl SwarmStore {
    /// Create a new swarm store using the centralized SQLite backend.
    pub fn new(backend: Arc<SqliteBackend>) -> Result<Self> {
        info!("SwarmStore initialized with centralized SQLite backend");
        Ok(Self { backend })
    }

    /// Persist a swarm record to the database.
    ///
    /// Uses `INSERT OR REPLACE` so calling this method twice with the same
    /// `swarm_id` updates the existing row rather than failing.
    pub async fn save_swarm(&self, record: &SwarmRecord) -> Result<()> {
        let conn = self.backend.writer();
        let record = record.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "INSERT OR REPLACE INTO swarms
                 (swarm_id, goal, status, max_agents, created_at, completed_at, report_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                rusqlite::params![
                    record.swarm_id,
                    record.goal,
                    record.status,
                    record.max_agents as i64,
                    record.created_at as i64,
                    record.completed_at.map(|t| t as i64),
                    record.report_json,
                ],
            )
        })
        .await
        .context("save_swarm task panicked")?
        .context("save_swarm SQL failed")?;
        Ok(())
    }

    /// Update the status and completion info of an existing swarm.
    ///
    /// Sets `completed_at` to the current timestamp regardless of the status
    /// value, so callers should only invoke this method when the swarm has
    /// actually reached a terminal state or been cancelled.
    pub async fn update_swarm_status(
        &self,
        swarm_id: &str,
        status: &str,
        report_json: Option<String>,
    ) -> Result<()> {
        let conn = self.backend.writer();
        let swarm_id = swarm_id.to_string();
        let status = status.to_string();
        let now = now_unix_secs() as i64;
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "UPDATE swarms SET status = ?2, completed_at = ?3, report_json = ?4 WHERE swarm_id = ?1",
                rusqlite::params![swarm_id, status, now, report_json],
            )
        })
        .await
        .context("update_swarm_status task panicked")?
        .context("update_swarm_status SQL failed")?;
        Ok(())
    }

    /// Persist a conflict record to the database.
    pub async fn save_conflict(&self, record: &ConflictRecord) -> Result<()> {
        let conn = self.backend.writer();
        let record = record.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let file_paths_json = serde_json::to_string(&record.file_paths)
                .unwrap_or_else(|_| "[]".to_string());
            let conflict_kind_str = record.conflict_kind.to_string();
            let resolution_str = record.resolution.to_string();
            guard.execute(
                "INSERT OR REPLACE INTO swarm_conflicts
                 (id, swarm_id, agent_id, conflict_kind, symbol_name,
                  file_paths, resolution, detected_at, resolved_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                rusqlite::params![
                    record.id,
                    record.swarm_id,
                    record.agent_id,
                    conflict_kind_str,
                    record.symbol_name,
                    file_paths_json,
                    resolution_str,
                    record.detected_at,
                    record.resolved_at,
                ],
            )
        })
        .await
        .context("save_conflict task panicked")?
        .context("save_conflict SQL failed")?;
        Ok(())
    }

    /// Load all active (running or paused) swarms ordered by creation time.
    pub async fn load_active_swarms(&self) -> Result<Vec<SwarmRecord>> {
        let reader_pool = self.backend.reader_pool();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT swarm_id, goal, status, max_agents, created_at, completed_at, report_json
                     FROM swarms WHERE status IN ('running', 'paused')
                     ORDER BY created_at DESC",
                )?;
                let rows = stmt.query_map([], row_to_swarm_record)?;
                rows.collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(Into::into)
            })
        })
        .await
        .context("load_active_swarms task panicked")?
    }

    /// Load a single swarm by ID, returning `None` if it does not exist.
    pub async fn load_swarm(&self, swarm_id: &str) -> Result<Option<SwarmRecord>> {
        let reader_pool = self.backend.reader_pool();
        let swarm_id = swarm_id.to_string();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let result = conn.query_row(
                    "SELECT swarm_id, goal, status, max_agents, created_at, completed_at, report_json
                     FROM swarms WHERE swarm_id = ?1",
                    [&swarm_id],
                    row_to_swarm_record,
                );
                match result {
                    Ok(record) => Ok(Some(record)),
                    Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                    Err(e) => Err(e.into()),
                }
            })
        })
        .await
        .context("load_swarm task panicked")?
    }

    /// Delete a swarm record by ID.
    ///
    /// This does not cascade to conflict records: conflicts are retained for
    /// audit purposes even after the parent swarm is deleted.
    pub async fn delete_swarm(&self, swarm_id: &str) -> Result<()> {
        let conn = self.backend.writer();
        let swarm_id = swarm_id.to_string();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute("DELETE FROM swarms WHERE swarm_id = ?1", [&swarm_id])
        })
        .await
        .context("delete_swarm task panicked")?
        .context("delete_swarm SQL failed")?;
        Ok(())
    }

    /// Load all unresolved conflicts for a given swarm.
    ///
    /// A conflict is considered unresolved when its resolution equals the
    /// `unresolved` state; every other recorded resolution (`auto_resolved`,
    /// `merged`, `kept_first(...)`, ...) counts as resolved. Results are
    /// ordered by detection time so the orchestrator can present them
    /// chronologically.
    pub async fn get_unresolved_conflicts(&self, swarm_id: &str) -> Result<Vec<ConflictRecord>> {
        let reader_pool = self.backend.reader_pool();
        let swarm_id = swarm_id.to_string();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT id, swarm_id, agent_id, conflict_kind, symbol_name,
                            file_paths, resolution, detected_at, resolved_at
                     FROM swarm_conflicts
                     WHERE swarm_id = ?1 AND resolution = 'unresolved'
                     ORDER BY detected_at ASC",
                )?;
                let rows = stmt.query_map([&swarm_id], row_to_conflict_record)?;
                rows.collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(Into::into)
            })
        })
        .await
        .context("get_unresolved_conflicts task panicked")?
    }

    /// Load all conflict records for a given symbol name across every swarm.
    ///
    /// Used by the semantic merger to detect recurring conflicts on the same
    /// symbol and apply historical resolutions automatically.
    pub async fn get_conflicts_by_symbol(&self, symbol_name: &str) -> Result<Vec<ConflictRecord>> {
        let reader_pool = self.backend.reader_pool();
        let symbol_name = symbol_name.to_string();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT id, swarm_id, agent_id, conflict_kind, symbol_name,
                            file_paths, resolution, detected_at, resolved_at
                     FROM swarm_conflicts
                     WHERE symbol_name = ?1
                     ORDER BY detected_at ASC",
                )?;
                let rows = stmt.query_map([&symbol_name], row_to_conflict_record)?;
                rows.collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(Into::into)
            })
        })
        .await
        .context("get_conflicts_by_symbol task panicked")?
    }

    /// Update the resolution of an existing conflict record.
    ///
    /// Sets `resolved_at` to the current timestamp. The `resolution` string
    /// is stored as-is; callers should use one of the `ConflictResolution`
    /// display values for consistency.
    pub async fn resolve_conflict(&self, id: &str, resolution: &str) -> Result<()> {
        let conn = self.backend.writer();
        let id = id.to_string();
        let resolution = resolution.to_string();
        let now = now_unix_secs() as i64;
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "UPDATE swarm_conflicts SET resolution = ?2, resolved_at = ?3 WHERE id = ?1",
                rusqlite::params![id, resolution, now],
            )
        })
        .await
        .context("resolve_conflict task panicked")?
        .context("resolve_conflict SQL failed")?;
        Ok(())
    }

    /// Total number of persisted conflict records across all swarms.
    pub async fn conflict_count(&self) -> Result<usize> {
        let reader_pool = self.backend.reader_pool();
        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let count: i64 =
                    conn.query_row("SELECT COUNT(*) FROM swarm_conflicts", [], |row| row.get(0))?;
                Ok(count as usize)
            })
        })
        .await
        .context("conflict_count task panicked")?
    }
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn row_to_swarm_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<SwarmRecord> {
    Ok(SwarmRecord {
        swarm_id: row.get(0)?,
        goal: row.get(1)?,
        status: row.get(2)?,
        max_agents: row.get::<_, i64>(3)? as usize,
        created_at: row.get::<_, i64>(4)? as u64,
        completed_at: row.get::<_, Option<i64>>(5)?.map(|t| t as u64),
        report_json: row.get(6)?,
    })
}

fn row_to_conflict_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<ConflictRecord> {
    let kind_str: String = row.get(3)?;
    let paths_json: String = row.get(5)?;
    let res_str: String = row.get(6)?;
    let file_paths: Vec<String> = serde_json::from_str(&paths_json).unwrap_or_default();
    let conflict_kind = kind_str
        .parse()
        .unwrap_or(crate::types::ConflictKind::OrphanedSymbol);
    let resolution = res_str
        .parse()
        .unwrap_or(crate::types::ConflictResolution::Unresolved);
    Ok(ConflictRecord {
        id: row.get(0)?,
        swarm_id: row.get(1)?,
        agent_id: row.get(2)?,
        conflict_kind,
        symbol_name: row.get(4)?,
        file_paths,
        resolution,
        detected_at: row.get(7)?,
        resolved_at: row.get(8)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ConflictKind, ConflictResolution};

    fn test_backend() -> Arc<SqliteBackend> {
        Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        )
    }

    fn test_store() -> SwarmStore {
        SwarmStore::new(test_backend()).expect("SwarmStore must build")
    }

    fn make_swarm(id: &str, goal: &str, max_agents: usize) -> SwarmRecord {
        SwarmRecord {
            swarm_id: id.to_string(),
            goal: goal.to_string(),
            status: "running".to_string(),
            max_agents,
            created_at: now_unix_secs(),
            completed_at: None,
            report_json: None,
        }
    }

    fn make_conflict(swarm_id: &str, agent_id: &str, symbol: &str) -> ConflictRecord {
        ConflictRecord::new(
            swarm_id.to_string(),
            agent_id.to_string(),
            ConflictKind::OrphanedSymbol,
            symbol.to_string(),
            vec!["src/main.rs".to_string()],
        )
    }

    #[tokio::test]
    async fn save_and_load_swarm_round_trip() {
        let store = test_store();
        let record = make_swarm("swarm-1", "Refactor auth module", 4);
        store.save_swarm(&record).await.expect("save must succeed");

        let loaded = store
            .load_swarm("swarm-1")
            .await
            .expect("load must succeed")
            .expect("record must exist");

        assert_eq!(loaded.swarm_id, "swarm-1");
        assert_eq!(loaded.goal, "Refactor auth module");
        assert_eq!(loaded.status, "running");
        assert_eq!(loaded.max_agents, 4);
        assert!(loaded.completed_at.is_none());
        assert!(loaded.report_json.is_none());
    }

    #[tokio::test]
    async fn load_swarm_returns_none_for_missing_id() {
        let store = test_store();
        let result = store
            .load_swarm("nonexistent")
            .await
            .expect("load must not error on missing id");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn save_swarm_upserts_on_duplicate_id() {
        let store = test_store();
        let mut record = make_swarm("swarm-1", "Original goal", 2);
        store.save_swarm(&record).await.expect("first save");

        record.goal = "Updated goal".to_string();
        record.max_agents = 8;
        store.save_swarm(&record).await.expect("upsert save");

        let loaded = store
            .load_swarm("swarm-1")
            .await
            .expect("load")
            .expect("must exist");
        assert_eq!(loaded.goal, "Updated goal");
        assert_eq!(loaded.max_agents, 8);
    }

    #[tokio::test]
    async fn update_swarm_status_sets_completed_at() {
        let store = test_store();
        let record = make_swarm("swarm-1", "Goal", 2);
        store.save_swarm(&record).await.expect("save");

        store
            .update_swarm_status(
                "swarm-1",
                "completed",
                Some(r#"{"success":true}"#.to_string()),
            )
            .await
            .expect("update");

        let loaded = store
            .load_swarm("swarm-1")
            .await
            .expect("load")
            .expect("must exist");
        assert_eq!(loaded.status, "completed");
        assert!(loaded.completed_at.is_some());
        assert_eq!(loaded.report_json.as_deref(), Some(r#"{"success":true}"#));
    }

    #[tokio::test]
    async fn load_active_swarms_filters_by_status() {
        let store = test_store();

        let mut running = make_swarm("swarm-running", "Running", 2);
        running.status = "running".to_string();
        store.save_swarm(&running).await.expect("save running");

        let mut paused = make_swarm("swarm-paused", "Paused", 2);
        paused.status = "paused".to_string();
        store.save_swarm(&paused).await.expect("save paused");

        let mut completed = make_swarm("swarm-completed", "Completed", 2);
        completed.status = "completed".to_string();
        store.save_swarm(&completed).await.expect("save completed");

        let mut failed = make_swarm("swarm-failed", "Failed", 2);
        failed.status = "failed".to_string();
        store.save_swarm(&failed).await.expect("save failed");

        let active = store
            .load_active_swarms()
            .await
            .expect("load_active_swarms");
        let ids: Vec<&str> = active.iter().map(|r| r.swarm_id.as_str()).collect();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&"swarm-running"));
        assert!(ids.contains(&"swarm-paused"));
        assert!(!ids.contains(&"swarm-completed"));
        assert!(!ids.contains(&"swarm-failed"));
    }

    #[tokio::test]
    async fn delete_swarm_removes_record() {
        let store = test_store();
        let record = make_swarm("swarm-1", "Goal", 2);
        store.save_swarm(&record).await.expect("save");

        store.delete_swarm("swarm-1").await.expect("delete");

        let loaded = store
            .load_swarm("swarm-1")
            .await
            .expect("load after delete");
        assert!(loaded.is_none());
    }

    #[tokio::test]
    async fn save_and_load_conflict_round_trip() {
        let store = test_store();
        store
            .save_swarm(&make_swarm("swarm-1", "goal", 4))
            .await
            .expect("parent swarm");
        let conflict = make_conflict("swarm-1", "agent-backend-0", "authenticate");
        store.save_conflict(&conflict).await.expect("save conflict");

        let loaded = store
            .get_conflicts_by_symbol("authenticate")
            .await
            .expect("load by symbol");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].swarm_id, "swarm-1");
        assert_eq!(loaded[0].agent_id, "agent-backend-0");
        assert_eq!(loaded[0].symbol_name, "authenticate");
        assert!(matches!(
            loaded[0].conflict_kind,
            ConflictKind::OrphanedSymbol
        ));
        assert!(matches!(
            loaded[0].resolution,
            ConflictResolution::Unresolved
        ));
        assert_eq!(loaded[0].file_paths, vec!["src/main.rs"]);
    }

    #[tokio::test]
    async fn get_unresolved_conflicts_filters_resolved_ones() {
        let store = test_store();
        store
            .save_swarm(&make_swarm("swarm-1", "goal", 4))
            .await
            .expect("parent swarm");

        let unresolved = make_conflict("swarm-1", "agent-1", "symbol_a");
        store.save_conflict(&unresolved).await.expect("save unresolved");

        let mut resolved = make_conflict("swarm-1", "agent-2", "symbol_b");
        resolved.resolution = ConflictResolution::Merged;
        store.save_conflict(&resolved).await.expect("save resolved");

        let mut auto = make_conflict("swarm-1", "agent-3", "symbol_c");
        auto.resolution = ConflictResolution::AutoResolved;
        store.save_conflict(&auto).await.expect("save auto");

        let conflicts = store
            .get_unresolved_conflicts("swarm-1")
            .await
            .expect("get unresolved");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].symbol_name, "symbol_a");
    }

    #[tokio::test]
    async fn resolve_conflict_updates_resolution_and_timestamp() {
        let store = test_store();
        store
            .save_swarm(&make_swarm("swarm-1", "goal", 4))
            .await
            .expect("parent swarm");
        let conflict = make_conflict("swarm-1", "agent-1", "my_symbol");
        store.save_conflict(&conflict).await.expect("save");
        assert!(conflict.resolved_at.is_none());

        store
            .resolve_conflict(&conflict.id, "manual")
            .await
            .expect("resolve");

        let loaded = store
            .get_conflicts_by_symbol("my_symbol")
            .await
            .expect("load after resolve");
        assert_eq!(loaded.len(), 1);
        assert!(matches!(loaded[0].resolution, ConflictResolution::Manual));
        assert!(loaded[0].resolved_at.is_some());
    }

    #[tokio::test]
    async fn conflict_count_reflects_all_records() {
        let store = test_store();
        store
            .save_swarm(&make_swarm("s1", "goal", 4))
            .await
            .expect("parent swarm s1");
        store
            .save_swarm(&make_swarm("s2", "goal", 4))
            .await
            .expect("parent swarm s2");
        assert_eq!(store.conflict_count().await.expect("count"), 0);

        store
            .save_conflict(&make_conflict("s1", "a1", "sym1"))
            .await
            .expect("save 1");
        store
            .save_conflict(&make_conflict("s1", "a2", "sym2"))
            .await
            .expect("save 2");
        store
            .save_conflict(&make_conflict("s2", "a3", "sym3"))
            .await
            .expect("save 3");

        assert_eq!(store.conflict_count().await.expect("count"), 3);
    }

    #[tokio::test]
    async fn get_conflicts_by_symbol_returns_empty_for_unknown_symbol() {
        let store = test_store();
        let result = store
            .get_conflicts_by_symbol("nonexistent_symbol")
            .await
            .expect("query must not error");
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn get_unresolved_conflicts_scopes_to_swarm_id() {
        let store = test_store();
        store
            .save_swarm(&make_swarm("swarm-A", "goal", 4))
            .await
            .expect("parent swarm A");
        store
            .save_swarm(&make_swarm("swarm-B", "goal", 4))
            .await
            .expect("parent swarm B");
        store
            .save_conflict(&make_conflict("swarm-A", "a1", "sym"))
            .await
            .expect("save A");
        store
            .save_conflict(&make_conflict("swarm-B", "a2", "sym"))
            .await
            .expect("save B");

        let a_conflicts = store
            .get_unresolved_conflicts("swarm-A")
            .await
            .expect("query A");
        assert_eq!(a_conflicts.len(), 1);
        assert_eq!(a_conflicts[0].swarm_id, "swarm-A");

        let b_conflicts = store
            .get_unresolved_conflicts("swarm-B")
            .await
            .expect("query B");
        assert_eq!(b_conflicts.len(), 1);
        assert_eq!(b_conflicts[0].swarm_id, "swarm-B");
    }

    #[test]
    fn swarm_record_is_active_for_running_and_paused() {
        let mut record = make_swarm("s", "g", 1);
        record.status = "running".to_string();
        assert!(record.is_active());
        assert!(!record.is_terminal());

        record.status = "paused".to_string();
        assert!(record.is_active());
        assert!(!record.is_terminal());
    }

    #[test]
    fn swarm_record_is_terminal_for_completed_failed_cancelled() {
        let mut record = make_swarm("s", "g", 1);
        for status in &["completed", "failed", "cancelled"] {
            record.status = status.to_string();
            assert!(record.is_terminal(), "status '{}' must be terminal", status);
            assert!(!record.is_active());
        }
    }

    #[test]
    fn conflict_record_is_resolved_for_non_unresolved_variants() {
        let mut record = make_conflict("s", "a", "sym");
        assert!(!record.is_resolved());

        record.resolution = ConflictResolution::Merged;
        assert!(record.is_resolved());

        record.resolution = ConflictResolution::AutoResolved;
        assert!(record.is_resolved());

        record.resolution = ConflictResolution::Manual;
        assert!(record.is_resolved());
    }

    #[test]
    fn conflict_record_new_generates_unique_ids() {
        let a = make_conflict("s", "a", "sym");
        let b = make_conflict("s", "a", "sym");
        assert_ne!(a.id, b.id, "each conflict must get a unique UUID");
    }

    #[test]
    fn swarm_record_new_sets_running_status() {
        let record = SwarmRecord::new("swarm-1".to_string(), "Goal".to_string(), 4);
        assert_eq!(record.status, "running");
        assert_eq!(record.swarm_id, "swarm-1");
        assert_eq!(record.max_agents, 4);
        assert!(record.completed_at.is_none());
        assert!(record.report_json.is_none());
        assert!(record.created_at > 0);
    }
}
