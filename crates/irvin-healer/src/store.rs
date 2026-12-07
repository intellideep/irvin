//! Persistent store for Healer remediation attempts.
//!
//! Every attempt that the remediation loop runs is recorded here so
//! that progress survives process restarts and so that the CLI can
//! display a history of past fixes. The store is backed by the shared
//! `SqliteBackend` that the engine already uses for other tables, which
//! means it participates in the same WAL journal and read/write split
//! as the rest of the workspace database.
//!
//! The API is synchronous. Queries run under a short lock on the
//! backend writer and return immediately, so the caller does not need
//! to yield to the async runtime. This matches the pattern used by
//! other subsystems that share the writer connection.
//!
//! Status transitions follow a fixed lifecycle. A new attempt is
//! recorded with `Pending`. When the loop finishes it,
//! `complete_attempt` moves it to `Applied`, `Failed` or `RolledBack`
//! depending on the verification outcome. A `Pending` attempt that is
//! never completed is treated as abandoned by the resumption logic,
//! which reads the last attempt number from the store and continues
//! from there.

use irvin_core::IrvinError;
use irvin_storage::SqliteBackend;
use std::str::FromStr;
use std::sync::Arc;
use tracing::{debug, info};

/// Status of a single healer attempt.
///
/// The lifecycle starts at `Pending` when the attempt is recorded and
/// ends in one of the three terminal states when `complete_attempt`
/// runs. A `RolledBack` attempt is one whose patch was applied but
/// whose verification failed and whose workspace changes were reverted
/// before the next iteration started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptStatus {
    /// The attempt has been recorded but has not finished yet.
    Pending,
    /// The attempt was applied and the verification passed.
    Applied,
    /// The attempt failed during generation, application or verification.
    Failed,
    /// The attempt was applied but reverted after a failed verification.
    RolledBack,
}

impl AttemptStatus {
    /// Returns the lowercase label stored in the database.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Applied => "applied",
            Self::Failed => "failed",
            Self::RolledBack => "rolled_back",
        }
    }
}

impl std::fmt::Display for AttemptStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AttemptStatus {
    type Err = ();

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "pending" => Ok(Self::Pending),
            "applied" => Ok(Self::Applied),
            "failed" => Ok(Self::Failed),
            "rolled_back" => Ok(Self::RolledBack),
            _ => Err(()),
        }
    }
}

/// A single persisted healer attempt.
///
/// `id` is the auto-increment primary key assigned by SQLite. The
/// `session_id` groups attempts that belong to the same healing
/// session and is what the resumption logic uses to find where to
/// continue. Timestamps are Unix epoch seconds.
#[derive(Debug, Clone)]
pub struct HealerAttempt {
    /// Auto-assigned row identifier.
    pub id: u64,
    /// Session this attempt belongs to.
    pub session_id: String,
    /// One-based position of the attempt within the session.
    pub attempt_number: u32,
    /// Diagnosis text produced by the analyzer for this attempt.
    pub diagnosis: String,
    /// Patch the LLM produced. `None` when generation failed before
    /// returning anything.
    pub patch: Option<String>,
    /// Status the attempt is currently in.
    pub status: AttemptStatus,
    /// Failure reason when the attempt did not succeed.
    pub error_message: Option<String>,
    /// Sandbox output captured during verification.
    pub sandbox_output: Option<String>,
    /// Wall clock duration of the attempt in milliseconds.
    pub duration_ms: Option<u64>,
    /// Unix timestamp of when the attempt was recorded.
    pub created_at: u64,
    /// Unix timestamp of when the attempt was completed. `None` while
    /// the attempt is still `Pending`.
    pub completed_at: Option<u64>,
}

/// Persistent store for healer attempts backed by SQLite.
///
/// Construct once per workspace. Cloning the store is cheap because it
/// only holds an `Arc` to the shared backend.
#[derive(Debug)]
pub struct HealerAttemptStore {
    backend: Arc<SqliteBackend>,
}

impl HealerAttemptStore {
    /// Creates a store bound to the given backend.
    ///
    /// The backend is expected to have the `healer_attempts` table
    /// already present. The shared `MASTER_SCHEMA` in `irvin-storage`
    /// creates it on first use, so callers do not have to run any
    /// migration before constructing the store.
    pub fn new(backend: Arc<SqliteBackend>) -> Result<Self, IrvinError> {
        info!("HealerAttemptStore initialized");
        Ok(Self { backend })
    }

    /// Records a new attempt with `Pending` status.
    ///
    /// Returns the auto-assigned row id, which the caller passes back
    /// to `complete_attempt` once the outcome is known. An empty
    /// session identifier or a zero attempt number is rejected with a
    /// validation error, because both would create orphan rows that no
    /// later query could reach.
    pub fn record_attempt(
        &self,
        session_id: &str,
        attempt_number: u32,
        diagnosis: &str,
    ) -> Result<u64, IrvinError> {
        if session_id.is_empty() {
            return Err(IrvinError::validation(
                "session_id must not be empty when recording a healer attempt",
            ));
        }
        if attempt_number == 0 {
            return Err(IrvinError::validation(
                "attempt_number must be greater than zero",
            ));
        }

        let conn = self.backend.writer();
        let guard = conn.lock();

        guard
            .execute(
                "INSERT INTO healer_attempts \
                 (session_id, attempt_number, diagnosis, status, created_at) \
                 VALUES (?1, ?2, ?3, 'pending', unixepoch())",
                rusqlite::params![session_id, i64::from(attempt_number), diagnosis],
            )
            .map_err(|e| {
                IrvinError::storage(format!("Failed to record healer attempt: {}", e))
            })?;

        let id = guard.last_insert_rowid();
        debug!(attempt_id = id, session_id, "healer attempt recorded");
        Ok(id as u64)
    }

    /// Updates an attempt with its outcome and closes it.
    ///
    /// Sets `completed_at` to the current time. Callers pass the patch
    /// when one was generated, the error message when the attempt
    /// failed, the sandbox output when verification ran, and the
    /// duration in milliseconds when the attempt started tracking time.
    /// Every optional field is stored as NULL when absent.
    ///
    /// Transitions to `Pending` are rejected because that would reopen
    /// a closed attempt. Returns a storage error when the id does not
    /// match any row, which surfaces programming mistakes that would
    /// otherwise silently update nothing.
    pub fn complete_attempt(
        &self,
        attempt_id: u64,
        status: AttemptStatus,
        patch: Option<&str>,
        error_message: Option<&str>,
        sandbox_output: Option<&str>,
        duration_ms: Option<u64>,
    ) -> Result<(), IrvinError> {
        if matches!(status, AttemptStatus::Pending) {
            return Err(IrvinError::validation(
                "complete_attempt cannot transition back to Pending",
            ));
        }

        let conn = self.backend.writer();
        let guard = conn.lock();

        let updated = guard
            .execute(
                "UPDATE healer_attempts \
                 SET status = ?1, patch = ?2, error_message = ?3, \
                     sandbox_output = ?4, duration_ms = ?5, completed_at = unixepoch() \
                 WHERE id = ?6",
                rusqlite::params![
                    status.as_str(),
                    patch,
                    error_message,
                    sandbox_output,
                    duration_ms.map(|d| d as i64),
                    attempt_id as i64,
                ],
            )
            .map_err(|e| {
                IrvinError::storage(format!("Failed to complete healer attempt: {}", e))
            })?;

        if updated == 0 {
            return Err(IrvinError::storage(format!(
                "No healer attempt found with id {}",
                attempt_id
            )));
        }

        debug!(attempt_id, status = %status, "healer attempt completed");
        Ok(())
    }

    /// Returns every attempt for a session ordered by attempt number.
    ///
    /// Returns an empty vector when the session has no attempts. The
    /// caller can distinguish an empty session from a missing one by
    /// consulting `last_attempt_number`, which returns zero for both.
    /// That equivalence is intentional: the resumption logic treats a
    /// session with no attempts the same way it treats a session that
    /// does not exist yet.
    pub fn get_session_attempts(
        &self,
        session_id: &str,
    ) -> Result<Vec<HealerAttempt>, IrvinError> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        let mut stmt = guard
            .prepare(
                "SELECT id, session_id, attempt_number, diagnosis, patch, \
                        status, error_message, sandbox_output, duration_ms, \
                        created_at, completed_at \
                 FROM healer_attempts \
                 WHERE session_id = ?1 \
                 ORDER BY attempt_number ASC",
            )
            .map_err(|e| {
                IrvinError::storage(format!("Failed to prepare healer query: {}", e))
            })?;

        let rows = stmt.query_map([session_id], row_to_attempt).map_err(|e| {
            IrvinError::storage(format!("Failed to query healer attempts: {}", e))
        })?;

        let mut attempts = Vec::new();
        for row in rows {
            attempts.push(row.map_err(|e| {
                IrvinError::storage(format!("Failed to read healer attempt row: {}", e))
            })?);
        }
        Ok(attempts)
    }

    /// Returns the highest attempt number recorded for a session.
    ///
    /// Returns zero when the session has no attempts. This is the value
    /// that the loop uses to decide where to resume a previously
    /// interrupted session.
    pub fn last_attempt_number(&self, session_id: &str) -> Result<u32, IrvinError> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        // `MAX` over an empty set returns SQL NULL, which the row
        // mapper captures as `Option<i64>`. Matching on the option
        // instead of converting the whole query error to `None` keeps
        // genuine SQLite failures from being silently swallowed.
        let result = guard.query_row(
            "SELECT MAX(attempt_number) FROM healer_attempts WHERE session_id = ?1",
            [session_id],
            |row| row.get::<_, Option<i64>>(0),
        );

        match result {
            Ok(Some(n)) => Ok(n as u32),
            Ok(None) => Ok(0),
            Err(e) => Err(IrvinError::storage(format!(
                "Failed to query last attempt number: {}",
                e
            ))),
        }
    }

    /// Returns the diagnosis text of the most recent applied attempt.
    ///
    /// Returns `None` when the session has no applied attempt yet. Used
    /// by the loop to seed the correction prompt with the previous
    /// successful diagnosis so the next attempt does not repeat it.
    pub fn last_diagnosis(&self, session_id: &str) -> Result<Option<String>, IrvinError> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        let result = guard.query_row(
            "SELECT diagnosis FROM healer_attempts \
             WHERE session_id = ?1 AND status = 'applied' \
             ORDER BY attempt_number DESC LIMIT 1",
            [session_id],
            |row| row.get::<_, String>(0),
        );

        match result {
            Ok(diagnosis) => Ok(Some(diagnosis)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(IrvinError::storage(format!(
                "Failed to query last diagnosis: {}",
                e
            ))),
        }
    }

    /// Counts every attempt across every session.
    pub fn total_attempts(&self) -> Result<u64, IrvinError> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        let count: i64 = guard
            .query_row("SELECT COUNT(*) FROM healer_attempts", [], |row| row.get(0))
            .map_err(|e| {
                IrvinError::storage(format!("Failed to count total healer attempts: {}", e))
            })?;

        Ok(count as u64)
    }

    /// Counts distinct sessions that reached the `Applied` status.
    ///
    /// This is the metric the CLI uses to report how many healing
    /// sessions the engine has resolved. It counts sessions, not
    /// attempts, because a single session usually has several attempts
    /// and only one of them succeeds.
    pub fn total_resolved(&self) -> Result<u64, IrvinError> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        let count: i64 = guard
            .query_row(
                "SELECT COUNT(DISTINCT session_id) FROM healer_attempts WHERE status = 'applied'",
                [],
                |row| row.get(0),
            )
            .map_err(|e| {
                IrvinError::storage(format!("Failed to count resolved sessions: {}", e))
            })?;

        Ok(count as u64)
    }

    /// Deletes attempts older than the given number of days.
    ///
    /// Returns the number of rows removed. Called by the background
    /// maintenance task to keep the database from growing without bound
    /// over long running installations.
    pub fn prune_old(&self, keep_days: u32) -> Result<usize, IrvinError> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        let deleted = guard
            .execute(
                "DELETE FROM healer_attempts \
                 WHERE created_at < unixepoch() - (?1 * 86400)",
                [i64::from(keep_days)],
            )
            .map_err(|e| {
                IrvinError::storage(format!("Failed to prune old healer attempts: {}", e))
            })?;

        if deleted > 0 {
            info!(deleted, keep_days, "pruned old healer attempts");
        }

        Ok(deleted)
    }
}

/// Maps a SQLite row to a `HealerAttempt`.
///
/// Extracted so that `get_session_attempts` and any future query that
/// returns the same shape share the mapping. A corrupt status string
/// falls back to `Pending` rather than aborting the query, so a single
/// malformed row does not hide every other attempt in the session.
fn row_to_attempt(row: &rusqlite::Row<'_>) -> rusqlite::Result<HealerAttempt> {
    let status_str: String = row.get(5)?;
    Ok(HealerAttempt {
        id: row.get::<_, i64>(0)? as u64,
        session_id: row.get(1)?,
        attempt_number: row.get::<_, i64>(2)? as u32,
        diagnosis: row.get(3)?,
        patch: row.get(4)?,
        status: AttemptStatus::from_str(&status_str).unwrap_or(AttemptStatus::Pending),
        error_message: row.get(6)?,
        sandbox_output: row.get(7)?,
        duration_ms: row.get::<_, Option<i64>>(8)?.map(|d| d as u64),
        created_at: row.get(9)?,
        completed_at: row.get(10)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_store() -> HealerAttemptStore {
        let backend =
            Arc::new(SqliteBackend::new_in_memory().expect("in-memory sqlite backend"));
        HealerAttemptStore::new(backend).expect("store")
    }

    #[test]
    fn attempt_status_display_is_stable() {
        assert_eq!(AttemptStatus::Pending.to_string(), "pending");
        assert_eq!(AttemptStatus::Applied.to_string(), "applied");
        assert_eq!(AttemptStatus::Failed.to_string(), "failed");
        assert_eq!(AttemptStatus::RolledBack.to_string(), "rolled_back");
    }

    #[test]
    fn attempt_status_roundtrips_through_string() {
        for status in [
            AttemptStatus::Pending,
            AttemptStatus::Applied,
            AttemptStatus::Failed,
            AttemptStatus::RolledBack,
        ] {
            let rendered = status.to_string();
            let parsed: AttemptStatus = rendered.parse().expect("status must parse");
            assert_eq!(parsed, status);
        }
    }

    #[test]
    fn attempt_status_parsing_rejects_unknown_string() {
        assert!("unknown".parse::<AttemptStatus>().is_err());
        assert!("".parse::<AttemptStatus>().is_err());
        assert!("Pending".parse::<AttemptStatus>().is_err());
    }

    #[test]
    fn record_attempt_assigns_increasing_ids() {
        let store = make_store();
        let first = store.record_attempt("s", 1, "d1").expect("record");
        let second = store.record_attempt("s", 2, "d2").expect("record");
        assert!(second > first);
    }

    #[test]
    fn record_attempt_rejects_empty_session_id() {
        let store = make_store();
        assert!(store.record_attempt("", 1, "d").is_err());
    }

    #[test]
    fn record_attempt_rejects_zero_attempt_number() {
        let store = make_store();
        assert!(store.record_attempt("s", 0, "d").is_err());
    }

    #[test]
    fn record_attempt_stores_pending_status() {
        let store = make_store();
        let id = store.record_attempt("s", 1, "diagnosis").expect("record");
        let attempts = store.get_session_attempts("s").expect("query");
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].id, id);
        assert_eq!(attempts[0].status, AttemptStatus::Pending);
        assert!(attempts[0].completed_at.is_none());
    }

    #[test]
    fn complete_attempt_transitions_status() {
        let store = make_store();
        let id = store.record_attempt("s", 1, "d").expect("record");
        store
            .complete_attempt(
                id,
                AttemptStatus::Applied,
                Some("patch"),
                None,
                Some("sandbox output"),
                Some(1500),
            )
            .expect("complete");

        let attempts = store.get_session_attempts("s").expect("query");
        assert_eq!(attempts[0].status, AttemptStatus::Applied);
        assert_eq!(attempts[0].patch.as_deref(), Some("patch"));
        assert_eq!(
            attempts[0].sandbox_output.as_deref(),
            Some("sandbox output")
        );
        assert_eq!(attempts[0].duration_ms, Some(1500));
        assert!(attempts[0].completed_at.is_some());
    }

    #[test]
    fn complete_attempt_rejects_pending_status() {
        let store = make_store();
        let id = store.record_attempt("s", 1, "d").expect("record");
        let result = store.complete_attempt(id, AttemptStatus::Pending, None, None, None, None);
        assert!(result.is_err());
    }

    #[test]
    fn complete_attempt_errors_for_missing_id() {
        let store = make_store();
        let result = store.complete_attempt(
            99_999,
            AttemptStatus::Applied,
            None,
            None,
            None,
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn complete_attempt_records_error_message() {
        let store = make_store();
        let id = store.record_attempt("s", 1, "d").expect("record");
        store
            .complete_attempt(
                id,
                AttemptStatus::Failed,
                None,
                Some("something broke"),
                None,
                None,
            )
            .expect("complete");
        let attempts = store.get_session_attempts("s").expect("query");
        assert_eq!(
            attempts[0].error_message.as_deref(),
            Some("something broke")
        );
    }

    #[test]
    fn complete_attempt_stores_rolled_back_status() {
        let store = make_store();
        let id = store.record_attempt("s", 1, "d").expect("record");
        store
            .complete_attempt(id, AttemptStatus::RolledBack, None, None, None, None)
            .expect("complete");
        let attempts = store.get_session_attempts("s").expect("query");
        assert_eq!(attempts[0].status, AttemptStatus::RolledBack);
    }

    #[test]
    fn get_session_attempts_returns_empty_for_unknown_session() {
        let store = make_store();
        assert!(store.get_session_attempts("never-seen").unwrap().is_empty());
    }

    #[test]
    fn get_session_attempts_orders_by_attempt_number() {
        let store = make_store();
        // Insert out of order to confirm the ORDER BY clause applies.
        store.record_attempt("s", 3, "third").expect("record");
        store.record_attempt("s", 1, "first").expect("record");
        store.record_attempt("s", 2, "second").expect("record");

        let attempts = store.get_session_attempts("s").expect("query");
        assert_eq!(attempts.len(), 3);
        let numbers: Vec<u32> = attempts.iter().map(|a| a.attempt_number).collect();
        assert_eq!(numbers, vec![1, 2, 3]);
    }

    #[test]
    fn get_session_attempts_isolates_sessions() {
        let store = make_store();
        store.record_attempt("a", 1, "in a").expect("record");
        store.record_attempt("b", 1, "in b").expect("record");
        store.record_attempt("a", 2, "in a again").expect("record");

        let a = store.get_session_attempts("a").expect("query");
        let b = store.get_session_attempts("b").expect("query");
        assert_eq!(a.len(), 2);
        assert_eq!(b.len(), 1);
        assert!(a.iter().all(|x| x.session_id == "a"));
        assert!(b.iter().all(|x| x.session_id == "b"));
    }

    #[test]
    fn last_attempt_number_is_zero_for_empty_session() {
        let store = make_store();
        assert_eq!(store.last_attempt_number("missing").unwrap(), 0);
    }

    #[test]
    fn last_attempt_number_returns_max() {
        let store = make_store();
        store.record_attempt("s", 1, "a").expect("record");
        store.record_attempt("s", 5, "b").expect("record");
        store.record_attempt("s", 3, "c").expect("record");
        assert_eq!(store.last_attempt_number("s").unwrap(), 5);
    }

    #[test]
    fn last_diagnosis_is_none_when_no_applied_attempt() {
        let store = make_store();
        store.record_attempt("s", 1, "pending").expect("record");
        assert!(store.last_diagnosis("s").unwrap().is_none());
    }

    #[test]
    fn last_diagnosis_returns_most_recent_applied() {
        let store = make_store();
        let a = store.record_attempt("s", 1, "first").expect("record");
        store
            .complete_attempt(a, AttemptStatus::Applied, None, None, None, None)
            .expect("complete");

        let b = store.record_attempt("s", 2, "second").expect("record");
        store
            .complete_attempt(b, AttemptStatus::Applied, None, None, None, None)
            .expect("complete");

        // A pending attempt at position 3 must not shadow the applied
        // one at position 2.
        store.record_attempt("s", 3, "pending").expect("record");

        let diagnosis = store.last_diagnosis("s").expect("query");
        assert_eq!(diagnosis.as_deref(), Some("second"));
    }

    #[test]
    fn last_diagnosis_ignores_failed_attempts() {
        let store = make_store();
        let id = store
            .record_attempt("s", 1, "failed attempt")
            .expect("record");
        store
            .complete_attempt(id, AttemptStatus::Failed, None, None, None, None)
            .expect("complete");
        assert!(store.last_diagnosis("s").unwrap().is_none());
    }

    #[test]
    fn total_attempts_counts_every_row() {
        let store = make_store();
        assert_eq!(store.total_attempts().unwrap(), 0);
        store.record_attempt("a", 1, "d").expect("record");
        store.record_attempt("a", 2, "d").expect("record");
        store.record_attempt("b", 1, "d").expect("record");
        assert_eq!(store.total_attempts().unwrap(), 3);
    }

    #[test]
    fn total_resolved_counts_distinct_sessions() {
        let store = make_store();

        // two applied attempts. Counts once.
        let a1 = store.record_attempt("a", 1, "d").expect("record");
        store
            .complete_attempt(a1, AttemptStatus::Applied, None, None, None, None)
            .expect("complete");
        let a2 = store.record_attempt("a", 2, "d").expect("record");
        store
            .complete_attempt(a2, AttemptStatus::Applied, None, None, None, None)
            .expect("complete");

        // one failed attempt. Does not count.
        let b1 = store.record_attempt("b", 1, "d").expect("record");
        store
            .complete_attempt(b1, AttemptStatus::Failed, None, None, None, None)
            .expect("complete");

        // one applied attempt. Counts once.
        let c1 = store.record_attempt("c", 1, "d").expect("record");
        store
            .complete_attempt(c1, AttemptStatus::Applied, None, None, None, None)
            .expect("complete");

        assert_eq!(store.total_resolved().unwrap(), 2);
    }

    #[test]
    fn prune_old_removes_entries_beyond_cutoff() {
        let store = make_store();

        // The public API always stamps with `unixepoch()`, so this test
        // writes the old row through the writer connection directly to
        // control its timestamp.
        {
            let conn = store.backend.writer();
            let guard = conn.lock();
            guard
                .execute(
                    "INSERT INTO healer_attempts \
                     (session_id, attempt_number, diagnosis, status, created_at) \
                     VALUES ('old', 1, 'd', 'pending', unixepoch() - 90 * 86400)",
                    [],
                )
                .expect("insert old row");
            guard
                .execute(
                    "INSERT INTO healer_attempts \
                     (session_id, attempt_number, diagnosis, status, created_at) \
                     VALUES ('recent', 1, 'd', 'pending', unixepoch())",
                    [],
                )
                .expect("insert recent row");
        }

        let removed = store.prune_old(30).expect("prune");
        assert_eq!(removed, 1);
        assert_eq!(store.total_attempts().unwrap(), 1);
    }

    #[test]
    fn prune_old_returns_zero_when_nothing_to_remove() {
        let store = make_store();
        store.record_attempt("s", 1, "d").expect("record");
        assert_eq!(store.prune_old(30).unwrap(), 0);
        assert_eq!(store.total_attempts().unwrap(), 1);
    }

    #[test]
    fn row_to_attempt_falls_back_to_pending_on_corrupt_status() {
        let store = make_store();
        {
            let conn = store.backend.writer();
            let guard = conn.lock();
            guard
                .execute(
                    "INSERT INTO healer_attempts \
                     (session_id, attempt_number, diagnosis, status, created_at) \
                     VALUES ('s', 1, 'd', 'garbage_status', unixepoch())",
                    [],
                )
                .expect("insert corrupt row");
        }
        let attempts = store.get_session_attempts("s").expect("query");
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].status, AttemptStatus::Pending);
    }
}
