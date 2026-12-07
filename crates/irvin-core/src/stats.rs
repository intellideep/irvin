//! Aggregate usage statistics backed by SQLite.
//!
//! The types in this module implement the lightweight statistics surface that
//! irvin-core exposes when the `stats` feature is enabled. A repository stores
//! monotonically increasing counters for the workspace and answers the small
//! set of queries that the engine needs to display usage to the user and to
//! gate freemium behaviour. The default implementation is backed by a single
//! SQLite database file, and the schema is versioned so future changes can be
//! applied incrementally without dropping user data.
//!
//! The SQLite connection is wrapped in an `Arc<Mutex<Connection>>` so the
//! repository can be cloned cheaply and shared across threads. Every operation
//! acquires the lock for the duration of a single statement, which is the
//! smallest scope that still guarantees consistency between the read and the
//! write that follow it.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Structured errors returned by the statistics layer.
///
/// Database failures carry the underlying `rusqlite::Error` so callers that
/// want to inspect the specific failure can do so. Filesystem failures carry
/// the underlying `std::io::Error`. The serialization variant exists for
/// callers that serialize summaries into an external store and need to report
/// a formatting failure without touching the database.
#[derive(Debug, thiserror::Error)]
pub enum StatsError {
    /// The underlying SQLite database rejected an operation.
    #[error("Database operation failed: {0}")]
    Database(#[from] rusqlite::Error),
    /// A value could not be serialized or deserialized.
    #[error("Serialization error: {0}")]
    Serialization(String),
    /// The filesystem rejected an operation, for example when the parent
    /// directory of the database cannot be created.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// Canonical aggregate keys recognized by the repository.
///
/// These are the counters that the engine increments and displays. The schema
/// migration inserts a row for each of them so that reads never observe a
/// missing entry, and the summary query relies on the same set.
pub const AGGREGATE_KEYS: &[&str] = &[
    "tokens_saved",
    "skills_learned",
    "tasks_resolved",
    "active_sessions",
    "fallbacks_triggered",
    "premium_requests_used",
];

/// Snapshot of every aggregate counter for the current workspace.
///
/// The struct mirrors the canonical key set so consumers can read a value
/// without performing a database lookup per field.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageSummary {
    /// Total number of tokens avoided by compression across the workspace.
    pub tokens_saved: u64,
    /// Number of skills synthesized and stored by the pipeline.
    pub skills_learned: u64,
    /// Number of tasks that reached a successful conclusion.
    pub tasks_resolved: u64,
    /// Number of sessions observed by the engine.
    pub active_sessions: u64,
    /// Number of compression fallbacks triggered when integrity fell below
    /// the configured threshold.
    pub fallbacks_triggered: u64,
    /// Number of premium requests consumed against the freemium quota.
    pub premium_requests_used: u64,
}

/// Contract that every statistics backend must satisfy.
///
/// Implementations are expected to be thread safe because the engine holds a
/// single repository and calls it from multiple tasks. Every method returns
/// a `StatsError` rather than a stringly typed error so callers can react to
/// specific failure modes such as a missing database file or a schema that
/// cannot be upgraded.
pub trait StatsRepository: Send + Sync {
    /// Adds `amount` to the counter identified by `key`.
    ///
    /// Missing keys are created on demand so custom counters can be
    /// introduced without a schema migration.
    fn increment_aggregate(&self, key: &str, amount: i64) -> Result<(), StatsError>;
    /// Returns the current value of the counter identified by `key`.
    ///
    /// Missing keys resolve to zero.
    fn get_aggregate(&self, key: &str) -> Result<i64, StatsError>;
    /// Returns a snapshot of every canonical aggregate for the workspace.
    fn get_usage_summary(&self) -> Result<UsageSummary, StatsError>;
    /// Sets every counter back to zero.
    fn reset_all(&self) -> Result<(), StatsError>;
}

/// SQLite-backed implementation of `StatsRepository`.
///
/// The repository opens the database at construction time, applies any
/// pending schema migrations, and enables foreign key enforcement for the
/// lifetime of the connection. Cloning the repository shares the same
/// underlying connection so callers that need a second handle should clone
/// rather than open the file a second time.
#[derive(Debug, Clone)]
pub struct SqliteStatsRepository {
    conn: std::sync::Arc<parking_lot::Mutex<rusqlite::Connection>>,
}

impl SqliteStatsRepository {
    /// Opens the database at the given path and applies pending migrations.
    ///
    /// The parent directory of `db_path` is created if it does not exist. The
    /// connection is opened with foreign key enforcement enabled because
    /// SQLite disables them by default, and the migration runner is invoked
    /// before the repository is returned so that callers never observe a
    /// partially initialised schema.
    ///
    /// # Errors
    ///
    /// Returns an IO error when the parent directory cannot be created and a
    /// database error when the file cannot be opened or the schema cannot be
    /// brought up to the current version.
    pub fn new(db_path: PathBuf) -> Result<Self, StatsError> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = rusqlite::Connection::open(&db_path)?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;

        ensure_schema_version(&conn)?;

        Ok(Self {
            conn: std::sync::Arc::new(parking_lot::Mutex::new(conn)),
        })
    }
}

/// Migration v1: creates the aggregates table.
const MIGRATION_V1: &str = r#"
CREATE TABLE IF NOT EXISTS aggregates (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL DEFAULT 0
);
"#;

/// Brings the database up to the current schema version.
///
/// The runner tracks the highest applied version inside the
/// `_schema_version` table. Each migration is idempotent and runs inside an
/// implicit transaction, so re-running the runner on an up-to-date database
/// is a no-op. Errors raised while reading the current version are propagated
/// rather than swallowed, because a corrupted version table should surface as
/// a database failure instead of being silently treated as version zero.
fn ensure_schema_version(conn: &rusqlite::Connection) -> Result<(), StatsError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS _schema_version (version INTEGER PRIMARY KEY);",
    )?;

    let current: u32 = conn.query_row(
        "SELECT COALESCE(MAX(version), 0) FROM _schema_version",
        [],
        |row| row.get(0),
    )?;

    if current < 1 {
        conn.execute_batch(MIGRATION_V1)?;
        conn.execute_batch(
            "INSERT OR IGNORE INTO aggregates (key, value) VALUES
                ('tokens_saved', 0),
                ('skills_learned', 0),
                ('tasks_resolved', 0),
                ('active_sessions', 0),
                ('fallbacks_triggered', 0),
                ('premium_requests_used', 0);",
        )?;
        conn.execute("INSERT INTO _schema_version (version) VALUES (1)", [])?;
    }

    Ok(())
}

impl StatsRepository for SqliteStatsRepository {
    /// Increments an aggregate by the given amount.
    ///
    /// The statement is an upsert so incrementing a key that does not exist
    /// yet creates it with the requested value, and incrementing an existing
    /// key adds to the current value. This replaces an earlier implementation
    /// that used a bare update and silently did nothing when the key was
    /// missing, which made custom counters unusable without a manual insert.
    /// Negative amounts are accepted and decrease the counter, which lets
    /// callers undo a previous increment if the engine decides to.
    fn increment_aggregate(&self, key: &str, amount: i64) -> Result<(), StatsError> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO aggregates (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = value + ?2",
            rusqlite::params![key, amount],
        )?;
        Ok(())
    }

    /// Returns the current value of an aggregate.
    ///
    /// Missing keys resolve to zero so callers that query an optional counter
    /// do not have to special case the absence of a row. This matches the
    /// behaviour of `get_usage_summary`, which also treats missing keys as
    /// zero. Any other database error is propagated unchanged.
    fn get_aggregate(&self, key: &str) -> Result<i64, StatsError> {
        let conn = self.conn.lock();
        match conn.query_row(
            "SELECT value FROM aggregates WHERE key = ?1",
            rusqlite::params![key],
            |row| row.get::<_, i64>(0),
        ) {
            Ok(value) => Ok(value),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(0),
            Err(e) => Err(StatsError::Database(e)),
        }
    }

    /// Returns a snapshot of every canonical aggregate.
    ///
    /// The implementation issues a single query for the whole key set instead
    /// of one query per field. Missing keys default to zero and negative
    /// stored values are clamped to zero because the public summary type uses
    /// unsigned integers. Any database error other than a missing row is
    /// propagated, so a corrupted database surfaces as a failure rather than
    /// silently reporting zeros.
    fn get_usage_summary(&self) -> Result<UsageSummary, StatsError> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT key, value FROM aggregates
             WHERE key IN (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;

        let rows = stmt.query_map(
            rusqlite::params![
                "tokens_saved",
                "skills_learned",
                "tasks_resolved",
                "active_sessions",
                "fallbacks_triggered",
                "premium_requests_used",
            ],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
        )?;

        let mut summary = UsageSummary::default();
        for row in rows {
            let (key, value) = row?;
            let value = value.max(0) as u64;
            match key.as_str() {
                "tokens_saved" => summary.tokens_saved = value,
                "skills_learned" => summary.skills_learned = value,
                "tasks_resolved" => summary.tasks_resolved = value,
                "active_sessions" => summary.active_sessions = value,
                "fallbacks_triggered" => summary.fallbacks_triggered = value,
                "premium_requests_used" => summary.premium_requests_used = value,
                _ => {}
            }
        }

        Ok(summary)
    }

    /// Sets every aggregate back to zero.
    ///
    /// The operation touches only the aggregates table. Any other table that
    /// lives in the same database is left untouched so that callers can reset
    /// usage counters without losing unrelated state.
    fn reset_all(&self) -> Result<(), StatsError> {
        let conn = self.conn.lock();
        conn.execute_batch("UPDATE aggregates SET value = 0;")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;

    fn open_repo() -> (TempDir, SqliteStatsRepository) {
        let dir = TempDir::new().expect("tempdir must be creatable");
        let path = dir.path().join("stats.db");
        let repo = SqliteStatsRepository::new(path).expect("repo must open");
        (dir, repo)
    }

    #[test]
    fn aggregate_keys_match_the_canonical_set() {
        assert_eq!(AGGREGATE_KEYS.len(), 6);
        assert!(AGGREGATE_KEYS.contains(&"tokens_saved"));
        assert!(AGGREGATE_KEYS.contains(&"skills_learned"));
        assert!(AGGREGATE_KEYS.contains(&"tasks_resolved"));
        assert!(AGGREGATE_KEYS.contains(&"active_sessions"));
        assert!(AGGREGATE_KEYS.contains(&"fallbacks_triggered"));
        assert!(AGGREGATE_KEYS.contains(&"premium_requests_used"));
    }

    #[test]
    fn new_repository_initialises_every_canonical_key_to_zero() {
        let (_dir, repo) = open_repo();
        for key in AGGREGATE_KEYS {
            assert_eq!(repo.get_aggregate(key).unwrap(), 0, "key {key}");
        }
    }

    #[test]
    fn get_usage_summary_defaults_to_all_zeros() {
        let (_dir, repo) = open_repo();
        let summary = repo.get_usage_summary().unwrap();
        assert_eq!(summary.tokens_saved, 0);
        assert_eq!(summary.skills_learned, 0);
        assert_eq!(summary.tasks_resolved, 0);
        assert_eq!(summary.active_sessions, 0);
        assert_eq!(summary.fallbacks_triggered, 0);
        assert_eq!(summary.premium_requests_used, 0);
    }

    #[test]
    fn increment_aggregate_updates_an_existing_key() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", 100).unwrap();
        assert_eq!(repo.get_aggregate("tokens_saved").unwrap(), 100);
    }

    #[test]
    fn increment_aggregate_creates_a_missing_key() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("custom_counter", 42).unwrap();
        assert_eq!(repo.get_aggregate("custom_counter").unwrap(), 42);
    }

    #[test]
    fn increment_aggregate_accumulates_multiple_calls() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", 10).unwrap();
        repo.increment_aggregate("tokens_saved", 25).unwrap();
        repo.increment_aggregate("tokens_saved", 5).unwrap();
        assert_eq!(repo.get_aggregate("tokens_saved").unwrap(), 40);
    }

    #[test]
    fn increment_aggregate_accepts_negative_amounts() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tasks_resolved", 10).unwrap();
        repo.increment_aggregate("tasks_resolved", -3).unwrap();
        assert_eq!(repo.get_aggregate("tasks_resolved").unwrap(), 7);
    }

    #[test]
    fn get_aggregate_returns_zero_for_unknown_key() {
        let (_dir, repo) = open_repo();
        assert_eq!(repo.get_aggregate("never_used").unwrap(), 0);
    }

    #[test]
    fn summary_reflects_every_incremented_counter() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", 1234).unwrap();
        repo.increment_aggregate("skills_learned", 5).unwrap();
        repo.increment_aggregate("tasks_resolved", 17).unwrap();
        repo.increment_aggregate("active_sessions", 2).unwrap();
        repo.increment_aggregate("fallbacks_triggered", 3).unwrap();
        repo.increment_aggregate("premium_requests_used", 9).unwrap();

        let summary = repo.get_usage_summary().unwrap();
        assert_eq!(summary.tokens_saved, 1234);
        assert_eq!(summary.skills_learned, 5);
        assert_eq!(summary.tasks_resolved, 17);
        assert_eq!(summary.active_sessions, 2);
        assert_eq!(summary.fallbacks_triggered, 3);
        assert_eq!(summary.premium_requests_used, 9);
    }

    #[test]
    fn summary_ignores_custom_keys_outside_the_canonical_set() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", 7).unwrap();
        repo.increment_aggregate("a_user_defined_counter", 999).unwrap();

        let summary = repo.get_usage_summary().unwrap();
        assert_eq!(summary.tokens_saved, 7);
        assert_eq!(summary.skills_learned, 0);
    }

    #[test]
    fn summary_clamps_negative_values_to_zero() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", -50).unwrap();
        let summary = repo.get_usage_summary().unwrap();
        assert_eq!(summary.tokens_saved, 0);
    }

    #[test]
    fn summary_does_not_mutate_state() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", 11).unwrap();
        let _ = repo.get_usage_summary().unwrap();
        let _ = repo.get_usage_summary().unwrap();
        assert_eq!(repo.get_aggregate("tokens_saved").unwrap(), 11);
    }

    #[test]
    fn reset_all_zeroes_every_counter() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("tokens_saved", 500).unwrap();
        repo.increment_aggregate("skills_learned", 4).unwrap();
        repo.increment_aggregate("premium_requests_used", 8).unwrap();

        repo.reset_all().unwrap();

        let summary = repo.get_usage_summary().unwrap();
        assert_eq!(summary.tokens_saved, 0);
        assert_eq!(summary.skills_learned, 0);
        assert_eq!(summary.premium_requests_used, 0);
        assert_eq!(repo.get_aggregate("tokens_saved").unwrap(), 0);
    }

    #[test]
    fn reset_all_preserves_custom_keys_structure() {
        let (_dir, repo) = open_repo();
        repo.increment_aggregate("custom", 9).unwrap();
        repo.reset_all().unwrap();
        assert_eq!(repo.get_aggregate("custom").unwrap(), 0);
    }

    #[test]
    fn schema_version_is_set_after_initialisation() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("stats.db");
        let _repo = SqliteStatsRepository::new(path.clone()).unwrap();

        let conn = rusqlite::Connection::open(&path).unwrap();
        let version: u32 = conn
            .query_row("SELECT MAX(version) FROM _schema_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, 1);
    }

    #[test]
    fn migration_is_idempotent_across_reopens() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("stats.db");

        {
            let repo = SqliteStatsRepository::new(path.clone()).unwrap();
            repo.increment_aggregate("tokens_saved", 77).unwrap();
        }

        // Reopening the same file must not re-run the migration or reset
        // existing values.
        let repo = SqliteStatsRepository::new(path).unwrap();
        assert_eq!(repo.get_aggregate("tokens_saved").unwrap(), 77);
    }

    #[test]
    fn opens_in_a_nested_directory() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("a").join("b").join("stats.db");
        let repo = SqliteStatsRepository::new(path.clone()).unwrap();
        repo.increment_aggregate("tokens_saved", 1).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn clones_share_the_same_underlying_connection() {
        let (_dir, repo) = open_repo();
        let clone = repo.clone();
        repo.increment_aggregate("tokens_saved", 4).unwrap();
        assert_eq!(clone.get_aggregate("tokens_saved").unwrap(), 4);
    }

    #[test]
    fn concurrent_increments_do_not_lose_updates() {
        let (_dir, repo) = open_repo();
        let repo = Arc::new(repo);
        let workers = 8;
        let increments_per_worker = 50;

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let repo = Arc::clone(&repo);
            handles.push(std::thread::spawn(move || {
                for _ in 0..increments_per_worker {
                    repo.increment_aggregate("tokens_saved", 1).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        assert_eq!(
            repo.get_aggregate("tokens_saved").unwrap(),
            (workers * increments_per_worker) as i64,
        );
    }

    #[test]
    fn concurrent_reads_and_writes_do_not_deadlock_or_corrupt() {
        let (_dir, repo) = open_repo();
        let repo = Arc::new(repo);
        repo.increment_aggregate("tasks_resolved", 1000).unwrap();

        let readers = 4;
        let writers = 4;
        let iterations = 100;

        let mut handles = Vec::new();
        for _ in 0..readers {
            let repo = Arc::clone(&repo);
            handles.push(std::thread::spawn(move || {
                for _ in 0..iterations {
                    let value = repo.get_aggregate("tasks_resolved").unwrap();
                    assert!(value >= 1000);
                }
            }));
        }
        for _ in 0..writers {
            let repo = Arc::clone(&repo);
            handles.push(std::thread::spawn(move || {
                for _ in 0..iterations {
                    repo.increment_aggregate("skills_learned", 1).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        assert_eq!(
            repo.get_aggregate("skills_learned").unwrap(),
            (writers * iterations) as i64,
        );
    }
}
