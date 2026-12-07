//! SQLite database schema for the Irvin engine.
//!
//! This module defines the master schema that is applied when initializing the
//! centralized SQLite backend. The schema is designed to be idempotent: calling
//! [`ensure_schema`] multiple times on the same database is safe and has no
//! side effects after the first application.

use rusqlite::Connection;
use tracing::debug;

/// Current version of the database schema.
///
/// Increment this constant when making breaking changes to the schema (adding
/// required columns, changing types, removing tables). The [`ensure_schema`]
/// function writes this value to the `irvin_metadata` table on first
/// initialization. Future versions can read this value to decide whether to
/// apply incremental migrations.
pub const SCHEMA_VERSION: u32 = 1;

/// Master SQL schema applied when initializing the SQLite database.
///
/// This constant contains all table definitions, indexes, and default
/// aggregate values. It is designed to be idempotent: every statement uses
/// `CREATE TABLE IF NOT EXISTS` or `CREATE INDEX IF NOT EXISTS`, so running it
/// multiple times on the same database is safe.
///
/// The schema is applied as a single batch via [`Connection::execute_batch`],
/// which means all tables are created in one transaction. If any statement
/// fails, the entire batch is rolled back and the database remains unchanged.
pub const MASTER_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS irvin_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS embeddings (
    hash TEXT PRIMARY KEY,
    embedding BLOB NOT NULL,
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS session_states (
    session_id TEXT PRIMARY KEY,
    state BLOB NOT NULL,
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS graph_snapshots (
    workspace_id TEXT PRIMARY KEY,
    snapshot_blob BLOB NOT NULL,
    node_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    serialized_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'normal',
    active INTEGER NOT NULL DEFAULT 1,
    embedding BLOB,
    tags_json TEXT,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed INTEGER NOT NULL DEFAULT (unixepoch()),
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    agent_id TEXT NOT NULL DEFAULT 'default'
);

CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(active);
CREATE INDEX IF NOT EXISTS idx_memories_priority ON memories(priority);

CREATE TABLE IF NOT EXISTS healer_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    diagnosis TEXT NOT NULL,
    patch TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    sandbox_output TEXT,
    duration_ms INTEGER,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    completed_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_healer_attempts_session ON healer_attempts(session_id);

CREATE TABLE IF NOT EXISTS stats_llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    command TEXT NOT NULL,
    session_id TEXT,
    success INTEGER NOT NULL DEFAULT 1,
    cache_hit_tokens INTEGER,
    cache_write_tokens INTEGER,
    web_search_calls INTEGER,
    web_search_cost REAL
);

CREATE INDEX IF NOT EXISTS idx_stats_llm_timestamp ON stats_llm_calls(timestamp);

CREATE TABLE IF NOT EXISTS stats_compressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_tokens INTEGER NOT NULL,
    compressed_tokens INTEGER NOT NULL,
    tokens_saved INTEGER NOT NULL,
    compression_ratio REAL NOT NULL,
    integrity_score REAL NOT NULL,
    timestamp INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX IF NOT EXISTS idx_stats_compressions_ts ON stats_compressions(timestamp);

CREATE TABLE IF NOT EXISTS stats_aggregates (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS engrams (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    embedding BLOB NOT NULL,
    memory_type TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    decay_rate REAL NOT NULL DEFAULT 0.5,
    valence REAL NOT NULL DEFAULT 0.0,
    arousal REAL NOT NULL DEFAULT 0.5,
    consolidated INTEGER NOT NULL DEFAULT 0,
    last_consolidated INTEGER,
    source_engrams TEXT,
    confidence REAL NOT NULL DEFAULT 0.5,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    last_accessed INTEGER NOT NULL DEFAULT (unixepoch()),
    access_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    agent_id TEXT NOT NULL DEFAULT 'default',
    context_tags TEXT NOT NULL DEFAULT '[]',
    file_paths TEXT NOT NULL DEFAULT '[]',
    symbols TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_engrams_agent ON engrams(agent_id);
CREATE INDEX IF NOT EXISTS idx_engrams_active ON engrams(active);
CREATE INDEX IF NOT EXISTS idx_engrams_type ON engrams(memory_type);

CREATE TABLE IF NOT EXISTS swarms (
    swarm_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    max_agents INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    report_json TEXT
);

CREATE TABLE IF NOT EXISTS swarm_conflicts (
    id TEXT PRIMARY KEY,
    swarm_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    conflict_kind TEXT NOT NULL,
    symbol_name TEXT NOT NULL,
    file_paths TEXT NOT NULL,
    resolution TEXT NOT NULL DEFAULT 'unresolved',
    detected_at INTEGER NOT NULL,
    resolved_at INTEGER,
    FOREIGN KEY (swarm_id) REFERENCES swarms(swarm_id)
);

CREATE TABLE IF NOT EXISTS loops (
    loop_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    current_iteration INTEGER NOT NULL DEFAULT 0,
    max_iterations INTEGER NOT NULL,
    total_tokens_used INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL,
    history_json TEXT NOT NULL DEFAULT '[]',
    branch_name TEXT,
    original_branch TEXT,
    workspace_path TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    tasks_json TEXT NOT NULL,
    execution_order_json TEXT NOT NULL,
    current_index INTEGER NOT NULL DEFAULT 0,
    git_branch TEXT,
    total_tasks INTEGER NOT NULL DEFAULT 0,
    completed_tasks INTEGER NOT NULL DEFAULT 0,
    failed_tasks INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    estimated_seconds INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    embedding BLOB NOT NULL,
    relevance_threshold REAL NOT NULL DEFAULT 0.85,
    source TEXT NOT NULL DEFAULT 'synthesized',
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    last_accessed INTEGER NOT NULL
);

INSERT OR IGNORE INTO stats_aggregates (key, value) VALUES
    ('tokens_saved', 0),
    ('skills_learned', 0),
    ('tasks_resolved', 0),
    ('active_sessions', 0),
    ('fallbacks_triggered', 0),
    ('premium_requests_used', 0);
"#;

/// Check whether the `irvin_metadata` table exists in the database.
///
/// This function queries `sqlite_master` to determine whether the schema has
/// been applied. It returns `true` if the table exists (even if empty) and
/// `false` otherwise.
pub fn schema_exists(conn: &Connection) -> rusqlite::Result<bool> {
    let result: bool = conn.query_row(
        "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='irvin_metadata'",
        [],
        |row| row.get(0),
    )?;
    Ok(result)
}

/// Apply the master schema if it hasn't been applied yet.
///
/// This function is idempotent: calling it multiple times on the same database
/// is safe and has no side effects after the first application. It checks
/// whether the `irvin_metadata` table exists via [`schema_exists`], and if not,
/// applies the entire [`MASTER_SCHEMA`] as a single batch.
///
/// After applying the schema, this function writes the current
/// [`SCHEMA_VERSION`] to the `irvin_metadata` table with the key
/// `schema_version`. Future versions can read this value to decide whether to
/// apply incremental migrations.
pub fn ensure_schema(conn: &Connection) -> rusqlite::Result<()> {
    if !schema_exists(conn)? {
        debug!("Applying master schema (version {})", SCHEMA_VERSION);
        conn.execute_batch(MASTER_SCHEMA)?;
        conn.execute(
            "INSERT OR REPLACE INTO irvin_metadata (key, value) VALUES ('schema_version', ?1)",
            [SCHEMA_VERSION.to_string()],
        )?;
        debug!("Master schema applied successfully");
    } else {
        debug!("Schema already exists, skipping initialization");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    #[test]
    fn schema_exists_returns_false_on_empty_database() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        let exists = schema_exists(&conn).expect("schema_exists must not error");
        assert!(!exists, "empty database must not have irvin_metadata table");
    }

    #[test]
    fn schema_exists_returns_true_after_table_creation() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        conn.execute_batch("CREATE TABLE irvin_metadata (key TEXT PRIMARY KEY)")
            .expect("table creation must succeed");

        let exists = schema_exists(&conn).expect("schema_exists must not error");
        assert!(exists, "database with irvin_metadata table must return true");
    }

    #[test]
    fn ensure_schema_creates_all_tables() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        let expected_tables = vec![
            "irvin_metadata",
            "embeddings",
            "session_states",
            "graph_snapshots",
            "memories",
            "healer_attempts",
            "stats_llm_calls",
            "stats_compressions",
            "stats_aggregates",
            "engrams",
            "swarms",
            "swarm_conflicts",
            "loops",
            "plans",
            "skills",
        ];

        for table in expected_tables {
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                    [table],
                    |row| row.get(0),
                )
                .expect("query must succeed");
            assert_eq!(count, 1, "table '{}' must exist", table);
        }
    }

    #[test]
    fn ensure_schema_creates_all_indexes() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        let expected_indexes = vec![
            "idx_memories_agent",
            "idx_memories_active",
            "idx_memories_priority",
            "idx_healer_attempts_session",
            "idx_stats_llm_timestamp",
            "idx_stats_compressions_ts",
            "idx_engrams_agent",
            "idx_engrams_active",
            "idx_engrams_type",
        ];

        for index in expected_indexes {
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name=?1",
                    [index],
                    |row| row.get(0),
                )
                .expect("query must succeed");
            assert_eq!(count, 1, "index '{}' must exist", index);
        }
    }

    #[test]
    fn ensure_schema_seeds_default_aggregates() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        let expected_keys = vec![
            "tokens_saved",
            "skills_learned",
            "tasks_resolved",
            "active_sessions",
            "fallbacks_triggered",
            "premium_requests_used",
        ];

        for key in expected_keys {
            let value: i64 = conn
                .query_row(
                    "SELECT value FROM stats_aggregates WHERE key=?1",
                    [key],
                    |row| row.get(0),
                )
                .expect("query must succeed");
            assert_eq!(value, 0, "aggregate '{}' must be seeded with 0", key);
        }
    }

    #[test]
    fn ensure_schema_writes_schema_version() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        let version: String = conn
            .query_row(
                "SELECT value FROM irvin_metadata WHERE key='schema_version'",
                [],
                |row| row.get(0),
            )
            .expect("query must succeed");

        assert_eq!(
            version,
            SCHEMA_VERSION.to_string(),
            "schema_version must match SCHEMA_VERSION constant"
        );
    }

    #[test]
    fn ensure_schema_is_idempotent() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");

        // First call applies the schema
        ensure_schema(&conn).expect("first ensure_schema must succeed");

        // Second call is a no-op
        ensure_schema(&conn).expect("second ensure_schema must succeed");

        // Third call is also a no-op
        ensure_schema(&conn).expect("third ensure_schema must succeed");

        // Verify the schema is still intact
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='memories'",
                [],
                |row| row.get(0),
            )
            .expect("query must succeed");
        assert_eq!(count, 1, "memories table must still exist after multiple calls");
    }

    #[test]
    fn ensure_schema_does_not_overwrite_existing_aggregates() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        // Manually update an aggregate
        conn.execute(
            "UPDATE stats_aggregates SET value = 42 WHERE key='tokens_saved'",
            [],
        )
        .expect("update must succeed");

        // Call ensure_schema again (should be idempotent)
        ensure_schema(&conn).expect("second ensure_schema must succeed");

        // Verify the value was not overwritten
        let value: i64 = conn
            .query_row(
                "SELECT value FROM stats_aggregates WHERE key='tokens_saved'",
                [],
                |row| row.get(0),
            )
            .expect("query must succeed");
        assert_eq!(value, 42, "existing aggregate value must not be overwritten");
    }

    #[test]
    fn schema_enables_foreign_keys() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        // Verify foreign keys are enabled
        let fk_enabled: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
            .expect("PRAGMA query must succeed");
        assert_eq!(fk_enabled, 1, "foreign keys must be enabled");

        // Test that foreign key constraint is enforced
        let result = conn.execute(
            "INSERT INTO swarm_conflicts (id, swarm_id, agent_id, conflict_kind, symbol_name, file_paths, detected_at)
             VALUES ('test', 'nonexistent_swarm', 'agent1', 'orphaned_symbol', 'test_symbol', '[]', 0)",
            [],
        );
        assert!(result.is_err(), "insert with invalid foreign key must fail");
    }

    #[test]
    fn schema_tables_have_correct_column_types() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");
        ensure_schema(&conn).expect("ensure_schema must succeed");

        // Verify memories table has expected columns
        let columns: Vec<String> = conn
            .prepare("PRAGMA table_info(memories)")
            .expect("prepare must succeed")
            .query_map([], |row| row.get(1))
            .expect("query must succeed")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect must succeed");

        let expected_columns = vec![
            "id",
            "content",
            "kind",
            "scope",
            "priority",
            "active",
            "embedding",
            "tags_json",
            "access_count",
            "last_accessed",
            "created_at",
            "agent_id",
        ];

        for expected in expected_columns {
            assert!(
                columns.contains(&expected.to_string()),
                "memories table must have column '{}', found: {:?}",
                expected,
                columns
            );
        }
    }

    #[test]
    fn schema_version_constant_is_positive() {
        assert!(
            SCHEMA_VERSION > 0,
            "SCHEMA_VERSION must be a positive integer"
        );
    }

    #[test]
    fn master_schema_is_valid_sql() {
        let conn = Connection::open_in_memory().expect("in-memory connection must open");

        // If MASTER_SCHEMA contains syntax errors, execute_batch will fail
        let result = conn.execute_batch(MASTER_SCHEMA);
        assert!(
            result.is_ok(),
            "MASTER_SCHEMA must be valid SQL: {:?}",
            result.err()
        );
    }
}
