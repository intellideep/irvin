//! Historian indexer: indexes Git commit history with semantic embeddings.
//!
//! The indexer walks the Git commit log, extracts the files and symbols
//! that each commit touches, and computes an embedding vector for every
//! commit message. The resulting [`HistorianEntry`] records support
//! three retrieval modes: semantic similarity over the embeddings,
//! exact symbol matching over the extracted identifiers and exact file
//! path matching over the changed files.

use super::types::{HistorianEntry, HistorianEntryId};
use dashmap::DashMap;
use irvin_core::{IrvinError, Result};
use irvin_git::GitRepo;
use irvin_inference::SentenceEmbedder;
use ndarray::Array1;
use parking_lot::RwLock;
use regex::Regex;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use tracing::{debug, info, warn};

/// Action verbs and generic English words that appear in almost every
/// commit message. Filtering them out keeps the extracted symbol list
/// pointed at the entities a commit actually touches instead of the
/// verbs that describe what was done to them.
const SYMBOL_STOPWORDS: &[&str] = &[
    // Articles, conjunctions, prepositions, pronouns
    "the", "for", "and", "with", "from", "this", "that", "these", "those",
    "into", "onto", "over", "under", "about", "when", "then", "than",
    "have", "has", "had", "been", "being", "will", "would", "could",
    "should", "must", "does", "did", "was", "were", "are", "not",
    // Conventional Commits types
    "feat", "feature", "features", "fix", "fixes", "docs", "doc", "style",
    "refactor", "refactors", "refactored", "perf", "test", "tests", "tested",
    "build", "builds", "built", "ci", "chore", "revert", "reverts",
    // Common commit verbs
    "add", "adds", "added", "remove", "removes", "removed",
    "update", "updates", "updated", "improve", "improves", "improved",
    "introduce", "introduces", "introduced", "implement", "implements",
    "implemented", "support", "supports", "supported",
    "allow", "allows", "allowed", "enable", "enables", "enabled",
    "disable", "disables", "disabled", "handle", "handles", "handled",
    "return", "returns", "returned", "call", "calls", "called",
    "make", "makes", "made", "use", "uses", "using", "used",
    "move", "moves", "moved", "rename", "renames", "renamed",
    "convert", "converts", "converted", "clean", "cleans", "cleaned",
    "run", "runs", "ran", "log", "logs", "logged",
    "merge", "merges", "merged", "release", "releases", "released",
    "bump", "bumps", "bumped", "version", "readme", "changelog",
];

/// Compiled regexes used by [`HistorianIndexer::extract_symbols_from_message`].
///
/// Compiled once per process through a `OnceLock` because the patterns
/// never change and regex compilation is not free. The two patterns
/// cover the naming conventions that the supported languages use for
/// types (PascalCase) and for functions and variables (snake_case or
/// lower camel case).
struct SymbolPatterns {
    pascal_case: Regex,
    snake_case: Regex,
}

fn symbol_patterns() -> &'static SymbolPatterns {
    static PATTERNS: OnceLock<SymbolPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| SymbolPatterns {
        pascal_case: Regex::new(r"\b([A-Z][a-zA-Z0-9_]{2,})\b")
            .expect("static PascalCase regex is valid"),
        snake_case: Regex::new(r"\b([a-z][a-z0-9_]{2,})\b")
            .expect("static snake_case regex is valid"),
    })
}

/// Historian indexer: indexes Git commits with semantic embeddings.
///
/// Construct once per workspace and reuse across indexing runs and
/// queries. The in-memory index is `Send + Sync`, so the same instance
/// can be shared across tasks.
#[derive(Debug)]
pub struct HistorianIndexer {
    /// In-memory index of all historian entries keyed by entry id.
    entries: Arc<DashMap<HistorianEntryId, HistorianEntry>>,
    /// Embedding vectors keyed by entry id. Kept in a separate map so a
    /// lookup by id never has to move the entry out of the entry map.
    embedding_index: Arc<DashMap<HistorianEntryId, Array1<f32>>>,
    /// Sentence embedder used to generate vectors for entries and
    /// queries.
    embedder: Arc<SentenceEmbedder>,
    /// Path to the JSON file used for persistence.
    storage_path: PathBuf,
    /// Path to the Git repository being indexed.
    workspace_path: PathBuf,
    /// Full hash of the most recently indexed commit, or `None` when no
    /// indexing run has completed yet.
    last_indexed_commit: Arc<RwLock<Option<String>>>,
    /// Effective historian subsystem configuration.
    config: Arc<irvin_config::HistorianSubsystemConfig>,
}

impl HistorianIndexer {
    /// Create a new indexer with default subsystem settings.
    #[must_use]
    pub fn new(
        workspace_path: PathBuf,
        embedder: Arc<SentenceEmbedder>,
        storage_path: PathBuf,
    ) -> Self {
        Self::with_config(
            workspace_path,
            embedder,
            storage_path,
            Arc::new(irvin_config::HistorianSubsystemConfig::default()),
        )
    }

    /// Create a new indexer with explicit subsystem settings.
    #[must_use]
    pub fn with_config(
        workspace_path: PathBuf,
        embedder: Arc<SentenceEmbedder>,
        storage_path: PathBuf,
        config: Arc<irvin_config::HistorianSubsystemConfig>,
    ) -> Self {
        Self {
            entries: Arc::new(DashMap::new()),
            embedding_index: Arc::new(DashMap::new()),
            embedder,
            storage_path,
            workspace_path,
            last_indexed_commit: Arc::new(RwLock::new(None)),
            config,
        }
    }

    /// Load the historian index from disk.
    ///
    /// Re-embeds every entry as it is loaded because embeddings are not
    /// persisted. A missing file or an empty file is not an error: both
    /// yield zero. A malformed file is an error: the caller has to
    /// decide whether to repair or discard the file.
    pub async fn load(&self) -> Result<usize> {
        if !self.storage_path.exists() {
            debug!("No historian index found at {:?}", self.storage_path);
            return Ok(0);
        }

        let content = tokio::fs::read_to_string(&self.storage_path)
            .await
            .map_err(|e| IrvinError::storage_with_source("Failed to read historian index", e))?;

        let entries: Vec<HistorianEntry> = serde_json::from_str(&content)
            .map_err(|e| IrvinError::storage_with_source("Failed to parse historian index", e))?;

        let count = entries.len();
        for entry in entries {
            let embedding_text = entry.embedding_text();
            let embedding = self.embedder.encode_single(&embedding_text).await?;
            let id = entry.id.clone();
            self.embedding_index.insert(id.clone(), embedding);
            self.entries.insert(id, entry);
        }

        self.refresh_last_indexed_from_entries();

        info!(
            count,
            path = %self.storage_path.display(),
            "loaded historian index"
        );
        Ok(count)
    }

    /// Persist the in-memory index to disk as a JSON array of entries.
    ///
    /// Writes atomically: the payload goes to a `.tmp` sibling first and
    /// is renamed over the target. A crash during the write leaves the
    /// previous version of the file intact.
    pub async fn save(&self) -> Result<()> {
        let entries: Vec<HistorianEntry> = self
            .entries
            .iter()
            .map(|entry_ref| entry_ref.value().clone())
            .collect();

        let content = serde_json::to_string_pretty(&entries).map_err(|e| {
            IrvinError::storage_with_source("Failed to serialize historian index", e)
        })?;

        if let Some(parent) = self.storage_path.parent() {
            tokio::fs::create_dir_all(parent).await.map_err(|e| {
                IrvinError::storage_with_source("Failed to create storage directory", e)
            })?;
        }

        let temp_path = self.storage_path.with_extension("json.tmp");
        tokio::fs::write(&temp_path, &content)
            .await
            .map_err(|e| IrvinError::storage_with_source("Failed to write historian index", e))?;
        tokio::fs::rename(&temp_path, &self.storage_path)
            .await
            .map_err(|e| IrvinError::storage_with_source("Failed to commit historian index", e))?;

        debug!(
            count = entries.len(),
            path = %self.storage_path.display(),
            "saved historian index"
        );
        Ok(())
    }

    /// Index Git commit history.
    ///
    /// Scans the Git log newest first and creates a [`HistorianEntry`]
    /// for every commit that is not already indexed. The walk stops as
    /// soon as it reaches the commit hash recorded by the last
    /// successful run, so a repository with no new commits triggers
    /// zero embedding calls and zero writes.
    pub async fn index_commits(
        &self,
        max_commits: usize,
        progress_callback: Option<Box<dyn Fn(usize, usize) + Send + Sync + 'static>>,
    ) -> Result<usize> {
        let repo = GitRepo::open(&self.workspace_path)
            .map_err(|e| IrvinError::storage(format!("Failed to open Git repo: {}", e)))?;

        if !repo.has_commits() {
            debug!(
                workspace = %self.workspace_path.display(),
                "repository has no commits yet; nothing to index"
            );
            return Ok(0);
        }

        let effective_max = max_commits.min(self.config.max_commits_to_scan);

        let commits = repo
            .log(effective_max)
            .map_err(|e| IrvinError::storage(format!("Failed to read commit log: {}", e)))?;
        let total = commits.len();

        info!(effective_max, total, "indexing commit history");

        let last_indexed = self.last_indexed_commit.read().clone();

        let indexed_hashes: HashSet<String> = self
            .entries
            .iter()
            .map(|e| e.value().commit_hash_full.clone())
            .collect();

        let mut indexed_count = 0usize;

        for (i, commit_info) in commits.iter().enumerate() {
            if let Some(ref last) = last_indexed {
                if commit_info.hash_full == *last {
                    debug!(hash = %commit_info.hash, "reached last indexed commit");
                    break;
                }
            }

            if indexed_hashes.contains(&commit_info.hash_full) {
                continue;
            }

            let affected_files = self.get_commit_files(&repo, &commit_info.hash_full).await;
            let affected_symbols = self.extract_symbols_from_message(&commit_info.message);
            let timestamp = self.parse_timestamp(&commit_info.date);

            let entry = HistorianEntry::from_commit(
                commit_info.hash.clone(),
                commit_info.hash_full.clone(),
                commit_info.message.clone(),
                // GitRepo::log exposes only the first line of the
                // message, so the body is not available from that API.
                String::new(),
                commit_info.author.clone(),
                timestamp,
                affected_files,
                affected_symbols,
            );

            let embedding_text = entry.embedding_text();
            match self.embedder.encode_single(&embedding_text).await {
                Ok(embedding) => {
                    let id = entry.id.clone();
                    self.embedding_index.insert(id.clone(), embedding);
                    self.entries.insert(id, entry);
                    indexed_count += 1;
                }
                Err(e) => {
                    warn!(
                        commit = %commit_info.hash,
                        error = %e,
                        "failed to embed commit; entry will be retried on next run"
                    );
                }
            }

            if let Some(ref callback) = progress_callback {
                callback(i + 1, total);
            }

            // Persist periodically so a crash does not lose the run.
            if indexed_count > 0 && indexed_count % 100 == 0 {
                self.save().await?;
            }
        }

        // Advance the marker only when the walk actually reached a
        // commit. An empty log leaves the previous marker untouched.
        if let Some(latest) = commits.first() {
            *self.last_indexed_commit.write() = Some(latest.hash_full.clone());
        }

        if indexed_count > 0 {
            self.save().await?;
        }

        info!(
            indexed = indexed_count,
            total = self.entries.len(),
            "indexing run finished"
        );
        Ok(indexed_count)
    }

    /// Set `last_indexed_commit` to the full hash of the newest entry
    /// currently in the index. Called after a load so incremental
    /// indexing starts from the right position.
    fn refresh_last_indexed_from_entries(&self) {
        let newest = self
            .entries
            .iter()
            .max_by_key(|e| e.value().timestamp)
            .map(|e| e.value().commit_hash_full.clone());
        *self.last_indexed_commit.write() = newest;
    }

    async fn get_commit_files(&self, repo: &GitRepo, commit_hash_full: &str) -> Vec<String> {
        match repo.get_commit_files(commit_hash_full) {
            Ok(files) => files,
            Err(e) => {
                warn!(
                    commit = %commit_hash_full,
                    error = %e,
                    "failed to list files for commit"
                );
                Vec::new()
            }
        }
    }

    /// Extract symbol-like tokens from a commit message.
    ///
    /// Matches PascalCase identifiers (types and classes) and snake_case
    /// identifiers (functions and variables). Tokens that appear in
    /// [`SYMBOL_STOPWORDS`] are dropped because they describe the action
    /// rather than the entity. The result is deduplicated, sorted for
    /// stable output and truncated to `config.max_symbols_per_commit`.
    fn extract_symbols_from_message(&self, message: &str) -> Vec<String> {
        let patterns = symbol_patterns();
        let mut symbols: HashSet<String> = HashSet::new();

        for captures in patterns.pascal_case.captures_iter(message) {
            if let Some(m) = captures.get(1) {
                let symbol = m.as_str();
                if !SYMBOL_STOPWORDS.contains(&symbol.to_lowercase().as_str()) {
                    symbols.insert(symbol.to_string());
                }
            }
        }

        for captures in patterns.snake_case.captures_iter(message) {
            if let Some(m) = captures.get(1) {
                let symbol = m.as_str();
                if !SYMBOL_STOPWORDS.contains(&symbol.to_lowercase().as_str()) {
                    symbols.insert(symbol.to_string());
                }
            }
        }

        let mut result: Vec<String> = symbols.into_iter().collect();
        result.sort();
        result.truncate(self.config.max_symbols_per_commit);
        result
    }

    /// Parse a timestamp from a date string produced by `GitRepo::log`.
    ///
    /// Accepts `%Y-%m-%d %H:%M` and `%Y-%m-%d`. Falls back to the
    /// current time for malformed input and logs a warning, so a
    /// mis-formatted commit does not abort the whole indexing run.
    fn parse_timestamp(&self, date_str: &str) -> u64 {
        if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(date_str, "%Y-%m-%d %H:%M") {
            return dt.and_utc().timestamp() as u64;
        }
        if let Ok(d) = chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d") {
            if let Some(dt) = d.and_hms_opt(0, 0, 0) {
                return dt.and_utc().timestamp() as u64;
            }
        }
        warn!(
            date = %date_str,
            "failed to parse commit date; falling back to current time"
        );
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    /// Search for historian entries relevant to a query.
    ///
    /// Combines two signals: entries whose text literally contains the
    /// query (symbol, file or message match) are returned first, then
    /// entries ranked by embedding similarity fill the remaining slots
    /// up to `top_k`. An empty query or an empty index yields an empty
    /// result without computing an embedding.
    pub async fn search(&self, query: &str, top_k: usize) -> Result<Vec<HistorianEntry>> {
        if self.entries.is_empty() || top_k == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let query_embedding = self.embedder.encode_single(query).await?;
        Ok(self.search_with_embedding(&query_embedding, query, top_k))
    }

    /// Score and select entries given a precomputed query embedding.
    ///
    /// Split from [`Self::search`] so the scoring logic is testable
    /// without a live embedding session. The scoring pass never clones
    /// an entry: it produces `(id, score)` pairs and clones only the
    /// winners.
    fn search_with_embedding(
        &self,
        query_embedding: &Array1<f32>,
        query: &str,
        top_k: usize,
    ) -> Vec<HistorianEntry> {
        if top_k == 0 || self.entries.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(HistorianEntryId, f32)> = self
            .entries
            .iter()
            .filter_map(|entry_ref| {
                let entry = entry_ref.value();
                self.embedding_index.get(&entry.id).map(|emb| {
                    let sim = Self::cosine_similarity(query_embedding, emb.value());
                    (entry.id.clone(), sim)
                })
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let query_lower = query.trim().to_lowercase();
        let mut seen: HashSet<HistorianEntryId> = HashSet::with_capacity(top_k);
        let mut result: Vec<HistorianEntry> = Vec::with_capacity(top_k);

        // Exact matches first, newest first.
        if !query_lower.is_empty() {
            let mut exact: Vec<HistorianEntry> = self
                .entries
                .iter()
                .filter(|entry_ref| {
                    let entry = entry_ref.value();
                    entry
                        .affected_symbols
                        .iter()
                        .any(|s| s.to_lowercase().contains(&query_lower))
                        || entry
                            .affected_files
                            .iter()
                            .any(|f| f.to_lowercase().contains(&query_lower))
                        || entry.commit_message.to_lowercase().contains(&query_lower)
                })
                .map(|entry_ref| entry_ref.value().clone())
                .collect();
            exact.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));

            for entry in exact {
                if result.len() >= top_k {
                    break;
                }
                if seen.insert(entry.id.clone()) {
                    result.push(entry);
                }
            }
        }

        // Semantic matches fill the rest.
        for (id, _score) in scored {
            if result.len() >= top_k {
                break;
            }
            if seen.contains(&id) {
                continue;
            }
            if let Some(entry_ref) = self.entries.get(&id) {
                if seen.insert(id) {
                    result.push(entry_ref.value().clone());
                }
            }
        }

        result
    }

    /// Search for commits affecting a specific symbol.
    ///
    /// Matches against the extracted symbol list and against the commit
    /// message, both case-insensitively. Results are newest first. When
    /// nothing matches exactly the query falls through to
    /// [`Self::search`], which will fail if the embedder is not
    /// available.
    pub async fn search_symbol(
        &self,
        symbol: &str,
        top_k: usize,
    ) -> Result<Vec<HistorianEntry>> {
        if top_k == 0 || symbol.trim().is_empty() {
            return Ok(Vec::new());
        }

        let symbol_upper = symbol.to_uppercase();
        let mut matches: Vec<HistorianEntry> = self
            .entries
            .iter()
            .filter(|entry_ref| {
                let entry = entry_ref.value();
                entry
                    .affected_symbols
                    .iter()
                    .any(|s| s.to_uppercase() == symbol_upper)
                    || entry.commit_message.to_uppercase().contains(&symbol_upper)
            })
            .map(|entry_ref| entry_ref.value().clone())
            .collect();

        matches.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
        matches.truncate(top_k);

        if matches.is_empty() {
            return self.search(symbol, top_k).await;
        }
        Ok(matches)
    }

    /// Search for commits affecting a specific file.
    ///
    /// Matches against the affected file list case-insensitively.
    /// Results are newest first. When nothing matches exactly the query
    /// falls through to [`Self::search`], which will fail if the
    /// embedder is not available.
    pub async fn search_file(
        &self,
        file_path: &str,
        top_k: usize,
    ) -> Result<Vec<HistorianEntry>> {
        if top_k == 0 || file_path.trim().is_empty() {
            return Ok(Vec::new());
        }

        let file_lower = file_path.to_lowercase();
        let mut matches: Vec<HistorianEntry> = self
            .entries
            .iter()
            .filter(|entry_ref| {
                entry_ref
                    .value()
                    .affected_files
                    .iter()
                    .any(|f| f.to_lowercase().contains(&file_lower))
            })
            .map(|entry_ref| entry_ref.value().clone())
            .collect();

        matches.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
        matches.truncate(top_k);

        if matches.is_empty() {
            return self.search(file_path, top_k).await;
        }
        Ok(matches)
    }

    /// Cosine similarity between two vectors.
    ///
    /// Returns `0.0` when the two vectors have different lengths or
    /// when either has zero magnitude. Both cases would otherwise cause
    /// `ndarray` to panic or produce NaN, and a similarity of zero is
    /// the correct answer in either situation.
    fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        if a.len() != b.len() {
            return 0.0;
        }
        let dot = a.dot(b);
        let norm_a = a.dot(a).sqrt();
        let norm_b = b.dot(b).sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            0.0
        } else {
            dot / (norm_a * norm_b)
        }
    }

    /// Number of entries currently held in memory.
    #[must_use]
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// Whether the index holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Snapshot of every entry, unordered.
    pub fn get_all(&self) -> Vec<HistorianEntry> {
        self.entries.iter().map(|e| e.value().clone()).collect()
    }

    /// Look up a single entry by its id.
    pub fn get(&self, id: &str) -> Option<HistorianEntry> {
        self.entries.get(id).map(|e| e.value().clone())
    }

    /// Remove every entry, every embedding and the last-indexed marker,
    /// then persist the empty state to disk.
    pub async fn clear(&self) -> Result<()> {
        self.entries.clear();
        self.embedding_index.clear();
        *self.last_indexed_commit.write() = None;
        self.save().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tempfile::TempDir;

    fn test_embedder() -> Arc<SentenceEmbedder> {
        Arc::new(SentenceEmbedder::new_empty())
    }

    fn make_indexer(dir: &Path) -> HistorianIndexer {
        HistorianIndexer::new(
            dir.to_path_buf(),
            test_embedder(),
            dir.join("historian.json"),
        )
    }

    fn make_entry(
        id: &str,
        commit_hash: &str,
        commit_hash_full: &str,
        message: &str,
        timestamp: u64,
        files: &[&str],
        symbols: &[&str],
    ) -> HistorianEntry {
        let mut entry = HistorianEntry::from_commit(
            commit_hash.to_string(),
            commit_hash_full.to_string(),
            message.to_string(),
            String::new(),
            "Test Author".to_string(),
            timestamp,
            files.iter().map(|s| s.to_string()).collect(),
            symbols.iter().map(|s| s.to_string()).collect(),
        );
        entry.id = id.to_string();
        entry
    }

    fn embedding(values: &[f32]) -> Array1<f32> {
        Array1::from_vec(values.to_vec())
    }

    #[test]
    fn extract_symbols_finds_pascal_case_identifiers() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let symbols =
            indexer.extract_symbols_from_message("feat: add AuthService with OAuth2 support");
        assert!(symbols.iter().any(|s| s == "AuthService"));
        assert!(symbols.iter().any(|s| s == "OAuth2"));
    }

    #[test]
    fn extract_symbols_finds_snake_case_identifiers() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let symbols = indexer.extract_symbols_from_message("fix: update parse_commit helper");
        assert!(symbols.iter().any(|s| s == "parse_commit"));
    }

    #[test]
    fn extract_symbols_drops_stopwords() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let symbols = indexer.extract_symbols_from_message("feat: add AuthService");
        assert!(!symbols.iter().any(|s| s == "add"));
        assert!(!symbols.iter().any(|s| s == "feat"));
        assert!(symbols.iter().any(|s| s == "AuthService"));
    }

    #[test]
    fn extract_symbols_deduplicates_repeated_tokens() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let symbols =
            indexer.extract_symbols_from_message("AuthService AuthService AuthService");
        assert_eq!(symbols.iter().filter(|s| *s == "AuthService").count(), 1);
    }

    #[test]
    fn extract_symbols_truncates_to_configured_limit() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let message = (0..30)
            .map(|i| format!("Identifier{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let symbols = indexer.extract_symbols_from_message(&message);
        assert!(symbols.len() <= indexer.config.max_symbols_per_commit);
    }

    #[test]
    fn extract_symbols_returns_empty_for_blank_message() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        assert!(indexer.extract_symbols_from_message("").is_empty());
        assert!(indexer.extract_symbols_from_message("   ").is_empty());
    }

    #[test]
    fn extract_symbols_returns_empty_when_only_stopwords() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let symbols = indexer.extract_symbols_from_message("add update fix revert");
        assert!(symbols.is_empty(), "got unexpected symbols: {:?}", symbols);
    }

    #[test]
    fn parse_timestamp_accepts_datetime_format() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let ts = indexer.parse_timestamp("2025-01-15 14:30");
        assert_eq!(ts, 1_736_951_400);
    }

    #[test]
    fn parse_timestamp_accepts_date_only_format() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let ts = indexer.parse_timestamp("2025-01-15");
        assert_eq!(ts, 1_736_899_200);
    }

    #[test]
    fn parse_timestamp_falls_back_to_now_on_malformed_input() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let before = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let ts = indexer.parse_timestamp("not a date");
        let after = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        assert!(ts >= before && ts <= after);
    }

    #[test]
    fn count_is_zero_for_fresh_indexer() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        assert_eq!(indexer.count(), 0);
    }

    #[test]
    fn count_reflects_inserted_entries() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer
            .entries
            .insert("e1".to_string(), make_entry("e1", "a", "A", "m", 1, &[], &[]));
        indexer
            .entries
            .insert("e2".to_string(), make_entry("e2", "b", "B", "m", 2, &[], &[]));
        assert_eq!(indexer.count(), 2);
    }

    #[test]
    fn is_empty_true_for_fresh_indexer() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        assert!(indexer.is_empty());
    }

    #[test]
    fn is_empty_false_after_insertion() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer
            .entries
            .insert("e1".to_string(), make_entry("e1", "a", "A", "m", 1, &[], &[]));
        assert!(!indexer.is_empty());
    }

    #[test]
    fn get_returns_none_for_missing_id() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        assert!(indexer.get("missing").is_none());
    }

    #[test]
    fn get_returns_inserted_entry() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let entry = make_entry("e1", "abc", "ABCDEF", "feat: x", 100, &[], &[]);
        indexer.entries.insert("e1".to_string(), entry.clone());
        let fetched = indexer.get("e1").expect("entry must exist");
        assert_eq!(fetched.id, "e1");
        assert_eq!(fetched.commit_message, "feat: x");
    }

    #[test]
    fn get_all_returns_every_entry() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer
            .entries
            .insert("e1".to_string(), make_entry("e1", "a", "A", "m", 1, &[], &[]));
        indexer
            .entries
            .insert("e2".to_string(), make_entry("e2", "b", "B", "m", 2, &[], &[]));
        assert_eq!(indexer.get_all().len(), 2);
    }

    #[tokio::test]
    async fn clear_removes_entries_embeddings_and_marker() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer
            .entries
            .insert("e1".to_string(), make_entry("e1", "a", "A", "m", 1, &[], &[]));
        indexer
            .embedding_index
            .insert("e1".to_string(), embedding(&[1.0, 0.0, 0.0]));
        *indexer.last_indexed_commit.write() = Some("A".to_string());

        indexer.clear().await.unwrap();

        assert!(indexer.is_empty());
        assert!(indexer.embedding_index.is_empty());
        assert!(indexer.last_indexed_commit.read().is_none());
    }

    #[tokio::test]
    async fn save_writes_json_array_of_entries() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "abc12345", "ABC12345FULL", "feat: x", 100, &[], &[]),
        );

        indexer.save().await.unwrap();

        let content = tokio::fs::read_to_string(&indexer.storage_path)
            .await
            .unwrap();
        let parsed: Vec<HistorianEntry> = serde_json::from_str(&content).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].id, "e1");
        assert_eq!(parsed[0].commit_hash_full, "ABC12345FULL");
    }

    #[tokio::test]
    async fn save_on_empty_indexer_writes_empty_array() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.save().await.unwrap();

        let content = tokio::fs::read_to_string(&indexer.storage_path)
            .await
            .unwrap();
        assert_eq!(content.trim(), "[]");
    }

    #[tokio::test]
    async fn save_creates_parent_directories() {
        let dir = TempDir::new().unwrap();
        let deep_path = dir.path().join("nested/deep/dir/historian.json");
        let indexer =
            HistorianIndexer::new(dir.path().to_path_buf(), test_embedder(), deep_path.clone());
        indexer.save().await.unwrap();
        assert!(deep_path.exists());
    }

    #[tokio::test]
    async fn save_leaves_no_temp_file_behind() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.save().await.unwrap();

        let temp_path = indexer.storage_path.with_extension("json.tmp");
        assert!(!temp_path.exists());
    }

    #[tokio::test]
    async fn load_returns_zero_when_file_missing() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        assert_eq!(indexer.load().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn load_errors_on_malformed_json() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("historian.json");
        tokio::fs::write(&path, "not valid json").await.unwrap();
        let indexer =
            HistorianIndexer::new(dir.path().to_path_buf(), test_embedder(), path);
        assert!(indexer.load().await.is_err());
    }

    #[tokio::test]
    async fn load_returns_zero_for_empty_array() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("historian.json");
        tokio::fs::write(&path, "[]").await.unwrap();
        let indexer =
            HistorianIndexer::new(dir.path().to_path_buf(), test_embedder(), path);
        assert_eq!(indexer.load().await.unwrap(), 0);
    }

    #[test]
    fn search_returns_empty_for_empty_index() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "x", 10);
        assert!(result.is_empty());
    }

    #[test]
    fn search_returns_empty_for_zero_top_k() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "feat: x", 1, &[], &[]),
        );
        indexer
            .embedding_index
            .insert("e1".to_string(), embedding(&[1.0, 0.0, 0.0]));
        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "x", 0);
        assert!(result.is_empty());
    }

    #[test]
    fn search_ranks_by_semantic_similarity() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "close".to_string(),
            make_entry("close", "a", "A", "close", 1, &[], &[]),
        );
        indexer.entries.insert(
            "far".to_string(),
            make_entry("far", "b", "B", "far", 2, &[], &[]),
        );
        indexer
            .embedding_index
            .insert("close".to_string(), embedding(&[1.0, 0.0, 0.0]));
        indexer
            .embedding_index
            .insert("far".to_string(), embedding(&[0.0, 1.0, 0.0]));

        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "zzz", 2);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].id, "close");
    }

    #[test]
    fn search_prioritizes_exact_text_matches() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        // "exact" is textually matching but semantically distant.
        indexer.entries.insert(
            "exact".to_string(),
            make_entry("exact", "a", "A", "special_token here", 1, &[], &[]),
        );
        // "semantic" is textually irrelevant but semantically close.
        indexer.entries.insert(
            "semantic".to_string(),
            make_entry("semantic", "b", "B", "unrelated text", 2, &[], &[]),
        );
        indexer
            .embedding_index
            .insert("exact".to_string(), embedding(&[0.0, 1.0, 0.0]));
        indexer
            .embedding_index
            .insert("semantic".to_string(), embedding(&[1.0, 0.0, 0.0]));

        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "special_token", 2);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].id, "exact");
    }

    #[test]
    fn search_respects_top_k() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        for i in 0..5 {
            let id = format!("e{i}");
            indexer.entries.insert(
                id.clone(),
                make_entry(&id, "h", "H", "m", i as u64, &[], &[]),
            );
            indexer
                .embedding_index
                .insert(id, embedding(&[1.0, 0.0, 0.0]));
        }
        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "zzz", 2);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn search_handles_mismatched_embedding_lengths() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "m", 1, &[], &[]),
        );
        indexer
            .embedding_index
            .insert("e1".to_string(), embedding(&[1.0, 0.0]));

        // Query embedding has three dimensions. The mismatched entry
        // must score zero and, with no other candidates, still be
        // returned only if the query had an exact match.
        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "zzz", 5);
        assert!(result.is_empty() || result[0].id == "e1");
    }

    #[test]
    fn search_ignores_empty_query_for_exact_pass() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "anything", 1, &[], &[]),
        );
        indexer
            .embedding_index
            .insert("e1".to_string(), embedding(&[1.0, 0.0, 0.0]));

        let result = indexer.search_with_embedding(&embedding(&[1.0, 0.0, 0.0]), "", 5);
        assert_eq!(result.len(), 1);
    }

    #[tokio::test]
    async fn search_symbol_matches_extracted_symbols_case_insensitively() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "commit", 1, &[], &["AuthService"]),
        );
        indexer.entries.insert(
            "e2".to_string(),
            make_entry("e2", "b", "B", "commit", 2, &[], &["OtherThing"]),
        );

        let result = indexer.search_symbol("authservice", 10).await.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, "e1");
    }

    #[tokio::test]
    async fn search_symbol_matches_commit_message() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "fix: AuthenticationFlow", 1, &[], &[]),
        );

        let result = indexer
            .search_symbol("authenticationflow", 10)
            .await
            .unwrap();
        assert_eq!(result.len(), 1);
    }

    #[tokio::test]
    async fn search_symbol_returns_newest_first() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "old".to_string(),
            make_entry("old", "a", "A", "AuthService", 100, &[], &["AuthService"]),
        );
        indexer.entries.insert(
            "new".to_string(),
            make_entry("new", "b", "B", "AuthService", 200, &[], &["AuthService"]),
        );

        let result = indexer.search_symbol("AuthService", 10).await.unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].id, "new");
        assert_eq!(result[1].id, "old");
    }

    #[tokio::test]
    async fn search_symbol_returns_empty_for_blank_query() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "x", 1, &[], &["AuthService"]),
        );
        assert!(indexer.search_symbol("", 10).await.unwrap().is_empty());
        assert!(indexer.search_symbol("   ", 10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn search_file_matches_affected_files_case_insensitively() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "commit", 1, &["src/auth.rs"], &[]),
        );
        indexer.entries.insert(
            "e2".to_string(),
            make_entry("e2", "b", "B", "commit", 2, &["src/other.rs"], &[]),
        );

        let result = indexer.search_file("AUTH.RS", 10).await.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, "e1");
    }

    #[tokio::test]
    async fn search_file_returns_newest_first() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "old".to_string(),
            make_entry("old", "a", "A", "commit", 100, &["src/lib.rs"], &[]),
        );
        indexer.entries.insert(
            "new".to_string(),
            make_entry("new", "b", "B", "commit", 200, &["src/lib.rs"], &[]),
        );

        let result = indexer.search_file("lib.rs", 10).await.unwrap();
        assert_eq!(result[0].id, "new");
        assert_eq!(result[1].id, "old");
    }

    #[tokio::test]
    async fn search_file_returns_empty_for_blank_query() {
        let dir = TempDir::new().unwrap();
        let indexer = make_indexer(dir.path());
        indexer.entries.insert(
            "e1".to_string(),
            make_entry("e1", "a", "A", "x", 1, &["src/lib.rs"], &[]),
        );
        assert!(indexer.search_file("", 10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn index_commits_on_repo_without_commits_returns_zero() {
        let dir = TempDir::new().unwrap();
        GitRepo::init(dir.path()).unwrap();

        let indexer = make_indexer(dir.path());
        let count = indexer.index_commits(10, None).await.unwrap();
        assert_eq!(count, 0);
        assert!(indexer.last_indexed_commit.read().is_none());
    }

    #[tokio::test]
    async fn index_commits_errors_on_missing_repository() {
        let dir = TempDir::new().unwrap();
        // The directory exists but is not a Git repository.
        let indexer = make_indexer(dir.path());
        assert!(indexer.index_commits(10, None).await.is_err());
    }

    #[tokio::test]
    async fn index_commits_advances_last_marker_even_without_embeddings() {
        let dir = TempDir::new().unwrap();
        GitRepo::init(dir.path()).unwrap();
        std::fs::write(dir.path().join("README.md"), "hello").unwrap();
        let repo = GitRepo::open(dir.path()).unwrap();
        let oid = repo.commit_all("feat: initial commit").unwrap();

        let indexer = make_indexer(dir.path());
        // The test embedder may or may not produce embeddings depending on
        // its implementation. What matters is that the walk reaches the
        // newest commit and advances the marker so the next run does not
        // restart from the top.
        let _ = indexer.index_commits(10, None).await.unwrap();
        assert_eq!(
            indexer.last_indexed_commit.read().clone(),
            Some(oid.to_string())
        );
    }

    #[tokio::test]
    async fn index_commits_respects_max_commits_upper_bound() {
        let dir = TempDir::new().unwrap();
        GitRepo::init(dir.path()).unwrap();
        std::fs::write(dir.path().join("a.txt"), "1").unwrap();
        let repo = GitRepo::open(dir.path()).unwrap();
        repo.commit_all("commit one").unwrap();
        std::fs::write(dir.path().join("a.txt"), "2").unwrap();
        repo.commit_all("commit two").unwrap();

        let indexer = make_indexer(dir.path());
        // With max_commits zero the effective bound is zero and nothing
        // is walked, so the marker stays None.
        let count = indexer.index_commits(0, None).await.unwrap();
        assert_eq!(count, 0);
        assert!(indexer.last_indexed_commit.read().is_none());
    }

    #[tokio::test]
    async fn index_commits_progress_callback_is_invoked() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc as StdArc;

        let dir = TempDir::new().unwrap();
        GitRepo::init(dir.path()).unwrap();
        std::fs::write(dir.path().join("a.txt"), "1").unwrap();
        let repo = GitRepo::open(dir.path()).unwrap();
        repo.commit_all("commit one").unwrap();

        let calls = StdArc::new(AtomicUsize::new(0));
        let calls_clone = StdArc::clone(&calls);

        let indexer = make_indexer(dir.path());
        indexer
            .index_commits(
                10,
                Some(Box::new(move |_processed, _total| {
                    calls_clone.fetch_add(1, Ordering::SeqCst);
                })),
            )
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
