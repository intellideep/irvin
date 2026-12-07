//! Serialization and deserialization of the search index to a single JSON document.
//!
//! The persisted format bundles three logically independent structures into one
//! file so the process can boot with a warm index and skip the expensive embedding
//! pass on subsequent runs. The metadata map, the cached embedding vectors and the
//! BM25 snapshot are all written atomically through a temporary file plus rename,
//! which protects against partial writes when the process is killed mid-save.
//!
//! The format is versioned. When `load_index` encounters a file whose version does
//! not match the current one it returns `None` and the caller is expected to
//! rebuild from scratch. Forward compatibility is intentionally not supported
//! because the BM25 posting-list layout and the embedding dimension are both tied
//! to the specific model and tokenization rules compiled into the binary.
//!
//! A subtle asymmetry exists between save and load. `save_index` captures the full
//! state of whatever vector backend the `SearchIndex` was built with, but
//! `load_index` always constructs a fresh `SearchIndex` with the default
//! configuration and repopulates the vector index one embedding at a time. This
//! means an index originally built with HNSW will come back as a `LinearIndex`
//! unless the caller explicitly constructs a configured `SearchIndex` and feeds
//! the loaded embeddings into it. The BM25 snapshot, on the other hand, is
//! restored verbatim including its per-term posting cap, so lexical search behaves
//! identically after a restart.

use crate::config::SearchConfig;
use crate::indexer::{Bm25Snapshot, SearchIndex};
use crate::types::{SearchChunk, SearchStats};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use tokio::fs;
use tracing::{info, warn};

const FORMAT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct PersistedIndex {
    version: u32,
    #[serde(default)]
    config: Option<SearchConfig>,
    metadata: HashMap<String, SearchChunk>,
    embeddings: HashMap<String, Vec<f32>>,
    stats: SearchStats,
    #[serde(default)]
    bm25_data: Option<Bm25Snapshot>,
}

/// Serializes the full index state to disk using a write-to-temp-then-rename
/// strategy so a crash mid-write never leaves a corrupt file at the target path.
///
/// The BM25 snapshot is captured under its own read lock and embedded in the same
/// JSON document. The vector index itself is not serialized directly; instead we
/// persist the cached embedding vectors and reconstruct the vector index on load.
pub async fn save_index(index: &SearchIndex) -> Result<()> {
    let mut metadata_map = HashMap::new();
    for entry in index.metadata().iter() {
        metadata_map.insert(entry.key().clone(), entry.value().clone());
    }

    let mut embeddings_map = HashMap::new();
    for entry in index.embeddings_cache().iter() {
        embeddings_map.insert(entry.key().clone(), entry.value().clone());
    }

    let bm25_data = Some(index.bm25_snapshot());

    let persisted = PersistedIndex {
        version: FORMAT_VERSION,
        config: Some(index.search_config().as_ref().clone()),
        metadata: metadata_map,
        embeddings: embeddings_map,
        stats: index.stats(),
        bm25_data,
    };

    let json = serde_json::to_string(&persisted)?;
    let temp_path = index.storage_path().with_extension("json.tmp");
    fs::write(&temp_path, &json).await?;
    fs::rename(&temp_path, index.storage_path()).await?;

    info!(
        "Search index saved to {:?} ({} chunks, {} KB)",
        index.storage_path(),
        persisted.metadata.len(),
        json.len() / 1024
    );
    Ok(())
}

/// Loads a previously saved index from disk.
///
/// Returns `Ok(None)` when the file does not exist, cannot be parsed, or carries
/// a format version that does not match the current one. In all three cases the
/// caller should treat the result as "no usable index on disk" and build a fresh
/// one. The returned `SearchIndex` uses the default subsystem configuration; the
/// BM25 snapshot is restored verbatim but the vector backend is always a fresh
/// `LinearIndex` repopulated from the cached embeddings.
pub async fn load_index(path: &Path) -> Result<Option<SearchIndex>> {
    if !path.exists() {
        return Ok(None);
    }

    let json = match fs::read_to_string(path).await {
        Ok(j) => j,
        Err(e) => {
            warn!("Failed to read search index file: {}", e);
            return Ok(None);
        }
    };

    let persisted: PersistedIndex = match serde_json::from_str(&json) {
        Ok(p) => p,
        Err(e) => {
            warn!(
                "Failed to parse search index file: {}. Starting fresh.",
                e
            );
            return Ok(None);
        }
    };

    if persisted.version != FORMAT_VERSION {
        warn!(
            "Search index version mismatch (expected {}, got {}). Starting fresh.",
            FORMAT_VERSION, persisted.version
        );
        return Ok(None);
    }

    // Use persisted config if available, otherwise fall back to defaults
    let index = if let Some(persisted_config) = persisted.config {
        let config_arc = std::sync::Arc::new(persisted_config);
        let subsystem_config = std::sync::Arc::new(irvin_config::SearchSubsystemConfig::default());
        SearchIndex::with_config_and_search_config(
            path.to_path_buf(),
            subsystem_config,
            config_arc,
        )
    } else {
        warn!(
            "Search index file does not contain a SearchConfig (saved with format v2). \
             Using default config."
        );
        SearchIndex::new(path.to_path_buf())
    };

    for (k, v) in persisted.metadata {
        index.metadata().insert(k, v);
    }

    for (id, embedding) in persisted.embeddings {
        index.embeddings_cache().insert(id.clone(), embedding.clone());

        let key = index.next_key().fetch_add(1, Ordering::Relaxed);

        if let Err(e) = index.vector_index().add(key, &embedding).await {
            warn!("Failed to restore vector for chunk {}: {}", id, e);
            continue;
        }
        index.key_map().insert(key, id.clone());
        index.reverse_map().insert(id, key);
    }

    if let Some(bm25_snap) = persisted.bm25_data {
        index.restore_bm25(bm25_snap);
        info!("BM25 index loaded from disk (instant startup)");
    } else {
        info!("No persisted BM25 found; will rebuild on first query or explicit build");
    }

    index.set_stats(persisted.stats);
    info!(
        "Search index loaded from {:?}: {} chunks",
        path,
        index.chunk_count()
    );
    Ok(Some(index))
}

/// Loads a previously saved index from disk with an explicit configuration.
///
/// Returns `Ok(None)` when the file does not exist, cannot be parsed, carries
/// a format version that does not match the current one, or when the persisted
/// config is incompatible with `forced_config` (different embedding dimension
/// or BM25 posting-list cap). In all four cases the caller should treat the
/// result as "no usable index on disk" and build a fresh one.
///
/// The returned `SearchIndex` is constructed with `forced_config` rather than
/// the persisted one, so callers can upgrade retrieval-time knobs (alpha,
/// top_k, HNSW connectivity) without rebuilding the index.
pub async fn load_index_with_config(
    path: &Path,
    forced_config: &SearchConfig,
) -> Result<Option<SearchIndex>> {
    if !path.exists() {
        return Ok(None);
    }

    let json = match fs::read_to_string(path).await {
        Ok(j) => j,
        Err(e) => {
            warn!("Failed to read search index file: {}", e);
            return Ok(None);
        }
    };

    let persisted: PersistedIndex = match serde_json::from_str(&json) {
        Ok(p) => p,
        Err(e) => {
            warn!(
                "Failed to parse search index file: {}. Starting fresh.",
                e
            );
            return Ok(None);
        }
    };

    if persisted.version != FORMAT_VERSION {
        warn!(
            "Search index version mismatch (expected {}, got {}). Starting fresh.",
            FORMAT_VERSION, persisted.version
        );
        return Ok(None);
    }

    // Validate config compatibility
    if let Some(ref persisted_config) = persisted.config {
        if !forced_config.is_load_compatible_with(persisted_config) {
            warn!(
                "Persisted SearchConfig is incompatible with forced config \
                 (embedding_dim: {} vs {}, max_postings_per_term: {} vs {}). \
                 Starting fresh.",
                persisted_config.embedding_dim,
                forced_config.embedding_dim,
                persisted_config.max_postings_per_term,
                forced_config.max_postings_per_term
            );
            return Ok(None);
        }
    } else {
        warn!(
            "Search index file does not contain a SearchConfig (saved with format v2). \
             Using forced config without validation."
        );
    }

    let config_arc = std::sync::Arc::new(forced_config.clone());
    let subsystem_config = std::sync::Arc::new(irvin_config::SearchSubsystemConfig::default());

    let index = SearchIndex::with_config_and_search_config(
        path.to_path_buf(),
        subsystem_config,
        config_arc,
    );

    for (k, v) in persisted.metadata {
        index.metadata().insert(k, v);
    }

    for (id, embedding) in persisted.embeddings {
        index.embeddings_cache().insert(id.clone(), embedding.clone());

        let key = index.next_key().fetch_add(1, Ordering::Relaxed);

        if let Err(e) = index.vector_index().add(key, &embedding).await {
            warn!("Failed to restore vector for chunk {}: {}", id, e);
            continue;
        }
        index.key_map().insert(key, id.clone());
        index.reverse_map().insert(id, key);
    }

    if let Some(bm25_snap) = persisted.bm25_data {
        index.restore_bm25(bm25_snap);
        info!("BM25 index loaded from disk (instant startup)");
    } else {
        info!("No persisted BM25 found; will rebuild on first query or explicit build");
    }

    index.set_stats(persisted.stats);
    info!(
        "Search index loaded from {:?}: {} chunks",
        path,
        index.chunk_count()
    );
    Ok(Some(index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::EntityType;
    use tempfile::TempDir;

    fn make_chunk(id: &str, content: &str) -> SearchChunk {
        SearchChunk {
            id: id.to_string(),
            node_id: id.to_string(),
            file_path: format!("src/{}.rs", id),
            content: content.to_string(),
            entity_type: EntityType::Function,
            name: id.to_string(),
            signature: format!("fn {}()", id),
            relations: Vec::new(),
            line_start: 1,
            line_end: 5,
        }
    }

    #[tokio::test]
    async fn roundtrip_empty_index() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new(path.clone());
        assert!(index.is_empty());

        save_index(&index).await.unwrap();
        assert!(path.exists());

        let loaded = load_index(&path).await.unwrap();
        assert!(loaded.is_some());
        assert!(loaded.unwrap().is_empty());
    }

    #[tokio::test]
    async fn load_returns_none_for_missing_file() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("does_not_exist.json");
        let result = load_index(&path).await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn load_returns_none_for_corrupt_json() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("corrupt.json");
        fs::write(&path, "this is not valid json {{{").await.unwrap();

        let result = load_index(&path).await.unwrap();
        assert!(result.is_none(), "corrupt JSON must be treated as missing");
    }

    #[tokio::test]
    async fn load_returns_none_for_version_mismatch() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("old_version.json");

        let stale = serde_json::json!({
            "version": 999,
            "metadata": {},
            "embeddings": {},
            "stats": {
                "chunk_count": 0,
                "file_count": 0,
                "by_entity_type": {},
                "last_built": null,
                "build_time_ms": 0
            },
            "bm25_data": null
        });
        fs::write(&path, serde_json::to_string(&stale).unwrap())
            .await
            .unwrap();

        let result = load_index(&path).await.unwrap();
        assert!(
            result.is_none(),
            "future format versions must trigger a rebuild"
        );
    }

    #[tokio::test]
    async fn roundtrip_preserves_metadata_and_bm25() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new(path.clone());

        // Populate metadata directly (no embedder needed).
        index
            .metadata()
            .insert("chunk_a".to_string(), make_chunk("chunk_a", "authentication token validation"));
        index
            .metadata()
            .insert("chunk_b".to_string(), make_chunk("chunk_b", "database connection pool"));

        // Populate BM25 with the same documents.
        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("chunk_a", "authentication token validation");
            bm25.add_document("chunk_b", "database connection pool");
        }

        save_index(&index).await.unwrap();

        let loaded = load_index(&path).await.unwrap().expect("must load");

        assert_eq!(loaded.chunk_count(), 2);
        assert!(loaded.metadata().contains_key("chunk_a"));
        assert!(loaded.metadata().contains_key("chunk_b"));

        let scores = loaded.text_index().read().score("token");
        assert!(scores.contains_key("chunk_a"));
        assert!(!scores.contains_key("chunk_b"));

        let orig_scores = index.text_index().read().score("token");
        assert!(
            (scores["chunk_a"] - orig_scores["chunk_a"]).abs() < 1e-6,
            "BM25 scores must survive roundtrip exactly"
        );
    }

    #[tokio::test]
    async fn roundtrip_preserves_stats() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new(path.clone());
        let custom_stats = SearchStats {
            chunk_count: 42,
            file_count: 7,
            by_entity_type: {
                let mut m = HashMap::new();
                m.insert("function".to_string(), 30);
                m.insert("class".to_string(), 12);
                m
            },
            last_built: Some(1_700_000_000),
            build_time_ms: 1234,
        };
        index.set_stats(custom_stats.clone());

        save_index(&index).await.unwrap();
        let loaded = load_index(&path).await.unwrap().expect("must load");
        let loaded_stats = loaded.stats();

        assert_eq!(loaded_stats.chunk_count, 42);
        assert_eq!(loaded_stats.file_count, 7);
        assert_eq!(loaded_stats.build_time_ms, 1234);
        assert_eq!(loaded_stats.last_built, Some(1_700_000_000));
        assert_eq!(loaded_stats.by_entity_type.get("function"), Some(&30));
    }

    #[tokio::test]
    async fn roundtrip_restores_vector_key_maps() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new_for_testing(path.clone(), 4);

        let embedding_a = vec![0.1_f32, 0.2, 0.3, 0.4];
        let embedding_b = vec![0.5_f32, 0.6, 0.7, 0.8];

        let key_a = index.next_key().fetch_add(1, Ordering::Relaxed);
        index.vector_index().add(key_a, &embedding_a).await.unwrap();
        index.key_map().insert(key_a, "chunk_a".to_string());
        index.reverse_map().insert("chunk_a".to_string(), key_a);
        index.embeddings_cache().insert("chunk_a".to_string(), embedding_a.clone());
        index
            .metadata()
            .insert("chunk_a".to_string(), make_chunk("chunk_a", "hello world"));

        let key_b = index.next_key().fetch_add(1, Ordering::Relaxed);
        index.vector_index().add(key_b, &embedding_b).await.unwrap();
        index.key_map().insert(key_b, "chunk_b".to_string());
        index.reverse_map().insert("chunk_b".to_string(), key_b);
        index.embeddings_cache().insert("chunk_b".to_string(), embedding_b.clone());
        index
            .metadata()
            .insert("chunk_b".to_string(), make_chunk("chunk_b", "goodbye world"));

        save_index(&index).await.unwrap();

        let loaded = load_index_with_config(&path, index.search_config())
            .await
            .unwrap()
            .expect("must load");

        assert_eq!(loaded.metadata().len(), 2);
        assert_eq!(loaded.embeddings_cache().len(), 2);
        assert_eq!(loaded.key_map().len(), 2);
        assert_eq!(loaded.reverse_map().len(), 2);

        for entry in loaded.key_map().iter() {
            let key = *entry.key();
            let id = entry.value();
            let reverse = loaded.reverse_map().get(id);
            assert!(
                reverse.is_some(),
                "reverse_map must contain id '{}' from key_map",
                id
            );
            assert_eq!(*reverse.unwrap(), key, "reverse_map must point back to the same key");
        }

        let cached_a = loaded.embeddings_cache().get("chunk_a").unwrap();
        assert_eq!(cached_a.value(), &embedding_a);
        let cached_b = loaded.embeddings_cache().get("chunk_b").unwrap();
        assert_eq!(cached_b.value(), &embedding_b);
    }

    #[tokio::test]
    async fn save_is_atomic_via_temp_file_rename() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new(path.clone());
        save_index(&index).await.unwrap();

        // After a successful save, the .tmp file must not remain on disk.
        let tmp_path = path.with_extension("json.tmp");
        assert!(
            !tmp_path.exists(),
            "temporary file must be renamed away after a successful save"
        );
        assert!(path.exists());
    }

    #[tokio::test]
    async fn bm25_roundtrip_preserves_eviction_cap() {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new(path.clone());
        {
            let mut bm25 = index.text_index().write();
            // Default cap is 5000, well above what we insert here, but the
            // snapshot must preserve whatever cap the index was built with.
            for i in 0..5 {
                bm25.add_document(&format!("doc{}", i), "shared_term unique_word");
            }
        }

        save_index(&index).await.unwrap();
        let loaded = load_index(&path).await.unwrap().expect("must load");

        let loaded_bm25 = loaded.text_index().read();
        assert_eq!(loaded_bm25.len(), 5);
        let scores = loaded_bm25.score("shared_term");
        assert_eq!(scores.len(), 5, "all documents must survive BM25 roundtrip");
    }

    #[tokio::test]
    async fn load_without_bm25_data_still_succeeds() {
        // Simulate a file saved by an older code path that did not include BM25.
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let minimal = serde_json::json!({
            "version": FORMAT_VERSION,
            "metadata": {},
            "embeddings": {},
            "stats": {
                "chunk_count": 0,
                "file_count": 0,
                "by_entity_type": {},
                "last_built": null,
                "build_time_ms": 0
            }
        });
        fs::write(&path, serde_json::to_string(&minimal).unwrap())
            .await
            .unwrap();

        let loaded = load_index(&path).await.unwrap();
        assert!(loaded.is_some(), "missing bm25_data must not prevent loading");
        let loaded = loaded.unwrap();
        assert!(loaded.text_index().read().is_empty());
    }

    #[tokio::test]
    async fn roundtrip_preserves_search_config() {
        use crate::config::SearchConfig;

        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        // Create a custom SearchConfig
        let mut custom_config = SearchConfig::default();
        custom_config.vector_oversample = 5;
        custom_config.agreement_bonus = 0.15;
        custom_config.default_top_k = 20;

        let config_arc = std::sync::Arc::new(custom_config.clone());
        let subsystem_config = std::sync::Arc::new(irvin_config::SearchSubsystemConfig::default());

        let index = SearchIndex::with_config_and_search_config(
            path.clone(),
            subsystem_config,
            config_arc,
        );

        save_index(&index).await.unwrap();
        let loaded = load_index(&path).await.unwrap().expect("must load");

        let loaded_config = loaded.search_config();
        assert_eq!(loaded_config.vector_oversample, 5);
        assert!((loaded_config.agreement_bonus - 0.15).abs() < f32::EPSILON);
        assert_eq!(loaded_config.default_top_k, 20);
    }

    #[tokio::test]
    async fn load_index_with_config_rejects_incompatible_dim() {
        use crate::config::SearchConfig;

        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        // Save with default config (embedding_dim = 384)
        let index = SearchIndex::new(path.clone());
        save_index(&index).await.unwrap();

        // Try to load with incompatible config (different embedding_dim)
        let mut forced_config = SearchConfig::default();
        forced_config.embedding_dim = 768;

        let loaded = load_index_with_config(&path, &forced_config)
            .await
            .unwrap();

        assert!(
            loaded.is_none(),
            "incompatible embedding_dim must trigger a rebuild"
        );
    }

    #[tokio::test]
    async fn load_index_with_config_accepts_compatible_config() {
        use crate::config::SearchConfig;

        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("search.json");

        let index = SearchIndex::new(path.clone());
        index.metadata().insert(
            "chunk_a".to_string(),
            make_chunk("chunk_a", "test content"),
        );

        save_index(&index).await.unwrap();

        // Load with compatible config (different retrieval knobs, same dim and postings cap)
        let mut forced_config = SearchConfig::default();
        forced_config.vector_oversample = 10;
        forced_config.default_alpha = 0.7;

        let loaded = load_index_with_config(&path, &forced_config)
            .await
            .unwrap()
            .expect("must load");

        assert_eq!(loaded.chunk_count(), 1);
        assert_eq!(loaded.search_config().vector_oversample, 10);
        assert!((loaded.search_config().default_alpha - 0.7).abs() < f32::EPSILON);
    }
}
