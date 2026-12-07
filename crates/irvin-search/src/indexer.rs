//! Hybrid search index combining BM25 lexical scoring with dense vector similarity.
//!
//! `SearchIndex` is the single entry point for building, querying and persisting
//! the search corpus. It coordinates three internal data structures that stay
//! consistent with each other: a BM25 posting list for keyword ranking, a
//! pluggable vector index for nearest-neighbor search, and a `DashMap` of
//! `SearchChunk` metadata that both indexes reference by a shared document id.
//!
//! The vector backend is selected at construction time. When the `hnsw` feature
//! is enabled, `HnswIndex` wraps the `usearch` library and provides sub-linear
//! recall on large corpora. Without the feature, or when HNSW initialization
//! fails, the index falls back to `LinearIndex` which performs an exhaustive
//! cosine scan and is always correct at the cost of linear query time.
//!
//! Index construction is parallelized across two axes. File reads happen
//! concurrently via `tokio::fs`, and embedding computation is dispatched in
//! batches whose size is controlled by `SearchSubsystemConfig::embedding_concurrency`.
//! BM25 updates are serialized through a `parking_lot::RwLock` because the
//! posting lists are not lock-free, but the write lock is held only for the
//! duration of a single document insertion so readers are rarely blocked.
//!
//! To bound memory on repositories with hundreds of thousands of symbols, the
//! BM25 posting lists enforce a per-term cap through FIFO eviction. When a term
//! accumulates more documents than `max_postings_per_term`, the oldest entries
//! are dropped. This keeps common programming tokens like `return` or `function`
//! from growing unbounded while still preserving the most recent matches, which
//! is what users care about during active development.
//!
//! Incremental updates are supported through `update_file` and `update_from_graph`.
//! Both methods remove every existing chunk that belongs to the affected files
//! from all three internal structures before re-indexing, so callers do not need
//! to worry about stale entries surviving a partial rebuild.

use crate::config::SearchConfig;
use crate::types::{SearchChunk, SearchStats};
use irvin_core::{EntityType, IrvinError, Result};
use irvin_graph::CodeGraph;
use irvin_inference::SentenceEmbedder;
use irvin_pipeline::{LinearIndex, VectorIndex};
use dashmap::DashMap;
use futures::future::join_all;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::fs;
use tracing::{debug, info, warn};

#[cfg(feature = "hnsw")]
use usearch::Index as UsearchIndex;

#[cfg(feature = "hnsw")]
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};


const DEFAULT_MAX_POSTINGS_PER_TERM: usize = 5_000;

/// HNSW vector index backed by the `usearch` library.
///
/// Provides approximate nearest-neighbor search with configurable connectivity
/// and expansion parameters. All mutating operations are dispatched to a
/// blocking thread pool because the underlying C++ index is not async-safe.
#[cfg(feature = "hnsw")]
pub struct HnswIndex {
    index: Arc<UsearchIndex>,
    dimension: usize,
    active_count: Arc<AtomicUsize>,
}

#[cfg(feature = "hnsw")]
impl Clone for HnswIndex {
    fn clone(&self) -> Self {
        Self {
            index: Arc::clone(&self.index),
            dimension: self.dimension,
            active_count: Arc::clone(&self.active_count),
        }
    }
}

#[cfg(feature = "hnsw")]
impl std::fmt::Debug for HnswIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HnswIndex")
            .field("dimension", &self.dimension)
            .field("size", &self.index.size())
            .field("active", &self.active_count.load(AtomicOrdering::Relaxed))
            .finish()
    }
}

#[cfg(feature = "hnsw")]
impl HnswIndex {
    /// Creates a new HNSW index with the specified geometry and search parameters.
    ///
    /// The `dimension` must match the embedding model output (384 for
    /// all-MiniLM-L6-v2). Higher `connectivity` values improve recall at the
    /// cost of memory and insertion latency. The two expansion parameters
    /// control how wide the graph search fans out during insertions and queries
    /// respectively.
    pub fn new(
        dimension: usize,
        connectivity: usize,
        expansion_add: usize,
        expansion_search: usize,
    ) -> Result<Self, IrvinError> {
        let options = usearch::IndexOptions {
            dimensions: dimension,
            connectivity,
            expansion_add,
            expansion_search,
            metric: usearch::MetricKind::Cos,
            quantization: usearch::ScalarKind::F32,
            multi: false,
        };
        let index = UsearchIndex::new(&options).map_err(|e| IrvinError::Storage {
            message: format!("HNSW init error: {}", e),
            source_description: None,
        })?;
        const INITIAL_CAPACITY: usize = 1024;
        index.reserve(INITIAL_CAPACITY).map_err(|e| IrvinError::Storage {
            message: format!("HNSW reserve error: {}", e),
            source_description: None,
        })?;

        Ok(Self {
            index: Arc::new(index),
            dimension,
            active_count: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Inserts a vector into the index under the given key.
    pub async fn add(&self, key: u64, vector: &[f32]) -> Result<(), IrvinError> {
        let index = Arc::clone(&self.index);
        let counter = Arc::clone(&self.active_count);
        let vec = vector.to_vec();
        tokio::task::spawn_blocking(move || {
            if index.size() >= index.capacity() {
                let new_capacity = (index.capacity() * 2).max(index.capacity() + 1024);
                index.reserve(new_capacity).map_err(|e| IrvinError::Storage {
                    message: format!("HNSW grow error: {}", e),
                    source_description: None,
                })?;
            }
            index.add(key, &vec).map_err(|e| IrvinError::Storage {
                message: format!("HNSW add error: {}", e),
                source_description: None,
            })?;
            counter.fetch_add(1, AtomicOrdering::Relaxed);
            Ok::<_, IrvinError>(())
        })
        .await
        .map_err(|e| IrvinError::Internal {
            message: format!("Task join error: {}", e),
            source_description: None,
        })?
    }

    /// Returns the `k` nearest neighbors of `query` as `(key, distance)` pairs
    /// sorted by ascending distance.
    pub async fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u64, f32)>, IrvinError> {
        let index = Arc::clone(&self.index);
        let q = query.to_vec();
        let results = tokio::task::spawn_blocking(move || {
            index.search(&q, k).map_err(|e| IrvinError::Storage {
                message: format!("HNSW search error: {}", e),
                source_description: None,
            })
        })
        .await
        .map_err(|e| IrvinError::Internal {
            message: format!("Task join error: {}", e),
            source_description: None,
        })??;
        Ok(results
            .keys
            .iter()
            .zip(results.distances.iter())
            .map(|(&k, &d)| (k, d))
            .collect())
    }

    /// Returns the number of vectors currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.active_count.load(AtomicOrdering::Relaxed)
    }

    /// Returns true when the index contains no vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes the vector associated with `key`, if present.
    #[cfg(feature = "hnsw")]
    pub async fn remove(&self, key: u64) -> Result<(), IrvinError> {
        let index = Arc::clone(&self.index);
        let counter = Arc::clone(&self.active_count);

        tokio::task::spawn_blocking(move || {
            let _ = index.remove(key);

            counter.fetch_sub(1, AtomicOrdering::Relaxed);
            Ok::<_, IrvinError>(())
        })
        .await
        .map_err(|e| IrvinError::Internal {
            message: format!("Task join error: {}", e),
            source_description: None,
        })?
    }
}

#[cfg(feature = "hnsw")]
#[async_trait::async_trait]
impl VectorIndex for HnswIndex {
    async fn add(&self, key: u64, vector: &[f32]) -> Result<()> {
        Self::add(self, key, vector).await.map_err(|e| IrvinError::Storage {
            message: e.to_string(),
            source_description: None,
        })
    }

    async fn search(&self, vector: &[f32], k: usize) -> Result<Vec<(u64, f32)>> {
        Self::search(self, vector, k)
            .await
            .map_err(|e| IrvinError::Storage {
                message: e.to_string(),
                source_description: None,
            })
    }

    fn len(&self) -> usize {
        self.index.size()
    }

    fn is_empty(&self) -> bool {
        self.index.size() == 0
    }

    async fn remove(&self, key: u64) -> Result<()> {
        Self::remove(self, key)
            .await
            .map_err(|e| IrvinError::Storage {
                message: e.to_string(),
                source_description: None,
            })
    }
}

/// English and programming-language stopwords filtered out during BM25 tokenization.
///
/// Keeping this list small and focused on genuinely uninformative tokens is
/// important: over-aggressive stopword removal hurts recall for queries like
/// "async function" or "class definition" where the keyword carries meaning.
const STOPWORDS: &[&str] = &[
    "the", "and", "is", "in", "it", "of", "to", "a", "for", "as", "on", "with", "by",
    "this", "that", "from", "or", "an", "be", "are", "was", "were", "been", "has", "have",
    "fn", "pub", "let", "mut", "use", "mod", "if", "else", "return", "def", "class",
    "import", "const", "var", "function", "async", "await", "try", "catch", "new",
    "self", "true", "false", "none", "null", "undefined",
];

/// BM25F posting-list index with per-term FIFO eviction.
///
/// The scoring formula is the standard BM25 with `k1 = 1.5` and `b = 0.75`,
/// which empirically works well for short technical documents like function
/// signatures and code snippets. Term frequencies are normalized by document
/// length relative to the corpus average, so a term appearing once in a short
/// function ranks higher than the same term appearing once in a 500-line file.
///
/// Thread safety is the caller's responsibility: this struct holds no internal
/// locks and is always wrapped in a `parking_lot::RwLock` by `SearchIndex`.
#[derive(Debug)]
pub struct Bm25Index {
    k1: f32,
    b: f32,
    doc_count: usize,
    avg_doc_len: f32,
    postings: HashMap<String, (usize, VecDeque<(String, usize)>)>,
    doc_lengths: HashMap<String, usize>,
    max_postings_per_term: usize,
}

/// Serializable snapshot of the BM25 index state.
///
/// The posting lists are converted from `VecDeque` to `Vec` for stable JSON
/// output. Restoring from a snapshot rebuilds the deques in O(n) time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25Snapshot {
    /// BM25 term frequency saturation parameter.
    pub k1: f32,
    /// BM25 document length normalization parameter.
    pub b: f32,
    /// Number of documents in the index.
    pub doc_count: usize,
    /// Average document length in tokens.
    pub avg_doc_len: f32,
    /// Maximum number of postings per term before LRU eviction.
    pub max_postings_per_term: usize,
    /// Serialized posting lists: term -> (document frequency, list of (doc_id, term_freq)).
    pub postings: Vec<(String, (usize, Vec<(String, usize)>))>,
    /// Serialized document lengths: list of (doc_id, length).
    pub doc_lengths: Vec<(String, usize)>,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new()
    }
}

impl Bm25Index {
    /// Creates an empty BM25 index with the default posting-list cap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_postings(DEFAULT_MAX_POSTINGS_PER_TERM)
    }

    /// Creates an empty BM25 index with a custom posting-list cap.
    ///
    /// The cap controls how many documents a single term can reference before
    /// the oldest entries are evicted. A value of zero disables indexing
    /// entirely because every insertion would be immediately evicted.
    #[must_use]
    pub fn with_max_postings(max_postings_per_term: usize) -> Self {
        Self {
            k1: 1.5,
            b: 0.75,
            doc_count: 0,
            avg_doc_len: 0.0,
            postings: HashMap::new(),
            doc_lengths: HashMap::new(),
            max_postings_per_term,
        }
    }

    /// Splits `text` into lowercased alphanumeric tokens, dropping stopwords
    /// and any token shorter than two characters.
    #[must_use]
    pub fn tokenize(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty() && !STOPWORDS.contains(s) && s.len() >= 2)
            .map(String::from)
            .collect()
    }

    /// Indexes a document, replacing any previous entry with the same id.
    ///
    /// The replacement path goes through `remove_document` first so that term
    /// frequencies and document counts stay consistent even when a file is
    /// re-indexed after an edit.
    pub fn add_document(&mut self, id: &str, content: &str) {
        self.remove_document(id);

        let terms = Self::tokenize(content);
        let doc_len = terms.len();
        self.doc_lengths.insert(id.to_string(), doc_len);
        self.doc_count += 1;

        let mut term_freqs: HashMap<String, usize> = HashMap::new();
        for term in terms {
            *term_freqs.entry(term).or_insert(0) += 1;
        }

        for (term, freq) in term_freqs {
            let entry = self
                .postings
                .entry(term)
                .or_insert_with(|| (0, VecDeque::new()));
            entry.0 += 1;
            entry.1.push_back((id.to_string(), freq));

            while entry.1.len() > self.max_postings_per_term {
                if let Some((evicted_id, _)) = entry.1.pop_front() {
                    entry.0 = entry.0.saturating_sub(1);
                    debug!(
                        "BM25 LRU eviction: removed doc '{}' from posting list (limit: {})",
                        evicted_id, self.max_postings_per_term
                    );
                }
            }
        }

        self.recompute_avg_doc_len();
    }

    /// Removes a document and cleans up every posting list that referenced it.
    pub fn remove_document(&mut self, id: &str) {
        if self.doc_lengths.remove(id).is_none() {
            return;
        }
        self.doc_count = self.doc_count.saturating_sub(1);
        self.postings.retain(|_, (doc_freq, docs)| {
            docs.retain(|(doc_id, _)| doc_id != id);
            *doc_freq = docs.len();
            !docs.is_empty()
        });
        self.recompute_avg_doc_len();
    }

    fn recompute_avg_doc_len(&mut self) {
        let total_len: usize = self.doc_lengths.values().sum();
        self.avg_doc_len = if self.doc_count > 0 {
            total_len as f32 / self.doc_count as f32
        } else {
            0.0
        };
    }

    /// Scores every indexed document against `query` and returns the non-zero
    /// results as a `doc_id -> score` map.
    #[must_use]
    pub fn score(&self, query: &str) -> HashMap<String, f32> {
        let terms = Self::tokenize(query);
        let mut scores: HashMap<String, f32> = HashMap::new();

        for term in terms {
            let Some((doc_freq, term_postings)) = self.postings.get(&term) else {
                continue;
            };
            let idf = ((self.doc_count as f32 - *doc_freq as f32 + 0.5)
                / (*doc_freq as f32 + 0.5)
                + 1.0)
                .ln();

            for (doc_id, tf) in term_postings {
                let doc_len = *self.doc_lengths.get(doc_id).unwrap_or(&0) as f32;
                let tf_norm = (*tf as f32 * (self.k1 + 1.0))
                    / (*tf as f32
                        + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len.max(1.0))));
                *scores.entry(doc_id.clone()).or_insert(0.0) += idf * tf_norm;
            }
        }
        scores
    }

    /// Number of documents currently indexed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.doc_count
    }

    /// True when no documents are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.doc_count == 0
    }

    /// Returns a snapshot of memory usage counters, useful for diagnostics and
    /// for deciding when to trigger an index rebuild.
    #[must_use]
    pub fn memory_stats(&self) -> Bm25MemoryStats {
        let total_postings: usize = self.postings.values().map(|(_, docs)| docs.len()).sum();
        let max_posting_len = self
            .postings
            .values()
            .map(|(_, docs)| docs.len())
            .max()
            .unwrap_or(0);
        Bm25MemoryStats {
            term_count: self.postings.len(),
            total_postings,
            max_posting_len,
            doc_count: self.doc_count,
        }
    }

    /// Serializes the full index state into a snapshot suitable for JSON persistence.
    #[must_use]
    pub fn to_snapshot(&self) -> Bm25Snapshot {
        let postings = self
            .postings
            .iter()
            .map(|(term, (df, deque))| (term.clone(), (*df, deque.iter().cloned().collect())))
            .collect();
        let doc_lengths = self
            .doc_lengths
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();

        Bm25Snapshot {
            k1: self.k1,
            b: self.b,
            doc_count: self.doc_count,
            avg_doc_len: self.avg_doc_len,
            max_postings_per_term: self.max_postings_per_term,
            postings,
            doc_lengths,
        }
    }

    /// Reconstructs a BM25 index from a previously serialized snapshot.
    #[must_use]
    pub fn from_snapshot(snapshot: Bm25Snapshot) -> Self {
        let postings = snapshot
            .postings
            .into_iter()
            .map(|(term, (df, vec))| (term, (df, VecDeque::from(vec))))
            .collect();
        let doc_lengths = snapshot.doc_lengths.into_iter().collect();

        Self {
            k1: snapshot.k1,
            b: snapshot.b,
            doc_count: snapshot.doc_count,
            avg_doc_len: snapshot.avg_doc_len,
            max_postings_per_term: snapshot.max_postings_per_term,
            postings,
            doc_lengths,
        }
    }
}

/// Memory footprint counters for the BM25 index.
#[derive(Debug, Clone, Copy)]
pub struct Bm25MemoryStats {
    /// Number of unique terms in the vocabulary.
    pub term_count: usize,
    /// Total number of term-document pairs across all posting lists.
    pub total_postings: usize,
    /// Length of the longest posting list.
    pub max_posting_len: usize,
    /// Number of indexed documents.
    pub doc_count: usize,
}

/// Hybrid search index coordinating BM25, vector search and chunk metadata.
///
/// All public methods are safe to call from multiple Tokio tasks. The BM25
/// index is protected by a `RwLock`, the metadata and embedding caches use
/// `DashMap` for lock-free concurrent reads, and the vector index delegates
/// synchronization to its own implementation.
#[derive(Clone)]
pub struct SearchIndex {
    vector_index: Arc<dyn VectorIndex>,
    key_map: Arc<DashMap<u64, String>>,
    reverse_map: Arc<DashMap<String, u64>>,
    next_key: Arc<AtomicU64>,
    embeddings_cache: Arc<DashMap<String, Vec<f32>>>,
    text_index: Arc<RwLock<Bm25Index>>,
    metadata: Arc<DashMap<String, SearchChunk>>,
    storage_path: PathBuf,
    stats: Arc<RwLock<SearchStats>>,
    config: Arc<irvin_config::SearchSubsystemConfig>,
    search_config: Arc<SearchConfig>,
}

impl std::fmt::Debug for SearchIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchIndex")
            .field("metadata_len", &self.metadata.len())
            .field("storage_path", &self.storage_path)
            .finish()
    }
}

/// Callback signature for progress reporting during index construction.
///
/// The first argument is the number of chunks processed so far and the second
/// is the total number of chunks to process.
pub type ProgressCallback = dyn Fn(usize, usize) + Send + Sync;

impl SearchIndex {
    /// Creates an empty index persisted at `storage_path` with default configuration.
    #[must_use]
    pub fn new(storage_path: PathBuf) -> Self {
        Self::with_config(
            storage_path,
            Arc::new(irvin_config::SearchSubsystemConfig::default()),
        )
    }

    /// Creates an empty index with explicit subsystem configuration.
    ///
    /// The configuration controls the BM25 posting-list cap, the embedding
    /// batch concurrency, and, when the `hnsw` feature is active, the graph
    /// connectivity and expansion parameters of the vector index.
    #[must_use]
    pub fn with_config(
        storage_path: PathBuf,
        config: Arc<irvin_config::SearchSubsystemConfig>,
    ) -> Self {
        let search_config = Arc::new(SearchConfig::from_subsystem(&config));
        if let Err(e) = search_config.validate() {
            warn!("SearchConfig validation failed: {}. Using defaults.", e);
        }

        let vector_index: Arc<dyn VectorIndex> = {
            #[cfg(feature = "hnsw")]
            {
                match HnswIndex::new(
                    search_config.embedding_dim,
                    config.hnsw_connectivity,
                    config.hnsw_expansion_add,
                    config.hnsw_expansion_search,
                ) {
                    Ok(idx) => Arc::new(idx),
                    Err(e) => {
                        warn!("Failed to create HNSW index, falling back to LinearIndex: {}", e);
                        Arc::new(LinearIndex::default())
                    }
                }
            }
            #[cfg(not(feature = "hnsw"))]
            {
                Arc::new(LinearIndex::default())
            }
        };

        Self {
            vector_index,
            key_map: Arc::new(DashMap::new()),
            reverse_map: Arc::new(DashMap::new()),
            next_key: Arc::new(AtomicU64::new(1)),
            embeddings_cache: Arc::new(DashMap::new()),
            text_index: Arc::new(RwLock::new(Bm25Index::with_max_postings(
                config.max_postings_per_term,
            ))),
            metadata: Arc::new(DashMap::new()),
            storage_path,
            stats: Arc::new(RwLock::new(SearchStats::default())),
            config,
            search_config,
        }
    }

    /// Creates an empty index with both subsystem configuration and an
    /// externally-provided validated search configuration.
    ///
    /// This constructor is used by the persistence layer to restore an index
    /// with the exact `SearchConfig` it was saved with, including
    /// search-specific parameters like `embedding_dim`, `vector_oversample`
    /// and `agreement_bonus` that are not part of `SearchSubsystemConfig`.
    #[must_use]
    pub fn with_config_and_search_config(
        storage_path: PathBuf,
        config: Arc<irvin_config::SearchSubsystemConfig>,
        search_config: Arc<SearchConfig>,
    ) -> Self {
        if let Err(e) = search_config.validate() {
            warn!("SearchConfig validation failed: {}. Using as-is.", e);
        }

        let vector_index: Arc<dyn VectorIndex> = {
            #[cfg(feature = "hnsw")]
            {
                match HnswIndex::new(
                    search_config.embedding_dim,
                    config.hnsw_connectivity,
                    config.hnsw_expansion_add,
                    config.hnsw_expansion_search,
                ) {
                    Ok(idx) => Arc::new(idx),
                    Err(e) => {
                        warn!("Failed to create HNSW index, falling back to LinearIndex: {}", e);
                        Arc::new(LinearIndex::default())
                    }
                }
            }
            #[cfg(not(feature = "hnsw"))]
            {
                Arc::new(LinearIndex::default())
            }
        };

        Self {
            vector_index,
            key_map: Arc::new(DashMap::new()),
            reverse_map: Arc::new(DashMap::new()),
            next_key: Arc::new(AtomicU64::new(1)),
            embeddings_cache: Arc::new(DashMap::new()),
            text_index: Arc::new(RwLock::new(Bm25Index::with_max_postings(
                config.max_postings_per_term,
            ))),
            metadata: Arc::new(DashMap::new()),
            storage_path,
            stats: Arc::new(RwLock::new(SearchStats::default())),
            config,
            search_config,
        }
    }

    /// Builds the full index from a code graph.
    ///
    /// The method walks every non-file node in the graph, reads the backing
    /// source files in parallel, computes embeddings in bounded-concurrency
    /// batches, and updates all three internal structures. An optional progress
    /// callback is invoked with `(processed, total)` after each batch so
    /// callers can drive a progress bar or emit telemetry.
    ///
    /// Returns statistics describing the completed build. If the graph has no
    /// indexable nodes the returned stats have every counter at zero and no
    /// embeddings are computed.
    pub async fn build_full_index(
        &self,
        code_graph: &Arc<CodeGraph>,
        embedder: &Arc<SentenceEmbedder>,
        progress_callback: Option<&ProgressCallback>,
    ) -> Result<SearchStats> {
        let start_time = Instant::now();
        info!("Building full search index...");

        let chunks = self.collect_chunks(code_graph).await?;
        let total_chunks = chunks.len();
        info!("Collected {} chunks from code graph", total_chunks);

        if total_chunks == 0 {
            warn!("No chunks to index. The code graph may be empty.");
            let stats = SearchStats::default();
            *self.stats.write() = stats.clone();
            return Ok(stats);
        }

        if let Some(cb) = progress_callback {
            cb(0, total_chunks);
        }

        {
            let mut bm25 = self.text_index.write();
            for chunk in &chunks {
                bm25.add_document(&chunk.id, &chunk.content);
            }
            let mem_stats = bm25.memory_stats();
            info!(
                "BM25 index built: {} terms, {} postings, max_posting_len={}, docs={}",
                mem_stats.term_count,
                mem_stats.total_postings,
                mem_stats.max_posting_len,
                mem_stats.doc_count
            );
        }

        let mut processed = 0usize;
        for batch in chunks.chunks(self.config.embedding_concurrency) {
            let handles: Vec<_> = batch
                .iter()
                .cloned()
                .map(|chunk| {
                    let index = self.clone();
                    let embedder = embedder.clone();
                    tokio::spawn(async move { index.index_node(chunk, &embedder).await })
                })
                .collect();

            for handle in handles {
                match handle.await {
                    Ok(Ok(())) => {
                        processed += 1;
                        if let Some(cb) = progress_callback {
                            cb(processed, total_chunks);
                        }
                    }
                    Ok(Err(e)) => warn!("Failed to index chunk: {}", e),
                    Err(e) => warn!("Task join error during indexing: {}", e),
                }
            }
        }

        let stats = self.compute_stats(start_time);
        *self.stats.write() = stats.clone();
        info!(
            "Search index built successfully: {} chunks from {} files in {}ms",
            stats.chunk_count, stats.file_count, stats.build_time_ms
        );
        Ok(stats)
    }

    fn compute_stats(&self, start_time: Instant) -> SearchStats {
        let mut by_entity_type: HashMap<String, usize> = HashMap::new();
        let mut file_set = std::collections::HashSet::new();

        for entry in self.metadata.iter() {
            let chunk = entry.value();
            *by_entity_type
                .entry(chunk.entity_type.as_str().to_string())
                .or_insert(0) += 1;
            file_set.insert(chunk.file_path.clone());
        }

        SearchStats {
            chunk_count: self.metadata.len(),
            file_count: file_set.len(),
            by_entity_type,
            last_built: Some(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            ),
            build_time_ms: start_time.elapsed().as_millis() as u64,
        }
    }

    async fn collect_chunks(&self, code_graph: &Arc<CodeGraph>) -> Result<Vec<SearchChunk>> {
        let all_nodes = code_graph.get_all_nodes();

        let mut files_to_read: Vec<String> = Vec::new();
        {
            let mut seen = std::collections::HashSet::new();
            for node in &all_nodes {
                if node.entity_type == EntityType::File {
                    continue;
                }
                if !node.file_path.is_empty() && seen.insert(node.file_path.clone()) {
                    files_to_read.push(node.file_path.clone());
                }
            }
        }

        let read_handles: Vec<_> = files_to_read
            .into_iter()
            .map(|path| {
                let path_clone = path.clone();
                tokio::spawn(async move {
                    let content = fs::read_to_string(&path_clone).await.unwrap_or_default();
                    let lines: Vec<String> = content.lines().map(String::from).collect();
                    (path_clone, lines)
                })
            })
            .collect();

        let mut file_contents: HashMap<String, Vec<String>> = HashMap::new();
        for handle in join_all(read_handles).await {
            if let Ok((path, lines)) = handle {
                file_contents.insert(path, lines);
            }
        }

        let mut chunks = Vec::with_capacity(all_nodes.len());
        for node in &all_nodes {
            if node.entity_type == EntityType::File {
                continue;
            }
            let lines = file_contents.get(&node.file_path);
            let code_snippet = extract_code_snippet(node, lines);
            let content = build_chunk_content(node, &code_snippet);
            let relations = code_graph.get_node_neighbors(&node.id);

            chunks.push(SearchChunk {
                id: node.id.clone(),
                node_id: node.id.clone(),
                file_path: node.file_path.clone(),
                content,
                entity_type: node.entity_type,
                name: node.name.clone(),
                signature: node.signature.clone(),
                relations,
                line_start: node.line_start,
                line_end: node.line_end,
            });
        }
        Ok(chunks)
    }

    /// Indexes a single chunk into all three internal structures.
    ///
    /// The chunk id is used as the cross-index key: the BM25 posting lists,
    /// the vector index key map and the metadata map all agree on it. The
    /// caller is responsible for removing any previous entry with the same
    /// id before calling this method if an upsert semantics is desired.
    pub async fn index_node(
        &self,
        chunk: SearchChunk,
        embedder: &Arc<SentenceEmbedder>,
    ) -> Result<()> {
        let id = chunk.id.clone();
        let embedding = embedder.encode_single(&chunk.content).await?;
        let vec = embedding.to_vec();

        // Relaxed is sufficient: next_key is a monotonic counter with no
        // dependent memory operations.
        let key = self.next_key.fetch_add(1, Ordering::Relaxed);

        self.vector_index.add(key, &vec).await.map_err(|e| {
            IrvinError::Storage {
                message: e.to_string(),
                source_description: None,
            }
        })?;
        self.key_map.insert(key, id.clone());
        self.reverse_map.insert(id.clone(), key);
        self.embeddings_cache.insert(id.clone(), vec);
        self.metadata.insert(id, chunk);
        Ok(())
    }

    /// Re-indexes every chunk that belongs to `file_path`.
    ///
    /// Existing chunks for the file are removed from all three structures
    /// before the new ones are inserted, so the caller does not need to worry
    /// about duplicates or stale embeddings surviving the update.
    pub async fn update_file(
        &self,
        file_path: &str,
        code_graph: &Arc<CodeGraph>,
        embedder: &Arc<SentenceEmbedder>,
    ) -> Result<usize> {
        let stale_ids: Vec<String> = self
            .metadata
            .iter()
            .filter(|entry| entry.value().file_path == file_path)
            .map(|entry| entry.key().clone())
            .collect();

        for id in &stale_ids {
            self.remove_chunk(id).await?;
        }

        let new_chunks = self.build_chunks_for_file(file_path, code_graph).await?;
        let count = new_chunks.len();

        for chunk in new_chunks {
            if let Err(e) = self.index_node(chunk, embedder).await {
                warn!("Failed to index chunk during file update: {}", e);
            }
        }
        debug!("Updated file {}: {} chunks re-indexed", file_path, count);
        Ok(count)
    }

    async fn build_chunks_for_file(
        &self,
        file_path: &str,
        code_graph: &Arc<CodeGraph>,
    ) -> Result<Vec<SearchChunk>> {
        let all_nodes = code_graph.get_all_nodes();
        let file_content = fs::read_to_string(file_path).await.unwrap_or_default();
        let lines: Vec<String> = file_content.lines().map(String::from).collect();

        let mut chunks = Vec::new();
        for node in &all_nodes {
            if node.file_path != file_path || node.entity_type == EntityType::File {
                continue;
            }
            let code_snippet = extract_code_snippet(node, Some(&lines));
            let content = build_chunk_content(node, &code_snippet);
            let relations = code_graph.get_node_neighbors(&node.id);

            chunks.push(SearchChunk {
                id: node.id.clone(),
                node_id: node.id.clone(),
                file_path: node.file_path.clone(),
                content,
                entity_type: node.entity_type,
                name: node.name.clone(),
                signature: node.signature.clone(),
                relations,
                line_start: node.line_start,
                line_end: node.line_end,
            });
        }
        Ok(chunks)
    }

    /// Removes a chunk from every internal structure by its document id.
    ///
    /// This is the single source of truth for "forget this chunk" and must be
    /// used by every incremental-update path. Calling it with an unknown id
    /// is a no-op.
    async fn remove_chunk(&self, id: &str) -> Result<()> {
        self.text_index.write().remove_document(id);
        if let Some((_, key)) = self.reverse_map.remove(id) {
            let _ = self.vector_index.remove(key).await;
            self.key_map.remove(&key);
        }
        self.embeddings_cache.remove(id);
        self.metadata.remove(id);
        Ok(())
    }

    /// True when the metadata map has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.metadata.is_empty()
    }

    /// Number of chunks currently indexed.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.metadata.len()
    }

    /// Returns a copy of the build statistics.
    #[must_use]
    pub fn stats(&self) -> SearchStats {
        self.stats.read().clone()
    }

    /// Replaces the stored statistics. Used by the persistence layer after
    /// loading an index from disk so that callers see the original build
    /// timestamps rather than the load time.
    pub fn set_stats(&self, new_stats: SearchStats) {
        *self.stats.write() = new_stats;
    }

    /// Replaces the BM25 index contents with a previously serialized snapshot.
    pub fn restore_bm25(&self, snapshot: Bm25Snapshot) {
        let mut bm25 = self.text_index.write();
        let doc_count = snapshot.doc_count;
        *bm25 = Bm25Index::from_snapshot(snapshot);
        debug!("BM25 index restored from snapshot: {} docs", doc_count);
    }

    /// Returns a serializable snapshot of the current BM25 state.
    #[must_use]
    pub fn bm25_snapshot(&self) -> Bm25Snapshot {
        self.text_index.read().to_snapshot()
    }

    /// Path where the persistence layer stores this index on disk.
    #[must_use]
    pub fn storage_path(&self) -> &PathBuf {
        &self.storage_path
    }

    /// Direct read access to the chunk metadata map.
    #[must_use]
    pub fn metadata(&self) -> &Arc<DashMap<String, SearchChunk>> {
        &self.metadata
    }

    /// Direct read access to the embedding cache.
    #[must_use]
    pub fn embeddings_cache(&self) -> &Arc<DashMap<String, Vec<f32>>> {
        &self.embeddings_cache
    }

    /// Direct read access to the vector index.
    #[must_use]
    pub fn vector_index(&self) -> &Arc<dyn VectorIndex> {
        &self.vector_index
    }

    /// Direct read access to the vector-key to document-id map.
    #[must_use]
    pub fn key_map(&self) -> &Arc<DashMap<u64, String>> {
        &self.key_map
    }

    /// Direct read access to the document-id to vector-key map.
    #[must_use]
    pub fn reverse_map(&self) -> &Arc<DashMap<String, u64>> {
        &self.reverse_map
    }

    /// Direct read access to the monotonic key counter.
    #[must_use]
    pub fn next_key(&self) -> &Arc<AtomicU64> {
        &self.next_key
    }

    /// Direct read access to the BM25 posting lists.
    #[must_use]
    pub fn text_index(&self) -> &Arc<RwLock<Bm25Index>> {
        &self.text_index
    }

    /// Direct read access to the validated search configuration.
    ///
    /// This config includes search-specific parameters like `vector_oversample`,
    /// `agreement_bonus`, and `embedding_dim` that are not part of the global
    /// `SearchSubsystemConfig`. The retriever and persistence layers consult
    /// this config to ensure consistent behavior across builds and queries.
    #[must_use]
    pub fn search_config(&self) -> &Arc<SearchConfig> {
        &self.search_config
    }

    /// Incrementally updates the index for a set of changed files.
    ///
    /// For each file, every existing chunk is removed from all three internal
    /// structures and the file's nodes are re-indexed from the current graph
    /// state. Returns the total number of chunks that were successfully
    /// re-inserted. Files that fail to read from disk are still cleared from
    /// the index so that deleted files do not leave stale matches behind.
    pub async fn update_from_graph(
        &self,
        code_graph: &Arc<CodeGraph>,
        changed_files: &[String],
        embedder: &Arc<SentenceEmbedder>,
    ) -> Result<usize> {
        if changed_files.is_empty() {
            return Ok(0);
        }

        let mut updated = 0usize;

        for file_path in changed_files {
            let stale_ids: Vec<String> = self
                .metadata
                .iter()
                .filter(|entry| entry.value().file_path == *file_path)
                .map(|entry| entry.key().clone())
                .collect();

            for id in &stale_ids {
                if let Err(e) = self.remove_chunk(id).await {
                    warn!(file = %file_path, error = %e, "Failed to remove stale chunk");
                }
            }

            let file_content = fs::read_to_string(file_path).await.unwrap_or_default();
            let file_lines: Vec<&str> = file_content.lines().collect();
            let lines_owned: Vec<String> = file_lines.iter().map(|s| s.to_string()).collect();

            let seeds = vec![file_path.clone()];
            let subgraph = match code_graph.get_relevant_subgraph(&seeds, 1, false).await {
                Ok(sg) => sg,
                Err(e) => {
                    debug!("Graph query failed for {}: {}", file_path, e);
                    continue;
                }
            };

            for idx in subgraph.node_indices() {
                let node = &subgraph[idx];
                if node.file_path != *file_path {
                    continue;
                }
                if matches!(node.entity_type, EntityType::File) {
                    continue;
                }

                let code_snippet = extract_code_snippet(node, Some(&lines_owned));
                let content = build_chunk_content(node, &code_snippet);
                let relations: Vec<String> = subgraph
                    .neighbors(idx)
                    .map(|n_idx| subgraph[n_idx].name.clone())
                    .collect();

                let chunk = SearchChunk {
                    id: node.id.clone(),
                    node_id: node.id.clone(),
                    file_path: node.file_path.clone(),
                    content,
                    entity_type: node.entity_type,
                    name: node.name.clone(),
                    signature: node.signature.clone(),
                    relations,
                    line_start: node.line_start,
                    line_end: node.line_end,
                };

                match self.index_node(chunk, embedder).await {
                    Ok(()) => updated += 1,
                    Err(e) => {
                        warn!(
                            file = %file_path,
                            node = %node.id,
                            error = %e,
                            "Failed to index node"
                        );
                    }
                }
            }
        }

        debug!(
            files = changed_files.len(),
            chunks_updated = updated,
            "Incremental index update complete"
        );
        Ok(updated)
    }

    /// Creates a SearchIndex with a custom embedding dimension, always using
    /// LinearIndex regardless of the `hnsw` feature. Intended for tests that
    /// use small synthetic vectors.
    #[cfg(test)]
    #[must_use]
    pub fn new_for_testing(storage_path: PathBuf, embedding_dim: usize) -> Self {
        use crate::config::{DEFAULT_AGREEMENT_BONUS, DEFAULT_MIN_TOKEN_LEN, DEFAULT_VECTOR_OVERSAMPLE};

        let config = irvin_config::SearchSubsystemConfig::default();
        let search_config = Arc::new(SearchConfig {
            embedding_dim,
            max_postings_per_term: config.max_postings_per_term,
            embedding_concurrency: config.embedding_concurrency,
            default_top_k: config.default_top_k,
            default_alpha: config.default_alpha,
            default_depth: config.default_depth,
            hnsw_connectivity: config.hnsw_connectivity,
            hnsw_expansion_add: config.hnsw_expansion_add,
            hnsw_expansion_search: config.hnsw_expansion_search,
            vector_oversample: DEFAULT_VECTOR_OVERSAMPLE,
            agreement_bonus: DEFAULT_AGREEMENT_BONUS,
            min_token_len: DEFAULT_MIN_TOKEN_LEN,
        });

        Self {
            vector_index: Arc::new(LinearIndex::default()),
            key_map: Arc::new(DashMap::new()),
            reverse_map: Arc::new(DashMap::new()),
            next_key: Arc::new(AtomicU64::new(1)),
            embeddings_cache: Arc::new(DashMap::new()),
            text_index: Arc::new(RwLock::new(Bm25Index::with_max_postings(
                config.max_postings_per_term,
            ))),
            metadata: Arc::new(DashMap::new()),
            storage_path,
            stats: Arc::new(RwLock::new(SearchStats::default())),
            config: Arc::new(config),
            search_config,
        }
    }
}

/// Extracts the source-code lines covered by a node, returning an empty string
/// when the line range is missing or falls outside the file.
fn extract_code_snippet(
    node: &irvin_core::CodeNode,
    file_lines: Option<&Vec<String>>,
) -> String {
    let Some(lines) = file_lines else {
        return String::new();
    };
    if node.line_start == 0 || node.line_end == 0 {
        return String::new();
    }
    let start = node.line_start.saturating_sub(1).min(lines.len());
    let end = node.line_end.min(lines.len());
    if start >= end {
        return String::new();
    }
    lines[start..end].join("\n")
}

/// Assembles the final chunk text from a node's signature and its source snippet.
///
/// The signature is preferred as the leading line because it is what users
/// type into the search box most often. The snippet is appended verbatim so
/// that BM25 and the embedding model both see the full implementation.
fn build_chunk_content(node: &irvin_core::CodeNode, code_snippet: &str) -> String {
    let has_signature = !node.signature.is_empty();
    let has_snippet = !code_snippet.is_empty();

    match (has_signature, has_snippet) {
        (true, true) => format!("{}\n{}", node.signature, code_snippet),
        (true, false) => node.signature.clone(),
        (false, true) => code_snippet.to_string(),
        (false, false) => node.name.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::CodeNode;

    fn make_node(
        id: &str,
        name: &str,
        file_path: &str,
        signature: &str,
        line_start: usize,
        line_end: usize,
    ) -> CodeNode {
        CodeNode {
            id: id.to_string(),
            entity_type: EntityType::Function,
            name: name.to_string(),
            file_path: file_path.to_string(),
            signature: signature.to_string(),
            content_hash: String::new(),
            line_start,
            line_end,
            lsp_data: None,
        }
    }

    #[test]
    fn tokenize_splits_on_non_alphanumeric_and_filters_stopwords() {
        let tokens = Bm25Index::tokenize("fn validate_token(token: &str) -> bool");
        assert!(tokens.contains(&"validate_token".to_string()));
        assert!(tokens.contains(&"token".to_string()));
        assert!(tokens.contains(&"str".to_string()));
        assert!(tokens.contains(&"bool".to_string()));
        assert!(!tokens.contains(&"fn".to_string()));
    }

    #[test]
    fn tokenize_drops_single_character_tokens() {
        let tokens = Bm25Index::tokenize("a b cd ef");
        assert!(!tokens.contains(&"a".to_string()));
        assert!(!tokens.contains(&"b".to_string()));
        assert!(tokens.contains(&"cd".to_string()));
        assert!(tokens.contains(&"ef".to_string()));
    }

    #[test]
    fn tokenize_returns_empty_for_blank_input() {
        assert!(Bm25Index::tokenize("").is_empty());
        assert!(Bm25Index::tokenize("   ").is_empty());
        assert!(Bm25Index::tokenize("fn let mut").is_empty());
    }

    #[test]
    fn add_and_score_ranks_matching_documents() {
        let mut index = Bm25Index::new();
        index.add_document("doc1", "authentication token validation");
        index.add_document("doc2", "database connection pool");
        index.add_document("doc3", "token refresh mechanism");

        let scores = index.score("token");
        assert!(scores.contains_key("doc1"));
        assert!(scores.contains_key("doc3"));
        assert!(!scores.contains_key("doc2"));
        assert!(scores["doc1"] > 0.0);
    }

    #[test]
    fn score_returns_empty_map_for_unknown_query_terms() {
        let mut index = Bm25Index::new();
        index.add_document("doc1", "hello world");
        let scores = index.score("zzzzz");
        assert!(scores.is_empty());
    }

    #[test]
    fn add_document_replaces_existing_entry() {
        let mut index = Bm25Index::new();
        index.add_document("doc1", "alpha beta");
        index.add_document("doc1", "gamma delta");

        assert_eq!(index.len(), 1);
        let scores = index.score("alpha");
        assert!(scores.is_empty(), "old content should be gone after replacement");
        let scores = index.score("gamma");
        assert!(scores.contains_key("doc1"));
    }

    #[test]
    fn remove_document_cleans_posting_lists() {
        let mut index = Bm25Index::new();
        index.add_document("doc1", "shared_term unique_one");
        index.add_document("doc2", "shared_term unique_two");

        index.remove_document("doc1");
        assert_eq!(index.len(), 1);

        let scores = index.score("unique_one");
        assert!(scores.is_empty());

        let scores = index.score("shared_term");
        assert_eq!(scores.len(), 1);
        assert!(scores.contains_key("doc2"));
    }

    #[test]
    fn remove_document_of_unknown_id_is_noop() {
        let mut index = Bm25Index::new();
        index.add_document("doc1", "hello world");
        index.remove_document("nonexistent");
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn lru_eviction_caps_posting_list_length() {
        let mut index = Bm25Index::with_max_postings(3);

        for i in 0..5 {
            index.add_document(&format!("doc{}", i), "common_term unique_word");
        }

        let (doc_freq, postings) = index.postings.get("common_term").unwrap();
        assert_eq!(*doc_freq, 3);
        assert_eq!(postings.len(), 3);

        let remaining_ids: Vec<&String> = postings.iter().map(|(id, _)| id).collect();
        assert!(!remaining_ids.contains(&&"doc0".to_string()));
        assert!(!remaining_ids.contains(&&"doc1".to_string()));
        assert!(remaining_ids.contains(&&"doc2".to_string()));
        assert!(remaining_ids.contains(&&"doc3".to_string()));
        assert!(remaining_ids.contains(&&"doc4".to_string()));
    }

    #[test]
    fn lru_eviction_with_limit_one_keeps_only_latest() {
        let mut index = Bm25Index::with_max_postings(1);
        index.add_document("first", "keyword");
        index.add_document("second", "keyword");
        index.add_document("third", "keyword");

        let (_, postings) = index.postings.get("keyword").unwrap();
        assert_eq!(postings.len(), 1);
        assert_eq!(postings[0].0, "third");
    }

    #[test]
    fn memory_stats_reflect_corpus_state() {
        let mut index = Bm25Index::new();
        index.add_document("doc1", "hello world");
        index.add_document("doc2", "hello rust");

        let stats = index.memory_stats();
        assert_eq!(stats.doc_count, 2);
        assert!(stats.term_count >= 3);
        assert!(stats.total_postings >= 3);
    }

    #[test]
    fn snapshot_roundtrip_preserves_scores() {
        let mut original = Bm25Index::new();
        original.add_document("doc1", "authentication token validation");
        original.add_document("doc2", "database connection pool");
        original.add_document("doc3", "token refresh mechanism");

        let snapshot = original.to_snapshot();
        let restored = Bm25Index::from_snapshot(snapshot);

        assert_eq!(restored.len(), original.len());
        assert_eq!(restored.memory_stats().term_count, original.memory_stats().term_count);

        let original_scores = original.score("token");
        let restored_scores = restored.score("token");
        assert_eq!(original_scores.len(), restored_scores.len());
        for (doc, score) in &original_scores {
            let restored_score = restored_scores.get(doc).copied().unwrap_or(0.0);
            assert!(
                (score - restored_score).abs() < 1e-6,
                "score mismatch for {}: {} vs {}",
                doc,
                score,
                restored_score
            );
        }
    }

    #[test]
    fn snapshot_roundtrip_preserves_eviction_cap() {
        let mut original = Bm25Index::with_max_postings(2);
        original.add_document("a", "term");
        original.add_document("b", "term");
        original.add_document("c", "term");

        let restored = Bm25Index::from_snapshot(original.to_snapshot());
        assert_eq!(restored.max_postings_per_term, 2);

        // Adding one more document should still evict the oldest.
        let mut restored = restored;
        restored.add_document("d", "term");
        let (_, postings) = restored.postings.get("term").unwrap();
        assert_eq!(postings.len(), 2);
    }

    #[test]
    fn build_chunk_content_prefers_signature_then_snippet_then_name() {
        let node = make_node("n1", "my_func", "src/a.rs", "fn my_func()", 1, 5);
        assert_eq!(
            build_chunk_content(&node, "body line 1\nbody line 2"),
            "fn my_func()\nbody line 1\nbody line 2"
        );

        let no_snippet = make_node("n2", "my_func", "src/a.rs", "fn my_func()", 0, 0);
        assert_eq!(build_chunk_content(&no_snippet, ""), "fn my_func()");

        let no_sig = make_node("n3", "my_func", "src/a.rs", "", 1, 3);
        assert_eq!(build_chunk_content(&no_sig, "body"), "body");

        let empty = make_node("n4", "my_func", "src/a.rs", "", 0, 0);
        assert_eq!(build_chunk_content(&empty, ""), "my_func");
    }

    #[test]
    fn extract_code_snippet_handles_out_of_range_lines() {
        let lines = vec!["line1".to_string(), "line2".to_string(), "line3".to_string()];

        let node = make_node("n1", "f", "f.rs", "", 1, 2);
        assert_eq!(extract_code_snippet(&node, Some(&lines)), "line1\nline2");

        let node_oob = make_node("n2", "f", "f.rs", "", 10, 20);
        assert_eq!(extract_code_snippet(&node_oob, Some(&lines)), "");

        let node_zero = make_node("n3", "f", "f.rs", "", 0, 0);
        assert_eq!(extract_code_snippet(&node_zero, Some(&lines)), "");

        let node_no_lines = make_node("n4", "f", "f.rs", "", 1, 3);
        assert_eq!(extract_code_snippet(&node_no_lines, None), "");
    }

    #[tokio::test]
    async fn search_index_remove_chunk_clears_all_structures() {
        use irvin_pipeline::LinearIndex;

        let config = Arc::new(irvin_config::SearchSubsystemConfig::default());
        let search_config = Arc::new(SearchConfig::from_subsystem(&config));

        let index = SearchIndex {
            vector_index: Arc::new(LinearIndex::default()),
            key_map: Arc::new(DashMap::new()),
            reverse_map: Arc::new(DashMap::new()),
            next_key: Arc::new(AtomicU64::new(1)),
            embeddings_cache: Arc::new(DashMap::new()),
            text_index: Arc::new(RwLock::new(Bm25Index::new())),
            metadata: Arc::new(DashMap::new()),
            storage_path: PathBuf::from("/tmp/unused"),
            stats: Arc::new(RwLock::new(SearchStats::default())),
            config,
            search_config,
        };

        index.metadata.insert(
            "doc1".to_string(),
            SearchChunk {
                id: "doc1".to_string(),
                node_id: "doc1".to_string(),
                file_path: "src/a.rs".to_string(),
                content: "authentication token validation".to_string(),
                entity_type: EntityType::Function,
                name: "validate".to_string(),
                signature: "fn validate()".to_string(),
                relations: Vec::new(),
                line_start: 1,
                line_end: 5,
            },
        );
        index.text_index.write().add_document("doc1", "authentication token validation");
        index.embeddings_cache.insert("doc1".to_string(), vec![0.1, 0.2, 0.3]);
        index.reverse_map.insert("doc1".to_string(), 42);
        index.key_map.insert(42, "doc1".to_string());

        index.remove_chunk("doc1").await.unwrap();

        assert!(index.metadata.is_empty());
        assert!(index.text_index.read().is_empty());
        assert!(index.embeddings_cache.is_empty());
        assert!(index.reverse_map.is_empty());
        assert!(index.key_map.is_empty());
    }

    #[tokio::test]
    async fn search_index_remove_chunk_is_noop_for_unknown_id() {
        use irvin_pipeline::LinearIndex;

        let config = Arc::new(irvin_config::SearchSubsystemConfig::default());
        let search_config = Arc::new(SearchConfig::from_subsystem(&config));

        let index = SearchIndex {
            vector_index: Arc::new(LinearIndex::default()),
            key_map: Arc::new(DashMap::new()),
            reverse_map: Arc::new(DashMap::new()),
            next_key: Arc::new(AtomicU64::new(1)),
            embeddings_cache: Arc::new(DashMap::new()),
            text_index: Arc::new(RwLock::new(Bm25Index::new())),
            metadata: Arc::new(DashMap::new()),
            storage_path: PathBuf::from("/tmp/unused"),
            stats: Arc::new(RwLock::new(SearchStats::default())),
            config,
            search_config,
        };

        index.metadata.insert("doc1".to_string(), SearchChunk {
            id: "doc1".to_string(),
            node_id: "doc1".to_string(),
            file_path: "src/a.rs".to_string(),
            content: "hello".to_string(),
            entity_type: EntityType::Function,
            name: "hello".to_string(),
            signature: String::new(),
            relations: Vec::new(),
            line_start: 0,
            line_end: 0,
        });

        // Removing an unknown id must not touch the existing entry.
        index.remove_chunk("nonexistent").await.unwrap();
        assert_eq!(index.metadata.len(), 1);
    }

    #[cfg(feature = "hnsw")]
    #[tokio::test]
    async fn hnsw_index_crud_operations_and_vector_index_trait() {
        let hnsw = HnswIndex::new(384, 16, 100, 100).unwrap();
        assert!(hnsw.is_empty());
        assert_eq!(hnsw.len(), 0);

        let vec1 = vec![0.1; 384];
        let vec2 = vec![-0.1; 384];

        hnsw.add(1, &vec1).await.unwrap();
        hnsw.add(2, &vec2).await.unwrap();

        assert_eq!(hnsw.len(), 2);
        assert!(!hnsw.is_empty());

        let results = hnsw.search(&vec1, 2).await.unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 1);

        hnsw.remove(1).await.unwrap();

        let after_remove = hnsw.search(&vec1, 2).await.unwrap();
        let found_removed = after_remove.iter().any(|(k, _)| *k == 1);
        assert!(
            !found_removed,
            "key 1 must not appear in search results after remove()"
        );
    }
}
