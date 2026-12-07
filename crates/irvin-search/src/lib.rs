//! Hybrid search engine for Irvin that combines lexical scoring with dense vector
//! similarity. The crate exposes a single unified entry point, `hybrid_search`,
//! which merges BM25 scores and embedding cosine similarity using a configurable
//! alpha weight, and enriches each hit with a structural subgraph pulled from the
//! code graph so downstream consumers receive both the matching chunk and the
//! surrounding symbols it depends on.
//!
//! The index is built on top of `SearchIndex`, which holds an inverted BM25
//! posting list for fast keyword scoring and a pluggable `VectorIndex` for
//! nearest-neighbor search. Two vector backends are available: a brute-force
//! `LinearIndex` that is always compiled in, and an optional `HnswIndex` gated
//! behind the `hnsw` feature that relies on `usearch` for sub-linear recall on
//! large corpora. The BM25 posting lists are capped per term to bound memory
//! usage on repositories with thousands of files.
//!
//! Persistence is handled by `save_index` and `load_index`, which serialize the
//! metadata, cached embeddings and BM25 snapshot to a single JSON document so
//! the process can boot with a warm index and skip the expensive embedding
//! pass on subsequent runs. When the persisted format version does not match
//! the current one, `load_index` returns `None` and the caller is expected to
//! rebuild from scratch.
//!
//! The only external dependency on the rest of Irvin is the `CodeGraph` used
//! to expand a result into its structural neighborhood and the `SentenceEmbedder`
//! used to encode the query. Both are injected at query time, so the index
//! itself remains free of runtime handles and can be moved across threads.

pub mod config;
pub mod indexer;
pub mod persistence;
pub mod retriever;
pub mod types;

pub use config::{SearchConfig, SearchConfigError};
pub use indexer::{Bm25Index, SearchIndex};
pub use persistence::{load_index, load_index_with_config, save_index};
pub use retriever::{hybrid_search, hybrid_search_with_config};
pub use types::{EntityTypeFilter, SearchChunk, SearchResult, SearchStats};
