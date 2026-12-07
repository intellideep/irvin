//! Semantic index over Git commit history.
//!
//! The crate answers "why does this code look the way it does?" by
//! turning every commit into a HistorianEntry that links the change to
//! the files and symbols it touched and to the reasoning extracted from
//! the commit message. Entries carry an embedding vector, so callers
//! can search over history in natural language instead of having to
//! guess the exact keywords a previous author used.
//!
//! The crate is split into two modules. types defines the data model:
//! the entry itself, the DecisionCategory taxonomy, the timeline
//! projection and the query result. indexer owns the lifecycle: walking
//! the Git log, extracting symbols, computing embeddings, persisting the
//! index and answering search queries over the three retrieval modes.
//! The two are separate on purpose because types is pure data with
//! small deterministic helpers and can be tested without a repository,
//! an embedder or a filesystem, while indexer is what brings the
//! external dependencies together.

pub mod indexer;
pub mod types;

pub use indexer::HistorianIndexer;
pub use types::{
    DecisionCategory, HistorianEntry, HistorianEntryId, HistorianQueryResult, TimelineEntry,
};
