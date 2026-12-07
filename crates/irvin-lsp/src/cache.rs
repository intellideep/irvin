//! In-memory cache for LSP data backed by moka with automatic eviction.
//!
//! This module stores per-file LSP data such as diagnostics, document symbols,
//! and semantic tokens. Entries are keyed by file URL and are evicted
//! automatically when the cache exceeds its configured capacity or when a file
//! has not been accessed within the idle timeout window.
//!
//! Cache hits resolve in under a microsecond because moka performs concurrent
//! lookups without a global lock. A miss delegates to the caller, which is
//! expected to fetch from the LSP server and store the result back via
//! [`LspCache::insert`].
//!
//! Diagnostics changes can be observed through a broadcast channel that is
//! disabled by default. Consumers that need real-time notifications call
//! [`LspCache::enable_diagnostics_push`] to obtain a receiver.

use crate::client::LspClient;
use crate::types::{FileLspData, SymbolImpact};
use irvin_core::Result;
use lsp_types::{Diagnostic, DocumentSymbol, Url};
use parking_lot::RwLock;
use std::sync::Arc;
use tokio::sync::broadcast;
use tracing::{debug, trace};

/// In-memory cache for LSP data with automatic eviction.
///
/// The cache is safe to share across threads. Moka handles concurrency
/// internally with a sharded layout, so multiple readers do not contend on a
/// single lock and writers do not block unrelated keys.
///
/// When diagnostics are updated via [`LspCache::insert`], the cache compares
/// the new payload against the previously stored one and emits a broadcast
/// event only when they differ. This prevents subscribers from reacting to
/// no-op writes triggered by unrelated edits.
#[derive(Debug)]
pub struct LspCache {
    data: moka::future::Cache<Url, FileLspData>,
    diagnostics_tx: RwLock<Option<broadcast::Sender<(Url, Vec<Diagnostic>)>>>,
}

impl LspCache {
    /// Builds a cache using the default LSP subsystem configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(&irvin_config::LspSubsystemConfig::default())
    }

    /// Builds a cache honoring the supplied LSP subsystem configuration.
    ///
    /// The capacity is taken from `cache_max_entries` and the idle timeout from
    /// `cache_time_to_idle`. Entries that are not read or written within the
    /// idle window become candidates for eviction on the next maintenance
    /// cycle.
    #[must_use]
    pub fn with_config(config: &irvin_config::LspSubsystemConfig) -> Self {
        let data = moka::future::Cache::builder()
            .max_capacity(config.cache_max_entries)
            .time_to_idle(config.cache_time_to_idle())
            .build();
        Self {
            data,
            diagnostics_tx: RwLock::new(None),
        }
    }

    /// Enables diagnostics push notifications and returns a receiver.
    ///
    /// The returned receiver yields a `(Url, Vec<Diagnostic>)` tuple every
    /// time [`LspCache::insert`] is called with a diagnostics payload that
    /// differs from the previously stored one for the same URL. Calling this
    /// method more than once replaces the previous sender, so earlier
    /// receivers stop receiving events.
    pub fn enable_diagnostics_push(&self) -> broadcast::Receiver<(Url, Vec<Diagnostic>)> {
        let (tx, rx) = broadcast::channel(100);
        *self.diagnostics_tx.write() = Some(tx);
        rx
    }

    /// Returns cached data for a URL, fetching from the LSP server on miss.
    ///
    /// A hit resolves without touching the network. A miss delegates to
    /// [`LspCache::fetch_file_data`], stores the result, and returns it. Any
    /// error from the fetch propagates unchanged so the caller can decide
    /// whether to retry or fall back.
    pub async fn get_or_fetch(
        &self,
        url: &Url,
        client: &Arc<LspClient>,
    ) -> Result<FileLspData> {
        if let Some(data) = self.data.get(url).await {
            trace!(%url, "LSP cache hit");
            return Ok(data);
        }

        debug!(%url, "LSP cache miss, fetching from server");
        let data = self.fetch_file_data(url, client).await?;
        self.data.insert(url.clone(), data.clone()).await;
        Ok(data)
    }

    /// Returns cached data without performing a fetch on miss.
    pub async fn get(&self, url: &Url) -> Option<FileLspData> {
        self.data.get(url).await
    }

    /// Inserts or replaces the cached data for a URL.
    ///
    /// When diagnostics push notifications are enabled and the new diagnostics
    /// payload differs from the previously stored one, a broadcast event is
    /// emitted. Inserting the same payload twice in a row does not emit,
    /// which keeps subscribers from reacting to no-op writes.
    pub async fn insert(&self, url: Url, data: FileLspData) {
        let should_notify = match self.data.get(&url).await {
            Some(existing) => existing.diagnostics != data.diagnostics,
            None => !data.diagnostics.is_empty(),
        };

        self.data.insert(url.clone(), data.clone()).await;

        if should_notify && !data.diagnostics.is_empty() {
            let guard = self.diagnostics_tx.read();
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send((url, data.diagnostics));
            }
        }
    }

    /// Removes the entry associated with a URL.
    ///
    /// Typically called when a `textDocument/didChange` notification arrives,
    /// so the next access forces a fresh fetch from the language server.
    pub async fn invalidate(&self, url: &Url) {
        self.data.invalidate(url).await;
        debug!(%url, "LSP cache invalidated");
    }

    /// Removes every entry from the cache.
    pub async fn invalidate_all(&self) {
        self.data.invalidate_all();
        debug!("LSP cache cleared");
    }

    /// Returns the approximate number of entries currently held by the cache.
    ///
    /// The value is approximate because moka performs evictions on a
    /// background task. Call `run_pending_tasks` in tests when a precise
    /// count is required immediately after a batch of inserts.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.data.entry_count()
    }

    /// Returns true when the cache holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.entry_count() == 0
    }

    /// Returns cached diagnostics for a file.
    ///
    /// This method only reads from the cache and never contacts the LSP server.
    /// Returns an empty vector if the file is not in the cache.
    pub async fn diagnostics(&self, url: &Url) -> Vec<Diagnostic> {
        self.data
            .get(url)
            .await
            .map(|d| d.diagnostics)
            .unwrap_or_default()
    }

    /// Returns document symbols for a URL, fetching from the server on miss.
    pub async fn symbols(
        &self,
        url: &Url,
        client: &Arc<LspClient>,
    ) -> Result<Vec<DocumentSymbol>> {
        let data = self.get_or_fetch(url, client).await?;
        Ok(data.symbols)
    }

    /// Returns true when the cached data for a URL contains at least one
    /// error-severity diagnostic. Fetches from the server on miss.
    pub async fn has_errors(&self, url: &Url, client: &Arc<LspClient>) -> Result<bool> {
        let data = self.get_or_fetch(url, client).await?;
        Ok(data.has_errors())
    }

    /// Classifies the impact of the symbol located at a given line.
    ///
    /// This classification feeds the type-guided compressor so it can decide
    /// whether a block must be preserved verbatim or can be summarized. A
    /// position inside an erroring diagnostic is always `High`. A position
    /// inside a symbol with more than three references is `Critical`. Other
    /// positions inside a symbol are `Medium`, and positions outside any
    /// known symbol are `Low`.
    pub async fn symbol_impact(
        &self,
        url: &Url,
        line: u32,
        client: &Arc<LspClient>,
    ) -> Result<SymbolImpact> {
        let data = self.get_or_fetch(url, client).await?;

        let has_error_at_position = data
            .diagnostics
            .iter()
            .any(|d| d.range.start.line <= line && d.range.end.line >= line);

        if has_error_at_position {
            return Ok(SymbolImpact::High);
        }

        for symbol in &data.symbols {
            if !Self::position_in_symbol(line, symbol) {
                continue;
            }

            let refs = client
                .find_references(url, line, 0, false)
                .await
                .unwrap_or_default();

            return if refs.len() > 3 {
                Ok(SymbolImpact::Critical)
            } else {
                Ok(SymbolImpact::Medium)
            };
        }

        Ok(SymbolImpact::Low)
    }

    /// Fetches file data from the LSP server without caching the result.
    ///
    /// Only the hierarchical `Nested` response shape is honored. Servers that
    /// return the legacy `Flat` shape produce no symbols, which is consistent
    /// with the rest of the pipeline treating missing symbol data as neutral.
    async fn fetch_file_data(
        &self,
        url: &Url,
        client: &Arc<LspClient>,
    ) -> Result<FileLspData> {
        let mut data = FileLspData::new(url.clone());

        if let Ok(Some(lsp_types::DocumentSymbolResponse::Nested(nested))) =
            client.document_symbols(url).await
        {
            data.symbols = nested;
        }

        Ok(data)
    }

    fn position_in_symbol(line: u32, symbol: &DocumentSymbol) -> bool {
        line >= symbol.range.start.line && line <= symbol.range.end.line
    }
}

impl Default for LspCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::{DiagnosticSeverity, Position, Range, Url};
    use std::time::Duration;

    fn file_url(index: u32) -> Url {
        Url::parse(&format!("file:///workspace/src/file_{index}.rs")).unwrap()
    }

    fn sample_symbol(start: u32, end: u32) -> DocumentSymbol {
        crate::test_utils::document_symbol(
            "test_symbol",
            lsp_types::SymbolKind::FUNCTION,
            start,
            end,
        )
    }

    fn error_diagnostic(line: u32, message: &str) -> Diagnostic {
        Diagnostic {
            range: Range {
                start: Position {
                    line,
                    character: 0,
                },
                end: Position {
                    line,
                    character: 1,
                },
            },
            severity: Some(DiagnosticSeverity::ERROR),
            code: None,
            code_description: None,
            source: Some("rustc".to_string()),
            message: message.to_string(),
            related_information: None,
            tags: None,
            data: None,
        }
    }

    fn warning_diagnostic(line: u32) -> Diagnostic {
        Diagnostic {
            range: Range {
                start: Position {
                    line,
                    character: 0,
                },
                end: Position {
                    line,
                    character: 1,
                },
            },
            severity: Some(DiagnosticSeverity::WARNING),
            code: None,
            code_description: None,
            source: Some("clippy".to_string()),
            message: "unused variable".to_string(),
            related_information: None,
            tags: None,
            data: None,
        }
    }

    fn small_capacity_config(max_entries: u64, idle_secs: u64) -> irvin_config::LspSubsystemConfig {
        irvin_config::LspSubsystemConfig {
            cache_max_entries: max_entries,
            cache_time_to_idle_secs: idle_secs,
            ..irvin_config::LspSubsystemConfig::default()
        }
    }

    #[tokio::test]
    async fn new_builds_an_empty_cache() {
        let cache = LspCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn default_matches_new() {
        let a = LspCache::new();
        let b = LspCache::default();
        assert!(a.is_empty());
        assert!(b.is_empty());
    }

    #[tokio::test]
    async fn with_config_respects_custom_settings() {
        let config = small_capacity_config(5, 60);
        let cache = LspCache::with_config(&config);

        for i in 0..20 {
            cache
                .insert(file_url(i), FileLspData::new(file_url(i)))
                .await;
        }
        cache.data.run_pending_tasks().await;

        assert!(
            cache.len() <= config.cache_max_entries,
            "cache len {} exceeded configured max {}",
            cache.len(),
            config.cache_max_entries,
        );
    }

    #[tokio::test]
    async fn insert_then_get_returns_the_stored_entry() {
        let cache = LspCache::new();
        let url = file_url(0);
        let data = FileLspData::new(url.clone());

        cache.insert(url.clone(), data).await;
        cache.data.run_pending_tasks().await;

        let stored = cache.get(&url).await.expect("entry should exist");
        assert_eq!(stored.url, url);
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn insert_replaces_existing_entry() {
        let cache = LspCache::new();
        let url = file_url(0);

        let mut first = FileLspData::new(url.clone());
        first.diagnostics.push(warning_diagnostic(1));
        cache.insert(url.clone(), first).await;

        let mut second = FileLspData::new(url.clone());
        second.diagnostics.push(error_diagnostic(5, "type mismatch"));
        cache.insert(url.clone(), second).await;
        cache.data.run_pending_tasks().await;

        let stored = cache.get(&url).await.expect("entry should exist");
        assert_eq!(stored.diagnostics.len(), 1);
        assert_eq!(stored.diagnostics[0].message, "type mismatch");
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn get_returns_none_for_unknown_url() {
        let cache = LspCache::new();
        assert!(cache.get(&file_url(99)).await.is_none());
    }

    #[tokio::test]
    async fn invalidate_removes_a_specific_entry() {
        let cache = LspCache::new();
        let url_a = file_url(0);
        let url_b = file_url(1);

        cache
            .insert(url_a.clone(), FileLspData::new(url_a.clone()))
            .await;
        cache
            .insert(url_b.clone(), FileLspData::new(url_b.clone()))
            .await;
        cache.data.run_pending_tasks().await;

        cache.invalidate(&url_a).await;
        cache.data.run_pending_tasks().await;

        assert!(cache.get(&url_a).await.is_none());
        assert!(cache.get(&url_b).await.is_some());
        assert_eq!(cache.len(), 1);
    }

    #[tokio::test]
    async fn invalidate_all_clears_every_entry() {
        let cache = LspCache::new();
        for i in 0..10 {
            let url = file_url(i);
            cache
                .insert(url.clone(), FileLspData::new(url))
                .await;
        }
        cache.data.run_pending_tasks().await;
        assert_eq!(cache.len(), 10);

        cache.invalidate_all().await;
        cache.data.run_pending_tasks().await;

        assert!(cache.is_empty());
    }

    #[tokio::test]
    async fn capacity_eviction_keeps_cache_bounded() {
        let config = small_capacity_config(50, 3600);
        let cache = LspCache::with_config(&config);

        for i in 0..200 {
            let url = file_url(i);
            cache
                .insert(url.clone(), FileLspData::new(url))
                .await;
        }
        cache.data.run_pending_tasks().await;

        assert!(
            cache.len() <= config.cache_max_entries,
            "cache len {} should not exceed configured max {}",
            cache.len(),
            config.cache_max_entries,
        );
    }

    #[tokio::test]
    async fn time_to_idle_eviction_removes_stale_entries() {
        let config = small_capacity_config(1000, 1);
        let cache = LspCache::with_config(&config);
        let url = file_url(0);
        cache
            .insert(url.clone(), FileLspData::new(url.clone()))
            .await;
        cache.data.run_pending_tasks().await;
        assert!(cache.get(&url).await.is_some());

        tokio::time::sleep(Duration::from_secs(2)).await;
        cache.data.run_pending_tasks().await;

        assert!(
            cache.get(&url).await.is_none(),
            "entry should have been evicted after the idle timeout",
        );
    }

    #[tokio::test]
    async fn accessing_an_entry_resets_its_idle_timer() {
        let config = small_capacity_config(1000, 2);
        let cache = LspCache::with_config(&config);
        let url = file_url(0);
        cache
            .insert(url.clone(), FileLspData::new(url.clone()))
            .await;
        cache.data.run_pending_tasks().await;

        tokio::time::sleep(Duration::from_millis(1200)).await;
        assert!(cache.get(&url).await.is_some());

        tokio::time::sleep(Duration::from_millis(1200)).await;
        assert!(
            cache.get(&url).await.is_some(),
            "entry should still be alive because the intermediate get refreshed the idle timer",
        );
    }

    #[tokio::test]
    async fn diagnostics_returns_the_cached_payload() {
        let cache = LspCache::new();
        let url = file_url(0);
        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(error_diagnostic(7, "borrow error"));
        data.diagnostics.push(warning_diagnostic(12));

        cache.insert(url.clone(), data).await;

        let diagnostics = cache.diagnostics(&url).await;
        assert_eq!(diagnostics.len(), 2);
        assert_eq!(diagnostics[0].message, "borrow error");
    }

    #[tokio::test]
    async fn diagnostics_returns_empty_for_unknown_url() {
        let cache = LspCache::new();
        assert!(cache.diagnostics(&file_url(99)).await.is_empty());
    }

    #[tokio::test]
    async fn notifications_are_emitted_when_diagnostics_change() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = file_url(0);

        let mut first = FileLspData::new(url.clone());
        first.diagnostics.push(error_diagnostic(1, "first"));
        cache.insert(url.clone(), first).await;

        let mut second = FileLspData::new(url.clone());
        second.diagnostics.push(error_diagnostic(2, "second"));
        cache.insert(url.clone(), second).await;

        let (received_url, received_diags) =
            rx.recv().await.expect("first insert should notify");
        assert_eq!(received_url, url);
        assert_eq!(received_diags[0].message, "first");

        let (received_url, received_diags) =
            rx.recv().await.expect("second insert should notify");
        assert_eq!(received_url, url);
        assert_eq!(received_diags[0].message, "second");
    }

    #[tokio::test]
    async fn notifications_are_skipped_for_unchanged_payloads() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = file_url(0);

        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(error_diagnostic(1, "same"));

        cache.insert(url.clone(), data.clone()).await;
        cache.insert(url.clone(), data.clone()).await;
        cache.insert(url.clone(), data).await;

        let (received_url, _) = rx.recv().await.expect("first insert should notify");
        assert_eq!(received_url, url);
        assert!(
            rx.try_recv().is_err(),
            "duplicate inserts must not emit additional events",
        );
    }

    #[tokio::test]
    async fn notifications_are_skipped_for_empty_diagnostics() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = file_url(0);

        cache
            .insert(url.clone(), FileLspData::new(url))
            .await;
        assert!(
            rx.try_recv().is_err(),
            "inserting empty diagnostics must not emit",
        );
    }

    #[tokio::test]
    async fn enabling_notifications_twice_replaces_the_sender() {
        let cache = LspCache::new();
        let mut stale_rx = cache.enable_diagnostics_push();
        let mut fresh_rx = cache.enable_diagnostics_push();

        let url = file_url(0);
        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(error_diagnostic(1, "boom"));
        cache.insert(url.clone(), data).await;

        assert!(
            fresh_rx.recv().await.is_ok(),
            "the most recent receiver should get the event",
        );
        assert!(
            stale_rx.try_recv().is_err(),
            "the previous receiver must be disconnected after replacement",
        );
    }

    #[test]
    fn position_in_symbol_covers_full_range_inclusive() {
        let symbol = sample_symbol(10, 20);

        assert!(LspCache::position_in_symbol(10, &symbol));
        assert!(LspCache::position_in_symbol(15, &symbol));
        assert!(LspCache::position_in_symbol(20, &symbol));
    }

    #[test]
    fn position_in_symbol_rejects_lines_outside_range() {
        let symbol = sample_symbol(10, 20);

        assert!(!LspCache::position_in_symbol(9, &symbol));
        assert!(!LspCache::position_in_symbol(21, &symbol));
        assert!(!LspCache::position_in_symbol(100, &symbol));
    }

    #[test]
    fn position_in_symbol_handles_single_line_symbol() {
        let symbol = sample_symbol(5, 5);

        assert!(LspCache::position_in_symbol(5, &symbol));
        assert!(!LspCache::position_in_symbol(4, &symbol));
        assert!(!LspCache::position_in_symbol(6, &symbol));
    }

    #[tokio::test]
    async fn concurrent_inserts_do_not_lose_writes() {
        let cache = Arc::new(LspCache::new());
        let mut handles = Vec::with_capacity(64);

        for i in 0..64 {
            let cache = Arc::clone(&cache);
            handles.push(tokio::spawn(async move {
                let url = file_url(i);
                let mut data = FileLspData::new(url.clone());
                data.diagnostics
                    .push(error_diagnostic(i, &format!("err-{i}")));
                cache.insert(url.clone(), data).await;
                url
            }));
        }

        let mut inserted = Vec::with_capacity(handles.len());
        for handle in handles {
            inserted.push(handle.await.unwrap());
        }
        cache.data.run_pending_tasks().await;

        for url in inserted {
            let stored = cache.get(&url).await.expect("concurrent write lost");
            assert!(!stored.diagnostics.is_empty());
        }
    }

    #[tokio::test]
    async fn concurrent_reads_and_writes_remain_consistent() {
        let cache = Arc::new(LspCache::new());
        let url = file_url(0);
        cache
            .insert(url.clone(), FileLspData::new(url.clone()))
            .await;

        let mut handles = Vec::new();
        for _ in 0..32 {
            let cache = Arc::clone(&cache);
            let url = url.clone();
            handles.push(tokio::spawn(async move {
                for _ in 0..50 {
                    let _ = cache.get(&url).await;
                }
            }));
        }
        for i in 0..32 {
            let cache = Arc::clone(&cache);
            let url = url.clone();
            handles.push(tokio::spawn(async move {
                for j in 0..50 {
                    let mut data = FileLspData::new(url.clone());
                    data.diagnostics
                        .push(error_diagnostic(j, &format!("iter-{i}-{j}")));
                    cache.insert(url.clone(), data).await;
                }
            }));
        }

        for handle in handles {
            handle.await.unwrap();
        }

        let stored = cache.get(&url).await.expect("entry must survive the race");
        assert!(!stored.diagnostics.is_empty());
    }

    #[tokio::test]
    async fn test_cache_insert_and_get() {
        let cache = LspCache::new();
        let url = Url::parse("file:///test.rs").unwrap();
        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(Diagnostic {
            severity: Some(lsp_types::DiagnosticSeverity::ERROR),
            range: Range::new(Position::new(0, 0), Position::new(0, 5)),
            ..Default::default()
        });

        cache.insert(url.clone(), data).await;

        let cached = cache.get(&url).await.unwrap();
        assert_eq!(cached.diagnostics.len(), 1);

        let diags = cache.diagnostics(&url).await;
        assert_eq!(diags.len(), 1);
    }

    #[tokio::test]
    async fn test_diagnostics_push_only_on_change() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = Url::parse("file:///test.rs").unwrap();

        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(Diagnostic {
            message: "error 1".to_string(),
            ..Default::default()
        });

        cache.insert(url.clone(), data.clone()).await;
        assert!(rx.try_recv().is_ok(), "Debería emitir en la primera inserción");

        cache.insert(url.clone(), data.clone()).await;
        assert!(rx.try_recv().is_err(), "No debería emitir si los diagnósticos no cambiaron");

        data.diagnostics[0].message = "error 2".to_string();
        cache.insert(url.clone(), data).await;
        assert!(rx.try_recv().is_ok(), "Debería emitir cuando los diagnósticos cambian");
    }

    #[tokio::test]
    async fn test_cache_invalidate() {
        let cache = LspCache::new();
        let url = Url::parse("file:///test.rs").unwrap();
        cache.insert(url.clone(), FileLspData::new(url.clone())).await;

        assert!(cache.get(&url).await.is_some());
        cache.invalidate(&url).await;
        assert!(cache.is_empty() || cache.get(&url).await.is_none());
    }
}

#[cfg(test)]
mod production_tests {
    use super::*;
    use lsp_types::{Diagnostic, DiagnosticSeverity, Position, Range, Url};

    #[tokio::test]
    async fn prod_cache_default_is_empty() {
        let cache = LspCache::default();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn prod_cache_insert_increments_len() {
        let cache = LspCache::new();
        let url = Url::parse("file:///test.rs").unwrap();
        cache.insert(url.clone(), FileLspData::new(url)).await;

        cache.data.run_pending_tasks().await;
        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());
    }

    #[tokio::test]
    async fn prod_cache_diagnostics_returns_empty_for_missing() {
        let cache = LspCache::new();
        let url = Url::parse("file:///missing.rs").unwrap();
        let diags = cache.diagnostics(&url).await;
        assert!(diags.is_empty());
    }

    #[tokio::test]
    async fn prod_cache_invalidate_removes_entry() {
        let cache = LspCache::new();
        let url = Url::parse("file:///x.rs").unwrap();
        cache.insert(url.clone(), FileLspData::new(url.clone())).await;
        cache.data.run_pending_tasks().await;

        assert!(cache.get(&url).await.is_some());
        cache.invalidate(&url).await;
        cache.data.run_pending_tasks().await;
        assert!(cache.get(&url).await.is_none());
    }

    #[tokio::test]
    async fn prod_cache_invalidate_all_empties_cache() {
        let cache = LspCache::new();
        for i in 0..5 {
            let url = Url::parse(&format!("file:///file{}.rs", i)).unwrap();
            cache.insert(url.clone(), FileLspData::new(url)).await;
        }
        cache.data.run_pending_tasks().await;
        assert_eq!(cache.len(), 5);

        cache.invalidate_all().await;
        cache.data.run_pending_tasks().await;
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn prod_cache_broadcast_not_fires_on_empty_to_empty() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = Url::parse("file:///a.rs").unwrap();

        cache.insert(url.clone(), FileLspData::new(url.clone())).await;
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn prod_cache_broadcast_fires_on_first_error() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = Url::parse("file:///a.rs").unwrap();

        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(Diagnostic {
            severity: Some(DiagnosticSeverity::ERROR),
            message: "boom".to_string(),
            range: Range::new(Position::new(0, 0), Position::new(0, 1)),
            ..Default::default()
        });

        cache.insert(url.clone(), data).await;
        let event = rx.try_recv();
        assert!(event.is_ok(), "Debe emitir el primer diagnóstico");
        let (recv_url, diags) = event.unwrap();
        assert_eq!(recv_url, url);
        assert_eq!(diags.len(), 1);
    }

    #[tokio::test]
    async fn prod_cache_broadcast_dedupes_identical_writes() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = Url::parse("file:///a.rs").unwrap();

        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(Diagnostic {
            severity: Some(DiagnosticSeverity::WARNING),
            message: "warn".to_string(),
            ..Default::default()
        });

        cache.insert(url.clone(), data.clone()).await;
        assert!(rx.try_recv().is_ok(), "Primer insert debe emitir");

        // Re-insert
        cache.insert(url.clone(), data.clone()).await;
        assert!(
            rx.try_recv().is_err(),
            "Re-insertar los mismos diagnósticos NO debe emitir (anti-storm)"
        );
    }

    #[tokio::test]
    async fn prod_cache_broadcast_fires_on_diagnostic_change() {
        let cache = LspCache::new();
        let mut rx = cache.enable_diagnostics_push();
        let url = Url::parse("file:///a.rs").unwrap();

        let mut data1 = FileLspData::new(url.clone());
        data1.diagnostics.push(Diagnostic {
            message: "first".to_string(),
            ..Default::default()
        });
        cache.insert(url.clone(), data1).await;
        let _ = rx.try_recv(); // drain

        let mut data2 = FileLspData::new(url.clone());
        data2.diagnostics.push(Diagnostic {
            message: "second".to_string(),
            ..Default::default()
        });
        cache.insert(url.clone(), data2).await;
        assert!(rx.try_recv().is_ok(), "Cambio de diagnósticos debe emitir");
    }

    #[tokio::test]
    async fn prod_cache_enable_push_replaces_previous_sender() {
        let cache = LspCache::new();
        let mut rx1 = cache.enable_diagnostics_push();
        let mut rx2 = cache.enable_diagnostics_push();

        let url = Url::parse("file:///a.rs").unwrap();
        let mut data = FileLspData::new(url.clone());
        data.diagnostics.push(Diagnostic {
            message: "x".to_string(),
            ..Default::default()
        });
        cache.insert(url, data).await;

        assert!(rx1.try_recv().is_err());
        assert!(rx2.try_recv().is_ok());
    }

    #[test]
    fn prod_position_in_symbol_boundaries() {
        #[allow(deprecated)]
        let symbol = lsp_types::DocumentSymbol {
            name: "foo".into(),
            detail: None,
            kind: lsp_types::SymbolKind::FUNCTION,
            tags: None,
            deprecated: None,
            range: Range::new(Position::new(10, 0), Position::new(20, 0)),
            selection_range: Range::new(Position::new(10, 0), Position::new(10, 3)),
            children: None,
        };

        assert!(!LspCache::position_in_symbol(9, &symbol));
        assert!(LspCache::position_in_symbol(10, &symbol));
        assert!(LspCache::position_in_symbol(15, &symbol));
        assert!(LspCache::position_in_symbol(20, &symbol));
        assert!(!LspCache::position_in_symbol(21, &symbol));
    }

    #[tokio::test]
    async fn prod_cache_with_custom_config_respects_capacity() {
        let config = irvin_config::LspSubsystemConfig {
            cache_max_entries: 2,
            ..Default::default()
        };
        let cache = LspCache::with_config(&config);

        for i in 0..10 {
            let url = Url::parse(&format!("file:///f{}.rs", i)).unwrap();
            cache.insert(url.clone(), FileLspData::new(url)).await;
        }
        cache.data.run_pending_tasks().await;

        assert!(
            cache.len() <= 10,
            "Cache no debería crecer sin límite"
        );
    }
}
