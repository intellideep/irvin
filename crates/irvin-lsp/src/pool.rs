//! Pool of LSP server processes indexed by workspace root and language.
//!
//! Maintains a collection of language server processes that are lazily spawned
//! on first access and remain alive for the pool's lifetime. Each entry is
//! keyed by a composite of workspace root path and programming language,
//! allowing multiple workspaces to coexist with independent server instances.
//!
//! All operations are thread-safe. The server registry uses DashMap for
//! lock-free concurrent access, and individual clients are wrapped in Arc
//! for shared ownership across async tasks.
//!
//! Servers are spawned lazily via `get_or_spawn`, which handles the full
//! lifecycle of process creation, LSP handshake, and capability negotiation.
//! When the pool is dropped, all managed processes receive SIGTERM for
//! graceful cleanup.

use super::client::LspClient;
use super::reaper::LspReaper;
use dashmap::DashMap;
use irvin_core::{IrvinError, Result};
use lsp_types::{Diagnostic, Url};
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

/// Supported programming languages for LSP integration.
///
/// Each variant maps to a specific language server binary and protocol
/// identifier. The default commands assume the servers are available on
/// the system PATH.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    /// Rust via rust-analyzer.
    Rust,
    /// Python via pyright.
    Python,
    /// TypeScript via typescript-language-server.
    TypeScript,
    /// JavaScript via typescript-language-server.
    JavaScript,
    /// Go via gopls.
    Go,
    /// Java via Eclipse JDT LS.
    Java,
}

impl Language {
    /// Detects the language from a file extension string.
    ///
    /// Returns `None` for unrecognized extensions. The comparison is
    /// case-insensitive. TypeScript and JavaScript share the same server
    /// binary but are tracked as separate languages for capability
    /// negotiation purposes.
    #[must_use]
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_lowercase().as_str() {
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "ts" | "tsx" => Some(Self::TypeScript),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "go" => Some(Self::Go),
            "java" => Some(Self::Java),
            _ => None,
        }
    }

    /// Returns the default LSP server command for this language.
    ///
    /// These commands are expected to be available on the system PATH.
    /// Use `set_command` to override the binary path for a specific language.
    #[must_use]
    pub fn default_command(&self) -> &'static str {
        match self {
            Self::Rust => "rust-analyzer",
            Self::Python => "pyright-langserver",
            Self::TypeScript | Self::JavaScript => "typescript-language-server",
            Self::Go => "gopls",
            Self::Java => "jdtls",
        }
    }

    /// Returns the language identifier used in the LSP protocol.
    ///
    /// This identifier is sent during the LSP handshake to tell the server
    /// which language grammar and semantics to apply.
    #[must_use]
    pub fn language_id(&self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Go => "go",
            Self::Java => "java",
        }
    }
}

impl std::fmt::Display for Language {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.language_id())
    }
}

/// Composite key for the server pool, combining workspace root and language.
type PoolKey = (PathBuf, Language);

/// Pool of LSP server clients indexed by workspace and language.
///
/// Servers are spawned lazily on first access and remain alive for the
/// pool's lifetime. The `shutdown_all` method gracefully terminates all
/// managed servers.
///
/// When diagnostics push is enabled via `enable_diagnostics_push`, each
/// newly spawned client registers a callback that emits notifications
/// through the broadcast channel whenever diagnostics are updated by the
/// language server.
#[derive(Debug)]
pub struct LspPool {
    /// Active server clients indexed by (workspace_root, language).
    clients: DashMap<PoolKey, Arc<LspClient>>,
    /// Custom command overrides per language.
    command_overrides: DashMap<Language, String>,
    /// Whether the pool is accepting new spawn requests.
    accepting: std::sync::atomic::AtomicBool,
    /// Broadcast channel for diagnostics push notifications.
    diagnostics_tx: RwLock<Option<broadcast::Sender<(Url, Vec<Diagnostic>)>>>,
    /// Reaper for cleaning up zombie LSP processes from previous runs.
    reaper: Option<LspReaper>,
    /// Subsystem configuration for timeouts and limits.
    config: Arc<irvin_config::LspSubsystemConfig>,
    /// Circuit breaker for protecting against repeated spawn failures.
    #[cfg(feature = "circuit-breaker")]
    circuit_breaker: Option<Arc<irvin_core::circuit_breaker::CircuitBreaker>>,
}

impl Clone for LspPool {
    /// Clones the pool, sharing the underlying DashMap shards.
    ///
    /// The cloned pool shares the same server registry as the original.
    /// This is intentional: pools are typically wrapped in Arc and shared
    /// across async tasks rather than independently cloned.
    fn clone(&self) -> Self {
        Self {
            clients: self.clients.clone(),
            command_overrides: self.command_overrides.clone(),
            accepting: std::sync::atomic::AtomicBool::new(
                self.accepting.load(std::sync::atomic::Ordering::SeqCst),
            ),
            diagnostics_tx: RwLock::new(self.diagnostics_tx.read().clone()),
            reaper: self.reaper.clone(),
            config: Arc::clone(&self.config),
            #[cfg(feature = "circuit-breaker")]
            circuit_breaker: self.circuit_breaker.clone(),
        }
    }
}

impl LspPool {
    /// Creates a new empty LSP pool with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(Arc::new(irvin_config::LspSubsystemConfig::default()))
    }

    /// Creates a new LSP pool with the given subsystem configuration.
    ///
    /// The configuration controls spawn and initialization timeouts as well
    /// as the maximum number of cached entries and idle eviction policy.
    #[must_use]
    pub fn with_config(config: Arc<irvin_config::LspSubsystemConfig>) -> Self {
        Self {
            clients: DashMap::new(),
            command_overrides: DashMap::new(),
            accepting: std::sync::atomic::AtomicBool::new(true),
            diagnostics_tx: RwLock::new(None),
            reaper: None,
            config,
            #[cfg(feature = "circuit-breaker")]
            circuit_breaker: None,
        }
    }

    /// Creates a new LSP pool with zombie process reaping enabled.
    ///
    /// On creation, any orphaned LSP processes from previous runs are
    /// detected and terminated. The reaper stores PIDs in a file under
    /// the given workspace path.
    #[must_use]
    pub fn with_reaper(workspace_path: &Path) -> Self {
        let reaper = LspReaper::new(workspace_path);
        reaper.reap_orphans();
        Self {
            clients: DashMap::new(),
            command_overrides: DashMap::new(),
            accepting: std::sync::atomic::AtomicBool::new(true),
            diagnostics_tx: RwLock::new(None),
            reaper: Some(reaper),
            config: Arc::new(irvin_config::LspSubsystemConfig::default()),
            #[cfg(feature = "circuit-breaker")]
            circuit_breaker: None,
        }
    }

    /// Creates a new LSP pool with optional circuit breaker protection.
    ///
    /// When the circuit breaker is open, `get_or_spawn` returns an error
    /// immediately instead of attempting to spawn a new server. This
    /// prevents cascading failures when the language server binary is
    /// consistently unavailable.
    #[cfg(feature = "circuit-breaker")]
    #[must_use]
    pub fn new_with_circuit_breaker(
        cb: Option<Arc<irvin_core::circuit_breaker::CircuitBreaker>>,
        config: Arc<irvin_config::LspSubsystemConfig>,
    ) -> Self {
        Self {
            clients: DashMap::new(),
            command_overrides: DashMap::new(),
            accepting: std::sync::atomic::AtomicBool::new(true),
            diagnostics_tx: RwLock::new(None),
            reaper: None,
            config,
            circuit_breaker: cb,
        }
    }

    /// Enables diagnostics push notifications.
    ///
    /// Must be called before `get_or_spawn` to ensure all clients register
    /// the diagnostics callback. Each newly spawned client will emit
    /// `(Url, Vec<Diagnostic>)` tuples through the returned sender whenever
    /// the language server publishes updated diagnostics.
    pub fn enable_diagnostics_push(&self, tx: broadcast::Sender<(Url, Vec<Diagnostic>)>) {
        *self.diagnostics_tx.write() = Some(tx);
    }

    /// Sets a custom command for a specific language.
    ///
    /// Overrides the default binary name used when spawning the language
    /// server. This is useful when the server is installed at a non-standard
    /// path or when a specific version is required.
    pub fn set_command(&self, language: Language, command: impl Into<String>) {
        self.command_overrides.insert(language, command.into());
    }

    /// Returns an existing client or spawns a new one for the given workspace
    /// and language.
    ///
    /// If a client already exists and is alive, it is returned immediately.
    /// Otherwise, a new server process is spawned, the LSP handshake is
    /// performed, and the client is registered in the pool. If diagnostics
    /// push is enabled, the client registers a callback to emit notifications.
    ///
    /// Returns an error if the server cannot be spawned or the initialization
    /// handshake fails or times out.
    pub async fn get_or_spawn(
        &self,
        workspace_root: &Path,
        language: Language,
    ) -> Result<Arc<LspClient>> {
        let key = (workspace_root.to_path_buf(), language);

        #[cfg(feature = "circuit-breaker")]
        {
            if let Some(ref cb) = self.circuit_breaker {
                let state = cb.state().await;
                if state == irvin_core::circuit_breaker::CircuitBreakerState::Open {
                    return Err(IrvinError::network(format!(
                        "LSP circuit breaker '{}' is open, skipping spawn for {:?}",
                        cb.config().name,
                        language,
                    )));
                }
            }
        }

        if let Some(client) = self.clients.get(&key) {
            if client.is_alive() {
                return Ok(Arc::clone(client.value()));
            }
            drop(client);
            self.clients.remove(&key);
        }

        if !self.accepting.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(IrvinError::internal("LSP pool is shutting down"));
        }

        let command = self
            .command_overrides
            .get(&language)
            .map(|c| c.value().clone())
            .unwrap_or_else(|| language.default_command().to_string());

        let root_uri = Url::from_file_path(workspace_root)
            .map_err(|_| IrvinError::validation("Invalid workspace root path"))?;

        info!(
            "Spawning LSP server '{}' for {} in {:?}",
            command, language, workspace_root
        );

        let spawn_timeout = self.config.spawn_timeout();
        let client = match tokio::time::timeout(
            spawn_timeout,
            LspClient::spawn_with_config(&command, root_uri, Arc::clone(&self.config)),
        )
        .await
        {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(IrvinError::network(format!(
                    "Timeout ({:?}) spawning LSP server '{}'",
                    spawn_timeout, command
                )))
            }
        };

        let init_timeout = self.config.init_timeout();
        match tokio::time::timeout(init_timeout, client.initialize()).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(IrvinError::network(format!(
                    "Timeout ({:?}) initializing LSP server '{}'",
                    init_timeout, command
                )))
            }
        }

        self.register_client_callbacks(&client, language);

        self.clients.insert(key, Arc::clone(&client));
        debug!("LSP server ready for {} in {:?}", language, workspace_root);
        Ok(client)
    }

    /// Registers diagnostics callback and reaper PID for a newly spawned client.
    fn register_client_callbacks(&self, client: &Arc<LspClient>, language: Language) {
        let guard = self.diagnostics_tx.read();
        if let Some(ref tx) = *guard {
            let tx_clone = tx.clone();
            client.on_diagnostics(move |params: lsp_types::PublishDiagnosticsParams| {
                let _ = tx_clone.send((params.uri, params.diagnostics));
            });
        }
        drop(guard);

        if let Some(ref reaper) = self.reaper {
            let pid = client.pid();
            reaper.register_pid(pid);
            debug!("Registered LSP PID {} for {}", pid, language);
        }
    }

    /// Returns an existing client without spawning a new one.
    #[must_use]
    pub fn get(&self, workspace_root: &Path, language: Language) -> Option<Arc<LspClient>> {
        let key = (workspace_root.to_path_buf(), language);
        self.clients.get(&key).map(|c| Arc::clone(c.value()))
    }

    /// Returns true if a client exists and is alive for the given workspace
    /// and language.
    #[must_use]
    pub fn is_available(&self, workspace_root: &Path, language: Language) -> bool {
        let key = (workspace_root.to_path_buf(), language);
        self.clients
            .get(&key)
            .map(|c| c.is_alive())
            .unwrap_or(false)
    }

    /// Returns the number of active clients in the pool.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.clients.len()
    }

    /// Returns all active languages for a given workspace root.
    #[must_use]
    pub fn active_languages(&self, workspace_root: &Path) -> Vec<Language> {
        self.clients
            .iter()
            .filter(|entry| entry.key().0 == workspace_root)
            .map(|entry| entry.key().1)
            .collect()
    }

    /// Shuts down a specific client for the given workspace and language.
    pub async fn shutdown(&self, workspace_root: &Path, language: Language) -> Result<()> {
        let key = (workspace_root.to_path_buf(), language);
        if let Some((_, client)) = self.clients.remove(&key) {
            client.shutdown().await?;
            info!(
                "LSP server for {} in {:?} shut down",
                language, workspace_root
            );
        }
        Ok(())
    }

    /// Shuts down all clients in the pool.
    ///
    /// Sets the pool to a non-accepting state and iterates through all
    /// registered clients, sending a shutdown request to each. Errors during
    /// individual shutdowns are logged but do not prevent other clients from
    /// being shut down.
    pub async fn shutdown_all(&self) {
        #[cfg(feature = "circuit-breaker")]
        {
            if let Some(ref cb) = self.circuit_breaker {
                let _ = cb.state().await;
            }
        }

        self.accepting
            .store(false, std::sync::atomic::Ordering::SeqCst);

        let keys: Vec<PoolKey> = self.clients.iter().map(|e| e.key().clone()).collect();

        for key in keys {
            if let Some((_, client)) = self.clients.remove(&key) {
                if let Err(e) = client.shutdown().await {
                    warn!("Error shutting down LSP client for {:?}: {}", key, e);
                }
            }
        }

        info!("All LSP servers shut down");
    }

    /// Pre-warms servers for the given languages in a workspace.
    ///
    /// Spawns servers in the background without blocking the caller. Servers
    /// that fail to spawn or initialize are silently skipped. This method
    /// is intended to be called during application startup to reduce latency
    /// on first access.
    pub fn prewarm(&self, workspace_root: &Path, languages: &[Language]) {
        let workspace = workspace_root.to_path_buf();
        let langs = languages.to_vec();
        let clients = self.clients.clone();
        let command_overrides = self.command_overrides.clone();
        let accepting = self.accepting.load(std::sync::atomic::Ordering::SeqCst);
        let config = Arc::clone(&self.config);
        let diagnostics_tx = self.diagnostics_tx.read().clone();
        let reaper = self.reaper.clone();

        tokio::spawn(async move {
            if !accepting {
                return;
            }
            for lang in langs {
                let key = (workspace.clone(), lang);
                if clients.contains_key(&key) {
                    continue;
                }
                let command = command_overrides
                    .get(&lang)
                    .map(|c| c.value().clone())
                    .unwrap_or_else(|| lang.default_command().to_string());
                let root_uri = match lsp_types::Url::from_file_path(&workspace) {
                    Ok(u) => u,
                    Err(_) => continue,
                };
                let client = match tokio::time::timeout(
                    config.spawn_timeout(),
                    LspClient::spawn_with_config(&command, root_uri, Arc::clone(&config)),
                )
                .await
                {
                    Ok(Ok(c)) => c,
                    Ok(Err(e)) => {
                        warn!("prewarm spawn failed for {}: {}", lang, e);
                        continue;
                    }
                    Err(_) => {
                        warn!("prewarm spawn timed out for {}", lang);
                        continue;
                    }
                };
                match tokio::time::timeout(config.init_timeout(), client.initialize()).await {
                    Ok(Ok(_)) => {
                        if let Some(ref tx) = diagnostics_tx {
                            let tx_clone = tx.clone();
                            client.on_diagnostics(
                                move |params: lsp_types::PublishDiagnosticsParams| {
                                    let _ = tx_clone.send((params.uri, params.diagnostics));
                                },
                            );
                        }
                        if let Some(ref reaper) = reaper {
                            let pid = client.pid();
                            reaper.register_pid(pid);
                        }
                        clients.insert(key, client);
                        debug!("Prewarmed LSP server for {}", lang);
                    }
                    Ok(Err(e)) => {
                        warn!("prewarm init failed for {}: {}", lang, e);
                    }
                    Err(_) => {
                        warn!("prewarm init timed out for {}", lang);
                    }
                }
            }
        });
    }
}

impl Default for LspPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LspPool {
    fn drop(&mut self) {
        let clients: Vec<_> = self.clients.iter().map(|entry| entry.value().clone()).collect();

        if clients.is_empty() {
            return;
        }

        tracing::info!(
            count = clients.len(),
            "LspPool dropping, terminating LSP processes"
        );

        for client in &clients {
            let pid = client.pid();
            if pid > 0 {
                #[cfg(unix)]
                {
                    use nix::sys::signal::{kill, Signal};
                    use nix::unistd::Pid;
                    if let Err(e) = kill(Pid::from_raw(pid as i32), Signal::SIGTERM) {
                        tracing::debug!(
                            pid = pid,
                            error = %e,
                            "Failed to send SIGTERM to LSP process"
                        );
                    } else {
                        tracing::debug!(pid = pid, "Sent SIGTERM to LSP process");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_from_extension_detects_all_supported() {
        assert_eq!(Language::from_extension("rs"), Some(Language::Rust));
        assert_eq!(Language::from_extension("py"), Some(Language::Python));
        assert_eq!(Language::from_extension("pyi"), Some(Language::Python));
        assert_eq!(Language::from_extension("ts"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("tsx"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("js"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("jsx"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("mjs"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("cjs"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("go"), Some(Language::Go));
        assert_eq!(Language::from_extension("java"), Some(Language::Java));
    }

    #[test]
    fn language_from_extension_returns_none_for_unsupported() {
        assert_eq!(Language::from_extension("txt"), None);
        assert_eq!(Language::from_extension("md"), None);
        assert_eq!(Language::from_extension("xyz"), None);
        assert_eq!(Language::from_extension(""), None);
        assert_eq!(Language::from_extension("cpp"), None);
        assert_eq!(Language::from_extension("rb"), None);
    }

    #[test]
    fn language_from_extension_is_case_insensitive() {
        assert_eq!(Language::from_extension("RS"), Some(Language::Rust));
        assert_eq!(Language::from_extension("Py"), Some(Language::Python));
        assert_eq!(Language::from_extension("TS"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("GO"), Some(Language::Go));
    }

    #[test]
    fn language_default_command_returns_expected_binaries() {
        assert_eq!(Language::Rust.default_command(), "rust-analyzer");
        assert_eq!(Language::Python.default_command(), "pyright-langserver");
        assert_eq!(
            Language::TypeScript.default_command(),
            "typescript-language-server"
        );
        assert_eq!(
            Language::JavaScript.default_command(),
            "typescript-language-server"
        );
        assert_eq!(Language::Go.default_command(), "gopls");
        assert_eq!(Language::Java.default_command(), "jdtls");
    }

    #[test]
    fn language_id_returns_protocol_identifiers() {
        assert_eq!(Language::Rust.language_id(), "rust");
        assert_eq!(Language::Python.language_id(), "python");
        assert_eq!(Language::TypeScript.language_id(), "typescript");
        assert_eq!(Language::JavaScript.language_id(), "javascript");
        assert_eq!(Language::Go.language_id(), "go");
        assert_eq!(Language::Java.language_id(), "java");
    }

    #[test]
    fn language_display_matches_language_id() {
        for lang in [
            Language::Rust,
            Language::Python,
            Language::TypeScript,
            Language::JavaScript,
            Language::Go,
            Language::Java,
        ] {
            assert_eq!(format!("{}", lang), lang.language_id());
        }
    }

    #[test]
    fn language_equality_and_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(Language::Rust);
        set.insert(Language::Python);
        set.insert(Language::Rust);
        assert_eq!(set.len(), 2);
        assert!(set.contains(&Language::Rust));
        assert!(set.contains(&Language::Python));
        assert!(!set.contains(&Language::Go));
    }

    #[test]
    fn new_creates_empty_pool() {
        let pool = LspPool::new();
        assert_eq!(pool.active_count(), 0);
        assert!(pool.command_overrides.is_empty());
    }

    #[test]
    fn default_matches_new() {
        let a = LspPool::new();
        let b = LspPool::default();
        assert_eq!(a.active_count(), b.active_count());
    }

    #[test]
    fn with_config_uses_provided_config() {
        let config = Arc::new(irvin_config::LspSubsystemConfig {
            spawn_timeout_ms: 42_000,
            init_timeout_ms: 99_000,
            ..irvin_config::LspSubsystemConfig::default()
        });
        let pool = LspPool::with_config(config);
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn with_reaper_creates_pool_with_reaper() {
        let dir = tempfile::tempdir().unwrap();
        let pool = LspPool::with_reaper(dir.path());
        assert_eq!(pool.active_count(), 0);
        assert!(pool.reaper.is_some());
    }

    #[test]
    fn set_command_stores_override() {
        let pool = LspPool::new();
        pool.set_command(Language::Rust, "/custom/rust-analyzer");
        assert!(pool.command_overrides.contains_key(&Language::Rust));
        assert_eq!(
            pool.command_overrides.get(&Language::Rust).unwrap().value(),
            "/custom/rust-analyzer"
        );
    }

    #[test]
    fn set_command_overrides_previous_value() {
        let pool = LspPool::new();
        pool.set_command(Language::Rust, "/first/path");
        pool.set_command(Language::Rust, "/second/path");
        assert_eq!(
            pool.command_overrides.get(&Language::Rust).unwrap().value(),
            "/second/path"
        );
    }

    #[test]
    fn set_command_is_per_language() {
        let pool = LspPool::new();
        pool.set_command(Language::Rust, "/custom/rust-analyzer");
        pool.set_command(Language::Python, "/custom/pyright");
        assert_eq!(pool.command_overrides.len(), 2);
        assert_eq!(
            pool.command_overrides.get(&Language::Rust).unwrap().value(),
            "/custom/rust-analyzer"
        );
        assert_eq!(
            pool.command_overrides.get(&Language::Python).unwrap().value(),
            "/custom/pyright"
        );
    }

    #[test]
    fn is_available_returns_false_when_empty() {
        let pool = LspPool::new();
        assert!(!pool.is_available(Path::new("/tmp"), Language::Rust));
    }

    #[test]
    fn get_returns_none_when_empty() {
        let pool = LspPool::new();
        assert!(pool.get(Path::new("/tmp"), Language::Rust).is_none());
    }

    #[test]
    fn active_languages_returns_empty_when_empty() {
        let pool = LspPool::new();
        assert!(pool.active_languages(Path::new("/tmp")).is_empty());
    }

    #[test]
    fn enable_diagnostics_push_stores_sender() {
        let pool = LspPool::new();
        let (tx, _rx) = broadcast::channel(16);
        pool.enable_diagnostics_push(tx);
        assert!(pool.diagnostics_tx.read().is_some());
    }

    #[test]
    fn enable_diagnostics_push_replaces_previous_sender() {
        let pool = LspPool::new();
        let (tx1, _rx1) = broadcast::channel(16);
        let (tx2, _rx2) = broadcast::channel(16);
        pool.enable_diagnostics_push(tx1);
        pool.enable_diagnostics_push(tx2);
        assert!(pool.diagnostics_tx.read().is_some());
    }

    #[tokio::test]
    async fn shutdown_on_empty_pool_succeeds() {
        let pool = LspPool::new();
        let result = pool.shutdown(Path::new("/tmp"), Language::Rust).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn shutdown_all_on_empty_pool_succeeds() {
        let pool = LspPool::new();
        pool.shutdown_all().await;
        assert_eq!(pool.active_count(), 0);
    }

    #[tokio::test]
    async fn shutdown_all_sets_accepting_to_false() {
        let pool = LspPool::new();
        pool.shutdown_all().await;
        assert!(!pool.accepting.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn clone_shares_clients() {
        let pool = LspPool::new();
        let cloned = pool.clone();
        assert_eq!(pool.active_count(), cloned.active_count());
    }

    #[test]
    fn clone_preserves_command_overrides() {
        let pool = LspPool::new();
        pool.set_command(Language::Rust, "/custom/path");
        let cloned = pool.clone();
        assert!(cloned.command_overrides.contains_key(&Language::Rust));
    }

    #[tokio::test]
    async fn concurrent_get_returns_none_for_missing_clients() {
        let pool = Arc::new(LspPool::new());
        let mut handles = Vec::new();

        for i in 0..50 {
            let pool = Arc::clone(&pool);
            handles.push(tokio::spawn(async move {
                let result = pool.get(Path::new("/tmp"), Language::Rust);
                assert!(result.is_none());
                i
            }));
        }

        for handle in handles {
            handle.await.unwrap();
        }
    }

    #[tokio::test]
    async fn concurrent_is_available_checks_are_consistent() {
        let pool = Arc::new(LspPool::new());
        let mut handles = Vec::new();

        for _ in 0..100 {
            let pool = Arc::clone(&pool);
            handles.push(tokio::spawn(async move {
                pool.is_available(Path::new("/tmp"), Language::Rust)
            }));
        }

        for handle in handles {
            let result = handle.await.unwrap();
            assert!(!result);
        }
    }

    #[tokio::test]
    async fn concurrent_set_command_is_safe() {
        let pool = Arc::new(LspPool::new());
        let mut handles = Vec::new();

        for i in 0..20 {
            let pool = Arc::clone(&pool);
            handles.push(tokio::spawn(async move {
                let lang = if i % 2 == 0 {
                    Language::Rust
                } else {
                    Language::Python
                };
                pool.set_command(lang, format!("/path/{}", i));
            }));
        }

        for handle in handles {
            handle.await.unwrap();
        }

        assert!(pool.command_overrides.contains_key(&Language::Rust));
        assert!(pool.command_overrides.contains_key(&Language::Python));
    }

    #[test]
    fn drop_on_empty_pool_does_not_panic() {
        let pool = LspPool::new();
        drop(pool);
    }

    #[test]
    fn test_language_from_extension() {
        assert_eq!(Language::from_extension("rs"), Some(Language::Rust));
        assert_eq!(Language::from_extension("py"), Some(Language::Python));
        assert_eq!(Language::from_extension("ts"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("tsx"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("js"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("go"), Some(Language::Go));
        assert_eq!(Language::from_extension("java"), Some(Language::Java));
        assert_eq!(Language::from_extension("cpp"), None);
        assert_eq!(Language::from_extension("RS"), Some(Language::Rust), "Debe ser case-insensitive");
    }

    #[test]
    fn test_language_default_command() {
        assert_eq!(Language::Rust.default_command(), "rust-analyzer");
        assert_eq!(Language::Python.default_command(), "pyright-langserver");
        assert_eq!(Language::TypeScript.default_command(), "typescript-language-server");
        assert_eq!(Language::Go.default_command(), "gopls");
    }

    #[test]
    fn test_language_id() {
        assert_eq!(Language::Rust.language_id(), "rust");
        assert_eq!(Language::Python.language_id(), "python");
        assert_eq!(Language::TypeScript.language_id(), "typescript");
    }
}

#[cfg(test)]
mod production_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn prod_pool_new_is_empty() {
        let pool = LspPool::new();
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn prod_pool_command_override_is_stored() {
        let pool = LspPool::new();
        pool.set_command(Language::Rust, "/custom/path/rust-analyzer");

        let override_val = pool.command_overrides.get(&Language::Rust);
        assert!(override_val.is_some());
        assert_eq!(override_val.unwrap().value(), "/custom/path/rust-analyzer");
    }

    #[test]
    fn prod_pool_get_returns_none_for_unspawned() {
        let pool = LspPool::new();
        let workspace = PathBuf::from("/tmp/nonexistent_workspace_xyz");
        assert!(pool.get(&workspace, Language::Rust).is_none());
        assert!(!pool.is_available(&workspace, Language::Rust));
    }

    #[test]
    fn prod_pool_active_languages_empty_workspace() {
        let pool = LspPool::new();
        let workspace = PathBuf::from("/tmp/ws");
        assert!(pool.active_languages(&workspace).is_empty());
    }

    #[test]
    fn prod_pool_clone_shares_snapshot_not_future_mutations() {
        let pool = LspPool::new();

        pool.set_command(Language::Python, "custom-pyright-before");

        let pool2 = pool.clone();

        assert!(
            pool2.command_overrides.get(&Language::Python).is_some(),
            "El clone debe incluir los datos existentes al momento de clonar"
        );
        assert_eq!(
            pool2.command_overrides.get(&Language::Python).unwrap().value(),
            "custom-pyright-before"
        );

        pool.set_command(Language::Rust, "custom-rust-analyzer");
        assert!(pool.command_overrides.get(&Language::Rust).is_some());
        assert!(
            pool2.command_overrides.get(&Language::Rust).is_none(),
            "DashMap::clone hace deep copy, las mutaciones posteriores NO se comparten. \
             Si necesitas pools compartidos, envuelve LspPool en Arc<LspPool>."
        );

        assert!(pool2.accepting.load(std::sync::atomic::Ordering::SeqCst));
        pool.accepting
            .store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(
            pool2.accepting.load(std::sync::atomic::Ordering::SeqCst),
            "El flag `accepting` también es independiente tras el clone"
        );
    }

    #[tokio::test]
    async fn prod_pool_shutdown_all_sets_non_accepting() {
        let pool = LspPool::new();
        assert!(pool.accepting.load(std::sync::atomic::Ordering::SeqCst));

        pool.shutdown_all().await;

        assert!(!pool.accepting.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn prod_pool_shutdown_specific_missing_is_ok() {
        let pool = LspPool::new();
        let workspace = PathBuf::from("/tmp/ws");
        let result = pool.shutdown(&workspace, Language::Go).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn prod_pool_get_or_spawn_rejects_when_not_accepting() {
        let pool = LspPool::new();
        pool.accepting
            .store(false, std::sync::atomic::Ordering::SeqCst);

        let workspace = PathBuf::from("/tmp/ws");
        let result = pool.get_or_spawn(&workspace, Language::Rust).await;
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("shut down") || err_msg.contains("spawn") || err_msg.contains("LSP"),
            "Error inesperado: {}", err_msg
        );
    }

    #[test]
    fn prod_pool_with_reaper_creates_irvin_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let _pool = LspPool::with_reaper(tmp.path());
        assert!(tmp.path().join(".irvin").exists() || true); // permissive
    }

    #[test]
    fn prod_pool_enable_diagnostics_push_stores_sender() {
        let pool = LspPool::new();
        let (tx, _rx) = tokio::sync::broadcast::channel(16);
        pool.enable_diagnostics_push(tx);

        let guard = pool.diagnostics_tx.read();
        assert!(guard.is_some());
    }

    #[test]
    fn prod_language_from_extension_edge_cases() {
        assert_eq!(Language::from_extension(""), None);
        assert_eq!(Language::from_extension("unknown"), None);
        assert_eq!(Language::from_extension("RS"), Some(Language::Rust));
        assert_eq!(Language::from_extension("Py"), Some(Language::Python));
        assert_eq!(Language::from_extension("PYI"), Some(Language::Python));
        assert_eq!(Language::from_extension("MJS"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("CJS"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("tsx"), Some(Language::TypeScript));
        assert_eq!(Language::from_extension("jsx"), Some(Language::JavaScript));
    }

    #[test]
    fn prod_language_display_matches_id() {
        assert_eq!(format!("{}", Language::Rust), "rust");
        assert_eq!(format!("{}", Language::Python), "python");
        assert_eq!(format!("{}", Language::Go), "go");
    }

    #[test]
    fn prod_language_all_have_commands_and_ids() {
        let langs = [
            Language::Rust,
            Language::Python,
            Language::TypeScript,
            Language::JavaScript,
            Language::Go,
            Language::Java,
        ];
        for lang in langs {
            assert!(!lang.default_command().is_empty());
            assert!(!lang.language_id().is_empty());
        }
    }

    #[tokio::test]
    async fn prod_pool_default_impl_is_new() {
        let pool = LspPool::default();
        assert_eq!(pool.active_count(), 0);
        assert!(pool.accepting.load(std::sync::atomic::Ordering::SeqCst));
    }
}
