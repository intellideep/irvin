//! Production-flow stress tests for `irvin-lsp`.
//!
//! Exercise the LSP subsystem end-to-end against real language servers:
//! cold start, concurrency, sustained traffic, failure recovery, cache
//! coherency, pool lifecycle, enricher and hybrid resolver integration.
//!
//! Binaries are probed on `PATH`; when a required binary is missing, the
//! affected test prints a skip notice and returns cleanly.
//!
//! Binaries:
//! * `rust-analyzer`      - Rust flows.
//! * `pyright-langserver` - multi-language flows.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use irvin_config::LspSubsystemConfig;
use irvin_core::traits::{LspDataProvider, StorageBackend};
use irvin_graph::CodeGraph;
use irvin_lsp::dependency_manager::{LspDependencyManager, LspLanguage};
use irvin_lsp::reaper::LspReaper;
use irvin_lsp::{
    HybridResolver, Language, LspCache, LspClient, LspEnricher, LspPool, ResolutionSource,
};
use irvin_storage::MemoryBackend;
use lsp_types::{Diagnostic, DiagnosticSeverity, DocumentSymbol, Location, Url};
use tempfile::TempDir;

fn binary_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

fn rust_analyzer_present() -> bool {
    binary_in_path("rust-analyzer").is_some()
}

fn pyright_present() -> bool {
    binary_in_path("pyright-langserver").is_some()
}

fn fast_config() -> Arc<LspSubsystemConfig> {
    Arc::new(LspSubsystemConfig {
        request_timeout_ms: 10_000,
        spawn_timeout_ms: 60_000,
        init_timeout_ms: 120_000,
        health_check_interval_ms: 60_000,
        max_restarts: 3,
        restart_backoff_base_ms: 500,
        ..Default::default()
    })
}

fn workspace_root(dir: &TempDir) -> PathBuf {
    let root = dir.path().join("workspace");
    std::fs::create_dir_all(&root).expect("create workspace root");
    root
}

struct Fixture {
    _dir: TempDir,
    root: PathBuf,
}

fn rust_fixture() -> Fixture {
    let dir = TempDir::new().expect("tempdir");
    let root = workspace_root(&dir);

    std::fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"lsp_fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n",
    )
    .expect("write Cargo.toml");
    std::fs::create_dir_all(root.join("src")).expect("create src");
    std::fs::write(
        root.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n\
         pub fn multiply(a: i32, b: i32) -> i32 {\n    a * b\n}\n\n\
         pub fn compute() -> i32 {\n    add(2, 3) + multiply(4, 5)\n}\n",
    )
    .expect("write src/lib.rs");
    std::fs::write(
        root.join("src/main.rs"),
        "fn main() {\n    println!(\"hello\");\n}\n",
    )
    .expect("write src/main.rs");
    Fixture { _dir: dir, root }
}

fn python_fixture() -> Fixture {
    let dir = TempDir::new().expect("tempdir");
    let root = workspace_root(&dir);
    std::fs::write(
        root.join("pyrightconfig.json"),
        "{\"include\":[\".\"],\"pythonVersion\":\"3.10\"}\n",
    )
    .expect("write pyrightconfig.json");
    std::fs::write(
        root.join("main.py"),
        "def greet(name: str) -> str:\n    return f\"Hello, {name}!\"\n\n\
         def farewell(name: str) -> str:\n    return f\"Bye, {name}!\"\n",
    )
    .expect("write main.py");
    Fixture { _dir: dir, root }
}

async fn wait_for_symbols(
    cache: &Arc<LspCache>,
    client: &Arc<LspClient>,
    url: &Url,
    expect: &str,
) -> Vec<DocumentSymbol> {
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut last = Vec::new();
    while Instant::now() < deadline {
        cache.invalidate(url).await;
        if let Ok(symbols) = cache.symbols(url, client).await {
            if symbols.iter().any(|s| s.name == expect) {
                return symbols;
            }
            last = symbols;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    last
}

async fn wait_for_definition(
    client: &Arc<LspClient>,
    url: &Url,
    line: u32,
    col: u32,
    deadline: Duration,
) -> Vec<Location> {
    let start = Instant::now();
    let mut last = Vec::new();
    while start.elapsed() < deadline {
        match client.goto_definition(url, line, col).await {
            Ok(Some(locs)) if !locs.is_empty() => return locs,
            Ok(Some(locs)) => last = locs,
            Ok(None) => {}
            Err(_) => {}
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    last
}

async fn wait_for_references(
    client: &Arc<LspClient>,
    url: &Url,
    line: u32,
    col: u32,
    deadline: Duration,
) -> Vec<Location> {
    let start = Instant::now();
    let mut last = Vec::new();
    while start.elapsed() < deadline {
        match client.find_references(url, line, col, true).await {
            Ok(refs) if !refs.is_empty() => return refs,
            Ok(refs) => last = refs,
            Err(_) => {}
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    last
}

fn sigkill(pid: u32) {
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill")
            .arg("-9")
            .arg(pid.to_string())
            .status();
    }
    #[cfg(not(unix))]
    {
        let _ = std::process::Command::new("taskkill")
            .arg("/F")
            .arg("/PID")
            .arg(pid.to_string())
            .status();
    }
}

#[tokio::test]
async fn cache_basic_operations() {
    let cache = LspCache::new();
    let url = Url::parse("file:///nonexistent.rs").unwrap();
    assert!(cache.is_empty());
    assert_eq!(cache.len(), 0);
    let diags = cache.diagnostics(&url).await;
    assert!(diags.is_empty());
    cache.invalidate(&url).await;
    cache.invalidate_all().await;
    assert!(cache.is_empty());
}

#[tokio::test]
async fn dependency_manager_caches_probes() {
    let mut mgr = LspDependencyManager::new();
    for lang in LspLanguage::all() {
        let _ = mgr.resolve_path(*lang);
    }
    assert!(mgr.cached_count() >= LspLanguage::all().len());
    let _ = mgr.resolve_path(LspLanguage::Rust);
    mgr.print_summary();
}

#[tokio::test]
async fn reaper_ignores_dead_pids() {
    let dir = TempDir::new().unwrap();
    let reaper = LspReaper::new(dir.path());
    let bogus = u32::MAX - 7;
    reaper.register_pid(bogus);
    reaper.reap_orphans();
}

#[tokio::test]
async fn language_extension_mapping() {
    assert_eq!(Language::from_extension("rs"), Some(Language::Rust));
    assert_eq!(Language::from_extension("py"), Some(Language::Python));
    assert_eq!(Language::from_extension("pyi"), Some(Language::Python));
    assert_eq!(Language::from_extension("ts"), Some(Language::TypeScript));
    assert_eq!(Language::from_extension("tsx"), Some(Language::TypeScript));
    assert_eq!(Language::from_extension("js"), Some(Language::JavaScript));
    assert_eq!(Language::from_extension("go"), Some(Language::Go));
    assert_eq!(Language::from_extension("java"), Some(Language::Java));
    assert_eq!(Language::from_extension("txt"), None);
    assert_eq!(Language::Rust.language_id(), "rust");
    assert_eq!(Language::Python.language_id(), "python");
}

#[tokio::test]
async fn pool_pre_warm_before_shutdown() {
    let pool = LspPool::new();
    assert_eq!(pool.active_count(), 0);
    let ws = PathBuf::from("/tmp/nonexistent-ws");
    assert!(pool.get(&ws, Language::Rust).is_none());
    assert!(pool.active_languages(&ws).is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_full_lifecycle() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(fast_config()));
    let cache = Arc::new(LspCache::new());

    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn rust-analyzer");
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(client.is_initialized());
    assert!(client.is_alive());
    assert!(client.pid() > 0);

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();

    client
        .did_open(url.clone(), "rust", 1, text.clone())
        .await
        .expect("did_open");

    let symbols = wait_for_symbols(&cache, &client, &url, "add").await;
    assert!(
        symbols.iter().any(|s| s.name == "add"),
        "rust-analyzer must expose `add`"
    );

    let _hover = client.hover(&url, 0, 7).await.ok().flatten();

    let locs = wait_for_definition(&client, &url, 9, 4, Duration::from_secs(90)).await;
    assert!(
        locs.iter().any(|l| l.uri == url),
        "definition of `add` must resolve inside the same file, got {:?}",
        locs
    );

    let refs = wait_for_references(&client, &url, 0, 7, Duration::from_secs(90)).await;
    assert!(
        !refs.is_empty(),
        "must find at least one reference to `add`; got {refs:?}"
    );

    let _ = client
        .completion_with_timeout(&url, 9, 4, Duration::from_secs(5))
        .await;

    client.did_close(url.clone()).await.expect("did_close");
    client.shutdown().await.expect("shutdown");
    assert!(!client.is_alive());

    pool.shutdown_all().await;
    assert_eq!(pool.active_count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_diagnostics_on_error() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();

    let lib = fx.root.join("src/lib.rs");
    let broken = "pub fn broken() -> i32 {\n    \"not an integer\"\n}\n";
    std::fs::write(&lib, broken).expect("write broken lib.rs");

    let (diag_tx, mut diag_rx) =
        tokio::sync::broadcast::channel::<(Url, Vec<Diagnostic>)>(256);

    let pool = Arc::new(LspPool::with_config(fast_config()));
    pool.enable_diagnostics_push(diag_tx);

    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    let url = Url::from_file_path(&lib).unwrap();
    client
        .did_open(url.clone(), "rust", 1, broken.to_string())
        .await
        .expect("did_open");

    tokio::time::sleep(Duration::from_secs(3)).await;
    let v2 = format!("// trigger re-analysis\n{broken}");
    let _ = client.did_change(url.clone(), 2, broken, &v2).await;
    let deadline = Instant::now() + Duration::from_secs(180);
    let mut got_error = false;
    let mut observed_urls: Vec<String> = Vec::new();

    while Instant::now() < deadline && !got_error {
        loop {
            match diag_rx.try_recv() {
                Ok((u, diags)) => {
                    let key = u.to_string();
                    if !observed_urls.contains(&key) {
                        observed_urls.push(key.clone());
                    }
                    if u == url
                        && diags
                            .iter()
                            .any(|d| d.severity == Some(DiagnosticSeverity::ERROR))
                    {
                        got_error = true;
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::TryRecvError::Empty) => break,
                Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }

        if !got_error {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    assert!(
        got_error,
        "rust-analyzer must deliver an ERROR diagnostic through the pool \
         broadcast. URLs observed through the broadcast: {observed_urls:?}"
    );

    client.shutdown().await.expect("shutdown");
    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_concurrent_did_change_storm() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(fast_config()));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let base = std::fs::read_to_string(&file).unwrap();
    client
        .did_open(url.clone(), "rust", 1, base.clone())
        .await
        .expect("did_open");

    tokio::time::sleep(Duration::from_millis(500)).await;

    let ops = 200usize;
    let mut handles = Vec::with_capacity(ops);
    for i in 0..ops {
        let client = Arc::clone(&client);
        let url = url.clone();
        let prev = base.clone();
        let next = format!("// iter {i}\n{prev}");
        handles.push(tokio::spawn(async move {
            client
                .did_change(url, (i as i32) + 2, &prev, &next)
                .await
                .is_ok()
        }));
    }

    let start = Instant::now();
    let mut ok = 0usize;
    for h in handles {
        if matches!(h.await, Ok(true)) {
            ok += 1;
        }
    }
    let elapsed = start.elapsed();
    eprintln!("did_change storm: {ok}/{ops} in {elapsed:?}");

    let rate = ok as f64 / ops as f64;
    assert!(rate >= 0.95, "success rate too low: {ok}/{ops} ({rate:.2})");

    client.shutdown().await.expect("shutdown");
    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_rapid_lifecycle_cycles() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    for cycle in 0..5 {
        let fx = rust_fixture();
        let pool = Arc::new(LspPool::with_config(fast_config()));
        let client = pool
            .get_or_spawn(&fx.root, Language::Rust)
            .await
            .unwrap_or_else(|e| panic!("cycle {cycle} spawn failed: {e}"));
        assert!(client.is_initialized(), "cycle {cycle} not initialized");
        client.shutdown().await.expect("shutdown");
        pool.shutdown_all().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_use_after_shutdown_fails_cleanly() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(fast_config()));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    client.shutdown().await.expect("shutdown");
    assert!(!client.is_alive());

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    let _ = client.did_open(url, "rust", 1, text).await;

    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_reaper_and_pool_prewarm() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_reaper(&fx.root));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");
    assert!(client.is_initialized());

    pool.prewarm(&fx.root, &[Language::Rust, Language::Python]);
    tokio::time::sleep(Duration::from_millis(500)).await;

    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_enricher_against_real_graph() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();

    let backend: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("lsp-stress"));
    let graph = Arc::new(
        CodeGraph::new(backend, fx.root.clone(), "lsp-stress")
            .await
            .expect("graph init"),
    );
    graph.index_repository(&["rs"]).await.expect("index repo");

    let pool = Arc::new(LspPool::with_config(fast_config()));
    let cache = Arc::new(LspCache::new());
    let _client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    let enricher = LspEnricher::new(
        Arc::clone(&pool),
        Arc::clone(&cache),
        fx.root.clone(),
        Arc::clone(&graph),
    );

    let nodes: Vec<_> = graph
        .get_all_nodes()
        .into_iter()
        .filter(|n| matches!(n.entity_type, irvin_core::EntityType::Function))
        .collect();
    assert!(!nodes.is_empty(), "expected functions in the graph");

    let enriched = enricher.enrich_batch(&nodes).await.expect("enrich batch");
    assert_eq!(enriched.len(), nodes.len());
    for (_node, data) in enriched {
        assert_eq!(data.semantic_kind.as_deref(), Some("function"));
    }

    let provider: Arc<dyn LspDataProvider> = Arc::new(enricher);
    let _ = provider.is_available().await;
    let _ = provider.symbol_impact("src/lib.rs", 0).await;
    let _ = provider.diagnostics_for_file("src/lib.rs").await;

    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_hybrid_resolver_falls_back_to_graph() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();

    let backend: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("lsp-hybrid"));
    let graph = Arc::new(
        CodeGraph::new(backend, fx.root.clone(), "lsp-hybrid")
            .await
            .expect("graph init"),
    );
    graph.index_repository(&["rs"]).await.expect("index");

    let pool = Arc::new(LspPool::with_config(fast_config()));
    let cache = Arc::new(LspCache::new());
    let _client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    let resolver = HybridResolver::new(
        Arc::clone(&pool),
        Arc::clone(&cache),
        Arc::clone(&graph),
    )
    .with_timeout(Duration::from_secs(5));

    let loc = resolver.resolve_definition("add", None).await;
    let loc = loc.expect("hybrid resolver must find `add`");
    assert!(
        loc.file_path.to_string_lossy().contains("lib.rs"),
        "definition of `add` must be in src/lib.rs, got {:?}",
        loc.file_path
    );

    let refs = resolver.resolve_references("add", None).await;
    assert!(!refs.is_empty(), "must find references to `add`");

    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_language_parallel_storm() {
    if !rust_analyzer_present() || !pyright_present() {
        eprintln!("[skip] rust-analyzer or pyright-langserver not on PATH");
        return;
    }

    let rust_fx = rust_fixture();
    let py_fx = python_fixture();

    let pool = Arc::new(LspPool::with_config(fast_config()));

    let rust_client = pool
        .get_or_spawn(&rust_fx.root, Language::Rust)
        .await
        .expect("rust-analyzer spawn");
    let py_client = pool
        .get_or_spawn(&py_fx.root, Language::Python)
        .await
        .expect("pyright spawn");

    assert!(rust_client.is_initialized());
    assert!(py_client.is_initialized());
    assert!(pool.active_count() >= 2);

    let rust_file = rust_fx.root.join("src/lib.rs");
    let rust_url = Url::from_file_path(&rust_file).unwrap();
    let rust_text = std::fs::read_to_string(&rust_file).unwrap();

    let py_file = py_fx.root.join("main.py");
    let py_url = Url::from_file_path(&py_file).unwrap();
    let py_text = std::fs::read_to_string(&py_file).unwrap();

    rust_client
        .did_open(rust_url.clone(), "rust", 1, rust_text.clone())
        .await
        .expect("rust did_open");
    py_client
        .did_open(py_url.clone(), "python", 1, py_text.clone())
        .await
        .expect("python did_open");

    tokio::time::sleep(Duration::from_millis(800)).await;

    let mut handles = Vec::new();
    for i in 0..40 {
        let c = Arc::clone(&rust_client);
        let u = rust_url.clone();
        let prev = rust_text.clone();
        let next = format!("// stress {i}\n{prev}");
        handles.push(tokio::spawn(async move {
            c.did_change(u, (i as i32) + 2, &prev, &next).await.is_ok()
        }));
    }
    for i in 0..40 {
        let c = Arc::clone(&py_client);
        let u = py_url.clone();
        let prev = py_text.clone();
        let next = format!("# stress {i}\n{prev}");
        handles.push(tokio::spawn(async move {
            c.did_change(u, (i as i32) + 2, &prev, &next).await.is_ok()
        }));
    }

    let mut ok = 0usize;
    let total = handles.len();
    for h in handles {
        if matches!(h.await, Ok(true)) {
            ok += 1;
        }
    }
    eprintln!("multi-language storm: {ok}/{total}");
    let rate = ok as f64 / total as f64;
    assert!(rate >= 0.9, "success rate too low: {ok}/{total} ({rate:.2})");

    rust_client.shutdown().await.expect("rust shutdown");
    py_client.shutdown().await.expect("python shutdown");
    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cache_contention_stress() {
    let cache = Arc::new(LspCache::new());
    let mut handles = Vec::new();
    for i in 0..200 {
        let c = Arc::clone(&cache);
        handles.push(tokio::spawn(async move {
            let url = Url::parse(&format!("file:///cache/{i}.rs")).unwrap();
            let _ = c.diagnostics(&url).await;
            c.invalidate(&url).await;
            let _ = c.get(&url).await;
        }));
    }
    for h in handles {
        h.await.expect("cache task panicked");
    }
    cache.invalidate_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_requests_do_not_lose_responses() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(fast_config()));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn rust-analyzer");

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    client
        .did_open(url.clone(), "rust", 1, text)
        .await
        .expect("did_open");

    tokio::time::sleep(Duration::from_secs(2)).await;

    let mut handles = Vec::with_capacity(100);
    for i in 0..100 {
        let c = Arc::clone(&client);
        let u = url.clone();
        handles.push(tokio::spawn(async move {
            if i % 2 == 0 {
                c.goto_definition(&u, 9, 4).await.is_ok()
            } else {
                c.find_references(&u, 0, 7, true).await.is_ok()
            }
        }));
    }

    let mut ok = 0usize;
    for h in handles {
        if matches!(h.await, Ok(true)) {
            ok += 1;
        }
    }
    assert_eq!(ok, 100, "se perdieron {}/100 respuestas", 100 - ok);

    client.shutdown().await.expect("shutdown");
    pool.shutdown_all().await;
}

fn restart_test_config() -> Arc<LspSubsystemConfig> {
    Arc::new(LspSubsystemConfig {
        request_timeout_ms: 10_000,
        spawn_timeout_ms: 60_000,
        init_timeout_ms: 120_000,
        health_check_interval_ms: 1_000,
        max_restarts: 3,
        restart_backoff_base_ms: 100,
        ..Default::default()
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rust_auto_restart_after_kill() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(restart_test_config()));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn rust-analyzer");

    let pid_before = client.pid();
    assert!(pid_before > 0, "expected a real server pid");
    assert!(client.is_initialized());
    assert!(!client.is_disabled());

    #[cfg(unix)]
    {
        use nix::sys::signal::{kill, Signal};
        use nix::unistd::Pid;
        kill(Pid::from_raw(pid_before as i32), Signal::SIGKILL)
            .expect("send SIGKILL to rust-analyzer");
    }

    let deadline = Instant::now() + Duration::from_secs(90);
    let mut new_pid = 0u32;
    while Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let p = client.pid();
        if p > 0 && p != pid_before && client.is_alive() && client.is_initialized() {
            new_pid = p;
            break;
        }
    }

    assert!(
        new_pid > 0,
        "rust-analyzer was never restarted \
         (pid_before={pid_before}, current_pid={}, alive={}, initialized={}, restart_count={})",
        client.pid(),
        client.is_alive(),
        client.is_initialized(),
        client.restart_count(),
    );

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    client
        .did_open(url.clone(), "rust", 1, text)
        .await
        .expect("did_open after restart");

    let cache = Arc::new(LspCache::new());
    let symbols = wait_for_symbols(&cache, &client, &url, "add").await;
    assert!(
        symbols.iter().any(|s| s.name == "add"),
        "restarted server must expose `add` again (got {:?})",
        symbols.iter().map(|s| &s.name).collect::<Vec<_>>(),
    );

    assert_eq!(
        client.restart_count(),
        0,
        "restart_count must reset after successful restart"
    );

    client.shutdown().await.expect("shutdown after restart");
    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn short_timeout_does_not_leak_in_flight_requests() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(fast_config()));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    client
        .did_open(url.clone(), "rust", 1, text)
        .await
        .expect("did_open");

    tokio::time::sleep(Duration::from_secs(2)).await;

    assert_eq!(
        client.in_flight_requests(),
        0,
        "no request should be in flight before we start"
    );

    for _ in 0..20 {
        let _ = client
            .completion_with_timeout(&url, 0, 7, Duration::from_millis(1))
            .await;
    }

    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline && client.in_flight_requests() > 0 {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    assert_eq!(
        client.in_flight_requests(),
        0,
        "pending map must drain after timeouts; got {} entries still in flight",
        client.in_flight_requests()
    );

    let after = client.completion_with_timeout(
        &url,
        0,
        7,
        Duration::from_secs(10),
    ).await;
    assert!(
        after.is_ok(),
        "client must still serve requests after timeouts"
    );

    client.shutdown().await.expect("shutdown");
    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_with_inflight_requests_completes() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let pool = Arc::new(LspPool::with_config(fast_config()));
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn");

    let file = fx.root.join("src/lib.rs");
    let url = Url::from_file_path(&file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    client
        .did_open(url.clone(), "rust", 1, text)
        .await
        .expect("did_open");

    tokio::time::sleep(Duration::from_secs(2)).await;

    let total = 300usize;
    let mut handles = Vec::with_capacity(total);
    for _ in 0..total {
        let c = Arc::clone(&client);
        let u = url.clone();
        handles.push(tokio::spawn(async move {
            c.hover(&u, 0, 7).await.is_ok()
        }));
    }

    tokio::task::yield_now().await;
    let saw_in_flight = client.in_flight_requests() > 0;
    if !saw_in_flight {
        eprintln!(
            "[note] no in-flight requests observed before shutdown \
             (rust-analyzer responded faster than the scheduler could sample)"
        );
    }

    let shutdown_result = tokio::time::timeout(
        Duration::from_secs(30),
        client.shutdown(),
    )
    .await;
    assert!(
        shutdown_result.is_ok(),
        "shutdown did not complete within 30s"
    );
    assert!(
        shutdown_result.unwrap().is_ok(),
        "shutdown returned an error"
    );
    assert!(!client.is_alive(), "process must be dead after shutdown");

    for h in handles {
        let resolved = tokio::time::timeout(Duration::from_secs(10), h).await;
        assert!(
            resolved.is_ok(),
            "an in-flight request hung after shutdown"
        );
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && client.in_flight_requests() > 0 {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(
        client.in_flight_requests(),
        0,
        "pending must be empty after shutdown; got {} entries",
        client.in_flight_requests()
    );

    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn enricher_survives_lsp_crash_mid_batch() {
    if !rust_analyzer_present() {
        eprintln!("[skip] rust-analyzer not on PATH");
        return;
    }

    let fx = rust_fixture();
    let backend: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("lsp-enricher-crash"));
    let graph = Arc::new(
        CodeGraph::new(backend, fx.root.clone(), "lsp-enricher-crash")
            .await
            .expect("graph init"),
    );
    graph.index_repository(&["rs"]).await.expect("index repo");

    let pool = Arc::new(LspPool::with_config(fast_config()));
    let cache = Arc::new(LspCache::new());
    let client = pool
        .get_or_spawn(&fx.root, Language::Rust)
        .await
        .expect("spawn rust-analyzer");
    let pid = client.pid();
    assert!(pid > 0, "expected a real server pid");

    let enricher = Arc::new(LspEnricher::new(
        Arc::clone(&pool),
        Arc::clone(&cache),
        fx.root.clone(),
        Arc::clone(&graph),
    ));

    let nodes: Vec<_> = graph
        .get_all_nodes()
        .into_iter()
        .filter(|n| matches!(n.entity_type, irvin_core::EntityType::Function))
        .collect();
    assert!(!nodes.is_empty(), "expected functions in the graph");

    let nodes_for_task = nodes.clone();
    let enricher_for_task = Arc::clone(&enricher);
    let batch = tokio::spawn(async move {
        enricher_for_task.enrich_batch(&nodes_for_task).await
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    sigkill(pid);

    let result = tokio::time::timeout(Duration::from_secs(180), batch).await;
    let enriched = match result {
        Ok(Ok(Ok(enriched))) => enriched,
        Ok(Ok(Err(e))) => {
            panic!("enrich_batch returned Err after LSP crash: {e}")
        }
        Ok(Err(join)) => panic!("enrich_batch task panicked: {join}"),
        Err(_) => panic!("enrich_batch hung for >180s after LSP crash"),
    };

    assert_eq!(
        enriched.len(),
        nodes.len(),
        "every input node must produce an output"
    );
    for (node, data) in &enriched {
        assert!(
            data.semantic_kind.is_some(),
            "node '{}' has no semantic_kind; \
             enrichment must populate it via LSP or fallback",
            node.name
        );
    }

    pool.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hybrid_resolver_falls_back_when_lsp_cannot_spawn() {
    let fx = rust_fixture();
    let backend: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("lsp-hybrid-down"));
    let graph = Arc::new(
        CodeGraph::new(backend, fx.root.clone(), "lsp-hybrid-down")
            .await
            .expect("graph init"),
    );
    graph.index_repository(&["rs"]).await.expect("index repo");

    let pool = Arc::new(LspPool::with_config(fast_config()));
    pool.set_command(Language::Rust, "/nonexistent/rust-analyzer-does-not-exist");

    let cache = Arc::new(LspCache::new());
    let resolver = HybridResolver::new(pool, cache, Arc::clone(&graph))
        .with_timeout(Duration::from_secs(5));

    let file = fx.root.join("src/lib.rs");

    let loc = resolver
        .resolve_definition("add", Some(&file))
        .await
        .expect("hybrid resolver must find `add` via graph fallback");
    assert_eq!(
        loc.source,
        ResolutionSource::CodeGraph,
        "definition must come from CodeGraph when LSP is unavailable"
    );
    assert!(
        loc.file_path.to_string_lossy().contains("lib.rs"),
        "graph result must point to src/lib.rs, got {:?}",
        loc.file_path
    );

    let refs = resolver.resolve_references("add", Some(&file)).await;
    assert!(
        !refs.is_empty(),
        "graph must return at least the definition itself for `add`"
    );
    for r in &refs {
        assert_eq!(
            r.source,
            ResolutionSource::CodeGraph,
            "every reference must come from CodeGraph when LSP is down"
        );
    }
}
