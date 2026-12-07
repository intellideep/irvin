//! End-to-end integration tests for WritePipeline.
//!
//! These exercise the full write/edit/apply lifecycle against a real
//! temporary Git repository. The LSP pool is configured with a nonexistent
//! binary so validate_with_lsp always fails open — matching the production
//! contract that an unavailable LSP does not block writes.

use irvin_codegen::write_pipeline::{ApprovalMode, WritePipeline, WritePipelineDeps};
use irvin_core::traits::StorageBackend;
use irvin_graph::CodeGraph;
use irvin_lsp::{Language, LspCache, LspPool};
use std::sync::Arc;
use tempfile::TempDir;

/// Build a fully-wired pipeline backed by `tmp` as its workspace root.
///
/// The LSP pool is deliberately pointed at a nonexistent binary. All code
/// paths that would spawn a real LSP server short-circuit with an error and
/// the pipeline's fail-open logic takes over.
async fn setup_pipeline(tmp: &TempDir) -> WritePipeline {
    let repo = irvin_git::GitRepo::init(tmp.path()).expect("git init");
    std::fs::write(tmp.path().join("README.md"), "# test\n").unwrap();
    repo.commit_all("init").ok();

    let storage: Arc<dyn StorageBackend> =
        Arc::new(irvin_storage::MemoryBackend::new("test-workspace"));
    let graph = Arc::new(
        CodeGraph::new(storage, tmp.path().to_path_buf(), "test-workspace")
            .await
            .expect("code graph"),
    );

    let pool = LspPool::new();
    for lang in [
        Language::Rust,
        Language::Python,
        Language::TypeScript,
        Language::JavaScript,
        Language::Go,
        Language::Java,
    ] {
        pool.set_command(lang, "/nonexistent/irvin-test-lsp-binary");
    }
    let pool = Arc::new(pool);

    let deps = WritePipelineDeps::builder(tmp.path().to_path_buf())
        .code_graph(graph)
        .lsp_pool(pool)
        .lsp_cache(Arc::new(LspCache::new()))
        .approval_mode(ApprovalMode::Reject)
        .build()
        .expect("deps");

    WritePipeline::new(Arc::new(deps))
}

#[tokio::test]
async fn write_file_creates_new_txt_file_and_reports_success() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("notes.txt", "hello world\n")
        .await
        .expect("write_file must not error");

    assert!(report.success, "expected success, got: {:?}", report.error);
    assert!(report.is_new_file);
    assert_eq!(report.bytes_written, 12);
    assert_eq!(report.lines_added, 1);
    assert_eq!(report.lines_removed, 0);
    assert!(report.error.is_none());

    let on_disk = std::fs::read_to_string(tmp.path().join("notes.txt")).unwrap();
    assert_eq!(on_disk, "hello world\n");
}

#[tokio::test]
async fn write_file_with_unknown_extension_skips_lsp_and_succeeds() {
    // Regression test for the fail-open fix: `.json`, `.yaml`, `.md` must
    // be writable without an LSP. Before the fix, `is_safe: false` was
    // returned for unknown extensions and every config write failed.
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    for (name, content) in [
        ("config.json", "{\"a\":1}\n"),
        ("data.yaml", "key: value\n"),
        ("doc.md", "# Title\n"),
    ] {
        let report = pipeline
            .write_file(name, content)
            .await
            .unwrap_or_else(|e| panic!("write_file({name}) returned Err: {e:?}"));
        assert!(report.success, "write_file({name}) failed: {:?}", report.error);
        assert!(report.lsp.is_safe, "expected safe, got: {:?}", report.lsp.suggested_fix);
        assert_eq!(
            std::fs::read_to_string(tmp.path().join(name)).unwrap(),
            content
        );
    }
}

#[tokio::test]
async fn write_file_with_rust_extension_succeeds_when_lsp_is_unavailable() {
    // Fail-open contract: if the LSP server cannot be spawned, the write
    // is allowed. Guardian and post-write verification remain the gates.
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("src/lib.rs", "pub fn answer() -> u32 { 42 }\n")
        .await
        .expect("write_file must not error");

    assert!(report.success, "expected fail-open, got: {:?}", report.error);
    assert!(report.lsp.is_safe);
    assert_eq!(report.lsp.new_errors, 0);
    assert!(
        tmp.path().join("src/lib.rs").exists(),
        "file must exist on disk even without LSP"
    );
}

#[tokio::test]
async fn write_file_creates_nested_directories() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("a/b/c/deep.txt", "content\n")
        .await
        .expect("write_file must not error");

    assert!(report.success, "got: {:?}", report.error);
    assert!(tmp.path().join("a/b/c/deep.txt").exists());
}

#[tokio::test]
async fn write_file_overwrites_existing_file_and_counts_changes() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("data.txt"), "old line\n").unwrap();

    let report = pipeline
        .write_file("data.txt", "new line\n")
        .await
        .expect("write_file must not error");

    assert!(report.success, "got: {:?}", report.error);
    assert!(!report.is_new_file);
    assert_eq!(report.lines_added, 1);
    assert_eq!(report.lines_removed, 1);
    assert_eq!(
        std::fs::read_to_string(tmp.path().join("data.txt")).unwrap(),
        "new line\n"
    );
}

#[tokio::test]
async fn write_file_rejects_absolute_path() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let err = pipeline
        .write_file("/etc/passwd", "pwned")
        .await
        .expect_err("absolute path must be rejected");

    let msg = format!("{err:?}");
    assert!(
        msg.contains("escapes workspace") || msg.contains("not allowed"),
        "unexpected error: {msg}"
    );
}

#[tokio::test]
async fn write_file_rejects_parent_directory_traversal() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let err = pipeline
        .write_file("../escape.txt", "pwned")
        .await
        .expect_err("traversal must be rejected");

    assert!(format!("{err:?}").to_lowercase().contains("traversal"));
}

#[cfg(unix)]
#[tokio::test]
async fn write_file_rejects_symlinked_parent_outside_workspace() {
    let tmp = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::os::unix::fs::symlink(outside.path(), tmp.path().join("escape")).unwrap();

    let err = pipeline
        .write_file("escape/newfile.txt", "pwned")
        .await
        .expect_err("symlink escape must be rejected");

    assert!(format!("{err:?}").contains("escapes workspace"));
}

#[tokio::test]
async fn apply_diff_edits_existing_file_in_place() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("lib.rs"), "fn a() {}\nfn b() {}\n").unwrap();

    let diff = "--- a/lib.rs\n\
                +++ b/lib.rs\n\
                @@ -1,2 +1,2 @@\n\
                -fn a() {}\n\
                +fn a_v2() {}\n\
                 fn b() {}\n";

    let report = pipeline.apply_diff(diff).await.expect("apply_diff");

    assert!(report.success, "got: {:?}", report.error);
    assert!(report.lines_added >= 1);
    assert!(report.lines_removed >= 1);

    let on_disk = std::fs::read_to_string(tmp.path().join("lib.rs")).unwrap();
    assert!(
        on_disk.contains("fn a_v2()"),
        "expected new content, got: {on_disk}"
    );
    assert!(!on_disk.contains("fn a() {}"));
}

#[tokio::test]
async fn apply_diff_to_multiple_files_applies_all() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("a.txt"), "alpha\n").unwrap();
    std::fs::write(tmp.path().join("b.txt"), "beta\n").unwrap();

    let diff = "--- a/a.txt\n\
                +++ b/a.txt\n\
                @@ -1 +1 @@\n\
                -alpha\n\
                +ALPHA\n\
                --- a/b.txt\n\
                +++ b/b.txt\n\
                @@ -1 +1 @@\n\
                -beta\n\
                +BETA\n";

    let report = pipeline.apply_diff(diff).await.expect("apply_diff");
    assert!(report.success, "got: {:?}", report.error);

    assert_eq!(
        std::fs::read_to_string(tmp.path().join("a.txt")).unwrap(),
        "ALPHA\n"
    );
    assert_eq!(
        std::fs::read_to_string(tmp.path().join("b.txt")).unwrap(),
        "BETA\n"
    );
}

#[tokio::test]
async fn apply_diff_returns_error_on_unparsable_input() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("x.txt"), "original\n").unwrap();

    let err = pipeline
        .apply_diff("this is not a diff at all")
        .await
        .expect_err("unparseable diff must be rejected");

    assert!(format!("{err:?}").to_lowercase().contains("diff"));
    assert_eq!(
        std::fs::read_to_string(tmp.path().join("x.txt")).unwrap(),
        "original\n",
        "file must be untouched after parse failure"
    );
}

#[tokio::test]
async fn apply_diff_rejects_empty_string() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let result = pipeline.apply_diff("").await;
    assert!(result.is_err(), "empty diff must be an error");
}

#[tokio::test]
async fn edit_file_without_llm_provider_returns_error() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("file.rs"), "fn a() {}\n").unwrap();

    let err = pipeline
        .edit_file("file.rs", "rename a to b")
        .await
        .expect_err("edit_file requires an LLM provider");

    let msg = format!("{err:?}").to_lowercase();
    assert!(msg.contains("llm"), "expected LLM error, got: {msg}");

    // File must be untouched — the missing provider is caught before any
    // filesystem mutation.
    assert_eq!(
        std::fs::read_to_string(tmp.path().join("file.rs")).unwrap(),
        "fn a() {}\n"
    );
}

#[tokio::test]
async fn generate_and_write_file_without_llm_provider_returns_error() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let err = pipeline
        .generate_and_write_file("new.rs", "create a hello world")
        .await
        .expect_err("generate_and_write_file requires an LLM provider");

    assert!(format!("{err:?}").to_lowercase().contains("llm"));
    assert!(!tmp.path().join("new.rs").exists());
}

#[tokio::test]
async fn deps_builder_requires_code_graph() {
    let tmp = TempDir::new().unwrap();
    let err = WritePipelineDeps::builder(tmp.path().to_path_buf())
        .lsp_pool(Arc::new(LspPool::new()))
        .lsp_cache(Arc::new(LspCache::new()))
        .build()
        .expect_err("missing code_graph must fail");
    assert!(format!("{err:?}").contains("code_graph"));
}

#[tokio::test]
async fn deps_builder_requires_lsp_pool() {
    let tmp = TempDir::new().unwrap();
    let storage: Arc<dyn StorageBackend> =
        Arc::new(irvin_storage::MemoryBackend::new("test"));
    let graph = Arc::new(
        CodeGraph::new(storage, tmp.path().to_path_buf(), "test")
            .await
            .unwrap(),
    );

    let err = WritePipelineDeps::builder(tmp.path().to_path_buf())
        .code_graph(graph)
        .lsp_cache(Arc::new(LspCache::new()))
        .build()
        .expect_err("missing lsp_pool must fail");
    assert!(format!("{err:?}").contains("lsp_pool"));
}

#[tokio::test]
async fn deps_builder_requires_lsp_cache() {
    let tmp = TempDir::new().unwrap();
    let storage: Arc<dyn StorageBackend> =
        Arc::new(irvin_storage::MemoryBackend::new("test"));
    let graph = Arc::new(
        CodeGraph::new(storage, tmp.path().to_path_buf(), "test")
            .await
            .unwrap(),
    );

    let err = WritePipelineDeps::builder(tmp.path().to_path_buf())
        .code_graph(graph)
        .lsp_pool(Arc::new(LspPool::new()))
        .build()
        .expect_err("missing lsp_cache must fail");
    assert!(format!("{err:?}").contains("lsp_cache"));
}

#[tokio::test]
async fn write_file_blocked_by_guardian_does_not_touch_disk() {
    use irvin_guardian::{GuardianInterceptor, RuleEnforcer};
    use irvin_graph::UniversalCodeParser;
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::MemoryIndexer;
    use irvin_storage::SqliteBackend;

    let tmp = TempDir::new().unwrap();

    // Write a custom rule file so the test does not depend on the shape of
    // the embedded defaults.
    let irvin_dir = tmp.path().join(".irvin");
    std::fs::create_dir_all(&irvin_dir).unwrap();
    std::fs::write(
        irvin_dir.join("guardian_rules.yaml"),
        r#"version: 1
rules:
  - id: block-unwrap-test
    description: "Block .unwrap() in any file"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
    suggested_fix: "Use ? operator"
"#,
    )
    .unwrap();

    // Git init so the changelog component has a repo to inspect.
    let repo = irvin_git::GitRepo::init(tmp.path()).expect("git init");
    std::fs::write(tmp.path().join("README.md"), "# test\n").unwrap();
    repo.commit_all("init").ok();

    let storage: Arc<dyn StorageBackend> =
        Arc::new(irvin_storage::MemoryBackend::new("test-workspace"));
    let graph = Arc::new(
        CodeGraph::new(storage, tmp.path().to_path_buf(), "test-workspace")
            .await
            .unwrap(),
    );

    // Wire a Guardian with a memory backend + parser + enforcer.
    let sqlite = Arc::new(SqliteBackend::new_in_memory().unwrap());
    let embedder = Arc::new(SentenceEmbedder::new_empty());
    let memory = Arc::new(MemoryIndexer::new(sqlite, embedder).await.unwrap());
    let parser = Arc::new(UniversalCodeParser::new().unwrap());
    let enforcer = Arc::new(
        RuleEnforcer::new(memory, parser, tmp.path().to_path_buf())
            .with_code_graph(Arc::clone(&graph)),
    );
    enforcer.load_rules().await.expect("rules load");
    let guardian = Arc::new(GuardianInterceptor::new(enforcer));

    let pool = LspPool::new();
    for lang in [Language::Rust] {
        pool.set_command(lang, "/nonexistent/irvin-test-lsp-binary");
    }

    let deps = WritePipelineDeps::builder(tmp.path().to_path_buf())
        .code_graph(graph)
        .lsp_pool(Arc::new(pool))
        .lsp_cache(Arc::new(LspCache::new()))
        .guardian(guardian)
        .approval_mode(ApprovalMode::Reject)
        .build()
        .unwrap();

    let pipeline = WritePipeline::new(Arc::new(deps));

    let report = pipeline
        .write_file("bad.rs", "fn f() -> u32 { Option::<u32>::None.unwrap() }\n")
        .await
        .expect("write_file returns Ok on guardian block");

    assert!(!report.success, "guardian must block the write");
    let err = report.error.expect("error message required");
    assert!(err.contains("Guardian"), "expected Guardian error, got: {err}");
    assert!(
        !tmp.path().join("bad.rs").exists(),
        "target file must not be created"
    );
    assert!(
        !tmp.path().join("bad.rs.tmp_irvin").exists(),
        "scratch file must be cleaned up"
    );
}
