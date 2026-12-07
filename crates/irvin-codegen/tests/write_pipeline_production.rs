//! Production-readiness integration tests for `WritePipeline`.
//!
//! Complements `write_pipeline_integration.rs`:
//!
//! - Atomicity of multi-file operations
//! - Changelog artifact generation on real git repositories
//! - Search/replace diff format (as opposed to unified diff)
//! - Line-ending preservation through the write pipeline
//! - Risk engine wiring via `LspEnricher`
//! - LLM-driven flows (`edit_file`, `generate_and_write_file`) via a
//!   deterministic mock provider
#![allow(missing_docs)]
#![allow(missing_debug_implementations)]
#![allow(dead_code)]

use async_trait::async_trait;
use irvin_codegen::write_pipeline::{ApprovalMode, WritePipeline, WritePipelineDeps};
use irvin_core::traits::StorageBackend;
use irvin_graph::CodeGraph;
use irvin_lsp::{Language, LspCache, LspEnricher, LspPool};
use irvin_providers::traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message, ModelInfo, ProviderError,
    ProviderResult, TokenUsage,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;


/// Build a pipeline rooted at `tmp` with a nonexistent LSP binary. All
/// LSP-dependent branches fail open.
async fn setup_pipeline(tmp: &TempDir) -> WritePipeline {
    setup_pipeline_with(tmp, |b| b).await
}

/// Build a pipeline and let the caller customize the builder.
async fn setup_pipeline_with<F>(tmp: &TempDir, configure: F) -> WritePipeline
where
    F: FnOnce(WritePipelineDepsBuilder) -> WritePipelineDepsBuilder,
{
    let storage: Arc<dyn StorageBackend> =
        Arc::new(irvin_storage::MemoryBackend::new("test-workspace"));
    let graph = Arc::new(
        CodeGraph::new(storage, tmp.path().to_path_buf(), "test-workspace")
            .await
            .expect("code graph"),
    );

    let pool = null_lsp_pool();

    let base = WritePipelineDeps::builder(tmp.path().to_path_buf())
        .code_graph(graph)
        .lsp_pool(pool)
        .lsp_cache(Arc::new(LspCache::new()))
        .approval_mode(ApprovalMode::Reject);

    let deps = configure(WritePipelineDepsBuilder(base))
        .0
        .build()
        .expect("deps");

    WritePipeline::new(Arc::new(deps))
}

/// Wrapper so callers don't need to import the internal builder type.
pub struct WritePipelineDepsBuilder(irvin_codegen::write_pipeline::DepsBuilder);

impl WritePipelineDepsBuilder {
    pub fn llm_provider(mut self, p: Arc<dyn LLMProvider>) -> Self {
        self.0 = self.0.llm_provider(p);
        self
    }
    pub fn lsp_enricher(mut self, e: Arc<LspEnricher>) -> Self {
        self.0 = self.0.lsp_enricher(e);
        self
    }
    pub fn approval_mode(mut self, m: ApprovalMode) -> Self {
        self.0 = self.0.approval_mode(m);
        self
    }
}

fn null_lsp_pool() -> Arc<LspPool> {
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
    Arc::new(pool)
}

/// Initialise a git repo at `tmp` with one commit and a feature branch.
/// `branch` selects the working branch — use `"master"` for the protected
/// branch, or `"feat/test"` to avoid the protected-branch signal.
fn init_git_repo(tmp: &TempDir, branch: &str) {
    let repo = irvin_git::GitRepo::init(tmp.path()).expect("git init");
    std::fs::write(tmp.path().join("README.md"), "# test\n").unwrap();
    repo.commit_all("init").expect("initial commit");

    if branch != "master" && branch != "main" {
        repo.create_and_switch_branch(branch)
            .expect("create branch");
    }
}

/// Deterministic provider that returns a preset text on `chat` and never
/// spawns an LLM. Counts calls so tests can assert the mock was reached.
#[derive(Debug)]
struct MockProvider {
    response_text: String,
    calls: AtomicUsize,
}

impl MockProvider {
    fn returning(text: impl Into<String>) -> Self {
        Self {
            response_text: text.into(),
            calls: AtomicUsize::new(0),
        }
    }
    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl LLMProvider for MockProvider {
    fn name(&self) -> &str {
        "mock"
    }
    fn active_model(&self) -> String {
        "mock-model".to_string()
    }
    fn set_active_model(&mut self, _model: &str) -> ProviderResult<()> {
        Ok(())
    }
    async fn available_models(&self) -> Vec<ModelInfo> {
        vec![]
    }
    async fn chat(
        &self,
        _messages: &[Message],
        _options: &ChatOptions,
    ) -> ProviderResult<ChatResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(ChatResponse {
            message: Message::assistant(self.response_text.clone()),
            usage: TokenUsage::default(),
            model: "mock-model".to_string(),
            finish_reason: Some("stop".to_string()),
            latency: Duration::from_millis(1),
            metadata: Default::default(),
            reasoning_content: None,
        })
    }
    async fn chat_stream(
        &self,
        _messages: &[Message],
        _options: &ChatOptions,
    ) -> ProviderResult<ChatStream> {
        Err(ProviderError::Internal("stream not implemented in mock".to_string()))
    }
    fn count_tokens(&self, text: &str) -> ProviderResult<usize> {
        Ok(text.len() / 4)
    }
    fn max_context_tokens(&self) -> usize {
        8192
    }
    async fn health_check(&self) -> ProviderResult<bool> {
        Ok(true)
    }
}

#[tokio::test]
async fn apply_diff_multifile_leaves_no_scratch_files_on_success() {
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

    // No `.tmp_irvin` scratch file must survive a successful write.
    for entry in std::fs::read_dir(tmp.path()).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        assert!(
            !name.contains(".tmp_irvin"),
            "scratch file leaked: {name}"
        );
    }
}

#[tokio::test]
async fn apply_diff_multifile_leaves_no_scratch_files_on_failure() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("a.txt"), "alpha\n").unwrap();
    // b.txt does not exist — the diff will try to modify a missing file
    // and the pipeline must not leave scratch files behind.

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

    let _ = pipeline.apply_diff(diff).await;

    for entry in std::fs::read_dir(tmp.path()).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        assert!(
            !name.contains(".tmp_irvin"),
            "scratch file leaked after failure: {name}"
        );
    }
}

#[tokio::test]
async fn write_file_on_git_repo_creates_changelog_index() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(&tmp, "feat/test");
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("notes.txt", "some content\n")
        .await
        .expect("write_file");
    assert!(report.success, "got: {:?}", report.error);

    // The changelog is written to `.irvin/changes/`. Give the logger a
    // moment to finish its async writes.
    tokio::time::sleep(Duration::from_millis(300)).await;

    let index = tmp.path().join(".irvin/changes/index.md");
    assert!(
        index.exists(),
        "changelog index.md must be created at {}",
        index.display()
    );

    let content = std::fs::read_to_string(&index).unwrap();
    assert!(
        content.contains("Irvin Change Log"),
        "index.md must contain the changelog header:\n{content}"
    );
}

#[tokio::test]
async fn write_file_on_non_git_dir_does_not_attempt_changelog() {
    // No git repo => `detect_file_changes` fails silently and no changelog
    // directory is created. This documents the current behaviour.
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("notes.txt", "content\n")
        .await
        .expect("write_file");
    assert!(report.success, "got: {:?}", report.error);

    tokio::time::sleep(Duration::from_millis(200)).await;

    assert!(
        !tmp.path().join(".irvin/changes/index.md").exists(),
        "no changelog must be written outside a git repo"
    );
}

#[tokio::test]
async fn apply_search_replace_single_hunk_replaces_entire_file() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("lib.rs"), "fn old() {}\n").unwrap();

    let diff = "lib.rs\n\
                <<<<<<< SEARCH\n\
                fn old() {}\n\
                =======\n\
                fn new() {}\n\
                >>>>>>> REPLACE\n";

    let report = pipeline.apply_diff(diff).await.expect("apply_diff");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("lib.rs")).unwrap();
    assert!(
        on_disk.contains("fn new()"),
        "expected new content, got: {on_disk}"
    );
    assert!(!on_disk.contains("fn old()"));
}

#[tokio::test]
async fn write_file_preserves_crlf_when_content_has_crlf() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let content = "line1\r\nline2\r\n";
    let report = pipeline
        .write_file("dos.txt", content)
        .await
        .expect("write_file");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("dos.txt")).unwrap();
    assert_eq!(on_disk, content, "CRLF must be preserved verbatim");
    assert!(!on_disk.contains("\n\n"), "no bare LF must appear");
}

#[tokio::test]
async fn write_file_preserves_absence_of_trailing_newline() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("no_newline.txt", "no trailing newline")
        .await
        .expect("write_file");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("no_newline.txt")).unwrap();
    assert_eq!(on_disk, "no trailing newline");
    assert!(!on_disk.ends_with('\n'));
}

#[tokio::test]
async fn write_file_empty_content_succeeds() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let report = pipeline
        .write_file("empty.txt", "")
        .await
        .expect("write_file");
    assert!(report.success, "got: {:?}", report.error);
    assert_eq!(report.bytes_written, 0);

    let on_disk = std::fs::read_to_string(tmp.path().join("empty.txt")).unwrap();
    assert!(on_disk.is_empty());
}

#[tokio::test]
async fn write_file_unicode_content_succeeds() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let content = "¡Hola! 日本語 🦀 ñoño\n";
    let report = pipeline
        .write_file("unicode.txt", content)
        .await
        .expect("write_file");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("unicode.txt")).unwrap();
    assert_eq!(on_disk, content);
    assert_eq!(report.bytes_written, content.len());
}

#[tokio::test]
async fn edit_file_with_llm_provider_applies_changes() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("lib.rs"), "fn old() {}\n").unwrap();

    // The pipeline parses the diff relative to the workspace root, so the
    // diff paths must be `a/lib.rs` / `b/lib.rs`.
    let diff = "--- a/lib.rs\n\
                +++ b/lib.rs\n\
                @@ -1 +1 @@\n\
                -fn old() {}\n\
                +fn new() {}\n";

    let mock: Arc<dyn LLMProvider> = Arc::new(MockProvider::returning(diff));
    let pipeline = setup_pipeline_with(&tmp, |b| b.llm_provider(mock)).await;

    let report = pipeline
        .edit_file("lib.rs", "rename old to new")
        .await
        .expect("edit_file");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("lib.rs")).unwrap();
    assert!(
        on_disk.contains("fn new()"),
        "expected the LLM diff to be applied, got: {on_disk}"
    );
    assert!(!on_disk.contains("fn old()"));
}

#[tokio::test]
async fn generate_and_write_file_with_llm_provider_creates_file() {
    let tmp = TempDir::new().unwrap();

    let mock: Arc<dyn LLMProvider> =
        Arc::new(MockProvider::returning("pub fn hello() -> &'static str { \"hi\" }\n"));
    let pipeline = setup_pipeline_with(&tmp, |b| b.llm_provider(mock)).await;

    let report = pipeline
        .generate_and_write_file("src/generated.rs", "write a hello function")
        .await
        .expect("generate_and_write_file");
    assert!(report.success, "got: {:?}", report.error);
    assert!(report.is_new_file);

    let on_disk =
        std::fs::read_to_string(tmp.path().join("src/generated.rs")).unwrap();
    assert!(on_disk.contains("pub fn hello()"));
}

#[tokio::test]
async fn write_file_with_enricher_succeeds_on_low_risk_workspace() {
    // Fresh workspace with no git repo and no diagnostics => risk score is
    // 0 (Low) => approval is not required even in Reject mode.
    let tmp = TempDir::new().unwrap();

    let storage: Arc<dyn StorageBackend> =
        Arc::new(irvin_storage::MemoryBackend::new("test"));
    let graph_for_enricher = Arc::new(
        CodeGraph::new(storage, tmp.path().to_path_buf(), "test")
            .await
            .unwrap(),
    );
    let enricher = Arc::new(LspEnricher::new(
        null_lsp_pool(),
        Arc::new(LspCache::new()),
        tmp.path().to_path_buf(),
        Arc::clone(&graph_for_enricher),
    ));

    let pipeline =
        setup_pipeline_with(&tmp, |b| b.lsp_enricher(enricher)).await;

    let report = pipeline
        .write_file("src/low_risk.rs", "pub fn ok() {}\n")
        .await
        .expect("write_file");
    assert!(
        report.success,
        "low-risk write must not be blocked in Reject mode: {:?}",
        report.error
    );
}

#[tokio::test]
async fn write_then_apply_diff_workflow() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    // Create the file via write_file.
    let r1 = pipeline
        .write_file("workflow.txt", "step1\n")
        .await
        .expect("write_file");
    assert!(r1.success, "step1 failed: {:?}", r1.error);

    // Mutate via apply_diff.
    let diff = "--- a/workflow.txt\n\
                +++ b/workflow.txt\n\
                @@ -1 +1,2 @@\n\
                -step1\n\
                +step1\n\
                +step2\n";
    let r2 = pipeline.apply_diff(diff).await.expect("apply_diff");
    assert!(r2.success, "step2 failed: {:?}", r2.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("workflow.txt")).unwrap();
    assert_eq!(on_disk, "step1\nstep2\n");
}

#[tokio::test]
async fn consecutive_writes_to_same_file_last_wins() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    pipeline.write_file("seq.txt", "first\n").await.unwrap();
    pipeline.write_file("seq.txt", "second\n").await.unwrap();
    pipeline.write_file("seq.txt", "third\n").await.unwrap();

    let on_disk = std::fs::read_to_string(tmp.path().join("seq.txt")).unwrap();
    assert_eq!(on_disk, "third\n", "last write must win");
}

#[tokio::test]
async fn apply_diff_hunk_beyond_eof_appends_at_tail() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(tmp.path().join("grow.txt"), "base\n").unwrap();

    // Hunk claims to start at line 100, which is past the end of the file.
    // The pipeline must append rather than panic.
    let diff = "--- a/grow.txt\n\
                +++ b/grow.txt\n\
                @@ -100,0 +100,1 @@\n\
                +tail\n";
    let report = pipeline.apply_diff(diff).await.expect("apply_diff");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("grow.txt")).unwrap();
    assert!(on_disk.contains("base"));
    assert!(
        on_disk.contains("tail"),
        "expected the hunk to append at EOF, got: {on_disk}"
    );
}

#[tokio::test]
async fn apply_diff_with_multiple_hunks_in_one_file_succeeds() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    std::fs::write(
        tmp.path().join("multi.txt"),
        "a\nb\nc\nd\ne\n",
    )
    .unwrap();

    let diff = "--- a/multi.txt\n\
                +++ b/multi.txt\n\
                @@ -1 +1 @@\n\
                -a\n\
                +A\n\
                @@ -5 +5 @@\n\
                -e\n\
                +E\n";
    let report = pipeline.apply_diff(diff).await.expect("apply_diff");
    assert!(report.success, "got: {:?}", report.error);

    let on_disk = std::fs::read_to_string(tmp.path().join("multi.txt")).unwrap();
    assert_eq!(on_disk, "A\nb\nc\nd\nE\n");
}

#[tokio::test]
async fn apply_diff_rejects_parent_traversal_path() {
    let tmp = TempDir::new().unwrap();
    let pipeline = setup_pipeline(&tmp).await;

    let diff = "--- a/../escape.txt\n\
                +++ b/../escape.txt\n\
                @@ -1 +1 @@\n\
                -a\n\
                +b\n";

    let err = pipeline
        .apply_diff(diff)
        .await
        .expect_err("traversal must be rejected");

    let msg = format!("{err:?}").to_lowercase();
    assert!(
        msg.contains("traversal") || msg.contains("escapes workspace"),
        "unexpected error: {msg}"
    );
}
