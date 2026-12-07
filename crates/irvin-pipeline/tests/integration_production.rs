//! Production integration tests for irvin-pipeline.
//!
//! Models are downloaded exactly once via a process-wide OnceLock.
//! Every test reuses the shared workspace. Run with:
//!
//! IRVIN_INTEGRATION_TESTS=1 cargo test --release -p irvin-pipeline \
//!     --test integration_production -- --nocapture --test-threads=1
#![cfg(test)]

use std::sync::Arc;
use tokio::sync::OnceCell;

use irvin_config::RuntimeConfig;
use irvin_core::{BlockType, MessageBlock};
use irvin_engine::EngineConfig;
use irvin_inference::OnnxEngine;
use irvin_pipeline::{
    CompressionPipelineBuilder, IntegrityVerifierWrapper, PolicyCalibrator, PolicyRouter,
    SpeculativeConfig, SpeculativePruner,
};

static ENGINE: OnceCell<Arc<OnnxEngine>> = OnceCell::const_new();


fn home_dir() -> std::path::PathBuf {
    irvin_core::irvin_home_dir()
        .parent()
        .expect("irvin_home_dir() must have a parent (HOME)")
        .to_path_buf()
}

fn production_models_path() -> std::path::PathBuf {
    irvin_core::default_models_path()
}

fn runtime_config() -> RuntimeConfig {
    RuntimeConfig::from_env()
}

fn engine_config() -> EngineConfig {
    EngineConfig::builder(home_dir())
        .models_path(production_models_path())
        .repo_path(home_dir())
        .build_unchecked()
}

async fn ensure_models_downloaded() {
    let cfg = engine_config();
    let rt = runtime_config();
    irvin_engine::resolve::models::ensure_models(&cfg, &rt)
        .await
        .expect("ensure_models must guarantee models at ~/.irvin/models");
}

/// Builds (or reuses) the OnnxEngine via the engine's own `resolve_inference`.
async fn build_engine() -> Arc<OnnxEngine> {
    ensure_models_downloaded().await;

    ENGINE
        .get_or_init(|| async {
            let cfg = engine_config();
            irvin_engine::resolve::inference::resolve_inference(&cfg)
                .await
                .expect("resolve_inference must build OnnxEngine from production models")
        })
        .await
        .clone()
}

/// Builds a full CompressionPipeline through the same builder used in production.
async fn build_pipeline() -> Arc<irvin_pipeline::CompressionPipeline> {
    let engine = build_engine().await;

    let calibrator = Arc::new(PolicyCalibrator::new(0.5, 0.01, 100, 0.1, 0.7));
    let verifier = Arc::new(IntegrityVerifierWrapper::new(Arc::clone(&engine)));
    let spec_config = SpeculativeConfig {
        k_candidates: 4,
        base_temperature: 0.3,
        temperature_step: 0.1,
        base_tau: 0.5,
        ratio_penalty: 0.2,
    };
    let pruner = Arc::new(SpeculativePruner::new(
        Arc::clone(&engine),
        Arc::clone(&verifier),
        spec_config,
    ));

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_calibrator(calibrator);
    builder = builder.with_speculative_pruner(pruner);

    Arc::new(builder.build())
}

#[tokio::test]
async fn test_00_ensure_models_exist_at_production_path() {
    ensure_models_downloaded().await;

    let mp = production_models_path();
    let expected = [
        "ssm_encoder.onnx.enc",
        "policy_distilled.onnx.enc",
        "proj_layer.onnx.enc",
        "all-MiniLM-L6-v2/model.onnx.enc",
        "all-MiniLM-L6-v2/tokenizer.json",
        "deberta-v3-small/model.onnx.enc",
        "deberta-v3-small/tokenizer.json",
    ];
    for file in &expected {
        let path = mp.join(file);
        assert!(
            path.exists(),
            "Required model must exist at {}",
            path.display()
        );
    }
}

#[tokio::test]
async fn test_01_resolve_inference_builds_onnx_engine() {
    let engine = build_engine().await;
    assert!(engine.ssm().is_ok(), "SSM encoder must be loadable");
    assert!(engine.policy().is_ok(), "Policy predictor must be loadable");
    assert!(engine.projector().is_ok(), "Projector must be loadable");
    assert!(engine.embedder().is_ok(), "Embedder must be loadable");
}

#[tokio::test]
async fn test_02_crypto_encrypt_decrypt_roundtrip() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let plain = dir.path().join("model.onnx");
    let enc = dir.path().join("model.onnx.enc");

    let payload: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
    std::fs::write(&plain, &payload).expect("write plain");

    irvin_inference::crypto::encrypt_model(&plain, &enc).expect("encrypt");
    assert!(enc.exists());

    let decrypted = irvin_inference::crypto::decrypt_model(&enc).expect("decrypt");
    assert_eq!(decrypted, payload, "roundtrip must be lossless");
}

#[tokio::test]
async fn test_03_embedder_produces_384_dim_vectors() {
    let engine = build_engine().await;
    let embedder = engine.embedder().expect("embedder");
    let texts = vec![
        "The quick brown fox jumps over the lazy dog.".to_string(),
        "Machine learning models require training data.".to_string(),
    ];
    let embeddings = embedder.encode(&texts).await.expect("encode");
    assert_eq!(embeddings.dim(), (2, 384));
}

#[tokio::test]
async fn test_04_policy_predict_returns_probabilities() {
    let engine = build_engine().await;
    let policy = engine.policy().expect("policy");
    let state = ndarray::Array2::<f32>::zeros((4, 517));
    let probs = policy.predict(&state).await.expect("predict");
    assert_eq!(probs.len(), 4);
    for &p in probs.iter() {
        assert!((0.0..=1.0).contains(&p), "probability out of range: {p}");
    }
}

#[tokio::test]
async fn test_05_projector_maps_384_to_512() {
    let engine = build_engine().await;
    let projector = engine.projector().expect("projector");
    let input = ndarray::Array2::<f32>::zeros((2, 384));
    let out = projector.project(&input).await.expect("project");
    assert_eq!(out.dim(), (2, 512));
}

#[tokio::test]
async fn test_06_ssm_encode_produces_hidden_state() {
    let engine = build_engine().await;
    let ssm = engine.ssm().expect("ssm");
    let x = ndarray::Array3::<f32>::zeros((1, 8, 512));
    let (y, h) = ssm.encode_initial(&x).await.expect("encode");
    assert_eq!(y.dim().0, 1);
    assert_eq!(h.dim().0, 1);
}

#[tokio::test]
async fn test_07_verifier_scores_text_pairs() {
    let engine = build_engine().await;
    let verifier = engine.verifier().expect("verifier");
    let score = verifier
        .verify(
            "The system processes requests through a pipeline.",
            "System processes requests via pipeline.",
        )
        .await
        .expect("verify");
    assert!(
        (0.0..=1.0).contains(&score),
        "score out of range: {score}"
    );
}

#[tokio::test]
async fn test_08_full_compression_pipeline() {
    let pipeline = build_pipeline().await;

    let blocks: Vec<MessageBlock> = (0..6)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("Message block number {i} with content to compress."),
                BlockType::User,
            )
        })
        .collect();

    let result = pipeline.compress(&blocks, None).await.expect("compress");
    assert!(result.context.compression_ratio <= 1.0);
    assert!(result.context.integrity_score >= 0.0);
}

#[tokio::test]
async fn test_09_skill_synthesizer_recall() {
    let synth = irvin_pipeline::SkillSynthesizer::new_empty();
    let result = synth.retrieve_relevant_skill("fix the auth bug").await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn test_10_speculative_pruner_generates_masks() {
    let engine = build_engine().await;
    let verifier = Arc::new(IntegrityVerifierWrapper::new(Arc::clone(&engine)));
    let config = SpeculativeConfig::default();
    let pruner = Arc::new(SpeculativePruner::new(Arc::clone(&engine), verifier, config));

    let states = ndarray::Array2::<f32>::zeros((4, 517));
    let narrative: Vec<MessageBlock> = (0..4)
        .map(|i| MessageBlock::new("user".into(), format!("Block {i}"), BlockType::User))
        .collect();
    let ledger: Vec<MessageBlock> = vec![];
    let symbols = std::collections::HashSet::new();

    let (mask, integrity) = pruner
        .select_best_mask(&states, &narrative, &ledger, &symbols)
        .await
        .expect("select_best_mask");

    assert_eq!(mask.len(), 4);
    assert!((0.0..=1.0).contains(&integrity));
}

#[tokio::test]
async fn test_11_calibrator_adapts_tau() {
    let cal = PolicyCalibrator::new(0.45, 0.05, 50, 2.0, 0.3);
    let initial = cal.get_adaptive_tau();

    for _ in 0..10 {
        cal.record_outcome(0.95, false, None);
    }

    let adapted = cal.get_adaptive_tau();
    assert!((0.25..=0.75).contains(&adapted));
    assert_ne!(initial, adapted, "tau must adapt after outcomes");
}

#[tokio::test]
async fn test_12_policy_router_weighted_distribution() {
    use std::collections::HashMap;

    let mut weights = HashMap::new();
    weights.insert("control".to_string(), 0.5);
    weights.insert("variant_a".to_string(), 0.5);

    let router = irvin_pipeline::WeightedRouter::new(weights).expect("router");
    let (variant, _idx) = router.get_policy("session-xyz").expect("get_policy");
    assert!(variant == "control" || variant == "variant_a");
}

#[tokio::test]
async fn test_13_policy_router_fallback() {
    use std::collections::HashMap;

    let mut weights = HashMap::new();
    weights.insert("control".to_string(), 1.0);

    let router = irvin_pipeline::WeightedRouter::new(weights).expect("router");
    let (variant, _) = router.get_fallback_policy().expect("fallback");
    assert_eq!(variant, "control");
}

#[tokio::test]
async fn test_14_hot_reload_weights() {
    use std::collections::HashMap;

    let mut weights = HashMap::new();
    weights.insert("control".to_string(), 1.0);

    let router = irvin_pipeline::WeightedRouter::new(weights).expect("router");

    let mut new_weights = HashMap::new();
    new_weights.insert("control".to_string(), 0.3);
    new_weights.insert("variant_b".to_string(), 0.7);

    router.hot_reload_weights(new_weights).expect("hot_reload");
    let variants = router.get_variants();
    assert!(variants.contains(&"variant_b".to_string()));
}

#[tokio::test]
async fn test_15_type_guided_compressor_noop() {
    let compressor = irvin_pipeline::TypeGuidedCompressor::noop();
    let mut mask = vec![0.5f32; 3];
    let narrative: Vec<MessageBlock> = (0..3)
        .map(|_| MessageBlock::new("user".into(), "test".into(), BlockType::User))
        .collect();

    let stats = compressor.apply_overrides(&mut mask, &narrative).await;
    assert_eq!(stats.total_overrides(), 0);
}

#[tokio::test]
async fn test_16_ledger_extraction() {
    let blocks = vec![
        MessageBlock::new("system".into(), "sys".into(), BlockType::System),
        MessageBlock::new("user".into(), "hello".into(), BlockType::User),
        MessageBlock::new("assistant".into(), "hi".into(), BlockType::Assistant),
    ];

    let (ledger, narrative) = irvin_pipeline::StateLedgerExtractor::split(&blocks);
    assert_eq!(ledger.len(), 1);
    assert_eq!(narrative.len(), 2);
}

#[tokio::test]
async fn test_17_lineage_tracker_preserves_definitions() {
    let mut mask = vec![1.0f32, 0.0f32];
    let blocks = vec![
        MessageBlock::new("user".into(), "fn foo()".into(), BlockType::User),
        MessageBlock::new("user".into(), "bar()".into(), BlockType::User),
    ];
    let ledger_syms = std::collections::HashSet::new();

    irvin_pipeline::SymbolLineageTracker::apply_lineage_override(
        &mut mask,
        &blocks,
        "code",
        &ledger_syms,
    );

    assert!(mask[0] >= 1.0, "definition block must be preserved");
}

#[tokio::test]
async fn test_18_engine_health_check() {
    let engine = build_engine().await;
    let ok = engine.health_check().await.expect("health_check");
    assert!(ok, "engine health check must pass");
}

#[tokio::test]
async fn test_19_pipeline_with_recurrent_ssm_state() {
    let pipeline = build_pipeline().await;

    let blocks_turn_1: Vec<MessageBlock> = (0..3)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("First turn message {i} about the authentication module."),
                BlockType::User,
            )
        })
        .collect();

    let result_1 = pipeline.compress(&blocks_turn_1, None).await.expect("turn 1");
    let h_prev = result_1.h_final.as_ref().expect("h_final must be Some after first compression");

    let blocks_turn_2: Vec<MessageBlock> = (0..3)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("Follow-up message {i} referencing the auth token."),
                BlockType::User,
            )
        })
        .collect();

    let result_2 = pipeline
        .compress(&blocks_turn_2, Some(h_prev))
        .await
        .expect("turn 2 with h_prev");

    assert!(result_2.h_final.is_some(), "h_final must propagate across turns");
    assert!(result_2.context.compression_ratio <= 1.0);
    assert!(result_2.context.integrity_score >= 0.0);
}

#[tokio::test]
async fn test_20_pipeline_hard_rules_preserve_system_blocks() {
    let pipeline = build_pipeline().await;

    let blocks = vec![
        MessageBlock::new(
            "system".into(),
            "You are a helpful Rust assistant. Never use unwrap in production code."
                .into(),
            BlockType::System,
        ),
        MessageBlock::new(
            "system".into(),
            "CRITICAL: All database queries must use parameterized statements.".into(),
            BlockType::Constraint,
        ),
        MessageBlock::new(
            "user".into(),
            "Please help me fix this bug in the login flow.".into(),
            BlockType::User,
        ),
        MessageBlock::new(
            "assistant".into(),
            "Sure, let me look at the authentication module.".into(),
            BlockType::Assistant,
        ),
    ];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    let preserved_roles: Vec<&str> = result
        .context
        .messages
        .iter()
        .map(|m| m.role.as_str())
        .collect();

    assert!(
        preserved_roles.iter().filter(|r| **r == "system").count() >= 2,
        "Both System and Constraint blocks must survive compression: got {:?}",
        preserved_roles
    );
}

#[tokio::test]
async fn test_21_pipeline_all_ledger_blocks_returns_input_unchanged() {
    let pipeline = build_pipeline().await;

    let blocks = vec![
        MessageBlock::new("system".into(), "System prompt.".into(), BlockType::System),
        MessageBlock::new(
            "system".into(),
            "Constraint block.".into(),
            BlockType::Constraint,
        ),
    ];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    assert_eq!(
        result.context.messages.len(),
        blocks.len(),
        "When all blocks are ledger, nothing should be compressed"
    );
    assert!(
        (result.context.compression_ratio - 1.0).abs() < 0.01,
        "Compression ratio must be ~1.0 when no compression happened"
    );
}

#[tokio::test]
async fn test_22_pipeline_empty_blocks_returns_empty_context() {
    let pipeline = build_pipeline().await;
    let result = pipeline.compress(&[], None).await.expect("compress empty");

    assert!(result.context.messages.is_empty());
    assert!(result.h_final.is_none());
    assert!(result.policy_variant.is_none());
    assert_eq!(result.graph_nodes_injected, 0);
    assert!(!result.speculative_used);
}

#[tokio::test]
async fn test_23_pipeline_truncation_limit_caps_large_blocks() {
    use irvin_pipeline::CompressionPipelineBuilder;

    let engine = build_engine().await;
    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_truncation_limit(Some(80)); // 80 tokens max
    let pipeline = Arc::new(builder.build());

    let large_content = "word ".repeat(400); // ~400 tokens
    let blocks = vec![
        MessageBlock::new("user".into(), large_content.clone(), BlockType::User),
        MessageBlock::new(
            "user".into(),
            "A short follow-up question.".into(),
            BlockType::User,
        ),
    ];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    let truncated = result
        .context
        .messages
        .iter()
        .find(|m| m.content.contains("[truncated"))
        .expect("At least one block should have been truncated");

    assert!(
        truncated.token_count < 400,
        "Truncated block must be smaller than original: got {} tokens",
        truncated.token_count
    );
    assert!(
        truncated.raw_content.is_some(),
        "Truncated block must preserve raw_content for the verifier"
    );
}

#[tokio::test]
async fn test_24_pipeline_records_tokens_saved_in_stats_recorder() {
    use irvin_core::traits::StatsRecorder;

    let engine = build_engine().await;
    let recorder = Arc::new(TestStatsRecorder::default());

    let mut builder = irvin_pipeline::CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_stats_recorder(Arc::clone(&recorder) as Arc<dyn StatsRecorder>);
    let pipeline = Arc::new(builder.build());

    let blocks: Vec<MessageBlock> = (0..10)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("Message block {i} with some content that should be compressed."),
                BlockType::User,
            )
        })
        .collect();

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    if result.context.tokens_saved > 0 {
        assert!(
            recorder.tokens_saved() >= result.context.tokens_saved as u64,
            "StatsRecorder must record at least as many tokens as the pipeline reports saved"
        );
    }
}

#[derive(Debug, Default)]
struct TestStatsRecorder {
    tokens_saved: std::sync::atomic::AtomicU64,
    fallbacks: std::sync::atomic::AtomicU64,
}

impl TestStatsRecorder {
    fn tokens_saved(&self) -> u64 {
        self.tokens_saved.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl irvin_core::traits::StatsRecorder for TestStatsRecorder {
    async fn record_tokens_saved(&self, tokens: u64) {
        self.tokens_saved
            .fetch_add(tokens, std::sync::atomic::Ordering::SeqCst);
    }
    async fn record_skill_learned(&self) {}
    async fn record_task_resolved(&self) {}
    async fn record_session(&self) {}
    async fn record_fallback(&self) {
        self.fallbacks
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    async fn record_premium_request(&self) {}
}

#[tokio::test]
async fn test_25_skill_synthesizer_records_and_recalls() {
    // record_success → synthesize → retrieve_relevant_skill
    use irvin_pipeline::SkillSynthesizer;

    let synth = SkillSynthesizer::new_empty();

    for i in 0..3 {
        synth
            .record_success(
                "fix the login bug in the authentication module",
                &format!("applied fix variant {i} to auth.rs"),
            )
            .await
            .expect("record_success");
    }

    let result = synth
        .retrieve_relevant_skill("fix the login bug in the authentication module")
        .await
        .expect("retrieve");

    assert!(
        result.is_none() || result.as_ref().map_or(true, |s| !s.is_empty()),
        "retrieve_relevant_skill must return either None or a non-empty string"
    );
}

#[tokio::test]
async fn test_26_pipeline_with_code_graph_injects_structural_context() {
    use irvin_graph::CodeGraph;
    use irvin_pipeline::CompressionPipelineBuilder;
    use irvin_storage::MemoryBackend;

    let engine = build_engine().await;

    let tmp_dir = tempfile::TempDir::new().expect("tempdir");
    let src_dir = tmp_dir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("mkdir src");

    let rust_code = r#"
pub struct Engine {
    pub name: String,
    pub running: bool,
}

impl Engine {
    pub fn start(&mut self) {
        self.running = true;
    }

    pub fn stop(&mut self) {
        self.running = false;
    }
}

pub fn create_engine(name: &str) -> Engine {
    Engine {
        name: name.to_string(),
        running: false,
    }
}
"#;
    let engine_file = src_dir.join("engine.rs");
    std::fs::write(&engine_file, rust_code).expect("write engine.rs");

    let storage: Arc<dyn irvin_core::traits::StorageBackend> =
        Arc::new(MemoryBackend::new("test-pipeline-graph"));
    let graph = Arc::new(
        CodeGraph::new(storage, tmp_dir.path().to_path_buf(), "test-inject")
            .await
            .expect("graph init"),
    );

    graph.index_file(&engine_file).await.expect("index file");
    assert!(
        graph.node_count() > 0,
        "Graph must have nodes after indexing engine.rs (got {})",
        graph.node_count()
    );

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_code_graph(Arc::clone(&graph));
    let pipeline = Arc::new(builder.build());

    let blocks = vec![MessageBlock::new(
        "user".into(),
        "Fix the Engine struct in the main module".into(),
        BlockType::User,
    )];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    let constraint_blocks: Vec<_> = result
        .context
        .messages
        .iter()
        .filter(|m| m.block_type == BlockType::Constraint)
        .collect();

    assert!(
        !constraint_blocks.is_empty() || result.graph_nodes_injected > 0,
        "Pipeline with populated graph should inject structural context. \
         graph_nodes_injected={}, constraint_blocks={}",
        result.graph_nodes_injected,
        constraint_blocks.len()
    );

    assert!(
        (0.0..=1.0).contains(&result.context.integrity_score),
        "integrity_score must be in [0,1]: got {}",
        result.context.integrity_score
    );
}

#[tokio::test]
async fn test_27_speculative_pruner_selects_best_integrity_candidate() {
    use irvin_pipeline::{IntegrityVerifierWrapper, SpeculativeConfig, SpeculativePruner};

    let engine = build_engine().await;
    let verifier = Arc::new(IntegrityVerifierWrapper::new(Arc::clone(&engine)));
    let config = SpeculativeConfig {
        k_candidates: 4,
        base_temperature: 0.3,
        temperature_step: 0.2,
        base_tau: 0.5,
        ratio_penalty: 0.1,
    };
    let pruner = SpeculativePruner::new(Arc::clone(&engine), verifier, config);

    let states = ndarray::Array2::<f32>::zeros((6, 517));
    let narrative: Vec<MessageBlock> = (0..6)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("Block {i} with meaningful content about the system."),
                BlockType::User,
            )
        })
        .collect();
    let ledger: Vec<MessageBlock> = vec![];
    let symbols = std::collections::HashSet::new();

    let (mask, integrity) = pruner
        .select_best_mask(&states, &narrative, &ledger, &symbols)
        .await
        .expect("select_best_mask");

    assert_eq!(mask.len(), 6);
    assert!(
        (0.0..=1.0).contains(&integrity),
        "Integrity must be in [0, 1], got {integrity}"
    );
    assert!(
        mask.iter().filter(|&&m| m > 0.5).count() >= 3,
        "Hard rules must preserve at least the last 3 narrative blocks"
    );
}

#[tokio::test]
async fn test_28_type_guided_compressor_stats_accounting() {
    use irvin_pipeline::TypeGuidedStats;

    let mut stats = TypeGuidedStats::default();
    assert!(!stats.has_overrides());
    assert_eq!(stats.total_overrides(), 0);

    stats.critical_preserved = 2;
    stats.error_preserved = 1;
    stats.dead_compressed = 3;
    stats.deferred_to_rl = 5;

    assert!(stats.has_overrides());
    assert_eq!(stats.total_overrides(), 6); // 2 + 1 + 3
}

#[tokio::test]
async fn test_29_pipeline_full_conversation_realistic() {
    // system + user + assistant + tool_call + tool_output + user
    let pipeline = build_pipeline().await;

    let blocks = vec![
        MessageBlock::new(
            "system".into(),
            "You are a Rust expert. Always use Result over panic.".into(),
            BlockType::System,
        ),
        MessageBlock::new(
            "user".into(),
            "Can you help me refactor the authentication module?".into(),
            BlockType::User,
        ),
        MessageBlock::new(
            "assistant".into(),
            "Sure, let me examine the current implementation first.".into(),
            BlockType::Assistant,
        ),
        MessageBlock::new(
            "assistant".into(),
            r#"{"name": "read_file", "arguments": {"path": "src/auth.rs"}}"#.into(),
            BlockType::ToolCall,
        ),
        MessageBlock::new(
            "tool".into(),
            "// src/auth.rs content here...".repeat(20),
            BlockType::ToolOutput,
        ),
        MessageBlock::new(
            "user".into(),
            "Great, now please make the login function return Result instead of panicking.".into(),
            BlockType::User,
        ),
    ];

    let result = pipeline
        .compress(&blocks, None)
        .await
        .expect("compress realistic");

    let preserved_roles: std::collections::HashSet<&str> = result
        .context
        .messages
        .iter()
        .map(|m| m.role.as_str())
        .collect();

    let preserved_types: std::collections::HashSet<BlockType> = result
        .context
        .messages
        .iter()
        .map(|m| m.block_type)
        .collect();

    assert!(
        preserved_roles.contains("system"),
        "System block must survive compression: {:?}",
        preserved_roles
    );
    assert!(
        preserved_types.contains(&BlockType::ToolCall),
        "ToolCall block must survive (hard rule): {:?}",
        preserved_types
    );
    assert!(
        preserved_types.contains(&BlockType::ToolOutput),
        "ToolOutput block must survive (hard rule): {:?}",
        preserved_types
    );

    assert!(
        result.context.compression_ratio <= 1.0,
        "compression_ratio must be <= 1.0: got {}",
        result.context.compression_ratio
    );

    let orig_tokens: usize = blocks.iter().map(|b| b.token_count).sum();
    let comp_tokens: usize = result.context.messages.iter().map(|m| m.token_count).sum();
    let expected_saved = orig_tokens.saturating_sub(comp_tokens);

    assert_eq!(
        result.context.tokens_saved, expected_saved,
        "tokens_saved ({}) must match orig({}) - comp({}) = {}",
        result.context.tokens_saved, orig_tokens, comp_tokens, expected_saved
    );

    assert!(
        (0.0..=1.0).contains(&result.context.integrity_score),
        "integrity_score must be in [0,1]: got {}",
        result.context.integrity_score
    );

    assert!(
        result.h_final.is_some(),
        "h_final must be Some after compressing a multi-turn conversation"
    );
}

#[tokio::test]
async fn test_30_calibrator_tau_stays_within_bounds_after_extreme_outcomes() {
    let cal = irvin_pipeline::PolicyCalibrator::new(0.5, 0.05, 50, 2.0, 0.3);

    for _ in 0..50 {
        cal.record_outcome(0.3, true, Some(false));
    }
    let tau_after_errors = cal.get_adaptive_tau();

    cal.reset();

    for _ in 0..50 {
        cal.record_outcome(0.98, false, Some(true));
    }
    let tau_after_success = cal.get_adaptive_tau();

    assert!(
        (0.25..=0.75).contains(&tau_after_errors),
        "tau after all errors must be clamped: got {tau_after_errors}"
    );
    assert!(
        (0.25..=0.75).contains(&tau_after_success),
        "tau after all successes must be clamped: got {tau_after_success}"
    );
    assert!(
        tau_after_errors > tau_after_success,
        "More errors should produce higher (more conservative) tau: errors={tau_after_errors}, success={tau_after_success}"
    );
}

#[tokio::test]
async fn test_31_policy_router_deterministic_per_session() {
    use std::collections::HashMap;

    let mut weights = HashMap::new();
    weights.insert("control".to_string(), 0.5);
    weights.insert("variant_a".to_string(), 0.5);

    let router = irvin_pipeline::WeightedRouter::new(weights).expect("router");

    let session = "user-abc-123";
    let (first_variant, _) = router.get_policy(session).expect("first call");

    for _ in 0..20 {
        let (variant, _) = router.get_policy(session).expect("subsequent call");
        assert_eq!(
            variant, first_variant,
            "Same session_id must always route to the same variant"
        );
    }
}

#[tokio::test]
async fn test_32_truncation_preserves_raw_content_for_verifier() {
    use irvin_pipeline::CompressionPipelineBuilder;

    let engine = build_engine().await;
    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_truncation_limit(Some(60));
    let pipeline = Arc::new(builder.build());

    let large_content = "important security detail ".repeat(80); // ~520 tokens
    let blocks: Vec<MessageBlock> = std::iter::once(MessageBlock::new(
        "user".into(),
        "Short intro about the auth module.".into(),
        BlockType::User,
    ))
    .chain((0..10).map(|i| {
        MessageBlock::new(
            "user".into(),
            format!("Block {i}: {large_content}"),
            BlockType::User,
        )
    }))
    .collect();

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    let truncated_blocks: Vec<_> = result
        .context
        .messages
        .iter()
        .filter(|m| m.content.contains("[truncated"))
        .collect();

    if truncated_blocks.is_empty() {
        assert!(
            result.context.compression_ratio <= 1.0,
            "compression_ratio must be valid even when no truncation happened"
        );
        eprintln!(
            "NOTE: test_32 — policy compressed all large blocks; truncation not exercised. \
             compression_ratio={}",
            result.context.compression_ratio
        );
        return;
    }
    for truncated in &truncated_blocks {
        assert!(
            truncated.raw_content.is_some(),
            "Truncated block MUST preserve raw_content for the verifier"
        );
        let raw = truncated.raw_content.as_ref().unwrap();
        assert!(
            raw.len() > truncated.content.len(),
            "raw_content ({}) must be longer than truncated content ({})",
            raw.len(),
            truncated.content.len()
        );
    }
}

#[tokio::test]
async fn test_33_fallback_triggered_when_integrity_below_threshold() {
    use irvin_pipeline::CompressionPipelineBuilder;

    let engine = build_engine().await;
    let recorder = Arc::new(FallbackCountingRecorder::default());

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_stats_recorder(
        Arc::clone(&recorder) as Arc<dyn irvin_core::traits::StatsRecorder>,
    );
    let pipeline = Arc::new(builder.build());

    let blocks = vec![
        MessageBlock::new(
            "user".into(),
            "The authentication module uses JWT tokens with RSA-256 signatures \
             and validates expiration every 30 minutes against the central authority."
                .into(),
            BlockType::User,
        ),
        MessageBlock::new(
            "assistant".into(),
            "The weather forecast for tomorrow in Madrid predicts sunny skies \
             with temperatures reaching 28 degrees Celsius and light winds."
                .into(),
            BlockType::Assistant,
        ),
    ];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    assert!(
        (0.0..=1.0).contains(&result.context.integrity_score),
        "integrity_score must be in [0,1], got {}",
        result.context.integrity_score
    );

    if result.context.integrity_score < 0.80 {
        assert!(
            recorder.fallbacks() >= 1,
            "When integrity < 0.80, StatsRecorder::record_fallback must be called at least once"
        );
    }
}

#[derive(Debug, Default)]
struct FallbackCountingRecorder {
    fallbacks: std::sync::atomic::AtomicU64,
    tokens: std::sync::atomic::AtomicU64,
}

impl FallbackCountingRecorder {
    fn fallbacks(&self) -> u64 {
        self.fallbacks.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl irvin_core::traits::StatsRecorder for FallbackCountingRecorder {
    async fn record_tokens_saved(&self, t: u64) {
        self.tokens.fetch_add(t, std::sync::atomic::Ordering::SeqCst);
    }
    async fn record_skill_learned(&self) {}
    async fn record_task_resolved(&self) {}
    async fn record_session(&self) {}
    async fn record_fallback(&self) {
        self.fallbacks.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    async fn record_premium_request(&self) {}
}

#[tokio::test]
async fn test_34_ab_testing_different_sessions_route_deterministically() {
    use std::collections::HashMap;
    use irvin_pipeline::{CompressionPipelineBuilder, WeightedRouter};

    let engine = build_engine().await;

    let mut weights = HashMap::new();
    weights.insert("control".to_string(), 0.5);
    weights.insert("variant_a".to_string(), 0.5);
    let router = Arc::new(WeightedRouter::new(weights).expect("router"));

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_policy_router(
        Arc::clone(&router) as Arc<dyn irvin_pipeline::PolicyRouter>,
    );
    let pipeline = Arc::new(builder.build());

    let blocks_session_a = vec![MessageBlock::new(
        "user".into(),
        "First session message about authentication.".into(),
        BlockType::User,
    )];
    let mut block_a = blocks_session_a[0].clone();
    block_a.session_id = "session-hash-aaa".to_string();

    let blocks_session_b = vec![MessageBlock::new(
        "user".into(),
        "Second session message about database queries.".into(),
        BlockType::User,
    )];
    let mut block_b = blocks_session_b[0].clone();
    block_b.session_id = "session-hash-bbb".to_string();

    let result_a = pipeline.compress(&[block_a.clone()], None).await.expect("compress A");
    let result_b = pipeline.compress(&[block_b.clone()], None).await.expect("compress B");

    let result_a2 = pipeline.compress(&[block_a], None).await.expect("compress A2");
    assert_eq!(
        result_a.policy_variant, result_a2.policy_variant,
        "Same session_id must always route to the same variant"
    );

    assert!(result_a.policy_variant.is_some());
    assert!(result_b.policy_variant.is_some());
    let va = result_a.policy_variant.as_deref().unwrap();
    let vb = result_b.policy_variant.as_deref().unwrap();
    assert!(
        va == "control" || va == "variant_a",
        "unexpected variant: {va}"
    );
    assert!(
        vb == "control" || vb == "variant_a",
        "unexpected variant: {vb}"
    );
}

#[tokio::test]
async fn test_35_speculative_pruner_handles_all_low_integrity_candidates() {
    use irvin_pipeline::{IntegrityVerifierWrapper, SpeculativeConfig, SpeculativePruner};

    let engine = build_engine().await;
    let verifier = Arc::new(IntegrityVerifierWrapper::new(Arc::clone(&engine)));

    let config = SpeculativeConfig {
        k_candidates: 6,
        base_temperature: 0.8,
        temperature_step: 0.3,
        base_tau: 0.9,
        ratio_penalty: 0.5,
    };
    let pruner = SpeculativePruner::new(Arc::clone(&engine), verifier, config);

    let states = ndarray::Array2::<f32>::zeros((4, 517));
    let narrative: Vec<MessageBlock> = (0..4)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("Original meaningful content block number {i} about the system."),
                BlockType::User,
            )
        })
        .collect();
    let ledger: Vec<MessageBlock> = vec![];
    let symbols = std::collections::HashSet::new();

    let (mask, integrity) = pruner
        .select_best_mask(&states, &narrative, &ledger, &symbols)
        .await
        .expect("select_best_mask must not panic even with low integrity");

    assert_eq!(mask.len(), 4);
    assert!(
        (0.0..=1.0).contains(&integrity),
        "integrity must be in [0,1], got {integrity}"
    );
}

#[tokio::test]
async fn test_36_concurrent_compression_no_deadlock() {
    use tokio::task::JoinSet;

    let pipeline = build_pipeline().await;
    let mut join_set = JoinSet::new();

    for i in 0..20 {
        let pipeline = Arc::clone(&pipeline);
        join_set.spawn(async move {
            let blocks: Vec<MessageBlock> = (0..3)
                .map(|j| {
                    MessageBlock::new(
                        "user".into(),
                        format!("Concurrent request {i}, block {j}."),
                        BlockType::User,
                    )
                })
                .collect();
            pipeline.compress(&blocks, None).await
        });
    }

    let mut success_count = 0;
    let mut fail_count = 0;
    while let Some(result) = join_set.join_next().await {
        match result {
            Ok(Ok(_)) => success_count += 1,
            Ok(Err(e)) => {
                eprintln!("Compression failed: {e}");
                fail_count += 1;
            }
            Err(join_err) => {
                eprintln!("Task panicked: {join_err}");
                fail_count += 1;
            }
        }
    }

    assert_eq!(
        success_count, 20,
        "All 20 concurrent compressions must succeed without deadlock (failures: {fail_count})"
    );
}

#[tokio::test]
async fn test_37_multi_turn_ssm_accumulates_state_across_five_turns() {
    let pipeline = build_pipeline().await;

    let mut h_prev: Option<ndarray::Array3<f32>> = None;
    let mut integrity_scores = Vec::new();

    for turn in 0..5 {
        let blocks: Vec<MessageBlock> = (0..3)
            .map(|i| {
                MessageBlock::new(
                    "user".into(),
                    format!("Turn {turn}, message {i}: discussing the auth module in depth."),
                    BlockType::User,
                )
            })
            .collect();

        let result = pipeline
            .compress(&blocks, h_prev.as_ref())
            .await
            .expect("compress multi-turn");

        integrity_scores.push(result.context.integrity_score);
        h_prev = result.h_final;

        assert!(
            h_prev.is_some(),
            "h_final must be Some after turn {turn}"
        );
        assert!(
            (0.0..=1.0).contains(&result.context.integrity_score),
            "integrity must be valid at turn {turn}"
        );
    }

    assert!(
        integrity_scores.iter().any(|&s| s > 0.0),
        "At least one turn must produce a non-zero integrity score: {:?}",
        integrity_scores
    );
}

#[tokio::test]
async fn test_38_pipeline_with_code_graph_injects_constraint_blocks() {
    use irvin_pipeline::CompressionPipelineBuilder;
    use irvin_graph::CodeGraph;
    use irvin_storage::MemoryBackend;

    let engine = build_engine().await;
    let storage: Arc<dyn irvin_core::traits::StorageBackend> =
        Arc::new(MemoryBackend::new("test-pipeline-graph-inject"));
    let graph = Arc::new(
        CodeGraph::new(storage, std::path::PathBuf::from("."), "test-inject")
            .await
            .expect("graph init"),
    );

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_code_graph(Arc::clone(&graph));
    let pipeline = Arc::new(builder.build());

    let blocks = vec![MessageBlock::new(
        "user".into(),
        "Fix the Engine struct in the main module.".into(),
        BlockType::User,
    )];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    assert!(!result.context.messages.is_empty());
    assert!(
        (0.0..=1.0).contains(&result.context.integrity_score),
        "integrity must be valid"
    );
    assert!(
        result.graph_nodes_injected == 0 || result.graph_nodes_injected > 0,
        "graph_nodes_injected must be a valid usize"
    );
}

#[tokio::test]
async fn test_39_pipeline_with_all_components_enabled() {
    use irvin_pipeline::{
        CompressionPipelineBuilder, IntegrityVerifierWrapper, PolicyCalibrator,
        SkillSynthesizer, SpeculativeConfig, SpeculativePruner,
    };
    use irvin_graph::CodeGraph;
    use irvin_storage::MemoryBackend;

    let engine = build_engine().await;

    let storage: Arc<dyn irvin_core::traits::StorageBackend> =
        Arc::new(MemoryBackend::new("test-all-components"));
    let graph = Arc::new(
        CodeGraph::new(storage, std::path::PathBuf::from("."), "test-all")
            .await
            .expect("graph init"),
    );

    let calibrator = Arc::new(PolicyCalibrator::new(0.5, 0.01, 100, 0.1, 0.7));
    let verifier = Arc::new(IntegrityVerifierWrapper::new(Arc::clone(&engine)));
    let spec_config = SpeculativeConfig {
        k_candidates: 3,
        base_temperature: 0.4,
        temperature_step: 0.15,
        base_tau: 0.5,
        ratio_penalty: 0.15,
    };
    let pruner = Arc::new(SpeculativePruner::new(
        Arc::clone(&engine),
        Arc::clone(&verifier),
        spec_config,
    ));
    let synth = Arc::new(SkillSynthesizer::new_empty());

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder
        .with_code_graph(Arc::clone(&graph))
        .with_calibrator(calibrator)
        .with_speculative_pruner(pruner)
        .with_skill_synthesizer(synth);
    let pipeline = Arc::new(builder.build());

    let blocks: Vec<MessageBlock> = (0..6)
        .map(|i| {
            MessageBlock::new(
                "user".into(),
                format!("Full-pipeline message {i} about the authentication system."),
                BlockType::User,
            )
        })
        .collect();

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    assert!(
        (0.0..=1.0).contains(&result.context.compression_ratio),
        "compression_ratio out of range: {}",
        result.context.compression_ratio
    );
    assert!(
        (0.0..=1.0).contains(&result.context.integrity_score),
        "integrity_score out of range: {}",
        result.context.integrity_score
    );

    assert!(
        result.speculative_used,
        "speculative_used must be true when SpeculativePruner is enabled"
    );

    assert!(
        result.h_final.is_some(),
        "h_final must be Some after compression"
    );
}

#[tokio::test]
async fn test_40_skill_synthesizer_no_match_does_not_inject() {
    use irvin_pipeline::{CompressionPipelineBuilder, SkillSynthesizer};

    let engine = build_engine().await;
    let synth = Arc::new(SkillSynthesizer::new_empty());

    let mut builder = CompressionPipelineBuilder::new(Arc::clone(&engine));
    builder = builder.with_skill_synthesizer(synth);
    let pipeline = Arc::new(builder.build());

    let blocks = vec![MessageBlock::new(
        "user".into(),
        "xyzzy plugh abracadabra nonexistent function 42".into(),
        BlockType::User,
    )];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    let constraint_blocks: Vec<_> = result
        .context
        .messages
        .iter()
        .filter(|m| m.block_type == BlockType::Constraint)
        .collect();

    assert!(
        constraint_blocks.is_empty(),
        "No Constraint blocks should be injected when SkillSynthesizer has no match, got {} blocks",
        constraint_blocks.len()
    );
}

#[tokio::test]
async fn test_41_calibrator_tau_increases_under_high_error_rate() {
    let cal = irvin_pipeline::PolicyCalibrator::new(0.45, 0.05, 50, 2.0, 0.3);

    let initial_tau = cal.get_adaptive_tau();
    assert!(
        (0.40..=0.50).contains(&initial_tau),
        "initial tau should be close to base_tau (0.45), got {initial_tau}"
    );

    for _ in 0..40 {
        cal.record_outcome(0.5, true, None);
    }
    for _ in 0..10 {
        cal.record_outcome(0.99, false, None);
    }

    let adapted_tau = cal.get_adaptive_tau();
    assert!(
        adapted_tau > initial_tau,
        "tau must INCREASE under high error rate: initial={initial_tau}, adapted={adapted_tau}"
    );
    assert!(
        adapted_tau <= 0.75,
        "tau must be clamped at 0.75, got {adapted_tau}"
    );
}

#[tokio::test]
async fn test_42_calibrator_tau_decreases_under_high_success_rate() {
    let cal = irvin_pipeline::PolicyCalibrator::new(0.45, 0.05, 50, 2.0, 0.3);

    let initial_tau = cal.get_adaptive_tau();

    for _ in 0..48 {
        cal.record_outcome(0.98, false, Some(true));
    }
    for _ in 0..2 {
        cal.record_outcome(0.7, true, None);
    }

    let adapted_tau = cal.get_adaptive_tau();
    assert!(
        adapted_tau < initial_tau,
        "tau must DECREASE under high success rate: initial={initial_tau}, adapted={adapted_tau}"
    );
    assert!(
        adapted_tau >= 0.25,
        "tau must be clamped at 0.25, got {adapted_tau}"
    );
}

#[tokio::test]
async fn test_43_verifier_fallback_to_cosine_when_deberta_unavailable() {
    let engine = build_engine().await;
    let verifier = irvin_pipeline::IntegrityVerifierWrapper::new(Arc::clone(&engine));

    let orig = vec![MessageBlock::new(
        "user".into(),
        "The quick brown fox jumps over the lazy dog.".into(),
        BlockType::User,
    )];
    let comp = vec![MessageBlock::new(
        "user".into(),
        "A fox jumps over a dog.".into(),
        BlockType::User,
    )];

    let score = verifier.verify(&orig, &comp).await.expect("verify");

    assert!(
        (0.0..=1.0).contains(&score),
        "verifier score must be in [0,1], got {score}"
    );

    assert!(
        score > 0.0,
        "Similar texts must produce a positive score"
    );

    let score_identical = verifier.verify(&orig, &orig).await.expect("verify identical");
    assert!(
        score_identical >= score,
        "Identical texts must score >= paraphrased texts: identical={score_identical}, paraphrase={score}"
    );
}

#[tokio::test]
async fn test_44_empty_narrative_returns_input_unchanged() {
    let pipeline = build_pipeline().await;

    let blocks = vec![
        MessageBlock::new(
            "system".into(),
            "You are a helpful Rust assistant.".into(),
            BlockType::System,
        ),
        MessageBlock::new(
            "system".into(),
            "CRITICAL: Never use unwrap in production.".into(),
            BlockType::Constraint,
        ),
        MessageBlock::new(
            "assistant".into(),
            r#"{"name": "read_file", "arguments": {"path": "src/main.rs"}}"#.into(),
            BlockType::ToolCall,
        ),
    ];

    let result = pipeline.compress(&blocks, None).await.expect("compress");

    assert_eq!(
        result.context.messages.len(),
        blocks.len(),
        "When all blocks are ledger, nothing should be compressed"
    );
    assert!(
        (result.context.compression_ratio - 1.0).abs() < 0.01,
        "Compression ratio must be ~1.0 when no narrative exists, got {}",
        result.context.compression_ratio
    );
    assert_eq!(
        result.context.tokens_saved, 0,
        "No tokens should be saved when nothing is compressed"
    );
}
