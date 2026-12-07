//! Main compression pipeline with A/B testing support and type-guided compression.
//!
//! This module implements a two-stage compression strategy. First, a type-guided
//! preprocessor queries LSP to identify structurally important code regions and
//! overrides the RL policy mask accordingly. Critical symbols with many references
//! and blocks with active diagnostics are force-preserved, while dead code with
//! zero references is aggressively compressed. Medium-impact symbols defer to the
//! RL policy without override. This preprocessing runs before the RL policy,
//! ensuring structurally important code is never accidentally compressed away.

use crate::calibrator::PolicyCalibrator;
use crate::ledger::StateLedgerExtractor;
use crate::mask::SymbolLineageTracker;
use crate::policy_router::PolicyRouter;
use crate::verifier::IntegrityVerifierWrapper;
#[cfg(feature = "skills")]
use crate::skill_synthesizer::SkillSynthesizer;
#[cfg(feature = "speculative")]
use crate::speculative::SpeculativePruner;
use irvin_core::lsp_types::SymbolImpact;
use irvin_core::traits::{LspDataProvider, NoopLspDataProvider, StatsRecorder};
use irvin_core::{
    BlockType, CharacterBasedCounter, CompressedContext, IrvinError, MessageBlock, Result,
    TokenCounter,
};
use irvin_inference::OnnxEngine;
use ndarray::{Array2, Array3, Axis};
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};

static ENTITY_EXTRACTION_REGEX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\b").expect("Failed to compile entity extraction regex")
});

const LSP_QUERY_TIMEOUT: Duration = Duration::from_millis(500);
const LSP_CONCURRENCY_LIMIT: usize = 10;

/// Truncates a block to fit within the token budget while preserving the head and tail.
///
/// The head of a code block carries imports, type declarations, and function signatures.
/// The tail carries closing braces, exports, and final statements. The middle is the
/// least informative region for most source files, so it is the region that gets dropped.
/// The returned string always fits within `max_tokens`, accounting for the marker line
/// that reports how much was omitted. Blocks that already fit are returned verbatim.
pub(crate) fn truncate_block(content: &str, max_tokens: usize) -> String {
    use std::fmt::Write as _;
    const MARKER_RESERVE_TOKENS: usize = 64;
    let counter = CharacterBasedCounter;
    let original_tokens = counter.count(content);

    if original_tokens <= max_tokens {
        return content.to_string();
    }

    if max_tokens <= MARKER_RESERVE_TOKENS {
        return format!("... [block omitted: {} tokens]\n", original_tokens);
    }

    let budget = max_tokens - MARKER_RESERVE_TOKENS;
    let head_budget = budget * 3 / 4;
    let tail_budget = budget - head_budget;

    let lines: Vec<&str> = content.lines().collect();
    let line_count = lines.len();

    let mut head_end = 0usize;
    let mut head_used = 0usize;
    while head_end < line_count {
        let cost = counter.count(lines[head_end]).saturating_add(1);
        if head_used.saturating_add(cost) > head_budget {
            break;
        }
        head_used += cost;
        head_end += 1;
    }

    let mut tail_start = line_count;
    let mut tail_used = 0usize;
    while tail_start > head_end {
        let cost = counter.count(lines[tail_start - 1]).saturating_add(1);
        if tail_used.saturating_add(cost) > tail_budget {
            break;
        }
        tail_used += cost;
        tail_start -= 1;
    }

    if head_end == 0 && tail_start == line_count {
        let char_budget = budget.saturating_mul(4);
        let head: String = content.chars().take(char_budget).collect();
        let mut out = String::with_capacity(head.len() + 96);
        out.push_str(&head);
        if !out.ends_with('\n') {
            out.push('\n');
        }
        let _ = write!(
            out,
            "... [truncated: {} tokens omitted]\n",
            original_tokens.saturating_sub(counter.count(&head)),
        );
        return out;
    }

    let omitted_lines = tail_start.saturating_sub(head_end);
    let omitted_tokens = original_tokens.saturating_sub(head_used + tail_used);

    let mut result = String::with_capacity(content.len().min(max_tokens * 4 + 256));
    if head_end > 0 {
        result.push_str(&lines[..head_end].join("\n"));
        result.push('\n');
    }
    let _ = write!(
        result,
        "... [truncated: {} lines, {} tokens omitted]\n",
        omitted_lines, omitted_tokens,
    );
    if tail_start < line_count {
        result.push_str(&lines[tail_start..].join("\n"));
    }
    if !result.ends_with('\n') {
        result.push('\n');
    }
    result
}

/// Type-guided compressor that uses LSP data to override the RL policy mask.
///
/// The compressor queries the LSP provider for symbol impact on each narrative block
/// and overrides the mask value accordingly. The architecture follows a three-stage
/// pipeline: blocks flow through the TypeGuidedCompressor to generate overrides,
/// then through the RL Policy to generate a base mask, and finally merge into a
/// final mask. The compressor uses `Arc<dyn LspDataProvider>` internally and is
/// safe for concurrent access.
#[derive(Debug, Clone)]
pub struct TypeGuidedCompressor {
    lsp: Arc<dyn LspDataProvider>,
}

impl TypeGuidedCompressor {
    /// Creates a new type-guided compressor with the given LSP provider.
    #[must_use]
    pub fn new(lsp: Arc<dyn LspDataProvider>) -> Self {
        Self { lsp }
    }

    /// Creates a no-op compressor for use when LSP is unavailable.
    #[must_use]
    pub fn noop() -> Self {
        Self {
            lsp: Arc::new(NoopLspDataProvider),
        }
    }

    /// Applies type-guided overrides to an RL policy mask.
    ///
    /// For each narrative block, queries the LSP provider for symbol impact and
    /// overrides the mask value in place. Returns statistics about the overrides applied.
    pub async fn apply_overrides(
        &self,
        mask: &mut [f32],
        narrative: &[MessageBlock],
    ) -> TypeGuidedStats {
        self.apply_overrides_parallel(mask, narrative).await
    }

    async fn apply_overrides_parallel(
        &self,
        mask: &mut [f32],
        narrative: &[MessageBlock],
    ) -> TypeGuidedStats {
        if mask.is_empty() || narrative.is_empty() || mask.len() != narrative.len() {
            return TypeGuidedStats::default();
        }

        if !self.lsp.is_available().await {
            debug!("TypeGuidedCompressor: LSP unavailable, skipping overrides");
            return TypeGuidedStats::default();
        }

        let candidates: Vec<usize> = narrative
            .iter()
            .enumerate()
            .filter(|(_, block)| {
                matches!(block.block_type, BlockType::User | BlockType::Assistant)
                    && block.metadata.contains_key("file_path")
                    && block.metadata.contains_key("line_start")
            })
            .map(|(i, _)| i)
            .collect();

        if candidates.is_empty() {
            return TypeGuidedStats::default();
        }

        let semaphore = Arc::new(Semaphore::new(LSP_CONCURRENCY_LIMIT));
        let lsp = Arc::clone(&self.lsp);

        let mut handles = Vec::with_capacity(candidates.len());
        for &idx in &candidates {
            let block = &narrative[idx];
            let file_path = match block.metadata.get("file_path") {
                Some(p) => p.clone(),
                None => continue,
            };
            let line: u32 = match block.metadata.get("line_start").and_then(|s| s.parse().ok()) {
                Some(l) => l,
                None => continue,
            };

            let sem = Arc::clone(&semaphore);
            let lsp = Arc::clone(&lsp);
            handles.push(tokio::spawn(async move {
                if sem.acquire().await.is_err() {
                    return (idx, SymbolImpact::Medium);
                }
                let impact = tokio::time::timeout(LSP_QUERY_TIMEOUT, async {
                    lsp.symbol_impact(&file_path, line).await
                })
                .await
                .unwrap_or(SymbolImpact::Medium);
                (idx, impact)
            }));
        }

        let mut stats = TypeGuidedStats::default();
        for handle in handles {
            match handle.await {
                Ok((idx, impact)) => match impact.mask_override() {
                    Some(val) if val >= 0.99 => {
                        if mask[idx] < 1.0 {
                            mask[idx] = 1.0;
                            if impact == SymbolImpact::Critical {
                                stats.critical_preserved += 1;
                            } else {
                                stats.error_preserved += 1;
                            }
                        }
                    }
                    Some(val) if val <= 0.01 => {
                        if mask[idx] > 0.0 {
                            mask[idx] = 0.0;
                            stats.dead_compressed += 1;
                        }
                    }
                    _ => {
                        stats.deferred_to_rl += 1;
                    }
                },
                Err(e) => {
                    warn!("LSP override query task failed: {}", e);
                    stats.deferred_to_rl += 1;
                }
            }
        }

        if stats.has_overrides() {
            debug!(
                "TypeGuidedCompressor: critical={}, errors={}, dead={}, deferred={}",
                stats.critical_preserved,
                stats.error_preserved,
                stats.dead_compressed,
                stats.deferred_to_rl
            );
        }

        stats
    }
}

/// Statistics about type-guided compression overrides.
///
/// Tracks the number of blocks affected by each override category: critical symbols
/// that were force-preserved, error blocks that were force-preserved, dead code blocks
/// that were force-compressed, and blocks that deferred to the RL policy without override.
#[derive(Debug, Clone, Default)]
pub struct TypeGuidedStats {
    /// Number of critical symbols force-preserved.
    pub critical_preserved: usize,
    /// Number of error blocks force-preserved.
    pub error_preserved: usize,
    /// Number of dead code blocks force-compressed.
    pub dead_compressed: usize,
    /// Number of blocks deferred to the RL policy without override.
    pub deferred_to_rl: usize,
}

impl TypeGuidedStats {
    /// Returns true if any overrides were applied.
    #[must_use]
    pub fn has_overrides(&self) -> bool {
        self.critical_preserved > 0
            || self.error_preserved > 0
            || self.dead_compressed > 0
    }

    /// Returns the total number of overrides applied.
    #[must_use]
    pub fn total_overrides(&self) -> usize {
        self.critical_preserved + self.error_preserved + self.dead_compressed
    }
}

/// Result of a compression operation.
///
/// Contains the compressed context, final hidden state from the SSM encoder,
/// the policy variant used for A/B testing, the number of graph nodes injected,
/// and whether speculative pruning was used.
#[derive(Debug, Clone)]
pub struct CompressionResult {
    /// Compressed context returned by the pipeline.
    pub context: CompressedContext,
    /// Final hidden state produced by the SSM encoder.
    pub h_final: Option<Array3<f32>>,
    /// Active A/B testing policy variant, when a router is configured.
    pub policy_variant: Option<String>,
    /// Number of code-graph nodes injected into the ledger.
    pub graph_nodes_injected: usize,
    /// Whether the speculative pruner was used for mask selection.
    pub speculative_used: bool,
}

impl CompressionResult {
    /// Build a compression result from its constituent parts.
    #[must_use]
    pub fn new(
        context: CompressedContext,
        h_final: Option<Array3<f32>>,
        policy_variant: Option<String>,
        graph_nodes_injected: usize,
        speculative_used: bool,
    ) -> Self {
        Self {
            context,
            h_final,
            policy_variant,
            graph_nodes_injected,
            speculative_used,
        }
    }
}

/// Main compression pipeline with advanced features.
///
/// Orchestrates the full compression workflow including ledger extraction, graph context
/// injection, skill synthesis, SSM encoding, policy prediction, type-guided overrides,
/// truncation, and integrity verification.
#[derive(Debug)]
pub struct CompressionPipeline {
    engine: Arc<OnnxEngine>,
    calibrator: Option<Arc<PolicyCalibrator>>,
    verifier: IntegrityVerifierWrapper,
    #[cfg(feature = "graph")]
    code_graph: Option<Arc<irvin_graph::CodeGraph>>,
    #[cfg(feature = "skills")]
    skill_synthesizer: Option<Arc<SkillSynthesizer>>,
    #[cfg(feature = "speculative")]
    speculative_pruner: Option<Arc<SpeculativePruner>>,
    policy_router: Option<Arc<dyn PolicyRouter>>,
    stats_recorder: Option<Arc<dyn StatsRecorder>>,
    type_guided: Option<TypeGuidedCompressor>,
    truncation_limit: Option<usize>,
}

impl CompressionPipeline {
    /// Builds a new compression pipeline with the given components.
    #[must_use]
    pub fn new(
        engine: Arc<OnnxEngine>,
        calibrator: Option<Arc<PolicyCalibrator>>,
        policy_router: Option<Arc<dyn PolicyRouter>>,
    ) -> Self {
        let verifier = IntegrityVerifierWrapper::new(Arc::clone(&engine));
        Self {
            engine,
            calibrator,
            verifier,
            #[cfg(feature = "graph")]
            code_graph: None,
            #[cfg(feature = "skills")]
            skill_synthesizer: None,
            #[cfg(feature = "speculative")]
            speculative_pruner: None,
            policy_router,
            stats_recorder: None,
            type_guided: None,
            truncation_limit: None,
        }
    }

    /// Builds a new compression pipeline with all optional components.
    #[must_use]
    pub fn with_stats_recorder(
        engine: Arc<OnnxEngine>,
        calibrator: Option<Arc<PolicyCalibrator>>,
        #[cfg(feature = "graph")] code_graph: Option<Arc<irvin_graph::CodeGraph>>,
        #[cfg(feature = "skills")] skill_synthesizer: Option<Arc<SkillSynthesizer>>,
        #[cfg(feature = "speculative")] speculative_pruner: Option<Arc<SpeculativePruner>>,
        policy_router: Option<Arc<dyn PolicyRouter>>,
        stats_recorder: Option<Arc<dyn StatsRecorder>>,
    ) -> Self {
        let verifier = IntegrityVerifierWrapper::new(Arc::clone(&engine));
        Self {
            engine,
            calibrator,
            verifier,
            #[cfg(feature = "graph")]
            code_graph,
            #[cfg(feature = "skills")]
            skill_synthesizer,
            #[cfg(feature = "speculative")]
            speculative_pruner,
            policy_router,
            stats_recorder,
            type_guided: None,
            truncation_limit: None,
        }
    }

    /// Enables type-guided compression with the given LSP provider.
    ///
    /// Must be called after construction and before the first compress call.
    pub fn enable_type_guided(&mut self, lsp: Arc<dyn LspDataProvider>) {
        self.type_guided = Some(TypeGuidedCompressor::new(lsp));
        info!("TypeGuidedCompressor enabled for compression pipeline");
    }

    /// Enables type-guided compression with an external LSP data provider.
    ///
    /// This is the primary entry point for the SDK builder to inject the LspEnricher
    /// wrapped as `Arc<dyn LspDataProvider>`.
    pub fn enable_type_guided_with_provider(&mut self, lsp: Arc<dyn LspDataProvider>) {
        self.type_guided = Some(TypeGuidedCompressor::new(lsp));
        info!("TypeGuidedCompressor enabled via external provider");
    }

    fn extract_meta(blocks: &[MessageBlock]) -> Array2<f32> {
        let mut meta = Array2::zeros((blocks.len(), 5));
        for (i, block) in blocks.iter().enumerate() {
            match block.block_type {
                BlockType::System => meta[[i, 0]] = 1.0,
                BlockType::User => meta[[i, 1]] = 1.0,
                BlockType::Assistant => meta[[i, 2]] = 1.0,
                BlockType::ToolCall => meta[[i, 3]] = 1.0,
                BlockType::ToolOutput => meta[[i, 4]] = 1.0,
                _ => {}
            }
        }
        meta
    }

    /// Compresses the given message blocks using the full pipeline.
    ///
    /// The pipeline extracts ledger blocks, injects graph context and skill macros,
    /// encodes narrative blocks through the SSM, generates a compression mask using
    /// the RL policy with type-guided overrides, applies truncation where needed,
    /// and verifies semantic integrity.
    pub async fn compress(
        &self,
        blocks: &[MessageBlock],
        h_prev: Option<&Array3<f32>>,
    ) -> Result<CompressionResult> {
        if blocks.is_empty() {
            return Ok(CompressionResult::new(
                CompressedContext::new(vec![], 0, 0, 1.0),
                None,
                None,
                0,
                false,
            ));
        }

        info!(
            "Starting advanced compression pipeline for {} blocks",
            blocks.len()
        );

        let session_id = &blocks[0].session_id;

        let (policy_variant, active_policy_variant_name) = if let Some(router) = &self.policy_router
        {
            match router.get_policy(session_id) {
                Ok((variant_name, _idx)) => {
                    info!(
                        "A/B Testing: Session '{}' routed to variant '{}'",
                        session_id, variant_name
                    );
                    (Some(variant_name.clone()), variant_name)
                }
                Err(e) => {
                    warn!(
                        "A/B Testing: Failed to route session '{}', using fallback: {}",
                        session_id, e
                    );
                    let (fallback_name, _) = router.get_fallback_policy()?;
                    (Some(fallback_name.clone()), fallback_name)
                }
            }
        } else {
            (None, "default".to_string())
        };

        let last_user_msg = blocks
            .iter()
            .rev()
            .find(|b| b.block_type == BlockType::User)
            .map(|b| b.content.as_str())
            .unwrap_or("");

        let entities: Vec<String> = ENTITY_EXTRACTION_REGEX
            .find_iter(last_user_msg)
            .map(|m| m.as_str().to_string())
            .collect();

        let mut extra_ledger = Vec::new();
        let mut graph_nodes_injected: usize = 0;

        #[cfg(feature = "skills")]
        if let Some(synth) = &self.skill_synthesizer {
            if let Ok(Some(macro_text)) = synth.retrieve_relevant_skill(last_user_msg).await {
                extra_ledger.push(MessageBlock::new(
                    "system".into(),
                    macro_text,
                    BlockType::Constraint,
                ));
                debug!("Injected skill macro into ledger");
            }
        }

        #[cfg(feature = "graph")]
        if let Some(graph) = &self.code_graph {
            if !entities.is_empty() {
                if let Ok(subgraph) = graph.get_relevant_subgraph(&entities, 2, true).await {
                    if let Ok((graph_blocks, _)) =
                        graph.format_subgraph_for_compressor(&subgraph, true).await
                    {
                        graph_nodes_injected = graph_blocks.len();
                        extra_ledger.extend(graph_blocks);
                        debug!("Injected {} graph nodes into ledger", graph_nodes_injected);
                    }
                }
            }
        }

        let (mut ledger, narrative) = StateLedgerExtractor::split(blocks);
        ledger.extend(extra_ledger);

        if narrative.is_empty() {
            let orig_tokens: usize = blocks.iter().map(|b| b.token_count).sum();
            return Ok(CompressionResult::new(
                CompressedContext::new(ledger, orig_tokens, orig_tokens, 1.0),
                None,
                policy_variant,
                0,
                false,
            ));
        }

        let mut ledger_symbols = HashSet::new();
        for lb in &ledger {
            let (_, refs) = SymbolLineageTracker::extract_with_roles(&lb.content, "code");
            ledger_symbols.extend(refs);
        }

        let texts: Vec<String> = narrative.iter().map(|b| b.content.clone()).collect();
        let embeddings = self.engine.embedder()?.encode(&texts).await?;
        let projected = self.engine.projector()?.project(&embeddings).await?;
        let x_input = projected.insert_axis(Axis(0));

        let (h_fused_3d, h_final) = if let Some(h) = h_prev {
            self.engine.ssm()?.encode(&x_input, h).await?
        } else {
            self.engine.ssm()?.encode_initial(&x_input).await?
        };

        let h_fused = h_fused_3d.index_axis(Axis(0), 0).to_owned();
        let meta = Self::extract_meta(&narrative);

        let states = ndarray::concatenate(Axis(1), &[h_fused.view(), meta.view()])
            .map_err(|e| IrvinError::inference(format!("Failed to concatenate states: {}", e)))?;

        let mut speculative_used = false;
        let mask = if let Some(pruner) = &self.speculative_pruner {
            speculative_used = true;
            let (best_mask, _) = pruner
                .select_best_mask(&states, &narrative, &ledger, &ledger_symbols)
                .await?;
            best_mask
        } else {
            self.generate_direct_mask(
                &states,
                &narrative,
                &meta,
                &ledger_symbols,
                &active_policy_variant_name,
            )
            .await?
        };

        let mut compressed_blocks = ledger.clone();
        let mut truncation_applied: usize = 0;
        for (i, b) in narrative.iter().enumerate() {
            if mask[i] > 0.5 {
                match self.truncation_limit {
                    Some(limit) if b.token_count > limit => {
                        let truncated_content = truncate_block(&b.content, limit);
                        let mut new_block = b.clone();
                        if new_block.raw_content.is_none() {
                            new_block.raw_content = Some(b.content.clone());
                        }
                        new_block.content = truncated_content;
                        new_block.token_count = CharacterBasedCounter.count(&new_block.content);
                        compressed_blocks.push(new_block);
                        truncation_applied += 1;
                    }
                    _ => {
                        compressed_blocks.push(b.clone());
                    }
                }
            }
        }

        let integrity = self.verifier.verify(blocks, &compressed_blocks).await?;
        let fallback_triggered = integrity < 0.80;

        if let Some(cal) = &self.calibrator {
            cal.record_outcome(integrity, fallback_triggered, None);
        }

        if fallback_triggered {
            if let Some(ref recorder) = self.stats_recorder {
                recorder.record_fallback().await;
            }
        }

        let orig_tokens: usize = blocks.iter().map(|b| b.token_count).sum();
        let comp_tokens: usize = compressed_blocks.iter().map(|b| b.token_count).sum();

        info!(
            "Advanced compression complete: {}/{} blocks, integrity={:.3}, speculative={}, truncated={}, variant='{}'",
            compressed_blocks.len(),
            blocks.len(),
            integrity,
            speculative_used,
            truncation_applied,
            active_policy_variant_name
        );

        let result_tokens_saved = orig_tokens.saturating_sub(comp_tokens);
        if result_tokens_saved > 0 {
            if let Some(ref recorder) = self.stats_recorder {
                recorder.record_tokens_saved(result_tokens_saved as u64).await;
            }
        }

        Ok(CompressionResult::new(
            CompressedContext::new(compressed_blocks, orig_tokens, comp_tokens, integrity),
            Some(h_final),
            policy_variant,
            graph_nodes_injected,
            speculative_used,
        ))
    }

    async fn generate_direct_mask(
        &self,
        states: &Array2<f32>,
        narrative: &[MessageBlock],
        meta: &Array2<f32>,
        ledger_symbols: &HashSet<String>,
        variant_name: &str,
    ) -> Result<Vec<f32>> {
        let policy = match self.engine.policy_for_variant(variant_name) {
            Ok(predictor) => {
                debug!("Using policy variant '{}' for inference", variant_name);
                predictor
            }
            Err(e) => {
                warn!(
                    "Policy variant '{}' not available ({}), falling back to default policy",
                    variant_name, e
                );
                self.engine.policy()?
            }
        };

        let probs = policy.predict(states).await?;
        let tau = self
            .calibrator
            .as_ref()
            .map_or(0.45, |c| c.get_adaptive_tau());

        let mut mask: Vec<f32> = probs.iter().map(|&p| if p > tau { 1.0 } else { 0.0 }).collect();

        for (i, b) in narrative.iter().enumerate() {
            if matches!(
                b.block_type,
                BlockType::System | BlockType::Constraint | BlockType::ToolCall
            ) {
                mask[i] = 1.0;
            }
            if meta[[i, 4]] >= 0.8 {
                mask[i] = 1.0;
            }
        }

        let l = mask.len();
        if l >= 3 {
            for i in (l - 3)..l {
                mask[i] = 1.0;
            }
        } else if l > 0 {
            for i in 0..l {
                mask[i] = 1.0;
            }
        }

        SymbolLineageTracker::apply_lineage_override(&mut mask, narrative, "code", ledger_symbols);

        if let Some(ref tg) = self.type_guided {
            let stats = tg.apply_overrides_parallel(&mut mask, narrative).await;
            if stats.has_overrides() {
                info!(
                    "Type-guided overrides: {} critical, {} errors, {} dead code, {} deferred",
                    stats.critical_preserved,
                    stats.error_preserved,
                    stats.dead_compressed,
                    stats.deferred_to_rl
                );
            }
        }

        if mask.iter().all(|&m| m < 0.5) && !mask.is_empty() {
            if let Some(last) = mask.last_mut() {
                *last = 1.0;
            }
        }

        Ok(mask)
    }

    /// Returns the policy calibrator, if configured.
    #[must_use]
    pub fn calibrator(&self) -> Option<Arc<PolicyCalibrator>> {
        self.calibrator.clone()
    }
}

/// Builder for constructing a CompressionPipeline with optional components.
///
/// Provides a fluent interface for configuring the pipeline with code graph injection,
/// skill synthesis, speculative pruning, policy routing, and telemetry recording.
#[derive(Debug)]
pub struct CompressionPipelineBuilder {
    engine: Arc<OnnxEngine>,
    calibrator: Option<Arc<PolicyCalibrator>>,
    #[cfg(feature = "graph")]
    code_graph: Option<Arc<irvin_graph::CodeGraph>>,
    #[cfg(feature = "skills")]
    skill_synthesizer: Option<Arc<SkillSynthesizer>>,
    #[cfg(feature = "speculative")]
    speculative_pruner: Option<Arc<SpeculativePruner>>,
    policy_router: Option<Arc<dyn PolicyRouter>>,
    stats_recorder: Option<Arc<dyn StatsRecorder>>,
    truncation_limit: Option<usize>,
}

impl CompressionPipelineBuilder {
    /// Creates a new builder with the required ONNX engine.
    #[must_use]
    pub fn new(engine: Arc<OnnxEngine>) -> Self {
        Self {
            engine,
            calibrator: None,
            #[cfg(feature = "graph")]
            code_graph: None,
            #[cfg(feature = "skills")]
            skill_synthesizer: None,
            #[cfg(feature = "speculative")]
            speculative_pruner: None,
            policy_router: None,
            stats_recorder: None,
            truncation_limit: None,
        }
    }

    /// Sets the policy calibrator for adaptive threshold adjustment.
    #[must_use]
    pub fn with_calibrator(mut self, calibrator: Arc<PolicyCalibrator>) -> Self {
        self.calibrator = Some(calibrator);
        self
    }

    /// Sets the code graph for structural context injection.
    #[cfg(feature = "graph")]
    #[must_use]
    pub fn with_code_graph(mut self, code_graph: Arc<irvin_graph::CodeGraph>) -> Self {
        self.code_graph = Some(code_graph);
        self
    }

    /// Sets the skill synthesizer for learned pattern injection.
    #[cfg(feature = "skills")]
    #[must_use]
    pub fn with_skill_synthesizer(mut self, synthesizer: Arc<SkillSynthesizer>) -> Self {
        self.skill_synthesizer = Some(synthesizer);
        self
    }

    /// Sets the speculative pruner for aggressive compression with verification.
    #[cfg(feature = "speculative")]
    #[must_use]
    pub fn with_speculative_pruner(mut self, pruner: Arc<SpeculativePruner>) -> Self {
        self.speculative_pruner = Some(pruner);
        self
    }

    /// Sets the policy router for A/B testing of policy variants.
    #[must_use]
    pub fn with_policy_router(mut self, router: Arc<dyn PolicyRouter>) -> Self {
        self.policy_router = Some(router);
        self
    }

    /// Sets the stats recorder for telemetry and metrics collection.
    #[must_use]
    pub fn with_stats_recorder(mut self, recorder: Arc<dyn StatsRecorder>) -> Self {
        self.stats_recorder = Some(recorder);
        self
    }

    /// Sets the truncation limit in tokens for individual blocks.
    #[must_use]
    pub fn with_truncation_limit(mut self, limit: Option<usize>) -> Self {
        self.truncation_limit = limit;
        self
    }

    /// Builds the compression pipeline with the configured components.
    #[must_use]
    pub fn build(self) -> CompressionPipeline {
        let verifier = IntegrityVerifierWrapper::new(Arc::clone(&self.engine));
        CompressionPipeline {
            engine: self.engine,
            calibrator: self.calibrator,
            verifier,
            #[cfg(feature = "graph")]
            code_graph: self.code_graph,
            #[cfg(feature = "skills")]
            skill_synthesizer: self.skill_synthesizer,
            #[cfg(feature = "speculative")]
            speculative_pruner: self.speculative_pruner,
            policy_router: self.policy_router,
            stats_recorder: self.stats_recorder,
            type_guided: None,
            truncation_limit: self.truncation_limit,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_meta() {
        let blocks = vec![
            MessageBlock::new("system".into(), "sys".into(), BlockType::System),
            MessageBlock::new("user".into(), "user".into(), BlockType::User),
        ];
        let meta = CompressionPipeline::extract_meta(&blocks);
        assert_eq!(meta.dim(), (2, 5));
        assert_eq!(meta[[0, 0]], 1.0);
        assert_eq!(meta[[1, 0]], 0.0);
    }

    #[test]
    fn test_truncate_block_no_truncation_needed() {
        let content = "short content";
        let result = truncate_block(content, 100);
        assert_eq!(result, content);
    }

    #[test]
    fn test_truncate_block_with_truncation() {
        // Generate content long enough that CharacterBasedCounter reports
        // more tokens than max_tokens, forcing the truncation branch.
        // CharacterBasedCounter counts roughly chars/4, so 2000 chars
        // gives us ~500 tokens, safely above max_tokens=200.
        let long_content: String = (0..100)
            .map(|i| format!("Line {} of the long test content that must be truncated by the compressor pipeline.\n", i))
            .collect();

        let result = truncate_block(&long_content, 200);

        assert!(
            result.contains("... [truncated:"),
            "result should contain truncation marker; got: {}",
            &result[..result.len().min(200)]
        );
        assert!(result.len() < long_content.len(), "result should be shorter than input");
    }

    #[test]
    fn test_truncate_block_very_small_budget() {
        // Same long content, but with max_tokens below MARKER_RESERVE_TOKENS (64).
        // This forces the "block omitted" branch instead of head/tail truncation.
        let long_content: String = (0..100)
            .map(|i| format!("Line {} of the long test content for very small budget verification.\n", i))
            .collect();

        let result = truncate_block(&long_content, 32);

        assert!(
            result.contains("... [block omitted:"),
            "result should contain block-omitted marker; got: {}",
            &result[..result.len().min(200)]
        );
    }

    #[test]
    fn test_type_guided_stats_default() {
        let stats = TypeGuidedStats::default();
        assert_eq!(stats.critical_preserved, 0);
        assert_eq!(stats.error_preserved, 0);
        assert_eq!(stats.dead_compressed, 0);
        assert_eq!(stats.deferred_to_rl, 0);
        assert!(!stats.has_overrides());
        assert_eq!(stats.total_overrides(), 0);
    }

    #[test]
    fn test_type_guided_stats_with_overrides() {
        let stats = TypeGuidedStats {
            critical_preserved: 2,
            error_preserved: 1,
            dead_compressed: 3,
            deferred_to_rl: 5,
        };
        assert!(stats.has_overrides());
        assert_eq!(stats.total_overrides(), 6);
    }

    #[test]
    fn test_compression_result_new() {
        let context = CompressedContext::new(vec![], 100, 50, 0.95);
        let result = CompressionResult::new(context.clone(), None, Some("variant_a".into()), 5, true);
        assert_eq!(result.context.tokens_saved, 50);
        assert_eq!(result.policy_variant, Some("variant_a".into()));
        assert_eq!(result.graph_nodes_injected, 5);
        assert!(result.speculative_used);
    }
}
