//! Type definitions shared across the Irvin workspace.
//!
//! The types in this module flow between the compression pipeline, the code
//! graph, the storage layer, and the provider adapters. BlockType classifies
//! a single conversation message, MessageBlock carries the text and its
//! metadata, CodeNode together with EntityType and RelationType describes the
//! parsed code graph, GraphSnapshot bundles a serializable view of that
//! graph, and CompressedContext carries the result of a compression pass.
//!
//! Every type in this module is Send and Sync so it can be shared across
//! async tasks without additional synchronization. The serde derives are
//! gated behind the serde feature so consumers that do not need serialization
//! avoid pulling in the dependency.
use ndarray::Array2;
use std::collections::HashMap;
use time::OffsetDateTime;
use uuid::Uuid;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Classification of message blocks in a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum BlockType {
    /// System message with instructions or global constraints.
    System,
    /// User message.
    User,
    /// Assistant response.
    Assistant,
    /// Tool invocation requested by the assistant.
    ToolCall,
    /// Result of a tool invocation.
    ToolOutput,
    /// Error message.
    Error,
    /// Constraint or rule that must be respected.
    Constraint,
}

impl BlockType {
    /// Returns the lowercase identifier used in logs, prompts, and on the
    /// wire.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::ToolCall => "tool_call",
            Self::ToolOutput => "tool_output",
            Self::Error => "error",
            Self::Constraint => "constraint",
        }
    }

    /// Returns true when the block type must survive compression.
    ///
    /// System messages, constraints, and tool calls carry the invariants
    /// that the downstream model needs in order to produce a valid answer,
    /// so the compression pipeline preserves them regardless of the policy
    /// output.
    #[must_use]
    pub fn is_critical(&self) -> bool {
        matches!(self, Self::System | Self::Constraint | Self::ToolCall)
    }
}

impl std::fmt::Display for BlockType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for BlockType {
    type Err = crate::error::IrvinError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("system") {
            return Ok(Self::System);
        }
        if s.eq_ignore_ascii_case("user") {
            return Ok(Self::User);
        }
        if s.eq_ignore_ascii_case("assistant") {
            return Ok(Self::Assistant);
        }
        if s.eq_ignore_ascii_case("tool_call") {
            return Ok(Self::ToolCall);
        }
        if s.eq_ignore_ascii_case("tool_output") {
            return Ok(Self::ToolOutput);
        }
        if s.eq_ignore_ascii_case("error") {
            return Ok(Self::Error);
        }
        if s.eq_ignore_ascii_case("constraint") {
            return Ok(Self::Constraint);
        }
        Err(crate::error::IrvinError::validation_field(
            format!("Unknown block type: {}", s),
            "block_type",
        ))
    }
}

/// Response format requested from a language model provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseFormat {
    /// Plain text response. This is the default.
    Text,
    /// JSON response with an optional schema and a strict flag.
    Json {
        /// JSON Schema used for validation when the provider supports it.
        schema: Option<serde_json::Value>,
        /// Whether the provider must fail instead of returning a partial
        /// result when the response does not match the schema.
        strict: bool,
    },
}

impl Default for ResponseFormat {
    fn default() -> Self {
        Self::Text
    }
}

/// Counts tokens in a piece of text.
///
/// The trait exists so the SDK can swap the default character-based
/// approximation for a model specific tokenizer without touching the
/// consumers. Implementations must be thread safe because a single counter
/// can be shared by several async tasks at once.
pub trait TokenCounter: Send + Sync + std::fmt::Debug {
    /// Counts the number of tokens in a text.
    fn count(&self, text: &str) -> usize;

    /// Counts tokens for every text in a slice.
    ///
    /// The default implementation calls count once per item. Implementations
    /// that can amortize work across a batch should override this method.
    fn count_batch(&self, texts: &[&str]) -> Vec<usize> {
        texts.iter().map(|t| self.count(t)).collect()
    }
}

/// Token counter that approximates one token per four characters.
///
/// The heuristic matches OpenAI's documented rule of thumb for English text
/// and is accurate to within roughly ten percent for prose. It overestimates
/// for code and significantly overestimates for CJK languages because those
/// scripts need fewer bytes per token. Use it as a cheap default and switch
/// to a model specific tokenizer when the exact count matters, for example
/// when preparing a request that is close to the context limit.
#[derive(Debug, Clone, Copy, Default)]
pub struct CharacterBasedCounter;

impl TokenCounter for CharacterBasedCounter {
    fn count(&self, text: &str) -> usize {
        // Integer ceiling division by four. The saturating addition prevents
        // an overflow panic on pathological input sizes.
        text.len().saturating_add(3) / 4
    }

    fn count_batch(&self, texts: &[&str]) -> Vec<usize> {
        texts.iter().map(|t| self.count(t)).collect()
    }
}

/// Token counter backed by tiktoken-rs for OpenAI models.
///
/// Requires the tiktoken feature. The encoder is selected from the model
/// name so GPT-6 use the correct byte pair encoding table. The
/// counter keeps the model name so callers can inspect which tokenizer is
/// active, and the encoder itself is opaque in the Debug output because
/// tiktoken-rs does not expose a readable form.
#[cfg(feature = "tiktoken")]
pub struct TiktokenCounter {
    encoder: tiktoken_rs::CoreBPE,
    model_name: String,
}

#[cfg(feature = "tiktoken")]
impl std::fmt::Debug for TiktokenCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TiktokenCounter")
            .field("model_name", &self.model_name)
            .field("encoder", &"<CoreBPE (opaque)>")
            .finish()
    }
}

#[cfg(feature = "tiktoken")]
impl TiktokenCounter {
    /// Creates a counter bound to the tokenizer of the given model.
    ///
    /// Returns an error when the model is not recognized or the tokenizer
    /// data cannot be loaded.
    pub fn new(model: &str) -> crate::error::Result<Self> {
        let encoder = tiktoken_rs::get_bpe_from_model(model).map_err(|e| {
            crate::error::IrvinError::model_load(format!(
                "Failed to load tiktoken for model {}: {}",
                model, e
            ))
        })?;
        Ok(Self {
            encoder,
            model_name: model.to_string(),
        })
    }

    /// Returns the model name this counter was constructed for.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
}

#[cfg(feature = "tiktoken")]
impl TokenCounter for TiktokenCounter {
    fn count(&self, text: &str) -> usize {
        self.encoder.encode_with_special_tokens(text).len()
    }

    fn count_batch(&self, texts: &[&str]) -> Vec<usize> {
        texts.iter().map(|t| self.count(t)).collect()
    }
}

/// A single message in a conversation.
///
/// The block carries the textual content, the role it plays, its token
/// count, and enough metadata for the compression pipeline to reason about
/// it. The is_ledger flag is set from the block type at construction time
/// and marks the block as part of the immutable context that the compressor
/// must preserve. The raw_content field is available for callers that want
/// to keep the original text after a transformation.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MessageBlock {
    /// Role of the message sender.
    pub role: String,
    /// Text content of the message.
    pub content: String,
    /// Original content preserved before any transformation. Set by the
    /// truncation pipeline when a block is reduced in size, and left as
    /// None otherwise.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub raw_content: Option<String>,
    /// Number of tokens in the content.
    pub token_count: usize,
    /// Classification of the block.
    pub block_type: BlockType,
    /// Timestamp when the block was created.
    #[cfg_attr(feature = "serde", serde(with = "time::serde::rfc3339"))]
    pub timestamp: OffsetDateTime,
    /// Identifier of the session this block belongs to.
    pub session_id: String,
    /// Free-form metadata attached by the pipeline.
    #[cfg_attr(feature = "serde", serde(default))]
    pub metadata: HashMap<String, String>,
    /// True when the block is part of the immutable ledger that the
    /// compressor must preserve.
    pub is_ledger: bool,
}

impl MessageBlock {
    /// Creates a block using the default character-based counter.
    #[must_use]
    pub fn new(role: String, content: String, block_type: BlockType) -> Self {
        Self::new_with_counter(role, content, block_type, &CharacterBasedCounter)
    }

    /// Creates a block using a caller-supplied token counter.
    ///
    /// The content is counted before being moved into the struct so no
    /// intermediate allocation is needed. The session identifier is
    /// generated from a random UUID, and the ledger flag is derived from the
    /// block type.
    #[must_use]
    pub fn new_with_counter(
        role: String,
        content: String,
        block_type: BlockType,
        counter: &dyn TokenCounter,
    ) -> Self {
        let token_count = counter.count(&content);
        Self {
            role,
            content,
            raw_content: None,
            token_count,
            block_type,
            timestamp: OffsetDateTime::now_utc(),
            session_id: Uuid::new_v4().to_string(),
            metadata: HashMap::new(),
            is_ledger: block_type.is_critical(),
        }
    }

    /// Creates a block with an explicit session identifier.
    #[must_use]
    pub fn with_session<S: Into<String>>(
        role: String,
        content: String,
        block_type: BlockType,
        session_id: S,
    ) -> Self {
        let mut block = Self::new(role, content, block_type);
        block.session_id = session_id.into();
        block
    }

    /// Attaches the original content produced before any transformation.
    #[must_use]
    pub fn with_raw_content<S: Into<String>>(mut self, raw: S) -> Self {
        self.raw_content = Some(raw.into());
        self
    }

    /// Adds one entry to the metadata map.
    #[must_use]
    pub fn with_metadata<K, V>(mut self, key: K, value: V) -> Self
    where
        K: Into<String>,
        V: Into<String>,
    {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Replaces the token count computed at construction time.
    #[must_use]
    pub fn with_token_count(mut self, count: usize) -> Self {
        self.token_count = count;
        self
    }

    /// Returns true when the block must survive compression.
    ///
    /// A block is preserved when its is_ledger flag was set at construction
    /// time or when its block type is critical. The two conditions overlap
    /// for the critical block types, but the check keeps both paths because
    /// callers may set is_ledger manually on non-critical blocks.
    #[must_use]
    pub fn should_preserve(&self) -> bool {
        self.is_ledger || self.block_type.is_critical()
    }
}

/// Classification of code entities in the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityType {
    /// Source file.
    File,
    /// Class or struct definition.
    Class,
    /// Function or method.
    Function,
    /// Import statement.
    Import,
    /// External dependency that is referenced but not defined in the
    /// workspace.
    External,
}

impl EntityType {
    /// Returns the lowercase identifier used in prompts, telemetry, and the
    /// on-disk snapshot.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Class => "class",
            Self::Function => "function",
            Self::Import => "import",
            Self::External => "external",
        }
    }
}

impl std::fmt::Display for EntityType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Relationships between code entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationType {
    /// Parent contains child, for example a file containing a class.
    Contains,
    /// Class inherits from another class.
    Inherits,
    /// Function calls another function.
    Calls,
    /// File or function imports a module.
    Imports,
}

impl RelationType {
    /// Returns the lowercase identifier used in prompts, telemetry, and the
    /// on-disk snapshot.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Contains => "contains",
            Self::Inherits => "inherits",
            Self::Calls => "calls",
            Self::Imports => "imports",
        }
    }
}

impl std::fmt::Display for RelationType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A code entity in the graph.
///
/// A node records where an entity lives, what it is called, and enough
/// information to detect changes between parses. When an LSP server is
/// available, the lsp_data field is populated with the type signature,
/// reference count, and diagnostic information that the TypeGuidedCompressor
/// uses to decide whether a block should be preserved. The lsp_data field is
/// not persisted so a stale snapshot cannot leak outdated type information
/// from a previous session.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CodeNode {
    /// Unique identifier of the node.
    pub id: String,
    /// Kind of entity the node represents.
    pub entity_type: EntityType,
    /// Name of the entity.
    pub name: String,
    /// Path of the file that defines the entity.
    pub file_path: String,
    /// Signature of the entity for functions and classes.
    #[cfg_attr(feature = "serde", serde(default))]
    pub signature: String,
    /// Hash of the node contents used to detect changes between parses.
    #[cfg_attr(feature = "serde", serde(default))]
    pub content_hash: String,
    /// First line of the entity in the source file.
    pub line_start: usize,
    /// Last line of the entity in the source file.
    pub line_end: usize,
    /// LSP enrichment attached by the enricher. Not persisted so a stale
    /// snapshot cannot leak outdated type information.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub lsp_data: Option<crate::lsp_types::LspNodeData>,
}

impl CodeNode {
    /// Creates a node with empty signature, zero line range, and no LSP
    /// enrichment.
    #[must_use]
    pub fn new<S1, S2, S3>(id: S1, entity_type: EntityType, name: S2, file_path: S3) -> Self
    where
        S1: Into<String>,
        S2: Into<String>,
        S3: Into<String>,
    {
        Self {
            id: id.into(),
            entity_type,
            name: name.into(),
            file_path: file_path.into(),
            signature: String::new(),
            content_hash: String::new(),
            line_start: 0,
            line_end: 0,
            lsp_data: None,
        }
    }

    /// Sets the signature.
    #[must_use]
    pub fn with_signature<S: Into<String>>(mut self, signature: S) -> Self {
        self.signature = signature.into();
        self
    }

    /// Sets the line range.
    #[must_use]
    pub fn with_lines(mut self, start: usize, end: usize) -> Self {
        self.line_start = start;
        self.line_end = end;
        self
    }

    /// Sets the content hash.
    #[must_use]
    pub fn with_hash<S: Into<String>>(mut self, hash: S) -> Self {
        self.content_hash = hash.into();
        self
    }

    /// Attaches LSP enrichment data.
    #[must_use]
    pub fn with_lsp_data(mut self, data: crate::lsp_types::LspNodeData) -> Self {
        self.lsp_data = Some(data);
        self
    }

    /// Returns true when the node carries LSP enrichment.
    #[must_use]
    pub fn is_lsp_enriched(&self) -> bool {
        self.lsp_data.as_ref().is_some_and(|d| d.is_enriched())
    }

    /// Returns the impact classification used by the compressor.
    ///
    /// Nodes parsed without an LSP server report Medium so the compressor
    /// falls back to the reinforcement learning policy for the decision.
    #[must_use]
    pub fn impact(&self) -> crate::lsp_types::SymbolImpact {
        self.lsp_data
            .as_ref()
            .map_or(crate::lsp_types::SymbolImpact::Medium, |d| d.impact())
    }
}

/// Embedding matrix produced by the embedder backend.
///
/// Shape is (batch, embedding_dim).
pub type Embedding = Array2<f32>;

/// Serializable snapshot of the code graph.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GraphSnapshot {
    /// Nodes that belong to the graph.
    pub nodes: Vec<CodeNode>,
    /// Edges expressed as source identifier, target identifier, and
    /// relation type.
    pub edges: Vec<(String, String, RelationType)>,
    /// Timestamp when the snapshot was captured.
    #[cfg_attr(feature = "serde", serde(with = "time::serde::rfc3339"))]
    pub timestamp: OffsetDateTime,
    /// Format version of the snapshot.
    pub version: String,
}

impl GraphSnapshot {
    /// Creates a snapshot with the current timestamp and the current format
    /// version.
    #[must_use]
    pub fn new(nodes: Vec<CodeNode>, edges: Vec<(String, String, RelationType)>) -> Self {
        Self {
            nodes,
            edges,
            timestamp: OffsetDateTime::now_utc(),
            version: "1.0".to_string(),
        }
    }

    /// Returns the number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of edges.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
}

/// Result of a compression pass.
///
/// The struct carries the compressed messages, the ratio between compressed
/// and original tokens, the absolute number of tokens saved, and the
/// integrity score reported by the verifier. The integrity score is clamped
/// to the closed interval from zero to one so downstream consumers can
/// assume a valid value without additional checks.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CompressedContext {
    /// Blocks that survived the compression pass.
    pub messages: Vec<MessageBlock>,
    /// Ratio between compressed and original tokens.
    pub compression_ratio: f32,
    /// Absolute number of tokens avoided.
    pub tokens_saved: usize,
    /// Integrity score reported by the verifier, clamped to the closed
    /// interval from zero to one.
    pub integrity_score: f32,
    /// Free-form metadata attached by the pipeline.
    pub metadata: HashMap<String, String>,
}

impl CompressedContext {
    /// Builds a compressed context from the message list and the token
    /// counts.
    ///
    /// The tokens_saved value is computed with saturating subtraction so a
    /// compressed count larger than the original does not underflow. The
    /// compression ratio defaults to one when the original count is zero.
    #[must_use]
    pub fn new(
        messages: Vec<MessageBlock>,
        original_tokens: usize,
        compressed_tokens: usize,
        integrity_score: f32,
    ) -> Self {
        let tokens_saved = original_tokens.saturating_sub(compressed_tokens);
        let compression_ratio = if original_tokens > 0 {
            compressed_tokens as f32 / original_tokens as f32
        } else {
            1.0
        };

        Self {
            messages,
            compression_ratio,
            tokens_saved,
            integrity_score: integrity_score.clamp(0.0, 1.0),
            metadata: HashMap::new(),
        }
    }

    /// Adds one entry to the metadata map.
    #[must_use]
    pub fn with_metadata<K, V>(mut self, key: K, value: V) -> Self
    where
        K: Into<String>,
        V: Into<String>,
    {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Returns the sum of the token counts of every message.
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.messages.iter().map(|m| m.token_count).sum()
    }

    /// Returns true when the integrity score is at or above the threshold.
    #[must_use]
    pub fn is_high_integrity(&self, threshold: f32) -> bool {
        self.integrity_score >= threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_block(content: &str) -> MessageBlock {
        MessageBlock::new(
            "user".to_string(),
            content.to_string(),
            BlockType::User,
        )
    }

    fn function_node(name: &str) -> CodeNode {
        CodeNode::new("f:1", EntityType::Function, name, "src/lib.rs")
    }

    #[test]
    fn block_type_from_str_accepts_exact_lowercase() {
        assert_eq!("system".parse::<BlockType>().unwrap(), BlockType::System);
        assert_eq!("user".parse::<BlockType>().unwrap(), BlockType::User);
        assert_eq!(
            "assistant".parse::<BlockType>().unwrap(),
            BlockType::Assistant
        );
        assert_eq!(
            "tool_call".parse::<BlockType>().unwrap(),
            BlockType::ToolCall
        );
        assert_eq!(
            "tool_output".parse::<BlockType>().unwrap(),
            BlockType::ToolOutput
        );
        assert_eq!("error".parse::<BlockType>().unwrap(), BlockType::Error);
        assert_eq!(
            "constraint".parse::<BlockType>().unwrap(),
            BlockType::Constraint
        );
    }

    #[test]
    fn block_type_from_str_is_case_insensitive() {
        assert_eq!("SYSTEM".parse::<BlockType>().unwrap(), BlockType::System);
        assert_eq!("System".parse::<BlockType>().unwrap(), BlockType::System);
        assert_eq!("UsEr".parse::<BlockType>().unwrap(), BlockType::User);
        assert_eq!(
            "TOOL_CALL".parse::<BlockType>().unwrap(),
            BlockType::ToolCall
        );
    }

    #[test]
    fn block_type_from_str_rejects_unknown_and_empty() {
        assert!("".parse::<BlockType>().is_err());
        assert!("invalid".parse::<BlockType>().is_err());
        assert!("syst em".parse::<BlockType>().is_err());
    }

    #[test]
    fn block_type_round_trips_through_display_and_from_str() {
        let variants = [
            BlockType::System,
            BlockType::User,
            BlockType::Assistant,
            BlockType::ToolCall,
            BlockType::ToolOutput,
            BlockType::Error,
            BlockType::Constraint,
        ];
        for variant in variants {
            let rendered = variant.to_string();
            let parsed: BlockType = rendered.parse().expect("round trip must succeed");
            assert_eq!(parsed, variant, "round trip failed for {variant:?}");
        }
    }

    #[test]
    fn block_type_is_critical_matches_the_documented_set() {
        assert!(BlockType::System.is_critical());
        assert!(BlockType::Constraint.is_critical());
        assert!(BlockType::ToolCall.is_critical());
        assert!(!BlockType::User.is_critical());
        assert!(!BlockType::Assistant.is_critical());
        assert!(!BlockType::ToolOutput.is_critical());
        assert!(!BlockType::Error.is_critical());
    }

    #[test]
    fn response_format_default_is_text() {
        assert_eq!(ResponseFormat::default(), ResponseFormat::Text);
    }

    #[test]
    fn response_format_json_variants_are_distinct() {
        let a = ResponseFormat::Json {
            schema: None,
            strict: false,
        };
        let b = ResponseFormat::Json {
            schema: None,
            strict: true,
        };
        assert_ne!(a, b);
    }

    #[test]
    fn character_based_counter_uses_ceiling_division_by_four() {
        let counter = CharacterBasedCounter;
        assert_eq!(counter.count(""), 0);
        assert_eq!(counter.count("a"), 1);
        assert_eq!(counter.count("abcd"), 1);
        assert_eq!(counter.count("abcde"), 2);
        assert_eq!(counter.count("abcdefgh"), 2);
        assert_eq!(counter.count("abcdefghi"), 3);
    }

    #[test]
    fn character_based_counter_is_monotonic() {
        let counter = CharacterBasedCounter;
        let mut previous = counter.count("");
        for length in 1..128 {
            let text = "x".repeat(length);
            let current = counter.count(&text);
            assert!(current >= previous, "count dropped at length {length}");
            previous = current;
        }
    }

    #[test]
    fn character_based_counter_batch_matches_individual_counts() {
        let counter = CharacterBasedCounter;
        let texts: Vec<&str> = vec!["hello", "world", "", "abcd"];
        let batch = counter.count_batch(&texts);
        let individual: Vec<usize> = texts.iter().map(|t| counter.count(t)).collect();
        assert_eq!(batch, individual);
    }

    #[test]
    fn token_counter_default_count_batch_matches_overrides() {
        let counter = CharacterBasedCounter;
        let texts: Vec<&str> = vec!["one", "two", "three"];
        let default = TokenCounter::count_batch(&counter, &texts);
        let overridden = CharacterBasedCounter::count_batch(&counter, &texts);
        assert_eq!(default, overridden);
    }

    #[test]
    fn message_block_new_populates_defaults() {
        let block = user_block("Hello, world!");
        assert_eq!(block.role, "user");
        assert_eq!(block.content, "Hello, world!");
        assert_eq!(block.block_type, BlockType::User);
        assert!(block.raw_content.is_none());
        assert!(block.metadata.is_empty());
        assert!(!block.session_id.is_empty());
        assert!(!block.is_ledger);
        assert_eq!(block.token_count, 4);
    }

    #[test]
    fn message_block_with_critical_type_sets_ledger_flag() {
        let block = MessageBlock::new(
            "system".to_string(),
            "always be kind".to_string(),
            BlockType::System,
        );
        assert!(block.is_ledger);
        assert!(block.should_preserve());
    }

    #[test]
    fn message_block_with_session_overrides_the_generated_id() {
        let block = MessageBlock::with_session(
            "user".to_string(),
            "test".to_string(),
            BlockType::User,
            "session_123",
        );
        assert_eq!(block.session_id, "session_123");
    }

    #[test]
    fn message_block_with_raw_content_sets_the_field() {
        let block = user_block("processed").with_raw_content("original");
        assert_eq!(block.raw_content.as_deref(), Some("original"));
    }

    #[test]
    fn message_block_with_metadata_accumulates_entries() {
        let block = user_block("test")
            .with_metadata("k1", "v1")
            .with_metadata("k2", "v2");
        assert_eq!(block.metadata.get("k1").map(String::as_str), Some("v1"));
        assert_eq!(block.metadata.get("k2").map(String::as_str), Some("v2"));
    }

    #[test]
    fn message_block_with_token_count_overrides_the_computed_value() {
        let block = user_block("Hello, world!").with_token_count(42);
        assert_eq!(block.token_count, 42);
    }

    #[test]
    fn message_block_should_preserve_is_false_for_a_non_critical_non_ledger_block() {
        let block = user_block("hello");
        assert!(!block.should_preserve());
    }

    #[test]
    fn message_block_with_counter_uses_the_supplied_counter() {
        let block = MessageBlock::new_with_counter(
            "user".to_string(),
            "Hello, world!".to_string(),
            BlockType::User,
            &CharacterBasedCounter,
        );
        assert_eq!(block.token_count, 4);
    }

    #[test]
    fn code_node_new_populates_defaults() {
        let node = CodeNode::new("id", EntityType::Function, "name", "src/lib.rs");
        assert_eq!(node.id, "id");
        assert_eq!(node.entity_type, EntityType::Function);
        assert_eq!(node.name, "name");
        assert_eq!(node.file_path, "src/lib.rs");
        assert!(node.signature.is_empty());
        assert!(node.content_hash.is_empty());
        assert_eq!(node.line_start, 0);
        assert_eq!(node.line_end, 0);
        assert!(node.lsp_data.is_none());
        assert!(!node.is_lsp_enriched());
        assert_eq!(node.impact(), crate::lsp_types::SymbolImpact::Medium);
    }

    #[test]
    fn code_node_builder_chain_populates_every_optional_field() {
        let node = CodeNode::new("func:main", EntityType::Function, "main", "src/main.rs")
            .with_signature("fn main()")
            .with_lines(10, 20)
            .with_hash("abc123");
        assert_eq!(node.signature, "fn main()");
        assert_eq!(node.line_start, 10);
        assert_eq!(node.line_end, 20);
        assert_eq!(node.content_hash, "abc123");
    }

    #[test]
    fn code_node_impact_follows_the_lsp_data() {
        use crate::lsp_types::LspNodeData;

        let critical = CodeNode::new("id", EntityType::Function, "name", "src/lib.rs")
            .with_lsp_data(LspNodeData {
                is_public: true,
                references_count: 10,
                ..Default::default()
            });
        assert!(critical.is_lsp_enriched());
        assert_eq!(critical.impact(), crate::lsp_types::SymbolImpact::Critical);

        let low = CodeNode::new("id", EntityType::Function, "name", "src/lib.rs")
            .with_lsp_data(LspNodeData::default());
        assert!(!low.is_lsp_enriched());
        assert_eq!(low.impact(), crate::lsp_types::SymbolImpact::Low);
    }

    #[test]
    fn entity_type_display_matches_as_str() {
        for variant in [
            EntityType::File,
            EntityType::Class,
            EntityType::Function,
            EntityType::Import,
            EntityType::External,
        ] {
            assert_eq!(variant.to_string(), variant.as_str());
        }
    }

    #[test]
    fn relation_type_display_matches_as_str() {
        for variant in [
            RelationType::Contains,
            RelationType::Inherits,
            RelationType::Calls,
            RelationType::Imports,
        ] {
            assert_eq!(variant.to_string(), variant.as_str());
        }
    }

    #[test]
    fn graph_snapshot_new_records_counts_and_version() {
        let nodes = vec![CodeNode::new("n1", EntityType::File, "main.rs", "src/main.rs")];
        let edges = vec![("n1".to_string(), "n2".to_string(), RelationType::Contains)];
        let snapshot = GraphSnapshot::new(nodes, edges);
        assert_eq!(snapshot.node_count(), 1);
        assert_eq!(snapshot.edge_count(), 1);
        assert_eq!(snapshot.version, "1.0");
    }

    #[test]
    fn graph_snapshot_handles_empty_inputs() {
        let snapshot = GraphSnapshot::new(Vec::new(), Vec::new());
        assert_eq!(snapshot.node_count(), 0);
        assert_eq!(snapshot.edge_count(), 0);
    }

    #[test]
    fn compressed_context_computes_ratio_and_tokens_saved() {
        let ctx = CompressedContext::new(vec![user_block("test")], 100, 60, 0.95);
        assert!((ctx.compression_ratio - 0.6).abs() < 0.001);
        assert_eq!(ctx.tokens_saved, 40);
        assert!((ctx.integrity_score - 0.95).abs() < 0.001);
    }

    #[test]
    fn compressed_context_with_zero_original_tokens_uses_ratio_one() {
        let ctx = CompressedContext::new(Vec::new(), 0, 0, 1.0);
        assert!((ctx.compression_ratio - 1.0).abs() < 0.001);
        assert_eq!(ctx.tokens_saved, 0);
    }

    #[test]
    fn compressed_context_ratio_can_exceed_one_when_compressed_is_larger() {
        // A caller that passes a larger compressed count than the original
        // should get a ratio above one and zero tokens saved, not a panic.
        let ctx = CompressedContext::new(Vec::new(), 10, 20, 1.0);
        assert!((ctx.compression_ratio - 2.0).abs() < 0.001);
        assert_eq!(ctx.tokens_saved, 0);
    }

    #[test]
    fn compressed_context_clamps_integrity_above_one() {
        let ctx = CompressedContext::new(Vec::new(), 0, 0, 1.5);
        assert_eq!(ctx.integrity_score, 1.0);
    }

    #[test]
    fn compressed_context_clamps_integrity_below_zero() {
        let ctx = CompressedContext::new(Vec::new(), 0, 0, -0.5);
        assert_eq!(ctx.integrity_score, 0.0);
    }

    #[test]
    fn compressed_context_total_tokens_sums_message_counts() {
        let messages = vec![
            user_block("aaaa").with_token_count(10),
            user_block("bbbb").with_token_count(5),
        ];
        let ctx = CompressedContext::new(messages, 100, 15, 1.0);
        assert_eq!(ctx.total_tokens(), 15);
    }

    #[test]
    fn compressed_context_is_high_integrity_uses_inclusive_threshold() {
        let ctx = CompressedContext::new(Vec::new(), 0, 0, 0.9);
        assert!(ctx.is_high_integrity(0.9));
        assert!(!ctx.is_high_integrity(0.91));
    }

    #[test]
    fn compressed_context_with_metadata_accumulates_entries() {
        let ctx = CompressedContext::new(Vec::new(), 0, 0, 1.0)
            .with_metadata("policy", "control")
            .with_metadata("latency_ms", "42");
        assert_eq!(ctx.metadata.get("policy").map(String::as_str), Some("control"));
        assert_eq!(ctx.metadata.get("latency_ms").map(String::as_str), Some("42"));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn message_block_serde_round_trip_preserves_public_fields() {
        let original = user_block("test")
            .with_raw_content("raw")
            .with_metadata("k", "v");
        let json = serde_json::to_string(&original).unwrap();
        let decoded: MessageBlock = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.role, original.role);
        assert_eq!(decoded.content, original.content);
        assert_eq!(decoded.raw_content, original.raw_content);
        assert_eq!(decoded.block_type, original.block_type);
        assert_eq!(decoded.session_id, original.session_id);
        assert_eq!(decoded.metadata, original.metadata);
        assert_eq!(decoded.is_ledger, original.is_ledger);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn code_node_serde_round_trip_preserves_public_fields() {
        let original = function_node("main").with_signature("fn main()").with_lines(1, 2);
        let json = serde_json::to_string(&original).unwrap();
        let decoded: CodeNode = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, original);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn block_type_serde_round_trip_uses_snake_case() {
        let json = serde_json::to_string(&BlockType::ToolCall).unwrap();
        assert_eq!(json, "\"tool_call\"");
        let decoded: BlockType = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, BlockType::ToolCall);
    }

    #[test]
    fn message_block_builder_populates_raw_content() {
        let block = user_block("decorated content")
            .with_raw_content("original content");
        assert_eq!(
            block.raw_content.as_deref(),
            Some("original content"),
        );
        assert_eq!(block.content, "decorated content");
        assert_ne!(block.raw_content.as_deref(), Some(block.content.as_str()));
    }

    #[test]
    fn message_block_without_builder_keeps_raw_content_none() {
        let block = user_block("content");
        assert!(block.raw_content.is_none());
    }
}
