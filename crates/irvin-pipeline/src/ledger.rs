//! State Ledger Extractor for message block classification.
//!
//! This module provides a mechanism to separate message blocks into two distinct categories:
//! immutable ledger blocks and compressible narrative blocks. The ledger contains system-critical
//! content that must never be compressed or removed, including system instructions, constraints,
//! tool definitions, and tool calls. The narrative contains the conversational flow that can be
//! safely compressed by the RL policy.
//!
//! The separation happens at the beginning of the compression pipeline, ensuring that structurally
//! important blocks are preserved before any compression decisions are made. This two-phase approach
//! guarantees that critical context is never accidentally discarded during aggressive compression.

use irvin_core::{BlockType, MessageBlock};
use tracing::debug;

/// Extractor for separating ledger and narrative blocks in a conversation.
///
/// The ledger contains blocks that must never be compressed, including system messages that define
/// the assistant's behavior, constraints and rules that govern the conversation, and tool definitions
/// that enable function calling. These blocks form the immutable foundation of the context.
///
/// The narrative contains the rest of the conversation flow, including user messages and assistant
/// responses, which can be compressed based on relevance and importance scores.
#[derive(Debug, Clone, Copy, Default)]
pub struct StateLedgerExtractor;

impl StateLedgerExtractor {
    /// Split blocks into ledger and narrative categories.
    ///
    /// This method examines each block and classifies it based on two criteria: the explicit
    /// `is_ledger` flag set on the block, and the block's type. A block is considered part of
    /// the ledger if either flag is true or if it has a critical block type (System, Constraint,
    /// or ToolCall). All other blocks are classified as narrative and can be compressed.
    #[must_use]
    pub fn split(blocks: &[MessageBlock]) -> (Vec<MessageBlock>, Vec<MessageBlock>) {
        let mut ledger = Vec::new();
        let mut narrative = Vec::new();

        for b in blocks {
            let is_ledger = b.is_ledger
                || matches!(
                    b.block_type,
                    BlockType::System | BlockType::Constraint | BlockType::ToolCall
                );

            if is_ledger {
                ledger.push(b.clone());
            } else {
                narrative.push(b.clone());
            }
        }

        debug!(
            "Split blocks: {} ledger, {} narrative",
            ledger.len(),
            narrative.len()
        );

        (ledger, narrative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_empty_input_returns_empty_vectors() {
        let (ledger, narrative) = StateLedgerExtractor::split(&[]);
        assert!(ledger.is_empty());
        assert!(narrative.is_empty());
    }

    #[test]
    fn split_mixed_blocks_classifies_correctly() {
        let blocks = vec![
            MessageBlock::new("system".into(), "You are helpful.".into(), BlockType::System),
            MessageBlock::new("user".into(), "Hello".into(), BlockType::User),
            MessageBlock::new("assistant".into(), "Hi there!".into(), BlockType::Assistant),
            MessageBlock::new("system".into(), "Be concise.".into(), BlockType::Constraint),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 2);
        assert_eq!(narrative.len(), 2);
        assert_eq!(ledger[0].block_type, BlockType::System);
        assert_eq!(ledger[1].block_type, BlockType::Constraint);
        assert_eq!(narrative[0].block_type, BlockType::User);
        assert_eq!(narrative[1].block_type, BlockType::Assistant);
    }

    #[test]
    fn split_tool_call_goes_to_ledger() {
        let blocks = vec![MessageBlock::new(
            "assistant".into(),
            "Calling function".into(),
            BlockType::ToolCall,
        )];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);
        assert_eq!(ledger.len(), 1);
        assert!(narrative.is_empty());
        assert_eq!(ledger[0].block_type, BlockType::ToolCall);
    }

    #[test]
    fn split_tool_output_goes_to_narrative() {
        let blocks = vec![MessageBlock::new(
            "tool".into(),
            "Result: 42".into(),
            BlockType::ToolOutput,
        )];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);
        assert!(ledger.is_empty());
        assert_eq!(narrative.len(), 1);
        assert_eq!(narrative[0].block_type, BlockType::ToolOutput);
    }

    #[test]
    fn split_error_blocks_go_to_narrative() {
        let blocks = vec![MessageBlock::new(
            "system".into(),
            "Error occurred".into(),
            BlockType::Error,
        )];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);
        assert!(ledger.is_empty());
        assert_eq!(narrative.len(), 1);
        assert_eq!(narrative[0].block_type, BlockType::Error);
    }

    #[test]
    fn split_respects_is_ledger_flag_over_block_type() {
        let mut user_block = MessageBlock::new("user".into(), "Important context".into(), BlockType::User);
        user_block.is_ledger = true;

        let blocks = vec![user_block];
        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 1);
        assert!(narrative.is_empty());
        assert!(ledger[0].is_ledger);
    }

    #[test]
    fn split_preserves_block_order_within_categories() {
        let blocks = vec![
            MessageBlock::new("system".into(), "First system".into(), BlockType::System),
            MessageBlock::new("user".into(), "First user".into(), BlockType::User),
            MessageBlock::new("system".into(), "Second system".into(), BlockType::Constraint),
            MessageBlock::new("assistant".into(), "First assistant".into(), BlockType::Assistant),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger[0].content, "First system");
        assert_eq!(ledger[1].content, "Second system");
        assert_eq!(narrative[0].content, "First user");
        assert_eq!(narrative[1].content, "First assistant");
    }

    #[test]
    fn split_handles_large_batch() {
        let mut blocks = Vec::new();
        for i in 0..100 {
            let block_type = if i % 5 == 0 {
                BlockType::System
            } else {
                BlockType::User
            };
            blocks.push(MessageBlock::new(
                "test".into(),
                format!("Block {}", i),
                block_type,
            ));
        }

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 20); // Every 5th block is System
        assert_eq!(narrative.len(), 80);
    }

    #[test]
    fn split_preserves_metadata() {
        let mut block = MessageBlock::new("user".into(), "Test".into(), BlockType::User);
        block.session_id = "session-123".to_string();
        block.metadata.insert("key".to_string(), "value".to_string());

        let blocks = vec![block];
        let (_, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(narrative[0].session_id, "session-123");
        assert_eq!(narrative[0].metadata.get("key"), Some(&"value".to_string()));
    }

    #[test]
    fn split_all_system_blocks_go_to_ledger() {
        let blocks = vec![
            MessageBlock::new("system".into(), "System 1".into(), BlockType::System),
            MessageBlock::new("system".into(), "System 2".into(), BlockType::System),
            MessageBlock::new("system".into(), "System 3".into(), BlockType::System),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 3);
        assert!(narrative.is_empty());
    }

    #[test]
    fn split_all_user_blocks_go_to_narrative() {
        let blocks = vec![
            MessageBlock::new("user".into(), "User 1".into(), BlockType::User),
            MessageBlock::new("user".into(), "User 2".into(), BlockType::User),
            MessageBlock::new("user".into(), "User 3".into(), BlockType::User),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert!(ledger.is_empty());
        assert_eq!(narrative.len(), 3);
    }

    #[test]
    fn split_constraint_blocks_go_to_ledger() {
        let blocks = vec![
            MessageBlock::new("system".into(), "Rule 1".into(), BlockType::Constraint),
            MessageBlock::new("system".into(), "Rule 2".into(), BlockType::Constraint),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 2);
        assert!(narrative.is_empty());
        assert_eq!(ledger[0].block_type, BlockType::Constraint);
        assert_eq!(ledger[1].block_type, BlockType::Constraint);
    }

    #[test]
    fn split_alternating_pattern() {
        let blocks = vec![
            MessageBlock::new("system".into(), "S1".into(), BlockType::System),
            MessageBlock::new("user".into(), "U1".into(), BlockType::User),
            MessageBlock::new("system".into(), "S2".into(), BlockType::Constraint),
            MessageBlock::new("assistant".into(), "A1".into(), BlockType::Assistant),
            MessageBlock::new("system".into(), "S3".into(), BlockType::ToolCall),
            MessageBlock::new("tool".into(), "T1".into(), BlockType::ToolOutput),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 3);
        assert_eq!(narrative.len(), 3);

        // Verify ledger contains only System, Constraint, ToolCall
        assert!(ledger.iter().all(|b| matches!(
            b.block_type,
            BlockType::System | BlockType::Constraint | BlockType::ToolCall
        )));

        // Verify narrative contains only User, Assistant, ToolOutput
        assert!(narrative.iter().all(|b| matches!(
            b.block_type,
            BlockType::User | BlockType::Assistant | BlockType::ToolOutput
        )));
    }

    #[test]
    fn split_preserves_token_counts() {
        let mut block = MessageBlock::new("user".into(), "Test content".into(), BlockType::User);
        block.token_count = 42;

        let blocks = vec![block];
        let (_, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(narrative[0].token_count, 42);
    }

    #[test]
    fn split_handles_blocks_with_raw_content() {
        let mut block = MessageBlock::new("user".into(), "Test".into(), BlockType::User);
        block.raw_content = Some("Original raw content".to_string());

        let blocks = vec![block];
        let (_, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(narrative[0].raw_content, Some("Original raw content".to_string()));
    }

    #[test]
    fn split_multiple_tool_calls_all_go_to_ledger() {
        let blocks = vec![
            MessageBlock::new("assistant".into(), "Call 1".into(), BlockType::ToolCall),
            MessageBlock::new("assistant".into(), "Call 2".into(), BlockType::ToolCall),
            MessageBlock::new("assistant".into(), "Call 3".into(), BlockType::ToolCall),
        ];

        let (ledger, narrative) = StateLedgerExtractor::split(&blocks);

        assert_eq!(ledger.len(), 3);
        assert!(narrative.is_empty());
    }
}
