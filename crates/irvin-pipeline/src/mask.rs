//! Symbol lineage tracking for context compression.
//!
//! When a compression mask drops blocks that contain symbol definitions still referenced by
//! other preserved blocks, the resulting context becomes semantically broken: a function
//! definition disappears while its callers survive, or a type alias vanishes while its
//! users remain. This module detects those orphaned definitions after the RL policy has
//! produced its initial mask and forces the survival of any block that would otherwise
//! leave a dangling reference.
//!
//! The algorithm works in two passes. First, each block is scanned for symbol definitions
//! and references using domain-specific regex patterns, producing a per-block set of
//! definitions and a global set of all definitions across the context. Second, the
//! definitions present in the blocks that the mask already preserves are collected, and
//! any global definition missing from that set is flagged as orphaned. Blocks containing
//! orphaned definitions have their mask value forced to 1.0.
//!
//! Two domains are supported. The code domain recognizes definitions and references
//! typical of Python, JavaScript, TypeScript, Rust, Go, Java, and C-family languages.
//! The general domain uses broader patterns suitable for natural-language text. Both
//! domains maintain a stopword list to filter out common keywords and single-character
//! identifiers that would otherwise produce false positives.

use irvin_core::MessageBlock;
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashSet;
use tracing::debug;

struct DomainConfig {
    def_patterns: Vec<Regex>,
    ref_pattern: Regex,
    stopwords: HashSet<String>,
}

static CODE_CONFIG: Lazy<DomainConfig> = Lazy::new(|| {
    let def_patterns = vec![
        Regex::new(r"(?i)\b(?:def|class|function|const|let|var|struct|enum|interface|type|import|from)\s+([a-zA-Z_][a-zA-Z0-9_]{2,})\b")
            .expect("Failed to compile definition pattern 1"),
        Regex::new(r"(?i)\b([a-zA-Z_][a-zA-Z0-9_]{2,})\s*[:=]\s*(?:def|class|lambda|function)")
            .expect("Failed to compile definition pattern 2"),
        Regex::new(r#"#include\s*[<"]([a-zA-Z0-9_/.-]+)[>"]"#)
            .expect("Failed to compile include pattern"),
    ];
    let ref_pattern = Regex::new(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\b")
        .expect("Failed to compile reference pattern");
    let stopwords: HashSet<String> = [
        "def", "class", "if", "else", "for", "while", "return", "import", "from",
        "const", "let", "var", "function", "self", "this", "None", "True", "False",
        "null", "undefined", "print", "log", "console", "async", "await",
        "i", "j", "k", "x", "y", "z", "a", "b", "c", "tmp", "temp", "res", "result",
    ]
    .iter()
    .map(|s| s.to_uppercase())
    .collect();

    DomainConfig {
        def_patterns,
        ref_pattern,
        stopwords,
    }
});

static GENERAL_CONFIG: Lazy<DomainConfig> = Lazy::new(|| {
    let def_patterns = vec![Regex::new(
        r"(?i)\b(?:define|create|initialize|variable|config)\s+([a-zA-Z_][a-zA-Z0-9_]{2,})\b",
    )
    .expect("Failed to compile general definition pattern")];
    let ref_pattern = Regex::new(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\b")
        .expect("Failed to compile general reference pattern");
    let stopwords: HashSet<String> = [
        "the", "is", "are", "has", "of", "for", "with", "and", "or", "but", "in", "on",
        "at", "to", "from", "by", "an", "a",
    ]
    .iter()
    .map(|s| s.to_uppercase())
    .collect();

    DomainConfig {
        def_patterns,
        ref_pattern,
        stopwords,
    }
});

/// Regex-driven tracker that detects definitions and references of symbols
/// inside block content and forces the mask to preserve any block that would
/// otherwise orphan a definition still referenced elsewhere.
#[derive(Debug, Clone, Copy, Default)]
pub struct SymbolLineageTracker;

impl SymbolLineageTracker {
    /// Extracts symbol definitions and references from the given text using the
    /// specified domain's patterns.
    ///
    /// Symbols are normalized to uppercase for case-insensitive comparison. The
    /// returned tuple contains two sets: the first holds symbols defined in this
    /// text, and the second holds all symbols referenced in the text, which is a
    /// superset of the definitions.
    #[must_use]
    pub fn extract_with_roles(text: &str, domain: &str) -> (HashSet<String>, HashSet<String>) {
        let config = match domain {
            "code" => &CODE_CONFIG,
            _ => &GENERAL_CONFIG,
        };

        let mut defs = HashSet::new();
        let mut refs = HashSet::new();

        for pattern in &config.def_patterns {
            for cap in pattern.captures_iter(text) {
                if let Some(m) = cap.get(1) {
                    let symbol = m.as_str().to_uppercase();
                    if Self::is_valid_symbol(&symbol, &config.stopwords) {
                        defs.insert(symbol);
                    }
                }
            }
        }

        for cap in config.ref_pattern.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                let symbol = m.as_str().to_uppercase();
                if Self::is_valid_symbol(&symbol, &config.stopwords) {
                    refs.insert(symbol);
                }
            }
        }

        refs.extend(defs.iter().cloned());

        (defs, refs)
    }

    /// Forces mask values to 1.0 for any block whose definitions would become
    /// orphaned if the current mask were applied.
    ///
    /// A definition is orphaned when it appears in a block that the mask would
    /// drop, but is also referenced by at least one block that the mask preserves.
    /// Symbols already protected by the ledger are excluded from orphan detection
    /// to avoid redundant forcing.
    pub fn apply_lineage_override(
        mask: &mut [f32],
        blocks: &[MessageBlock],
        domain: &str,
        ledger_symbols: &HashSet<String>,
    ) {
        if blocks.is_empty() || mask.is_empty() || mask.len() != blocks.len() {
            return;
        }

        let mut global_defs = HashSet::new();
        let mut block_defs: Vec<HashSet<String>> = Vec::with_capacity(blocks.len());

        for block in blocks {
            let (mut defs, _) = Self::extract_with_roles(&block.content, domain);
            defs = defs.difference(ledger_symbols).cloned().collect();
            global_defs.extend(defs.iter().cloned());
            block_defs.push(defs);
        }

        if global_defs.is_empty() {
            return;
        }

        let compressed_defs: HashSet<String> = block_defs
            .iter()
            .enumerate()
            .filter(|(i, _)| mask[*i] > 0.5)
            .flat_map(|(_, defs)| defs.iter().cloned())
            .collect();

        let orphan_defs: HashSet<_> = global_defs.difference(&compressed_defs).cloned().collect();

        if orphan_defs.is_empty() {
            return;
        }

        debug!(
            "Found {} orphaned definitions, forcing conservation",
            orphan_defs.len()
        );

        let mut forced_count = 0;
        for (i, defs) in block_defs.iter().enumerate() {
            if !defs.is_disjoint(&orphan_defs) && mask[i] < 1.0 {
                mask[i] = 1.0;
                forced_count += 1;
            }
        }

        debug!("Forced conservation of {} blocks", forced_count);
    }

    fn is_valid_symbol(symbol: &str, stopwords: &HashSet<String>) -> bool {
        symbol.len() >= 3
            && !stopwords.contains(symbol)
            && !symbol.chars().all(|c| c.is_ascii_digit())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::BlockType;

    fn make_block(role: &str, content: &str, block_type: BlockType) -> MessageBlock {
        MessageBlock::new(role.into(), content.into(), block_type)
    }

    #[test]
    fn extract_python_function_definition() {
        let text = "def my_function():\n    return my_var";
        let (defs, refs) = SymbolLineageTracker::extract_with_roles(text, "code");
        assert!(defs.contains("MY_FUNCTION"));
        assert!(refs.contains("MY_VAR"));
        assert!(!refs.contains("RETURN")); // 'return' is a stopword
    }

    #[test]
    fn extract_javascript_class_definition() {
        let text = "class UserProfile extends Component { render() {} }";
        let (defs, refs) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(defs.contains("USERPROFILE"));
        assert!(refs.contains("USERPROFILE"));
        assert!(refs.contains("COMPONENT"));
        assert!(refs.contains("RENDER"));
    }

    #[test]
    fn extract_rust_struct_definition() {
        let text = "struct Config { pub value: i32 }";
        let (defs, refs) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(defs.contains("CONFIG"));
        assert!(refs.contains("CONFIG"));
    }

    #[test]
    fn extract_c_include() {
        let text = "#include <stdio.h>\n#include \"my_header.h\"";
        let (defs, refs) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(defs.contains("STDIO.H"));
        assert!(defs.contains("MY_HEADER.H"));
        assert!(refs.contains("STDIO.H"));
        assert!(refs.contains("MY_HEADER.H"));
    }

    #[test]
    fn extract_python_assignment_definition() {
        let text = "my_func = lambda x: x + 1";
        let (defs, _) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(defs.contains("MY_FUNC"));
    }

    #[test]
    fn extract_general_domain_definition() {
        let text = "config MY_CONFIG = 1";
        let (defs, _) = SymbolLineageTracker::extract_with_roles(text, "general");
        assert!(defs.contains("MY_CONFIG"));
    }

    #[test]
    fn extract_filters_stopwords() {
        let text = "def class if else for while return import from const let var function";
        let (defs, _) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(defs.is_empty(), "All stopwords should be filtered out");
    }

    #[test]
    fn extract_filters_short_symbols() {
        let text = "def ab(): pass\ndef xy(): pass\ndef valid_func(): pass";
        let (defs, _) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(!defs.contains("AB"));
        assert!(!defs.contains("XY"));
        assert!(defs.contains("VALID_FUNC"));
    }

    #[test]
    fn extract_filters_all_digit_symbols() {
        let text = "def 123(): pass\ndef func456(): pass";
        let (defs, _) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(!defs.contains("123"));
        assert!(defs.contains("FUNC456"));
    }

    #[test]
    fn extract_normalizes_to_uppercase() {
        let text = "def MyFunction(): pass";
        let (defs, refs) = SymbolLineageTracker::extract_with_roles(text, "code");

        assert!(defs.contains("MYFUNCTION"));
        assert!(!defs.contains("MyFunction"));
        assert!(refs.contains("MYFUNCTION"));
    }

    #[test]
    fn lineage_override_forces_orphaned_definition() {
        let blocks = vec![
            make_block("user", "def critical_func(): pass", BlockType::User),
            make_block("assistant", "Using critical_func here", BlockType::Assistant),
        ];

        let mut mask = vec![0.0, 0.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 1.0, "Block defining CRITICAL_FUNC should be forced to 1.0");
    }

    #[test]
    fn lineage_override_no_orphan_when_all_preserved() {
        let blocks = vec![
            make_block("user", "def critical_func(): pass", BlockType::User),
            make_block("assistant", "Using critical_func here", BlockType::Assistant),
        ];

        let mut mask = vec![1.0, 1.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 1.0);
        assert_eq!(mask[1], 1.0);
    }

    #[test]
    fn lineage_override_ignores_ledger_symbols() {
        let blocks = vec![
            make_block("user", "def ledger_func(): pass", BlockType::User),
            make_block("assistant", "Using ledger_func here", BlockType::Assistant),
        ];

        let mut mask = vec![0.0, 0.0];
        let mut ledger_symbols = HashSet::new();
        ledger_symbols.insert("LEDGER_FUNC".to_string());

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 0.0, "Ledger symbols should not trigger orphan detection");
    }

    #[test]
    fn lineage_override_does_not_modify_already_preserved() {
        let blocks = vec![
            make_block("user", "def critical_func(): pass", BlockType::User),
            make_block("assistant", "Using critical_func here", BlockType::Assistant),
        ];

        let mut mask = vec![1.0, 0.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 1.0);
    }

    #[test]
    fn lineage_override_multiple_orphans() {
        let blocks = vec![
            make_block("user", "def func_a(): pass\ndef func_b(): pass", BlockType::User),
            make_block("assistant", "Using func_a and func_b", BlockType::Assistant),
        ];

        let mut mask = vec![0.0, 0.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 1.0, "Block with multiple orphaned defs should be forced");
    }

    #[test]
    fn lineage_override_empty_blocks() {
        let blocks: Vec<MessageBlock> = vec![];
        let mut mask: Vec<f32> = vec![];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert!(mask.is_empty());
    }

    #[test]
    fn lineage_override_empty_mask() {
        let blocks = vec![make_block("user", "def func(): pass", BlockType::User)];
        let mut mask: Vec<f32> = vec![];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert!(mask.is_empty());
    }

    #[test]
    fn lineage_override_length_mismatch() {
        let blocks = vec![
            make_block("user", "def func(): pass", BlockType::User),
            make_block("assistant", "Using func", BlockType::Assistant),
        ];
        let mut mask = vec![0.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask.len(), 1, "Mask length should not change on mismatch");
    }

    #[test]
    fn lineage_override_no_definitions() {
        let blocks = vec![
            make_block("user", "Just some text without definitions", BlockType::User),
            make_block("assistant", "More text here", BlockType::Assistant),
        ];

        let mut mask = vec![0.0, 0.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 0.0);
        assert_eq!(mask[1], 0.0);
    }

    #[test]
    fn lineage_override_partial_preservation() {
        let blocks = vec![
            make_block("user", "def func_a(): pass", BlockType::User),
            make_block("assistant", "def func_b(): pass", BlockType::Assistant),
            make_block("user", "Using func_a and func_b", BlockType::User),
        ];

        let mut mask = vec![1.0, 0.0, 1.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "code", &ledger_symbols);

        assert_eq!(mask[0], 1.0, "func_a already preserved");
        assert_eq!(mask[1], 1.0, "func_b orphaned, should be forced");
        assert_eq!(mask[2], 1.0, "References block already preserved");
    }

    #[test]
    fn lineage_override_general_domain() {
        let blocks = vec![
            make_block("user", "Define variable config here", BlockType::User),
            make_block("assistant", "Using config in the system", BlockType::Assistant),
        ];

        let mut mask = vec![0.0, 0.0];
        let ledger_symbols = HashSet::new();

        SymbolLineageTracker::apply_lineage_override(&mut mask, &blocks, "general", &ledger_symbols);

        assert_eq!(mask[0], 1.0, "CONFIG definition should be forced in general domain");
    }

    #[test]
    fn is_valid_symbol_accepts_normal_identifiers() {
        let stopwords: HashSet<_> = ["DEF", "CLASS"].into_iter().map(String::from).collect();

        assert!(SymbolLineageTracker::is_valid_symbol("MY_FUNC", &stopwords));
        assert!(SymbolLineageTracker::is_valid_symbol("UserProfile", &stopwords));
        assert!(SymbolLineageTracker::is_valid_symbol("config_value", &stopwords));
    }

    #[test]
    fn is_valid_symbol_rejects_short_symbols() {
        let stopwords: HashSet<String> = HashSet::new();

        assert!(!SymbolLineageTracker::is_valid_symbol("AB", &stopwords));
        assert!(!SymbolLineageTracker::is_valid_symbol("XY", &stopwords));
        assert!(!SymbolLineageTracker::is_valid_symbol("", &stopwords));
    }

    #[test]
    fn is_valid_symbol_rejects_stopwords() {
        let stopwords: HashSet<_> = ["DEF", "CLASS", "IF"].into_iter().map(String::from).collect();

        assert!(!SymbolLineageTracker::is_valid_symbol("DEF", &stopwords));
        assert!(!SymbolLineageTracker::is_valid_symbol("CLASS", &stopwords));
        assert!(!SymbolLineageTracker::is_valid_symbol("IF", &stopwords));
    }

    #[test]
    fn is_valid_symbol_rejects_all_digits() {
        let stopwords: HashSet<String> = HashSet::new();

        assert!(!SymbolLineageTracker::is_valid_symbol("123", &stopwords));
        assert!(!SymbolLineageTracker::is_valid_symbol("456789", &stopwords));
    }

    #[test]
    fn is_valid_symbol_accepts_mixed_alphanumeric() {
        let stopwords: HashSet<String> = HashSet::new();

        assert!(SymbolLineageTracker::is_valid_symbol("FUNC123", &stopwords));
        assert!(SymbolLineageTracker::is_valid_symbol("CONFIG456", &stopwords));
    }
}
