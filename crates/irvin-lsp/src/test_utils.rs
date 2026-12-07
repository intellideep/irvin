//! Test utilities for constructing lsp-types structs with legacy fields.
//!
//! The `#[allow(deprecated)]` attributes in this module are intentional and
//! localized: they isolate legacy API usage required by lsp-types 0.94.x
//! (pinned by tower-lsp 0.20.0) from the rest of the crate.
//!
//! TODO(v1.1): Remove this module once irvin-engine migrates off tower-lsp
//! and the workspace unifies on lsp-types >= 0.95.

#![cfg(test)]

use lsp_types::{DocumentSymbol, Position, Range, SymbolKind};

/// Builds a minimal `DocumentSymbol` for tests.
///
/// The `deprecated` field is required by lsp-types 0.94.x struct literals
/// even though the LSP 3.17 spec marks it as deprecated in favor of `tags`.
#[allow(deprecated)] // legacy field required by lsp-types 0.94.x
pub fn document_symbol(
    name: &str,
    kind: SymbolKind,
    start_line: u32,
    end_line: u32,
) -> DocumentSymbol {
    DocumentSymbol {
        name: name.into(),
        detail: None,
        kind,
        tags: None,
        deprecated: None,
        range: Range {
            start: Position { line: start_line, character: 0 },
            end: Position { line: end_line, character: 0 },
        },
        selection_range: Range {
            start: Position { line: start_line, character: 0 },
            end: Position { line: start_line, character: 0 },
        },
        children: None,
    }
}

/// Like [`document_symbol`] but with a `detail` field populated.
#[allow(deprecated)] // legacy field required by lsp-types 0.94.x
pub fn document_symbol_with_detail(
    name: &str,
    detail: &str,
    kind: SymbolKind,
    start_line: u32,
    end_line: u32,
) -> DocumentSymbol {
    DocumentSymbol {
        name: name.into(),
        detail: Some(detail.into()),
        kind,
        tags: None,
        deprecated: None,
        range: Range {
            start: Position { line: start_line, character: 0 },
            end: Position { line: end_line, character: 0 },
        },
        selection_range: Range {
            start: Position { line: start_line, character: 0 },
            end: Position { line: start_line, character: 0 },
        },
        children: None,
    }
}
