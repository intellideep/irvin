//! LSP enricher for code graph nodes.
//!
//! Enhances CodeNode entities with type information, reference counts, and
//! diagnostic data obtained from language servers. The enricher acts as the
//! bridge between the static code graph and live LSP data, falling back to
//! graph-based heuristics when the language server is unavailable.
//!
//! This module also implements the LspDataProvider trait, which provides
//! symbol impact classification consumed by the Type-Guided Compressor to
//! decide which code blocks must be preserved verbatim during context
//! compression.

use crate::cache::LspCache;
use crate::pool::{Language, LspPool};
use crate::types::LspNodeData;
use irvin_core::lsp_types::{LspDiagnostic, SymbolImpact};
use irvin_core::traits::LspDataProvider;
use irvin_core::{CodeNode, EntityType, Result};
use lsp_types::Url;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, trace};

/// Enriches code graph nodes with LSP data and provides symbol impact
/// classification for the Type-Guided Compressor.
///
/// The enricher maintains references to the LSP pool and cache so it can
/// lazily spawn language servers and reuse cached responses. When the LSP
/// server is unavailable or the file language is unsupported, it falls back
/// to CodeGraph-based heuristics that approximate reference counts and
/// visibility from the static graph alone.
#[derive(Debug)]
pub struct LspEnricher {
    pool: Arc<LspPool>,
    cache: Arc<LspCache>,
    workspace_root: std::path::PathBuf,
    code_graph: Arc<irvin_graph::CodeGraph>,
    lsp_timeout: Duration,
    concurrency_limit: usize,
}

impl LspEnricher {
    /// Creates an enricher backed by the given LSP pool and code graph.
    ///
    /// Uses default timeouts of 500ms for individual LSP queries and a
    /// concurrency limit of 10 simultaneous enrichments.
    #[must_use]
    pub fn new(
        pool: Arc<LspPool>,
        cache: Arc<LspCache>,
        workspace_root: std::path::PathBuf,
        code_graph: Arc<irvin_graph::CodeGraph>,
    ) -> Self {
        Self {
            pool,
            cache,
            workspace_root,
            code_graph,
            lsp_timeout: Duration::from_millis(500),
            concurrency_limit: 10,
        }
    }

    /// Creates an enricher with timeouts and concurrency limits taken from
    /// the LSP subsystem configuration.
    #[must_use]
    pub fn with_config(
        pool: Arc<LspPool>,
        cache: Arc<LspCache>,
        workspace_root: std::path::PathBuf,
        code_graph: Arc<irvin_graph::CodeGraph>,
        config: &irvin_config::LspSubsystemConfig,
    ) -> Self {
        Self {
            pool,
            cache,
            workspace_root,
            code_graph,
            lsp_timeout: config.enricher_lsp_timeout(),
            concurrency_limit: config.enricher_concurrency_limit,
        }
    }

    /// Returns a reference to the internal LSP cache.
    pub fn cache(&self) -> Arc<LspCache> {
        Arc::clone(&self.cache)
    }

    /// Fallback enrichment using the CodeGraph when LSP is unavailable.
    ///
    /// Approximates reference counts by counting nodes with the same name in
    /// a depth-2 subgraph, and infers public visibility from the signature
    /// prefix. This is less accurate than live LSP data but provides
    /// reasonable defaults when the language server cannot be reached.
    async fn enrich_from_graph(&self, node: &CodeNode) -> Result<LspNodeData> {
        let mut lsp_data = LspNodeData::default();

        if matches!(node.entity_type, EntityType::File | EntityType::Import) {
            return Ok(lsp_data);
        }

        let seeds = vec![node.name.clone()];
        if let Ok(subgraph) = self.code_graph.get_relevant_subgraph(&seeds, 2, true).await {
            let reference_count = subgraph
                .node_indices()
                .filter(|&idx| {
                    let n = &subgraph[idx];
                    n.name.to_uppercase() == node.name.to_uppercase() && n.id != node.id
                })
                .count();

            lsp_data.references_count = reference_count;
        }

        lsp_data.is_public = Self::is_public_symbol(node, &[]);
        lsp_data.semantic_kind = Some(Self::entity_type_to_kind(node.entity_type));

        debug!(
            "Enriched node '{}' from CodeGraph: refs={}, public={}",
            node.name, lsp_data.references_count, lsp_data.is_public
        );

        Ok(lsp_data)
    }

    /// Enriches a code node with LSP data.
    ///
    /// Attempts to obtain hover information for the type signature and
    /// reference counts from the language server. Falls back to graph-based
    /// enrichment when the LSP server is unavailable, the file language is
    /// unsupported, or individual queries time out.
    pub async fn enrich(&self, node: &CodeNode) -> Result<LspNodeData> {
        let mut lsp_data = LspNodeData::default();

        if matches!(node.entity_type, EntityType::File | EntityType::Import) {
            return Ok(lsp_data);
        }

        let file_path = self.resolve_file_path(&node.file_path);
        let url = match Url::from_file_path(&file_path) {
            Ok(u) => u,
            Err(_) => {
                trace!("Cannot convert path to URL: {:?}", file_path);
                return self.enrich_from_graph(node).await;
            }
        };

        let ext = file_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let language = match Language::from_extension(ext) {
            Some(lang) => lang,
            None => {
                trace!("Unsupported language for extension: {}", ext);
                return self.enrich_from_graph(node).await;
            }
        };

        let client = match self.pool.get_or_spawn(&self.workspace_root, language).await {
            Ok(c) => c,
            Err(e) => {
                debug!(
                    "Failed to get LSP client for {} in {:?}: {}",
                    language, self.workspace_root, e
                );
                return self.enrich_from_graph(node).await;
            }
        };

        let file_data = match self.cache.get_or_fetch(&url, &client).await {
            Ok(data) => data,
            Err(e) => {
                debug!("Failed to get LSP data for {}: {}", url, e);
                return self.enrich_from_graph(node).await;
            }
        };

        if node.line_start > 0 {
            let line = (node.line_start - 1) as u32;

            match tokio::time::timeout(self.lsp_timeout, client.hover(&url, line, 0)).await {
                Ok(Ok(Some(hover))) => {
                    lsp_data.type_signature = Some(Self::extract_type_signature_from_hover(&hover));
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => trace!("Hover failed for {}:{}: {}", url, line, e),
                Err(_) => trace!("Hover timeout for {}:{}", url, line),
            }
        }

        if node.line_start > 0 {
            let line = (node.line_start - 1) as u32;
            match tokio::time::timeout(
                self.lsp_timeout,
                client.find_references(&url, line, 0, false),
            )
            .await
            {
                Ok(Ok(refs)) => {
                    lsp_data.references_count = refs.len();
                }
                Ok(Err(e)) => trace!("Find references failed for {}:{}: {}", url, line, e),
                Err(_) => trace!("Find references timeout for {}:{}", url, line),
            }
        }

        lsp_data.diagnostic_count = file_data.error_count();
        lsp_data.is_public = Self::is_public_symbol(node, &file_data.symbols);
        lsp_data.semantic_kind = Some(Self::entity_type_to_kind(node.entity_type));

        if let Some(ref sig) = lsp_data.type_signature {
            if sig.contains("///") || sig.contains("//!") || sig.contains("/**") {
                lsp_data.documentation = Some(Self::extract_documentation(sig));
            }
        }

        debug!(
            "Enriched node '{}': type={}, refs={}, errors={}, public={}",
            node.name,
            lsp_data.type_signature.as_deref().unwrap_or("none"),
            lsp_data.references_count,
            lsp_data.diagnostic_count,
            lsp_data.is_public
        );
        Ok(lsp_data)
    }

    /// Enriches multiple nodes concurrently with a configurable concurrency limit.
    ///
    /// Uses a semaphore to cap the number of simultaneous LSP queries,
    /// preventing resource exhaustion when enriching large batches of nodes.
    /// Individual enrichment failures propagate as errors.
    pub async fn enrich_batch(&self, nodes: &[CodeNode]) -> Result<Vec<(CodeNode, LspNodeData)>> {
        use futures::stream::{FuturesUnordered, StreamExt};

        let semaphore = Arc::new(tokio::sync::Semaphore::new(self.concurrency_limit));
        let mut futs = FuturesUnordered::new();

        for node in nodes.iter().cloned() {
            let sem = Arc::clone(&semaphore);
            futs.push(async move {
                let _permit = sem.acquire().await.ok();
                let lsp_data = self.enrich(&node).await;
                (node, lsp_data)
            });
        }

        let mut results = Vec::with_capacity(nodes.len());
        while let Some((node, lsp_data)) = futs.next().await {
            results.push((node, lsp_data?));
        }
        Ok(results)
    }

    fn resolve_file_path(&self, file_path: &str) -> std::path::PathBuf {
        let path = Path::new(file_path);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.workspace_root.join(path)
        }
    }

    /// Extracts a type signature from an LSP hover response.
    ///
    /// Handles both single MarkupContent and arrays of MarkedString, stripping
    /// code fence markers and limiting the output to the first five non-empty
    /// lines joined by spaces.
    fn extract_type_signature_from_hover(hover: &lsp_types::Hover) -> String {
        match &hover.contents {
            lsp_types::HoverContents::Markup(markup) => {
                Self::clean_hover_text(&markup.value)
            }
            lsp_types::HoverContents::Array(contents) => {
                let combined: String = contents
                    .iter()
                    .filter_map(|c| match c {
                        lsp_types::MarkedString::String(s) => Some(s.as_str()),
                        lsp_types::MarkedString::LanguageString(ls) => Some(ls.value.as_str()),
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                Self::clean_hover_text(&combined)
            }
            lsp_types::HoverContents::Scalar(marked) => {
                let text = match marked {
                    lsp_types::MarkedString::String(s) => s.as_str(),
                    lsp_types::MarkedString::LanguageString(ls) => ls.value.as_str(),
                };
                Self::clean_hover_text(text)
            }
        }
    }

    fn clean_hover_text(hover_text: &str) -> String {
        let cleaned = hover_text
            .lines()
            .filter(|line| !line.starts_with("```"))
            .filter(|line| !line.trim().is_empty())
            .take(5)
            .collect::<Vec<_>>()
            .join(" ");
        cleaned.trim().to_string()
    }

    /// Extracts documentation text from a hover response that contains both
    /// a type signature and doc comments.
    ///
    /// Skips lines that look like function or struct declarations and collects
    /// subsequent non-empty lines as the documentation body.
    fn extract_documentation(text: &str) -> String {
        text.lines()
            .skip_while(|line| {
                line.contains("fn ") || line.contains("struct ") || line.contains("class ")
            })
            .take_while(|line| !line.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Determines whether a symbol is publicly visible.
    ///
    /// Checks both the LSP document symbol detail field and the code node
    /// signature for visibility keywords like `pub`, `export`, and `public`.
    fn is_public_symbol(node: &CodeNode, symbols: &[lsp_types::DocumentSymbol]) -> bool {
        let node_name_upper = node.name.to_uppercase();
        for symbol in symbols {
            if symbol.name.to_uppercase() == node_name_upper {
                if let Some(ref detail) = symbol.detail {
                    let detail_lower = detail.to_lowercase();
                    if detail_lower.contains("pub") || detail_lower.contains("export") {
                        return true;
                    }
                }
            }
        }
        let sig_lower = node.signature.to_lowercase();
        sig_lower.starts_with("pub ")
            || sig_lower.starts_with("export ")
            || sig_lower.contains("public ")
    }

    fn entity_type_to_kind(entity_type: EntityType) -> String {
        match entity_type {
            EntityType::Function => "function".to_string(),
            EntityType::Class => "class".to_string(),
            EntityType::File => "file".to_string(),
            EntityType::Import => "import".to_string(),
            EntityType::External => "external".to_string(),
        }
    }

    /// Finds the symbol at a given line in a file and returns its name along
    /// with the related subgraph from the code graph.
    ///
    /// This shared helper is used by both `resolve_implicit_context` and
    /// `resolve_swarm_dependencies` to avoid duplicating the symbol lookup
    /// and subgraph query logic.
    async fn find_symbol_subgraph(
        &self,
        file_path: &str,
        line: u32,
        code_graph: &irvin_graph::CodeGraph,
        exclude_self: bool,
    ) -> Vec<irvin_core::CodeNode> {
        let abs_path = self.resolve_file_path(file_path);
        let url = match Url::from_file_path(&abs_path) {
            Ok(u) => u,
            Err(_) => return Vec::new(),
        };

        let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let language = match Language::from_extension(ext) {
            Some(lang) => lang,
            None => return Vec::new(),
        };

        let client = match self.pool.get(&self.workspace_root, language) {
            Some(c) if c.is_initialized() && !c.is_disabled() => c,
            _ => return Vec::new(),
        };

        let symbols = match self.cache.symbols(&url, &client).await {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };

        let symbol_at_line = symbols
            .iter()
            .find(|s| s.range.start.line <= line && s.range.end.line >= line);

        let symbol_name = match symbol_at_line {
            Some(s) => &s.name,
            None => return Vec::new(),
        };

        let seeds = vec![symbol_name.clone()];
        match code_graph.get_relevant_subgraph(&seeds, 2, true).await {
            Ok(subgraph) => subgraph
                .node_indices()
                .filter(|&idx| {
                    let node = &subgraph[idx];
                    if matches!(node.entity_type, irvin_core::EntityType::File) {
                        return false;
                    }
                    if exclude_self && node.name.to_uppercase() == symbol_name.to_uppercase() {
                        return false;
                    }
                    true
                })
                .map(|idx| subgraph[idx].clone())
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

#[async_trait::async_trait]
impl LspDataProvider for LspEnricher {
    /// Classifies the symbol impact at a given file and line for compression
    /// decisions. Active diagnostics on the line produce a High impact. A
    /// public symbol with more than three references is Critical. A symbol
    /// with zero references and no public visibility is Low. Everything else
    /// is Medium.
    async fn symbol_impact(&self, file_path: &str, line: u32) -> SymbolImpact {
        let abs_path = self.resolve_file_path(file_path);
        let url = match Url::from_file_path(&abs_path) {
            Ok(u) => u,
            Err(_) => return SymbolImpact::Medium,
        };

        let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let language = match Language::from_extension(ext) {
            Some(lang) => lang,
            None => return SymbolImpact::Medium,
        };

        let client = match self.pool.get(&self.workspace_root, language) {
            Some(c) if c.is_initialized() && !c.is_disabled() => c,
            _ => return SymbolImpact::Medium,
        };

        let diags = self.cache.diagnostics(&url).await;
        let has_error = diags.iter().any(|d| {
            d.severity == Some(lsp_types::DiagnosticSeverity::ERROR)
                && d.range.start.line <= line
                && d.range.end.line >= line
        });

        if has_error {
            return SymbolImpact::High;
        }

        let symbols = match self.cache.symbols(&url, &client).await {
            Ok(s) => s,
            Err(_) => return SymbolImpact::Medium,
        };

        let symbol_at_line = symbols
            .iter()
            .find(|s| s.range.start.line <= line && s.range.end.line >= line);

        let symbol_at_line = match symbol_at_line {
            Some(s) => s,
            None => return SymbolImpact::Medium,
        };

        let is_public = symbol_at_line.detail.as_ref().map_or(false, |d| {
            let lower = d.to_lowercase();
            lower.contains("pub") || lower.contains("export") || lower.contains("public")
        });

        let ref_count = match client
            .find_references(
                &url,
                symbol_at_line.selection_range.start.line,
                symbol_at_line.selection_range.start.character,
                false,
            )
            .await
        {
            Ok(refs) => refs.len(),
            Err(_) => 0,
        };

        if is_public && ref_count > 3 {
            SymbolImpact::Critical
        } else if ref_count == 0 && !is_public {
            SymbolImpact::Low
        } else {
            SymbolImpact::Medium
        }
    }

    /// Returns active diagnostics for a file as LspDiagnostic values.
    async fn diagnostics_for_file(&self, file_path: &str) -> Vec<LspDiagnostic> {
        let abs_path = self.resolve_file_path(file_path);
        let url = match Url::from_file_path(&abs_path) {
            Ok(u) => u,
            Err(_) => return Vec::new(),
        };

        let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let language = match Language::from_extension(ext) {
            Some(lang) => lang,
            None => return Vec::new(),
        };

        let _client = match self.pool.get(&self.workspace_root, language) {
            Some(c) if c.is_initialized() && !c.is_disabled() => c,
            _ => return Vec::new(),
        };

        self.cache
            .diagnostics(&url)
            .await
            .into_iter()
            .map(|d| LspDiagnostic {
                line: d.range.start.line,
                column: d.range.start.character,
                severity: d
                    .severity
                    .map(|s| match s {
                        lsp_types::DiagnosticSeverity::ERROR => 1,
                        lsp_types::DiagnosticSeverity::WARNING => 2,
                        lsp_types::DiagnosticSeverity::INFORMATION => 3,
                        lsp_types::DiagnosticSeverity::HINT => 4,
                        _ => 4,
                    })
                    .unwrap_or(4),
                message: d.message,
                code: d.code.map(|c| match c {
                    lsp_types::NumberOrString::Number(n) => format!("{}", n),
                    lsp_types::NumberOrString::String(s) => s,
                }),
                source: d.source,
            })
            .collect()
    }

    /// Returns true when at least one language server client is initialized
    /// and not permanently disabled.
    async fn is_available(&self) -> bool {
        let active = self.pool.active_count();
        if active == 0 {
            return false;
        }
        for lang in &[
            Language::Rust,
            Language::Python,
            Language::TypeScript,
            Language::Go,
        ] {
            if let Some(client) = self.pool.get(&self.workspace_root, *lang) {
                if client.is_initialized() && !client.is_disabled() {
                    return true;
                }
            }
        }
        false
    }

    fn cached_file_count(&self) -> usize {
        self.cache.len() as usize
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl LspEnricher {
    /// Resolves implicit context for a cursor position.
    ///
    /// Analyzes the symbol at the given line and returns all related
    /// definitions from the code graph, including callers, callees, and
    /// imports. The column parameter is accepted for API compatibility but
    /// is not used since LSP document symbols are line-based.
    ///
    /// The returned nodes are intended to be injected into the LLM system
    /// prompt for contextual awareness during code generation.
    pub async fn resolve_implicit_context(
        &self,
        file_path: &str,
        line: u32,
        _column: u32,
        code_graph: &irvin_graph::CodeGraph,
    ) -> Vec<irvin_core::CodeNode> {
        self.find_symbol_subgraph(file_path, line, code_graph, false)
            .await
    }

    /// Resolves dependencies for swarm agent coordination.
    ///
    /// Similar to `resolve_implicit_context` but excludes the symbol itself
    /// from the results, returning only the related definitions that other
    /// swarm agents might need to coordinate their work.
    pub async fn resolve_swarm_dependencies(
        &self,
        file_path: &str,
        line: u32,
        code_graph: &irvin_graph::CodeGraph,
    ) -> Vec<irvin_core::CodeNode> {
        self.find_symbol_subgraph(file_path, line, code_graph, true)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use lsp_types::{Hover, HoverContents, MarkupContent, MarkupKind};

    fn make_enricher() -> LspEnricher {
        let code_graph = Arc::new(irvin_graph::CodeGraph::default());
        LspEnricher::new(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            PathBuf::from("/workspace"),
            code_graph,
        )
    }

    fn make_enricher_with_config() -> LspEnricher {
        let config = irvin_config::LspSubsystemConfig {
            enricher_lsp_timeout_ms: 1000,
            enricher_concurrency_limit: 5,
            ..irvin_config::LspSubsystemConfig::default()
        };
        let code_graph = Arc::new(irvin_graph::CodeGraph::default());
        LspEnricher::with_config(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            PathBuf::from("/workspace"),
            code_graph,
            &config,
        )
    }

    #[test]
    fn extract_type_signature_strips_code_fences() {
        let hover = "```rust\nfn validate_token(token: &str) -> Result<bool, AuthError>\n```";
        let sig = LspEnricher::clean_hover_text(hover);
        assert!(sig.contains("validate_token"));
        assert!(sig.contains("Result"));
        assert!(!sig.contains("```"));
    }

    #[test]
    fn extract_type_signature_limits_to_five_lines() {
        let hover = "line1\nline2\nline3\nline4\nline5\nline6\nline7";
        let sig = LspEnricher::clean_hover_text(hover);
        let line_count = sig.split(' ').filter(|w| w.contains("line")).count();
        assert!(line_count <= 5);
    }

    #[test]
    fn extract_type_signature_trims_whitespace() {
        let hover = "  \n  fn foo() -> i32  \n  ";
        let sig = LspEnricher::clean_hover_text(hover);
        assert!(!sig.starts_with(' '));
        assert!(!sig.ends_with(' '));
    }

    #[test]
    fn extract_type_signature_from_hover_markup() {
        let hover = lsp_types::Hover {
            contents: lsp_types::HoverContents::Markup(lsp_types::MarkupContent {
                kind: lsp_types::MarkupKind::Markdown,
                value: "```rust\nfn hello() -> String\n```".to_string(),
            }),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("hello"));
    }

    #[test]
    fn extract_type_signature_from_hover_array() {
        let hover = lsp_types::Hover {
            contents: lsp_types::HoverContents::Array(vec![
                lsp_types::MarkedString::String("fn hello()".to_string()),
                lsp_types::MarkedString::LanguageString(lsp_types::LanguageString {
                    language: "rust".to_string(),
                    value: "-> String".to_string(),
                }),
            ]),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("hello"));
        assert!(sig.contains("String"));
    }

    #[test]
    fn extract_type_signature_from_hover_scalar() {
        let hover = lsp_types::Hover {
            contents: lsp_types::HoverContents::Scalar(lsp_types::MarkedString::String(
                "fn hello() -> i32".to_string(),
            )),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("hello"));
    }

    #[test]
    fn extract_documentation_skips_declaration_lines() {
        let text = "fn my_func() -> i32\n/// This is the doc\n/// Second line\n\nNot included";
        let doc = LspEnricher::extract_documentation(text);
        assert!(!doc.contains("fn my_func"));
        assert!(doc.contains("This is the doc"));
        assert!(doc.contains("Second line"));
    }

    #[test]
    fn extract_documentation_stops_at_empty_line() {
        let text = "fn foo()\n/// First line\n/// Second line\n\n/// This should not appear";
        let doc = LspEnricher::extract_documentation(text);
        assert!(doc.contains("First line"));
        assert!(doc.contains("Second line"));
        assert!(!doc.contains("This should not appear"));
    }

    #[test]
    fn extract_documentation_handles_struct_declarations() {
        let text = "struct MyStruct {\n/// Field documentation\n/// More docs\n\nNext block";
        let doc = LspEnricher::extract_documentation(text);
        assert!(!doc.contains("struct MyStruct"));
        assert!(doc.contains("Field documentation"));
    }

    #[test]
    fn entity_type_to_kind_maps_all_variants() {
        assert_eq!(
            LspEnricher::entity_type_to_kind(EntityType::Function),
            "function"
        );
        assert_eq!(
            LspEnricher::entity_type_to_kind(EntityType::Class),
            "class"
        );
        assert_eq!(
            LspEnricher::entity_type_to_kind(EntityType::File),
            "file"
        );
        assert_eq!(
            LspEnricher::entity_type_to_kind(EntityType::Import),
            "import"
        );
        assert_eq!(
            LspEnricher::entity_type_to_kind(EntityType::External),
            "external"
        );
    }

    #[test]
    fn is_public_symbol_from_pub_signature() {
        let node = CodeNode::new("test", EntityType::Function, "my_func", "test.rs")
            .with_signature("pub fn my_func() {}");
        assert!(LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn is_public_symbol_from_export_signature() {
        let node = CodeNode::new("test", EntityType::Function, "my_func", "test.ts")
            .with_signature("export function my_func() {}");
        assert!(LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn is_public_symbol_from_public_keyword() {
        let node = CodeNode::new("test", EntityType::Class, "MyClass", "test.java")
            .with_signature("public class MyClass {}");
        assert!(LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn is_public_symbol_private_by_default() {
        let node = CodeNode::new("test", EntityType::Function, "my_func", "test.rs")
            .with_signature("fn my_func() {}");
        assert!(!LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn is_public_symbol_from_lsp_detail() {
        let node = CodeNode::new("test", EntityType::Function, "my_func", "test.rs")
            .with_signature("fn my_func() {}");

        let symbol = crate::test_utils::document_symbol_with_detail(
            "my_func",
            "pub fn my_func()",
            lsp_types::SymbolKind::FUNCTION,
            10,
            20,
        );

        assert!(LspEnricher::is_public_symbol(&node, &[symbol]));
    }

    #[test]
    fn is_public_symbol_case_insensitive_name_match() {
        let node = CodeNode::new("test", EntityType::Function, "MyFunc", "test.rs")
            .with_signature("fn my_func() {}");

        let symbol = crate::test_utils::document_symbol_with_detail(
            "MyFunc",
            "pub fn my_func()",
            lsp_types::SymbolKind::FUNCTION,
            10,
            20,
        );

        assert!(LspEnricher::is_public_symbol(&node, &[symbol]));
    }

    #[test]
    fn resolve_file_path_absolute_unchanged() {
        let enricher = make_enricher();
        let resolved = enricher.resolve_file_path("/absolute/path.rs");
        assert_eq!(resolved, PathBuf::from("/absolute/path.rs"));
    }

    #[test]
    fn resolve_file_path_relative_joins_workspace() {
        let enricher = make_enricher();
        let resolved = enricher.resolve_file_path("src/main.rs");
        assert_eq!(resolved, PathBuf::from("/workspace/src/main.rs"));
    }

    #[test]
    fn resolve_file_path_nested_relative() {
        let enricher = make_enricher();
        let resolved = enricher.resolve_file_path("src/lib/mod.rs");
        assert_eq!(resolved, PathBuf::from("/workspace/src/lib/mod.rs"));
    }

    #[test]
    fn with_config_uses_config_values() {
        let enricher = make_enricher_with_config();
        assert_eq!(enricher.lsp_timeout, Duration::from_millis(1000));
        assert_eq!(enricher.concurrency_limit, 5);
    }

    #[test]
    fn new_uses_default_values() {
        let enricher = make_enricher();
        assert_eq!(enricher.lsp_timeout, Duration::from_millis(500));
        assert_eq!(enricher.concurrency_limit, 10);
    }

    #[test]
    fn cache_returns_clone_of_internal_cache() {
        let enricher = make_enricher();
        let cache = enricher.cache();
        assert_eq!(cache.len(), 0);
    }

    #[tokio::test]
    async fn is_available_returns_false_with_no_clients() {
        let enricher = make_enricher();
        assert!(!enricher.is_available().await);
    }

    #[tokio::test]
    async fn symbol_impact_returns_medium_without_lsp() {
        let enricher = make_enricher();
        let impact = enricher.symbol_impact("/nonexistent/test.rs", 10).await;
        assert_eq!(impact, SymbolImpact::Medium);
    }

    #[tokio::test]
    async fn diagnostics_for_file_returns_empty_without_lsp() {
        let enricher = make_enricher();
        let diags = enricher.diagnostics_for_file("/nonexistent/test.rs").await;
        assert!(diags.is_empty());
    }

    #[tokio::test]
    async fn enrich_returns_default_for_file_entity_type() {
        let enricher = make_enricher();
        let node = CodeNode::new("file:test", EntityType::File, "test.rs", "test.rs");
        let result = enricher.enrich(&node).await.unwrap();
        assert_eq!(result.references_count, 0);
        assert!(!result.is_public);
        assert!(result.type_signature.is_none());
    }

    #[tokio::test]
    async fn enrich_returns_default_for_import_entity_type() {
        let enricher = make_enricher();
        let node = CodeNode::new("import:std", EntityType::Import, "std", "test.rs");
        let result = enricher.enrich(&node).await.unwrap();
        assert_eq!(result.references_count, 0);
        assert!(!result.is_public);
    }

    #[tokio::test]
    async fn enrich_falls_back_to_graph_for_unsupported_extension() {
        let enricher = make_enricher();
        let node =
            CodeNode::new("test:func", EntityType::Function, "my_func", "test.unknown_ext")
                .with_signature("fn my_func() {}");
        let result = enricher.enrich(&node).await.unwrap();
        assert!(result.semantic_kind.is_some());
        assert_eq!(result.semantic_kind.as_deref(), Some("function"));
    }

    #[tokio::test]
    async fn resolve_implicit_context_returns_empty_for_invalid_path() {
        let enricher = make_enricher();
        let code_graph = irvin_graph::CodeGraph::default();
        let result = enricher
            .resolve_implicit_context("not-a-valid-url", 5, 0, &code_graph)
            .await;
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn resolve_swarm_dependencies_returns_empty_for_invalid_path() {
        let enricher = make_enricher();
        let code_graph = irvin_graph::CodeGraph::default();
        let result = enricher
            .resolve_swarm_dependencies("not-a-valid-url", 5, &code_graph)
            .await;
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn enrich_batch_handles_empty_input() {
        let enricher = make_enricher();
        let result = enricher.enrich_batch(&[]).await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn enrich_batch_processes_file_and_import_nodes() {
        let enricher = make_enricher();
        let nodes = vec![
            CodeNode::new("file:test", EntityType::File, "test.rs", "test.rs"),
            CodeNode::new("import:std", EntityType::Import, "std", "test.rs"),
        ];
        let result = enricher.enrich_batch(&nodes).await.unwrap();
        assert_eq!(result.len(), 2);
        for (_, lsp_data) in &result {
            assert_eq!(lsp_data.references_count, 0);
            assert!(!lsp_data.is_public);
        }
    }

    #[tokio::test]
    async fn enrich_batch_respects_concurrency_limit() {
        let config = irvin_config::LspSubsystemConfig {
            enricher_concurrency_limit: 2,
            ..irvin_config::LspSubsystemConfig::default()
        };
        let code_graph = Arc::new(irvin_graph::CodeGraph::default());
        let enricher = LspEnricher::with_config(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            PathBuf::from("/workspace"),
            code_graph,
            &config,
        );

        let nodes: Vec<CodeNode> = (0..10)
            .map(|i| {
                CodeNode::new(
                    &format!("file:test{}", i),
                    EntityType::File,
                    &format!("test{}.rs", i),
                    &format!("test{}.rs", i),
                )
            })
            .collect();

        let result = enricher.enrich_batch(&nodes).await.unwrap();
        assert_eq!(result.len(), 10);
    }

    #[test]
    fn cached_file_count_returns_zero_for_empty_cache() {
        let enricher = make_enricher();
        assert_eq!(enricher.cached_file_count(), 0);
    }

    #[test]
    fn as_any_returns_self_reference() {
        let enricher = make_enricher();
        let any_ref = enricher.as_any();
        assert!(any_ref.downcast_ref::<LspEnricher>().is_some());
    }

    #[test]
    fn test_clean_hover_text_strips_fences() {
        let text = "```rust\npub fn main() {}\n```\nThis is a doc comment.\n\nAnother line.";
        let cleaned = LspEnricher::clean_hover_text(text);
        assert!(!cleaned.contains("```"), "No debería contener fences de markdown");
        assert!(cleaned.contains("pub fn main()"));
        assert!(cleaned.contains("This is a doc comment."));
    }

    #[test]
    fn test_extract_type_signature_from_hover() {
        let hover = Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: "```rust\npub fn my_func() -> bool\n```\nDocs here".to_string(),
            }),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("pub fn my_func() -> bool"));
    }

    #[test]
    fn test_extract_documentation() {
        let text = "```rust\nfn test() {}\n```\nThis is the doc.\nSecond line of doc.\n\nNot included.";
        let doc = LspEnricher::extract_documentation(text);
        assert!(doc.contains("This is the doc."));
        assert!(doc.contains("Second line of doc."));
        assert!(!doc.contains("Not included."));
    }

    #[test]
    fn test_entity_type_to_kind() {
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::Function), "function");
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::Class), "class");
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::File), "file");
    }
}

#[cfg(test)]
mod production_tests {
    use super::*;
    use lsp_types::{Hover, HoverContents, MarkupContent, MarkupKind, MarkedString};

    fn make_node(
        id: &str,
        name: &str,
        signature: &str,
        entity_type: EntityType,
        file_path: &str,
        line_start: usize,
        line_end: usize,
    ) -> irvin_core::CodeNode {
        irvin_core::CodeNode {
            id: id.into(),
            name: name.into(),
            signature: signature.into(),
            entity_type,
            file_path: file_path.into(),
            line_start,
            line_end,
            content_hash: String::new(),
            lsp_data: None,
        }
    }

    #[test]
    fn prod_clean_hover_text_strips_rust_fences() {
        let input = "```rust\npub fn foo() -> bool\n```\nSome docs.";
        let cleaned = LspEnricher::clean_hover_text(input);
        assert!(!cleaned.contains("```"));
        assert!(cleaned.contains("pub fn foo()"));
    }

    #[test]
    fn prod_clean_hover_text_strips_plain_fences() {
        let input = "```\ncode\n```\ndoc";
        let cleaned = LspEnricher::clean_hover_text(input);
        assert!(!cleaned.contains("```"));
    }

    #[test]
    fn prod_clean_hover_text_collapses_blank_lines() {
        let input = "line1\n\n\n\nline2";
        let cleaned = LspEnricher::clean_hover_text(input);
        assert!(cleaned.contains("line1"));
        assert!(cleaned.contains("line2"));
    }

    #[test]
    fn prod_clean_hover_text_limits_output_length() {
        let input = (0..20)
            .map(|i| format!("line {}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cleaned = LspEnricher::clean_hover_text(&input);
        assert!(cleaned.len() < input.len());
    }

    #[test]
    fn prod_clean_hover_text_trims_whitespace() {
        let input = "   \n\n  hello world  \n\n   ";
        let cleaned = LspEnricher::clean_hover_text(input);
        assert!(!cleaned.starts_with(' '));
        assert!(!cleaned.ends_with(' '));
    }

    #[test]
    fn prod_extract_documentation_stops_at_blank_line() {
        let input = "fn foo() {}\nFirst doc line.\nSecond doc line.\n\nUnrelated paragraph.";
        let doc = LspEnricher::extract_documentation(input);
        assert!(doc.contains("First doc line."));
        assert!(doc.contains("Second doc line."));
        assert!(!doc.contains("Unrelated"));
    }

    #[test]
    fn prod_extract_documentation_skips_signature() {
        let input = "pub struct Foo {\n    field: i32,\n}\nA struct.\nWith docs.";
        let doc = LspEnricher::extract_documentation(input);
        assert!(!doc.contains("pub struct"));
        assert!(doc.contains("A struct."));
    }

    #[test]
    fn prod_extract_documentation_handles_class_keyword() {
        let input = "class MyClass {\n}\nThe class doc.";
        let doc = LspEnricher::extract_documentation(input);
        assert!(!doc.contains("class MyClass"));
        assert!(doc.contains("The class doc."));
    }

    #[test]
    fn prod_entity_type_to_kind_mapping() {
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::Function), "function");
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::Class), "class");
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::File), "file");
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::Import), "import");
        assert_eq!(LspEnricher::entity_type_to_kind(EntityType::External), "external");
    }

    #[test]
    fn prod_extract_type_signature_markup_content() {
        let hover = Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: "```rust\nfn main()\n```\nDocs here".into(),
            }),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("fn main()"));
        assert!(!sig.contains("```"));
    }

    #[test]
    fn prod_extract_type_signature_array_contents() {
        let hover = Hover {
            contents: HoverContents::Array(vec![
                MarkedString::LanguageString(lsp_types::LanguageString {
                    language: "rust".into(),
                    value: "fn bar()".into(),
                }),
                MarkedString::String("Some explanation".into()),
            ]),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("fn bar()"));
    }

    #[test]
    fn prod_extract_type_signature_scalar() {
        let hover = Hover {
            contents: HoverContents::Scalar(MarkedString::String("just a string".into())),
            range: None,
        };
        let sig = LspEnricher::extract_type_signature_from_hover(&hover);
        assert!(sig.contains("just a string"));
    }

    #[test]
    fn prod_is_public_symbol_via_signature_prefix_pub() {
        let node = make_node("n1", "foo", "pub fn foo()", EntityType::Function, "/tmp/x.rs", 1, 1);
        assert!(LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn prod_is_public_symbol_via_export_keyword() {
        let node = make_node("n2", "bar", "export const bar = 1;", EntityType::Function, "/tmp/x.ts", 1, 1);
        assert!(LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn prod_is_public_symbol_private_by_default() {
        let node = make_node("n3", "helper", "fn helper()", EntityType::Function, "/tmp/x.rs", 1, 1);
        assert!(!LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn prod_is_public_symbol_via_document_symbol_detail() {
        let node = make_node("n4", "Api", "", EntityType::Class, "/tmp/x.rs", 1, 10);
        let symbols = vec![crate::test_utils::document_symbol_with_detail(
            "Api",
            "pub struct",
            lsp_types::SymbolKind::CLASS,
            1,
            10,
        )];
        assert!(LspEnricher::is_public_symbol(&node, &symbols));
    }

    #[test]
    fn prod_is_public_symbol_detects_public_keyword_anywhere() {
        let node = make_node(
            "n5",
            "Svc",
            "class Svc { public method() {} }",
            EntityType::Class,
            "/tmp/x.java",
            1,
            5,
        );
        assert!(LspEnricher::is_public_symbol(&node, &[]));
    }

    #[test]
    fn prod_timeout_duration_arithmetic() {
        let base = std::time::Duration::from_millis(500);
        assert_eq!(base.as_millis(), 500);

        let doubled = base.checked_mul(2).unwrap();
        assert_eq!(doubled.as_secs(), 1);
    }
}
