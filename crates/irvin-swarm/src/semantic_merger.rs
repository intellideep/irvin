//! Semantic merge engine for swarm orchestration.
//!
//! The semantic merger operates on the output of the text-level merger to detect
//! and resolve structural conflicts that line-based diff tools miss. It parses
//! the merged files with Tree-sitter to extract semantic units (symbols and
//! signatures), builds a dependency graph using the project's `CodeGraph` to
//! identify orphaned symbols, duplicate definitions, and signature mismatches,
//! and attempts automatic resolution via structural heuristics or an LLM. The
//! final merged changes are validated against the LSP to ensure no new
//! compilation errors are introduced before they are handed back to the
//! orchestrator for disk application.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as AnyhowContext, Result};
use dashmap::DashMap;
use irvin_core::diff::{DiffApplier, DiffParser};
use irvin_core::{CodeNode, EntityType, IrvinError};
use irvin_graph::parser::UniversalCodeParser;
use irvin_graph::CodeGraph;
use irvin_lsp::{Language, LspCache, LspPool};
use irvin_providers::traits::{ChatOptions, LLMProvider, Message};
use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;
use tracing::{debug, error, info, warn};

use super::merger::{MergeStrategy, Merger};
use crate::persistence::ConflictStore;
use crate::types::{
    ConflictKind, ConflictResolution, FileChange, MergeConflict, MergeResult, WorkspaceContext,
};

/// A structural change detected between the original and modified AST of a file.
#[derive(Debug)]
pub enum SemanticUnit {
    /// A new symbol was introduced in the file.
    AddedSymbol {
        /// Name of the added symbol.
        name: String,
        /// Entity type (function, class, import, etc.).
        entity_type: EntityType,
        /// Full signature string from the AST parser.
        signature: String,
        /// Path of the file where the symbol was added.
        file_path: PathBuf,
        /// First line of the symbol definition (1-indexed).
        line_start: usize,
        /// Last line of the symbol definition (1-indexed).
        line_end: usize,
    },
    /// An existing symbol was removed from the file.
    RemovedSymbol {
        /// Name of the removed symbol.
        name: String,
        /// Entity type of the removed symbol.
        entity_type: EntityType,
        /// Path of the file where the symbol was removed.
        file_path: PathBuf,
    },
    /// A symbol was renamed within the same file.
    RenamedSymbol {
        /// Original name before the rename.
        old_name: String,
        /// New name after the rename.
        new_name: String,
        /// Entity type of the renamed symbol.
        entity_type: EntityType,
        /// Path of the file where the rename occurred.
        file_path: PathBuf,
    },
    /// A symbol's signature changed without a rename.
    ModifiedSignature {
        /// Name of the symbol whose signature changed.
        name: String,
        /// Signature before the modification.
        old_signature: String,
        /// Signature after the modification.
        new_signature: String,
        /// Path of the file containing the modified symbol.
        file_path: PathBuf,
    },
}

impl SemanticUnit {
    /// Returns the canonical name of the symbol this unit refers to.
    /// For renames, this is the new name.
    #[must_use]
    pub fn symbol_name(&self) -> &str {
        match self {
            Self::AddedSymbol { name, .. }
            | Self::RemovedSymbol { name, .. }
            | Self::ModifiedSignature { name, .. } => name,
            Self::RenamedSymbol { new_name, .. } => new_name,
        }
    }

    /// Returns the path of the file where this semantic change occurred.
    #[must_use]
    pub fn file_path(&self) -> &Path {
        match self {
            Self::AddedSymbol { file_path, .. }
            | Self::RemovedSymbol { file_path, .. }
            | Self::RenamedSymbol { file_path, .. }
            | Self::ModifiedSignature { file_path, .. } => file_path,
        }
    }
}

/// A structural conflict detected during semantic analysis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SemanticConflict {
    /// A symbol was removed but is still referenced by other files.
    OrphanedSymbol {
        /// Name of the orphaned symbol.
        symbol_name: String,
        /// File where the symbol was removed.
        removed_in: PathBuf,
        /// Files that still reference the removed symbol.
        referenced_in: Vec<PathBuf>,
    },
    /// The same symbol is defined in multiple files.
    DuplicateDefinition {
        /// Name of the duplicated symbol.
        symbol_name: String,
        /// Entity type of the duplicate definitions.
        entity_type: EntityType,
        /// Files containing the duplicate definitions.
        definitions: Vec<PathBuf>,
    },
    /// A function signature changed but callers were not updated.
    SignatureMismatch {
        /// Name of the symbol with the mismatched signature.
        symbol_name: String,
        /// Signature before the change.
        old_signature: String,
        /// Signature after the change.
        new_signature: String,
        /// File where the symbol is defined.
        defined_in: PathBuf,
        /// Files containing callers that need updating.
        callers: Vec<PathBuf>,
    },
    /// A file uses a symbol but lacks the corresponding import statement.
    MissingImport {
        /// Name of the symbol that needs to be imported.
        symbol_name: String,
        /// File that requires the import.
        required_in: PathBuf,
        /// Module or crate the symbol should be imported from.
        imported_from: String,
    },
    /// A symbol's type does not match what callers expect.
    TypeMismatch {
        /// Name of the symbol with the type mismatch.
        symbol_name: String,
        /// Type that callers expect.
        expected_type: String,
        /// Type that the symbol actually has.
        actual_type: String,
    },
}

impl std::fmt::Display for SemanticConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OrphanedSymbol {
                symbol_name,
                removed_in,
                referenced_in,
            } => write!(
                f,
                "Orphaned symbol '{}': removed in {} but still referenced in {:?}",
                symbol_name,
                removed_in.display(),
                referenced_in
            ),
            Self::DuplicateDefinition {
                symbol_name,
                entity_type,
                definitions,
            } => write!(
                f,
                "Duplicate {} '{}': defined in {:?}",
                entity_type.as_str(),
                symbol_name,
                definitions
            ),
            Self::SignatureMismatch {
                symbol_name,
                old_signature,
                new_signature,
                defined_in,
                callers,
            } => write!(
                f,
                "Signature mismatch for '{}': changed from '{}' to '{}' in {}, callers in {:?} not updated",
                symbol_name,
                old_signature,
                new_signature,
                defined_in.display(),
                callers
            ),
            Self::MissingImport {
                symbol_name,
                required_in,
                imported_from,
            } => write!(
                f,
                "Missing import: '{}' required in {} but not imported from '{}'",
                symbol_name,
                required_in.display(),
                imported_from
            ),
            Self::TypeMismatch {
                symbol_name,
                expected_type,
                actual_type,
            } => write!(
                f,
                "Type mismatch for '{}': expected '{}', got '{}'",
                symbol_name, expected_type, actual_type
            ),
        }
    }
}

impl SemanticConflict {
    /// Returns a stable string identifier for the conflict variant.
    #[must_use]
    pub fn conflict_type(&self) -> &'static str {
        match self {
            Self::OrphanedSymbol { .. } => "OrphanedSymbol",
            Self::DuplicateDefinition { .. } => "DuplicateDefinition",
            Self::SignatureMismatch { .. } => "SignatureMismatch",
            Self::MissingImport { .. } => "MissingImport",
            Self::TypeMismatch { .. } => "TypeMismatch",
        }
    }

    /// Returns the primary symbol name involved in this conflict.
    #[must_use]
    pub fn symbol_name(&self) -> &str {
        match self {
            Self::OrphanedSymbol { symbol_name, .. }
            | Self::DuplicateDefinition { symbol_name, .. }
            | Self::SignatureMismatch { symbol_name, .. }
            | Self::MissingImport { symbol_name, .. }
            | Self::TypeMismatch { symbol_name, .. } => symbol_name,
        }
    }
}

/// The outcome of a semantic merge operation.
#[derive(Debug)]
pub struct SemanticMergeResult {
    /// The file changes that survived the merge and validation pipeline.
    pub merged_changes: Vec<FileChange>,
    /// Structural conflicts that could not be automatically resolved.
    pub semantic_conflicts: Vec<SemanticConflict>,
    /// Text-level conflicts that the line-based merger could not resolve.
    pub text_conflicts: Vec<MergeConflict>,
    /// Whether the merge produced zero conflicts of any kind and zero LSP errors.
    pub clean: bool,
    /// Number of semantic conflicts that were automatically resolved.
    pub auto_resolved_count: usize,
    /// LSP diagnostic errors introduced by the merged changes.
    pub lsp_errors: Vec<String>,
}

impl SemanticMergeResult {
    /// Build a result representing a completely clean merge.
    #[must_use]
    pub fn clean(merged_changes: Vec<FileChange>) -> Self {
        Self {
            merged_changes,
            semantic_conflicts: Vec::new(),
            text_conflicts: Vec::new(),
            clean: true,
            auto_resolved_count: 0,
            lsp_errors: Vec::new(),
        }
    }

    /// Build a result representing a merge that failed due to semantic conflicts.
    #[must_use]
    pub fn with_semantic_conflicts(
        merged_changes: Vec<FileChange>,
        semantic_conflicts: Vec<SemanticConflict>,
    ) -> Self {
        Self {
            merged_changes,
            semantic_conflicts,
            text_conflicts: Vec::new(),
            clean: false,
            auto_resolved_count: 0,
            lsp_errors: Vec::new(),
        }
    }

    /// Convert this semantic result into the `MergeResult` type expected
    /// by the orchestrator's git commit pipeline.
    #[must_use]
    pub fn to_merge_result(&self) -> MergeResult {
        if self.clean {
            MergeResult::clean(self.merged_changes.clone())
        } else {
            MergeResult::with_conflicts(self.merged_changes.clone(), self.text_conflicts.clone())
        }
    }
}

/// In-memory graph of symbol definitions, references, and removals used to
/// detect structural conflicts across the set of merged files.
struct SemanticGraph {
    symbol_definitions: DashMap<String, Vec<(PathBuf, EntityType, String)>>,
    symbol_references: DashMap<String, Vec<PathBuf>>,
    removed_symbols: DashMap<String, PathBuf>,
}

impl SemanticGraph {
    fn new() -> Self {
        Self {
            symbol_definitions: DashMap::new(),
            symbol_references: DashMap::new(),
            removed_symbols: DashMap::new(),
        }
    }

    fn add_definition(
        &self,
        name: String,
        file_path: PathBuf,
        entity_type: EntityType,
        signature: String,
    ) {
        self.symbol_definitions
            .entry(name)
            .or_insert_with(Vec::new)
            .push((file_path, entity_type, signature));
    }

    fn add_reference(&self, name: String, file_path: PathBuf) {
        let mut refs = self.symbol_references.entry(name).or_insert_with(Vec::new);
        if !refs.contains(&file_path) {
            refs.push(file_path);
        }
    }

    fn mark_removed(&self, name: String, file_path: PathBuf) {
        self.removed_symbols.insert(name, file_path);
    }

    /// Populate the reference map by querying the CodeGraph for dependents of
    /// every symbol being tracked. The AST diff only reveals local changes;
    /// this step connects those changes to the rest of the codebase so that
    /// orphan and signature-mismatch detection can work.
    async fn populate_references(&self, code_graph: &CodeGraph) {
        let mut symbols: HashSet<String> = HashSet::new();
        for entry in self.removed_symbols.iter() {
            symbols.insert(entry.key().clone());
        }
        for entry in self.symbol_definitions.iter() {
            symbols.insert(entry.key().clone());
        }

        for symbol in symbols {
            let seeds = vec![symbol.clone()];
            let subgraph = match code_graph.get_relevant_subgraph(&seeds, 1, false).await {
                Ok(sg) => sg,
                Err(e) => {
                    debug!(
                        symbol = %symbol,
                        error = %e,
                        "CodeGraph query failed during reference population"
                    );
                    continue;
                }
            };

            let symbol_upper = symbol.to_uppercase();
            for idx in subgraph.node_indices() {
                let node = &subgraph[idx];
                if node.name.to_uppercase() == symbol_upper {
                    continue;
                }
                if !node.file_path.is_empty() {
                    self.add_reference(symbol.clone(), PathBuf::from(&node.file_path));
                }
            }
        }
    }

    async fn detect_conflicts(&self, code_graph: &CodeGraph) -> Vec<SemanticConflict> {
        self.populate_references(code_graph).await;

        let mut conflicts = Vec::new();

        for entry in self.removed_symbols.iter() {
            let symbol_name = entry.key();
            let removed_in = entry.value();

            if let Some(references) = self.symbol_references.get(symbol_name) {
                let active_refs: Vec<PathBuf> = references
                    .iter()
                    .filter(|path| **path != *removed_in)
                    .cloned()
                    .collect();

                if !active_refs.is_empty() {
                    conflicts.push(SemanticConflict::OrphanedSymbol {
                        symbol_name: symbol_name.clone(),
                        removed_in: removed_in.clone(),
                        referenced_in: active_refs,
                    });
                }
            }
        }

        for entry in self.symbol_definitions.iter() {
            let symbol_name = entry.key();
            let definitions = entry.value();

            if definitions.len() > 1 {
                let paths: Vec<PathBuf> = definitions.iter().map(|(p, _, _)| p.clone()).collect();
                let entity_type = definitions[0].1;

                conflicts.push(SemanticConflict::DuplicateDefinition {
                    symbol_name: symbol_name.clone(),
                    entity_type,
                    definitions: paths,
                });
            }
        }

        for entry in self.symbol_definitions.iter() {
            let symbol_name = entry.key();
            let definitions = entry.value();

            if definitions.len() == 1 {
                let (defined_in, _, new_signature) = &definitions[0];

                if let Some(old_signature) =
                    self.get_old_signature_from_graph(symbol_name, code_graph).await
                {
                    if old_signature != *new_signature {
                        if let Some(callers) = self.symbol_references.get(symbol_name) {
                            let caller_paths: Vec<PathBuf> = callers
                                .iter()
                                .filter(|path| **path != *defined_in)
                                .cloned()
                                .collect();

                            if !caller_paths.is_empty() {
                                conflicts.push(SemanticConflict::SignatureMismatch {
                                    symbol_name: symbol_name.clone(),
                                    old_signature,
                                    new_signature: new_signature.clone(),
                                    defined_in: defined_in.clone(),
                                    callers: caller_paths,
                                });
                            }
                        }
                    }
                }
            }
        }

        conflicts
    }

    async fn get_old_signature_from_graph(
        &self,
        symbol_name: &str,
        code_graph: &CodeGraph,
    ) -> Option<String> {
        let seeds = vec![symbol_name.to_string()];
        let subgraph = code_graph
            .get_relevant_subgraph(&seeds, 1, false)
            .await
            .ok()?;

        let target = symbol_name.to_uppercase();
        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.name.to_uppercase() == target && !node.signature.is_empty() {
                return Some(node.signature.clone());
            }
        }

        None
    }
}

/// AST-aware merge engine that detects and resolves structural conflicts
/// across files modified by parallel swarm agents.
#[derive(Debug)]
pub struct SemanticMerger {
    code_graph: Arc<CodeGraph>,
    lsp_pool: Option<Arc<LspPool>>,
    lsp_cache: Option<Arc<LspCache>>,
    llm_provider: Option<Arc<dyn LLMProvider>>,
    resolved_conflicts: Arc<DashMap<String, HashSet<String>>>,
    auto_resolved_count: Arc<std::sync::atomic::AtomicUsize>,
    conflict_store: Option<Arc<ConflictStore>>,
    workspace_context: Option<Arc<WorkspaceContext>>,
}

impl SemanticMerger {
    /// Create a semantic merger with the standard set of subsystems.
    pub fn new(
        code_graph: Arc<CodeGraph>,
        lsp_pool: Option<Arc<LspPool>>,
        lsp_cache: Option<Arc<LspCache>>,
        llm_provider: Option<Arc<dyn LLMProvider>>,
        workspace_context: Option<Arc<WorkspaceContext>>,
    ) -> Result<Self> {
        Self::with_conflict_store(
            code_graph,
            lsp_pool,
            lsp_cache,
            llm_provider,
            None,
            workspace_context,
        )
    }

    /// Create a semantic merger with an explicit conflict persistence store.
    pub fn with_conflict_store(
        code_graph: Arc<CodeGraph>,
        lsp_pool: Option<Arc<LspPool>>,
        lsp_cache: Option<Arc<LspCache>>,
        llm_provider: Option<Arc<dyn LLMProvider>>,
        conflict_store: Option<Arc<ConflictStore>>,
        workspace_context: Option<Arc<WorkspaceContext>>,
    ) -> Result<Self> {
        Ok(Self {
            code_graph,
            lsp_pool,
            lsp_cache,
            llm_provider,
            resolved_conflicts: Arc::new(DashMap::new()),
            auto_resolved_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            conflict_store,
            workspace_context,
        })
    }

    /// Run the full semantic merge pipeline over a set of file changes.
    ///
    /// The pipeline proceeds in four phases: text-level merge, AST extraction,
    /// conflict detection via the CodeGraph, and automatic resolution. The
    /// result is validated against the LSP before being returned to the caller.
    pub async fn merge_semantic(
        &self,
        changes: Vec<FileChange>,
        workspace_root: &Path,
        swarm_id: &str,
    ) -> Result<SemanticMergeResult> {
        info!(count = changes.len(), "Starting semantic merge");

        if let Some(ref ctx) = self.workspace_context {
            let creation_conflicts = self.detect_creation_collisions(&changes, ctx)?;
            if !creation_conflicts.is_empty() {
                warn!(
                    count = creation_conflicts.len(),
                    "Creation collisions detected via WorkspaceContext registry"
                );
                let text_merge_result = self.text_level_merge(&changes)?;
                return Ok(SemanticMergeResult::with_semantic_conflicts(
                    text_merge_result.merged_changes,
                    creation_conflicts,
                ));
            }
        }

        let text_merge_result = self.text_level_merge(&changes)?;

        if !text_merge_result.conflicts.is_empty() {
            warn!(
                count = text_merge_result.conflicts.len(),
                "Text-level merge produced conflicts"
            );
        }

        let semantic_units = self
            .extract_semantic_units_parallel(&text_merge_result.merged_changes, workspace_root)
            .await?;

        info!(
            units = semantic_units.len(),
            files = text_merge_result.merged_changes.len(),
            "Extracted semantic units"
        );

        let semantic_graph = self.build_semantic_graph(&semantic_units).await?;
        let semantic_conflicts = semantic_graph.detect_conflicts(&self.code_graph).await;

        if semantic_conflicts.is_empty() {
            info!("No semantic conflicts detected");
        } else {
            warn!(count = semantic_conflicts.len(), "Semantic conflicts detected");
        }

        let (resolved_changes, auto_resolved_count) = self
            .auto_resolve_conflicts(
                text_merge_result.merged_changes,
                &semantic_conflicts,
                workspace_root,
                swarm_id,
                "swarm",
            )
            .await?;

        info!(count = auto_resolved_count, "Auto-resolved conflicts");

        let lsp_errors = if let Some(ref lsp_cache) = self.lsp_cache {
            self.validate_with_lsp(&resolved_changes, workspace_root, lsp_cache)
                .await?
        } else {
            Vec::new()
        };

        let mut remaining_conflicts: Vec<SemanticConflict> = semantic_conflicts
            .into_iter()
            .filter(|c| !self.is_conflict_resolved(c))
            .collect();

        if let Some(resolved_set) = self.resolved_conflicts.get(swarm_id) {
            remaining_conflicts.retain(|c| {
                let cid = format!("{}:{}", c.conflict_type(), c.symbol_name());
                !resolved_set.contains(&cid)
            });
        }

        let clean = remaining_conflicts.is_empty()
            && text_merge_result.conflicts.is_empty()
            && lsp_errors.is_empty();

        Ok(SemanticMergeResult {
            merged_changes: resolved_changes,
            semantic_conflicts: remaining_conflicts,
            text_conflicts: text_merge_result.conflicts,
            clean,
            auto_resolved_count,
            lsp_errors,
        })
    }

    /// Detect whether multiple agents attempted to create the same file.
    ///
    /// Checks both the local changes batch and the shared `WorkspaceContext`
    /// registry, which tracks file creations in real time as agents run.
    pub fn detect_creation_collisions(
        &self,
        changes: &[FileChange],
        ctx: &Arc<WorkspaceContext>,
    ) -> Result<Vec<SemanticConflict>, IrvinError> {
        let mut conflicts = Vec::new();
        let mut seen_creations: HashMap<PathBuf, String> = HashMap::new();

        for change in changes {
            if !change.is_creation {
                continue;
            }

            if let Some(entry) = ctx.registry.get(&change.path) {
                if entry.is_creation && entry.created_by != change.agent_id {
                    warn!(
                        path = %change.path.display(),
                        agent1 = %entry.created_by,
                        agent2 = %change.agent_id,
                        "File creation collision detected via WorkspaceContext registry"
                    );
                    conflicts.push(Self::build_file_conflict(&change.path));
                    continue;
                }
            }

            if let Some(existing_agent) = seen_creations.get(&change.path) {
                warn!(
                    path = %change.path.display(),
                    agent1 = %existing_agent,
                    agent2 = %change.agent_id,
                    "File creation collision detected between parallel agents"
                );
                conflicts.push(Self::build_file_conflict(&change.path));
            } else {
                seen_creations.insert(change.path.clone(), change.agent_id.clone());
            }
        }

        Ok(conflicts)
    }

    fn build_file_conflict(path: &Path) -> SemanticConflict {
        SemanticConflict::DuplicateDefinition {
            symbol_name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
            entity_type: EntityType::File,
            definitions: vec![path.to_path_buf()],
        }
    }

    fn text_level_merge(&self, changes: &[FileChange]) -> Result<TextMergeResult> {
        let merger = Merger::with_strategy(MergeStrategy::LineRegions);
        let merge_result = merger.merge(changes.to_vec())?;

        Ok(TextMergeResult {
            merged_changes: merge_result.merged_changes,
            conflicts: merge_result.conflicts,
        })
    }

    async fn extract_semantic_units_parallel(
        &self,
        changes: &[FileChange],
        workspace_root: &Path,
    ) -> Result<Vec<SemanticUnit>> {
        let mut join_set = JoinSet::new();

        for change in changes {
            let file_path = change.path.clone();
            let diff = change.diff.clone();
            let agent_id = change.agent_id.clone();
            let workspace_root = workspace_root.to_path_buf();

            join_set.spawn(async move {
                Self::extract_semantic_units_from_file(
                    &file_path,
                    &diff,
                    &agent_id,
                    &workspace_root,
                )
                .await
            });
        }

        let mut all_units = Vec::new();

        while let Some(result) = join_set.join_next().await {
            match result {
                Ok(Ok(units)) => all_units.extend(units),
                Ok(Err(e)) => warn!(error = %e, "Failed to extract semantic units from file"),
                Err(e) => error!(error = %e, "Task join error during semantic extraction"),
            }
        }

        Ok(all_units)
    }

    pub(crate) async fn extract_semantic_units_from_file(
        file_path: &Path,
        diff: &str,
        agent_id: &str,
        workspace_root: &Path,
    ) -> Result<Vec<SemanticUnit>> {
        debug!(
            file = %file_path.display(),
            agent = %agent_id,
            "Extracting semantic units"
        );

        let original_content = if file_path.exists() {
            tokio::fs::read_to_string(file_path)
                .await
                .with_context(|| format!("Failed to read original file: {}", file_path.display()))?
        } else {
            String::new()
        };

        let original_ast = Self::parse_ast(&original_content, file_path);

        let modified_content =
            Self::apply_diff_to_content(&original_content, diff, file_path, workspace_root).await?;
        let modified_ast = Self::parse_ast(&modified_content, file_path);

        let units = Self::diff_asts(&original_ast, &modified_ast, file_path);

        debug!(
            file = %file_path.display(),
            units = units.len(),
            "Semantic extraction complete"
        );

        Ok(units)
    }

    fn parse_ast(content: &str, file_path: &Path) -> Vec<CodeNode> {
        let parser = match UniversalCodeParser::new() {
            Ok(p) => p,
            Err(e) => {
                debug!(error = %e, "Failed to create universal parser");
                return Vec::new();
            }
        };

        match parser.parse(file_path, content) {
            Ok((nodes, _edges)) => nodes,
            Err(e) => {
                debug!(
                    file = %file_path.display(),
                    error = %e,
                    "AST parse failed, falling back to text-level merge"
                );
                Vec::new()
            }
        }
    }

    async fn apply_diff_to_content(
        original: &str,
        diff: &str,
        file_path: &Path,
        workspace_root: &Path,
    ) -> Result<String> {
        let base_dir = file_path.parent().unwrap_or(workspace_root);
        let parsed_diff = DiffParser::parse(diff, base_dir)?;
        let applier = DiffApplier::new(base_dir.to_path_buf());

        let mut file_contents = HashMap::new();
        file_contents.insert(file_path.to_path_buf(), original.to_string());

        let result = applier.apply(&parsed_diff, true).await?;

        Ok(result
            .get(file_path)
            .cloned()
            .unwrap_or_else(|| original.to_string()))
    }

    fn diff_asts(
        original: &[CodeNode],
        modified: &[CodeNode],
        file_path: &Path,
    ) -> Vec<SemanticUnit> {
        let mut units = Vec::new();

        let is_symbol =
            |n: &&CodeNode| !matches!(n.entity_type, EntityType::File | EntityType::Import);

        let original_map: HashMap<String, &CodeNode> =
            original.iter().filter(is_symbol).map(|n| (n.name.clone(), n)).collect();
        let modified_map: HashMap<String, &CodeNode> =
            modified.iter().filter(is_symbol).map(|n| (n.name.clone(), n)).collect();

        for (name, node) in &modified_map {
            if !original_map.contains_key(name) {
                units.push(SemanticUnit::AddedSymbol {
                    name: name.clone(),
                    entity_type: node.entity_type,
                    signature: node.signature.clone(),
                    file_path: file_path.to_path_buf(),
                    line_start: node.line_start,
                    line_end: node.line_end,
                });
            }
        }

        for (name, node) in &original_map {
            if !modified_map.contains_key(name) {
                units.push(SemanticUnit::RemovedSymbol {
                    name: name.clone(),
                    entity_type: node.entity_type,
                    file_path: file_path.to_path_buf(),
                });
            }
        }

        for (name, original_node) in &original_map {
            if let Some(modified_node) = modified_map.get(name) {
                if original_node.signature != modified_node.signature
                    && !original_node.signature.is_empty()
                    && !modified_node.signature.is_empty()
                {
                    units.push(SemanticUnit::ModifiedSignature {
                        name: name.clone(),
                        old_signature: original_node.signature.clone(),
                        new_signature: modified_node.signature.clone(),
                        file_path: file_path.to_path_buf(),
                    });
                }
            }
        }

        let removed_names: HashSet<(String, EntityType)> = units
            .iter()
            .filter_map(|u| match u {
                SemanticUnit::RemovedSymbol {
                    name, entity_type, ..
                } => Some((name.clone(), *entity_type)),
                _ => None,
            })
            .collect();

        let added_names: HashSet<(String, EntityType)> = units
            .iter()
            .filter_map(|u| match u {
                SemanticUnit::AddedSymbol {
                    name, entity_type, ..
                } => Some((name.clone(), *entity_type)),
                _ => None,
            })
            .collect();

        if removed_names.len() == 1 && added_names.len() == 1 {
            let (removed_name, removed_type) = removed_names.into_iter().next().unwrap();
            let (added_name, added_type) = added_names.into_iter().next().unwrap();

            if removed_type == added_type {
                units.retain(|u| {
                    !matches!(u, SemanticUnit::RemovedSymbol { name, .. } if name == &removed_name)
                });
                units.retain(|u| {
                    !matches!(u, SemanticUnit::AddedSymbol { name, .. } if name == &added_name)
                });

                units.push(SemanticUnit::RenamedSymbol {
                    old_name: removed_name,
                    new_name: added_name,
                    entity_type: removed_type,
                    file_path: file_path.to_path_buf(),
                });
            }
        }

        units
    }

    async fn build_semantic_graph(&self, units: &[SemanticUnit]) -> Result<SemanticGraph> {
        let graph = SemanticGraph::new();

        for unit in units {
            match unit {
                SemanticUnit::AddedSymbol {
                    name,
                    entity_type,
                    signature,
                    file_path,
                    ..
                } => {
                    graph.add_definition(
                        name.clone(),
                        file_path.clone(),
                        *entity_type,
                        signature.clone(),
                    );
                }
                SemanticUnit::RemovedSymbol {
                    name, file_path, ..
                } => {
                    graph.mark_removed(name.clone(), file_path.clone());
                }
                SemanticUnit::RenamedSymbol {
                    old_name,
                    new_name,
                    entity_type,
                    file_path,
                } => {
                    graph.mark_removed(old_name.clone(), file_path.clone());
                    graph.add_definition(
                        new_name.clone(),
                        file_path.clone(),
                        *entity_type,
                        String::new(),
                    );
                }
                SemanticUnit::ModifiedSignature {
                    name,
                    file_path,
                    new_signature,
                    ..
                } => {
                    graph.add_definition(
                        name.clone(),
                        file_path.clone(),
                        EntityType::Function,
                        new_signature.clone(),
                    );
                }
            }
        }

        Ok(graph)
    }

    /// Attempt to automatically resolve semantic conflicts.
    ///
    /// Orphaned symbols are resolved by finding a structurally similar
    /// replacement in the CodeGraph and rewriting references. Missing imports
    /// are injected at the top of the file. Signature mismatches are delegated
    /// to the LLM when available. Unresolvable conflicts are persisted to the
    /// conflict store for human review.
    pub async fn auto_resolve_conflicts(
        &self,
        mut changes: Vec<FileChange>,
        conflicts: &[SemanticConflict],
        workspace_root: &Path,
        swarm_id: &str,
        agent_id: &str,
    ) -> Result<(Vec<FileChange>, usize)> {
        let mut resolved_count = 0;

        for conflict in conflicts {
            let (conflict_kind, conflict_symbol, conflict_files, resolution) = match conflict {
                SemanticConflict::OrphanedSymbol {
                    symbol_name,
                    removed_in,
                    referenced_in,
                    ..
                } => {
                    let resolution = if let Some(resolved) = self
                        .resolve_orphaned_symbol(symbol_name, referenced_in, workspace_root)
                        .await?
                    {
                        changes.extend(resolved);
                        resolved_count += 1;
                        ConflictResolution::AutoResolved
                    } else {
                        ConflictResolution::Unresolved
                    };

                    let mut files = vec![removed_in.clone()];
                    files.extend(referenced_in.iter().cloned());
                    (
                        ConflictKind::OrphanedSymbol,
                        symbol_name.clone(),
                        files,
                        resolution,
                    )
                }
                SemanticConflict::MissingImport {
                    symbol_name,
                    required_in,
                    imported_from,
                } => {
                    let resolution = if let Some(resolved) = self
                        .inject_import(symbol_name, required_in, imported_from, workspace_root)
                        .await?
                    {
                        changes.push(resolved);
                        resolved_count += 1;
                        ConflictResolution::ImportInjected {
                            import_path: imported_from.clone(),
                        }
                    } else {
                        ConflictResolution::Unresolved
                    };

                    (
                        ConflictKind::OrphanedSymbol,
                        symbol_name.clone(),
                        vec![required_in.clone()],
                        resolution,
                    )
                }
                SemanticConflict::SignatureMismatch {
                    symbol_name,
                    defined_in,
                    callers,
                    ..
                } => {
                    let resolution = if let Some(resolved) = self
                        .resolve_signature_mismatch_with_llm(
                            symbol_name,
                            defined_in,
                            callers,
                            workspace_root,
                        )
                        .await?
                    {
                        changes.extend(resolved);
                        resolved_count += 1;
                        ConflictResolution::AutoResolved
                    } else {
                        ConflictResolution::Unresolved
                    };

                    let mut files = vec![defined_in.clone()];
                    files.extend(callers.iter().cloned());
                    (
                        ConflictKind::RenamedSymbol,
                        symbol_name.clone(),
                        files,
                        resolution,
                    )
                }
                SemanticConflict::DuplicateDefinition {
                    symbol_name,
                    definitions,
                    ..
                } => {
                    warn!(symbol = %symbol_name, "Cannot auto-resolve duplicate definition");
                    (
                        ConflictKind::DuplicateDefinition,
                        symbol_name.clone(),
                        definitions.clone(),
                        ConflictResolution::Unresolved,
                    )
                }
                SemanticConflict::TypeMismatch {
                    symbol_name,
                    expected_type,
                    actual_type,
                } => {
                    warn!(
                        symbol = %symbol_name,
                        expected = %expected_type,
                        actual = %actual_type,
                        "Cannot auto-resolve type mismatch"
                    );
                    (
                        ConflictKind::DuplicateDefinition,
                        symbol_name.clone(),
                        vec![],
                        ConflictResolution::Unresolved,
                    )
                }
            };

            if let Some(ref store) = self.conflict_store {
                let record = crate::persistence::ConflictRecord {
                    id: uuid::Uuid::new_v4().to_string(),
                    swarm_id: swarm_id.to_string(),
                    agent_id: agent_id.to_string(),
                    conflict_kind,
                    symbol_name: conflict_symbol,
                    file_paths: conflict_files
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect(),
                    resolution,
                    detected_at: chrono::Utc::now().timestamp(),
                    resolved_at: None,
                };

                if let Err(e) = store.save_conflict(&record).await {
                    warn!(error = %e, "Failed to persist conflict record");
                }
            }
        }

        Ok((changes, resolved_count))
    }

    async fn resolve_orphaned_symbol(
        &self,
        symbol_name: &str,
        referenced_in: &[PathBuf],
        workspace_root: &Path,
    ) -> Result<Option<Vec<FileChange>>> {
        debug!(symbol = %symbol_name, "Attempting to resolve orphaned symbol");

        let seeds = vec![symbol_name.to_string()];
        let subgraph = match self
            .code_graph
            .get_relevant_subgraph(&seeds, 3, true)
            .await
        {
            Ok(sg) => sg,
            Err(e) => {
                debug!(symbol = %symbol_name, error = %e, "CodeGraph query failed");
                return Ok(None);
            }
        };

        let symbol_upper = symbol_name.to_uppercase();
        let mut candidates: Vec<(String, f32)> = Vec::new();

        let symbol_node = subgraph
            .node_indices()
            .find(|&i| subgraph[i].name.to_uppercase() == symbol_upper)
            .map(|i| &subgraph[i]);

        let symbol_neighbors: HashSet<String> = symbol_node
            .map(|node| {
                self.code_graph
                    .get_node_neighbors(&node.id)
                    .into_iter()
                    .map(|n| n.to_uppercase())
                    .collect()
            })
            .unwrap_or_default();

        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.name.to_uppercase() == symbol_upper {
                continue;
            }

            let mut similarity_score = 0.0;

            let node_neighbors: HashSet<String> = self
                .code_graph
                .get_node_neighbors(&node.id)
                .into_iter()
                .map(|n| n.to_uppercase())
                .collect();

            let common_neighbors = node_neighbors.intersection(&symbol_neighbors).count();
            similarity_score += (common_neighbors as f32) * 0.3;

            if let Some(sym_node) = symbol_node {
                if node.entity_type == sym_node.entity_type {
                    similarity_score += 0.4;
                }
                similarity_score +=
                    Self::signature_similarity_static(&node.signature, &sym_node.signature) * 0.3;
            }

            if similarity_score > 0.6 {
                candidates.push((node.name.clone(), similarity_score));
            }
        }

        if candidates.len() != 1 {
            if candidates.len() > 1 {
                debug!(
                    symbol = %symbol_name,
                    candidates = candidates.len(),
                    "Multiple replacement candidates found, requires human intervention"
                );
            }
            return Ok(None);
        }

        let (candidate_name, similarity) = candidates.remove(0);
        info!(
            symbol = %symbol_name,
            replacement = %candidate_name,
            similarity = similarity,
            "Auto-resolving orphaned symbol"
        );

        let mut changes = Vec::new();
        let pattern = match regex::Regex::new(&format!(r"\b{}\b", regex::escape(symbol_name))) {
            Ok(r) => r,
            Err(_) => return Ok(None),
        };

        for ref_path in referenced_in {
            let abs_path = if ref_path.is_absolute() {
                ref_path.clone()
            } else {
                workspace_root.join(ref_path)
            };

            let content = match tokio::fs::read_to_string(&abs_path).await {
                Ok(c) => c,
                Err(_) => continue,
            };

            if !pattern.is_match(&content) {
                continue;
            }

            let new_content = pattern.replace_all(&content, candidate_name.as_str()).to_string();
            if new_content == content {
                continue;
            }

            let diff = Self::compute_unified_diff(ref_path, &content, &new_content);
            let (added, removed) = Merger::count_diff_lines_static(&diff);

            changes.push(FileChange {
                path: ref_path.clone(),
                diff,
                agent_id: "semantic-merger".to_string(),
                lines_added: added,
                lines_removed: removed,
                is_creation: false,
            });
        }

        if changes.is_empty() {
            return Ok(None);
        }

        Ok(Some(changes))
    }

    fn signature_similarity_static(sig1: &str, sig2: &str) -> f32 {
        if sig1.is_empty() || sig2.is_empty() {
            return 0.0;
        }
        let words1: HashSet<&str> = sig1.split_whitespace().collect();
        let words2: HashSet<&str> = sig2.split_whitespace().collect();
        let common = words1.intersection(&words2).count();
        let total = words1.union(&words2).count();
        if total == 0 {
            0.0
        } else {
            (common as f32) / (total as f32)
        }
    }

    async fn inject_import(
        &self,
        symbol_name: &str,
        required_in: &Path,
        imported_from: &str,
        workspace_root: &Path,
    ) -> Result<Option<FileChange>> {
        debug!(
            symbol = %symbol_name,
            file = %required_in.display(),
            "Injecting import"
        );

        let abs_path = if required_in.is_absolute() {
            required_in.to_path_buf()
        } else {
            workspace_root.join(required_in)
        };

        let content = tokio::fs::read_to_string(&abs_path).await?;
        let ast = Self::parse_ast(&content, required_in);

        let last_import_line = ast
            .iter()
            .filter(|n| matches!(n.entity_type, EntityType::Import))
            .map(|n| n.line_end)
            .max()
            .unwrap_or(0);

        let mut lines: Vec<String> = content.lines().map(String::from).collect();
        let import_statement = format!("use {};", imported_from);

        let insert_idx = last_import_line.min(lines.len());
        lines.insert(insert_idx, import_statement);

        let mut new_content = lines.join("\n");
        if content.ends_with('\n') && !new_content.ends_with('\n') {
            new_content.push('\n');
        }

        let diff = Self::compute_unified_diff(required_in, &content, &new_content);
        let (added, removed) = Merger::count_diff_lines_static(&diff);

        Ok(Some(FileChange {
            path: required_in.to_path_buf(),
            diff,
            agent_id: "semantic-merger".to_string(),
            lines_added: added,
            lines_removed: removed,
            is_creation: false,
        }))
    }

    async fn resolve_signature_mismatch_with_llm(
        &self,
        symbol_name: &str,
        defined_in: &Path,
        callers: &[PathBuf],
        workspace_root: &Path,
    ) -> Result<Option<Vec<FileChange>>> {
        let llm_provider = match &self.llm_provider {
            Some(provider) => provider,
            None => {
                warn!("No LLM provider available for signature mismatch resolution");
                return Ok(None);
            }
        };

        debug!(symbol = %symbol_name, "Using LLM to resolve signature mismatch");

        let def_content = tokio::fs::read_to_string(defined_in).await?;
        let new_signature =
            Self::extract_function_signature(&def_content, symbol_name).unwrap_or_default();

        if new_signature.is_empty() {
            warn!(
                symbol = %symbol_name,
                file = %defined_in.display(),
                "Could not extract signature"
            );
            return Ok(None);
        }

        let mut all_changes = Vec::new();

        for caller_file in callers {
            let abs_caller = if caller_file.is_absolute() {
                caller_file.clone()
            } else {
                workspace_root.join(caller_file)
            };

            let caller_content = match tokio::fs::read_to_string(&abs_caller).await {
                Ok(c) => c,
                Err(_) => continue,
            };

            let prompt = format!(
                "The function `{}` has changed its signature to:\n```\n{}\n```\n\n\
                 Update ALL call sites in the following file to match the new signature.\n\
                 Return ONLY a unified diff (--- a/... +++ b/...).\n\n\
                 File: {}\n```\n{}\n```\n",
                symbol_name,
                new_signature,
                caller_file.display(),
                caller_content
            );

            let messages = vec![Message::user(prompt)];
            let options = ChatOptions::deterministic().with_max_tokens(4096);

            let response = match llm_provider.chat(&messages, &options).await {
                Ok(r) => r,
                Err(e) => {
                    warn!(
                        file = %caller_file.display(),
                        error = %e,
                        "LLM failed to resolve signature mismatch"
                    );
                    continue;
                }
            };

            let diff_text = response.text();
            if !diff_text.contains("---") || !diff_text.contains("@@") {
                continue;
            }

            let parsed_diff = match DiffParser::parse(diff_text, workspace_root) {
                Ok(d) => d,
                Err(e) => {
                    warn!(
                        file = %caller_file.display(),
                        error = %e,
                        "Failed to parse LLM diff"
                    );
                    continue;
                }
            };

            let applier = DiffApplier::new(workspace_root.to_path_buf());
            match applier.apply(&parsed_diff, true).await {
                Ok(result) => {
                    if let Some(new_content) = result.get(caller_file) {
                        let final_diff =
                            Self::compute_unified_diff(caller_file, &caller_content, new_content);
                        let (added, removed) = Merger::count_diff_lines_static(&final_diff);

                        all_changes.push(FileChange {
                            path: caller_file.clone(),
                            diff: final_diff,
                            agent_id: "semantic-merger-llm".to_string(),
                            lines_added: added,
                            lines_removed: removed,
                            is_creation: false,
                        });
                    }
                }
                Err(e) => {
                    warn!(
                        file = %caller_file.display(),
                        error = %e,
                        "Failed to apply LLM diff"
                    );
                }
            }
        }

        if all_changes.is_empty() {
            Ok(None)
        } else {
            info!(
                symbol = %symbol_name,
                files_updated = all_changes.len(),
                "LLM resolved signature mismatch"
            );
            Ok(Some(all_changes))
        }
    }

    fn extract_function_signature(content: &str, symbol_name: &str) -> Option<String> {
        let target = format!("{}(", symbol_name);
        for line in content.lines() {
            let trimmed = line.trim();
            if (trimmed.starts_with("fn ")
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("def ")
                || trimmed.starts_with("function "))
                && trimmed.contains(&target)
            {
                return Some(trimmed.to_string());
            }
        }
        None
    }

    /// Produce a minimal unified diff between two versions of a file.
    fn compute_unified_diff(path: &Path, old: &str, new: &str) -> String {
        let mut output = String::new();
        output.push_str(&format!("--- a/{}\n", path.display()));
        output.push_str(&format!("+++ b/{}\n", path.display()));

        let old_lines: Vec<&str> = old.lines().collect();
        let new_lines: Vec<&str> = new.lines().collect();
        let max_len = old_lines.len().max(new_lines.len());

        let mut hunk_old: Vec<String> = Vec::new();
        let mut hunk_new: Vec<String> = Vec::new();
        let mut in_hunk = false;
        let mut hunk_start_old = 0usize;
        let mut hunk_start_new = 0usize;

        for i in 0..max_len {
            let old_line = old_lines.get(i).copied();
            let new_line = new_lines.get(i).copied();

            if old_line != new_line {
                if !in_hunk {
                    in_hunk = true;
                    hunk_start_old = i + 1;
                    hunk_start_new = i + 1;
                    hunk_old.clear();
                    hunk_new.clear();
                }
                if let Some(l) = old_line {
                    hunk_old.push(format!("-{l}"));
                }
                if let Some(l) = new_line {
                    hunk_new.push(format!("+{l}"));
                }
            } else if in_hunk {
                Self::flush_hunk(
                    &mut output,
                    hunk_start_old,
                    hunk_start_new,
                    &hunk_old,
                    &hunk_new,
                );
                in_hunk = false;
            }
        }

        if in_hunk {
            Self::flush_hunk(
                &mut output,
                hunk_start_old,
                hunk_start_new,
                &hunk_old,
                &hunk_new,
            );
        }

        output
    }

    fn flush_hunk(
        output: &mut String,
        start_old: usize,
        start_new: usize,
        hunk_old: &[String],
        hunk_new: &[String],
    ) {
        output.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            start_old,
            hunk_old.len(),
            start_new,
            hunk_new.len()
        ));
        for line in hunk_old {
            output.push_str(line);
            output.push('\n');
        }
        for line in hunk_new {
            output.push_str(line);
            output.push('\n');
        }
    }

    fn is_conflict_resolved(&self, conflict: &SemanticConflict) -> bool {
        let cid = format!("{}:{}", conflict.conflict_type(), conflict.symbol_name());
        self.resolved_conflicts
            .iter()
            .any(|entry| entry.value().contains(&cid))
    }

    /// Validate merged changes against the LSP to detect newly introduced errors.
    pub async fn validate_with_lsp(
        &self,
        changes: &[FileChange],
        workspace_root: &Path,
        lsp_cache: &Arc<LspCache>,
    ) -> Result<Vec<String>> {
        let mut errors = Vec::new();
        let Some(ref pool) = self.lsp_pool else {
            return Ok(errors);
        };

        for change in changes {
            let ext = change
                .path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("");
            let Some(lang) = Language::from_extension(ext) else {
                continue;
            };

            if pool.get_or_spawn(workspace_root, lang).await.is_err() {
                continue;
            }

            let Ok(url) = lsp_types::Url::from_file_path(&change.path) else {
                continue;
            };

            let diags = lsp_cache.diagnostics(&url).await;
            for diag in diags {
                if diag.severity == Some(lsp_types::DiagnosticSeverity::ERROR) {
                    errors.push(format!(
                        "{}:{}: {}",
                        change.path.display(),
                        diag.range.start.line + 1,
                        diag.message
                    ));
                }
            }
        }

        Ok(errors)
    }

    /// Apply a single conflict resolution and return the resulting file changes.
    pub async fn apply_resolution(
        &self,
        conflict: &SemanticConflict,
        workspace_root: &Path,
        swarm_id: &str,
        agent_id: &str,
    ) -> Result<(Vec<FileChange>, usize)> {
        self.auto_resolve_conflicts(
            Vec::new(),
            &[conflict.clone()],
            workspace_root,
            swarm_id,
            agent_id,
        )
        .await
    }

    /// Write a manually resolved file to disk and re-index it in the CodeGraph.
    pub async fn apply_manual_resolution(&self, file_path: &Path, edited_content: &str) -> Result<()> {
        tokio::fs::write(file_path, edited_content.as_bytes())
            .await
            .context("Failed to write manual resolution to file")?;

        info!(file = %file_path.display(), "Applied manual resolution");

        self.code_graph
            .index_file(file_path)
            .await
            .context("Failed to re-index file after manual resolution")?;

        Ok(())
    }

    /// Mark a conflict as resolved in the in-memory tracker.
    pub fn mark_conflict_resolved(&self, swarm_id: &str, conflict_id: &str, auto: bool) {
        self.resolved_conflicts
            .entry(swarm_id.to_string())
            .or_insert_with(HashSet::new)
            .insert(conflict_id.to_string());

        if auto {
            self.auto_resolved_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Total number of conflicts automatically resolved during this merger's lifetime.
    #[must_use]
    pub fn auto_resolved_count(&self) -> usize {
        self.auto_resolved_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Retrieve historical conflict records for a given symbol from the persistence store.
    pub async fn historical_conflicts(
        &self,
        symbol_name: &str,
    ) -> Vec<crate::persistence::ConflictRecord> {
        match &self.conflict_store {
            Some(store) => store
                .get_conflicts_by_symbol(symbol_name)
                .await
                .unwrap_or_default(),
            None => Vec::new(),
        }
    }
}

#[derive(Debug)]
struct TextMergeResult {
    merged_changes: Vec<FileChange>,
    conflicts: Vec<MergeConflict>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_node(name: &str, entity_type: EntityType, signature: &str) -> CodeNode {
        CodeNode {
            id: format!("node_{}", name),
            entity_type,
            name: name.to_string(),
            file_path: "src/test.rs".to_string(),
            signature: signature.to_string(),
            content_hash: String::new(),
            line_start: 1,
            line_end: 10,
            lsp_data: None,
        }
    }

    #[test]
    fn semantic_unit_accessors_returns_correct_values() {
        let added = SemanticUnit::AddedSymbol {
            name: "new_func".into(),
            entity_type: EntityType::Function,
            signature: "fn new_func()".into(),
            file_path: PathBuf::from("src/a.rs"),
            line_start: 1,
            line_end: 5,
        };
        assert_eq!(added.symbol_name(), "new_func");
        assert_eq!(added.file_path(), Path::new("src/a.rs"));

        let renamed = SemanticUnit::RenamedSymbol {
            old_name: "old".into(),
            new_name: "new".into(),
            entity_type: EntityType::Function,
            file_path: PathBuf::from("src/b.rs"),
        };
        assert_eq!(renamed.symbol_name(), "new");
        assert_eq!(renamed.file_path(), Path::new("src/b.rs"));

        let removed = SemanticUnit::RemovedSymbol {
            name: "gone".into(),
            entity_type: EntityType::Class,
            file_path: PathBuf::from("src/c.rs"),
        };
        assert_eq!(removed.symbol_name(), "gone");

        let modified = SemanticUnit::ModifiedSignature {
            name: "changed".into(),
            old_signature: "fn changed()".into(),
            new_signature: "fn changed(x: i32)".into(),
            file_path: PathBuf::from("src/d.rs"),
        };
        assert_eq!(modified.symbol_name(), "changed");
    }

    #[test]
    fn semantic_conflict_display_and_accessors() {
        let orphan = SemanticConflict::OrphanedSymbol {
            symbol_name: "my_func".into(),
            removed_in: PathBuf::from("src/lib.rs"),
            referenced_in: vec![PathBuf::from("src/main.rs")],
        };
        let display = format!("{}", orphan);
        assert!(display.contains("my_func"));
        assert!(display.contains("src/lib.rs"));
        assert!(display.contains("src/main.rs"));
        assert_eq!(orphan.conflict_type(), "OrphanedSymbol");
        assert_eq!(orphan.symbol_name(), "my_func");

        let dup = SemanticConflict::DuplicateDefinition {
            symbol_name: "dup".into(),
            entity_type: EntityType::Function,
            definitions: vec![PathBuf::from("a.rs"), PathBuf::from("b.rs")],
        };
        assert_eq!(dup.conflict_type(), "DuplicateDefinition");
        assert_eq!(dup.symbol_name(), "dup");
        assert!(format!("{}", dup).contains("function"));

        let sig = SemanticConflict::SignatureMismatch {
            symbol_name: "sig".into(),
            old_signature: "fn sig()".into(),
            new_signature: "fn sig(x: i32)".into(),
            defined_in: PathBuf::from("lib.rs"),
            callers: vec![PathBuf::from("main.rs")],
        };
        assert_eq!(sig.conflict_type(), "SignatureMismatch");
        assert!(format!("{}", sig).contains("fn sig()"));

        let imp = SemanticConflict::MissingImport {
            symbol_name: "Foo".into(),
            required_in: PathBuf::from("main.rs"),
            imported_from: "crate::foo".into(),
        };
        assert_eq!(imp.conflict_type(), "MissingImport");
        assert!(format!("{}", imp).contains("crate::foo"));

        let typ = SemanticConflict::TypeMismatch {
            symbol_name: "x".into(),
            expected_type: "i32".into(),
            actual_type: "String".into(),
        };
        assert_eq!(typ.conflict_type(), "TypeMismatch");
        assert!(format!("{}", typ).contains("i32"));
    }

    #[test]
    fn diff_asts_detects_additions_and_removals() {
        let original = vec![
            make_node("keep_me", EntityType::Function, "fn keep_me()"),
            make_node("remove_me", EntityType::Function, "fn remove_me()"),
        ];
        // Use a distinct entity type for the added symbol so production does
        // not collapse the lone add + lone remove into a RenamedSymbol.
        let modified = vec![
            make_node("keep_me", EntityType::Function, "fn keep_me()"),
            make_node("AddMe", EntityType::Class, "struct AddMe"),
        ];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert_eq!(units.len(), 2);
        assert!(units.iter().any(|u| matches!(
            u,
            SemanticUnit::RemovedSymbol { name, .. } if name == "remove_me"
        )));
        assert!(units.iter().any(|u| matches!(
            u,
            SemanticUnit::AddedSymbol { name, .. } if name == "AddMe"
        )));
    }

    #[test]
    fn diff_asts_detects_renames_when_one_removed_and_one_added() {
        let original = vec![make_node(
            "old_name",
            EntityType::Function,
            "fn old_name()",
        )];
        let modified = vec![make_node(
            "new_name",
            EntityType::Function,
            "fn new_name()",
        )];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert_eq!(units.len(), 1);
        match &units[0] {
            SemanticUnit::RenamedSymbol {
                old_name,
                new_name,
                entity_type,
                ..
            } => {
                assert_eq!(old_name, "old_name");
                assert_eq!(new_name, "new_name");
                assert_eq!(*entity_type, EntityType::Function);
            }
            other => panic!("Expected RenamedSymbol, got {:?}", other),
        }
    }

    #[test]
    fn diff_asts_does_not_detect_rename_when_types_differ() {
        let original = vec![make_node(
            "old_name",
            EntityType::Function,
            "fn old_name()",
        )];
        let modified = vec![make_node(
            "new_name",
            EntityType::Class,
            "struct new_name",
        )];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert_eq!(units.len(), 2);
        assert!(units.iter().any(|u| matches!(u, SemanticUnit::RemovedSymbol { .. })));
        assert!(units.iter().any(|u| matches!(u, SemanticUnit::AddedSymbol { .. })));
    }

    #[test]
    fn diff_asts_does_not_detect_rename_when_multiple_changes() {
        let original = vec![
            make_node("old_a", EntityType::Function, "fn old_a()"),
            make_node("old_b", EntityType::Function, "fn old_b()"),
        ];
        let modified = vec![
            make_node("new_a", EntityType::Function, "fn new_a()"),
            make_node("new_b", EntityType::Function, "fn new_b()"),
        ];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert_eq!(units.len(), 4);
        assert!(!units
            .iter()
            .any(|u| matches!(u, SemanticUnit::RenamedSymbol { .. })));
    }

    #[test]
    fn diff_asts_detects_signature_modifications() {
        let original = vec![make_node(
            "my_func",
            EntityType::Function,
            "fn my_func(a: i32)",
        )];
        let modified = vec![make_node(
            "my_func",
            EntityType::Function,
            "fn my_func(a: i32, b: i32)",
        )];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert_eq!(units.len(), 1);
        match &units[0] {
            SemanticUnit::ModifiedSignature {
                name,
                old_signature,
                new_signature,
                ..
            } => {
                assert_eq!(name, "my_func");
                assert_eq!(old_signature, "fn my_func(a: i32)");
                assert_eq!(new_signature, "fn my_func(a: i32, b: i32)");
            }
            other => panic!("Expected ModifiedSignature, got {:?}", other),
        }
    }

    #[test]
    fn diff_asts_ignores_empty_signatures() {
        let original = vec![make_node("my_func", EntityType::Function, "")];
        let modified = vec![make_node("my_func", EntityType::Function, "fn my_func()")];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert!(units.is_empty(), "Empty signatures should not produce ModifiedSignature");
    }

    #[test]
    fn diff_asts_ignores_file_and_import_nodes() {
        let original = vec![
            make_node("main.rs", EntityType::File, ""),
            make_node("use std", EntityType::Import, "use std"),
        ];
        let modified = vec![
            make_node("main.rs", EntityType::File, ""),
            make_node("use std::io", EntityType::Import, "use std::io"),
        ];

        let units =
            SemanticMerger::diff_asts(&original, &modified, Path::new("src/test.rs"));

        assert!(units.is_empty());
    }

    #[test]
    fn signature_similarity_static_returns_zero_for_empty() {
        assert_eq!(
            SemanticMerger::signature_similarity_static("", "fn foo()"),
            0.0
        );
        assert_eq!(
            SemanticMerger::signature_similarity_static("fn foo()", ""),
            0.0
        );
        assert_eq!(SemanticMerger::signature_similarity_static("", ""), 0.0);
    }

    #[test]
    fn signature_similarity_static_returns_one_for_identical() {
        let sim =
            SemanticMerger::signature_similarity_static("fn foo(a: i32)", "fn foo(a: i32)");
        assert!((sim - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn signature_similarity_static_computes_jaccard_correctly() {
        let sim = SemanticMerger::signature_similarity_static(
            "fn foo a b",
            "fn foo a c",
        );
        // common: fn, foo, a = 3; union: fn, foo, a, b, c = 5
        let expected = 3.0 / 5.0;
        assert!(
            (sim - expected).abs() < 0.01,
            "expected ~{:.2}, got {:.2}",
            expected,
            sim
        );
    }

    #[test]
    fn compute_unified_diff_handles_no_changes() {
        let diff = SemanticMerger::compute_unified_diff(
            Path::new("test.rs"),
            "line1\nline2\n",
            "line1\nline2\n",
        );
        assert!(diff.starts_with("--- a/test.rs\n+++ b/test.rs\n"));
        assert!(!diff.contains("@@"));
    }

    #[test]
    fn compute_unified_diff_handles_additions() {
        let diff = SemanticMerger::compute_unified_diff(
            Path::new("test.rs"),
            "line1\n",
            "line1\nline2\n",
        );
        assert!(diff.contains("+line2"));
        let (added, removed) = Merger::count_diff_lines_static(&diff);
        assert_eq!(added, 1);
        assert_eq!(removed, 0);
    }

    #[test]
    fn compute_unified_diff_handles_removals() {
        let diff = SemanticMerger::compute_unified_diff(
            Path::new("test.rs"),
            "line1\nline2\n",
            "line1\n",
        );
        assert!(diff.contains("-line2"));
        let (added, removed) = Merger::count_diff_lines_static(&diff);
        assert_eq!(added, 0);
        assert_eq!(removed, 1);
    }

    #[test]
    fn compute_unified_diff_groups_contiguous_changes() {
        let diff = SemanticMerger::compute_unified_diff(
            Path::new("test.rs"),
            "a\nb\nc\nd\n",
            "a\nB\nC\nd\n",
        );
        let hunk_count = diff.matches("@@ -").count();
        assert_eq!(hunk_count, 1, "contiguous changes should collapse into one hunk");
    }

    #[test]
    fn extract_function_signature_finds_rust_function() {
        let content =
            "use std::collections::HashMap;\n\npub fn my_target(x: i32) -> bool {\n    true\n}\n";
        let sig = SemanticMerger::extract_function_signature(content, "my_target");
        assert_eq!(
            sig,
            Some("pub fn my_target(x: i32) -> bool {".to_string())
        );
    }

    #[test]
    fn extract_function_signature_finds_python_function() {
        let content = "import os\n\ndef my_handler(event):\n    pass\n";
        let sig = SemanticMerger::extract_function_signature(content, "my_handler");
        assert_eq!(sig, Some("def my_handler(event):".to_string()));
    }

    #[test]
    fn extract_function_signature_returns_none_when_missing() {
        let content = "fn other_func() {}\n";
        assert!(SemanticMerger::extract_function_signature(content, "missing").is_none());
    }

    #[test]
    fn extract_function_signature_does_not_match_partial_names() {
        let content = "fn my_target_extended() {}\n";
        assert!(SemanticMerger::extract_function_signature(content, "my_target").is_none());
    }

    #[test]
    fn semantic_merge_result_clean_is_clean() {
        let result = SemanticMergeResult::clean(vec![]);
        assert!(result.clean);
        assert!(result.semantic_conflicts.is_empty());
        assert!(result.text_conflicts.is_empty());
        assert!(result.lsp_errors.is_empty());
        assert_eq!(result.auto_resolved_count, 0);
    }

    #[test]
    fn semantic_merge_result_with_conflicts_is_not_clean() {
        let conflicts = vec![SemanticConflict::TypeMismatch {
            symbol_name: "x".into(),
            expected_type: "i32".into(),
            actual_type: "String".into(),
        }];
        let result = SemanticMergeResult::with_semantic_conflicts(vec![], conflicts);
        assert!(!result.clean);
        assert_eq!(result.semantic_conflicts.len(), 1);
    }

    #[test]
    fn semantic_merge_result_to_merge_result_maps_clean() {
        let clean = SemanticMergeResult::clean(vec![]);
        let mr = clean.to_merge_result();
        assert!(mr.clean);
        assert!(mr.conflicts.is_empty());
    }

    #[test]
    fn semantic_merge_result_to_merge_result_maps_dirty() {
        let dirty = SemanticMergeResult::with_semantic_conflicts(
            vec![],
            vec![SemanticConflict::DuplicateDefinition {
                symbol_name: "dup".into(),
                entity_type: EntityType::Function,
                definitions: vec![],
            }],
        );
        let mr = dirty.to_merge_result();
        assert!(!mr.clean);
    }

    #[test]
    fn build_file_conflict_uses_filename_as_symbol() {
        let conflict =
            SemanticMerger::build_file_conflict(Path::new("src/auth/handler.rs"));
        match conflict {
            SemanticConflict::DuplicateDefinition {
                symbol_name,
                entity_type,
                definitions,
            } => {
                assert_eq!(symbol_name, "handler.rs");
                assert_eq!(entity_type, EntityType::File);
                assert_eq!(definitions.len(), 1);
            }
            other => panic!("Expected DuplicateDefinition, got {:?}", other),
        }
    }

    #[test]
    fn build_file_conflict_handles_missing_filename() {
        let conflict = SemanticMerger::build_file_conflict(Path::new(""));
        match conflict {
            SemanticConflict::DuplicateDefinition { symbol_name, .. } => {
                assert!(symbol_name.is_empty());
            }
            other => panic!("Expected DuplicateDefinition, got {:?}", other),
        }
    }

    #[test]
    fn test_semantic_unit_symbol_name_and_path() {
        let unit = super::SemanticUnit::AddedSymbol {
            name: "my_func".into(),
            entity_type: irvin_core::EntityType::Function,
            signature: "fn my_func()".into(),
            file_path: std::path::PathBuf::from("src/lib.rs"),
            line_start: 1,
            line_end: 3,
        };
        assert_eq!(unit.symbol_name(), "my_func");
        assert_eq!(unit.file_path(), std::path::Path::new("src/lib.rs"));

        let renamed = super::SemanticUnit::RenamedSymbol {
            old_name: "old".into(),
            new_name: "new".into(),
            entity_type: irvin_core::EntityType::Function,
            file_path: std::path::PathBuf::from("src/lib.rs"),
        };
        assert_eq!(renamed.symbol_name(), "new");
    }

    #[test]
    fn test_semantic_conflict_display_and_types() {
        let conflict = super::SemanticConflict::OrphanedSymbol {
            symbol_name: "foo".into(),
            removed_in: std::path::PathBuf::from("a.rs"),
            referenced_in: vec![std::path::PathBuf::from("b.rs")],
        };
        assert_eq!(conflict.conflict_type(), "OrphanedSymbol");
        assert_eq!(conflict.symbol_name(), "foo");
        assert!(conflict.to_string().contains("Orphaned symbol 'foo'"));

        let dup = super::SemanticConflict::DuplicateDefinition {
            symbol_name: "bar".into(),
            entity_type: irvin_core::EntityType::Function,
            definitions: vec![std::path::PathBuf::from("a.rs"), std::path::PathBuf::from("b.rs")],
        };
        assert_eq!(dup.conflict_type(), "DuplicateDefinition");
        assert!(dup.to_string().contains("Duplicate"));
    }

    #[test]
    fn test_semantic_merge_result_clean_and_to_merge_result() {
        let clean = super::SemanticMergeResult::clean(vec![]);
        assert!(clean.clean);
        let merge_res = clean.to_merge_result();
        assert!(merge_res.clean);

        let with_conflicts = super::SemanticMergeResult::with_semantic_conflicts(vec![], vec![
            super::SemanticConflict::MissingImport {
                symbol_name: "X".into(),
                required_in: std::path::PathBuf::from("a.rs"),
                imported_from: "b".into(),
            }
        ]);
        assert!(!with_conflicts.clean);
        assert_eq!(with_conflicts.semantic_conflicts.len(), 1);
    }

    #[test]
    fn test_signature_similarity_static() {
        assert_eq!(super::SemanticMerger::signature_similarity_static("", ""), 0.0);
        assert_eq!(super::SemanticMerger::signature_similarity_static("fn a()", "fn a()"), 1.0);
        let sim = super::SemanticMerger::signature_similarity_static("fn a(x: i32)", "fn a(x: i32, y: i32)");
        assert!(sim > 0.0 && sim < 1.0);
    }

    #[test]
    fn test_extract_function_signature() {
        let content = "pub fn my_func(a: i32) -> bool {\n    true\n}\n";
        let sig = super::SemanticMerger::extract_function_signature(content, "my_func");
        assert_eq!(sig, Some("pub fn my_func(a: i32) -> bool {".to_string()));

        let none_sig = super::SemanticMerger::extract_function_signature(content, "other_func");
        assert_eq!(none_sig, None);
    }

    #[test]
    fn test_semantic_graph_operations() {
        let graph = super::SemanticGraph::new();
        graph.add_definition("func_a".into(), std::path::PathBuf::from("a.rs"), irvin_core::EntityType::Function, "fn func_a()".into());
        graph.add_reference("func_a".into(), std::path::PathBuf::from("b.rs"));
        graph.mark_removed("func_b".into(), std::path::PathBuf::from("c.rs"));

        assert!(graph.symbol_definitions.contains_key("func_a"));
        assert!(graph.symbol_references.contains_key("func_a"));
        assert!(graph.removed_symbols.contains_key("func_b"));
    }

    #[test]
    fn test_semantic_conflict_display_orphaned() {
        let conflict = super::SemanticConflict::OrphanedSymbol {
            symbol_name: "old_func".into(),
            removed_in: std::path::PathBuf::from("src/lib.rs"),
            referenced_in: vec![
                std::path::PathBuf::from("src/main.rs"),
                std::path::PathBuf::from("tests/integration.rs"),
            ],
        };
        let display = format!("{}", conflict);
        assert!(display.contains("Orphaned symbol 'old_func'"));
        assert!(display.contains("src/lib.rs"));
        assert!(display.contains("src/main.rs"));
    }

    #[test]
    fn test_semantic_conflict_display_signature_mismatch() {
        let conflict = super::SemanticConflict::SignatureMismatch {
            symbol_name: "process".into(),
            old_signature: "fn process(x: i32)".into(),
            new_signature: "fn process(x: i32, y: i32)".into(),
            defined_in: std::path::PathBuf::from("src/api.rs"),
            callers: vec![std::path::PathBuf::from("src/handler.rs")],
        };
        let display = format!("{}", conflict);
        assert!(display.contains("Signature mismatch"));
        assert!(display.contains("process"));
    }

    #[test]
    fn test_semantic_conflict_display_missing_import() {
        let conflict = super::SemanticConflict::MissingImport {
            symbol_name: "HashMap".into(),
            required_in: std::path::PathBuf::from("src/utils.rs"),
            imported_from: "std::collections".into(),
        };
        let display = format!("{}", conflict);
        assert!(display.contains("Missing import"));
        assert!(display.contains("HashMap"));
        assert!(display.contains("std::collections"));
    }

    #[test]
    fn test_semantic_conflict_display_type_mismatch() {
        let conflict = super::SemanticConflict::TypeMismatch {
            symbol_name: "user_id".into(),
            expected_type: "String".into(),
            actual_type: "i64".into(),
        };
        let display = format!("{}", conflict);
        assert!(display.contains("Type mismatch"));
        assert!(display.contains("String"));
        assert!(display.contains("i64"));
    }

    #[test]
    fn test_semantic_graph_basic_operations() {
        let graph = super::SemanticGraph::new();

        graph.add_definition(
            "my_func".into(),
            std::path::PathBuf::from("src/lib.rs"),
            irvin_core::EntityType::Function,
            "fn my_func()".into(),
        );

        graph.add_reference(
            "my_func".into(),
            std::path::PathBuf::from("src/main.rs"),
        );

        graph.mark_removed(
            "old_func".into(),
            std::path::PathBuf::from("src/legacy.rs"),
        );

        assert!(graph.symbol_definitions.contains_key("my_func"));
        assert!(graph.symbol_references.contains_key("my_func"));
        assert!(graph.removed_symbols.contains_key("old_func"));

        let defs = graph.symbol_definitions.get("my_func").unwrap();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].0, std::path::PathBuf::from("src/lib.rs"));
    }

    #[test]
    fn test_semantic_graph_duplicate_definitions() {
        let graph = super::SemanticGraph::new();

        graph.add_definition(
            "duplicate".into(),
            std::path::PathBuf::from("src/a.rs"),
            irvin_core::EntityType::Function,
            "fn duplicate()".into(),
        );

        graph.add_definition(
            "duplicate".into(),
            std::path::PathBuf::from("src/b.rs"),
            irvin_core::EntityType::Function,
            "fn duplicate()".into(),
        );

        let defs = graph.symbol_definitions.get("duplicate").unwrap();
        assert_eq!(defs.len(), 2);
    }

    #[test]
    fn test_semantic_merger_mark_and_check_resolved() {
        let storage = std::sync::Arc::new(
            irvin_storage::SqliteBackend::new_in_memory().expect("in-memory sqlite")
        );
        let temp_dir = tempfile::tempdir().unwrap();
        let code_graph = std::sync::Arc::new(irvin_graph::CodeGraph::new_sync(
            storage,
            temp_dir.path().to_path_buf(),
            "test-workspace",
        ));
        let merger = super::SemanticMerger::new(code_graph, None, None, None, None).unwrap();

        let conflict = super::SemanticConflict::OrphanedSymbol {
            symbol_name: "test_symbol".into(),
            removed_in: std::path::PathBuf::from("a.rs"),
            referenced_in: vec![],
        };

        assert!(!merger.is_conflict_resolved(&conflict));

        merger.mark_conflict_resolved("swarm-123", "OrphanedSymbol:test_symbol", true);

        assert!(merger.is_conflict_resolved(&conflict));
        assert_eq!(merger.auto_resolved_count(), 1);
    }

    #[test]
    fn test_semantic_merger_auto_resolved_count_increment() {
        let storage = std::sync::Arc::new(
            irvin_storage::SqliteBackend::new_in_memory().expect("in-memory sqlite")
        );
        let temp_dir = tempfile::tempdir().unwrap();
        let code_graph = std::sync::Arc::new(irvin_graph::CodeGraph::new_sync(
            storage,
            temp_dir.path().to_path_buf(),
            "test-workspace",
        ));
        let merger = super::SemanticMerger::new(code_graph, None, None, None, None).unwrap();

        assert_eq!(merger.auto_resolved_count(), 0);

        merger.mark_conflict_resolved("swarm-1", "conflict-1", true);
        assert_eq!(merger.auto_resolved_count(), 1);

        merger.mark_conflict_resolved("swarm-1", "conflict-2", true);
        assert_eq!(merger.auto_resolved_count(), 2);

        // Manual resolution should not increment auto count
        merger.mark_conflict_resolved("swarm-1", "conflict-3", false);
        assert_eq!(merger.auto_resolved_count(), 2);
    }

    #[test]
    fn test_semantic_merge_result_to_merge_result_clean() {
        let changes = vec![crate::types::FileChange {
            path: std::path::PathBuf::from("test.rs"),
            diff: "+line".into(),
            agent_id: "agent-1".into(),
            lines_added: 1,
            lines_removed: 0,
            is_creation: false,
        }];

        let semantic_result = super::SemanticMergeResult::clean(changes.clone());
        let merge_result = semantic_result.to_merge_result();

        assert!(merge_result.clean);
        assert_eq!(merge_result.merged_changes.len(), 1);
        assert!(merge_result.conflicts.is_empty());
    }

    #[test]
    fn test_semantic_merge_result_to_merge_result_with_conflicts() {
        let changes = vec![];
        let conflicts = vec![super::SemanticConflict::OrphanedSymbol {
            symbol_name: "orphan".into(),
            removed_in: std::path::PathBuf::from("a.rs"),
            referenced_in: vec![],
        }];

        let semantic_result = super::SemanticMergeResult::with_semantic_conflicts(changes, conflicts);
        let merge_result = semantic_result.to_merge_result();

        assert!(!merge_result.clean);
        assert!(semantic_result.semantic_conflicts.len() == 1);
    }

    #[test]
    fn test_signature_similarity_static_edge_cases() {
        // Empty signatures
        assert_eq!(super::SemanticMerger::signature_similarity_static("", "fn foo()"), 0.0);
        assert_eq!(super::SemanticMerger::signature_similarity_static("fn bar()", ""), 0.0);

        // Identical signatures
        assert_eq!(
            super::SemanticMerger::signature_similarity_static("fn test(x: i32)", "fn test(x: i32)"),
            1.0
        );

        // Completely different
        let sim = super::SemanticMerger::signature_similarity_static(
            "fn alpha(a: String)",
            "fn beta(b: Vec<u8>)",
        );
        assert!(sim < 0.5);
    }

    #[test]
    fn test_extract_function_signature_variants() {
        let content = "\
    pub fn public_func() -> bool {
        true
    }

    fn private_func(x: i32) {
    }

    def python_style():
        pass

    function javascript_style() {
        return;
    }
    ";

        assert_eq!(
            super::SemanticMerger::extract_function_signature(content, "public_func"),
            Some("pub fn public_func() -> bool {".to_string())
        );

        assert_eq!(
            super::SemanticMerger::extract_function_signature(content, "private_func"),
            Some("fn private_func(x: i32) {".to_string())
        );

        assert_eq!(
            super::SemanticMerger::extract_function_signature(content, "python_style"),
            Some("def python_style():".to_string())
        );

        assert_eq!(
            super::SemanticMerger::extract_function_signature(content, "javascript_style"),
            Some("function javascript_style() {".to_string())
        );

        assert_eq!(
            super::SemanticMerger::extract_function_signature(content, "nonexistent"),
            None
        );
    }

    #[test]
    fn test_compute_unified_diff_semantic_merger() {
        let diff = super::SemanticMerger::compute_unified_diff(
            std::path::Path::new("test.rs"),
            "old\n",
            "new\n",
        );
        assert!(diff.contains("--- a/test.rs"));
        assert!(diff.contains("+++ b/test.rs"));
        assert!(diff.contains("-old"));
        assert!(diff.contains("+new"));
    }
}
