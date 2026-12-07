//! MCP tool surface for the Irvin engine.
//!
//! [`McpTools`] is the dispatcher that turns an MCP `tools/call` request into
//! a call against the right subsystem. Every subsystem the server can expose
//! is optional: the catalog is built at construction time from whatever
//! handles are present in [`McpToolsContext`], and a call into an
//! unconfigured subsystem fails with a clear `Config` error rather than
//! panicking or returning a confusing not-found.
//!
//! # Adding a tool
//!
//! Adding a tool means touching three places: the family module's `catalog`
//! function to declare the input schema, the family module's handler to
//! implement the call, and the `dispatch` match arm here. Argument validation
//! happens once per call inside [`McpTools::dispatch`], before the handler
//! runs, so handlers can assume their arguments match the declared schema.

pub mod engram;
pub mod guardian;
pub mod historian;
pub mod memory;

use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use irvin_core::{IrvinError, Result};
use jsonschema::Validator;

pub use engram::EngramHandle;
pub use guardian::GuardianHandle;
pub use historian::HistorianHandle;
pub use memory::MemoryHandle;

/// Subsystems available to the MCP dispatcher.
///
/// Every field is optional. A subsystem that is not attached is omitted from
/// the catalog, so the client never sees a tool that would fail on its first
/// call. This is the mechanism by which the server surface is scoped: attach
/// the handles the deployment should expose and leave the rest as `None`.
///
/// `workspace_path` is required by any tool that resolves paths inside the
/// project, such as `guardian_validate`. Tools that operate purely on
/// in-memory state or on already-indexed data work without it.
#[derive(Debug, Clone, Default)]
pub struct McpToolsContext {
    /// Root directory that file-resolving tools are confined to. Relative
    /// paths are resolved against it, and absolute paths outside it are
    /// rejected.
    pub workspace_path: Option<PathBuf>,
    /// Long-term memory indexer.
    pub memory: Option<MemoryHandle>,
    /// Engram store, optionally carrying an embedder for semantic recall.
    pub engram: Option<EngramHandle>,
    /// Guardian rule enforcer.
    pub guardian: Option<GuardianHandle>,
    /// Semantic commit history indexer.
    pub historian: Option<HistorianHandle>,
}

/// Dispatcher for MCP tool calls.
///
/// Built from an [`McpToolsContext`], the dispatcher computes two caches on
/// first use: the JSON catalog and the compiled JSON Schema validators for
/// every tool's `inputSchema`. Both are populated lazily through
/// [`OnceLock`], so constructing an `McpTools` is cheap and a server that
/// never receives a tool call never pays for schema compilation.
pub struct McpTools {
    ctx: McpToolsContext,
    catalog: OnceLock<Value>,
    schemas: OnceLock<HashMap<String, Validator>>,
}

impl std::fmt::Debug for McpTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpTools")
            .field("has_workspace", &self.ctx.workspace_path.is_some())
            .field("has_memory", &self.ctx.memory.is_some())
            .field("has_engram", &self.ctx.engram.is_some())
            .field("has_guardian", &self.ctx.guardian.is_some())
            .field("has_historian", &self.ctx.historian.is_some())
            .finish()
    }
}

impl McpTools {
    /// Build a dispatcher from the given context.
    ///
    /// No work is done at construction; the catalog and schema caches are
    /// populated on first use.
    pub fn from_context(ctx: McpToolsContext) -> Self {
        Self {
            ctx,
            catalog: OnceLock::new(),
            schemas: OnceLock::new(),
        }
    }

    /// Borrow the context the dispatcher was built from.
    pub fn context(&self) -> &McpToolsContext {
        &self.ctx
    }

    /// Return the configured workspace root or a config error.
    ///
    /// Tool handlers call this when they need to resolve a path; the error
    /// message names the missing field so the caller can wire it up.
    pub(crate) fn require_workspace(&self) -> Result<&PathBuf> {
        self.ctx
            .workspace_path
            .as_ref()
            .ok_or_else(|| IrvinError::config("MCP workspace_path not configured"))
    }

    /// Assemble the JSON catalog from the attached subsystems.
    ///
    /// A family contributes its tools only when its handle is present, which
    /// is what keeps the client's view of the server honest: if a call would
    /// fail with a config error, the tool is not advertised.
    fn build_catalog(ctx: &McpToolsContext) -> Value {
        let mut tools = Vec::new();
        tools.extend(memory::catalog(ctx.memory.is_some()));
        tools.extend(engram::catalog(ctx.engram.is_some()));
        tools.extend(guardian::catalog(ctx.guardian.is_some()));
        tools.extend(historian::catalog(ctx.historian.is_some()));
        json!(tools)
    }

    /// Validate the arguments and route the call to the right handler.
    ///
    /// Argument validation runs first and short-circuits on the first schema
    /// violation, so a handler only ever sees arguments that match its
    /// declared `inputSchema`. Handlers still perform their own semantic
    /// checks, since JSON Schema cannot express every constraint.
    pub async fn dispatch(&self, name: &str, arguments: &Value) -> Result<Value> {
        self.validate_arguments(name, arguments)?;
        match name {
            "memory_index" => memory::index(self, arguments).await,
            "memory_search" => memory::search(self, arguments).await,
            "memory_list" => memory::list(self, arguments).await,
            "memory_delete" => memory::delete(self, arguments).await,
            "engram_store" => engram::store(self, arguments).await,
            "engram_recall" => engram::recall(self, arguments).await,
            "engram_consolidate" => engram::consolidate(self).await,
            "engram_feedback" => engram::feedback(self, arguments).await,
            "guardian_validate" => guardian::validate(self, arguments).await,
            "guardian_list_rules" => guardian::list_rules(self).await,
            "guardian_add_rule" => guardian::add_rule(self, arguments).await,
            "guardian_remove_rule" => guardian::remove_rule(self, arguments).await,
            "historian_query" => historian::query(self, arguments).await,
            "historian_file_history" => historian::file_history(self, arguments).await,
            "historian_symbol_history" => historian::symbol_history(self, arguments).await,
            unknown => Err(IrvinError::internal(format!("Unknown tool: {}", unknown))),
        }
    }

    /// Return the cached JSON catalog.
    ///
    /// The catalog is computed on the first call and returned by reference
    /// afterwards. Because `McpTools` is immutable once constructed, the
    /// cache is safe to share across threads without further coordination.
    pub fn catalog(&self) -> &Value {
        self.catalog.get_or_init(|| Self::build_catalog(&self.ctx))
    }

    /// Compile the input schemas of every tool in the catalog.
    ///
    /// Each schema gets `additionalProperties: false` injected when it does
    /// not declare the field, so a typo in an argument name produces a clear
    /// validation error instead of being silently ignored. A schema that
    /// fails to compile is skipped with a warning and its tool will accept
    /// any object-shaped arguments, which keeps the server usable even when
    /// a hand-written schema has a bug.
    fn compiled_schemas(&self) -> &HashMap<String, Validator> {
        self.schemas.get_or_init(|| {
            let mut map = HashMap::new();
            if let Some(tools) = self.catalog().as_array() {
                for tool in tools {
                    let name = match tool.get("name").and_then(Value::as_str) {
                        Some(n) => n,
                        None => continue,
                    };
                    let mut schema = match tool.get("inputSchema") {
                        Some(s) if s.is_object() => s.clone(),
                        _ => continue,
                    };
                    if schema.get("additionalProperties").is_none() {
                        if let Some(obj) = schema.as_object_mut() {
                            obj.insert("additionalProperties".to_string(), json!(false));
                        }
                    }
                    match jsonschema::options()
                        .with_draft(jsonschema::Draft::Draft7)
                        .build(&schema)
                    {
                        Ok(validator) => {
                            map.insert(name.to_string(), validator);
                        }
                        Err(e) => {
                            tracing::warn!(
                                tool = name,
                                error = %e,
                                "Tool inputSchema failed to compile; skipping strict validation"
                            );
                        }
                    }
                }
            }
            map
        })
    }

    /// Validate arguments against the tool's input schema.
    ///
    /// Non-object arguments and tools without a compiled schema pass through
    /// unchecked; the schema is the contract, and a missing schema means
    /// there is nothing to enforce. This is deliberate: a tool that fails
    /// schema compilation should still be callable, since the failure is a
    /// bug in the schema and not in the client's request.
    fn validate_arguments(&self, name: &str, arguments: &Value) -> Result<()> {
        if !arguments.is_object() {
            return Ok(());
        }
        let schemas = self.compiled_schemas();
        let Some(validator) = schemas.get(name) else {
            return Ok(());
        };
        if let Some(err) = validator.iter_errors(arguments).next() {
            return Err(IrvinError::validation(format!(
                "Invalid arguments for '{}': {} (at {})",
                name,
                err,
                err.instance_path()
            )));
        }
        Ok(())
    }
}

/// Read a required string argument.
///
/// Returns a validation error naming the parameter when the field is missing
/// or is not a JSON string.
pub(crate) fn require_string<'a>(args: &'a Value, name: &str) -> Result<&'a str> {
    args.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| IrvinError::validation(format!("Missing '{}' parameter", name)))
}

/// Read an optional string argument.
///
/// Returns `None` when the field is absent or is not a JSON string, so a
/// malformed optional field is treated the same as an absent one.
pub(crate) fn optional_string<'a>(args: &'a Value, name: &str) -> Option<&'a str> {
    args.get(name).and_then(Value::as_str)
}

/// Read an optional unsigned integer argument, falling back to `default`.
///
/// Used by tools whose integer fields are not bounded by the schema. Tools
/// with bounded fields should call [`bounded_u64`] instead so out-of-range
/// values produce a clear validation error.
pub(crate) fn optional_u64(args: &Value, name: &str, default: u64) -> u64 {
    args.get(name).and_then(Value::as_u64).unwrap_or(default)
}

/// Borrow a subsystem handle or return a config error.
///
/// The error message names the subsystem so a caller that forgot to wire it
/// up sees exactly which field of [`McpToolsContext`] is missing.
pub(crate) fn require_subsystem<'a, T>(handle: &'a Option<T>, name: &str) -> Result<&'a T> {
    handle
        .as_ref()
        .ok_or_else(|| IrvinError::config(format!("MCP {} subsystem not configured", name)))
}

/// Read an unsigned integer argument and enforce an inclusive range.
///
/// Missing fields fall back to `default`. Present fields outside `[min, max]`
/// produce a validation error that includes the parameter name, the accepted
/// range, and the offending value.
pub(crate) fn bounded_u64(
    args: &Value,
    name: &str,
    default: u64,
    min: u64,
    max: u64,
) -> Result<u64> {
    let raw = args.get(name).and_then(Value::as_u64).unwrap_or(default);
    if raw < min || raw > max {
        return Err(IrvinError::validation(format!(
            "'{}' must be between {} and {} (got {})",
            name, min, max, raw
        )));
    }
    Ok(raw)
}

/// Resolve a user-supplied path against the workspace root.
///
/// Three checks run in order. First the path must be non-empty. Then any
/// component equal to `..` is rejected outright, before any filesystem call,
/// so a traversal attempt cannot influence the result of the canonicalization
/// that follows. Finally the resolved location must stay inside the
/// workspace root once symlinks are followed.
///
/// The path may reference a file that does not exist yet, which is what
/// allows callers to validate the destination of a write before the write
/// happens. The algorithm walks up to the closest existing ancestor,
/// canonicalizes that, and reattaches the remaining tail. The resulting
/// absolute path is what gets compared against the canonical workspace root.
pub(crate) fn resolve_path(tools: &McpTools, path: &str) -> Result<PathBuf> {
    if path.is_empty() {
        return Err(IrvinError::validation("Path must not be empty"));
    }
    let workspace = tools.require_workspace()?;
    let workspace_canonical = workspace.canonicalize().map_err(|e| {
        IrvinError::storage(format!(
            "Workspace root {:?} is not resolvable: {}",
            workspace, e
        ))
    })?;
    let raw = Path::new(path);
    if raw
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(IrvinError::validation(format!(
            "Path traversal not allowed: {}",
            path
        )));
    }
    let candidate = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        workspace_canonical.join(raw)
    };
    let ancestor = candidate
        .ancestors()
        .find(|p| p.exists())
        .ok_or_else(|| IrvinError::validation(format!("Invalid path: {}", path)))?;
    let canonical_ancestor = ancestor
        .canonicalize()
        .map_err(|e| IrvinError::storage(format!("Cannot resolve {:?}: {}", ancestor, e)))?;
    let tail = candidate
        .strip_prefix(ancestor)
        .unwrap_or_else(|_| Path::new(""));
    let resolved = if tail.as_os_str().is_empty() {
        canonical_ancestor
    } else {
        canonical_ancestor.join(tail)
    };
    if !resolved.starts_with(&workspace_canonical) {
        return Err(IrvinError::validation(format!(
            "Path escapes workspace root: {}",
            path
        )));
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests;
