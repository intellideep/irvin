//! Multi-language source code parser that extracts structural entities and
//! their relationships into a normalized node and edge representation.
//!
//! The parser uses tree-sitter grammars for high-precision AST-based extraction
//! across Python, JavaScript, TypeScript, Java, Go, and Rust. When a grammar
//! is unavailable for a given extension or a parse error occurs, the parser
//! falls back to regex-based pattern matching that captures class definitions,
//! function declarations, and import statements with reduced fidelity.
//!
//! Every parse operation produces a file-level node as the root entity, with
//! contains edges linking it to the classes and functions defined within, and
//! imports edges linking it to external module references. Inheritance and
//! method containment relationships are also captured where the grammar
//! provides sufficient structural information.

use irvin_core::{CodeNode, EntityType, IrvinError, RelationType, Result};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tracing::{debug, warn};
use tree_sitter::{Language, Node, Parser, Tree};

/// Directed relationship between two code entities produced during parsing.
///
/// Edges connect a source node to a target node with a typed relation such
/// as containment, import, or inheritance. They are consumed by the CodeGraph
/// to build the petgraph DiGraph structure.
#[derive(Debug, Clone)]
pub struct Edge {
    /// Identifier of the node where the relationship originates.
    pub source: String,
    /// Identifier of the node where the relationship points.
    pub target: String,
    /// Semantic type of the relationship between the two nodes.
    pub relation: RelationType,
}

/// Multi-language code parser that extracts entities and relationships from
/// source files using tree-sitter grammars with a regex fallback strategy.
///
/// The parser maintains a registry of tree-sitter grammars keyed by file
/// extension and a set of regex patterns for languages without grammar
/// support. Each parse call produces a flat list of CodeNode entities and
/// Edge relationships that the CodeGraph consumes to build its directed
/// graph structure.
#[derive(Debug)]
pub struct UniversalCodeParser {
    languages: HashMap<String, Language>,
    regex_patterns: HashMap<String, RegexConfig>,
    tsconfig_cache: std::sync::Mutex<HashMap<PathBuf, HashMap<String, String>>>,
}

/// Regex that matches the opening `<script ...>` tag of a Vue SFC.
fn vue_script_open_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?s)<script((?:\s(?:"[^"]*"|'[^']*'|[^>"'])*)?)>"#)
            .expect("vue script open regex")
    })
}

/// Regex that matches `lang="ts"` inside `<script>` attributes.
fn vue_script_lang_ts_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"lang\s*=\s*["']ts["']"#).expect("vue lang ts regex")
    })
}

/// Regex that extracts the `selector: '...'` value from an Angular decorator.
fn angular_selector_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"selector\s*:\s*['"]([^'"]+)['"]"#)
            .expect("angular selector regex")
    })
}

#[derive(Debug, Clone)]
struct RegexConfig {
    class_pattern: Regex,
    func_pattern: Regex,
    import_pattern: Regex,
}

static LANGUAGES: OnceLock<HashMap<String, Language>> = OnceLock::new();

fn init_languages() -> HashMap<String, Language> {
    let mut languages = HashMap::new();
    languages.insert(".py".to_string(), tree_sitter_python::LANGUAGE.into());
    languages.insert(".js".to_string(), tree_sitter_javascript::LANGUAGE.into());
    languages.insert(".jsx".to_string(), tree_sitter_javascript::LANGUAGE.into());
    languages.insert(
        ".ts".to_string(),
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
    );
    languages.insert(".tsx".to_string(), tree_sitter_typescript::LANGUAGE_TSX.into());
    languages.insert(".java".to_string(), tree_sitter_java::LANGUAGE.into());
    languages.insert(".go".to_string(), tree_sitter_go::LANGUAGE.into());
    languages.insert(".rs".to_string(), tree_sitter_rust::LANGUAGE.into());
    languages
}

impl UniversalCodeParser {
    /// Creates a parser with all supported tree-sitter grammars and regex
    /// fallback patterns registered.
    ///
    /// The grammar set covers Python, JavaScript, JSX, TypeScript, TSX, Java,
    /// Go, and Rust. Regex fallbacks are available for JavaScript, Java, Go,
    /// and Rust when tree-sitter parsing fails or the grammar is unavailable.
    ///
    /// The grammar table is initialized once via a static `OnceLock` so
    /// concurrent parser construction cannot race on tree-sitter language
    /// setup.
    pub fn new() -> Result<Self> {
        let languages = LANGUAGES.get_or_init(init_languages).clone();

        let regex_patterns = Self::init_regex_patterns();

        debug!(
            "UniversalCodeParser initialized with {} languages",
            languages.len()
        );

        Ok(Self {
            languages,
            regex_patterns,
            tsconfig_cache: std::sync::Mutex::new(HashMap::new()),
        })
    }

    /// Computes a truncated SHA-256 hash of the given content, returning the
    /// first sixteen hex characters. Used by the CodeGraph to detect whether
    /// a file has changed since the last indexing pass.
    #[must_use]
    pub fn compute_hash_static(content: &str) -> String {
        Self::compute_hash(content)
    }

    fn compute_hash(content: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        format!("{:x}", hasher.finalize())[..16].to_string()
    }

    /// Loads and caches the `compilerOptions.paths` of `tsconfig.json` for a
    /// workspace root. Memoized per root so the file is not read and parsed
    /// again for every TypeScript file processed.
    fn load_tsconfig_paths_cached(&self, root: &Path) -> HashMap<String, String> {
        if let Ok(guard) = self.tsconfig_cache.lock() {
            if let Some(cached) = guard.get(root) {
                return cached.clone();
            }
        }

        let parsed = Self::parse_tsconfig_paths(root);

        if let Ok(mut guard) = self.tsconfig_cache.lock() {
            guard.insert(root.to_path_buf(), parsed.clone());
        }

        parsed
    }

    /// Pure parse of `tsconfig.json` using `serde_json`. JSONC comments are
    /// stripped before parsing.
    fn parse_tsconfig_paths(root: &Path) -> HashMap<String, String> {
        let mut map = HashMap::new();
        let content = match std::fs::read_to_string(root.join("tsconfig.json")) {
            Ok(c) => c,
            Err(_) => return map,
        };
        let cleaned = Self::strip_json_comments(&content);
        let value: serde_json::Value = match serde_json::from_str(&cleaned) {
            Ok(v) => v,
            Err(_) => return map,
        };
        let paths = match value
            .pointer("/compilerOptions/paths")
            .and_then(|v| v.as_object())
        {
            Some(p) => p,
            None => return map,
        };
        for (key, val) in paths {
            let first = match val
                .as_array()
                .and_then(|a| a.first())
                .and_then(|s| s.as_str())
            {
                Some(s) => s,
                None => continue,
            };
            if key.ends_with('*') {
                let prefix = key.trim_end_matches('*');
                let target = first.replace('*', "");
                let target = target.trim_end_matches('/').to_string();
                map.insert(prefix.trim_end_matches('/').to_string(), target);
            } else {
                map.insert(key.clone(), first.to_string());
            }
        }
        map
    }

    /// Removes `//` and `/* */` comments from JSONC input conservatively,
    /// respecting double-quoted strings.
    fn strip_json_comments(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let bytes = input.as_bytes();
        let mut i = 0;
        let mut in_string = false;
        while i < bytes.len() {
            let c = bytes[i] as char;
            if in_string {
                out.push(c);
                if c == '\\' && i + 1 < bytes.len() {
                    out.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if c == '"' {
                    in_string = false;
                }
                i += 1;
                continue;
            }
            if c == '"' {
                in_string = true;
                out.push(c);
                i += 1;
                continue;
            }
            if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '/' {
                while i < bytes.len() && bytes[i] as char != '\n' {
                    i += 1;
                }
                continue;
            }
            if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '*' {
                i += 2;
                while i + 1 < bytes.len()
                    && !(bytes[i] as char == '*' && bytes[i + 1] as char == '/')
                {
                    i += 1;
                }
                i += 2;
                continue;
            }
            out.push(c);
            i += 1;
        }
        out
    }



    fn hook_name_of(node: &Node, source: &str) -> Option<String> {
        let callee = node.child_by_field_name("function")?;
        let text = match callee.kind() {
            "identifier" => Self::node_text(&callee, source).to_string(),
            "member_expression" => {
                let obj = callee.child_by_field_name("object")?;
                if obj.kind() != "identifier" {
                    return None;
                }
                let prop = callee.child_by_field_name("property")?;
                format!(
                    "{}.{}",
                    Self::node_text(&obj, source),
                    Self::node_text(&prop, source)
                )
            }
            _ => return None,
        };
        let last = text.rsplit('.').next().unwrap_or("");
        let base = last.trim_start_matches('_');
        if base.starts_with("use")
            && base.chars().nth(3).map_or(false, |c| c.is_ascii_uppercase())
        {
            Some(text)
        } else {
            None
        }
    }

    fn extract_js_hook_calls(
        &self,
        func_id: &str,
        body: &Node,
        source: &str,
        file_path_str: &str,
        line: usize,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        Self::traverse_tree(body, source, &mut |n: &Node, src: &str| {
            if n.kind() != "call_expression" {
                return;
            }
            let hook = match Self::hook_name_of(n, src) {
                Some(h) => h,
                None => return,
            };
            let hook_id = format!("func:{}:{}", file_path_str, hook);
            nodes.push(CodeNode {
                id: hook_id.clone(),
                entity_type: EntityType::Function,
                name: hook.clone(),
                file_path: file_path_str.to_string(),
                signature: format!("{}()", hook),
                content_hash: String::new(),
                line_start: line,
                line_end: line,
                lsp_data: None,
            });
            edges.push(Edge {
                source: func_id.to_string(),
                target: hook_id,
                relation: RelationType::Calls,
            });
        });
    }

    fn extract_jsx_edges(
        &self,
        component_id: &str,
        body: &Node,
        source: &str,
        name_index: &HashMap<&str, &str>,
        edges: &mut Vec<Edge>,
    ) {
        Self::traverse_tree(body, source, &mut |n: &Node, src: &str| {
            if n.kind() != "jsx_element" && n.kind() != "jsx_self_closing_element" {
                return;
            }

            let tag_node = match n.kind() {
                "jsx_element" => match n.child_by_field_name("open_tag") {
                    Some(t) => t,
                    None => return,
                },
                "jsx_self_closing_element" => n.clone(),
                _ => return,
            };

            let name_node = match tag_node.child_by_field_name("name") {
                Some(t) => t,
                None => return,
            };
            let tag_name = Self::node_text(&name_node, src);
            if tag_name.is_empty() || !tag_name.starts_with(char::is_uppercase) {
                return;
            }

            if let Some(comp_id) = name_index.get(tag_name) {
                edges.push(Edge {
                    source: component_id.to_string(),
                    target: (*comp_id).to_string(),
                    relation: RelationType::Calls,
                });
            }

            let mut cur = tag_node.walk();
            for attr in tag_node.children(&mut cur) {
                if attr.kind() != "jsx_attribute" {
                    continue;
                }
                let value = match attr.child_by_field_name("value") {
                    Some(v) => v,
                    None => continue,
                };
                if value.kind() != "jsx_expression" {
                    continue;
                }
                let mut vcur = value.walk();
                for inner in value.children(&mut vcur) {
                    if inner.kind() != "identifier" {
                        continue;
                    }
                    let ident = Self::node_text(&inner, src);
                    if ident.starts_with(char::is_lowercase) {
                        if let Some(fid) = name_index.get(ident) {
                            edges.push(Edge {
                                source: component_id.to_string(),
                                target: (*fid).to_string(),
                                relation: RelationType::Calls,
                            });
                        }
                    }
                }
            }
        });
    }

    fn node_text<'a>(node: &Node, source: &'a str) -> &'a str {
        &source[node.start_byte()..node.end_byte()]
    }

    fn extract_name<'a>(node: &Node, source: &'a str) -> Option<&'a str> {
        node.child_by_field_name("name")
            .map(|name_node| Self::node_text(&name_node, source))
    }

    fn traverse_tree<F>(root: &Node, source: &str, visitor: &mut F)
    where
        F: FnMut(&Node, &str),
    {
        let mut stack: Vec<Node> = vec![root.clone()];
        while let Some(node) = stack.pop() {
            visitor(&node, source);
            let mut cursor = node.walk();
            let children: Vec<Node> = node.children(&mut cursor).collect();
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
    }

    fn init_regex_patterns() -> HashMap<String, RegexConfig> {
        let mut patterns = HashMap::new();

        if let Ok(class_pattern) = Regex::new(r"\bclass\s+([a-zA-Z_]\w*)\b") {
            if let Ok(func_pattern) =
                Regex::new(r"\b(?:function|async\s+function)\s+([a-zA-Z_]\w*)\s*\(")
            {
                if let Ok(import_pattern) =
                    Regex::new(r#"\b(?:import|require)\s+.*?["'](.+?)["']"#)
                {
                    patterns.insert(
                        ".js".to_string(),
                        RegexConfig {
                            class_pattern,
                            func_pattern,
                            import_pattern,
                        },
                    );
                }
            }
        }

        if let Ok(class_pattern) =
            Regex::new(r"\b(?:public\s+)?(?:abstract\s+)?class\s+([a-zA-Z_]\w*)\b")
        {
            if let Ok(func_pattern) = Regex::new(
                r"\b(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+([a-zA-Z_]\w*)\s*\([^)]*\)\s*(?:throws\s+[\w\s,]+)?\s*\{",
            ) {
                if let Ok(import_pattern) = Regex::new(r"\bimport\s+([a-zA-Z0-9_.]+);") {
                    patterns.insert(
                        ".java".to_string(),
                        RegexConfig {
                            class_pattern,
                            func_pattern,
                            import_pattern,
                        },
                    );
                }
            }
        }

        if let Ok(class_pattern) = Regex::new(r"\bclass\s+([a-zA-Z_]\w*)\s*[\(:]") {
            if let Ok(func_pattern) =
                Regex::new(r"\b(?:async\s+)?def\s+([a-zA-Z_]\w*)\s*\(")
            {
                if let Ok(import_pattern) =
                    Regex::new(r#"(?:^|\s)(?:import|from)\s+([a-zA-Z0-9_.]+)"#)
                {
                    patterns.insert(
                        ".py".to_string(),
                        RegexConfig {
                            class_pattern,
                            func_pattern,
                            import_pattern,
                        },
                    );
                }
            }
        }

        if let Ok(class_pattern) = Regex::new(r"\btype\s+([a-zA-Z_]\w*)\s+struct\b") {
            if let Ok(func_pattern) =
                Regex::new(r"\bfunc\s+(?:\([^)]+\)\s+)?([a-zA-Z_]\w*)\s*\(")
            {
                if let Ok(import_pattern) =
                    Regex::new(r#"\bimport\s+(?:"([^"]+)"|\(\s*"([^"]+)"\s*\))"#)
                {
                    patterns.insert(
                        ".go".to_string(),
                        RegexConfig {
                            class_pattern,
                            func_pattern,
                            import_pattern,
                        },
                    );
                }
            }
        }

        if let Ok(class_pattern) = Regex::new(r"\b(?:pub\s+)?struct\s+([a-zA-Z_]\w*)\b") {
            if let Ok(func_pattern) =
                Regex::new(r"\b(?:pub\s+)?(?:async\s+)?fn\s+([a-zA-Z_]\w*)\s*\(")
            {
                if let Ok(import_pattern) = Regex::new(r"\buse\s+([a-zA-Z0-9_:]+);") {
                    patterns.insert(
                        ".rs".to_string(),
                        RegexConfig {
                            class_pattern,
                            func_pattern,
                            import_pattern,
                        },
                    );
                }
            }
        }

        // Vue SFC: reuse the JavaScript patterns for the regex fallback.
        if let Ok(class_pattern) = Regex::new(r"\bclass\s+([a-zA-Z_]\w*)\b") {
            if let Ok(func_pattern) =
                Regex::new(r"\b(?:function|async\s+function)\s+([a-zA-Z_]\w*)\s*\(")
            {
                if let Ok(import_pattern) =
                    Regex::new(r#"\b(?:import|require)\s+.*?["'](.+?)["']"#)
                {
                    patterns.insert(
                        ".vue".to_string(),
                        RegexConfig {
                            class_pattern,
                            func_pattern,
                            import_pattern,
                        },
                    );
                }
            }
        }

        patterns
    }

    /// Parses a source file and returns the extracted entities and their
    /// relationships.
    ///
    /// The file extension determines which tree-sitter grammar is used. If
    /// the grammar is unavailable or parsing fails, the method falls back to
    /// regex-based extraction for supported languages. The returned node list
    /// always begins with a file-level node whose identifier follows the
    /// format file:path. Edges encode containment, import, and inheritance
    /// relationships between the extracted entities.
    pub fn parse(
        &self,
        file_path: &Path,
        source_code: &str,
    ) -> Result<(Vec<CodeNode>, Vec<Edge>)> {
        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{}", e.to_lowercase()))
            .unwrap_or_default();

        // --- Vue SFC: pre-process the <script> block ---
        if ext == ".vue" {
            let file_id = format!("file:{}", file_path.display());
            let content_hash = Self::compute_hash(source_code);

            let file_node = CodeNode {
                id: file_id.clone(),
                entity_type: EntityType::File,
                name: file_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string(),
                file_path: file_path.display().to_string(),
                signature: String::new(),
                content_hash,
                line_start: 1,
                line_end: source_code.lines().count(),
                lsp_data: None,
            };

            let mut nodes = vec![file_node];
            let mut edges = Vec::new();

            let (vue_nodes, vue_edges) = self.parse_vue(file_path, source_code, &file_id)?;
            nodes.extend(vue_nodes);
            edges.extend(vue_edges);
            debug!(
                "Parsed {} as Vue SFC: {} nodes, {} edges",
                file_path.display(),
                nodes.len(),
                edges.len()
            );
            return Ok((nodes, edges));
        }
        // --- End Vue SFC ---

        self.parse_impl(file_path, source_code)
    }

    fn parse_impl(
        &self,
        file_path: &Path,
        source_code: &str,
    ) -> Result<(Vec<CodeNode>, Vec<Edge>)> {
        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{}", e.to_lowercase()))
            .unwrap_or_default();

        let file_id = format!("file:{}", file_path.display());
        let content_hash = Self::compute_hash(source_code);

        let file_node = CodeNode {
            id: file_id.clone(),
            entity_type: EntityType::File,
            name: file_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string(),
            file_path: file_path.display().to_string(),
            signature: String::new(),
            content_hash,
            line_start: 1,
            line_end: source_code.lines().count(),
            lsp_data: None,
        };

        let mut nodes = vec![file_node];
        let mut edges = Vec::new();

        if let Some(language) = self.languages.get(&ext) {
            match self.parse_with_tree_sitter(file_path, source_code, language, &file_id) {
                Ok((ts_nodes, ts_edges)) => {
                    nodes.extend(ts_nodes);
                    edges.extend(ts_edges);
                    if matches!(ext.as_str(), ".js" | ".jsx" | ".ts" | ".tsx") {
                        self.apply_cross_file_resolution(file_path, &mut nodes, &mut edges);
                    }
                    debug!(
                        "Parsed {} with tree-sitter: {} nodes, {} edges",
                        file_path.display(),
                        nodes.len(),
                        edges.len()
                    );
                    return Ok((nodes, edges));
                }
                Err(e) => {
                    warn!(
                        "Tree-sitter parsing failed for {}: {}. Falling back to regex.",
                        file_path.display(),
                        e
                    );
                }
            }
        }

        let (regex_nodes, regex_edges) =
            self.parse_with_regex(file_path, source_code, &ext, &file_id)?;
        nodes.extend(regex_nodes);
        edges.extend(regex_edges);

        debug!(
            "Parsed {} with regex fallback: {} nodes, {} edges",
            file_path.display(),
            nodes.len(),
            edges.len()
        );

        Ok((nodes, edges))
    }

    /// Best-effort workspace root for import resolution: the nearest ancestor
    /// directory containing `tsconfig.json`, otherwise the file's parent.
    fn workspace_root(file_path: &Path) -> PathBuf {
        let mut cur = file_path.parent();
        while let Some(dir) = cur {
            if dir.join("tsconfig.json").exists() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
        file_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    }

    /// Rewrites relative import nodes so they point at the resolved target
    /// file id (`file:<canonical path>`), keeping edges consistent with the
    /// rewritten ids. Aliased imports are resolved through cached
    /// `tsconfig.json` paths when available.
    fn apply_cross_file_resolution(
        &self,
        file_path: &Path,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let root = Self::workspace_root(file_path);
        let aliases = self.load_tsconfig_paths_cached(&root);
        let mut changed_ids: HashMap<String, String> = HashMap::new();

        for node in nodes.iter_mut() {
            if node.entity_type != EntityType::Import {
                continue;
            }
            let module_name = node.name.clone();
            let resolved = if module_name.starts_with('.') {
                let base = file_path.parent().unwrap_or(Path::new("."));
                let joined = base.join(&module_name);
                let path = if joined.exists() {
                    Some(joined.clone())
                } else {
                    ["ts", "tsx", "js", "jsx"]
                        .iter()
                        .map(|e| joined.with_extension(e))
                        .find(|p| p.exists())
                };
                path.and_then(|p| p.canonicalize().ok())
            } else {
                let mut best_prefix: usize = 0;
                let mut matched: Option<&String> = None;
                for (prefix, target) in &aliases {
                    if module_name.starts_with(prefix.as_str())
                        && prefix.len() > best_prefix
                    {
                        best_prefix = prefix.len();
                        matched = Some(target);
                    }
                }
                matched.and_then(|target| {
                    let rest = &module_name[best_prefix..];
                    let rest = rest.strip_prefix('/').unwrap_or(rest);
                    let base = PathBuf::from(target);
                    let joined = if base.is_absolute() {
                        base.join(rest)
                    } else {
                        root.join(base).join(rest)
                    };
                    let path = if joined.exists() {
                        Some(joined.clone())
                    } else {
                        ["ts", "tsx", "js", "jsx"]
                            .iter()
                            .map(|e| joined.with_extension(e))
                            .find(|p| p.exists())
                    };
                    path.and_then(|p| p.canonicalize().ok())
                })
            };

            if let Some(path) = resolved {
                let new_id = format!("file:{}", path.display());
                if new_id != node.id {
                    changed_ids.insert(node.id.clone(), new_id.clone());
                    node.id = new_id;
                }
            }
        }

        if !changed_ids.is_empty() {
            for edge in edges.iter_mut() {
                if let Some(new_id) = changed_ids.get(&edge.target) {
                    edge.target = new_id.clone();
                }
            }
        }
    }

    /// Parses a source code string directly using the tree-sitter grammar
    /// for the specified language identifier.
    ///
    /// The language parameter accepts either a bare name such as rs or py, or
    /// a dotted extension such as .rs. Returns the raw tree-sitter Tree for
    /// callers that need direct AST access, such as the semantic merger in
    /// the swarm crate.
    pub fn parse_string(&self, content: &str, language: &str) -> Result<Tree, IrvinError> {
        let lang = self
            .languages
            .get(&format!(".{}", language))
            .or_else(|| self.languages.get(language))
            .ok_or_else(|| IrvinError::config(format!("Unsupported language: {}", language)))?;

        let mut parser = Parser::new();
        parser
            .set_language(lang)
            .map_err(|e| IrvinError::parse(format!("Failed to set language: {}", e)))?;

        parser
            .parse(content, None)
            .ok_or_else(|| IrvinError::parse("Failed to parse source code".to_string()))
    }

    fn extract_vue_blocks(source: &str) -> Option<(Option<(String, usize, bool)>, Option<(String, usize)>)> {
        let script_block = {
            let caps = vue_script_open_re().captures(source)?;
            let full_match = caps.get(0)?;
            let attrs = caps.get(1).map_or("", |m| m.as_str());
            let content_start = full_match.end();
            let offset = source[..content_start].matches('\n').count();
            let close_pos = source[content_start..].find("</script>")?;
            let script_body = source[content_start..content_start + close_pos].to_string();
            let is_ts = vue_script_lang_ts_re().is_match(attrs);
            Some((script_body, offset, is_ts))
        };

        let template_block = {
            let template_open_re = Regex::new(r#"(?s)<template((?:\s(?:"[^"]*"|'[^']*'|[^>"'])*)?)>"#).ok()?;
            if let Some(caps) = template_open_re.captures(source) {
                if let Some(full_match) = caps.get(0) {
                    let content_start = full_match.end();
                    let offset = source[..content_start].matches('\n').count();
                    if let Some(close_pos) = source[content_start..].find("</template>") {
                        let template_body = source[content_start..content_start + close_pos].to_string();
                        Some((template_body, offset))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        Some((script_block, template_block))
    }

    /// Parses a Vue SFC file by extracting the `<script>` block and delegating
    /// to the tree-sitter JavaScript or TypeScript grammar. Line offsets are
    /// adjusted so positions match the original `.vue` file.
    fn parse_vue(
        &self,
        file_path: &Path,
        source_code: &str,
        file_id: &str,
    ) -> Result<(Vec<CodeNode>, Vec<Edge>)> {
        let (script_opt, template_opt) = match Self::extract_vue_blocks(source_code) {
            Some(v) => v,
            None => return Ok((Vec::new(), Vec::new())),
        };

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let fp = file_path.display().to_string();

        if let Some((script, line_offset, is_ts)) = script_opt {
            let language: Language = if is_ts {
                tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
            } else {
                tree_sitter_javascript::LANGUAGE.into()
            };

            let mut parser = Parser::new();
            parser
                .set_language(&language)
                .map_err(|e| IrvinError::parse(format!("Vue script language error: {}", e)))?;

            let tree = parser
                .parse(&script, None)
                .ok_or_else(|| IrvinError::parse("Failed to parse Vue script block".to_string()))?;

            self.extract_js_nodes(&tree, &script, file_id, &fp, &mut nodes, &mut edges);

            self.extract_vue_macro_calls(&tree, &script, file_id, &fp, &mut nodes, &mut edges);

            for node in &mut nodes {
                node.line_start += line_offset;
                node.line_end += line_offset;
            }
        }

        if let Some((template, _template_offset)) = template_opt {
            self.extract_vue_template_edges(file_id, &template, &mut nodes, &mut edges);
        }

        Ok((nodes, edges))
    }

    fn extract_vue_macro_calls(
        &self,
        tree: &Tree,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let vue_macros = [
            "defineProps",
            "defineEmits",
            "defineExpose",
            "defineOptions",
            "withDefaults",
            "ref",
            "reactive",
            "computed",
            "watch",
            "watchEffect",
            "onMounted",
            "onUnmounted",
            "onBeforeMount",
            "onBeforeUnmount",
            "onUpdated",
            "onBeforeUpdate",
            "onActivated",
            "onDeactivated",
            "onErrorCaptured",
            "provide",
            "inject",
        ];

        Self::traverse_tree(&tree.root_node(), source, &mut |node: &Node, src: &str| {
            if node.kind() != "call_expression" {
                return;
            }

            let callee = match node.child_by_field_name("function") {
                Some(c) => c,
                None => return,
            };

            let macro_name = match callee.kind() {
                "identifier" => Self::node_text(&callee, src),
                _ => return,
            };

            if !vue_macros.contains(&macro_name) {
                return;
            }

            let mut caller_id = file_id.to_string();
            let mut parent = node.parent();
            while let Some(p) = parent {
                if p.kind() == "function_declaration" {
                    if let Some(func_name) = Self::extract_name(&p, src) {
                        caller_id = format!("func:{}:{}", file_id, func_name);
                    }
                    break;
                }
                parent = p.parent();
            }

            let macro_id = format!("func:{}:{}", file_id, macro_name);

            if !nodes.iter().any(|n| n.id == macro_id) {
                nodes.push(CodeNode {
                    id: macro_id.clone(),
                    entity_type: EntityType::Function,
                    name: macro_name.to_string(),
                    file_path: file_path_str.to_string(),
                    signature: format!("{}()", macro_name),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
            }

            edges.push(Edge {
                source: caller_id,
                target: macro_id,
                relation: RelationType::Calls,
            });
        });
    }

    fn extract_vue_template_edges(
        &self,
        file_id: &str,
        template: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let component_re = Regex::new(r"<([A-Z][a-zA-Z0-9]*)(?:\s|>|/)").unwrap();

        let mut seen_components: HashSet<String> = HashSet::new();

        for cap in component_re.captures_iter(template) {
            if let Some(component_match) = cap.get(1) {
                let component_name = component_match.as_str();

                if !seen_components.insert(component_name.to_string()) {
                    continue;
                }

                let component_id = format!("class:{}:{}", file_id, component_name);
                if !nodes.iter().any(|n| n.id == component_id) {
                    nodes.push(CodeNode {
                        id: component_id.clone(),
                        entity_type: EntityType::Class,
                        name: component_name.to_string(),
                        file_path: String::new(),
                        signature: format!("component {}", component_name),
                        content_hash: String::new(),
                        line_start: 0,
                        line_end: 0,
                        lsp_data: None,
                    });
                }

                edges.push(Edge {
                    source: file_id.to_string(),
                    target: component_id,
                    relation: RelationType::Calls,
                });
            }
        }
    }

    fn parse_with_tree_sitter(
        &self,
        file_path: &Path,
        source_code: &str,
        language: &Language,
        file_id: &str,
    ) -> Result<(Vec<CodeNode>, Vec<Edge>)> {
        let mut parser = Parser::new();
        parser
            .set_language(language)
            .map_err(|e| IrvinError::parse(format!("Failed to set language: {}", e)))?;

        let tree = parser
            .parse(source_code, None)
            .ok_or_else(|| IrvinError::parse("Failed to parse source code"))?;

        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{}", e.to_lowercase()))
            .unwrap_or_default();

        let fp = file_path.display().to_string();

        match ext.as_str() {
            ".py" => {
                self.extract_python_nodes(&tree, source_code, file_id, &fp, &mut nodes, &mut edges)
            }
            ".js" | ".jsx" | ".ts" | ".tsx" => {
                self.extract_js_nodes(&tree, source_code, file_id, &fp, &mut nodes, &mut edges)
            }
            ".java" => {
                self.extract_java_nodes(&tree, source_code, file_id, &fp, &mut nodes, &mut edges)
            }
            ".go" => self.extract_go_nodes(&tree, source_code, file_id, &fp, &mut nodes, &mut edges),
            ".rs" => {
                self.extract_rust_nodes(&tree, source_code, file_id, &fp, &mut nodes, &mut edges)
            }
            _ => {}
        }

        Ok((nodes, edges))
    }

    fn extract_python_nodes(
        &self,
        tree: &Tree,
        source_code: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let root = tree.root_node();

        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            match node.kind() {
                "import_statement" => {
                    self.extract_python_import(node, source, file_id, file_path_str, nodes, edges);
                }
                "import_from_statement" => {
                    self.extract_python_from_import(node, source, file_id, file_path_str, nodes, edges);
                }
                "class_definition" => {
                    self.extract_python_class(node, source, file_id, file_path_str, nodes, edges);
                }
                "function_definition" => {
                    if node.parent().is_some_and(|p| p.kind() == "module") {
                        self.extract_python_function(node, source, file_id, file_path_str, None, nodes, edges);
                    }
                }
                "decorated_definition" => {
                    if let Some(definition) = node.child(1) {
                        match definition.kind() {
                            "class_definition" => {
                                self.extract_python_class(
                                    &definition, source, file_id, file_path_str, nodes, edges,
                                );
                            }
                            "function_definition" => {
                                if node.parent().is_some_and(|p| p.kind() == "module") {
                                    self.extract_python_function(
                                        &definition, source, file_id, file_path_str, None, nodes, edges,
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        });

        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            if node.kind() == "class_definition" {
                if let Some(class_name) = Self::extract_name(node, source) {
                    if let Some(body) = node.child_by_field_name("body") {
                        let mut cursor = body.walk();
                        for child in body.children(&mut cursor) {
                            match child.kind() {
                                "function_definition" => {
                                    self.extract_python_function(
                                        &child,
                                        source,
                                        file_id,
                                        file_path_str,
                                        Some(class_name),
                                        nodes,
                                        edges,
                                    );
                                }
                                "decorated_definition" => {
                                    if let Some(func_def) = child.child(1) {
                                        if func_def.kind() == "function_definition" {
                                            self.extract_python_function(
                                                &func_def,
                                                source,
                                                file_id,
                                                file_path_str,
                                                Some(class_name),
                                                nodes,
                                                edges,
                                            );
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        });

        let mut seen_edges: HashSet<(String, String)> = HashSet::new();
        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            if node.kind() != "call" {
                return;
            }
            let callee = match node.child_by_field_name("function") {
                Some(c) => c,
                None => return,
            };
            let call_name = match callee.kind() {
                "identifier" => Self::node_text(&callee, source).to_string(),
                "attribute" => {
                    let attr = callee.child_by_field_name("attribute");
                    let obj = callee.child_by_field_name("object");
                    match (obj, attr) {
                        (Some(o), Some(a)) => format!(
                            "{}.{}",
                            Self::node_text(&o, source),
                            Self::node_text(&a, source)
                        ),
                        _ => return,
                    }
                }
                _ => return,
            };

            let mut parent = node.parent();
            let mut caller_id = file_id.to_string();
            let mut caller_class: Option<String> = None;
            while let Some(p) = parent {
                if p.kind() == "function_definition" {
                    let func_name = Self::extract_name(&p, source).unwrap_or("");

                    let mut class_node = p.parent();
                    while let Some(current) = class_node {
                        if current.kind() == "class_definition" {
                            break;
                        }
                        class_node = current.parent();
                    }

                    let class_name = class_node.and_then(|c| Self::extract_name(&c, source));
                    let full_name = if let Some(cls) = class_name {
                        caller_class = Some(cls.to_string());
                        format!("{}.{}", cls, func_name)
                    } else {
                        func_name.to_string()
                    };
                    caller_id = format!("func:{}:{}", file_id, full_name);
                    break;
                }
                parent = p.parent();
            }

            let simple_name = call_name.split('.').last().unwrap_or(&call_name);
            let target_node = nodes.iter().find(|n| {
                if n.entity_type != EntityType::Function {
                    return false;
                }
                if n.id == caller_id {
                    return false;
                }

                if call_name.starts_with("self.") || call_name.starts_with("cls.") {
                    if let Some(ref class_name) = caller_class {
                        let method_id = format!("func:{}:{}.{}", file_id, class_name, simple_name);
                        if n.id == method_id {
                            return true;
                        }
                    }

                    if call_name.matches('.').count() > 1 {
                        if n.name == simple_name || n.name.ends_with(&format!(".{}", simple_name)) {
                            return true;
                        }
                    }
                }

                if !call_name.contains('.') && n.name == call_name {
                    return true;
                }

                if call_name.contains('.') && n.name == call_name {
                    return true;
                }

                false
            });

            let (target_id, entity_type, target_file_path) = if let Some(target) = target_node {
                (target.id.clone(), EntityType::Function, target.file_path.clone())
            } else {
                (format!("external:{}", call_name), EntityType::External, file_path_str.to_string())
            };

            if !seen_edges.insert((caller_id.clone(), target_id.clone())) {
                return;
            }

            if !nodes.iter().any(|n| n.id == target_id) {
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type,
                    name: call_name.clone(),
                    file_path: target_file_path,
                    signature: format!("{}()", call_name),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
            }

            edges.push(Edge {
                source: caller_id,
                target: target_id,
                relation: RelationType::Calls,
            });
        });
    }

    fn extract_python_import(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "dotted_name" || child.kind() == "aliased_import" {
                let name_node = if child.kind() == "aliased_import" {
                    child.child(0)
                } else {
                    Some(child)
                };
                if let Some(name_node) = name_node {
                    let module_name = Self::node_text(&name_node, source);
                    let target_id = format!("import:{}", module_name);
                    nodes.push(CodeNode {
                        id: target_id.clone(),
                        entity_type: EntityType::Import,
                        name: module_name.to_string(),
                        file_path: file_path_str.to_string(),
                        signature: text.to_string(),
                        content_hash: String::new(),
                        line_start: node.start_position().row + 1,
                        line_end: node.end_position().row + 1,
                        lsp_data: None,
                    });
                    edges.push(Edge {
                        source: file_id.to_string(),
                        target: target_id,
                        relation: RelationType::Imports,
                    });
                }
            }
        }
    }

    fn extract_python_from_import(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);
        if let Some(module_name_node) = node.child_by_field_name("module_name") {
            let module_name = Self::node_text(&module_name_node, source);
            let target_id = format!("import:{}", module_name);
            nodes.push(CodeNode {
                id: target_id.clone(),
                entity_type: EntityType::Import,
                name: module_name.to_string(),
                file_path: file_path_str.to_string(),
                signature: text.to_string(),
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
            edges.push(Edge {
                source: file_id.to_string(),
                target: target_id,
                relation: RelationType::Imports,
            });
        }
    }

    fn extract_python_class(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(class_name) = Self::extract_name(node, source) {
            let class_id = format!("class:{}:{}", file_id, class_name);
            let mut signature = format!("class {}", class_name);

            if let Some(superclasses) = node.child_by_field_name("superclasses") {
                let bases_text = Self::node_text(&superclasses, source);
                signature.push_str(bases_text);

                let mut cursor = superclasses.walk();
                for child in superclasses.children(&mut cursor) {
                    if child.kind() == "identifier" || child.kind() == "attribute" {
                        let base_name = Self::node_text(&child, source);
                        let base_id = format!("class:{}", base_name);
                        edges.push(Edge {
                            source: class_id.clone(),
                            target: base_id,
                            relation: RelationType::Inherits,
                        });
                    }
                }
            }

            nodes.push(CodeNode {
                id: class_id.clone(),
                entity_type: EntityType::Class,
                name: class_name.to_string(),
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
            edges.push(Edge {
                source: file_id.to_string(),
                target: class_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn extract_python_function(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        class_name: Option<&str>,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(func_name) = Self::extract_name(node, source) {
            let full_name = if let Some(cls) = class_name {
                format!("{}.{}", cls, func_name)
            } else {
                func_name.to_string()
            };
            let func_id = format!("func:{}:{}", file_id, full_name);

            let mut signature = format!("def {}(", func_name);
            if let Some(params) = node.child_by_field_name("parameters") {
                let params_text = Self::node_text(&params, source);
                signature.push_str(params_text);
            }
            signature.push(')');

            if let Some(return_type) = node.child_by_field_name("return_type") {
                let ret_text = Self::node_text(&return_type, source);
                signature.push_str(&format!(" -> {}", ret_text));
            }

            nodes.push(CodeNode {
                id: func_id.clone(),
                entity_type: EntityType::Function,
                name: full_name,
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });

            let parent_id = if let Some(cls) = class_name {
                format!("class:{}:{}", file_id, cls)
            } else {
                file_id.to_string()
            };
            edges.push(Edge {
                source: parent_id,
                target: func_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn relation_str(r: RelationType) -> &'static str {
        match r {
            RelationType::Contains => "contains",
            RelationType::Inherits => "inherits",
            RelationType::Calls => "calls",
            RelationType::Imports => "imports",
        }
    }

    fn extract_ts_named_entity(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        kind_label: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let name = match Self::extract_name(node, source) {
            Some(n) => n,
            None => return,
        };
        let id = format!("class:{}:{}", file_id, name);
        nodes.push(CodeNode {
            id: id.clone(),
            entity_type: EntityType::Class,
            name: name.to_string(),
            file_path: file_path_str.to_string(),
            signature: format!("{} {}", kind_label, name),
            content_hash: String::new(),
            line_start: node.start_position().row + 1,
            line_end: node.end_position().row + 1,
            lsp_data: None,
        });
        edges.push(Edge {
            source: file_id.to_string(),
            target: id,
            relation: RelationType::Contains,
        });
    }

    fn extract_js_export_statement(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let has_source = node.child_by_field_name("source").is_some();
        let mut exports_binding = false;
        {
            let mut c = node.walk();
            for child in node.children(&mut c) {
                if matches!(
                    child.kind(),
                    "class_declaration"
                        | "function_declaration"
                        | "lexical_declaration"
                        | "variable_declaration"
                        | "interface_declaration"
                        | "enum_declaration"
                        | "type_alias_declaration"
                ) {
                    exports_binding = true;
                    break;
                }
            }
        }
        if has_source && !exports_binding {
            self.extract_js_reexports(
                node, source, file_id, file_path_str, nodes, edges,
            );
        }
    }

    fn extract_js_var_decl(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "variable_declarator" {
                if let Some(value) = child.child_by_field_name("value") {
                    match value.kind() {
                        "function_expression" | "arrow_function" => {
                            if let Some(name_node) = child.child_by_field_name("name") {
                                let func_name = Self::node_text(&name_node, source);
                                let func_id = format!("func:{}:{}", file_id, func_name);
                                let signature = match value.kind() {
                                    "arrow_function" => {
                                        let params_sig = value
                                            .child_by_field_name("parameters")
                                            .map(|p| Self::node_text(&p, source))
                                            .unwrap_or("()");
                                        format!("const {} = {} =>", func_name, params_sig)
                                    }
                                    _ => format!("const {} = function()", func_name),
                                };
                                nodes.push(CodeNode {
                                    id: func_id.clone(),
                                    entity_type: EntityType::Function,
                                    name: func_name.to_string(),
                                    file_path: file_path_str.to_string(),
                                    signature,
                                    content_hash: String::new(),
                                    line_start: node.start_position().row + 1,
                                    line_end: node.end_position().row + 1,
                                    lsp_data: None,
                                });
                                edges.push(Edge {
                                    source: file_id.to_string(),
                                    target: func_id,
                                    relation: RelationType::Contains,
                                });
                            }
                        }
                        "class" => {
                            if let Some(name_node) = child.child_by_field_name("name") {
                                let class_name = Self::node_text(&name_node, source);
                                let class_id = format!("class:{}:{}", file_id, class_name);
                                nodes.push(CodeNode {
                                    id: class_id.clone(),
                                    entity_type: EntityType::Class,
                                    name: class_name.to_string(),
                                    file_path: file_path_str.to_string(),
                                    signature: format!("const {} = class", class_name),
                                    content_hash: String::new(),
                                    line_start: node.start_position().row + 1,
                                    line_end: node.end_position().row + 1,
                                    lsp_data: None,
                                });
                                edges.push(Edge {
                                    source: file_id.to_string(),
                                    target: class_id,
                                    relation: RelationType::Contains,
                                });
                            }
                        }
                        "call_expression" => {
                            let inner_fn = |n: &Node| {
                                matches!(n.kind(), "arrow_function" | "function_expression")
                            };
                            let is_component_wrapper = value
                                .child_by_field_name("function")
                                .map(|f| {
                                    let t = Self::node_text(&f, source);
                                    t.ends_with(".memo")
                                        || t.ends_with(".forwardRef")
                                        || t == "memo"
                                        || t == "forwardRef"
                                        || t == "connect"
                                })
                                .unwrap_or(false);
                            if !is_component_wrapper {
                                continue;
                            }
                            let args = match value.child_by_field_name("arguments") {
                                Some(a) => a,
                                None => continue,
                            };
                            let mut arg_cursor = args.walk();
                            let children: Vec<Node> = args.children(&mut arg_cursor).collect();
                            let inner = children
                                .iter()
                                .find(|a| inner_fn(a))
                                .or_else(|| {
                                    children.iter().find(|a| {
                                        a.kind() == "call_expression" && inner_fn(a)
                                    })
                                });
                            if inner.is_none() {
                                continue;
                            }
                            if let Some(name_node) = child.child_by_field_name("name") {
                                let func_name = Self::node_text(&name_node, source);
                                let func_id = format!("func:{}:{}", file_id, func_name);
                                nodes.push(CodeNode {
                                    id: func_id.clone(),
                                    entity_type: EntityType::Function,
                                    name: func_name.to_string(),
                                    file_path: file_path_str.to_string(),
                                    signature: format!("const {} = () =>", func_name),
                                    content_hash: String::new(),
                                    line_start: node.start_position().row + 1,
                                    line_end: node.end_position().row + 1,
                                    lsp_data: None,
                                });
                                edges.push(Edge {
                                    source: file_id.to_string(),
                                    target: func_id,
                                    relation: RelationType::Contains,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn extract_js_method_definition(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(parent) = node.parent() {
            if parent.kind() == "class_body" {
                if let Some(class_parent) = parent.parent() {
                    if class_parent.kind() == "class_declaration" {
                        if let Some(class_name) = Self::extract_name(&class_parent, source) {
                            self.extract_js_function(
                                node,
                                source,
                                file_id,
                                file_path_str,
                                Some(class_name),
                                nodes,
                                edges,
                            );
                        }
                    }
                }
            }
        }
    }

    fn extract_js_nodes(
        &self,
        tree: &Tree,
        source_code: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let root = tree.root_node();

        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            match node.kind() {
                "import_statement" => {
                    self.extract_js_import(node, source, file_id, file_path_str, nodes, edges);
                }
                "export_statement" => {
                    self.extract_js_export_statement(
                        node, source, file_id, file_path_str, nodes, edges,
                    );
                }
                "class_declaration" => {
                    self.extract_js_class(node, source, file_id, file_path_str, nodes, edges);
                }
                "function_declaration" => {
                    self.extract_js_function(
                        node, source, file_id, file_path_str, None, nodes, edges,
                    );
                }
                "lexical_declaration" | "variable_declaration" => {
                    self.extract_js_var_decl(
                        node, source, file_id, file_path_str, nodes, edges,
                    );
                }
                "method_definition" => {
                    self.extract_js_method_definition(
                        node, source, file_id, file_path_str, nodes, edges,
                    );
                }
                "interface_declaration" => {
                    self.extract_ts_named_entity(
                        node, source, file_id, file_path_str, "interface", nodes, edges,
                    );
                }
                "enum_declaration" => {
                    self.extract_ts_named_entity(
                        node, source, file_id, file_path_str, "enum", nodes, edges,
                    );
                }
                "type_alias_declaration" => {
                    self.extract_ts_named_entity(
                        node, source, file_id, file_path_str, "type", nodes, edges,
                    );
                }
                _ => {}
            }
        });

        let name_index: HashMap<&str, &str> = nodes
            .iter()
            .filter(|n| matches!(n.entity_type, EntityType::Class | EntityType::Function))
            .map(|n| (n.name.as_str(), n.id.as_str()))
            .collect();

        let mut jsx_edges: Vec<Edge> = Vec::new();
        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            let cid = match node.kind() {
                "class_declaration" => Self::extract_name(node, source)
                    .map(|n| format!("class:{}:{}", file_id, n)),
                "function_declaration" => Self::extract_name(node, source)
                    .map(|n| format!("func:{}:{}", file_id, n)),
                _ => None,
            };
            let cid = match cid {
                Some(c) => c,
                None => return,
            };
            if let Some(body) = node.child_by_field_name("body") {
                self.extract_jsx_edges(&cid, &body, source, &name_index, &mut jsx_edges);
            }
        });

        let mut seen_edges: HashSet<(String, String)> = HashSet::new();
        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            if node.kind() != "call_expression" {
                return;
            }

            let callee = match node.child_by_field_name("function") {
                Some(c) => c,
                None => return,
            };

            let call_name = match callee.kind() {
                "identifier" => Self::node_text(&callee, source).to_string(),
                "member_expression" => {
                    let obj = match callee.child_by_field_name("object") {
                        Some(o) => o,
                        None => return,
                    };
                    let prop = match callee.child_by_field_name("property") {
                        Some(p) => p,
                        None => return,
                    };
                    format!(
                        "{}.{}",
                        Self::node_text(&obj, source),
                        Self::node_text(&prop, source)
                    )
                }
                _ => return,
            };

            let mut parent = node.parent();
            let mut caller_id = file_id.to_string();
            let mut caller_class: Option<String> = None;

            while let Some(p) = parent {
                match p.kind() {
                    "function_declaration" => {
                        if let Some(func_name) = Self::extract_name(&p, source) {
                            caller_id = format!("func:{}:{}", file_id, func_name);
                        }
                        break;
                    }
                    "method_definition" => {
                        if let Some(func_name) = Self::extract_name(&p, source) {
                            if let Some(class_body) = p.parent() {
                                if class_body.kind() == "class_body" {
                                    if let Some(class_decl) = class_body.parent() {
                                        if class_decl.kind() == "class_declaration" {
                                            if let Some(class_name) = Self::extract_name(&class_decl, source) {
                                                caller_class = Some(class_name.to_string());
                                                caller_id = format!("func:{}:{}.{}", file_id, class_name, func_name);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            caller_id = format!("func:{}:{}", file_id, func_name);
                        }
                        break;
                    }
                    "arrow_function" | "function_expression" => {
                        if let Some(parent_decl) = p.parent() {
                            if parent_decl.kind() == "variable_declarator" {
                                if let Some(name_node) = parent_decl.child_by_field_name("name") {
                                    let func_name = Self::node_text(&name_node, source);
                                    caller_id = format!("func:{}:{}", file_id, func_name);
                                    break;
                                }
                            }
                        }
                    }
                    _ => {}
                }
                parent = p.parent();
            }

            let simple_name = call_name.split('.').last().unwrap_or(&call_name);
            let target_node = nodes.iter().find(|n| {
                if n.entity_type != EntityType::Function {
                    return false;
                }
                if n.id == caller_id {
                    return false;
                }

                if call_name.starts_with("this.") {
                    if let Some(ref class_name) = caller_class {
                        let method_id = format!("func:{}:{}.{}", file_id, class_name, simple_name);
                        if n.id == method_id {
                            return true;
                        }
                    }
                }

                if !call_name.contains('.') && n.name == call_name {
                    return true;
                }

                if call_name.contains('.') && n.name == call_name {
                    return true;
                }

                false
            });

            let (target_id, entity_type, target_file_path) = if let Some(target) = target_node {
                (target.id.clone(), EntityType::Function, target.file_path.clone())
            } else {
                (format!("external:{}", call_name), EntityType::External, file_path_str.to_string())
            };

            if !seen_edges.insert((caller_id.clone(), target_id.clone())) {
                return;
            }

            if !nodes.iter().any(|n| n.id == target_id) {
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type,
                    name: call_name.clone(),
                    file_path: target_file_path,
                    signature: format!("{}()", call_name),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
            }

            edges.push(Edge {
                source: caller_id,
                target: target_id,
                relation: RelationType::Calls,
            });
        });

        let mut seen: std::collections::HashSet<(String, String, &'static str)> =
            std::collections::HashSet::new();
        jsx_edges.retain(|e| {
            seen.insert((
                e.source.clone(),
                e.target.clone(),
                Self::relation_str(e.relation),
            ))
        });
        edges.extend(jsx_edges);
    }

    fn extract_js_import(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "string" {
                let module_raw = Self::node_text(&child, source);
                let module_name = module_raw.trim_matches(|c: char| c == '"' || c == '\'');
                let target_id = format!("import:{}", module_name);
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type: EntityType::Import,
                    name: module_name.to_string(),
                    file_path: file_path_str.to_string(),
                    signature: text.to_string(),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
                edges.push(Edge {
                    source: file_id.to_string(),
                    target: target_id,
                    relation: RelationType::Imports,
                });
                break;
            }
        }
    }

    fn extract_js_decorators(node: &Node, source: &str) -> Vec<String> {
        let mut decorators = Vec::new();
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "decorator" {
                decorators.push(Self::node_text(&child, source).trim().to_string());
            }
        }
        if !decorators.is_empty() {
            return decorators;
        }
        if let Some(parent) = node.parent() {
            if parent.kind() == "export_statement" {
                let mut p_cursor = parent.walk();
                for child in parent.children(&mut p_cursor) {
                    if child.kind() == "decorator" {
                        decorators.push(Self::node_text(&child, source).trim().to_string());
                    }
                }
            }
        }
        decorators
    }

    fn extract_java_annotations(node: &Node, source: &str) -> Vec<String> {
        let mut annotations = Vec::new();
        if let Some(mods) = node.child_by_field_name("modifiers") {
            let mut cursor = mods.walk();
            for child in mods.children(&mut cursor) {
                match child.kind() {
                    "marker_annotation" | "annotation" => {
                        annotations.push(Self::node_text(&child, source).trim().to_string());
                    }
                    _ => {}
                }
            }
        }
        annotations
    }

    fn extract_js_reexports(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);
        let mut module_name: Option<String> = None;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "string" {
                let raw = Self::node_text(&child, source);
                module_name =
                    Some(raw.trim_matches(|c: char| c == '"' || c == '\'').to_string());
                break;
            }
        }
        let module_name = match module_name {
            Some(m) => m,
            None => return,
        };
        let target_id = format!("import:{}", module_name);
        nodes.push(CodeNode {
            id: target_id.clone(),
            entity_type: EntityType::Import,
            name: module_name.clone(),
            file_path: file_path_str.to_string(),
            signature: text.to_string(),
            content_hash: String::new(),
            line_start: node.start_position().row + 1,
            line_end: node.end_position().row + 1,
            lsp_data: None,
        });
        edges.push(Edge {
            source: file_id.to_string(),
            target: target_id.clone(),
            relation: RelationType::Imports,
        });

        let mut spec_cursor = node.walk();
        let spec_opt = node
            .children(&mut spec_cursor)
            .find(|c| c.kind() == "export_clause");
        if let Some(spec) = spec_opt {
            let mut names_cursor = spec.walk();
            for spec_child in spec.children(&mut names_cursor) {
                if spec_child.kind() != "export_specifier" {
                    continue;
                }
                let name_node = match spec_child.child_by_field_name("local")
                    .or_else(|| spec_child.child_by_field_name("name"))
                {
                    Some(n) => n,
                    None => continue,
                };
                let symbol = Self::node_text(&name_node, source);
                if symbol.is_empty() {
                    continue;
                }
                let sym_id = format!("import:{}:{}", module_name, symbol);
                nodes.push(CodeNode {
                    id: sym_id.clone(),
                    entity_type: EntityType::Import,
                    name: symbol.to_string(),
                    file_path: file_path_str.to_string(),
                    signature: format!("export {{ {} }} from '{}'", symbol, module_name),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
                edges.push(Edge {
                    source: target_id.clone(),
                    target: sym_id,
                    relation: RelationType::Contains,
                });
            }
        }
    }

    fn extract_js_class(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(class_name) = Self::extract_name(node, source) {
            let class_id = format!("class:{}:{}", file_id, class_name);
            let mut signature = String::new();
            let is_framework_file = file_path_str.ends_with(".ts")
                || file_path_str.ends_with(".tsx")
                || file_path_str.ends_with(".vue");
            let angular_decorators = if is_framework_file {
                Self::extract_angular_decorators(node, source)
            } else {
                String::new()
            };
            if angular_decorators.is_empty() {
                for dec in Self::extract_js_decorators(node, source) {
                    signature.push_str(&dec);
                    signature.push(' ');
                }
            } else {
                signature.push_str(angular_decorators.trim_start());
                signature.push(' ');
            }
            signature.push_str(&format!("class {}", class_name));
            if let Some(tp) = node.child_by_field_name("type_parameters") {
                let tp_text = Self::node_text(&tp, source);
                signature.push_str(tp_text);
            }

            let heritage = node.child_by_field_name("heritage").or_else(|| {
                let mut cursor = node.walk();
                let found = node.children(&mut cursor)
                    .find(|child| child.kind() == "class_heritage");
                found
            });

            if let Some(heritage) = heritage {
                let heritage_text = Self::node_text(&heritage, source);
                signature.push_str(&format!(" {}", heritage_text));

                let mut cursor = heritage.walk();
                for child in heritage.children(&mut cursor) {
                    match child.kind() {
                        "identifier" => {
                            let parent_name = Self::node_text(&child, source);
                            edges.push(Edge {
                                source: class_id.clone(),
                                target: format!("class:{}", parent_name),
                                relation: RelationType::Inherits,
                            });
                        }
                        "extends_clause" | "implements_clause" => {
                            let mut ext_cursor = child.walk();
                            for ext_child in child.children(&mut ext_cursor) {
                                if ext_child.kind() == "identifier"
                                    || ext_child.kind() == "member_expression"
                                {
                                    let parent_name = Self::node_text(&ext_child, source);
                                    edges.push(Edge {
                                        source: class_id.clone(),
                                        target: format!("class:{}", parent_name),
                                        relation: RelationType::Inherits,
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            nodes.push(CodeNode {
                id: class_id.clone(),
                entity_type: EntityType::Class,
                name: class_name.to_string(),
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
            edges.push(Edge {
                source: file_id.to_string(),
                target: class_id.clone(),
                relation: RelationType::Contains,
            });

            // Angular-style constructor dependency injection edges (TS only).
            if file_path_str.ends_with(".ts") || file_path_str.ends_with(".tsx") {
                for dep in Self::angular_constructor_dependencies(node, source) {
                    edges.push(Edge {
                        source: class_id.clone(),
                        target: format!("class:{}", dep),
                        relation: RelationType::Calls,
                    });
                }
            }

            if let Some(body) = node.child_by_field_name("body") {
                let mut body_cursor = body.walk();
                for member in body.children(&mut body_cursor) {
                    if member.kind() != "method_definition" {
                        continue;
                    }
                    let is_ctor = member
                        .child_by_field_name("name")
                        .map(|n| Self::node_text(&n, source) == "constructor")
                        .unwrap_or(false);
                    if !is_ctor {
                        continue;
                    }
                    let params = match member.child_by_field_name("parameters") {
                        Some(p) => p,
                        None => break,
                    };
                    // TypeScript constructor injection is handled by a
                    // dedicated pass that also records import bindings, so the
                    // generic call-edge loop only runs for other file kinds.
                    if !file_path_str.ends_with(".ts") && !file_path_str.ends_with(".tsx") {
                        let mut param_cursor = params.walk();
                        for param in params.children(&mut param_cursor) {
                            let type_node = match param.kind() {
                                "formal_parameters" | "required_parameter" | "optional_parameter" => {
                                    param
                                        .child_by_field_name("type")
                                        .and_then(|t| t.child_by_field_name("value").or(Some(t)))
                                }
                                _ => None,
                            };
                            if let Some(t) = type_node {
                                if t.kind() == "type_identifier" {
                                    let dep_name = Self::node_text(&t, source);
                                    edges.push(Edge {
                                        source: class_id.clone(),
                                        target: format!("class:{}", dep_name),
                                        relation: RelationType::Calls,
                                    });
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    fn extract_js_function(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        class_name: Option<&str>,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(func_name) = Self::extract_name(node, source) {
            let full_name = if let Some(cls) = class_name {
                format!("{}.{}", cls, func_name)
            } else {
                func_name.to_string()
            };
            let func_id = format!("func:{}:{}", file_id, full_name);

            let mut signature = format!("function {}(", func_name);
            if let Some(tp) = node.child_by_field_name("type_parameters") {
                let tp_text = Self::node_text(&tp, source);
                signature.push_str(tp_text);
            }
            if let Some(params) = node.child_by_field_name("parameters") {
                let params_text = Self::node_text(&params, source);
                signature.push_str(params_text);
            }
            signature.push(')');

            nodes.push(CodeNode {
                id: func_id.clone(),
                entity_type: EntityType::Function,
                name: full_name,
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });

            let parent_id = if let Some(cls) = class_name {
                format!("class:{}:{}", file_id, cls)
            } else {
                file_id.to_string()
            };
            edges.push(Edge {
                source: parent_id,
                target: func_id.clone(),
                relation: RelationType::Contains,
            });

            if let Some(body) = node.child_by_field_name("body") {
                let line = node.start_position().row + 1;
                self.extract_js_hook_calls(&func_id, &body, source, file_path_str, line, nodes, edges);
            }
        }
    }

    /// Builds the Angular decorator fragment appended to a class signature.
    /// Returns text such as ` @Component(selector: 'app-root')`, or an empty
    /// string when the class carries no known Angular decorator.
    fn extract_angular_decorators(node: &Node, source: &str) -> String {
        let names = Self::angular_decorator_names(node, source);
        if names.is_empty() {
            return String::new();
        }
        let mut result = String::new();
        for name in names.split(' ') {
            result.push_str(&format!(" @{}", name));
            if name == "Component" || name == "Directive" || name == "Pipe" {
                if let Some(selector) = Self::decorator_selector(node, source, name) {
                    result.push_str(&format!("(selector: '{}')", selector));
                }
            }
        }
        result
    }

    /// Reads the `selector` property out of a decorator call with the given
    /// name, returning its string literal value when present.
    fn decorator_selector(node: &Node, source: &str, decorator_name: &str) -> Option<String> {
        let find = |child: Node| -> Option<String> {
            if child.kind() != "decorator" {
                return None;
            }
            let mut dec_cursor = child.walk();
            for dec_child in child.children(&mut dec_cursor) {
                if dec_child.kind() != "call_expression" {
                    continue;
                }
                let matches_name = dec_child
                    .child_by_field_name("function")
                    .map(|f| Self::node_text(&f, source) == decorator_name)
                    .unwrap_or(false);
                if !matches_name {
                    continue;
                }
                let args = dec_child.child_by_field_name("arguments")?;
                let args_text = Self::node_text(&args, source);
                return angular_selector_re()
                    .captures(args_text)?
                    .get(1)
                    .map(|m| m.as_str().to_string());
            }
            None
        };
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if let Some(sel) = find(child.clone()) {
                return Some(sel);
            }
        }
        drop(cursor);
        if let Some(parent) = node.parent() {
            if parent.kind() == "export_statement" {
                let mut p_cursor = parent.walk();
                for child in parent.children(&mut p_cursor) {
                    if let Some(sel) = find(child.clone()) {
                        return Some(sel);
                    }
                }
            }
        }
        None
    }

    /// Collects Angular decorator names applied to a class declaration.
    /// Returns a space-separated string such as `@Injectable`, or an empty
    /// string when no known Angular decorator is present. Used by
    /// `extract_js_class` so framework metadata survives into the signature.
    fn angular_decorator_names(node: &Node, source: &str) -> String {
        let mut names: Vec<&str> = Vec::new();
        let mut collect = |child: Node| {
            if child.kind() != "decorator" {
                return;
            }
            let mut dec_cursor = child.walk();
            for dec_child in child.children(&mut dec_cursor) {
                if dec_child.kind() != "call_expression" {
                    continue;
                }
                if let Some(fn_node) = dec_child.child_by_field_name("function") {
                    let dec_name = Self::node_text(&fn_node, source);
                    if matches!(
                        dec_name,
                        "Component" | "Directive" | "Pipe" | "Injectable" | "NgModule"
                    ) {
                        if !names.contains(&dec_name) {
                            names.push(dec_name);
                        }
                    }
                }
            }
        };
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            collect(child.clone());
        }
        drop(cursor);
        // Decorators on an exported class hang off the export_statement node.
        if let Some(parent) = node.parent() {
            if parent.kind() == "export_statement" {
                let mut p_cursor = parent.walk();
                for child in parent.children(&mut p_cursor) {
                    collect(child.clone());
                }
            }
        }
        names.join(" ")
    }

    /// Extracts the injected dependency type names from an Angular class
    /// constructor. Only parameters carrying an accessibility modifier
    /// (private/protected/public) count as injected dependencies; plain
    /// parameters are ignored.
    fn angular_constructor_dependencies(class_node: &Node, source: &str) -> Vec<String> {
        let mut deps: Vec<String> = Vec::new();
        let body = match class_node.child_by_field_name("body") {
            Some(b) => b,
            None => return deps,
        };
        let mut body_cursor = body.walk();
        for member in body.children(&mut body_cursor) {
            if member.kind() != "method_definition" {
                continue;
            }
            let is_ctor = member
                .child_by_field_name("name")
                .map(|n| Self::node_text(&n, source) == "constructor")
                .unwrap_or(false);
            if !is_ctor {
                continue;
            }
            let params = match member.child_by_field_name("parameters") {
                Some(p) => p,
                None => break,
            };
            let mut param_cursor = params.walk();
            for param in params.children(&mut param_cursor) {
                if param.kind() != "required_parameter" && param.kind() != "optional_parameter" {
                    continue;
                }
                let has_modifier = {
                    let mut p_cursor = param.walk();
                    let result = param
                        .children(&mut p_cursor)
                        .any(|c| c.kind() == "accessibility_modifier");
                    result
                };
                if !has_modifier {
                    continue;
                }
                if let Some(type_ann) = param.child_by_field_name("type") {
                    let mut stack = vec![type_ann.clone()];
                    let mut found: Option<Node> = None;
                    while let Some(n) = stack.pop() {
                        if n.kind() == "type_identifier" {
                            found = Some(n);
                            break;
                        }
                        let mut c = n.walk();
                        for child in n.children(&mut c) {
                            stack.push(child);
                        }
                    }
                    if let Some(type_node) = found {
                        let dep_name = Self::node_text(&type_node, source).to_string();
                        if !deps.contains(&dep_name) {
                            deps.push(dep_name);
                        }
                    }
                }
            }
            break;
        }
        deps
    }

    fn extract_java_nodes(
        &self,
        tree: &Tree,
        source_code: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let root = tree.root_node();

        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            match node.kind() {
                "import_declaration" => {
                    self.extract_java_import(node, source, file_id, file_path_str, nodes, edges);
                }
                "class_declaration" | "interface_declaration" | "enum_declaration" => {
                    self.extract_java_class(node, source, file_id, file_path_str, nodes, edges);
                }
                "method_declaration" => {
                    if let Some(parent) = node.parent() {
                        let parent_kind = parent.kind();
                        if parent_kind == "class_body"
                            || parent_kind == "interface_body"
                            || parent_kind == "enum_body"
                            || parent_kind == "enum_body_declarations"
                        {
                            let class_node = if parent_kind == "enum_body_declarations" {
                                parent.parent().and_then(|eb| eb.parent())
                            } else {
                                parent.parent()
                            };
                            if let Some(class_node) = class_node {
                                let ck = class_node.kind();
                                if ck == "class_declaration"
                                    || ck == "interface_declaration"
                                    || ck == "enum_declaration"
                                {
                                    if let Some(class_name) = Self::extract_name(&class_node, source) {
                                        self.extract_java_method(
                                            node, source, file_id, file_path_str, class_name,
                                            nodes, edges,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        });

        let mut seen_edges: HashSet<(String, String)> = HashSet::new();
        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            if node.kind() == "method_invocation" {
                self.extract_java_method_call(node, source, file_id, file_path_str, nodes, edges, &mut seen_edges);
            }

            if node.kind() == "object_creation_expression" {
                self.extract_java_object_creation(node, source, file_id, file_path_str, nodes, edges, &mut seen_edges);
            }
        });
    }

    fn extract_java_method_call(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
        seen_edges: &mut HashSet<(String, String)>,
    ) {
        let method_name = match node.child_by_field_name("name") {
            Some(n) => Self::node_text(&n, source).to_string(),
            None => return,
        };

        let object_name = node.child_by_field_name("object")
            .map(|o| Self::node_text(&o, source).to_string());

        let call_name = match &object_name {
            Some(obj) => format!("{}.{}", obj, method_name),
            None => method_name.clone(),
        };

        let mut parent = node.parent();
        let mut caller_id = file_id.to_string();
        let mut caller_class: Option<String> = None;

        while let Some(p) = parent {
            if p.kind() == "method_declaration" {
                if let Some(method_name) = Self::extract_name(&p, source) {
                    if let Some(class_body) = p.parent() {
                        if class_body.kind() == "class_body" || class_body.kind() == "interface_body" {
                            if let Some(class_decl) = class_body.parent() {
                                if let Some(class_name) = Self::extract_name(&class_decl, source) {
                                    caller_class = Some(class_name.to_string());
                                    caller_id = format!("func:{}:{}.{}", file_id, class_name, method_name);
                                    break;
                                }
                            }
                        }
                    }
                    caller_id = format!("func:{}:{}", file_id, method_name);
                }
                break;
            }
            parent = p.parent();
        }

        let target_node = nodes.iter().find(|n| {
            if n.entity_type != EntityType::Function {
                return false;
            }
            if n.id == caller_id {
                return false;
            }

            if object_name.as_deref() == Some("this") {
                if let Some(ref class_name) = caller_class {
                    let method_id = format!("func:{}:{}.{}", file_id, class_name, method_name);
                    if n.id == method_id {
                        return true;
                    }
                }
            }

            if object_name.is_none() && n.name == method_name {
                return true;
            }

            if n.name == call_name {
                return true;
            }

            false
        });

        let (target_id, entity_type, target_file_path) = if let Some(target) = target_node {
            (target.id.clone(), EntityType::Function, target.file_path.clone())
        } else {
            (format!("external:{}", call_name), EntityType::External, file_path_str.to_string())
        };

        if !seen_edges.insert((caller_id.clone(), target_id.clone())) {
            return;
        }

        if !nodes.iter().any(|n| n.id == target_id) {
            nodes.push(CodeNode {
                id: target_id.clone(),
                entity_type,
                name: call_name.clone(),
                file_path: target_file_path,
                signature: format!("{}()", call_name),
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
        }

        edges.push(Edge {
            source: caller_id,
            target: target_id,
            relation: RelationType::Calls,
        });
    }

    fn extract_java_object_creation(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
        seen_edges: &mut HashSet<(String, String)>,
    ) {
        let type_node = match node.child_by_field_name("type") {
            Some(t) => t,
            None => return,
        };

        let class_name = Self::node_text(&type_node, source).to_string();

        let mut parent = node.parent();
        let mut caller_id = file_id.to_string();

        while let Some(p) = parent {
            if p.kind() == "method_declaration" {
                if let Some(method_name) = Self::extract_name(&p, source) {
                    if let Some(class_body) = p.parent() {
                        if class_body.kind() == "class_body" || class_body.kind() == "interface_body" {
                            if let Some(class_decl) = class_body.parent() {
                                if let Some(class_name) = Self::extract_name(&class_decl, source) {
                                    caller_id = format!("func:{}:{}.{}", file_id, class_name, method_name);
                                    break;
                                }
                            }
                        }
                    }
                    caller_id = format!("func:{}:{}", file_id, method_name);
                }
                break;
            }
            parent = p.parent();
        }

        let target_node = nodes.iter().find(|n| {
            n.entity_type == EntityType::Class && n.name == class_name
        });

        let (final_target_id, entity_type) = if let Some(target) = target_node {
            (target.id.clone(), EntityType::Class)
        } else {
            (format!("external:{}", class_name), EntityType::External)
        };

        if !seen_edges.insert((caller_id.clone(), final_target_id.clone())) {
            return;
        }

        if entity_type == EntityType::External && !nodes.iter().any(|n| n.id == final_target_id) {
            nodes.push(CodeNode {
                id: final_target_id.clone(),
                entity_type,
                name: class_name.clone(),
                file_path: file_path_str.to_string(),
                signature: format!("class {}", class_name),
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
        }

        edges.push(Edge {
            source: caller_id,
            target: final_target_id,
            relation: RelationType::Calls,
        });
    }

    fn extract_java_import(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "scoped_identifier" || child.kind() == "identifier" {
                let import_name = Self::node_text(&child, source);
                let target_id = format!("import:{}", import_name);
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type: EntityType::Import,
                    name: import_name.to_string(),
                    file_path: file_path_str.to_string(),
                    signature: text.to_string(),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
                edges.push(Edge {
                    source: file_id.to_string(),
                    target: target_id,
                    relation: RelationType::Imports,
                });
                break;
            }
        }
    }

    fn extract_java_class(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(class_name) = Self::extract_name(node, source) {
            let class_id = format!("class:{}:{}", file_id, class_name);
            let mut signature = String::new();
            for dec in Self::extract_java_annotations(node, source) {
                signature.push_str(&dec);
                signature.push(' ');
            }
            signature.push_str(&format!("class {}", class_name));

            if let Some(superclass) = node.child_by_field_name("superclass") {
                let super_text = Self::node_text(&superclass, source);
                signature.push_str(&format!(" {}", super_text));

                let mut cursor = superclass.walk();
                for child in superclass.children(&mut cursor) {
                    if child.kind() == "type_identifier"
                        || child.kind() == "scoped_type_identifier"
                    {
                        let parent_name = Self::node_text(&child, source);
                        let parent_id = format!("class:{}", parent_name);
                        edges.push(Edge {
                            source: class_id.clone(),
                            target: parent_id,
                            relation: RelationType::Inherits,
                        });
                    }
                }
            }

            if let Some(interfaces) = node.child_by_field_name("interfaces") {
                let interfaces_text = Self::node_text(&interfaces, source);
                signature.push_str(&format!(" {}", interfaces_text));
            }

            nodes.push(CodeNode {
                id: class_id.clone(),
                entity_type: EntityType::Class,
                name: class_name.to_string(),
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
            edges.push(Edge {
                source: file_id.to_string(),
                target: class_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn extract_java_method(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        class_name: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(method_name) = Self::extract_name(node, source) {
            let full_name = format!("{}.{}", class_name, method_name);
            let method_id = format!("func:{}:{}", file_id, full_name);

            let mut signature = format!("{}(", method_name);
            if let Some(params) = node.child_by_field_name("parameters") {
                let params_text = Self::node_text(&params, source);
                signature.push_str(params_text);
            }
            signature.push(')');

            nodes.push(CodeNode {
                id: method_id.clone(),
                entity_type: EntityType::Function,
                name: full_name,
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });

            let class_id = format!("class:{}:{}", file_id, class_name);
            edges.push(Edge {
                source: class_id,
                target: method_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn extract_go_nodes(
        &self,
        tree: &Tree,
        source_code: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let root = tree.root_node();

        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            match node.kind() {
                "import_declaration" => {
                    self.extract_go_import(node, source, file_id, file_path_str, nodes, edges);
                }
                "type_declaration" => {
                    self.extract_go_type(node, source, file_id, file_path_str, nodes, edges);
                }
                "function_declaration" => {
                    self.extract_go_function(node, source, file_id, file_path_str, None, nodes, edges);
                }
                "method_declaration" => {
                    if let Some(receiver) = node.child_by_field_name("receiver") {
                        let receiver_text = Self::node_text(&receiver, source);
                        let type_name = receiver_text
                            .trim_matches(|c: char| c == '(' || c == ')' || c == ' ')
                            .split('*')
                            .last()
                            .unwrap_or("")
                            .split_whitespace()
                            .last()
                            .unwrap_or("");
                        if !type_name.is_empty() {
                            self.extract_go_function(
                                node,
                                source,
                                file_id,
                                file_path_str,
                                Some(type_name),
                                nodes,
                                edges,
                            );
                        }
                    }
                }
                _ => {}
            }
        });

        let mut seen_call_edges: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            if node.kind() != "call_expression" {
                return;
            }

            let function_node = match node.child_by_field_name("function") {
                Some(f) => f,
                None => return,
            };

            let call_name = match function_node.kind() {
                "identifier" => Self::node_text(&function_node, source).to_string(),
                "selector_expression" => {
                    let operand = match function_node.child_by_field_name("operand") {
                        Some(o) => o,
                        None => return,
                    };
                    let field = match function_node.child_by_field_name("field") {
                        Some(f) => f,
                        None => return,
                    };
                    format!(
                        "{}.{}",
                        Self::node_text(&operand, source),
                        Self::node_text(&field, source)
                    )
                }
                _ => return,
            };

            let mut parent = node.parent();
            let mut caller_id = file_id.to_string();
            let mut caller_receiver: Option<String> = None;

            while let Some(p) = parent {
                if p.kind() == "function_declaration" {
                    if let Some(func_name) = Self::extract_name(&p, source) {
                        caller_id = format!("func:{}:{}", file_id, func_name);
                    }
                    break;
                }
                if p.kind() == "method_declaration" {
                    if let Some(func_name) = Self::extract_name(&p, source) {
                        if let Some(receiver) = p.child_by_field_name("receiver") {
                            let receiver_text = Self::node_text(&receiver, source);
                            let type_name = receiver_text
                                .trim_matches(|c: char| c == '(' || c == ')' || c == ' ')
                                .split('*')
                                .last()
                                .unwrap_or("")
                                .split_whitespace()
                                .last()
                                .unwrap_or("");
                            if !type_name.is_empty() {
                                caller_receiver = Some(type_name.to_string());
                                caller_id = format!("func:{}:{}.{}", file_id, type_name, func_name);
                                break;
                            }
                        }
                        caller_id = format!("func:{}:{}", file_id, func_name);
                    }
                    break;
                }
                parent = p.parent();
            }

            let simple_name = call_name.split('.').last().unwrap_or(&call_name);
            let target_node = nodes.iter().find(|n| {
                if n.entity_type != EntityType::Function {
                    return false;
                }
                if n.id == caller_id {
                    return false;
                }

                if call_name.contains('.') {
                    let parts: Vec<&str> = call_name.split('.').collect();
                    if parts.len() == 2 {
                        let obj = parts[0];
                        let method = parts[1];

                        if let Some(ref receiver_type) = caller_receiver {
                            if obj.chars().next().map_or(false, |c| c.is_lowercase()) {
                                let method_id = format!("func:{}:{}.{}", file_id, receiver_type, method);
                                if n.id == method_id {
                                    return true;
                                }
                            }
                        }
                    }
                }

                if !call_name.contains('.') && n.name == call_name {
                    return true;
                }

                if call_name.contains('.') && n.name == call_name {
                    return true;
                }

                if n.name == simple_name || n.name.ends_with(&format!(".{}", simple_name)) {
                    return true;
                }

                false
            });

            let (target_id, entity_type, target_file_path) = if let Some(target) = target_node {
                (target.id.clone(), EntityType::Function, target.file_path.clone())
            } else {
                (format!("external:{}", call_name), EntityType::External, file_path_str.to_string())
            };

            if !seen_call_edges.insert((caller_id.clone(), target_id.clone())) {
                return;
            }

            if !nodes.iter().any(|n| n.id == target_id) {
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type,
                    name: call_name.clone(),
                    file_path: target_file_path,
                    signature: format!("{}()", call_name),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
            }

            edges.push(Edge {
                source: caller_id,
                target: target_id,
                relation: RelationType::Calls,
            });
        });
    }

    fn extract_go_import(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "import_spec" || child.kind() == "import_spec_list" {
                if child.kind() == "import_spec" {
                    self.extract_go_import_spec(
                        &child, source, text, node, file_id, file_path_str, nodes, edges,
                    );
                } else {
                    let mut list_cursor = child.walk();
                    for spec in child.children(&mut list_cursor) {
                        if spec.kind() == "import_spec" {
                            self.extract_go_import_spec(
                                &spec, source, text, node, file_id, file_path_str, nodes, edges,
                            );
                        }
                    }
                }
            }
        }
    }

    fn extract_go_import_spec(
        &self,
        spec: &Node,
        source: &str,
        full_text: &str,
        parent_node: &Node,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let mut spec_cursor = spec.walk();
        for spec_child in spec.children(&mut spec_cursor) {
            if spec_child.kind() == "interpreted_string_literal" {
                let module_raw = Self::node_text(&spec_child, source);
                let module_name = module_raw.trim_matches('"');
                let target_id = format!("import:{}", module_name);
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type: EntityType::Import,
                    name: module_name.to_string(),
                    file_path: file_path_str.to_string(),
                    signature: full_text.to_string(),
                    content_hash: String::new(),
                    line_start: parent_node.start_position().row + 1,
                    line_end: parent_node.end_position().row + 1,
                    lsp_data: None,
                });
                edges.push(Edge {
                    source: file_id.to_string(),
                    target: target_id,
                    relation: RelationType::Imports,
                });
            }
        }
    }

    fn extract_go_type(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "type_spec" {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let type_name = Self::node_text(&name_node, source);
                    let type_id = format!("class:{}:{}", file_id, type_name);

                    let mut signature = format!("type {}", type_name);
                    if let Some(type_def) = child.child_by_field_name("type") {
                        if type_def.kind() == "struct_type" {
                            signature.push_str(" struct");
                        } else if type_def.kind() == "interface_type" {
                            signature.push_str(" interface");
                        }
                    }

                    nodes.push(CodeNode {
                        id: type_id.clone(),
                        entity_type: EntityType::Class,
                        name: type_name.to_string(),
                        file_path: file_path_str.to_string(),
                        signature,
                        content_hash: String::new(),
                        line_start: node.start_position().row + 1,
                        line_end: node.end_position().row + 1,
                        lsp_data: None,
                    });
                    edges.push(Edge {
                        source: file_id.to_string(),
                        target: type_id,
                        relation: RelationType::Contains,
                    });
                }
            }
        }
    }

    fn extract_go_function(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        receiver_type: Option<&str>,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(func_name) = Self::extract_name(node, source) {
            let full_name = if let Some(recv) = receiver_type {
                format!("{}.{}", recv, func_name)
            } else {
                func_name.to_string()
            };
            let func_id = format!("func:{}:{}", file_id, full_name);

            let mut signature = format!("func {}(", func_name);
            if let Some(params) = node.child_by_field_name("parameters") {
                let params_text = Self::node_text(&params, source);
                signature.push_str(params_text);
            }
            signature.push(')');

            nodes.push(CodeNode {
                id: func_id.clone(),
                entity_type: EntityType::Function,
                name: full_name,
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });

            let parent_id = if let Some(recv) = receiver_type {
                format!("class:{}:{}", file_id, recv)
            } else {
                file_id.to_string()
            };
            edges.push(Edge {
                source: parent_id,
                target: func_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn extract_rust_nodes(
        &self,
        tree: &Tree,
        source_code: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let root = tree.root_node();

        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            match node.kind() {
                "use_declaration" => {
                    self.extract_rust_use(node, source, file_id, file_path_str, nodes, edges);
                }
                "struct_item" | "enum_item" | "trait_item" => {
                    self.extract_rust_type(node, source, file_id, file_path_str, nodes, edges);
                }
                "mod_item" => {
                    if let Some(name_node) = node.child_by_field_name("name") {
                        let mod_name = Self::node_text(&name_node, source);
                        let mod_id = format!("class:{}:{}", file_id, mod_name);
                        nodes.push(CodeNode {
                            id: mod_id.clone(),
                            entity_type: EntityType::Class,
                            name: mod_name.to_string(),
                            file_path: file_path_str.to_string(),
                            signature: format!("mod {}", mod_name),
                            content_hash: String::new(),
                            line_start: node.start_position().row + 1,
                            line_end: node.end_position().row + 1,
                            lsp_data: None,
                        });
                        edges.push(Edge {
                            source: file_id.to_string(),
                            target: mod_id,
                            relation: RelationType::Contains,
                        });
                    }
                }
                "function_item" => {
                    self.extract_rust_function(node, source, file_id, file_path_str, None, nodes, edges);
                }
                "impl_item" => {
                    if let Some(type_node) = node.child_by_field_name("type") {
                        let type_name = Self::node_text(&type_node, source);
                        if let Some(body) = node.child_by_field_name("body") {
                            let mut body_cursor = body.walk();
                            for child in body.children(&mut body_cursor) {
                                if child.kind() == "function_item" {
                                    self.extract_rust_function(
                                        &child,
                                        source,
                                        file_id,
                                        file_path_str,
                                        Some(type_name),
                                        nodes,
                                        edges,
                                    );
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        });

        let mut seen_call_edges: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
        Self::traverse_tree(&root, source_code, &mut |node: &Node, source: &str| {
            if node.kind() != "call_expression" {
                return;
            }

            let function_node = match node.child_by_field_name("function") {
                Some(f) => f,
                None => return,
            };

            let call_name = match function_node.kind() {
                "identifier" => Self::node_text(&function_node, source).to_string(),
                "scoped_identifier" => {
                    let mut cursor = function_node.walk();
                    let children: Vec<Node> = function_node.children(&mut cursor).collect();
                    if children.len() >= 2 {
                        let path_parts: Vec<&str> = children
                            .iter()
                            .filter(|c| c.kind() == "identifier" || c.kind() == "super" || c.kind() == "crate" || c.kind() == "self")
                            .map(|c| Self::node_text(c, source))
                            .collect();
                        path_parts.join("::")
                    } else {
                        Self::node_text(&function_node, source).to_string()
                    }
                }
                "field_expression" => {
                    let value = match function_node.child_by_field_name("value") {
                        Some(v) => v,
                        None => return,
                    };
                    let field = match function_node.child_by_field_name("field") {
                        Some(f) => f,
                        None => return,
                    };
                    format!(
                        "{}.{}",
                        Self::node_text(&value, source),
                        Self::node_text(&field, source)
                    )
                }
                _ => return,
            };

            let mut parent = node.parent();
            let mut caller_id = file_id.to_string();
            let mut caller_impl_type: Option<String> = None;

            while let Some(p) = parent {
                if p.kind() == "function_item" {
                    if let Some(func_name) = Self::extract_name(&p, source) {
                        if let Some(impl_item) = p.parent() {
                            if impl_item.kind() == "impl_item" {
                                if let Some(type_node) = impl_item.child_by_field_name("type") {
                                    let type_name = Self::node_text(&type_node, source);
                                    caller_impl_type = Some(type_name.to_string());
                                    caller_id = format!("func:{}:{}::{}", file_id, type_name, func_name);
                                    break;
                                }
                            }
                        }
                        caller_id = format!("func:{}:{}", file_id, func_name);
                    }
                    break;
                }
                parent = p.parent();
            }

            let target_node = nodes.iter().find(|n| {
                if n.entity_type != EntityType::Function {
                    return false;
                }
                if n.id == caller_id {
                    return false;
                }

                if call_name.starts_with("self.") {
                    if let Some(ref impl_type) = caller_impl_type {
                        let method_name = call_name.trim_start_matches("self.");
                        let method_id = format!("func:{}:{}::{}", file_id, impl_type, method_name);
                        if n.id == method_id {
                            return true;
                        }
                    }
                }

                if !call_name.contains("::") && !call_name.contains('.') && n.name == call_name {
                    return true;
                }

                if call_name.contains("::") && n.name == call_name {
                    return true;
                }

                let simple_name = call_name.split("::").last().unwrap_or(&call_name);
                if !simple_name.contains('.') {
                    if n.name == simple_name || n.name.ends_with(&format!("::{}", simple_name)) {
                        return true;
                    }
                }

                false
            });

            let (target_id, entity_type, target_file_path) = if let Some(target) = target_node {
                (target.id.clone(), EntityType::Function, target.file_path.clone())
            } else {
                (format!("external:{}", call_name), EntityType::External, file_path_str.to_string())
            };

            if !seen_call_edges.insert((caller_id.clone(), target_id.clone())) {
                return;
            }

            if !nodes.iter().any(|n| n.id == target_id) {
                nodes.push(CodeNode {
                    id: target_id.clone(),
                    entity_type,
                    name: call_name.clone(),
                    file_path: target_file_path,
                    signature: format!("{}()", call_name),
                    content_hash: String::new(),
                    line_start: node.start_position().row + 1,
                    line_end: node.end_position().row + 1,
                    lsp_data: None,
                });
            }

            edges.push(Edge {
                source: caller_id,
                target: target_id,
                relation: RelationType::Calls,
            });
        });
    }

    fn extract_rust_use(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        let text = Self::node_text(node, source);
        if let Some(use_tree) = node.child_by_field_name("argument") {
            let use_text = Self::node_text(&use_tree, source);
            let target_id = format!("import:{}", use_text);
            nodes.push(CodeNode {
                id: target_id.clone(),
                entity_type: EntityType::Import,
                name: use_text.to_string(),
                file_path: file_path_str.to_string(),
                signature: text.to_string(),
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
            edges.push(Edge {
                source: file_id.to_string(),
                target: target_id,
                relation: RelationType::Imports,
            });
        }
    }

    fn extract_rust_type(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(name_node) = node.child_by_field_name("name") {
            let type_name = Self::node_text(&name_node, source);
            let type_id = format!("class:{}:{}", file_id, type_name);

            let kind_prefix = match node.kind() {
                "struct_item" => "struct",
                "enum_item" => "enum",
                "trait_item" => "trait",
                _ => "type",
            };
            let signature = format!("{} {}", kind_prefix, type_name);

            nodes.push(CodeNode {
                id: type_id.clone(),
                entity_type: EntityType::Class,
                name: type_name.to_string(),
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });
            edges.push(Edge {
                source: file_id.to_string(),
                target: type_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn extract_rust_function(
        &self,
        node: &Node,
        source: &str,
        file_id: &str,
        file_path_str: &str,
        impl_type: Option<&str>,
        nodes: &mut Vec<CodeNode>,
        edges: &mut Vec<Edge>,
    ) {
        if let Some(name_node) = node.child_by_field_name("name") {
            let func_name = Self::node_text(&name_node, source);
            let full_name = if let Some(impl_t) = impl_type {
                format!("{}::{}", impl_t, func_name)
            } else {
                func_name.to_string()
            };
            let func_id = format!("func:{}:{}", file_id, full_name);

            let mut signature = format!("fn {}(", func_name);
            if let Some(params) = node.child_by_field_name("parameters") {
                let params_text = Self::node_text(&params, source);
                signature.push_str(params_text);
            }
            signature.push(')');

            if let Some(ret_type) = node.child_by_field_name("return_type") {
                let ret_text = Self::node_text(&ret_type, source);
                signature.push_str(&format!(" -> {}", ret_text));
            }

            nodes.push(CodeNode {
                id: func_id.clone(),
                entity_type: EntityType::Function,
                name: full_name,
                file_path: file_path_str.to_string(),
                signature,
                content_hash: String::new(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
                lsp_data: None,
            });

            let parent_id = if let Some(impl_t) = impl_type {
                format!("class:{}:{}", file_id, impl_t)
            } else {
                file_id.to_string()
            };
            edges.push(Edge {
                source: parent_id,
                target: func_id,
                relation: RelationType::Contains,
            });
        }
    }

    fn parse_with_regex(
        &self,
        file_path: &Path,
        source_code: &str,
        ext: &str,
        file_id: &str,
    ) -> Result<(Vec<CodeNode>, Vec<Edge>)> {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        let patterns = match self.regex_patterns.get(ext) {
            Some(p) => p,
            None => return Ok((nodes, edges)),
        };

        for (line_num, line) in source_code.lines().enumerate() {
            for captures in patterns.class_pattern.captures_iter(line) {
                if let Some(name) = captures.get(1) {
                    let class_name = name.as_str();
                    let class_id = format!("class:{}:{}", file_id, class_name);
                    nodes.push(CodeNode {
                        id: class_id.clone(),
                        entity_type: EntityType::Class,
                        name: class_name.to_string(),
                        file_path: file_path.display().to_string(),
                        signature: format!("class {}", class_name),
                        content_hash: String::new(),
                        line_start: line_num + 1,
                        line_end: line_num + 1,
                        lsp_data: None,
                    });
                    edges.push(Edge {
                        source: file_id.to_string(),
                        target: class_id,
                        relation: RelationType::Contains,
                    });
                }
            }

            for captures in patterns.func_pattern.captures_iter(line) {
                if let Some(name) = captures.get(1) {
                    let func_name = name.as_str();
                    let func_id = format!("func:{}:{}", file_id, func_name);
                    nodes.push(CodeNode {
                        id: func_id.clone(),
                        entity_type: EntityType::Function,
                        name: func_name.to_string(),
                        file_path: file_path.display().to_string(),
                        signature: format!("function {}()", func_name),
                        content_hash: String::new(),
                        line_start: line_num + 1,
                        line_end: line_num + 1,
                        lsp_data: None,
                    });
                    edges.push(Edge {
                        source: file_id.to_string(),
                        target: func_id,
                        relation: RelationType::Contains,
                    });
                }
            }

            for captures in patterns.import_pattern.captures_iter(line) {
                let imp_name = captures
                    .get(1)
                    .or_else(|| captures.get(2))
                    .map(|m| m.as_str())
                    .unwrap_or("");
                if !imp_name.is_empty() {
                    let target_id = format!("import:{}", imp_name);
                    nodes.push(CodeNode {
                        id: target_id.clone(),
                        entity_type: EntityType::Import,
                        name: imp_name.to_string(),
                        file_path: file_path.display().to_string(),
                        signature: line.to_string(),
                        content_hash: String::new(),
                        line_start: line_num + 1,
                        line_end: line_num + 1,
                        lsp_data: None,
                    });
                    edges.push(Edge {
                        source: file_id.to_string(),
                        target: target_id,
                        relation: RelationType::Imports,
                    });
                }
            }
        }

        Ok((nodes, edges))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::Path;
    use tempfile::NamedTempFile;

    fn parser() -> UniversalCodeParser {
        UniversalCodeParser::new().expect("parser must initialize")
    }

    #[test]
    fn cross_file_resolution_rewrites_relative_import_nodes() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let src_dir = dir.path().join("src");
        fs::create_dir_all(&src_dir).unwrap();
        let dep_path = src_dir.join("helper.ts");
        fs::write(&dep_path, "export function helper() {}\n").unwrap();
        let entry_path = src_dir.join("entry.ts");
        let code = "import { helper } from './helper';\n";
        fs::write(&entry_path, code).unwrap();

        let p = parser();
        let (mut nodes, mut edges) = p.parse(&entry_path, code).unwrap();
        p.apply_cross_file_resolution(&entry_path, &mut nodes, &mut edges);

        let expected_id = format!("file:{}", dep_path.canonicalize().unwrap().display());
        let rewritten = nodes
            .iter()
            .any(|n| n.entity_type == EntityType::Import && n.id == expected_id);
        assert!(
            rewritten,
            "Relative import node must be rewritten to the resolved file id"
        );
        assert!(
            edges.iter().any(|e| e.target == expected_id),
            "Edges pointing at the import node must follow the rewrite"
        );
    }

    #[test]
    fn tree_sitter_nodes_carry_file_path() {
        let p = parser();
        let code = "pub fn compute(x: i64) -> i64 {\n    x + 1\n}\n";
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        assert!(
            nodes.len() > 1,
            "Expected file node plus at least one function node"
        );

        for node in nodes.iter().skip(1) {
            assert!(
                !node.file_path.is_empty(),
                "Node '{}' has empty file_path; tree-sitter extraction must propagate the file path",
                node.name
            );
            assert!(
                node.file_path.contains("compute")
                    || node.file_path.ends_with(".rs")
                    || node.file_path.contains("tmp"),
                "file_path '{}' does not reference the parsed file",
                node.file_path
            );
        }
    }

    #[test]
    fn tree_sitter_python_nodes_carry_file_path() {
        let p = parser();
        let code = "def calculate_total(items):\n    return sum(items)\n";
        let mut f = NamedTempFile::with_suffix(".py").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        for node in nodes.iter().skip(1) {
            assert!(
                !node.file_path.is_empty(),
                "Python node '{}' has empty file_path",
                node.name
            );
        }
    }

    #[test]
    fn tree_sitter_java_nodes_carry_file_path() {
        let p = parser();
        let code = "public class Service {\n    public void run() {}\n}\n";
        let mut f = NamedTempFile::with_suffix(".java").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        for node in nodes.iter().skip(1) {
            assert!(
                !node.file_path.is_empty(),
                "Java node '{}' has empty file_path",
                node.name
            );
        }
    }

    #[test]
    fn tree_sitter_go_nodes_carry_file_path() {
        let p = parser();
        let code = "package main\n\nfunc Run() {\n}\n";
        let mut f = NamedTempFile::with_suffix(".go").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        for node in nodes.iter().skip(1) {
            assert!(
                !node.file_path.is_empty(),
                "Go node '{}' has empty file_path",
                node.name
            );
        }
    }

    #[test]
    fn python_regex_fallback_extracts_class() {
        let p = parser();
        let code = "class UserRepository:\n    def save(self, user):\n        pass\n";
        let (nodes, edges) = p
            .parse_with_regex(
                Path::new("repo.py"),
                code,
                ".py",
                "file:repo.py",
            )
            .unwrap();

        let has_class = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "UserRepository"
        });
        assert!(has_class, "Regex fallback must extract Python class");

        let has_contains_edge = edges.iter().any(|e| {
            e.relation == RelationType::Contains
                && e.target.contains("UserRepository")
        });
        assert!(has_contains_edge, "Must produce Contains edge for class");
    }

    #[test]
    fn python_regex_fallback_extracts_function() {
        let p = parser();
        let code = "async def fetch_data(url):\n    return url\n";
        let (nodes, _) = p
            .parse_with_regex(
                Path::new("repo.py"),
                code,
                ".py",
                "file:repo.py",
            )
            .unwrap();

        let has_func = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("fetch_data")
        });
        assert!(has_func, "Regex fallback must extract async Python function");
    }

    #[test]
    fn python_regex_fallback_extracts_imports() {
        let p = parser();
        let code = "from pathlib import Path\nimport json\n";
        let (nodes, edges) = p
            .parse_with_regex(
                Path::new("repo.py"),
                code,
                ".py",
                "file:repo.py",
            )
            .unwrap();

        let import_count = nodes
            .iter()
            .filter(|n| n.entity_type == EntityType::Import)
            .count();
        assert!(import_count >= 2, "Must extract both import statements");

        let import_edges = edges
            .iter()
            .filter(|e| e.relation == RelationType::Imports)
            .count();
        assert!(import_edges >= 2, "Must produce Imports edges");
    }

    #[test]
    fn js_export_default_function_is_extracted() {
        let p = parser();
        let code = "export default function handler(req, res) {\n  return res.send();\n}\n";
        let mut f = NamedTempFile::with_suffix(".js").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_func = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "handler"
        });
        assert!(
            has_func,
            "Must extract export default function declaration"
        );
    }

    #[test]
    fn js_exported_arrow_function_is_extracted() {
        let p = parser();
        let code = "export const processOrder = async (order) => {\n  return order;\n};\n";
        let mut f = NamedTempFile::with_suffix(".js").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_func = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "processOrder"
        });
        assert!(
            has_func,
            "Must extract exported arrow function assigned to const"
        );
    }

    #[test]
    fn ts_interface_is_extracted_as_class_entity() {
        let p = parser();
        let code = "export interface PaymentGateway {\n  charge(amount: number): Promise<void>;\n}\n";
        let mut f = NamedTempFile::with_suffix(".ts").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, edges) = p.parse(f.path(), code).unwrap();

        let has_interface = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "PaymentGateway"
        });
        assert!(
            has_interface,
            "TypeScript interface must be extracted as Class entity"
        );

        let has_edge = edges.iter().any(|e| {
            e.relation == RelationType::Contains
                && e.target.contains("PaymentGateway")
        });
        assert!(has_edge, "Must produce Contains edge for interface");
    }

    #[test]
    fn ts_type_alias_is_extracted() {
        let p = parser();
        let code = "export type UserId = string;\nexport type Config = { host: string; port: number };\n";
        let mut f = NamedTempFile::with_suffix(".ts").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_user_id = nodes.iter().any(|n| n.name == "UserId");
        let has_config = nodes.iter().any(|n| n.name == "Config");

        assert!(has_user_id, "Must extract type alias UserId");
        assert!(has_config, "Must extract type alias Config");
    }

    #[test]
    fn ts_enum_is_extracted_as_class_entity() {
        let p = parser();
        let code = "export enum Direction {\n  Up,\n  Down,\n  Left,\n  Right,\n}\n";
        let mut f = NamedTempFile::with_suffix(".ts").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_enum = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Direction"
        });
        assert!(has_enum, "TypeScript enum must be extracted as Class entity");
    }

    #[test]
    fn java_annotated_method_is_extracted() {
        let p = parser();
        let code = r#"
public class UserController {
    @Override
    public String toString() {
        return "user";
    }

    @GetMapping("/users")
    public List<User> getUsers() {
        return List.of();
    }
}
"#;
        let mut f = NamedTempFile::with_suffix(".java").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_to_string = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("toString")
        });
        let has_get_users = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("getUsers")
        });

        assert!(has_to_string, "Must extract @Override annotated method");
        assert!(has_get_users, "Must extract @GetMapping annotated method");
    }

    #[test]
    fn java_interface_methods_are_extracted() {
        let p = parser();
        let code = r#"
public interface Repository<T> {
    T findById(Long id);
    void save(T entity);
    void delete(T entity);
}
"#;
        let mut f = NamedTempFile::with_suffix(".java").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_interface = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Repository"
        });
        assert!(has_interface, "Java interface must be extracted as Class");

        let has_find = nodes.iter().any(|n| n.name.contains("findById"));
        let has_save = nodes.iter().any(|n| n.name.contains("save"));
        assert!(has_find, "Must extract interface method findById");
        assert!(has_save, "Must extract interface method save");
    }

    #[test]
    fn java_enum_is_extracted() {
        let p = parser();
        let code = "public enum Status {\n    ACTIVE,\n    INACTIVE,\n    PENDING\n}\n";
        let mut f = NamedTempFile::with_suffix(".java").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_enum = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Status"
        });
        assert!(has_enum, "Java enum must be extracted as Class entity");
    }

    #[test]
    fn go_interface_is_extracted_as_class_entity() {
        let p = parser();
        let code = "package store\n\ntype Cache interface {\n\tGet(key string) ([]byte, error)\n\tSet(key string, value []byte) error\n}\n";
        let mut f = NamedTempFile::with_suffix(".go").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, edges) = p.parse(f.path(), code).unwrap();

        let has_interface = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Cache"
        });
        assert!(has_interface, "Go interface must be extracted as Class entity");

        let has_edge = edges.iter().any(|e| {
            e.relation == RelationType::Contains && e.target.contains("Cache")
        });
        assert!(has_edge, "Must produce Contains edge for interface");
    }

    #[test]
    fn go_init_function_is_extracted() {
        let p = parser();
        let code = "package main\n\nfunc init() {\n\tsetup()\n}\n";
        let mut f = NamedTempFile::with_suffix(".go").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_init = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "init"
        });
        assert!(has_init, "Go init() function must be extracted");
    }

    #[test]
    fn go_aliased_import_is_extracted() {
        let p = parser();
        let code = "package main\n\nimport f \"fmt\"\n\nfunc main() {\n\tf.Println(\"hi\")\n}\n";
        let mut f = NamedTempFile::with_suffix(".go").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, edges) = p.parse(f.path(), code).unwrap();

        let has_import = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "fmt"
        });
        assert!(has_import, "Aliased Go import must resolve to 'fmt'");

        let has_edge = edges.iter().any(|e| {
            e.relation == RelationType::Imports && e.target.contains("fmt")
        });
        assert!(has_edge, "Must produce Imports edge for aliased import");
    }

    #[test]
    fn rust_async_fn_is_extracted() {
        let p = parser();
        let code = "pub async fn fetch_user(id: u64) -> Result<User, Error> {\n    Ok(User::new(id))\n}\n";
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        let has_async_fn = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "fetch_user"
        });
        assert!(has_async_fn, "Rust async fn must be extracted");
    }

    #[test]
    fn multi_file_graph_maintains_consistent_ids() {
        let p = parser();

        let rs_code = "pub struct Engine;\npub fn start() {}\n";
        let mut f_rs = NamedTempFile::with_suffix(".rs").unwrap();
        f_rs.write_all(rs_code.as_bytes()).unwrap();

        let py_code = "class Engine:\n    def start(self):\n        pass\n";
        let mut f_py = NamedTempFile::with_suffix(".py").unwrap();
        f_py.write_all(py_code.as_bytes()).unwrap();

        let (nodes_rs, _) = p.parse(f_rs.path(), rs_code).unwrap();
        let (nodes_py, _) = p.parse(f_py.path(), py_code).unwrap();

        let ids_rs: Vec<&str> = nodes_rs.iter().map(|n| n.id.as_str()).collect();
        let ids_py: Vec<&str> = nodes_py.iter().map(|n| n.id.as_str()).collect();

        let overlap: Vec<&str> = ids_rs
            .iter()
            .filter(|id| ids_py.contains(id))
            .copied()
            .collect();

        assert!(
            overlap.is_empty(),
            "IDs from different files must not collide; found overlap: {:?}",
            overlap
        );
    }

    #[test]
    fn edge_source_and_target_reference_existing_nodes() {
        let p = parser();
        let code = r#"
use std::collections::HashMap;

pub struct Cache {
    data: HashMap<String, String>,
}

impl Cache {
    pub fn get(&self, key: &str) -> Option<&String> {
        self.data.get(key)
    }
}
"#;
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, edges) = p.parse(f.path(), code).unwrap();

        let node_ids: std::collections::HashSet<&str> =
            nodes.iter().map(|n| n.id.as_str()).collect();

        for edge in &edges {
            assert!(
                node_ids.contains(edge.source.as_str()),
                "Edge source '{}' does not reference any extracted node",
                edge.source
            );
        }
    }

    #[test]
    fn node_line_numbers_are_within_file_bounds() {
        let p = parser();
        let code = "fn a() {}\nfn b() {}\nfn c() {}\nfn d() {}\n";
        let total_lines = code.lines().count();
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes, _) = p.parse(f.path(), code).unwrap();

        for node in nodes.iter().skip(1) {
            assert!(
                node.line_start >= 1,
                "Node '{}' line_start {} is below 1",
                node.name,
                node.line_start
            );
            assert!(
                node.line_end <= total_lines,
                "Node '{}' line_end {} exceeds file length {}",
                node.name,
                node.line_end,
                total_lines
            );
            assert!(
                node.line_start <= node.line_end,
                "Node '{}' has line_start {} > line_end {}",
                node.name,
                node.line_start,
                node.line_end
            );
        }
    }

    #[test]
    fn reparse_same_content_is_idempotent() {
        let p = parser();
        let code = "pub struct A;\npub fn run() {}\n";
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (nodes_1, edges_1) = p.parse(f.path(), code).unwrap();
        let (nodes_2, edges_2) = p.parse(f.path(), code).unwrap();

        assert_eq!(nodes_1.len(), nodes_2.len());
        assert_eq!(edges_1.len(), edges_2.len());

        for (n1, n2) in nodes_1.iter().zip(nodes_2.iter()) {
            assert_eq!(n1.id, n2.id);
            assert_eq!(n1.name, n2.name);
            assert_eq!(n1.signature, n2.signature);
        }
    }

    #[test]
    fn empty_file_produces_only_file_node() {
        let p = parser();
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(b"").unwrap();

        let (nodes, edges) = p.parse(f.path(), "").unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].entity_type, EntityType::File);
        assert!(edges.is_empty());
    }

    #[test]
    fn binary_like_content_does_not_panic() {
        let p = parser();
        let garbage_bytes: Vec<u8> = vec![0x00, 0x01, 0x02, 0xff, 0xfe, 0xfd];
        let garbage = String::from_utf8_lossy(&garbage_bytes);

        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(garbage.as_bytes()).unwrap();

        let result = p.parse(f.path(), &garbage);
        assert!(
            result.is_ok() || result.is_err(),
            "Parser must not panic on binary content"
        );
    }

    #[test]
    fn large_file_does_not_degrade() {
        let p = parser();
        let mut code = String::with_capacity(50_000);
        for i in 0..500 {
            code.push_str(&format!("pub fn func_{}() {{}}\n", i));
        }
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let start = std::time::Instant::now();
        let (nodes, _) = p.parse(f.path(), &code).unwrap();
        let elapsed = start.elapsed();

        assert!(
            nodes.len() >= 500,
            "Expected at least 500 function nodes, got {}",
            nodes.len()
        );
        assert!(
            elapsed.as_millis() < 5000,
            "Parsing 500 functions took {}ms, exceeds 5s budget",
            elapsed.as_millis()
        );
    }

    fn p() -> UniversalCodeParser {
        UniversalCodeParser::new().expect("init")
    }

    fn parse_str(parser: &UniversalCodeParser, code: &str, ext: &str) -> (Vec<CodeNode>, Vec<Edge>) {
        let mut f = NamedTempFile::with_suffix(ext).unwrap();
        f.write_all(code.as_bytes()).unwrap();
        parser.parse(f.path(), code).unwrap()
    }

    #[test]
    fn python_aliased_import_extracts_module_name() {
        let code = "import numpy as np\nimport pandas as pd\n";
        let (nodes, edges) = parse_str(&p(), code, ".py");

        let np = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "numpy"
        });
        let pd = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "pandas"
        });
        assert!(np, "Aliased import must resolve to module name 'numpy'");
        assert!(pd, "Aliased import must resolve to module name 'pandas'");

        let import_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Imports)
            .count();
        assert!(import_edges >= 2, "Must produce Imports edges for aliased imports");
    }

    #[test]
    fn python_inheritance_from_attribute_superclass() {
        let code = "import base\n\nclass Child(base.BaseClass):\n    pass\n";
        let (nodes, edges) = parse_str(&p(), code, ".py");

        let has_class = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Child"
        });
        assert!(has_class, "Must extract class with attribute superclass");

        let has_inherits = edges.iter().any(|e| e.relation == RelationType::Inherits);
        assert!(has_inherits, "Must produce Inherits edge for attribute superclass");
    }

    #[test]
    fn python_function_with_return_type_annotation() {
        let code = "def compute(x: int) -> float:\n    return float(x)\n";
        let (nodes, _) = parse_str(&p(), code, ".py");

        let func = nodes.iter().find(|n| {
            n.entity_type == EntityType::Function && n.name == "compute"
        });
        assert!(func.is_some(), "Must extract function with return type");
        assert!(
            func.unwrap().signature.contains("->"),
            "Signature must include return type annotation, got: '{}'",
            func.unwrap().signature
        );
    }

    #[test]
    fn python_decorated_method_inside_class() {
        let code = r#"
class Service:
    @staticmethod
    def create():
        pass

    @property
    def name(self):
        return "svc"
"#;
        let (nodes, _) = parse_str(&p(), code, ".py");

        let has_create = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "Service.create"
        });
        let has_name = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "Service.name"
        });
        assert!(has_create, "Must extract @staticmethod decorated method");
        assert!(has_name, "Must extract @property decorated method");
    }

    #[test]
    fn python_from_import_with_dotted_module() {
        let code = "from os.path import join, exists\nfrom collections.abc import Mapping\n";
        let (nodes, edges) = parse_str(&p(), code, ".py");

        let has_os_path = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "os.path"
        });
        let has_collections = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "collections.abc"
        });
        assert!(has_os_path, "Must extract dotted from-import module");
        assert!(has_collections, "Must extract nested from-import module");

        let import_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Imports)
            .count();
        assert!(import_edges >= 2);
    }

    #[test]
    fn python_multiple_inheritance_produces_multiple_edges() {
        let code = "class A:\n    pass\n\nclass B:\n    pass\n\nclass C(A, B):\n    pass\n";
        let (_, edges) = parse_str(&p(), code, ".py");

        let inherits_count = edges.iter()
            .filter(|e| e.relation == RelationType::Inherits)
            .count();
        assert!(
            inherits_count >= 2,
            "Multiple inheritance must produce >= 2 Inherits edges, got {}",
            inherits_count
        );
    }

    #[test]
    fn ts_interface_enum_type_alias_all_extracted() {
        let code = r#"
export interface Serializable {
    serialize(): string;
}
export enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}
export type Callback = (err: Error | null) => void;
export type Config = { host: string; port: number };
"#;
        let (nodes, edges) = parse_str(&p(), code, ".ts");

        let has_iface = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Serializable"
        });
        let has_enum = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "LogLevel"
        });
        let has_callback = nodes.iter().any(|n| n.name == "Callback");
        let has_config = nodes.iter().any(|n| n.name == "Config");

        assert!(has_iface, "Must extract TS interface");
        assert!(has_enum, "Must extract TS enum");
        assert!(has_callback, "Must extract TS type alias Callback");
        assert!(has_config, "Must extract TS type alias Config");

        let contains_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Contains)
            .count();
        assert!(contains_edges >= 4, "Must produce Contains edges for all 4 entities");
    }

    #[test]
    fn js_class_extends_produces_inherits_edge() {
        let code = "class Base {}\nclass Derived extends Base {\n  run() {}\n}\n";
        let (nodes, edges) = parse_str(&p(), code, ".js");

        let has_derived = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Derived"
        });
        assert!(has_derived);

        let has_inherits = edges.iter().any(|e| {
            e.relation == RelationType::Inherits
                && e.target.contains("Base")
        });
        assert!(has_inherits, "Must produce Inherits edge for extends");
    }

    #[test]
    fn js_class_expression_assigned_to_let() {
        let code = "let Widget = class {\n  render() { return '<div/>'; }\n};\n";
        let (nodes, _) = parse_str(&p(), code, ".js");

        let has_widget = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Widget"
        });
        assert!(has_widget, "Must extract class expression assigned to let");
    }

    #[test]
    fn js_function_expression_assigned_to_const() {
        let code = "const handler = function(req, res) {\n  res.end();\n};\n";
        let (nodes, _) = parse_str(&p(), code, ".js");

        let has_fn = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "handler"
        });
        assert!(has_fn, "Must extract function expression assigned to const");
    }

    #[test]
    fn js_export_wrappers_are_traversed() {
        let code = r#"
export function serve() { return 1; }
export const compute = (x) => x * 2;
export default class App {}
"#;
        let (nodes, _) = parse_str(&p(), code, ".js");

        let has_serve = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "serve"
        });
        let has_compute = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "compute"
        });
        assert!(has_serve, "Must extract exported function");
        assert!(has_compute, "Must extract exported arrow function");
    }

    #[test]
    fn js_class_methods_are_extracted_with_class_prefix() {
        let code = r#"
class Calculator {
    add(a, b) { return a + b; }
    subtract(a, b) { return a - b; }
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".js");

        let has_add = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "Calculator.add"
        });
        let has_sub = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "Calculator.subtract"
        });
        assert!(has_add, "Must extract method with class prefix");
        assert!(has_sub, "Must extract second method with class prefix");

        let contains_from_class = edges.iter().any(|e| {
            e.relation == RelationType::Contains
                && e.source.contains("Calculator")
        });
        assert!(contains_from_class, "Method Contains edge must originate from class node");
    }

    #[test]
    fn ts_class_implements_produces_heritage() {
        let code = r#"
class Controller extends Base {
    handle() {}
}
"#;
        let (_nodes, edges) = parse_str(&p(), code, ".ts");

        let has_inherits = edges.iter().any(|e| e.relation == RelationType::Inherits);
        assert!(has_inherits, "TS class extends must produce Inherits edge");
    }

    #[test]
    fn java_enum_with_methods_is_fully_extracted() {
        let code = r#"
public enum Direction {
    NORTH, SOUTH, EAST, WEST;

    public String label() {
        return name().toLowerCase();
    }
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".java");

        let has_enum = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Direction"
        });
        assert!(has_enum, "Java enum must be extracted as Class");

        let has_method = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("label")
        });
        assert!(has_method, "Enum method must be extracted");
    }

    #[test]
    fn java_interface_with_abstract_methods() {
        let code = r#"
public interface Repository<T> {
    T findById(Long id);
    void save(T entity);
    void deleteById(Long id);
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".java");

        let has_iface = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Repository"
        });
        assert!(has_iface, "Java interface must be extracted as Class");

        let has_find = nodes.iter().any(|n| n.name.contains("findById"));
        let has_save = nodes.iter().any(|n| n.name.contains("save"));
        let has_delete = nodes.iter().any(|n| n.name.contains("deleteById"));
        assert!(has_find, "Must extract interface method findById");
        assert!(has_save, "Must extract interface method save");
        assert!(has_delete, "Must extract interface method deleteById");

        let contains_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Contains)
            .count();
        assert!(contains_edges >= 3, "Must produce Contains edges for interface methods");
    }

    #[test]
    fn java_class_implements_interface_produces_signature() {
        let code = r#"
public class UserService implements Serializable, Cloneable {
    public void process() {}
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".java");

        let svc = nodes.iter().find(|n| {
            n.entity_type == EntityType::Class && n.name == "UserService"
        });
        assert!(svc.is_some(), "Must extract class with implements");
        assert!(
            svc.unwrap().signature.contains("Serializable"),
            "Signature must include implemented interface, got: '{}'",
            svc.unwrap().signature
        );
    }

    #[test]
    fn java_import_with_scoped_identifier() {
        let code = "import java.util.concurrent.CompletableFuture;\nimport java.io.Serializable;\n\npublic class Main {}\n";
        let (nodes, edges) = parse_str(&p(), code, ".java");

        let has_cfu = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import
                && n.name.contains("java.util.concurrent")
        });
        let has_ser = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name.contains("java.io")
        });
        assert!(has_cfu, "Must extract deep scoped import");
        assert!(has_ser, "Must extract shallow scoped import");

        let import_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Imports)
            .count();
        assert!(import_edges >= 2);
    }

    #[test]
    fn java_class_extends_produces_inherits_edge() {
        let code = r#"
public class Animal {}
public class Dog extends Animal {
    public void bark() {}
}
"#;
        let (_, edges) = parse_str(&p(), code, ".java");

        let has_inherits = edges.iter().any(|e| {
            e.relation == RelationType::Inherits && e.target.contains("Animal")
        });
        assert!(has_inherits, "Java extends must produce Inherits edge");
    }

    #[test]
    fn java_method_signature_includes_params() {
        let code = r#"
public class Math {
    public int add(int a, int b) {
        return a + b;
    }
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".java");

        let method = nodes.iter().find(|n| {
            n.entity_type == EntityType::Function && n.name.contains("add")
        });
        assert!(method.is_some());
        assert!(
            method.unwrap().signature.contains("int"),
            "Method signature must include parameter types, got: '{}'",
            method.unwrap().signature
        );
    }

    #[test]
    fn go_method_with_pointer_receiver() {
        let code = r#"package svc

type Handler struct {
    Path string
}

func (h *Handler) Serve() {
}

func (h Handler) String() string {
    return h.Path
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".go");

        let has_serve = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("Handler.Serve")
        });
        let has_string = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("Handler.String")
        });
        assert!(has_serve, "Must extract method with pointer receiver *Handler");
        assert!(has_string, "Must extract method with value receiver Handler");
    }

    #[test]
    fn go_interface_type_has_interface_signature() {
        let code = r#"package store

type Reader interface {
    Read(p []byte) (int, error)
}

type Writer struct {
    Buf []byte
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".go");

        let reader = nodes.iter().find(|n| n.name == "Reader");
        let writer = nodes.iter().find(|n| n.name == "Writer");

        assert!(reader.is_some(), "Must extract Go interface");
        assert!(writer.is_some(), "Must extract Go struct");

        assert!(
            reader.unwrap().signature.contains("interface"),
            "Interface signature must contain 'interface', got: '{}'",
            reader.unwrap().signature
        );
        assert!(
            writer.unwrap().signature.contains("struct"),
            "Struct signature must contain 'struct', got: '{}'",
            writer.unwrap().signature
        );
    }

    #[test]
    fn go_single_import_without_parens() {
        let code = "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfmt.Println(\"ok\")\n}\n";
        let (nodes, edges) = parse_str(&p(), code, ".go");

        let has_fmt = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "fmt"
        });
        assert!(has_fmt, "Must extract single Go import without parens");

        let has_edge = edges.iter().any(|e| {
            e.relation == RelationType::Imports && e.target.contains("fmt")
        });
        assert!(has_edge, "Must produce Imports edge for single import");
    }

    #[test]
    fn go_grouped_imports_all_extracted() {
        let code = r#"package main

import (
    "fmt"
    "os"
    "strings"
)

func main() {}
"#;
        let (nodes, _) = parse_str(&p(), code, ".go");

        let import_names: Vec<&str> = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Import)
            .map(|n| n.name.as_str())
            .collect();

        assert!(import_names.contains(&"fmt"), "Must extract fmt from grouped import");
        assert!(import_names.contains(&"os"), "Must extract os from grouped import");
        assert!(import_names.contains(&"strings"), "Must extract strings from grouped import");
    }

    /// trim de paréntesis en extract_go_nodes.
    #[test]
    fn go_method_receiver_name_is_cleaned() {
        let code = "package x\n\ntype T struct{}\n\nfunc (t T) Run() {}\n";
        let (nodes, _) = parse_str(&p(), code, ".go");

        let has_run = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "T.Run"
        });
        assert!(has_run, "Receiver type must be cleaned to 'T', not '(t T)'");
    }

    #[test]
    fn go_function_signature_includes_params() {
        let code = "package x\n\nfunc Add(a int, b int) int {\n\treturn a + b\n}\n";
        let (nodes, _) = parse_str(&p(), code, ".go");

        let func = nodes.iter().find(|n| n.name == "Add");
        assert!(func.is_some());
        assert!(
            func.unwrap().signature.contains("int"),
            "Go function signature must include params, got: '{}'",
            func.unwrap().signature
        );
    }

    #[test]
    fn rust_mod_declarations_are_extracted() {
        let code = "pub mod handlers;\npub mod middleware;\nmod internal;\npub mod api;\n";
        let (nodes, edges) = parse_str(&p(), code, ".rs");

        let has_handlers = nodes.iter().any(|n| n.name == "handlers");
        let has_middleware = nodes.iter().any(|n| n.name == "middleware");
        let has_internal = nodes.iter().any(|n| n.name == "internal");
        let has_api = nodes.iter().any(|n| n.name == "api");

        assert!(has_handlers, "Must extract pub mod handlers");
        assert!(has_middleware, "Must extract pub mod middleware");
        assert!(has_internal, "Must extract private mod internal");
        assert!(has_api, "Must extract pub mod api");

        let contains_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Contains)
            .count();
        assert!(contains_edges >= 4, "Must produce Contains edges for all mods");
    }

    #[test]
    fn rust_function_with_return_type_in_signature() {
        let code = "pub fn divide(a: f64, b: f64) -> Result<f64, String> {\n    Ok(a / b)\n}\n";
        let (nodes, _) = parse_str(&p(), code, ".rs");

        let func = nodes.iter().find(|n| n.name == "divide");
        assert!(func.is_some());
        assert!(
            func.unwrap().signature.contains("->"),
            "Rust fn signature must include return type, got: '{}'",
            func.unwrap().signature
        );
    }

    #[test]
    fn rust_impl_block_methods_get_type_prefix() {
        let code = r#"
pub struct Cache {
    data: Vec<u8>,
}

impl Cache {
    pub fn new() -> Self {
        Self { data: vec![] }
    }

    pub fn get(&self, idx: usize) -> Option<u8> {
        self.data.get(idx).copied()
    }
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".rs");

        let has_new = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "Cache::new"
        });
        let has_get = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "Cache::get"
        });
        assert!(has_new, "Must extract impl method Cache::new");
        assert!(has_get, "Must extract impl method Cache::get");

        let class_to_method = edges.iter().any(|e| {
            e.relation == RelationType::Contains
                && e.source.contains("Cache")
                && e.target.contains("new")
        });
        assert!(class_to_method, "Contains edge must go from class to method");
    }

    #[test]
    fn rust_struct_enum_trait_signatures_are_correct() {
        let code = r#"
pub struct Point { x: f64, y: f64 }
pub enum Color { Red, Green, Blue }
pub trait Drawable { fn draw(&self); }
"#;
        let (nodes, _) = parse_str(&p(), code, ".rs");

        let point = nodes.iter().find(|n| n.name == "Point");
        let color = nodes.iter().find(|n| n.name == "Color");
        let drawable = nodes.iter().find(|n| n.name == "Drawable");

        assert!(point.unwrap().signature.starts_with("struct"));
        assert!(color.unwrap().signature.starts_with("enum"));
        assert!(drawable.unwrap().signature.starts_with("trait"));
    }

    #[test]
    fn rust_use_with_nested_paths() {
        let code = "use std::collections::{HashMap, HashSet};\nuse crate::config::Settings;\n";
        let (nodes, edges) = parse_str(&p(), code, ".rs");

        let import_count = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Import)
            .count();
        assert!(import_count >= 2, "Must extract both use declarations");

        let import_edges = edges.iter()
            .filter(|e| e.relation == RelationType::Imports)
            .count();
        assert!(import_edges >= 2);
    }

    #[test]
    fn rust_impl_trait_for_type_extracts_methods() {
        let code = r#"
pub struct JsonCodec;

pub trait Codec {
    fn encode(&self, data: &[u8]) -> Vec<u8>;
    fn decode(&self, data: &[u8]) -> Vec<u8>;
}

impl Codec for JsonCodec {
    fn encode(&self, data: &[u8]) -> Vec<u8> {
        data.to_vec()
    }
    fn decode(&self, data: &[u8]) -> Vec<u8> {
        data.to_vec()
    }
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".rs");

        let has_struct = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "JsonCodec"
        });
        let has_trait = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Codec"
        });
        let has_encode = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("encode")
        });
        let has_decode = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name.contains("decode")
        });

        assert!(has_struct, "Must extract struct");
        assert!(has_trait, "Must extract trait");
        assert!(has_encode, "Must extract encode from impl Trait for Type");
        assert!(has_decode, "Must extract decode from impl Trait for Type");
    }

    #[test]
    fn rust_async_fn_with_lifetime_and_generics() {
        let code = "pub async fn fetch<'a, T>(url: &'a str) -> Result<T, Box<dyn std::error::Error>> {\n    todo!()\n}\n";
        let (nodes, _) = parse_str(&p(), code, ".rs");

        let has_fn = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "fetch"
        });
        assert!(has_fn, "Must extract async fn with generics");
    }

    #[test]
    fn regex_fallback_java_class_and_method() {
        let parser = p();
        let code = "public class OrderService {\n    public void process() {\n    }\n}\nimport java.util.List;\n";
        let (nodes, edges) = parser
            .parse_with_regex(Path::new("Order.java"), code, ".java", "file:Order.java")
            .unwrap();

        let has_class = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "OrderService"
        });
        let has_import = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name.contains("java.util")
        });
        assert!(has_class, "Java regex must extract class");
        assert!(has_import, "Java regex must extract import");
        assert!(!edges.is_empty());
    }

    #[test]
    fn regex_fallback_go_struct_and_func() {
        let parser = p();
        let code = "type Config struct {\n\tHost string\n}\n\nfunc NewConfig() *Config {\n\treturn nil\n}\n\nimport \"fmt\"\n";
        let (nodes, edges) = parser
            .parse_with_regex(Path::new("main.go"), code, ".go", "file:main.go")
            .unwrap();

        let has_struct = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Config"
        });
        let has_func = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "NewConfig"
        });
        let has_import = nodes.iter().any(|n| n.entity_type == EntityType::Import);
        assert!(has_struct, "Go regex must extract struct");
        assert!(has_func, "Go regex must extract func");
        assert!(has_import, "Go regex must extract import");
        assert!(!edges.is_empty());
    }

    #[test]
    fn regex_fallback_js_all_three_patterns() {
        let parser = p();
        let code = "class Widget {}\nfunction render() {}\nimport { x } from 'module';\n";
        let (nodes, edges) = parser
            .parse_with_regex(Path::new("app.js"), code, ".js", "file:app.js")
            .unwrap();

        let has_class = nodes.iter().any(|n| n.entity_type == EntityType::Class);
        let has_func = nodes.iter().any(|n| n.entity_type == EntityType::Function);
        let has_import = nodes.iter().any(|n| n.entity_type == EntityType::Import);
        assert!(has_class, "JS regex must extract class");
        assert!(has_func, "JS regex must extract function");
        assert!(has_import, "JS regex must extract import");
        assert!(!edges.is_empty());
    }

    #[test]
    fn regex_fallback_rust_all_three_patterns() {
        let parser = p();
        let code = "pub struct Node;\npub fn walk() {}\nuse std::io;\n";
        let (nodes, edges) = parser
            .parse_with_regex(Path::new("tree.rs"), code, ".rs", "file:tree.rs")
            .unwrap();

        let has_struct = nodes.iter().any(|n| n.entity_type == EntityType::Class);
        let has_func = nodes.iter().any(|n| n.entity_type == EntityType::Function);
        let has_import = nodes.iter().any(|n| n.entity_type == EntityType::Import);
        assert!(has_struct, "Rust regex must extract struct");
        assert!(has_func, "Rust regex must extract fn");
        assert!(has_import, "Rust regex must extract use");
        assert!(!edges.is_empty());
    }

    #[test]
    fn regex_fallback_go_grouped_import_second_capture() {
        let parser = p();
        let code = "import (\"net/http\")\n";
        let (nodes, _) = parser
            .parse_with_regex(Path::new("srv.go"), code, ".go", "file:srv.go")
            .unwrap();

        let has_import = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "net/http"
        });
        assert!(has_import, "Go regex must extract import from parenthesized form");
    }

    #[test]
    fn regex_fallback_ignores_non_matching_lines() {
        let parser = p();
        let code = "// just a comment\nlet x = 42;\n\nclass Real {}\n";
        let (nodes, _) = parser
            .parse_with_regex(Path::new("a.js"), code, ".js", "file:a.js")
            .unwrap();

        let class_count = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Class)
            .count();
        assert_eq!(class_count, 1, "Only one class should be extracted");
    }

    #[test]
    fn tree_sitter_failure_falls_back_to_regex() {
        let parser = p();
        let code = "pub struct Ok;\nfn broken( {{{\n";
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();
        let result = parser.parse(f.path(), code);
        assert!(result.is_ok(), "Parser must not fail on syntax errors");
    }

    #[test]
    fn file_without_extension_returns_only_file_node() {
        let parser = p();
        let code = "some content";
        let path = Path::new("Makefile");
        let (nodes, edges) = parser.parse(path, code).unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].entity_type, EntityType::File);
        assert!(edges.is_empty());
    }

    #[test]
    fn parse_with_empty_source_and_valid_extension() {
        let parser = p();
        let mut f = NamedTempFile::with_suffix(".py").unwrap();
        f.write_all(b"").unwrap();
        let (nodes, edges) = parser.parse(f.path(), "").unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].entity_type, EntityType::File);
        assert_eq!(nodes[0].line_end, 0);
        assert!(edges.is_empty());
    }

    #[test]
    fn production_python_microservice_full_parse() {
        let code = r#"
import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

@dataclass
class User:
    id: int
    name: str
    email: str

class UserRepository:
    def __init__(self, db):
        self.db = db

    def find_by_id(self, user_id: int) -> Optional[User]:
        return self.db.get(user_id)

    def save(self, user: User) -> None:
        self.db.put(user)

class AdminRepository(UserRepository):
    def find_admins(self) -> List[User]:
        return []

async def create_user(name: str, email: str) -> User:
    return User(id=0, name=name, email=email)
"#;
        let (nodes, edges) = parse_str(&p(), code, ".py");

        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"User"), "Must extract @dataclass User");
        assert!(names.contains(&"UserRepository"));
        assert!(names.contains(&"AdminRepository"));
        assert!(names.contains(&"UserRepository.find_by_id"));
        assert!(names.contains(&"UserRepository.save"));
        assert!(names.contains(&"AdminRepository.find_admins"));
        assert!(names.contains(&"create_user"));

        let import_count = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Import)
            .count();
        assert!(import_count >= 3, "Must extract logging, dataclass, typing imports");

        let has_inherits = edges.iter().any(|e| {
            e.relation == RelationType::Inherits
        });
        assert!(has_inherits, "AdminRepository must inherit from UserRepository");

        for node in nodes.iter().skip(1) {
            assert!(!node.file_path.is_empty(), "Node '{}' missing file_path", node.name);
        }

        let total = code.lines().count();
        for node in nodes.iter().skip(1) {
            assert!(node.line_start >= 1);
            assert!(node.line_end <= total);
            assert!(node.line_start <= node.line_end);
        }
    }

    #[test]
    fn production_typescript_module_full_parse() {
        let code = r#"
import { EventEmitter } from 'events';

export interface Serializable {
    serialize(): string;
    deserialize(data: string): void;
}

export enum EventType {
    Click = 'click',
    Hover = 'hover',
}

export type Handler = (event: EventType) => void;

export class Widget extends EventEmitter implements Serializable {
    private handlers: Map<string, Handler> = new Map();

    serialize(): string {
        return JSON.stringify(this);
    }

    deserialize(data: string): void {
        Object.assign(this, JSON.parse(data));
    }
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".ts");

        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"Serializable"), "Must extract interface");
        assert!(names.contains(&"EventType"), "Must extract enum");
        assert!(names.contains(&"Handler"), "Must extract type alias");
        assert!(names.contains(&"Widget"), "Must extract class");
        assert!(names.contains(&"Widget.serialize"), "Must extract method");
        assert!(names.contains(&"Widget.deserialize"), "Must extract method");

        let has_inherits = edges.iter().any(|e| e.relation == RelationType::Inherits);
        assert!(has_inherits, "Widget extends EventEmitter must produce Inherits");

        let has_import = nodes.iter().any(|n| {
            n.entity_type == EntityType::Import && n.name == "events"
        });
        assert!(has_import, "Must extract import from 'events'");
    }

    #[test]
    fn production_java_service_full_parse() {
        let code = r#"
import java.util.List;
import java.util.Optional;

public enum Status {
    ACTIVE,
    INACTIVE
}

public interface Repository<T> {
    Optional<T> findById(Long id);
    List<T> findAll();
    void save(T entity);
}

public class UserRepository implements Repository<User> {
    @Override
    public Optional<User> findById(Long id) {
        return Optional.empty();
    }

    @Override
    public List<User> findAll() {
        return List.of();
    }

    @Override
    public void save(User entity) {
    }
}
"#;
        let (nodes, _edges) = parse_str(&p(), code, ".java");

        let has_enum = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Status"
        });
        let has_iface = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "Repository"
        });
        let has_class = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "UserRepository"
        });
        assert!(has_enum, "Must extract Java enum");
        assert!(has_iface, "Must extract Java interface");
        assert!(has_class, "Must extract Java class");

        let has_find = nodes.iter().any(|n| n.name.contains("findById"));
        let has_find_all = nodes.iter().any(|n| n.name.contains("findAll"));
        let has_save = nodes.iter().any(|n| n.name.contains("save"));
        assert!(has_find, "Must extract interface/class method findById");
        assert!(has_find_all, "Must extract findAll");
        assert!(has_save, "Must extract save");

        let import_count = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Import)
            .count();
        assert!(import_count >= 2, "Must extract both Java imports");
    }

    #[test]
    fn production_go_package_full_parse() {
        let code = r#"package cache

import (
    "fmt"
    "sync"
    "time"
)

type Entry struct {
    Value     interface{}
    ExpiresAt time.Time
}

type Store interface {
    Get(key string) (interface{}, error)
    Set(key string, value interface{}, ttl time.Duration) error
    Delete(key string) error
}

type MemoryStore struct {
    mu      sync.RWMutex
    entries map[string]*Entry
}

func NewMemoryStore() *MemoryStore {
    return &MemoryStore{entries: make(map[string]*Entry)}
}

func (s *MemoryStore) Get(key string) (interface{}, error) {
    s.mu.RLock()
    defer s.mu.RUnlock()
    entry, ok := s.entries[key]
    if !ok {
        return nil, fmt.Errorf("key not found: %s", key)
    }
    return entry.Value, nil
}

func (s *MemoryStore) Set(key string, value interface{}, ttl time.Duration) error {
    s.mu.Lock()
    defer s.mu.Unlock()
    s.entries[key] = &Entry{Value: value, ExpiresAt: time.Now().Add(ttl)}
    return nil
}

func (s *MemoryStore) Delete(key string) error {
    s.mu.Lock()
    defer s.mu.Unlock()
    delete(s.entries, key)
    return nil
}
"#;
        let (nodes, _edges) = parse_str(&p(), code, ".go");

        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"Entry"), "Must extract struct Entry");
        assert!(names.contains(&"Store"), "Must extract interface Store");
        assert!(names.contains(&"MemoryStore"), "Must extract struct MemoryStore");
        assert!(names.contains(&"NewMemoryStore"), "Must extract constructor");
        assert!(names.contains(&"MemoryStore.Get"), "Must extract method Get");
        assert!(names.contains(&"MemoryStore.Set"), "Must extract method Set");
        assert!(names.contains(&"MemoryStore.Delete"), "Must extract method Delete");

        let import_names: Vec<&str> = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Import)
            .map(|n| n.name.as_str())
            .collect();
        assert!(import_names.contains(&"fmt"));
        assert!(import_names.contains(&"sync"));
        assert!(import_names.contains(&"time"));

        let store_node = nodes.iter().find(|n| n.name == "Store").unwrap();
        assert!(store_node.signature.contains("interface"));

        for node in nodes.iter().skip(1) {
            assert!(!node.file_path.is_empty(), "Go node '{}' missing file_path", node.name);
        }
    }

    #[test]
    fn production_rust_crate_full_parse() {
        let code = r#"
pub mod handlers;
pub mod middleware;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub struct AppState {
    pub cache: HashMap<String, String>,
}

pub enum AppError {
    NotFound,
    Unauthorized,
    Internal(String),
}

pub trait Handler {
    fn handle(&self, req: &str) -> Result<String, AppError>;
    fn name(&self) -> &str;
}

impl AppState {
    pub fn new() -> Self {
        Self { cache: HashMap::new() }
    }

    pub fn get(&self, key: &str) -> Option<&String> {
        self.cache.get(key)
    }
}

impl Handler for AppState {
    fn handle(&self, req: &str) -> Result<String, AppError> {
        Ok(req.to_string())
    }

    fn name(&self) -> &str {
        "app_state"
    }
}

pub async fn start_server(addr: &str) -> Result<(), AppError> {
    Ok(())
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".rs");

        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"handlers"), "Must extract mod handlers");
        assert!(names.contains(&"middleware"), "Must extract mod middleware");
        assert!(names.contains(&"AppState"), "Must extract struct");
        assert!(names.contains(&"AppError"), "Must extract enum");
        assert!(names.contains(&"Handler"), "Must extract trait");
        assert!(names.contains(&"AppState::new"), "Must extract impl method");
        assert!(names.contains(&"AppState::get"), "Must extract impl method");
        assert!(names.contains(&"start_server"), "Must extract async fn");

        let has_use = nodes.iter().any(|n| n.entity_type == EntityType::Import);
        assert!(has_use, "Must extract use declarations");

        let struct_node = nodes.iter().find(|n| n.name == "AppState").unwrap();
        assert!(struct_node.signature.starts_with("struct"));
        let enum_node = nodes.iter().find(|n| n.name == "AppError").unwrap();
        assert!(enum_node.signature.starts_with("enum"));
        let trait_node = nodes.iter().find(|n| n.name == "Handler").unwrap();
        assert!(trait_node.signature.starts_with("trait"));

        // Integridad referencial
        let node_ids: std::collections::HashSet<&str> =
            nodes.iter().map(|n| n.id.as_str()).collect();
        for edge in &edges {
            assert!(
                node_ids.contains(edge.source.as_str()),
                "Edge source '{}' must reference existing node",
                edge.source
            );
        }
    }

    #[test]
    fn production_idempotency_with_complex_file() {
        let parser = p();
        let code = r#"
use std::io;

pub struct Config {
    pub host: String,
    pub port: u16,
}

pub enum Mode {
    Dev,
    Prod,
}

impl Config {
    pub fn new(host: &str, port: u16) -> Self {
        Self { host: host.to_string(), port }
    }
}

pub async fn serve(cfg: &Config) -> io::Result<()> {
    Ok(())
}
"#;
        let mut f = NamedTempFile::with_suffix(".rs").unwrap();
        f.write_all(code.as_bytes()).unwrap();

        let (n1, e1) = parser.parse(f.path(), code).unwrap();
        let (n2, e2) = parser.parse(f.path(), code).unwrap();
        let (n3, e3) = parser.parse(f.path(), code).unwrap();

        assert_eq!(n1.len(), n2.len());
        assert_eq!(n2.len(), n3.len());
        assert_eq!(e1.len(), e2.len());
        assert_eq!(e2.len(), e3.len());

        for ((a, b), c) in n1.iter().zip(n2.iter()).zip(n3.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(b.id, c.id);
            assert_eq!(a.content_hash, b.content_hash);
            assert_eq!(b.content_hash, c.content_hash);
        }
    }

    #[test]
    fn production_no_id_collision_across_same_language_files() {
        let parser = p();

        let code_a = "pub struct Engine;\npub fn start() {}\n";
        let code_b = "pub struct Engine;\npub fn start() {}\n";

        let mut fa = NamedTempFile::with_suffix(".rs").unwrap();
        fa.write_all(code_a.as_bytes()).unwrap();
        let mut fb = NamedTempFile::with_suffix(".rs").unwrap();
        fb.write_all(code_b.as_bytes()).unwrap();

        let (nodes_a, _) = parser.parse(fa.path(), code_a).unwrap();
        let (nodes_b, _) = parser.parse(fb.path(), code_b).unwrap();

        let ids_a: std::collections::HashSet<&str> =
            nodes_a.iter().map(|n| n.id.as_str()).collect();
        let ids_b: std::collections::HashSet<&str> =
            nodes_b.iter().map(|n| n.id.as_str()).collect();

        let overlap: Vec<&&str> = ids_a.intersection(&ids_b).collect();
        assert!(
            overlap.is_empty(),
            "Same-name entities in different files must not collide: {:?}",
            overlap
        );
    }

    #[test]
    fn production_comments_only_file_produces_no_entities() {
        let code = "// This is a comment\n// Another comment\n\n/* Block comment */\n";
        let (nodes, edges) = parse_str(&p(), code, ".rs");

        assert_eq!(nodes.len(), 1, "Only file node expected");
        assert_eq!(nodes[0].entity_type, EntityType::File);
        assert!(edges.is_empty());
    }

    #[test]
    fn production_only_file_node_has_content_hash() {
        let code = "pub struct A;\npub fn f() {}\nuse std::io;\n";
        let (nodes, _) = parse_str(&p(), code, ".rs");

        assert!(!nodes[0].content_hash.is_empty(), "File node must have hash");
        for node in nodes.iter().skip(1) {
            assert!(
                node.content_hash.is_empty(),
                "Non-file node '{}' should have empty content_hash",
                node.name
            );
        }
    }

    #[test]
    fn production_mixed_entities_stress() {
        let mut code = String::with_capacity(20_000);
        for i in 0..100 {
            code.push_str(&format!("pub struct S{} {{ x: i32 }}\n", i));
            code.push_str(&format!("pub fn f{}() {{}}\n", i));
            code.push_str(&format!("pub mod m{};\n", i));
        }
        let (nodes, edges) = parse_str(&p(), &code, ".rs");

        let struct_count = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Class)
            .count();
        let func_count = nodes.iter()
            .filter(|n| n.entity_type == EntityType::Function)
            .count();
        let mod_count = nodes.iter()
            .filter(|n| n.signature.starts_with("mod "))
            .count();

        assert!(struct_count >= 100, "Must extract 100 structs, got {}", struct_count);
        assert!(func_count >= 100, "Must extract 100 functions, got {}", func_count);
        assert!(mod_count >= 100, "Must extract 100 mods, got {}", mod_count);
        assert!(edges.len() >= 300, "Must have Contains edges for all entities");
    }

    #[test]
    fn production_parse_string_all_languages() {
        let parser = p();

        let cases = vec![
            ("fn main() {}", "rs"),
            ("def f(): pass", "py"),
            ("function f() {}", "js"),
            ("function f() {}", "jsx"),
            ("const x: number = 1;", "ts"),
            ("const x: number = 1;", "tsx"),
            ("public class A {}", "java"),
            ("package main\nfunc main() {}", "go"),
        ];

        for (code, lang) in cases {
            let result = parser.parse_string(code, lang);
            assert!(
                result.is_ok(),
                "parse_string must succeed for language '{}'",
                lang
            );
            let tree = result.unwrap();
            assert!(
                tree.root_node().child_count() > 0,
                "Tree for '{}' must have children",
                lang
            );
        }
    }

    #[test]
    fn production_parse_string_with_dotted_extension() {
        let parser = p();
        let result = parser.parse_string("fn main() {}", ".rs");
        assert!(result.is_ok(), "parse_string must accept '.rs' format");
    }

    #[test]
    fn production_file_path_propagated_all_languages() {
        let parser = p();
        let cases: Vec<(&str, &str, &str)> = vec![
            ("def f(): pass\n", ".py", "Python"),
            ("function f() {}\n", ".js", "JavaScript"),
            ("const f = () => {};\n", ".ts", "TypeScript"),
            ("public class A { public void m() {} }\n", ".java", "Java"),
            ("package main\nfunc F() {}\n", ".go", "Go"),
            ("pub fn f() {}\n", ".rs", "Rust"),
        ];

        for (code, ext, lang) in cases {
            let mut f = NamedTempFile::with_suffix(ext).unwrap();
            f.write_all(code.as_bytes()).unwrap();
            let (nodes, _) = parser.parse(f.path(), code).unwrap();

            for node in nodes.iter().skip(1) {
                assert!(
                    !node.file_path.is_empty(),
                    "[{}] Node '{}' has empty file_path",
                    lang,
                    node.name
                );
            }
        }
    }

    #[test]
    fn vue_basic_script_is_extracted() {
        let code = r#"<template>
  <div>{{ msg }}</div>
</template>

<script>
import { ref } from 'vue';

export default {
  setup() {
    const msg = ref('hello');
    return { msg };
  }
};

function helper() {
  return 42;
}
</script>

<style scoped>
div { color: red; }
</style>
"#;
        let (nodes, edges) = parse_str(&p(), code, ".vue");
        let has_func = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "helper"
        });
        assert!(has_func, "Must extract function from Vue script block");
        let has_import = nodes.iter().any(|n| n.entity_type == EntityType::Import);
        assert!(has_import, "Must extract import from Vue script block");
        assert!(!edges.is_empty());
    }

    #[test]
    fn vue_script_setup_lang_ts_is_extracted() {
        let code = r#"<template>
  <p>{{ count }}</p>
</template>

<script setup lang="ts">
import { ref } from 'vue';

interface Props {
  title: string;
}

const count = ref<number>(0);

function increment(): void {
  count.value++;
}
</script>
"#;
        let (nodes, _) = parse_str(&p(), code, ".vue");
        let has_func = nodes.iter().any(|n| {
            n.entity_type == EntityType::Function && n.name == "increment"
        });
        assert!(has_func, "Must extract TS function from <script setup lang='ts'>");
        let has_iface = nodes.iter().any(|n| n.name == "Props");
        assert!(has_iface, "Must extract TS interface from Vue script");
    }

    #[test]
    fn vue_without_script_returns_only_file_node() {
        let code = "<template><div>static</div></template>\n<style>div{}</style>\n";
        let (nodes, edges) = parse_str(&p(), code, ".vue");
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].entity_type, EntityType::File);
        assert!(edges.is_empty());
    }

    #[test]
    fn vue_line_offsets_are_adjusted() {
        let code = "<template>\n  <div/>\n</template>\n\n<script>\nfunction hello() {}\n</script>\n";
        let (nodes, _) = parse_str(&p(), code, ".vue");
        let func = nodes.iter().find(|n| n.name == "hello");
        assert!(func.is_some(), "Must extract hello");
        // "function hello" sits on line 6 of the .vue file.
        assert!(
            func.unwrap().line_start >= 5,
            "line_start must account for template offset, got {}",
            func.unwrap().line_start
        );
    }

    #[test]
    fn vue_class_in_script_is_extracted() {
        let code = r#"<script>
class MyService {
  fetch() { return []; }
}
</script>
"#;
        let (nodes, edges) = parse_str(&p(), code, ".vue");
        let has_class = nodes.iter().any(|n| {
            n.entity_type == EntityType::Class && n.name == "MyService"
        });
        assert!(has_class, "Must extract class from Vue script");
        let has_method = nodes.iter().any(|n| n.name.contains("MyService.fetch"));
        assert!(has_method, "Must extract method from Vue class");
        assert!(!edges.is_empty());
    }

    #[test]
    fn angular_component_decorator_in_signature() {
        let code = r#"
import { Component } from '@angular/core';

@Component({
  selector: 'app-root',
  templateUrl: './app.component.html',
})
export class AppComponent {
  title = 'app';
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".ts");
        let comp = nodes.iter().find(|n| {
            n.entity_type == EntityType::Class && n.name == "AppComponent"
        });
        assert!(comp.is_some(), "Must extract Angular component class");
        assert!(
            comp.unwrap().signature.contains("@Component"),
            "Signature must include @Component, got: '{}'",
            comp.unwrap().signature
        );
        assert!(
            comp.unwrap().signature.contains("app-root"),
            "Signature must include selector, got: '{}'",
            comp.unwrap().signature
        );
    }

    #[test]
    fn angular_injectable_decorator_in_signature() {
        let code = r#"
import { Injectable } from '@angular/core';

@Injectable({ providedIn: 'root' })
export class UserService {
    getUsers() { return []; }
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".ts");
        let svc = nodes.iter().find(|n| n.name == "UserService");
        assert!(svc.is_some(), "Must extract Injectable class");
        assert!(
            svc.unwrap().signature.contains("@Injectable"),
            "Signature must include @Injectable, got: '{}'",
            svc.unwrap().signature
        );
    }

    #[test]
    fn angular_constructor_di_produces_edges() {
        let code = r#"
import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Store } from '@ngrx/store';

@Injectable({ providedIn: 'root' })
export class DataService {
    constructor(private http: HttpClient, private store: Store) {}

    loadData() { return this.http.get('/api'); }
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".ts");
        let svc = nodes.iter().find(|n| n.name == "DataService");
        assert!(svc.is_some(), "Must extract DataService");

        // Verify the dependency-injection edges.
        let has_http_edge = edges.iter().any(|e| {
            e.source.contains("DataService") && e.target.contains("HttpClient")
        });
        let has_store_edge = edges.iter().any(|e| {
            e.source.contains("DataService") && e.target.contains("Store")
        });
        assert!(has_http_edge, "Must produce DI edge to HttpClient");
        assert!(has_store_edge, "Must produce DI edge to Store");
    }

    #[test]
    fn angular_module_decorator_in_signature() {
        let code = r#"
import { NgModule } from '@angular/core';
import { BrowserModule } from '@angular/platform-browser';

@NgModule({
  declarations: [AppComponent],
  imports: [BrowserModule],
  bootstrap: [AppComponent],
})
export class AppModule {}
"#;
        let (nodes, _) = parse_str(&p(), code, ".ts");
        let module = nodes.iter().find(|n| n.name == "AppModule");
        assert!(module.is_some(), "Must extract NgModule class");
        assert!(
            module.unwrap().signature.contains("@NgModule"),
            "Signature must include @NgModule, got: '{}'",
            module.unwrap().signature
        );
    }

    #[test]
    fn angular_multiple_decorators_only_angular_captured() {
        let code = r#"
@CustomDec()
@Component({ selector: 'test-cmp' })
export class TestComponent {
    constructor(private svc: SomeService) {}
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".ts");
        let cmp = nodes.iter().find(|n| n.name == "TestComponent");
        assert!(cmp.is_some());
        assert!(
            cmp.unwrap().signature.contains("@Component"),
            "Must capture Angular decorator"
        );
        // @CustomDec is not a known Angular decorator and must be skipped.
        assert!(
            !cmp.unwrap().signature.contains("@CustomDec"),
            "Must NOT capture non-Angular decorators"
        );
    }

    #[test]
    fn angular_di_without_modifier_is_ignored() {
        let code = r#"
export class PlainService {
    constructor(regularParam: string) {}
}
"#;
        let (_, edges) = parse_str(&p(), code, ".ts");
        // No accessibility modifier means no DI edge may be produced.
        let di_edges: Vec<&Edge> = edges.iter()
            .filter(|e| e.target.contains("string"))
            .collect();
        assert!(di_edges.is_empty(), "Params without modifier must not produce DI edges");
    }

    #[test]
    fn tsconfig_paths_parsed_from_json() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let tsconfig = r#"{
            "compilerOptions": {
                "baseUrl": ".",
                "paths": {
                    "@app/*": ["src/app/*"],
                    "@lib/*": ["src/lib/*"]
                }
            }
        }"#;
        fs::write(dir.path().join("tsconfig.json"), tsconfig).unwrap();

        let p = parser();
        let aliases = p.load_tsconfig_paths_cached(dir.path());

        assert_eq!(aliases.get("@app").map(String::as_str), Some("src/app"));
        assert_eq!(aliases.get("@lib").map(String::as_str), Some("src/lib"));

        let aliases2 = p.load_tsconfig_paths_cached(dir.path());
        assert_eq!(aliases, aliases2);
    }

    #[test]
    fn react_component_used_in_jsx_produces_calls_edge() {
        let code = r#"
function Child() { return <span/>; }

export default function Parent() {
    return <Child/>;
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".jsx");
        let parent_id = nodes
            .iter()
            .find(|n| n.name == "Parent")
            .map(|n| n.id.clone())
            .expect("Parent must be extracted");
        let child_id = nodes
            .iter()
            .find(|n| n.name == "Child")
            .map(|n| n.id.clone())
            .expect("Child must be extracted");

        let has_call = edges.iter().any(|e| {
            e.relation == RelationType::Calls
                && e.source == parent_id
                && e.target == child_id
        });
        assert!(
            has_call,
            "Parent → Child Calls edge must be produced from JSX usage"
        );
    }

    #[test]
    fn react_hook_calls_produce_calls_edges() {
        let code = r#"
import { useState, useEffect } from 'react';

export function Counter() {
    const [count, setCount] = useState(0);
    useEffect(() => {}, []);
    return <span>{count}</span>;
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".jsx");
        let func_id = nodes
            .iter()
            .find(|n| n.name == "Counter")
            .map(|n| n.id.clone())
            .expect("Counter must be extracted");

        let hook_targets: Vec<&str> = edges
            .iter()
            .filter(|e| e.relation == RelationType::Calls && e.source == func_id)
            .map(|e| e.target.as_str())
            .collect();

        assert!(
            hook_targets.iter().any(|t| t.contains("useState")),
            "useState call edge must be produced; got: {:?}",
            hook_targets
        );
        assert!(
            hook_targets.iter().any(|t| t.contains("useEffect")),
            "useEffect call edge must be produced; got: {:?}",
            hook_targets
        );
    }

    #[test]
    fn react_memo_wrapped_component_is_extracted() {
        let code = r#"
import React from 'react';

const MemoChild = React.memo(() => {
    return <div>child</div>;
});
"#;
        let (nodes, _) = parse_str(&p(), code, ".jsx");
        let has_memo = nodes
            .iter()
            .any(|n| n.entity_type == EntityType::Function && n.name == "MemoChild");
        assert!(
            has_memo,
            "React.memo wrapped component must be extracted as Function"
        );
    }

    #[test]
    fn react_forward_ref_wrapped_component_is_extracted() {
        let code = r#"
import React from 'react';

const FancyInput = React.forwardRef((props, ref) => {
    return <input ref={ref}/>;
});
"#;
        let (nodes, _) = parse_str(&p(), code, ".jsx");
        let has_ref = nodes
            .iter()
            .any(|n| n.entity_type == EntityType::Function && n.name == "FancyInput");
        assert!(
            has_ref,
            "React.forwardRef wrapped component must be extracted as Function"
        );
    }

    #[test]
    fn react_props_passed_to_child_produce_calls_edge() {
        let code = r#"
function Button({ onClick }) { return <button onClick={onClick}/>; }

export function Toolbar() {
    const handleClick = () => {};
    return <Button onClick={handleClick}/>;
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".jsx");
        let toolbar = nodes
            .iter()
            .find(|n| n.name == "Toolbar")
            .map(|n| n.id.clone())
            .expect("Toolbar must be extracted");
        let button = nodes
            .iter()
            .find(|n| n.name == "Button")
            .map(|n| n.id.clone())
            .expect("Button must be extracted");

        let has_edge = edges.iter().any(|e| {
            e.relation == RelationType::Calls && e.source == toolbar && e.target == button
        });
        assert!(
            has_edge,
            "Toolbar → Button Calls edge must be produced through JSX prop"
        );
    }

    #[test]
    fn react_duplicate_jsx_usage_is_deduplicated() {
        let code = r#"
function Child() { return <span/>; }

export function Parent() {
    return (
        <div>
            <Child/>
            <Child/>
            <Child/>
        </div>
    );
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".jsx");
        let parent = nodes
            .iter()
            .find(|n| n.name == "Parent")
            .map(|n| n.id.clone())
            .unwrap();
        let child = nodes
            .iter()
            .find(|n| n.name == "Child")
            .map(|n| n.id.clone())
            .unwrap();

        let count = edges
            .iter()
            .filter(|e| {
                e.relation == RelationType::Calls && e.source == parent && e.target == child
            })
            .count();
        assert_eq!(
            count, 1,
            "Multiple JSX usages of the same child must collapse to one Calls edge"
        );
    }

    #[test]
    fn tsx_component_with_jsx_and_hooks_is_parsed() {
        let code = r#"
import { FC, useState } from 'react';

interface Props { title: string; }

export const Header: FC<Props> = ({ title }) => {
    const [open, setOpen] = useState(false);
    return <h1>{title}</h1>;
};
"#;
        let (nodes, _) = parse_str(&p(), code, ".tsx");
        let has_iface = nodes
            .iter()
            .any(|n| n.entity_type == EntityType::Class && n.name == "Props");
        let has_header = nodes.iter().any(|n| n.name == "Header");
        assert!(has_iface, "Props interface must be extracted from .tsx");
        assert!(has_header, "Header component must be extracted from .tsx");
    }

    #[test]
    fn react_non_self_closing_jsx_produces_calls_edge() {
        let code = r#"
function Child() { return <span>hi</span>; }

export function Parent() {
    return <Child>content</Child>;
}
"#;
        let (nodes, edges) = parse_str(&p(), code, ".jsx");
        let parent = nodes
            .iter()
            .find(|n| n.name == "Parent")
            .map(|n| n.id.clone())
            .unwrap();
        let child = nodes
            .iter()
            .find(|n| n.name == "Child")
            .map(|n| n.id.clone())
            .unwrap();
        let has = edges.iter().any(|e| {
            e.relation == RelationType::Calls && e.source == parent && e.target == child
        });
        assert!(has, "Non-self-closing JSX must produce Calls edge");
    }

    #[test]
    fn vue_script_setup_with_macros_is_parsed() {
        let code = r#"<script setup lang="ts">
const props = defineProps<{ title: string }>();
const emit = defineEmits<{ (e: 'change', v: number): void }>();

function handleClick() {
    emit('change', 1);
}
</script>
"#;
        let (nodes, _) = parse_str(&p(), code, ".vue");
        let has_handle = nodes.iter().any(|n| n.name == "handleClick");
        assert!(
            has_handle,
            "Function inside <script setup> with macros must be extracted"
        );
    }

    #[test]
    fn vue_script_with_gt_in_attribute_is_parsed() {
        let code = r#"<script data-note="a>b">
function ping() { return 1; }
</script>
"#;
        let (nodes, _) = parse_str(&p(), code, ".vue");
        let has_ping = nodes.iter().any(|n| n.name == "ping");
        assert!(
            has_ping,
            "Script with '>' inside an attribute value must still be parsed"
        );
    }

    #[test]
    fn angular_directive_decorator_in_signature() {
        let code = r#"
import { Directive } from '@angular/core';

@Directive({ selector: '[appHighlight]' })
export class HighlightDirective {
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".ts");
        let dir = nodes
            .iter()
            .find(|n| n.entity_type == EntityType::Class && n.name == "HighlightDirective")
            .expect("@Directive class must be extracted");
        assert!(
            dir.signature.contains("@Directive"),
            "Signature must include @Directive, got: '{}'",
            dir.signature
        );
        assert!(
            dir.signature.contains("appHighlight"),
            "Selector must survive into signature, got: '{}'",
            dir.signature
        );
    }

    #[test]
    fn angular_pipe_decorator_in_signature() {
        let code = r#"
import { Pipe } from '@angular/core';

@Pipe({ name: 'shorten' })
export class ShortenPipe {
}
"#;
        let (nodes, _) = parse_str(&p(), code, ".ts");
        let pipe = nodes
            .iter()
            .find(|n| n.name == "ShortenPipe")
            .expect("@Pipe class must be extracted");
        assert!(
            pipe.signature.contains("@Pipe"),
            "Signature must include @Pipe, got: '{}'",
            pipe.signature
        );
    }

    #[test]
    fn angular_primitive_constructor_param_does_not_produce_di_edge() {
        let code = r#"
import { Injectable } from '@angular/core';

@Injectable()
export class Service {
    constructor(private value: string) {}
}
"#;
        let (_, edges) = parse_str(&p(), code, ".ts");
        let di_edges: Vec<&Edge> = edges
            .iter()
            .filter(|e| {
                e.relation == RelationType::Calls
                    && e.source.contains("Service")
                    && e.target.contains("string")
            })
            .collect();
        assert!(
            di_edges.is_empty(),
            "Primitive constructor params must not produce DI edges: {:?}",
            di_edges
        );
    }
}
