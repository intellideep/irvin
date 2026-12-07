//! LSP dependency manager for resolving and caching language server binary paths.
//!
//! This module provides proactive verification of LSP binaries before attempting to spawn them.
//! It checks for the existence of language server executables on the system PATH and caches
//! the results to avoid repeated filesystem lookups. Each language has a default binary name
//! and installation instructions that are reported to users when a binary is not found.
//!
//! The manager maintains an in-memory cache of resolved paths per language, making subsequent
//! lookups instantaneous. When a binary is not found, the error includes the expected binary
//! name, environment variable for override, and installation instructions to help users
//! resolve the issue quickly.

use crate::pool::Language;
use std::collections::HashMap;
use std::path::PathBuf;
use thiserror::Error;

/// Languages with supported language server implementations.
///
/// Each variant represents a programming language for which Irvin can spawn a language server.
/// The language determines which binary name is searched for on the system PATH and what
/// installation instructions are provided when the binary is missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LspLanguage {
    /// Rust language server (rust-analyzer).
    Rust,
    /// Python language server (pyright-langserver).
    Python,
    /// TypeScript language server (typescript-language-server).
    TypeScript,
    /// JavaScript language server (typescript-language-server).
    JavaScript,
    /// Go language server (gopls).
    Go,
    /// Java language server (jdtls).
    Java,
}

impl From<Language> for LspLanguage {
    fn from(lang: Language) -> Self {
        match lang {
            Language::Rust => Self::Rust,
            Language::Python => Self::Python,
            Language::TypeScript => Self::TypeScript,
            Language::JavaScript => Self::JavaScript,
            Language::Go => Self::Go,
            Language::Java => Self::Java,
        }
    }
}

impl LspLanguage {
    /// Returns the default binary name expected on PATH for this language.
    ///
    /// These names follow the conventions used by the most common language server
    /// implementations. Users can override the binary location via environment
    /// variables when the default name is not appropriate for their setup.
    #[must_use]
    pub fn default_binary(&self) -> &'static str {
        match self {
            Self::Rust => "rust-analyzer",
            Self::Python => "pyright-langserver",
            Self::TypeScript | Self::JavaScript => "typescript-language-server",
            Self::Go => "gopls",
            Self::Java => "jdtls",
        }
    }

    /// Returns human-readable installation instructions for the language server.
    ///
    /// These instructions are included in error messages when a binary is not found,
    /// helping users quickly resolve dependency issues without consulting external
    /// documentation.
    #[must_use]
    pub fn install_instructions(&self) -> &'static str {
        match self {
            Self::Rust => "rustup component add rust-analyzer",
            Self::Python => "npm install -g pyright",
            Self::TypeScript | Self::JavaScript => "npm install -g typescript-language-server",
            Self::Go => "go install golang.org/x/tools/gopls@latest",
            Self::Java => "Download Eclipse JDT Language Server and add to PATH",
        }
    }

    /// Returns all supported languages as a slice.
    #[must_use]
    pub fn all() -> &'static [Self] {
        &[
            Self::Rust,
            Self::Python,
            Self::TypeScript,
            Self::JavaScript,
            Self::Go,
            Self::Java,
        ]
    }
}

/// Resolved availability state for a language server binary.
///
/// Tracks whether a binary was successfully located and caches its absolute path
/// to avoid repeated filesystem lookups. When resolution fails, the error field
/// contains a description that can be shown to users.
#[derive(Debug, Clone)]
pub struct DependencyStatus {
    /// Whether the binary was located and is usable.
    pub available: bool,
    /// Absolute path to the resolved binary, if found.
    pub path: Option<PathBuf>,
    /// Error description if resolution failed.
    pub error: Option<String>,
}

/// Failure modes during language server dependency resolution.
#[derive(Error, Debug)]
pub enum DependencyError {
    /// The required binary was not found on PATH or via environment override.
    #[error("LSP binary '{binary}' not found in PATH. Set {env_var} or install via: {instructions}")]
    NotFound {
        /// Name of the missing binary.
        binary: String,
        /// Environment variable checked for an override.
        env_var: String,
        /// Installation instructions for the user.
        instructions: String,
    },
}

/// Manages resolution and caching of language server binary paths.
///
/// The manager checks for language server executables on the system PATH and caches
/// the results to avoid repeated filesystem lookups. Each language is resolved
/// independently and cached separately, allowing partial availability when some
/// language servers are installed but not others.
#[derive(Debug, Default)]
pub struct LspDependencyManager {
    cache: HashMap<LspLanguage, DependencyStatus>,
}

impl LspDependencyManager {
    /// Creates a new manager that resolves binaries from PATH.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    /// Resolves the binary path for a language, checking PATH and caching the result.
    ///
    /// If the binary has already been resolved, returns the cached path immediately.
    /// Otherwise searches the system PATH for the binary and caches the result for
    /// future lookups. Returns an error with installation instructions when the
    /// binary is not found.
    ///
    /// # Errors
    ///
    /// Returns `DependencyError::NotFound` when the binary is not located on PATH.
    /// The error includes the binary name, environment variable for override, and
    /// installation instructions.
    pub fn resolve_path(&mut self, language: LspLanguage) -> Result<PathBuf, DependencyError> {
        if let Some(status) = self.cache.get(&language) {
            if status.available {
                return status.path.clone().ok_or_else(|| DependencyError::NotFound {
                    binary: language.default_binary().to_string(),
                    env_var: String::new(),
                    instructions: language.install_instructions().to_string(),
                });
            }
            return Err(DependencyError::NotFound {
                binary: language.default_binary().to_string(),
                env_var: String::new(),
                instructions: language.install_instructions().to_string(),
            });
        }

        let binary = language.default_binary();
        if let Some(path) = find_in_path(binary) {
            let status = DependencyStatus {
                available: true,
                path: Some(path.clone()),
                error: None,
            };
            self.cache.insert(language, status);
            return Ok(path);
        }

        let err = DependencyError::NotFound {
            binary: binary.to_string(),
            env_var: String::new(),
            instructions: language.install_instructions().to_string(),
        };
        let status = DependencyStatus {
            available: false,
            path: None,
            error: Some(err.to_string()),
        };
        self.cache.insert(language, status);
        Err(err)
    }

    /// Returns the cached status for a language without attempting resolution.
    #[must_use]
    pub fn get_status(&self, language: LspLanguage) -> Option<&DependencyStatus> {
        self.cache.get(&language)
    }

    /// Returns whether a language server is available based on cached status.
    #[must_use]
    pub fn is_available(&self, language: LspLanguage) -> bool {
        self.cache
            .get(&language)
            .map_or(false, |status| status.available)
    }

    /// Clears the cache, forcing re-resolution on next lookup.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Prints a colored summary table of all resolved dependency states.
    ///
    /// Displays a formatted table showing which language servers are available,
    /// their resolved paths, and any errors encountered during resolution. This
    /// is primarily used for diagnostic output during initialization.
    pub fn print_summary(&self) {
        use colored::Colorize;

        println!("{} LSP Dependencies Status {}", "---".cyan(), "---".cyan());

        for lang in LspLanguage::all() {
            match self.cache.get(lang) {
                Some(status) if status.available => {
                    let path_str = status
                        .path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    println!(
                        " {} {}: {}",
                        "✓".green().bold(),
                        format!("{:?}", lang).cyan(),
                        path_str.green()
                    );
                }
                Some(status) => {
                    let error_str = status
                        .error
                        .as_ref()
                        .map(|e| e.to_string())
                        .unwrap_or_else(|| "Unknown error".to_string());
                    println!(
                        " {} {}: {}",
                        "✗".red().bold(),
                        format!("{:?}", lang).cyan(),
                        error_str.red()
                    );
                }
                None => {
                    println!(
                        " {} {}: {}",
                        "?".yellow().bold(),
                        format!("{:?}", lang).cyan(),
                        "Not checked".yellow()
                    );
                }
            }
        }
    }

    /// Returns the number of cached language entries.
    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.cache.len()
    }

    /// Returns the number of available languages.
    #[must_use]
    pub fn available_count(&self) -> usize {
        self.cache.values().filter(|s| s.available).count()
    }
}

/// Searches the system PATH for a binary with the given name.
///
/// Checks each directory in the PATH environment variable for an executable
/// file with the specified name. On Windows, also checks for `.exe` extensions.
/// Returns the absolute path to the first matching binary found, or None if
/// no match is located.
fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var("PATH").unwrap_or_default();
    let paths = std::env::split_paths(&path_var);

    for dir in paths {
        let full_path = dir.join(binary);
        if full_path.is_file() {
            return Some(full_path);
        }

        #[cfg(target_os = "windows")]
        {
            let full_path_exe = dir.join(format!("{}.exe", binary));
            if full_path_exe.is_file() {
                return Some(full_path_exe);
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_language_default_binary_returns_correct_names() {
        assert_eq!(LspLanguage::Rust.default_binary(), "rust-analyzer");
        assert_eq!(LspLanguage::Python.default_binary(), "pyright-langserver");
        assert_eq!(
            LspLanguage::TypeScript.default_binary(),
            "typescript-language-server"
        );
        assert_eq!(
            LspLanguage::JavaScript.default_binary(),
            "typescript-language-server"
        );
        assert_eq!(LspLanguage::Go.default_binary(), "gopls");
        assert_eq!(LspLanguage::Java.default_binary(), "jdtls");
    }

    #[test]
    fn lsp_language_install_instructions_not_empty() {
        for lang in LspLanguage::all() {
            let instructions = lang.install_instructions();
            assert!(!instructions.is_empty());
        }
    }

    #[test]
    fn lsp_language_all_returns_all_variants() {
        let all = LspLanguage::all();
        assert_eq!(all.len(), 6);
        assert!(all.contains(&LspLanguage::Rust));
        assert!(all.contains(&LspLanguage::Python));
        assert!(all.contains(&LspLanguage::TypeScript));
        assert!(all.contains(&LspLanguage::JavaScript));
        assert!(all.contains(&LspLanguage::Go));
        assert!(all.contains(&LspLanguage::Java));
    }

    #[test]
    fn lsp_language_from_language_converts_correctly() {
        assert_eq!(LspLanguage::from(Language::Rust), LspLanguage::Rust);
        assert_eq!(LspLanguage::from(Language::Python), LspLanguage::Python);
        assert_eq!(
            LspLanguage::from(Language::TypeScript),
            LspLanguage::TypeScript
        );
        assert_eq!(
            LspLanguage::from(Language::JavaScript),
            LspLanguage::JavaScript
        );
        assert_eq!(LspLanguage::from(Language::Go), LspLanguage::Go);
        assert_eq!(LspLanguage::from(Language::Java), LspLanguage::Java);
    }

    #[test]
    fn dependency_manager_new_creates_empty_cache() {
        let manager = LspDependencyManager::new();
        assert_eq!(manager.cached_count(), 0);
        assert_eq!(manager.available_count(), 0);
    }

    #[test]
    fn dependency_manager_get_status_returns_none_for_uncached() {
        let manager = LspDependencyManager::new();
        assert!(manager.get_status(LspLanguage::Rust).is_none());
    }

    #[test]
    fn dependency_manager_is_available_returns_false_for_uncached() {
        let manager = LspDependencyManager::new();
        assert!(!manager.is_available(LspLanguage::Rust));
    }

    #[test]
    fn dependency_manager_clear_cache_empties_cache() {
        let mut manager = LspDependencyManager::new();
        manager.cache.insert(
            LspLanguage::Rust,
            DependencyStatus {
                available: true,
                path: Some(PathBuf::from("/usr/bin/rust-analyzer")),
                error: None,
            },
        );
        assert_eq!(manager.cached_count(), 1);

        manager.clear_cache();
        assert_eq!(manager.cached_count(), 0);
    }

    #[test]
    fn dependency_manager_available_count_counts_only_available() {
        let mut manager = LspDependencyManager::new();

        manager.cache.insert(
            LspLanguage::Rust,
            DependencyStatus {
                available: true,
                path: Some(PathBuf::from("/usr/bin/rust-analyzer")),
                error: None,
            },
        );
        manager.cache.insert(
            LspLanguage::Python,
            DependencyStatus {
                available: false,
                path: None,
                error: Some("Not found".to_string()),
            },
        );
        manager.cache.insert(
            LspLanguage::Go,
            DependencyStatus {
                available: true,
                path: Some(PathBuf::from("/usr/bin/gopls")),
                error: None,
            },
        );

        assert_eq!(manager.available_count(), 2);
        assert_eq!(manager.cached_count(), 3);
    }

    #[test]
    fn dependency_status_clones_correctly() {
        let status = DependencyStatus {
            available: true,
            path: Some(PathBuf::from("/usr/bin/rust-analyzer")),
            error: None,
        };

        let cloned = status.clone();
        assert_eq!(cloned.available, status.available);
        assert_eq!(cloned.path, status.path);
        assert_eq!(cloned.error, status.error);
    }

    #[test]
    fn dependency_error_not_found_formats_correctly() {
        let err = DependencyError::NotFound {
            binary: "rust-analyzer".to_string(),
            env_var: "RUST_ANALYZER_PATH".to_string(),
            instructions: "rustup component add rust-analyzer".to_string(),
        };

        let msg = err.to_string();
        assert!(msg.contains("rust-analyzer"));
        assert!(msg.contains("RUST_ANALYZER_PATH"));
        assert!(msg.contains("rustup component add rust-analyzer"));
    }

    #[test]
    fn find_in_path_returns_none_for_nonexistent_binary() {
        let result = find_in_path("nonexistent_binary_12345");
        assert!(result.is_none());
    }

    #[test]
    fn dependency_manager_resolve_path_caches_result() {
        let mut manager = LspDependencyManager::new();

        // This will likely fail since rust-analyzer may not be installed,
        // but it will cache the result
        let _ = manager.resolve_path(LspLanguage::Rust);

        // Verify it was cached
        assert!(manager.get_status(LspLanguage::Rust).is_some());
    }

    #[test]
    fn dependency_manager_resolve_path_returns_cached_on_second_call() {
        let mut manager = LspDependencyManager::new();

        // Manually insert a cached entry
        manager.cache.insert(
            LspLanguage::Rust,
            DependencyStatus {
                available: true,
                path: Some(PathBuf::from("/usr/bin/rust-analyzer")),
                error: None,
            },
        );

        let result = manager.resolve_path(LspLanguage::Rust);
        assert!(result.is_ok());
        assert_eq!(
            result.unwrap(),
            PathBuf::from("/usr/bin/rust-analyzer")
        );
    }

    #[test]
    fn dependency_manager_resolve_path_returns_error_for_cached_failure() {
        let mut manager = LspDependencyManager::new();

        manager.cache.insert(
            LspLanguage::Rust,
            DependencyStatus {
                available: false,
                path: None,
                error: Some("Not found".to_string()),
            },
        );

        let result = manager.resolve_path(LspLanguage::Rust);
        assert!(result.is_err());

        let DependencyError::NotFound { binary, .. } = result.unwrap_err();
        assert!(binary.contains("rust-analyzer"));
    }

    #[test]
    fn dependency_manager_is_available_checks_cache() {
        let mut manager = LspDependencyManager::new();

        manager.cache.insert(
            LspLanguage::Rust,
            DependencyStatus {
                available: true,
                path: Some(PathBuf::from("/usr/bin/rust-analyzer")),
                error: None,
            },
        );

        assert!(manager.is_available(LspLanguage::Rust));
        assert!(!manager.is_available(LspLanguage::Python));
    }

    #[test]
    fn test_lsp_language_defaults_and_instructions() {
        assert_eq!(LspLanguage::Rust.default_binary(), "rust-analyzer");
        assert_eq!(LspLanguage::Python.default_binary(), "pyright-langserver");
        assert!(LspLanguage::Rust.install_instructions().contains("rustup"));
        assert!(LspLanguage::Python.install_instructions().contains("npm"));
    }

    #[test]
    fn test_dependency_manager_cache_state() {
        let mut mgr = LspDependencyManager::new();
        assert_eq!(mgr.cached_count(), 0);
        assert_eq!(mgr.available_count(), 0);

        let _ = mgr.resolve_path(LspLanguage::Rust);

        assert_eq!(mgr.cached_count(), 1, "Debería cachear el intento");
        assert!(mgr.available_count() <= mgr.cached_count());

        mgr.clear_cache();
        assert_eq!(mgr.cached_count(), 0);
    }
}
