//! Resolution of the effective subsystem configuration.
//!
//! Four sources can contribute a `SubsystemsConfig` to the engine: the
//! caller can supply one explicitly through the builder, the workspace
//! can carry one in `.irvin.json`, the environment can carry one through
//! `IRVIN_SUBSYSTEMS_CONFIG`, and the crate ships a built-in default.
//! The resolver picks a single source rather than merging them field by
//! field. The precedence is constructor over workspace file over
//! environment over built-in default, and the selected source is
//! reported alongside the configuration so diagnostics can name where
//! every effective value came from.

use crate::subsystems::SubsystemsConfig;

/// Identifies which of the four layers produced the effective subsystem
/// configuration. Reported alongside the resolved config so callers can
/// log or display the origin without re-deriving it from the values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSource {
    /// The configuration was supplied directly through the engine builder
    /// or through `IrvinEngine::set_subsystems_config`.
    Constructor,
    /// The configuration was read from the `.irvin.json` file at the
    /// workspace root.
    WorkspaceFile,
    /// The configuration was parsed from the `IRVIN_SUBSYSTEMS_CONFIG`
    /// environment variable.
    Environment,
    /// No source was present and the shipped defaults were used.
    Default,
}

/// The effective subsystem configuration together with the layer that
/// produced it.
#[derive(Debug, Clone)]
pub struct ResolvedSubsystems {
    /// The configuration the engine should run with.
    pub config: SubsystemsConfig,
    /// The layer that supplied `config`.
    pub source: ConfigSource,
}

/// Selects the effective subsystem configuration from the four available
/// sources. The first source that is present wins as a whole; the function
/// does not merge partial configurations across layers. An explicit
/// `Some(SubsystemsConfig::default())` is treated as a deliberate choice
/// and is reported as coming from that layer, even though its values match
/// the built-in defaults, because the caller expressed an intent that a
/// future change to the defaults should not silently override.
#[must_use]
pub fn resolve_subsystems_config(
    from_constructor: Option<SubsystemsConfig>,
    from_workspace_file: Option<SubsystemsConfig>,
    from_environment: Option<SubsystemsConfig>,
) -> ResolvedSubsystems {
    if let Some(cfg) = from_constructor {
        return ResolvedSubsystems {
            config: cfg,
            source: ConfigSource::Constructor,
        };
    }
    if let Some(cfg) = from_workspace_file {
        return ResolvedSubsystems {
            config: cfg,
            source: ConfigSource::WorkspaceFile,
        };
    }
    if let Some(cfg) = from_environment {
        return ResolvedSubsystems {
            config: cfg,
            source: ConfigSource::Environment,
        };
    }
    ResolvedSubsystems {
        config: SubsystemsConfig::default(),
        source: ConfigSource::Default,
    }
}

impl ConfigSource {
    /// Returns a short human-readable label for the layer. Constructor and
    /// environment are named as such, the workspace file is named by the
    /// file that carries it, and the fallback is called default so it can
    /// appear verbatim in log lines and diagnostics.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Constructor => "constructor",
            Self::WorkspaceFile => ".irvin.json",
            Self::Environment => "environment",
            Self::Default => "default",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HealerSubsystemConfig, LspSubsystemConfig};

    /// Builds a subsystem configuration whose only distinguishing feature
    /// is the LSP request timeout. Every other field keeps its default so
    /// the test stays focused on which layer won, not on the shape of the
    /// configuration itself.
    fn config_with_lsp_timeout(timeout_ms: u64) -> SubsystemsConfig {
        SubsystemsConfig {
            lsp: LspSubsystemConfig {
                request_timeout_ms: timeout_ms,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn constructor_wins_over_every_other_source() {
        let resolved = resolve_subsystems_config(
            Some(config_with_lsp_timeout(1)),
            Some(config_with_lsp_timeout(2)),
            Some(config_with_lsp_timeout(3)),
        );
        assert_eq!(resolved.config.lsp.request_timeout_ms, 1);
        assert_eq!(resolved.source, ConfigSource::Constructor);
    }

    #[test]
    fn workspace_file_wins_over_environment() {
        let resolved = resolve_subsystems_config(
            None,
            Some(config_with_lsp_timeout(2)),
            Some(config_with_lsp_timeout(3)),
        );
        assert_eq!(resolved.config.lsp.request_timeout_ms, 2);
        assert_eq!(resolved.source, ConfigSource::WorkspaceFile);
    }

    #[test]
    fn environment_wins_over_default() {
        let resolved = resolve_subsystems_config(None, None, Some(config_with_lsp_timeout(3)));
        assert_eq!(resolved.config.lsp.request_timeout_ms, 3);
        assert_eq!(resolved.source, ConfigSource::Environment);
    }

    #[test]
    fn missing_every_source_falls_back_to_default() {
        let resolved = resolve_subsystems_config(None, None, None);
        assert_eq!(resolved.source, ConfigSource::Default);
        assert_eq!(
            resolved.config.lsp.request_timeout_ms,
            LspSubsystemConfig::default().request_timeout_ms
        );
    }

    #[test]
    fn explicit_default_from_constructor_is_still_reported_as_constructor() {
        // A caller who passes the defaults on purpose is making a choice.
        // The resolver must not silently relabel the source as Default,
        // because a later change to the crate defaults would then appear
        // to take effect on a configuration the caller never asked for.
        let explicit_default = SubsystemsConfig::default();
        let resolved =
            resolve_subsystems_config(Some(explicit_default.clone()), None, None);
        assert_eq!(resolved.source, ConfigSource::Constructor);
        assert_eq!(
            resolved.config.lsp.request_timeout_ms,
            explicit_default.lsp.request_timeout_ms
        );
    }

    #[test]
    fn winning_source_replaces_the_whole_configuration_not_just_one_field() {
        // The resolver selects a single source; it does not merge partial
        // configurations. Change a field in a subsystem other than LSP and
        // verify it survives unchanged through the constructor layer.
        let mut ctor = SubsystemsConfig::default();
        ctor.healer.default_max_attempts = 17;
        ctor.lsp.request_timeout_ms = 123;

        let resolved = resolve_subsystems_config(
            Some(ctor),
            Some(config_with_lsp_timeout(999)),
            None,
        );
        assert_eq!(resolved.config.lsp.request_timeout_ms, 123);
        assert_eq!(resolved.config.healer.default_max_attempts, 17);
        assert_eq!(resolved.source, ConfigSource::Constructor);
    }

    #[test]
    fn losing_sources_do_not_bleed_through() {
        // Only the constructor provides a non-default Healer value. The
        // workspace file provides only the default Healer value. The
        // constructor must win on every field, not just on the ones the
        // workspace file happens to override.
        let mut ctor = SubsystemsConfig::default();
        ctor.healer.default_max_attempts = 42;

        let resolved = resolve_subsystems_config(Some(ctor), Some(SubsystemsConfig::default()), None);
        assert_eq!(resolved.config.healer.default_max_attempts, 42);
        assert_ne!(
            resolved.config.healer.default_max_attempts,
            HealerSubsystemConfig::default().default_max_attempts
        );
    }

    #[test]
    fn label_is_stable_for_every_variant() {
        // These strings appear in operator-facing diagnostics. Treat them
        // as part of the public contract and fail the build if any of them
        // is renamed without an intentional migration.
        assert_eq!(ConfigSource::Constructor.label(), "constructor");
        assert_eq!(ConfigSource::WorkspaceFile.label(), ".irvin.json");
        assert_eq!(ConfigSource::Environment.label(), "environment");
        assert_eq!(ConfigSource::Default.label(), "default");
    }

    #[test]
    fn config_source_is_copy_and_equatable() {
        // Callers store the source in configuration snapshots and compare
        // it across boundaries. The derives must remain in place.
        let a = ConfigSource::Constructor;
        let b = a;
        assert_eq!(a, b);
        assert_ne!(ConfigSource::Constructor, ConfigSource::Default);
    }
}
