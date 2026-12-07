//! Execution mode for a swarm run.
//!
//! [`SwarmMode`] selects how the orchestrator combines the work produced by
//! the agents of a swarm. `Parallel` runs every agent concurrently and
//! merges all their outputs at the end, which is the fastest option when
//! the agents touch disjoint parts of the codebase. `Tournament` runs the
//! agents, judges the candidates with a cross-family LLM, and iteratively
//! refines the top ones until payoff convergence, producing a single
//! winning patch. `Sequential` runs the agents one at a time and merges
//! each agent's output before starting the next, which is the safest
//! option when later agents depend on the changes produced by earlier
//! ones.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Execution strategy chosen by the orchestrator for a swarm run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SwarmMode {
    /// Run every agent concurrently and merge all outputs at the end.
    #[default]
    Parallel,
    /// Run agents, judge candidates, and iteratively refine the top ones.
    Tournament,
    /// Run agents one at a time, merging each output before the next starts.
    Sequential,
}

impl SwarmMode {
    /// Canonical lowercase label used in logs, metrics, and serialized output.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::Tournament => "tournament",
            Self::Sequential => "sequential",
        }
    }

    /// Parse a user-supplied string, falling back to the default mode when
    /// the input is empty or unrecognized.
    ///
    /// Intended for FFI and configuration layers where a typo must not
    /// abort the whole request. Callers that need strict validation
    /// should use [`str::parse`] instead, which surfaces the error.
    #[must_use]
    pub fn parse_or_default(s: &str) -> Self {
        s.parse().unwrap_or_default()
    }

    /// All variants in declaration order. Useful for CLI help text and
    /// for validating user input against a known set of options.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[Self::Parallel, Self::Tournament, Self::Sequential]
    }
}

impl fmt::Display for SwarmMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Error returned when a string cannot be parsed into a [`SwarmMode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModeParseError {
    /// The original input that failed to parse.
    pub input: String,
}

impl fmt::Display for ModeParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let valid = Self::valid_labels();
        write!(
            f,
            "unknown swarm mode '{}': expected one of {}",
            self.input, valid
        )
    }
}

impl std::error::Error for ModeParseError {}

impl ModeParseError {
    fn valid_labels() -> &'static str {
        "'parallel', 'tournament', or 'sequential'"
    }
}

impl FromStr for SwarmMode {
    type Err = ModeParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "parallel" | "default" => Ok(Self::Parallel),
            "tournament" | "competitive" => Ok(Self::Tournament),
            "sequential" | "serial" => Ok(Self::Sequential),
            _ => Err(ModeParseError {
                input: s.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_parallel() {
        assert_eq!(SwarmMode::default(), SwarmMode::Parallel);
    }

    #[test]
    fn from_str_accepts_canonical_labels_case_insensitively() {
        assert_eq!("parallel".parse::<SwarmMode>().unwrap(), SwarmMode::Parallel);
        assert_eq!("PARALLEL".parse::<SwarmMode>().unwrap(), SwarmMode::Parallel);
        assert_eq!("PaRaLlEl".parse::<SwarmMode>().unwrap(), SwarmMode::Parallel);
        assert_eq!(
            "tournament".parse::<SwarmMode>().unwrap(),
            SwarmMode::Tournament
        );
        assert_eq!(
            "TOURNAMENT".parse::<SwarmMode>().unwrap(),
            SwarmMode::Tournament
        );
        assert_eq!(
            "sequential".parse::<SwarmMode>().unwrap(),
            SwarmMode::Sequential
        );
        assert_eq!(
            "SEQUENTIAL".parse::<SwarmMode>().unwrap(),
            SwarmMode::Sequential
        );
    }

    #[test]
    fn from_str_trims_surrounding_whitespace() {
        assert_eq!("  parallel  ".parse::<SwarmMode>().unwrap(), SwarmMode::Parallel);
        assert_eq!("\ttournament\n".parse::<SwarmMode>().unwrap(), SwarmMode::Tournament);
    }

    #[test]
    fn from_str_accepts_common_aliases() {
        assert_eq!("default".parse::<SwarmMode>().unwrap(), SwarmMode::Parallel);
        assert_eq!("".parse::<SwarmMode>().unwrap(), SwarmMode::Parallel);
        assert_eq!("competitive".parse::<SwarmMode>().unwrap(), SwarmMode::Tournament);
        assert_eq!("serial".parse::<SwarmMode>().unwrap(), SwarmMode::Sequential);
    }

    #[test]
    fn from_str_rejects_unknown_input_with_descriptive_error() {
        let err = "tournamnet".parse::<SwarmMode>().unwrap_err();
        assert_eq!(err.input, "tournamnet");
        let message = err.to_string();
        assert!(
            message.contains("tournamnet"),
            "error must echo the offending input, got: {}",
            message
        );
        assert!(
            message.contains("parallel"),
            "error must list valid options, got: {}",
            message
        );
        assert!(
            message.contains("tournament"),
            "error must list valid options, got: {}",
            message
        );
        assert!(
            message.contains("sequential"),
            "error must list valid options, got: {}",
            message
        );
    }

    #[test]
    fn parse_or_default_falls_back_silently_on_unknown_input() {
        assert_eq!(SwarmMode::parse_or_default("tournamnet"), SwarmMode::Parallel);
        assert_eq!(SwarmMode::parse_or_default("garbage"), SwarmMode::Parallel);
        assert_eq!(SwarmMode::parse_or_default(""), SwarmMode::Parallel);
    }

    #[test]
    fn parse_or_default_returns_correct_variant_for_valid_input() {
        assert_eq!(SwarmMode::parse_or_default("tournament"), SwarmMode::Tournament);
        assert_eq!(SwarmMode::parse_or_default("SEQUENTIAL"), SwarmMode::Sequential);
    }

    #[test]
    fn display_uses_canonical_label() {
        assert_eq!(SwarmMode::Parallel.to_string(), "parallel");
        assert_eq!(SwarmMode::Tournament.to_string(), "tournament");
        assert_eq!(SwarmMode::Sequential.to_string(), "sequential");
    }

    #[test]
    fn label_matches_display_output() {
        for mode in SwarmMode::all() {
            assert_eq!(mode.label(), mode.to_string().as_str());
        }
    }

    #[test]
    fn all_variants_are_listed_in_declaration_order() {
        let all = SwarmMode::all();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0], SwarmMode::Parallel);
        assert_eq!(all[1], SwarmMode::Tournament);
        assert_eq!(all[2], SwarmMode::Sequential);
    }

    #[test]
    fn serde_round_trip_uses_snake_case() {
        for mode in SwarmMode::all() {
            let serialized = serde_json::to_string(mode).expect("serialize");
            assert_eq!(
                serialized,
                format!("\"{}\"", mode.label()),
                "serde must emit the canonical label"
            );
            let deserialized: SwarmMode =
                serde_json::from_str(&serialized).expect("deserialize");
            assert_eq!(deserialized, *mode);
        }
    }

    #[test]
    fn serde_deserialize_is_case_sensitive_to_match_display() {
        let result: Result<SwarmMode, _> = serde_json::from_str("\"TOURNAMENT\"");
        assert!(
            result.is_err(),
            "serde must reject uppercase to keep the wire format canonical"
        );
    }

    #[test]
    fn mode_parse_error_implements_std_error() {
        let err = "xyz".parse::<SwarmMode>().unwrap_err();
        let as_dyn: &dyn std::error::Error = &err;
        assert!(as_dyn.to_string().contains("xyz"));
    }

    #[test]
    fn mode_is_copy_and_eq() {
        let a = SwarmMode::Tournament;
        let b = a;
        assert_eq!(a, b);
        let mut set = std::collections::HashSet::new();
        set.insert(SwarmMode::Parallel);
        set.insert(SwarmMode::Parallel);
        assert_eq!(set.len(), 1, "HashSet must dedupe identical modes");
    }
}
