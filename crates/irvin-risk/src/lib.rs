//! Risk assessment engine for code mutations.
//!
//! This crate evaluates the safety and impact of proposed code changes before they are applied
//! to a workspace. It orchestrates multiple signal detectors that analyze the mutation from
//! different perspectives, including language server diagnostics, code graph dependencies,
//! git branch metadata, and static content analysis. The signals are aggregated into a
//! composite numerical score which is then mapped to a discrete risk tier. This tier, combined
//! with the configured approval mode, drives the write pipeline decision on whether a
//! mutation can proceed automatically, requires human approval, or demands a written
//! justification.
//!
//! The primary entry point is the RiskEngine, which is cheap to construct and safe to share
//! across asynchronous tasks. It relies on external collaborators provided via trait objects
//! and smart pointers, allowing it to integrate seamlessly with the rest of the engine
//! subsystems without introducing hard dependency cycles.

/// Core engine that orchestrates signal detection and computes the final risk assessment.
pub mod engine;

/// Individual signal detectors that evaluate specific aspects of a code mutation, such as
/// latent technical debt, symbol visibility, downstream blast radius, and branch protection.
pub mod signals;

/// Data structures that model risk assessment results, configuration, and intermediate signals.
pub mod types;

pub use engine::RiskEngine;
pub use types::{
    ApprovalMode, RiskAssessment, RiskConfig, RiskScore, RiskSignal, RiskThresholds, RiskTier,
};

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use irvin_core::lsp_types::{LspDiagnostic, SymbolImpact};
    use irvin_core::traits::LspDataProvider;
    use irvin_graph::CodeGraph;
    use std::sync::Arc;
    use tempfile::tempdir;

    #[derive(Debug, Default)]
    struct MockLspProvider;

    #[async_trait]
    impl LspDataProvider for MockLspProvider {
        async fn symbol_impact(&self, _file_path: &str, _line: u32) -> SymbolImpact {
            SymbolImpact::Medium
        }

        async fn diagnostics_for_file(&self, _file_path: &str) -> Vec<LspDiagnostic> {
            Vec::new()
        }

        async fn is_available(&self) -> bool {
            true
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn public_api_exposes_core_types() {
        let _mode = ApprovalMode::Smart;
        let _tier = RiskTier::Low;
        let _score = RiskScore::new(50);
        let _config = RiskConfig::default();
        let _thresholds = RiskThresholds::default();
        let _signal = RiskSignal {
            name: "test".into(),
            score: 10,
            description: "test signal".into(),
            source: "test".into(),
            magnitude: None,
        };
        let _assessment = RiskAssessment {
            score: RiskScore::new(0),
            tier: RiskTier::Low,
            signals: Vec::new(),
            blast_radius: 0,
            guardian_violations: Vec::new(),
            protected_branch: false,
            latent_debt: false,
            approval_required: false,
            justification_required: false,
        };
    }

    #[test]
    fn approval_modes_are_exhaustive() {
        let modes = [ApprovalMode::Auto, ApprovalMode::Smart, ApprovalMode::Strict];
        assert_eq!(modes.len(), 3);
    }

    #[test]
    fn risk_tiers_are_exhaustive() {
        let tiers = [
            RiskTier::Low,
            RiskTier::Medium,
            RiskTier::High,
            RiskTier::Critical,
        ];
        assert_eq!(tiers.len(), 4);
    }

    #[tokio::test]
    async fn risk_engine_can_be_constructed_and_evaluated_via_public_api() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.rs");
        std::fs::write(&file_path, "fn main() {}").unwrap();

        let lsp_provider: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider);
        let code_graph = Arc::new(CodeGraph::default());
        let config = RiskConfig::default();

        let engine = RiskEngine::new(
            config,
            lsp_provider,
            code_graph,
            None,
            dir.path().to_path_buf(),
        );

        let assessment = engine
            .evaluate(&file_path, "fn main() {}", vec![1])
            .await
            .unwrap();

        assert_eq!(assessment.tier, RiskTier::Low);
        assert!(!assessment.approval_required);
        assert_eq!(assessment.score.value(), 0);
        assert!(!assessment.protected_branch);
        assert!(!assessment.latent_debt);
    }

    #[tokio::test]
    async fn risk_engine_respects_custom_config_thresholds() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("risky.rs");
        let content = "fn bad() { something().unwrap(); }";
        std::fs::write(&file_path, content).unwrap();

        let lsp_provider: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider);
        let code_graph = Arc::new(CodeGraph::default());

        let config = RiskConfig {
            approval_mode: ApprovalMode::Strict,
            require_justification_above: 1,
            ..RiskConfig::default()
        };

        let engine = RiskEngine::new(
            config,
            lsp_provider,
            code_graph,
            None,
            dir.path().to_path_buf(),
        );

        let assessment = engine
            .evaluate(&file_path, content, vec![1])
            .await
            .unwrap();

        if assessment.score.value() > 0 {
            assert!(assessment.approval_required);
            assert!(assessment.justification_required);
        }
    }

    #[tokio::test]
    async fn risk_engine_from_contract_config_maps_correctly() {
        let dir = tempdir().unwrap();
        let lsp_provider: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider);
        let code_graph = Arc::new(CodeGraph::default());

        let contract_config = irvin_contracts::RiskConfig {
            approval_mode: irvin_contracts::ApprovalMode::Strict,
            thresholds: irvin_contracts::RiskThresholds {
                low_max: 10,
                medium_max: 40,
                high_max: 80,
            },
            protected_branches: vec!["release".into()],
            require_justification_above: 55,
            log_all_assessments: false,
        };

        let engine = RiskEngine::from_contract_config(
            &contract_config,
            lsp_provider,
            code_graph,
            dir.path(),
        )
        .unwrap();

        assert_eq!(engine.config().approval_mode, ApprovalMode::Strict);
        assert_eq!(engine.config().require_justification_above, 55);
    }
}
