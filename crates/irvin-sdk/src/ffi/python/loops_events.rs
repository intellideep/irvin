//! Loop event data transfer objects for the Python FFI boundary.
//!
//! Every autonomous loop managed by `irvin_loops::LoopOrchestrator` emits a
//! stream of `LoopEvent` values describing its lifecycle. The types in this
//! module provide a stable, JSON-serializable projection of those events that
//! `AsyncJsonStream` forwards to Python clients without exposing internal
//! engine types across the FFI boundary.

use irvin_loops::orchestrator::LoopEvent as OrchestratorLoopEvent;
use irvin_loops::orchestrator::LoopReport as OrchestratorLoopReport;
use irvin_loops::IterationSummary as RustIterationSummary;

/// Lightweight per-iteration summary exposed to Python clients.
///
/// Mirrors `irvin_loops::IterationSummary` field-by-field so the FFI boundary
/// only performs a trivial conversion. The struct is intentionally flat (no
/// nested types, no optional containers beyond `Option<String>`) to keep the
/// JSON payload predictable for downstream dashboards.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IterationSummaryDto {
    /// One-based index of the iteration inside the loop.
    pub iteration: usize,
    /// Composite evaluation score (0-100).
    pub score: u8,
    /// Semantic integrity reported by the compression pipeline (0.0-1.0).
    pub integrity: f32,
    /// Wall-clock duration of the iteration in seconds.
    pub duration_secs: f64,
    /// Workspace-relative paths of the files touched by the iteration.
    pub files_changed: Vec<String>,
    /// Error message when the iteration failed, `None` on success.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl From<RustIterationSummary> for IterationSummaryDto {
    fn from(s: RustIterationSummary) -> Self {
        Self {
            iteration: s.iteration,
            score: s.score,
            integrity: s.integrity,
            duration_secs: s.duration_secs,
            files_changed: s.files_changed,
            error: s.error,
        }
    }
}

/// A single lifecycle event emitted by an autonomous loop.
///
/// The tagged-union representation mirrors `OrchestratorLoopEvent` one to one
/// but uses only primitive types and `Vec<String>` so the payload survives
/// JSON round-trips consumed by Python clients.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum LoopEventDto {
    /// Emitted once when the loop is created and accepted by the orchestrator.
    Created {
        /// Identifier of the loop that was just created.
        loop_id: String,
        /// Natural-language goal that drives the loop.
        goal: String,
        /// Upper bound on the number of iterations the loop is allowed to run.
        max_iterations: usize,
    },

    /// Emitted at the start of every iteration, before plan generation.
    IterationStarted {
        /// Identifier of the loop whose iteration is starting.
        loop_id: String,
        /// One-based index of the iteration that is about to run.
        iteration: usize,
    },

    /// Emitted when an iteration finishes and its evaluation score is known.
    IterationCompleted {
        /// Identifier of the loop that finished an iteration.
        loop_id: String,
        /// One-based index of the iteration that just completed.
        iteration: usize,
        /// Composite score assigned to the iteration by the evaluator.
        score: u8,
        /// Semantic integrity score reported by the compression pipeline.
        integrity: f32,
        /// Workspace-relative paths of the files modified by the iteration.
        files_changed: Vec<String>,
    },

    /// Emitted when an iteration is rejected by the guardian or the evaluator
    /// and its changes are rolled back.
    IterationFailed {
        /// Identifier of the loop whose iteration failed.
        loop_id: String,
        /// One-based index of the failed iteration.
        iteration: usize,
        /// Human-readable explanation of the failure.
        reason: String,
        /// Whether the engine managed to roll back the partial changes.
        rolled_back: bool,
    },

    /// Emitted whenever the loop transitions between idle, running, paused,
    /// completed, failed or cancelled states.
    StatusChanged {
        /// Identifier of the loop whose status changed.
        loop_id: String,
        /// New textual status of the loop.
        status: String,
    },

    /// Terminal event emitted when the loop reaches its evaluation threshold
    /// or exhausts its iteration budget successfully.
    Completed {
        /// Identifier of the loop that reached a terminal state.
        loop_id: String,
        /// Final execution report produced by the orchestrator.
        report: LoopReportDto,
    },

    /// Terminal event emitted when the loop cannot make further progress.
    Failed {
        /// Identifier of the loop that terminated with a fatal error.
        loop_id: String,
        /// Human-readable description of the terminal error.
        error: String,
    },
}

/// Final summary of a completed or failed loop execution.
///
/// Carries the aggregated metrics that downstream consumers (dashboards,
/// Python clients, changelog writers) need to render a human-readable
/// report without re-parsing the iteration history.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LoopReportDto {
    /// Identifier of the loop this report belongs to.
    pub loop_id: String,
    /// Natural-language goal that drove the loop execution.
    pub goal: String,
    /// Whether the loop reached its acceptance threshold.
    pub success: bool,
    /// Total number of iterations executed before termination.
    pub total_iterations: usize,
    /// Highest composite score observed across all iterations.
    pub best_score: u8,
    /// Mean semantic integrity observed across all iterations.
    pub avg_integrity: f32,
    /// Wall-clock duration of the entire loop execution in seconds.
    pub total_duration_secs: f64,
    /// Workspace-relative paths of the files modified during the loop.
    pub files_changed: Vec<String>,
    /// Human-readable summary of the loop outcome.
    pub summary: String,
    /// Per-iteration history. Empty when the orchestrator did not populate
    /// the field (older engine versions) so Python clients degrade gracefully.
    #[serde(default)]
    pub iterations: Vec<IterationSummaryDto>,
}

impl From<OrchestratorLoopEvent> for LoopEventDto {
    fn from(event: OrchestratorLoopEvent) -> Self {
        use irvin_loops::orchestrator::LoopEvent as LE;
        match event {
            LE::Created {
                loop_id,
                goal,
                max_iterations,
            } => Self::Created {
                loop_id,
                goal,
                max_iterations,
            },
            LE::IterationStarted { loop_id, iteration } => {
                Self::IterationStarted { loop_id, iteration }
            }
            LE::IterationCompleted {
                loop_id,
                iteration,
                score,
                integrity,
                files_changed,
            } => Self::IterationCompleted {
                loop_id,
                iteration,
                score,
                integrity,
                files_changed,
            },
            LE::IterationFailed {
                loop_id,
                iteration,
                reason,
                rolled_back,
            } => Self::IterationFailed {
                loop_id,
                iteration,
                reason,
                rolled_back,
            },
            LE::StatusChanged { loop_id, status } => {
                Self::StatusChanged { loop_id, status }
            }
            LE::Completed { loop_id, report } => Self::Completed {
                loop_id,
                report: LoopReportDto::from(report),
            },
            LE::Failed { loop_id, error } => Self::Failed { loop_id, error },
        }
    }
}

impl From<OrchestratorLoopReport> for LoopReportDto {
    fn from(report: OrchestratorLoopReport) -> Self {
        Self {
            loop_id: report.loop_id,
            goal: report.goal,
            success: report.success,
            total_iterations: report.total_iterations,
            best_score: report.best_score,
            avg_integrity: report.avg_integrity,
            total_duration_secs: report.total_duration_secs,
            files_changed: report.files_changed,
            summary: report.summary,
            iterations: report.iterations.into_iter().map(Into::into).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_iterations() -> Vec<RustIterationSummary> {
        vec![
            RustIterationSummary {
                iteration: 1,
                score: 45,
                integrity: 0.70,
                duration_secs: 18.2,
                files_changed: vec!["src/auth.rs".to_string()],
                error: None,
            },
            RustIterationSummary {
                iteration: 2,
                score: 72,
                integrity: 0.85,
                duration_secs: 24.1,
                files_changed: vec!["src/auth.rs".to_string()],
                error: None,
            },
            RustIterationSummary {
                iteration: 3,
                score: 88,
                integrity: 0.93,
                duration_secs: 30.5,
                files_changed: vec![
                    "src/auth.rs".to_string(),
                    "src/auth/jwt.rs".to_string(),
                ],
                error: None,
            },
            RustIterationSummary {
                iteration: 4,
                score: 92,
                integrity: 0.96,
                duration_secs: 54.7,
                files_changed: vec!["src/auth/jwt.rs".to_string()],
                error: None,
            },
        ]
    }

    fn sample_report() -> OrchestratorLoopReport {
        OrchestratorLoopReport {
            loop_id: "loop_abc123".to_string(),
            goal: "Refactor the authentication module".to_string(),
            success: true,
            total_iterations: 4,
            best_score: 92,
            avg_integrity: 0.94,
            total_duration_secs: 127.5,
            files_changed: vec![
                "src/auth.rs".to_string(),
                "src/auth/jwt.rs".to_string(),
            ],
            summary: "Loop completed successfully".to_string(),
            iterations: sample_iterations(),
        }
    }

    #[test]
    fn report_dto_preserves_every_field() {
        let orchestrator_report = sample_report();
        let dto = LoopReportDto::from(orchestrator_report.clone());

        assert_eq!(dto.loop_id, orchestrator_report.loop_id);
        assert_eq!(dto.goal, orchestrator_report.goal);
        assert_eq!(dto.success, orchestrator_report.success);
        assert_eq!(dto.total_iterations, orchestrator_report.total_iterations);
        assert_eq!(dto.best_score, orchestrator_report.best_score);
        assert!((dto.avg_integrity - orchestrator_report.avg_integrity).abs() < f32::EPSILON);
        assert!(
            (dto.total_duration_secs - orchestrator_report.total_duration_secs).abs()
                < f64::EPSILON
        );
        assert_eq!(dto.files_changed, orchestrator_report.files_changed);
        assert_eq!(dto.summary, orchestrator_report.summary);
        assert_eq!(dto.iterations.len(), orchestrator_report.iterations.len());
    }

    #[test]
    fn report_dto_iterations_match_source_field_by_field() {
        let dto = LoopReportDto::from(sample_report());

        assert_eq!(dto.iterations.len(), 4);

        let first = &dto.iterations[0];
        assert_eq!(first.iteration, 1);
        assert_eq!(first.score, 45);
        assert!((first.integrity - 0.70).abs() < f32::EPSILON);
        assert!((first.duration_secs - 18.2).abs() < f64::EPSILON);
        assert_eq!(first.files_changed, vec!["src/auth.rs"]);
        assert!(first.error.is_none());

        let last = &dto.iterations[3];
        assert_eq!(last.iteration, 4);
        assert_eq!(last.score, 92);
        assert!((last.integrity - 0.96).abs() < f32::EPSILON);
        assert!((last.duration_secs - 54.7).abs() < f64::EPSILON);
        assert_eq!(last.files_changed, vec!["src/auth/jwt.rs"]);
    }

    #[test]
    fn iteration_summary_dto_round_trips_through_json() {
        let original = IterationSummaryDto {
            iteration: 7,
            score: 81,
            integrity: 0.88,
            duration_secs: 12.34,
            files_changed: vec!["src/lib.rs".to_string(), "src/main.rs".to_string()],
            error: Some("LSP timeout".to_string()),
        };

        let json = serde_json::to_string(&original).unwrap();
        let recovered: IterationSummaryDto = serde_json::from_str(&json).unwrap();

        assert_eq!(recovered.iteration, original.iteration);
        assert_eq!(recovered.score, original.score);
        assert!((recovered.integrity - original.integrity).abs() < f32::EPSILON);
        assert!((recovered.duration_secs - original.duration_secs).abs() < f64::EPSILON);
        assert_eq!(recovered.files_changed, original.files_changed);
        assert_eq!(recovered.error, original.error);
    }

    #[test]
    fn iteration_summary_dto_skips_none_error_on_serialize() {
        let dto = IterationSummaryDto {
            iteration: 1,
            score: 90,
            integrity: 0.95,
            duration_secs: 5.0,
            files_changed: vec!["a.rs".to_string()],
            error: None,
        };

        let json = serde_json::to_string(&dto).unwrap();
        assert!(
            !json.contains("error"),
            "None error should be omitted from JSON, got: {}",
            json
        );
    }

    #[test]
    fn iteration_summary_dto_includes_error_when_present() {
        let dto = IterationSummaryDto {
            iteration: 2,
            score: 30,
            integrity: 0.40,
            duration_secs: 8.5,
            files_changed: vec!["b.rs".to_string()],
            error: Some("compilation failed".to_string()),
        };

        let json = serde_json::to_string(&dto).unwrap();
        assert!(
            json.contains(r#""error":"compilation failed""#),
            "error should be serialized when present, got: {}",
            json
        );
    }

    #[test]
    fn iteration_summary_dto_deserializes_missing_error_as_none() {
        let json = r#"{
            "iteration": 3,
            "score": 75,
            "integrity": 0.82,
            "duration_secs": 11.0,
            "files_changed": ["c.rs"]
        }"#;
        let dto: IterationSummaryDto = serde_json::from_str(json).unwrap();
        assert!(dto.error.is_none());
        assert_eq!(dto.iteration, 3);
        assert_eq!(dto.score, 75);
    }

    #[test]
    fn iteration_summary_from_rust_copies_every_field() {
        let rust = RustIterationSummary {
            iteration: 5,
            score: 66,
            integrity: 0.77,
            duration_secs: 9.99,
            files_changed: vec!["x.rs".to_string()],
            error: Some("guardian blocked".to_string()),
        };

        let dto = IterationSummaryDto::from(rust);

        assert_eq!(dto.iteration, 5);
        assert_eq!(dto.score, 66);
        assert!((dto.integrity - 0.77).abs() < f32::EPSILON);
        assert!((dto.duration_secs - 9.99).abs() < f64::EPSILON);
        assert_eq!(dto.files_changed, vec!["x.rs"]);
        assert_eq!(dto.error.as_deref(), Some("guardian blocked"));
    }

    #[test]
    fn created_variant_round_trips() {
        let event = OrchestratorLoopEvent::Created {
            loop_id: "loop_001".to_string(),
            goal: "Add pagination".to_string(),
            max_iterations: 10,
        };
        let dto = LoopEventDto::from(event);

        match dto {
            LoopEventDto::Created {
                loop_id,
                goal,
                max_iterations,
            } => {
                assert_eq!(loop_id, "loop_001");
                assert_eq!(goal, "Add pagination");
                assert_eq!(max_iterations, 10);
            }
            other => panic!("expected Created, got {:?}", other),
        }
    }

    #[test]
    fn iteration_started_variant_round_trips() {
        let event = OrchestratorLoopEvent::IterationStarted {
            loop_id: "loop_002".to_string(),
            iteration: 3,
        };
        let dto = LoopEventDto::from(event);

        match dto {
            LoopEventDto::IterationStarted { loop_id, iteration } => {
                assert_eq!(loop_id, "loop_002");
                assert_eq!(iteration, 3);
            }
            other => panic!("expected IterationStarted, got {:?}", other),
        }
    }

    #[test]
    fn iteration_completed_variant_round_trips() {
        let event = OrchestratorLoopEvent::IterationCompleted {
            loop_id: "loop_003".to_string(),
            iteration: 2,
            score: 85,
            integrity: 0.91,
            files_changed: vec!["src/main.rs".to_string()],
        };
        let dto = LoopEventDto::from(event);

        match dto {
            LoopEventDto::IterationCompleted {
                loop_id,
                iteration,
                score,
                integrity,
                files_changed,
            } => {
                assert_eq!(loop_id, "loop_003");
                assert_eq!(iteration, 2);
                assert_eq!(score, 85);
                assert!((integrity - 0.91).abs() < f32::EPSILON);
                assert_eq!(files_changed, vec!["src/main.rs"]);
            }
            other => panic!("expected IterationCompleted, got {:?}", other),
        }
    }

    #[test]
    fn iteration_failed_variant_round_trips() {
        let event = OrchestratorLoopEvent::IterationFailed {
            loop_id: "loop_004".to_string(),
            iteration: 1,
            reason: "Guardian blocked: unsafe eval".to_string(),
            rolled_back: true,
        };
        let dto = LoopEventDto::from(event);

        match dto {
            LoopEventDto::IterationFailed {
                loop_id,
                iteration,
                reason,
                rolled_back,
            } => {
                assert_eq!(loop_id, "loop_004");
                assert_eq!(iteration, 1);
                assert_eq!(reason, "Guardian blocked: unsafe eval");
                assert!(rolled_back);
            }
            other => panic!("expected IterationFailed, got {:?}", other),
        }
    }

    #[test]
    fn status_changed_variant_round_trips() {
        let event = OrchestratorLoopEvent::StatusChanged {
            loop_id: "loop_005".to_string(),
            status: "Paused".to_string(),
        };
        let dto = LoopEventDto::from(event);

        match dto {
            LoopEventDto::StatusChanged { loop_id, status } => {
                assert_eq!(loop_id, "loop_005");
                assert_eq!(status, "Paused");
            }
            other => panic!("expected StatusChanged, got {:?}", other),
        }
    }

    #[test]
    fn completed_variant_embeds_report_dto_with_iterations() {
        let report = sample_report();
        let event = LoopEventDto::Completed {
            loop_id: report.loop_id.clone(),
            report: LoopReportDto::from(report),
        };

        match event {
            LoopEventDto::Completed { loop_id, report } => {
                assert_eq!(loop_id, "loop_abc123");
                assert!(report.success);
                assert_eq!(report.best_score, 92);
                assert_eq!(report.files_changed.len(), 2);
                assert_eq!(report.iterations.len(), 4);
                assert_eq!(report.iterations[0].score, 45);
                assert_eq!(report.iterations[3].score, 92);
            }
            other => panic!("expected Completed, got {:?}", other),
        }
    }

    #[test]
    fn failed_variant_round_trips() {
        let event = OrchestratorLoopEvent::Failed {
            loop_id: "loop_006".to_string(),
            error: "Plan generation failed: LLM timeout".to_string(),
        };
        let dto = LoopEventDto::from(event);

        match dto {
            LoopEventDto::Failed { loop_id, error } => {
                assert_eq!(loop_id, "loop_006");
                assert_eq!(error, "Plan generation failed: LLM timeout");
            }
            other => panic!("expected Failed, got {:?}", other),
        }
    }

    #[test]
    fn json_serialization_uses_snake_case_tag() {
        let event = LoopEventDto::IterationStarted {
            loop_id: "loop_json".to_string(),
            iteration: 7,
        };
        let json = serde_json::to_string(&event).unwrap();

        assert!(
            json.contains(r#""type":"iteration_started""#),
            "expected snake_case tag in JSON, got: {}",
            json
        );
        assert!(json.contains(r#""loop_id":"loop_json""#));
        assert!(json.contains(r#""iteration":7"#));
    }

    #[test]
    fn json_deserialization_recovers_variant() {
        let json = r#"{"type":"iteration_completed","data":{"loop_id":"loop_x","iteration":2,"score":90,"integrity":0.95,"files_changed":["a.rs","b.rs"]}}"#;
        let dto: LoopEventDto = serde_json::from_str(json).unwrap();

        match dto {
            LoopEventDto::IterationCompleted {
                loop_id,
                iteration,
                score,
                integrity,
                files_changed,
            } => {
                assert_eq!(loop_id, "loop_x");
                assert_eq!(iteration, 2);
                assert_eq!(score, 90);
                assert!((integrity - 0.95).abs() < f32::EPSILON);
                assert_eq!(files_changed, vec!["a.rs", "b.rs"]);
            }
            other => panic!("expected IterationCompleted, got {:?}", other),
        }
    }

    #[test]
    fn json_round_trip_preserves_completed_report_with_iterations() {
        let original = LoopEventDto::Completed {
            loop_id: "loop_rt".to_string(),
            report: LoopReportDto::from(sample_report()),
        };

        let json = serde_json::to_string(&original).unwrap();
        let recovered: LoopEventDto = serde_json::from_str(&json).unwrap();

        match recovered {
            LoopEventDto::Completed { loop_id, report } => {
                assert_eq!(loop_id, "loop_rt");
                assert_eq!(report.loop_id, "loop_abc123");
                assert!(report.success);
                assert_eq!(report.total_iterations, 4);
                assert_eq!(report.best_score, 92);
                assert_eq!(report.iterations.len(), 4);
                assert_eq!(report.iterations[0].iteration, 1);
                assert_eq!(report.iterations[0].score, 45);
                assert_eq!(report.iterations[3].iteration, 4);
                assert_eq!(report.iterations[3].score, 92);
            }
            other => panic!("expected Completed after round-trip, got {:?}", other),
        }
    }

    #[test]
    fn json_round_trip_preserves_iteration_failed() {
        let original = LoopEventDto::IterationFailed {
            loop_id: "loop_fail".to_string(),
            iteration: 5,
            reason: "budget exhausted".to_string(),
            rolled_back: false,
        };

        let json = serde_json::to_string(&original).unwrap();
        let recovered: LoopEventDto = serde_json::from_str(&json).unwrap();

        match recovered {
            LoopEventDto::IterationFailed {
                loop_id,
                iteration,
                reason,
                rolled_back,
            } => {
                assert_eq!(loop_id, "loop_fail");
                assert_eq!(iteration, 5);
                assert_eq!(reason, "budget exhausted");
                assert!(!rolled_back);
            }
            other => panic!("expected IterationFailed after round-trip, got {:?}", other),
        }
    }

    #[test]
    fn report_dto_handles_empty_files_changed() {
        let mut orchestrator_report = sample_report();
        orchestrator_report.files_changed = Vec::new();

        let dto = LoopReportDto::from(orchestrator_report);
        assert!(dto.files_changed.is_empty());

        let json = serde_json::to_string(&dto).unwrap();
        assert!(json.contains(r#""files_changed":[]"#));
    }

    #[test]
    fn report_dto_handles_empty_iterations() {
        let mut orchestrator_report = sample_report();
        orchestrator_report.iterations.clear();

        let dto = LoopReportDto::from(orchestrator_report);
        assert!(dto.iterations.is_empty());

        let json = serde_json::to_string(&dto).unwrap();
        assert!(
            json.contains(r#""iterations":[]"#),
            "empty iterations must serialize as [], got: {}",
            json
        );
    }

    #[test]
    fn completed_event_with_empty_report_files_serializes() {
        let mut report = sample_report();
        report.files_changed.clear();
        report.summary = String::new();

        let event = LoopEventDto::Completed {
            loop_id: "loop_empty".to_string(),
            report: LoopReportDto::from(report),
        };

        let json = serde_json::to_string(&event).unwrap();
        let recovered: LoopEventDto = serde_json::from_str(&json).unwrap();

        match recovered {
            LoopEventDto::Completed { report, .. } => {
                assert!(report.files_changed.is_empty());
                assert!(report.summary.is_empty());
                assert_eq!(report.iterations.len(), 4);
            }
            other => panic!("expected Completed, got {:?}", other),
        }
    }

    #[test]
    fn report_without_iterations_field_deserializes_to_empty_vec() {
        // Simulates a payload from an older engine version that predates the
        // iterations field. The #[serde(default)] annotation must fill it
        // with an empty Vec instead of failing deserialization.
        let json = r#"{
            "loop_id": "loop_legacy",
            "goal": "Legacy goal",
            "success": true,
            "total_iterations": 2,
            "best_score": 80,
            "avg_integrity": 0.85,
            "total_duration_secs": 42.0,
            "files_changed": ["old.rs"],
            "summary": "done"
        }"#;

        let dto: LoopReportDto = serde_json::from_str(json).unwrap();
        assert!(
            dto.iterations.is_empty(),
            "legacy payload must deserialize with empty iterations, got {} items",
            dto.iterations.len()
        );
        assert_eq!(dto.loop_id, "loop_legacy");
        assert_eq!(dto.best_score, 80);
    }

    #[test]
    fn iterations_with_mixed_success_and_error_serialize_correctly() {
        let mut report = sample_report();
        report.iterations = vec![
            RustIterationSummary {
                iteration: 1,
                score: 20,
                integrity: 0.30,
                duration_secs: 5.0,
                files_changed: vec![],
                error: Some("compilation failed: missing import".to_string()),
            },
            RustIterationSummary {
                iteration: 2,
                score: 95,
                integrity: 0.99,
                duration_secs: 40.0,
                files_changed: vec!["src/fixed.rs".to_string()],
                error: None,
            },
        ];

        let dto = LoopReportDto::from(report);
        let json = serde_json::to_string(&dto).unwrap();

        assert!(json.contains(r#""error":"compilation failed: missing import""#));
        assert!(
            !json.contains(r#""error":null"#),
            "None errors must be omitted, not serialized as null"
        );

        let recovered: LoopReportDto = serde_json::from_str(&json).unwrap();
        assert_eq!(recovered.iterations.len(), 2);
        assert_eq!(
            recovered.iterations[0].error.as_deref(),
            Some("compilation failed: missing import")
        );
        assert!(recovered.iterations[1].error.is_none());
    }
}
