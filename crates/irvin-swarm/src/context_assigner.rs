//! Context assignment for swarm agents.
//!
//! Given a global goal and the project's code graph, this module partitions
//! the work into agent specifications by extracting entity names from the
//! goal using a simple NER-like heuristic, mapping file paths to roles via
//! path-pattern heuristics, grouping entities by role to form agent scopes,
//! and producing a `SwarmAgentSpec` with seeds and an auto-generated plan
//! for each role.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::Result;
use irvin_context::gather_structural_context;
use irvin_graph::CodeGraph;
use irvin_planner::types::Plan;
use irvin_planner::Planner;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use super::types::{AgentId, AgentRole, SwarmAgentSpec, SwarmConfig};

/// Assigns context (subgraph seeds and plans) to each agent in the swarm.
#[derive(Debug)]
pub struct ContextAssigner {
    code_graph: Arc<CodeGraph>,
    planner: Arc<Planner>,
    config: SwarmConfig,
}

impl ContextAssigner {
    /// Create a new context assigner.
    #[must_use]
    pub fn new(
        code_graph: Arc<CodeGraph>,
        planner: Arc<Planner>,
        config: SwarmConfig,
    ) -> Self {
        Self {
            code_graph,
            planner,
            config,
        }
    }

    /// Partition the global goal into agent specifications.
    ///
    /// The method extracts keywords from the goal, queries the code graph
    /// for entities matching those keywords, classifies each matched file
    /// into a role using path heuristics, groups seeds by role, generates
    /// an autonomous plan scoped to each role, and caps the number of
    /// agents to `config.effective_max_agents()`.
    pub async fn assign(&self, goal: &str) -> Result<Vec<SwarmAgentSpec>> {
        info!("Assigning context for goal: {}", goal);

        let keywords = Self::extract_keywords(goal);
        debug!("Extracted {} keywords: {:?}", keywords.len(), keywords);

        if keywords.is_empty() {
            warn!("No keywords extracted from goal; creating single generic agent");
            return self.single_generic_agent(goal).await;
        }

        let mut role_to_seeds: HashMap<AgentRole, HashSet<String>> = HashMap::new();

        for keyword in &keywords {
            let files = self.find_files_for_keyword(keyword).await;
            for file in files {
                let role = Self::classify_file_role(&file);
                role_to_seeds
                    .entry(role)
                    .or_default()
                    .insert(keyword.clone());
            }
        }

        if role_to_seeds.is_empty() {
            warn!("No files matched any role; creating single generic agent");
            return self.single_generic_agent(goal).await;
        }

        let max_agents = self.config.effective_max_agents();
        let mut specs = Vec::new();

        for (role, seeds) in role_to_seeds {
            if specs.len() >= max_agents {
                debug!(
                    "Reached max agents ({}); skipping role {:?}",
                    max_agents, role
                );
                break;
            }

            let seeds_vec: Vec<String> = seeds.into_iter().collect();
            let scoped_goal = format!("[{}] {}", role.label(), goal);

            let plan = match self.planner.generate_plan(&scoped_goal).await {
                Ok(p) => p,
                Err(e) => {
                    warn!(
                        "Failed to generate plan for role {:?}: {}; using empty plan",
                        role, e
                    );
                    Plan::new(scoped_goal)
                }
            };

            let id = format!("agent-{}-{}", role.label().to_lowercase(), specs.len());

            let structural_constraints = self
                .build_structural_constraints(&seeds_vec)
                .await;

            specs.push(SwarmAgentSpec {
                id,
                role,
                subgraph_seeds: seeds_vec,
                plan,
                subgraph_depth: self.config.subgraph_depth,
                structural_constraints,
                ..Default::default()
            });
        }

        info!("Assigned {} agent(s) for goal: {}", specs.len(), goal);
        for spec in &specs {
            debug!(
                "  {} ({}): seeds={:?}",
                spec.role, spec.id, spec.subgraph_seeds
            );
        }

        Ok(specs)
    }

    /// Fallback: produce a single generic agent when no role partition is possible.
    async fn single_generic_agent(&self, goal: &str) -> Result<Vec<SwarmAgentSpec>> {
        let plan = self.planner.generate_plan(goal).await.unwrap_or_else(|e| {
            warn!("Failed to generate plan for generic agent: {}", e);
            Plan::new(goal.to_string())
        });

        let seeds = Self::extract_keywords(goal);
        let structural_constraints = self.build_structural_constraints(&seeds).await;

        Ok(vec![SwarmAgentSpec {
            id: "agent-generic-0".to_string(),
            role: AgentRole::Custom("Generic".to_string()),
            subgraph_seeds: Vec::new(),
            plan,
            subgraph_depth: self.config.subgraph_depth,
            structural_constraints,
            ..Default::default()
        }])
    }

    /// Extract meaningful keywords from a natural language goal.
    ///
    /// Delegates to the planner's keyword extractor, which splits on
    /// whitespace and punctuation, drops stop words, and keeps tokens
    /// with at least 3 characters.
    #[must_use]
    fn extract_keywords(goal: &str) -> Vec<String> {
        irvin_planner::keywords::extract_keywords(goal, usize::MAX)
    }

    /// Find files in the code graph that match a keyword.
    async fn find_files_for_keyword(&self, keyword: &str) -> Vec<String> {
        let seeds = vec![keyword.to_string()];
        match self
            .code_graph
            .get_relevant_subgraph(&seeds, 1, false)
            .await
        {
            Ok(subgraph) => {
                let mut files = HashSet::new();
                for idx in subgraph.node_indices() {
                    let node = &subgraph[idx];
                    if !node.file_path.is_empty() {
                        files.insert(node.file_path.clone());
                    }
                }
                files.into_iter().collect()
            }
            Err(e) => {
                debug!(
                    "Subgraph query failed for keyword '{}': {}",
                    keyword, e
                );
                Vec::new()
            }
        }
    }

    /// Classify a file path into an agent role using path heuristics.
    ///
    /// The method tries each role's path patterns in priority order
    /// (Tests, Config, Docs, Backend, Frontend) and defaults to Backend
    /// for unknown files as the most conservative choice.
    #[must_use]
    fn classify_file_role(path: &str) -> AgentRole {
        let path_lower = path.to_lowercase();

        let roles_in_priority = [
            AgentRole::Tests,
            AgentRole::Config,
            AgentRole::Docs,
            AgentRole::Backend,
            AgentRole::Frontend,
        ];

        for role in roles_in_priority {
            for pattern in role.path_patterns() {
                if path_lower.contains(&pattern.to_lowercase()) {
                    return role;
                }
            }
        }

        AgentRole::Backend
    }

    /// Gather structural constraints from the code graph for dependency awareness.
    async fn build_structural_constraints(
        &self,
        seeds: &[String],
    ) -> Vec<irvin_core::MessageBlock> {
        gather_structural_context(
            &self.code_graph,
            seeds,
            self.config.subgraph_depth,
        )
        .await
        .unwrap_or_default()
    }

    /// Assign context from explicit agent declarations.
    ///
    /// Used when agents are specified via FFI or JSON rather than
    /// auto-partitioned from the goal. Each declaration is converted
    /// into a `SwarmAgentSpec` with its own plan and structural
    /// constraints.
    pub async fn assign_from_declarations(
        &self,
        goal: &str,
        declarations: Vec<AgentDeclaration>,
    ) -> Result<Vec<SwarmAgentSpec>> {
        let mut specs = Vec::with_capacity(declarations.len());

        for decl in declarations {
            let seeds = if decl.seeds.is_empty() {
                Self::extract_keywords(goal)
            } else {
                decl.seeds.clone()
            };

            let scoped_goal = format!("[{}] {}", decl.role.label(), goal);
            let plan = self
                .planner
                .generate_plan(&scoped_goal)
                .await
                .unwrap_or_else(|_| Plan::new(scoped_goal));

            let structural_constraints = self.build_structural_constraints(&seeds).await;

            let mut spec = SwarmAgentSpec::from(decl);
            spec.subgraph_seeds = seeds;
            spec.plan = plan;
            spec.subgraph_depth = self.config.subgraph_depth;
            spec.structural_constraints = structural_constraints;

            specs.push(spec);
        }

        Ok(specs)
    }
}

/// Declaration of an agent with explicit provider configuration.
///
/// Used for explicit agent specification via FFI or JSON.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AgentDeclaration {
    /// Unique identifier for this agent.
    pub id: AgentId,
    /// Specialization role that drives context selection heuristics.
    pub role: AgentRole,
    /// Provider ID used to route LLM requests through the registry.
    pub provider_id: String,
    /// Model ID override when the agent should use a specific model.
    #[serde(default)]
    pub model: Option<String>,
    /// Seed entity names used to extract the agent's subgraph.
    #[serde(default)]
    pub seeds: Vec<String>,
    /// API key override for scoped provider instances.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Base URL override for custom or self-hosted LLM endpoints.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Sampling temperature in the `[0.0, 2.0]` range.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling threshold for cumulative probability cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Maximum number of tokens to generate in the completion.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Custom stop sequences that halt generation when encountered.
    #[serde(default)]
    pub stop: Vec<String>,
    /// Penalty applied to tokens based on their frequency in the text so far.
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Penalty applied to tokens based on their presence in the text so far.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Random seed for deterministic sampling.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Token budget allocated for model reasoning/thinking blocks.
    #[serde(default)]
    pub thinking_budget_tokens: Option<usize>,
    /// Whether to enable server-side prompt caching.
    #[serde(default)]
    pub enable_prompt_caching: bool,
    /// Additional custom HTTP headers to send with provider requests.
    #[serde(default)]
    pub headers: Option<std::collections::HashMap<String, String>>,
    /// Custom HTTP method override for API requests.
    #[serde(default)]
    pub method: Option<String>,
    /// Custom template structure for the request body.
    #[serde(default)]
    pub body_template: Option<String>,
    /// Content-Type header override for requests.
    #[serde(default)]
    pub content_type: Option<String>,
    /// Request timeout duration in seconds.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Whether to stream the LLM response.
    #[serde(default)]
    pub stream: bool,
    /// Command to execute for verifying output or agent state.
    #[serde(default)]
    pub verify_command: Option<String>,
    /// Maximum number of self-healing or retry attempts allowed.
    #[serde(default)]
    pub healer_max_attempts: Option<usize>,
    /// Timeout duration in seconds for self-healing operations.
    #[serde(default)]
    pub healer_timeout_secs: Option<u64>,
    /// Whether to enable recurrent SSM compression across calls.
    #[serde(default)]
    pub ssm_recurrent: bool,
    /// Whether the agent's learned skills are visible to its peers.
    #[serde(default = "default_true")]
    pub share_skills: bool,
    /// Whether the agent reads and writes to the shared memory namespace.
    #[serde(default = "default_true")]
    pub share_memory: bool,
    /// Whether the agent reads and writes to the shared engram namespace.
    #[serde(default = "default_true")]
    pub share_engrams: bool,
    /// Whether to trigger engram consolidation after swarm completion.
    #[serde(default)]
    pub consolidate_on_finish: bool,
}

fn default_true() -> bool {
    true
}

impl From<AgentDeclaration> for SwarmAgentSpec {
    fn from(decl: AgentDeclaration) -> Self {
        Self {
            id: decl.id,
            role: decl.role,
            provider_id: Some(decl.provider_id),
            model: decl.model,
            subgraph_seeds: decl.seeds,
            plan: Plan::default(),
            subgraph_depth: 0,
            structural_constraints: Vec::new(),
            api_key: decl.api_key,
            base_url: decl.base_url,
            temperature: decl.temperature,
            top_p: decl.top_p,
            max_tokens: decl.max_tokens,
            stop: decl.stop,
            frequency_penalty: decl.frequency_penalty,
            presence_penalty: decl.presence_penalty,
            seed: decl.seed,
            thinking_budget_tokens: decl.thinking_budget_tokens,
            enable_prompt_caching: decl.enable_prompt_caching,
            headers: decl.headers,
            method: decl.method,
            body_template: decl.body_template,
            content_type: decl.content_type,
            timeout_secs: decl.timeout_secs,
            stream: decl.stream,
            ssm_recurrent: decl.ssm_recurrent,
            share_skills: decl.share_skills,
            share_memory: decl.share_memory,
            share_engrams: decl.share_engrams,
            verify_command: decl.verify_command,
            healer_verify_command_default: None,
            healer_max_attempts: decl.healer_max_attempts,
            healer_timeout_secs: decl.healer_timeout_secs,
            consolidate_on_finish: decl.consolidate_on_finish,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_storage::MemoryBackend;
    use std::path::PathBuf;

    fn make_test_graph() -> Arc<CodeGraph> {
        let backend = Arc::new(MemoryBackend::new("test"));
        Arc::new(CodeGraph::new_sync(backend, PathBuf::from("."), "test"))
    }

    fn make_test_planner(graph: Arc<CodeGraph>) -> Arc<Planner> {
        Arc::new(Planner::new(graph, None))
    }

    fn make_test_config() -> SwarmConfig {
        SwarmConfig {
            max_agents: 4,
            subgraph_depth: 2,
            ..Default::default()
        }
    }

    #[test]
    fn extract_keywords_filters_stop_words() {
        let kw = ContextAssigner::extract_keywords(
            "Refactor the authentication module to use JWT tokens",
        );
        assert!(kw.iter().any(|k| k == "authentication"));
        assert!(kw.iter().any(|k| k == "module"));
        assert!(kw.iter().any(|k| k == "JWT"));
        assert!(kw.iter().any(|k| k == "tokens"));
        assert!(!kw.iter().any(|k| k == "the"));
        assert!(!kw.iter().any(|k| k == "to"));
        assert!(!kw.iter().any(|k| k == "use"));
    }

    #[test]
    fn extract_keywords_returns_empty_for_only_stop_words() {
        let kw = ContextAssigner::extract_keywords("the a an");
        assert!(kw.is_empty());
    }

    #[test]
    fn classify_file_role_identifies_backend_files() {
        assert_eq!(
            ContextAssigner::classify_file_role("/src/api/users.rs"),
            AgentRole::Backend
        );
        assert_eq!(
            ContextAssigner::classify_file_role("/server/routes.py"),
            AgentRole::Backend
        );
    }

    #[tokio::test]
    async fn assign_from_declarations_uses_provided_seeds() {
        let graph = make_test_graph();
        let planner = make_test_planner(Arc::clone(&graph));
        let config = make_test_config();
        let assigner = ContextAssigner::new(graph, planner, config);

        let declarations = vec![AgentDeclaration {
            id: "agent-1".to_string(),
            role: AgentRole::Backend,
            provider_id: "openai".to_string(),
            model: Some("gpt-4".to_string()),
            seeds: vec!["auth".to_string(), "jwt".to_string()],
            api_key: None,
            base_url: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            headers: None,
            method: None,
            body_template: None,
            content_type: None,
            timeout_secs: None,
            stream: false,
            verify_command: None,
            healer_max_attempts: None,
            healer_timeout_secs: None,
            ssm_recurrent: false,
            share_skills: true,
            share_memory: true,
            share_engrams: true,
            consolidate_on_finish: false,
        }];

        let specs = assigner
            .assign_from_declarations("Refactor auth", declarations)
            .await
            .unwrap();

        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].id, "agent-1");
        assert_eq!(specs[0].subgraph_seeds, vec!["auth", "jwt"]);
        assert_eq!(specs[0].provider_id, Some("openai".to_string()));
        assert_eq!(specs[0].model, Some("gpt-4".to_string()));
    }

    #[tokio::test]
    async fn assign_from_declarations_extracts_keywords_when_seeds_empty() {
        let graph = make_test_graph();
        let planner = make_test_planner(Arc::clone(&graph));
        let config = make_test_config();
        let assigner = ContextAssigner::new(graph, planner, config);

        let declarations = vec![AgentDeclaration {
            id: "agent-1".to_string(),
            role: AgentRole::Backend,
            provider_id: "openai".to_string(),
            model: None,
            seeds: vec![],
            api_key: None,
            base_url: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            headers: None,
            method: None,
            body_template: None,
            content_type: None,
            timeout_secs: None,
            stream: false,
            verify_command: None,
            healer_max_attempts: None,
            healer_timeout_secs: None,
            ssm_recurrent: false,
            share_skills: true,
            share_memory: true,
            share_engrams: true,
            consolidate_on_finish: false,
        }];

        let specs = assigner
            .assign_from_declarations("Refactor authentication module", declarations)
            .await
            .unwrap();

        assert_eq!(specs.len(), 1);
        assert!(!specs[0].subgraph_seeds.is_empty());
        assert!(specs[0].subgraph_seeds.iter().any(|s| s == "authentication"));
    }

    #[test]
    fn agent_declaration_converts_to_swarm_agent_spec() {
        let decl = AgentDeclaration {
            id: "agent-1".to_string(),
            role: AgentRole::Backend,
            provider_id: "openai".to_string(),
            model: Some("gpt-4".to_string()),
            seeds: vec!["auth".to_string()],
            api_key: Some("key-123".to_string()),
            base_url: Some("https://api.openai.com".to_string()),
            temperature: Some(0.7),
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            headers: None,
            method: None,
            body_template: None,
            content_type: None,
            timeout_secs: None,
            stream: false,
            verify_command: None,
            healer_max_attempts: None,
            healer_timeout_secs: None,
            ssm_recurrent: true,
            share_skills: false,
            share_memory: true,
            share_engrams: false,
            consolidate_on_finish: true,
        };

        let spec: SwarmAgentSpec = decl.into();

        assert_eq!(spec.id, "agent-1");
        assert_eq!(spec.role, AgentRole::Backend);
        assert_eq!(spec.provider_id, Some("openai".to_string()));
        assert_eq!(spec.model, Some("gpt-4".to_string()));
        assert_eq!(spec.subgraph_seeds, vec!["auth"]);
        assert_eq!(spec.api_key, Some("key-123".to_string()));
        assert_eq!(spec.base_url, Some("https://api.openai.com".to_string()));
        assert_eq!(spec.temperature, Some(0.7));
        assert!(spec.ssm_recurrent);
        assert!(!spec.share_skills);
        assert!(spec.share_memory);
        assert!(!spec.share_engrams);
        assert!(spec.consolidate_on_finish);
    }

    #[test]
    fn test_agent_declaration_serde_roundtrip() {
        let decl = super::AgentDeclaration {
            id: "agent-test".into(),
            role: crate::types::AgentRole::Backend,
            provider_id: "openai".into(),
            model: Some("gpt-4".into()),
            seeds: vec!["seed1".into(), "seed2".into()],
            api_key: Some("sk-test".into()),
            base_url: Some("https://api.openai.com".into()),
            temperature: Some(0.7),
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            headers: None,
            method: None,
            body_template: None,
            content_type: None,
            timeout_secs: None,
            stream: false,
            verify_command: None,
            healer_max_attempts: None,
            healer_timeout_secs: None,
            ssm_recurrent: true,
            share_skills: true,
            share_memory: false,
            share_engrams: true,
            consolidate_on_finish: false,
        };

        let json = serde_json::to_string(&decl).unwrap();
        let deserialized: super::AgentDeclaration = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.id, "agent-test");
        assert_eq!(deserialized.provider_id, "openai");
        assert_eq!(deserialized.model, Some("gpt-4".into()));
        assert_eq!(deserialized.seeds.len(), 2);
        assert!(deserialized.ssm_recurrent);
        assert!(!deserialized.share_memory);
    }

    #[test]
    fn test_agent_declaration_to_swarm_agent_spec() {
        use crate::types::SwarmAgentSpec;

        let decl = super::AgentDeclaration {
            id: "agent-conv".into(),
            role: crate::types::AgentRole::Tests,
            provider_id: "google".into(),
            model: Some("gemini-pro".into()),
            seeds: vec!["test_seed".into()],
            api_key: Some("key123".into()),
            base_url: None,
            temperature: Some(0.5),
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            headers: None,
            method: None,
            body_template: None,
            content_type: None,
            timeout_secs: None,
            stream: false,
            verify_command: None,
            healer_max_attempts: None,
            healer_timeout_secs: None,
            ssm_recurrent: false,
            share_skills: true,
            share_memory: true,
            share_engrams: false,
            consolidate_on_finish: true,
        };

        let spec: SwarmAgentSpec = decl.into();

        assert_eq!(spec.id, "agent-conv");
        assert_eq!(spec.role, crate::types::AgentRole::Tests);
        assert_eq!(spec.provider_id, Some("google".into()));
        assert_eq!(spec.model, Some("gemini-pro".into()));
        assert_eq!(spec.subgraph_seeds, vec!["test_seed".to_string()]);
        assert_eq!(spec.api_key, Some("key123".into()));
        assert_eq!(spec.temperature, Some(0.5));
        assert!(!spec.ssm_recurrent);
        assert!(spec.share_skills);
        assert!(spec.share_memory);
        assert!(!spec.share_engrams);
        assert!(spec.consolidate_on_finish);
    }

    #[test]
    fn classify_file_role_identifies_frontend_files() {
        assert_eq!(
            ContextAssigner::classify_file_role("/src/ui/Button.tsx"),
            AgentRole::Frontend
        );
        assert_eq!(
            ContextAssigner::classify_file_role("/frontend/pages/Home.js"),
            AgentRole::Frontend
        );
    }

    #[test]
    fn classify_file_role_identifies_test_files() {
        assert_eq!(
            ContextAssigner::classify_file_role("/tests/test_auth.py"),
            AgentRole::Tests
        );
        assert_eq!(
            ContextAssigner::classify_file_role("/src/tests/bar.rs"),
            AgentRole::Tests
        );
        assert_eq!(
            ContextAssigner::classify_file_role("src/lib/auth.spec.ts"),
            AgentRole::Tests
        );
    }

    #[test]
    fn classify_file_role_identifies_docs_files() {
        assert_eq!(
            ContextAssigner::classify_file_role("docs/api.md"),
            AgentRole::Docs
        );
        assert_eq!(
            ContextAssigner::classify_file_role("README.md"),
            AgentRole::Docs
        );
    }

    #[test]
    fn classify_file_role_identifies_config_files() {
        assert_eq!(
            ContextAssigner::classify_file_role("Cargo.toml"),
            AgentRole::Config
        );
        assert_eq!(
            ContextAssigner::classify_file_role(".github/workflows/ci.yml"),
            AgentRole::Config
        );
    }

    #[test]
    fn classify_file_role_defaults_to_backend_for_unknown_paths() {
        assert_eq!(
            ContextAssigner::classify_file_role("src/utils/math.rs"),
            AgentRole::Backend
        );
    }

    #[tokio::test]
    async fn assign_falls_back_to_generic_agent_when_no_keywords() {
        let graph = make_test_graph();
        let planner = make_test_planner(Arc::clone(&graph));
        let config = make_test_config();
        let assigner = ContextAssigner::new(graph, planner, config);

        let specs = assigner.assign("the a an").await.unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].id, "agent-generic-0");
        assert!(matches!(specs[0].role, AgentRole::Custom(_)));
    }

    #[tokio::test]
    async fn assign_respects_max_agents_limit() {
        let graph = make_test_graph();
        let planner = make_test_planner(Arc::clone(&graph));
        let mut config = make_test_config();
        config.max_agents = 2;
        let assigner = ContextAssigner::new(graph, planner, config);

        let specs = assigner
            .assign("Refactor authentication and tests and docs and config")
            .await
            .unwrap();
        assert!(specs.len() <= 2);
    }

    #[tokio::test]
    async fn build_structural_constraints_returns_empty_on_failure() {
        let graph = make_test_graph();
        let planner = make_test_planner(Arc::clone(&graph));
        let config = make_test_config();
        let assigner = ContextAssigner::new(graph, planner, config);

        let constraints = assigner
            .build_structural_constraints(&["nonexistent_symbol".to_string()])
            .await;

        assert!(constraints.is_empty());
    }

    #[test]
    fn test_classify_file_role_backend() {
        assert_eq!(super::ContextAssigner::classify_file_role("src/api/routes.rs"), super::AgentRole::Backend);
        assert_eq!(super::ContextAssigner::classify_file_role("src/server/main.rs"), super::AgentRole::Backend);
        assert_eq!(super::ContextAssigner::classify_file_role("src/controllers/user.rs"), super::AgentRole::Backend);
    }

    #[test]
    fn test_classify_file_role_frontend() {
        assert_eq!(super::ContextAssigner::classify_file_role("src/ui/components/Button.rs"), super::AgentRole::Frontend);
        assert_eq!(super::ContextAssigner::classify_file_role("src/web/pages/home.rs"), super::AgentRole::Frontend);
    }

    #[test]
    fn test_classify_file_role_tests() {
        assert_eq!(super::ContextAssigner::classify_file_role("tests/integration_test.rs"), super::AgentRole::Tests);
        assert_eq!(super::ContextAssigner::classify_file_role("src/foo_test.rs"), super::AgentRole::Tests);
        assert_eq!(super::ContextAssigner::classify_file_role("src/bar.spec.rs"), super::AgentRole::Tests);
    }

    #[test]
    fn test_classify_file_role_docs_and_config() {
        assert_eq!(super::ContextAssigner::classify_file_role("README.md"), super::AgentRole::Docs);
        assert_eq!(super::ContextAssigner::classify_file_role("docs/api.md"), super::AgentRole::Docs);
        assert_eq!(super::ContextAssigner::classify_file_role("Cargo.toml"), super::AgentRole::Config);
        assert_eq!(super::ContextAssigner::classify_file_role(".github/workflows/ci.yml"), super::AgentRole::Config);
    }

    #[test]
    fn test_classify_file_role_unknown_defaults_to_backend() {
        assert_eq!(super::ContextAssigner::classify_file_role("src/lib.rs"), super::AgentRole::Backend);
        assert_eq!(super::ContextAssigner::classify_file_role("src/utils/math.rs"), super::AgentRole::Backend);
    }

    #[test]
    fn test_extract_keywords_basic() {
        let keywords = super::ContextAssigner::extract_keywords("Add user authentication to the backend API");
        assert!(!keywords.is_empty());
        assert!(keywords.iter().all(|k| k.len() >= 3));
    }

    #[test]
    fn test_agent_declaration_defaults() {
        let json = r#"{
            "id": "minimal",
            "role": "frontend",
            "provider_id": "anthropic"
        }"#;

        let decl: super::AgentDeclaration = serde_json::from_str(json).unwrap();

        assert_eq!(decl.id, "minimal");
        assert_eq!(decl.model, None);
        assert!(decl.seeds.is_empty());
        assert_eq!(decl.api_key, None);
        assert_eq!(decl.temperature, None);
        assert!(!decl.ssm_recurrent);
        assert!(decl.share_skills); // default_true
        assert!(decl.share_memory); // default_true
        assert!(decl.share_engrams); // default_true
        assert!(!decl.consolidate_on_finish);
    }

    #[test]
    fn test_default_true_function() {
        assert!(super::default_true());
    }

    #[test]
    fn test_classify_file_role_e2e_tests() {
        assert_eq!(super::ContextAssigner::classify_file_role("tests/e2e/login.spec.rs"), crate::types::AgentRole::Tests);
        assert_eq!(super::ContextAssigner::classify_file_role("src/__tests__/utils.test.rs"), crate::types::AgentRole::Tests);
    }

    #[test]
    fn test_classify_file_role_nested_paths() {
        assert_eq!(super::ContextAssigner::classify_file_role("src/deeply/nested/api/routes.rs"), crate::types::AgentRole::Backend);
        assert_eq!(super::ContextAssigner::classify_file_role("packages/frontend/src/ui/Button.tsx"), crate::types::AgentRole::Frontend);
    }

    #[test]
    fn test_classify_file_role_case_insensitive() {
        assert_eq!(
            super::ContextAssigner::classify_file_role("SRC/API/ROUTES.RS"),
            crate::types::AgentRole::Backend
        );
        assert_eq!(
            super::ContextAssigner::classify_file_role("src/TESTS/integration.rs"),
            crate::types::AgentRole::Tests
        );
        assert_eq!(
            super::ContextAssigner::classify_file_role("PROJECT/DOCS/api.md"),
            crate::types::AgentRole::Docs
        );
    }

    #[test]
    fn test_extract_keywords_empty_input() {
        let keywords = super::ContextAssigner::extract_keywords("");
        assert!(keywords.is_empty());
    }

    #[test]
    fn test_extract_keywords_only_stop_words() {
        let keywords = super::ContextAssigner::extract_keywords("the a an is are was were");
        // Stop words should be filtered out, leaving empty or very few keywords
        assert!(keywords.len() <= 2);
    }

    #[test]
    fn test_extract_keywords_special_characters() {
        let keywords = super::ContextAssigner::extract_keywords("Add user-authentication (JWT) to API!");
        assert!(!keywords.is_empty());
        // Should extract meaningful words despite punctuation
        assert!(keywords.iter().any(|k| k.contains("authentication") || k.contains("user")));
    }
}
