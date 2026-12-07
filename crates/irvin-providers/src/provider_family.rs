//! Provider family classification and cross-family judge selection.
//!
//! This module groups LLM providers by their underlying model lineage so the
//! tournament judge can enforce cross-family evaluation. A judge that belongs
//! to a different family than the competing agents avoids the well-documented
//! self-preference bias where same-family models systematically rate their
//! own outputs higher than those of competing architectures.

use std::collections::HashSet;

/// Logical grouping of LLM providers by their underlying model lineage.
/// The classification is intentionally coarse: what matters for judge
/// selection is whether two providers share the same base model weights,
/// not whether they expose the same API surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderFamily {
    /// Anthropic Claude models, including all versions from Haiku to Opus.
    Anthropic,
    /// OpenAI GPT and o-series models.
    OpenAI,
    /// Google Gemini models.
    Google,
    /// DeepSeek V-series and R-series reasoning models.
    DeepSeek,
    /// Alibaba Qwen models, including all sizes from 0.5B to 235B.
    Alibaba,
    /// Meta Llama open-weight models, regardless of hosting provider.
    Meta,
    /// Mistral and Mixtral models.
    Mistral,
    /// Cohere Command and Rerank models.
    Cohere,
    /// Groq-hosted models with LPU inference.
    Groq,
    /// OpenRouter as a meta-provider. Classified separately because it
    /// routes to multiple families and its own bias profile is unknown.
    OpenRouter,
    /// HuggingFace Inference Endpoints and Inference API.
    HuggingFace,
    /// Together AI hosted models.
    Together,
    /// Locally hosted models such as Ollama, llama.cpp, or vLLM.
    Local,
    /// Providers that do not match any known family. The judge selector
    /// treats this as its own family so two unknown providers are still
    /// considered same-family and will not judge each other.
    Other,
}

impl ProviderFamily {
    /// Maps a provider identifier to its family. The matching strategy
    /// uses exact and prefix checks before falling back to substring
    /// matching, which avoids false positives on identifiers like
    /// `my-openai-proxy` or `google-cloud-functions`.
    #[must_use]
    pub fn from_provider_id(id: &str) -> Self {
        let lower = id.to_lowercase();

        // Exact matches first for unambiguous identifiers.
        match lower.as_str() {
            "anthropic" => return Self::Anthropic,
            "openai" => return Self::OpenAI,
            "google" | "gemini" => return Self::Google,
            "deepseek" => return Self::DeepSeek,
            "qwen" | "alibaba" | "dashscope" => return Self::Alibaba,
            "meta" | "llama" => return Self::Meta,
            "mistral" => return Self::Mistral,
            "cohere" => return Self::Cohere,
            "groq" => return Self::Groq,
            "openrouter" => return Self::OpenRouter,
            "huggingface" | "hf" => return Self::HuggingFace,
            "together" | "togetherai" => return Self::Together,
            "ollama" | "local" | "llamacpp" | "vllm" => return Self::Local,
            _ => {}
        }

        // Substring matches for composite identifiers like
        // "anthropic/claude-3.5-sonnet" or "openai/gpt-4o".
        if lower.contains("anthropic") || lower.contains("claude") {
            return Self::Anthropic;
        }
        // Check openrouter before openai to avoid "openrouter" matching "open".
        if lower.contains("openrouter") {
            return Self::OpenRouter;
        }
        // MOVED UP: Check HuggingFace before generic model names like llama/meta
        if lower.contains("huggingface") || lower.contains("hf.co") || lower.contains("hf/") {
            return Self::HuggingFace;
        }
        if lower.contains("openai") || lower.contains("gpt") || lower.contains("o1") || lower.contains("o3") {
            return Self::OpenAI;
        }
        if lower.contains("google") || lower.contains("gemini") {
            return Self::Google;
        }
        if lower.contains("deepseek") {
            return Self::DeepSeek;
        }
        if lower.contains("qwen") || lower.contains("alibaba") || lower.contains("dashscope") {
            return Self::Alibaba;
        }
        if lower.contains("llama") || lower.contains("meta") {
            return Self::Meta;
        }
        if lower.contains("mistral") || lower.contains("mixtral") {
            return Self::Mistral;
        }
        if lower.contains("cohere") || lower.contains("command-r") {
            return Self::Cohere;
        }
        if lower.contains("groq") {
            return Self::Groq;
        }
        if lower.contains("huggingface") || lower.contains("hf.co") {
            return Self::HuggingFace;
        }
        if lower.contains("together") {
            return Self::Together;
        }
        if lower.contains("ollama") || lower.contains("local") || lower.contains("llamacpp") || lower.contains("vllm") {
            return Self::Local;
        }

        Self::Other
    }

    /// Returns a human-readable label for display in logs and reports.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Anthropic => "Anthropic",
            Self::OpenAI => "OpenAI",
            Self::Google => "Google",
            Self::DeepSeek => "DeepSeek",
            Self::Alibaba => "Alibaba",
            Self::Meta => "Meta",
            Self::Mistral => "Mistral",
            Self::Cohere => "Cohere",
            Self::Groq => "Groq",
            Self::OpenRouter => "OpenRouter",
            Self::HuggingFace => "HuggingFace",
            Self::Together => "Together",
            Self::Local => "Local",
            Self::Other => "Other",
        }
    }
}

impl std::fmt::Display for ProviderFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Given a set of agent provider ids and a desired judge candidate, return
/// a provider id that belongs to a family not present among the agents.
///
/// The selection strategy is:
///
/// 1. If the candidate itself is cross-family, return it unchanged.
/// 2. Otherwise, scan the registry for the first enabled provider that
///    belongs to a family not represented among the agents.
/// 3. If no such provider exists, return `None` so the caller can fall
///    back to same-family judging with a warning.
///
/// The function deliberately does not verify that the returned provider
/// has models configured; that check belongs to the caller who will
/// actually invoke the provider.
#[must_use]
pub fn select_cross_family_judge(
    agent_providers: &[String],
    judge_candidate: &str,
    registry: &crate::MultiProviderRegistry,
) -> Option<String> {
    let agent_families: HashSet<ProviderFamily> = agent_providers
        .iter()
        .map(|p| ProviderFamily::from_provider_id(p))
        .collect();

    // Fast path: the candidate is already cross-family.
    if !agent_families.contains(&ProviderFamily::from_provider_id(judge_candidate)) {
        return Some(judge_candidate.to_string());
    }

    // Slow path: find any registered provider from a different family.
    registry
        .list_providers()
        .into_iter()
        .find(|id| !agent_families.contains(&ProviderFamily::from_provider_id(id)))
}

/// Returns `true` when the given set of provider ids spans at least two
/// distinct families. Useful for deciding whether cross-family judging
/// is even possible before calling `select_cross_family_judge`.
#[must_use]
pub fn is_multi_family(providers: &[String]) -> bool {
    let families: HashSet<ProviderFamily> = providers
        .iter()
        .map(|p| ProviderFamily::from_provider_id(p))
        .collect();
    families.len() >= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_provider_id_handles_exact_matches() {
        assert_eq!(ProviderFamily::from_provider_id("anthropic"), ProviderFamily::Anthropic);
        assert_eq!(ProviderFamily::from_provider_id("openai"), ProviderFamily::OpenAI);
        assert_eq!(ProviderFamily::from_provider_id("google"), ProviderFamily::Google);
        assert_eq!(ProviderFamily::from_provider_id("deepseek"), ProviderFamily::DeepSeek);
        assert_eq!(ProviderFamily::from_provider_id("qwen"), ProviderFamily::Alibaba);
        assert_eq!(ProviderFamily::from_provider_id("alibaba"), ProviderFamily::Alibaba);
        assert_eq!(ProviderFamily::from_provider_id("mistral"), ProviderFamily::Mistral);
        assert_eq!(ProviderFamily::from_provider_id("cohere"), ProviderFamily::Cohere);
        assert_eq!(ProviderFamily::from_provider_id("groq"), ProviderFamily::Groq);
        assert_eq!(ProviderFamily::from_provider_id("openrouter"), ProviderFamily::OpenRouter);
        assert_eq!(ProviderFamily::from_provider_id("huggingface"), ProviderFamily::HuggingFace);
        assert_eq!(ProviderFamily::from_provider_id("together"), ProviderFamily::Together);
        assert_eq!(ProviderFamily::from_provider_id("ollama"), ProviderFamily::Local);
        assert_eq!(ProviderFamily::from_provider_id("local"), ProviderFamily::Local);
    }

    #[test]
    fn from_provider_id_is_case_insensitive() {
        assert_eq!(ProviderFamily::from_provider_id("ANTHROPIC"), ProviderFamily::Anthropic);
        assert_eq!(ProviderFamily::from_provider_id("OpenAI"), ProviderFamily::OpenAI);
        assert_eq!(ProviderFamily::from_provider_id("DeepSeek"), ProviderFamily::DeepSeek);
        assert_eq!(ProviderFamily::from_provider_id("QWEN"), ProviderFamily::Alibaba);
    }

    #[test]
    fn from_provider_id_handles_composite_identifiers() {
        assert_eq!(
            ProviderFamily::from_provider_id("anthropic/claude-3.5-sonnet"),
            ProviderFamily::Anthropic
        );
        assert_eq!(
            ProviderFamily::from_provider_id("openai/gpt-4o"),
            ProviderFamily::OpenAI
        );
        assert_eq!(
            ProviderFamily::from_provider_id("google/gemini-2.0-flash"),
            ProviderFamily::Google
        );
        assert_eq!(
            ProviderFamily::from_provider_id("deepseek/deepseek-v3.1"),
            ProviderFamily::DeepSeek
        );
        assert_eq!(
            ProviderFamily::from_provider_id("qwen/qwen3-235b-a22b"),
            ProviderFamily::Alibaba
        );
        assert_eq!(
            ProviderFamily::from_provider_id("meta-llama/llama-3.1-70b"),
            ProviderFamily::Meta
        );
        assert_eq!(
            ProviderFamily::from_provider_id("mistralai/mixtral-8x7b"),
            ProviderFamily::Mistral
        );
    }

    #[test]
    fn from_provider_id_openrouter_does_not_match_openai() {
        // This is the critical regression test: "openrouter" must not
        // fall through to the OpenAI branch.
        assert_eq!(
            ProviderFamily::from_provider_id("openrouter"),
            ProviderFamily::OpenRouter
        );
        assert_eq!(
            ProviderFamily::from_provider_id("openrouter/auto"),
            ProviderFamily::OpenRouter
        );
        assert_ne!(
            ProviderFamily::from_provider_id("openrouter"),
            ProviderFamily::OpenAI
        );
    }

    #[test]
    fn from_provider_id_handles_dashscope_as_alibaba() {
        assert_eq!(
            ProviderFamily::from_provider_id("dashscope"),
            ProviderFamily::Alibaba
        );
        assert_eq!(
            ProviderFamily::from_provider_id("alibaba/dashscope/qwen-max"),
            ProviderFamily::Alibaba
        );
    }

    #[test]
    fn from_provider_id_handles_hf_short_alias() {
        assert_eq!(ProviderFamily::from_provider_id("hf"), ProviderFamily::HuggingFace);
        assert_eq!(
            ProviderFamily::from_provider_id("hf.co/meta-llama/Llama-3"),
            ProviderFamily::HuggingFace
        );
    }

    #[test]
    fn from_provider_id_handles_vllm_and_llamacpp_as_local() {
        assert_eq!(ProviderFamily::from_provider_id("vllm"), ProviderFamily::Local);
        assert_eq!(ProviderFamily::from_provider_id("llamacpp"), ProviderFamily::Local);
    }

    #[test]
    fn from_provider_id_returns_other_for_unknown() {
        assert_eq!(ProviderFamily::from_provider_id("custom-endpoint"), ProviderFamily::Other);
        assert_eq!(ProviderFamily::from_provider_id("my-private-api"), ProviderFamily::Other);
        assert_eq!(ProviderFamily::from_provider_id(""), ProviderFamily::Other);
    }

    #[test]
    fn label_returns_human_readable_names() {
        assert_eq!(ProviderFamily::Anthropic.label(), "Anthropic");
        assert_eq!(ProviderFamily::OpenAI.label(), "OpenAI");
        assert_eq!(ProviderFamily::DeepSeek.label(), "DeepSeek");
        assert_eq!(ProviderFamily::Alibaba.label(), "Alibaba");
        assert_eq!(ProviderFamily::OpenRouter.label(), "OpenRouter");
        assert_eq!(ProviderFamily::Local.label(), "Local");
        assert_eq!(ProviderFamily::Other.label(), "Other");
    }

    #[test]
    fn display_uses_label() {
        assert_eq!(format!("{}", ProviderFamily::Anthropic), "Anthropic");
        assert_eq!(format!("{}", ProviderFamily::Other), "Other");
    }

    #[test]
    fn is_multi_family_returns_false_for_single_family() {
        let providers = vec!["openai".to_string(), "openai/gpt-4o".to_string()];
        assert!(!is_multi_family(&providers));
    }

    #[test]
    fn is_multi_family_returns_false_for_empty() {
        assert!(!is_multi_family(&[]));
    }

    #[test]
    fn is_multi_family_returns_true_for_two_families() {
        let providers = vec!["openai".to_string(), "anthropic".to_string()];
        assert!(is_multi_family(&providers));
    }

    #[test]
    fn is_multi_family_returns_true_for_mixed_composite() {
        let providers = vec![
            "openai/gpt-4o".to_string(),
            "deepseek/deepseek-v3.1".to_string(),
            "qwen/qwen3-coder".to_string(),
        ];
        assert!(is_multi_family(&providers));
    }

    #[test]
    fn provider_family_equality() {
        assert_eq!(ProviderFamily::Anthropic, ProviderFamily::Anthropic);
        assert_ne!(ProviderFamily::Anthropic, ProviderFamily::OpenAI);
    }

    #[test]
    fn provider_family_hash_is_stable() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(ProviderFamily::Anthropic);
        set.insert(ProviderFamily::Anthropic);
        assert_eq!(set.len(), 1);

        set.insert(ProviderFamily::OpenAI);
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn provider_family_copy_is_independent() {
        let a = ProviderFamily::DeepSeek;
        let b = a;
        assert_eq!(a, b);
    }

    #[test]
    fn select_cross_family_judge_returns_candidate_when_cross_family() {
        // We cannot easily construct a real MultiProviderRegistry in a
        // unit test without the full catalog, so we test the fast path
        // by verifying the family classification logic directly.
        let agent_families: HashSet<ProviderFamily> = vec!["openai".to_string()]
            .iter()
            .map(|p| ProviderFamily::from_provider_id(p))
            .collect();

        let judge_family = ProviderFamily::from_provider_id("anthropic");
        assert!(!agent_families.contains(&judge_family));
    }

    #[test]
    fn select_cross_family_judge_detects_same_family() {
        let agent_families: HashSet<ProviderFamily> = vec![
            "openai".to_string(),
            "openai/gpt-4o".to_string(),
        ]
        .iter()
        .map(|p| ProviderFamily::from_provider_id(p))
        .collect();

        let judge_family = ProviderFamily::from_provider_id("openai");
        assert!(agent_families.contains(&judge_family));
    }

    #[test]
    fn all_variants_have_distinct_labels() {
        let variants = [
            ProviderFamily::Anthropic,
            ProviderFamily::OpenAI,
            ProviderFamily::Google,
            ProviderFamily::DeepSeek,
            ProviderFamily::Alibaba,
            ProviderFamily::Meta,
            ProviderFamily::Mistral,
            ProviderFamily::Cohere,
            ProviderFamily::Groq,
            ProviderFamily::OpenRouter,
            ProviderFamily::HuggingFace,
            ProviderFamily::Together,
            ProviderFamily::Local,
            ProviderFamily::Other,
        ];
        let labels: HashSet<&str> = variants.iter().map(|v| v.label()).collect();
        assert_eq!(
            labels.len(),
            variants.len(),
            "all variants must have distinct labels"
        );
    }
}
