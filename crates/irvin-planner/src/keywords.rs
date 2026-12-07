//! Keyword extraction utilities shared across the planner and swarm subsystems.
//!
//! This module provides a single source of truth for stop word filtering so that
//! every component that needs to derive search seeds from a natural language
//! goal produces consistent results. The stop word list covers English function
//! words, common task-description verbs, and the most frequent Spanish articles
//! and prepositions encountered in multilingual workspaces.

use std::collections::HashSet;
use std::sync::OnceLock;

/// Stop words filtered out during keyword extraction.
///
/// The list is intentionally broad: it covers English articles, prepositions,
/// conjunctions and pronouns, the action verbs that dominate task descriptions,
/// and the Spanish equivalents that appear in bilingual repositories. Any
/// token that matches one of these entries (case-insensitive) is discarded by
/// `extract_keywords`.
pub const STOP_WORDS: &[&str] = &[
    // English articles, prepositions, conjunctions, pronouns
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "with",
    "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "shall",
    "can", "need", "want", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "just",
    "because", "as", "until", "while", "about", "between",
    "through", "during", "before", "after", "above", "below",
    "from", "up", "down", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "i", "me", "my", "myself", "we",
    "our", "ours", "you", "your", "yours", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their",
    "use", "uses", "using", "used",
    // Action verbs
    "refactor", "change", "modify", "update", "make", "create",
    "implement", "add", "remove", "delete", "fix",
    // Spanish articles, prepositions, pronouns
    "todo", "toda", "todos", "todas", "las", "los", "una", "uno",
    "para", "por", "con", "sin", "sobre", "entre",
    "implementar", "crear", "cambiar", "modificar", "actualizar",
];

fn stop_word_set() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| {
        STOP_WORDS
            .iter()
            .map(|w| w.to_lowercase())
            .collect()
    })
}

/// Extract keywords from free-form text, filtering out stop words and short tokens.
///
/// The input is split on any character that is neither alphanumeric nor an
/// underscore nor a hyphen, so identifiers like `my-module` and `user_id`
/// survive as single tokens. Each token shorter than three characters is
/// discarded, and the remaining ones are checked against the stop word list
/// in a case-insensitive way. The original casing of the surviving tokens is
/// preserved in the output.
///
/// The `limit` parameter caps the number of keywords returned. When it is
/// zero the result is always empty. When it exceeds the number of eligible
/// tokens, every eligible token is returned.
pub fn extract_keywords(text: &str, limit: usize) -> Vec<String> {
    if limit == 0 {
        return Vec::new();
    }
    let stop_words = stop_word_set();
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 3)
        .filter(|t| !stop_words.contains(&t.to_lowercase()))
        .map(String::from)
        .take(limit)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_english_stop_words() {
        let result = extract_keywords(
            "the quick brown fox jumps over the lazy dog",
            usize::MAX,
        );
        assert!(!result.iter().any(|w| w == "the"));
        assert!(!result.iter().any(|w| w == "over"));
        assert!(result.iter().any(|w| w == "quick"));
        assert!(result.iter().any(|w| w == "brown"));
    }

    #[test]
    fn filters_spanish_stop_words() {
        let result = extract_keywords(
            "implementar la autenticación JWT para los usuarios",
            usize::MAX,
        );
        assert!(!result.iter().any(|w| w == "implementar"));
        assert!(!result.iter().any(|w| w == "la"));
        assert!(!result.iter().any(|w| w == "los"));
        assert!(!result.iter().any(|w| w == "para"));
        assert!(result.iter().any(|w| w == "autenticación"));
        assert!(result.iter().any(|w| w == "JWT"));
        assert!(result.iter().any(|w| w == "usuarios"));
    }

    #[test]
    fn stop_word_matching_is_case_insensitive() {
        let result = extract_keywords("The QUICK Brown FOX", usize::MAX);
        assert!(!result.iter().any(|w| w.eq_ignore_ascii_case("the")));
        assert!(result.iter().any(|w| w == "QUICK"));
        assert!(result.iter().any(|w| w == "Brown"));
        assert!(result.iter().any(|w| w == "FOX"));
    }

    #[test]
    fn preserves_original_casing_of_surviving_tokens() {
        let result = extract_keywords("parseJSON and RenderHTML", usize::MAX);
        assert!(result.contains(&"parseJSON".to_string()));
        assert!(result.contains(&"RenderHTML".to_string()));
        assert!(!result.iter().any(|w| w == "and"));
    }

    #[test]
    fn discards_tokens_shorter_than_three_characters() {
        let result = extract_keywords("a an ok is xy abc go to", usize::MAX);
        assert!(!result.iter().any(|w| w == "a"));
        assert!(!result.iter().any(|w| w == "an"));
        assert!(!result.iter().any(|w| w == "ok"));
        assert!(!result.iter().any(|w| w == "is"));
        assert!(!result.iter().any(|w| w == "xy"));
        assert!(!result.iter().any(|w| w == "go"));
        assert!(!result.iter().any(|w| w == "to"));
        assert!(result.contains(&"abc".to_string()));
    }

    #[test]
    fn preserves_hyphens_and_underscores_inside_tokens() {
        let result = extract_keywords(
            "my-module user_id dash-separated snake_case_value",
            usize::MAX,
        );
        assert!(result.contains(&"my-module".to_string()));
        assert!(result.contains(&"user_id".to_string()));
        assert!(result.contains(&"dash-separated".to_string()));
        assert!(result.contains(&"snake_case_value".to_string()));
    }

    #[test]
    fn splits_on_punctuation_and_whitespace() {
        let result = extract_keywords(
            "parse(JSON), render.HTML; widget::adapter [tester]",
            usize::MAX,
        );
        assert!(result.contains(&"parse".to_string()));
        assert!(result.contains(&"JSON".to_string()));
        assert!(result.contains(&"render".to_string()));
        assert!(result.contains(&"HTML".to_string()));
        assert!(result.contains(&"widget".to_string()));
        assert!(result.contains(&"adapter".to_string()));
        assert!(result.contains(&"tester".to_string()));
    }

    #[test]
    fn respects_limit_parameter() {
        let result = extract_keywords("alpha beta gamma delta epsilon", 2);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], "alpha");
        assert_eq!(result[1], "beta");
    }

    #[test]
    fn limit_zero_returns_empty_vector() {
        let result = extract_keywords("alpha beta gamma", 0);
        assert!(result.is_empty());
    }

    #[test]
    fn limit_larger_than_eligible_tokens_returns_all() {
        let result = extract_keywords("alpha beta", 100);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], "alpha");
        assert_eq!(result[1], "beta");
    }

    #[test]
    fn empty_input_produces_empty_output() {
        assert!(extract_keywords("", usize::MAX).is_empty());
        assert!(extract_keywords("   ", usize::MAX).is_empty());
        assert!(extract_keywords("...,,,;;;", usize::MAX).is_empty());
    }

    #[test]
    fn input_with_only_stop_words_produces_empty_output() {
        let result = extract_keywords("the a an is are was were to from", usize::MAX);
        assert!(result.is_empty());
    }

    #[test]
    fn preserves_insertion_order() {
        let result = extract_keywords(
            "zebra alpha mango beta cherry",
            usize::MAX,
        );
        assert_eq!(
            result,
            vec!["zebra", "alpha", "mango", "beta", "cherry"]
        );
    }

    #[test]
    fn stop_word_set_is_built_once() {
        let first = stop_word_set() as *const HashSet<String>;
        let second = stop_word_set() as *const HashSet<String>;
        assert_eq!(first, second, "stop word set must be a singleton");
    }

    #[test]
    fn stop_word_set_contains_every_entry() {
        let set = stop_word_set();
        assert_eq!(set.len(), STOP_WORDS.len());
        for word in STOP_WORDS {
            assert!(
                set.contains(&word.to_lowercase()),
                "missing stop word: {}",
                word
            );
        }
    }

    #[test]
    fn real_world_plan_goal_produces_useful_seeds() {
        let result = extract_keywords(
            "Refactor the authentication module to use JWT tokens and add refresh token support",
            usize::MAX,
        );
        assert!(result.contains(&"authentication".to_string()));
        assert!(result.contains(&"module".to_string()));
        assert!(result.contains(&"use".to_string()) || result.contains(&"JWT".to_string()));
        assert!(result.contains(&"JWT".to_string()));
        assert!(result.contains(&"tokens".to_string()));
        assert!(result.contains(&"refresh".to_string()));
        assert!(result.contains(&"token".to_string()));
        assert!(result.contains(&"support".to_string()) || result.contains(&"supports".to_string()));
        assert!(!result.iter().any(|w| w == "the"));
        assert!(!result.iter().any(|w| w == "and"));
        assert!(!result.iter().any(|w| w == "to"));
    }

    #[test]
    fn stop_words_constant_is_not_empty() {
        assert!(
            STOP_WORDS.len() > 50,
            "STOP_WORDS should contain a comprehensive list, got {} entries",
            STOP_WORDS.len()
        );
    }
}
