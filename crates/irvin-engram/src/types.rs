//! Core biological memory types for the EngramDB subsystem.
//!
//! This module defines the fundamental data structures that model human-like
//! memory traces, including their emotional valence, biological decay
//! parameters, and consolidation lifecycle. The types here serve as the
//! persistent schema for episodic, semantic, and procedural memories,
//! enabling the engine to simulate natural forgetting and reinforcement
//! curves.
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// A biological memory trace representing the fundamental unit of storage
/// in EngramDB. Engrams model memory traces with biological properties
/// inspired by human neuroscience, carrying semantic embeddings, emotional
/// valence, and lifecycle metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Engram {
    /// Unique identifier for this memory trace.
    pub id: Uuid,
    /// The actual semantic content of the memory.
    pub content: String,
    /// Vector embedding used for semantic search and similarity clustering.
    pub embedding: Vec<f32>,
    /// Temporal and contextual metadata associated with the trace.
    pub metadata: EngramMetadata,
    /// Emotional dimensions influencing consolidation and decay.
    pub emotional: EmotionalProperties,
    /// Lifecycle parameters governing memory persistence.
    pub biological: BiologicalProperties,
    /// Tracks the abstraction and consolidation state of the trace.
    pub consolidation: ConsolidationState,
}

/// Temporal and contextual metadata associated with a memory trace, tracking
/// creation and access times, involved agents, and optional project or file
/// associations for multi-tenant isolation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngramMetadata {
    /// Exact timestamp when the memory was initially formed.
    pub created_at: DateTime<Utc>,
    /// Timestamp of the most recent recall or access event.
    pub last_accessed: DateTime<Utc>,
    /// Cumulative number of times this memory has been retrieved.
    pub access_count: u32,
    /// Identifiers of the agents present when the memory was encoded.
    pub agents_involved: Vec<String>,
    /// Freeform tags used for contextual filtering during recall.
    pub context_tags: Vec<String>,
    /// Optional project identifier for multi-tenant workspace isolation.
    pub project_id: Option<String>,
    /// Source file paths associated with the memory, if applicable.
    pub file_paths: Vec<String>,
    /// Code symbols or entities mentioned in the memory context.
    pub symbols: Vec<String>,
}

impl Default for EngramMetadata {
    fn default() -> Self {
        let now = Utc::now();
        Self {
            created_at: now,
            last_accessed: now,
            access_count: 0,
            agents_involved: Vec::new(),
            context_tags: Vec::new(),
            project_id: None,
            file_paths: Vec::new(),
            symbols: Vec::new(),
        }
    }
}

/// Emotional dimensions of a memory trace. Valence ranges from negative one
/// for traumatic events to positive one for euphoric ones, influencing
/// consolidation speed and decay rate. Arousal measures impact from zero
/// to one, prioritizing high-arousal memories during consolidation cycles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionalProperties {
    /// Emotional valence from negative one to positive one.
    pub valence: f32,
    /// Emotional arousal or impact level from zero to one.
    pub arousal: f32,
}

/// Lifecycle parameters governing memory persistence. Importance ranges
/// from zero to one and is dynamically updated by feedback to slow decay.
/// The decay rate also ranges from zero for permanent memories to one for
/// rapid forgetting. The memory type classifies the trace as episodic,
/// semantic, or procedural.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiologicalProperties {
    /// Dynamic importance score from zero to one.
    pub importance: f32,
    /// Decay velocity from zero for permanent to one for rapid forgetting.
    pub decay_rate: f32,
    /// Cognitive classification of the memory trace.
    pub memory_type: MemoryType,
}

/// Cognitive classification of a memory trace. Episodic memories capture
/// specific events with temporal context and decay faster unless consolidated.
/// Semantic memories store abstract knowledge extracted from multiple episodic
/// traces and decay very slowly. Procedural memories encode learned skills
/// and action sequences, remaining extremely persistent over time.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MemoryType {
    /// Specific events with temporal context.
    Episodic,
    /// Abstract knowledge extracted from multiple events.
    Semantic,
    /// Learned skills and action sequences.
    Procedural,
}

impl std::fmt::Display for MemoryType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryType::Episodic => write!(f, "episodic"),
            MemoryType::Semantic => write!(f, "semantic"),
            MemoryType::Procedural => write!(f, "procedural"),
        }
    }
}

impl MemoryType {
    /// Parses a string into a MemoryType, defaulting to Episodic for unknown values.
    pub fn from_string(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "episodic" => MemoryType::Episodic,
            "semantic" => MemoryType::Semantic,
            "procedural" => MemoryType::Procedural,
            _ => MemoryType::Episodic,
        }
    }
}

/// Tracks the consolidation lifecycle of a memory, indicating whether it has
/// been abstracted into a semantic trace, when that occurred, which source
/// engrams contributed to it, and the current confidence score that increases
/// with successful recalls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationState {
    /// Indicates whether the trace has been processed by the consolidation engine.
    pub consolidated: bool,
    /// Timestamp of the last consolidation cycle that processed this trace.
    pub last_consolidated: Option<DateTime<Utc>>,
    /// Identifiers of the source episodic engrams that formed this semantic trace.
    pub source_engrams: Vec<Uuid>,
    /// Confidence score from zero to one, reinforced by successful recalls.
    pub confidence: f32,
}

impl Default for ConsolidationState {
    fn default() -> Self {
        Self {
            consolidated: false,
            last_consolidated: None,
            source_engrams: Vec::new(),
            confidence: 0.5,
        }
    }
}

/// External signals used to reinforce or weaken memory traces. Positive
/// feedback strengthens the engram, negative feedback weakens it, ignored
/// feedback accelerates decay, and explicit commands mark the memory as
/// permanent or flag it for deletion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FeedbackSignal {
    /// The user approved the response that utilized this memory.
    Positive,
    /// The user corrected the response that utilized this memory.
    Negative,
    /// The memory was retrieved but ultimately ignored by the system.
    Ignored,
    /// The user explicitly commanded the system to retain this memory.
    ExplicitRemember,
    /// The user explicitly commanded the system to discard this memory.
    ExplicitForget,
}

impl Engram {
    /// Creates a new episodic memory trace with default biological parameters.
    pub fn new_episodic(content: String, embedding: Vec<f32>) -> Self {
        Self {
            id: Uuid::new_v4(),
            content,
            embedding,
            metadata: EngramMetadata::default(),
            emotional: EmotionalProperties {
                valence: 0.0,
                arousal: 0.5,
            },
            biological: BiologicalProperties {
                importance: 0.5,
                decay_rate: 0.5,
                memory_type: MemoryType::Episodic,
            },
            consolidation: ConsolidationState::default(),
        }
    }

    /// Creates a new semantic memory trace derived from a cluster of episodic sources.
    pub fn new_semantic(content: String, embedding: Vec<f32>, source_engrams: Vec<Uuid>) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            content,
            embedding,
            metadata: EngramMetadata::default(),
            emotional: EmotionalProperties {
                valence: 0.0,
                arousal: 0.3,
            },
            biological: BiologicalProperties {
                importance: 0.7,
                decay_rate: 0.2,
                memory_type: MemoryType::Semantic,
            },
            consolidation: ConsolidationState {
                consolidated: true,
                last_consolidated: Some(now),
                source_engrams,
                confidence: 0.7,
            },
        }
    }

    /// Creates a new procedural memory trace representing a learned skill.
    pub fn new_procedural(content: String, embedding: Vec<f32>) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            content,
            embedding,
            metadata: EngramMetadata::default(),
            emotional: EmotionalProperties {
                valence: 0.3,
                arousal: 0.4,
            },
            biological: BiologicalProperties {
                importance: 0.8,
                decay_rate: 0.1,
                memory_type: MemoryType::Procedural,
            },
            consolidation: ConsolidationState {
                consolidated: true,
                last_consolidated: Some(now),
                source_engrams: Vec::new(),
                confidence: 0.8,
            },
        }
    }

    /// Updates the access metadata to reflect a recent recall event.
    pub fn mark_accessed(&mut self) {
        self.metadata.last_accessed = Utc::now();
        self.metadata.access_count += 1;
    }

    /// Calculates the current overall strength of the memory by combining
    /// its biological importance, recency factor, and emotional valence.
    pub fn strength(&self) -> f32 {
        let recency_factor = self.recency_factor();
        let emotional_boost = 1.0 + (self.emotional.valence.abs() * 0.2);
        self.biological.importance * recency_factor * emotional_boost
    }

    /// Computes the exponential recency decay factor based on hours since last access.
    fn recency_factor(&self) -> f32 {
        let hours_since_access = (Utc::now() - self.metadata.last_accessed)
            .num_hours()
            .max(0) as f32;
        (-hours_since_access / 24.0).exp()
    }

    /// Evaluates whether the memory has fallen below the importance threshold
    /// and exceeded the maximum allowed days since its last access.
    pub fn should_prune(&self, threshold: f32, max_days: i64) -> bool {
        let days_since_access =
            (Utc::now().timestamp() - self.metadata.last_accessed.timestamp()) / 86400;
        self.biological.importance < threshold && days_since_access > max_days
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_episodic() {
        let engram = Engram::new_episodic("Test memory".to_string(), vec![0.1, 0.2, 0.3]);
        assert_eq!(engram.biological.memory_type, MemoryType::Episodic);
        assert!(!engram.consolidation.consolidated);
        assert_eq!(engram.metadata.access_count, 0);
        assert_eq!(engram.biological.importance, 0.5);
    }

    #[test]
    fn test_create_semantic() {
        let source = vec![Uuid::new_v4(), Uuid::new_v4()];
        let engram = Engram::new_semantic(
            "Abstract knowledge".to_string(),
            vec![0.1, 0.2, 0.3],
            source.clone(),
        );
        assert_eq!(engram.biological.memory_type, MemoryType::Semantic);
        assert!(engram.consolidation.consolidated);
        assert_eq!(engram.consolidation.source_engrams.len(), 2);
        assert!(engram.biological.importance > 0.6);
    }

    #[test]
    fn test_create_procedural() {
        let engram = Engram::new_procedural("Deploy sequence".to_string(), vec![0.1, 0.2, 0.3]);
        assert_eq!(engram.biological.memory_type, MemoryType::Procedural);
        assert!(engram.consolidation.consolidated);
        assert!(engram.biological.importance > 0.7);
        assert!(engram.biological.decay_rate < 0.2);
    }

    #[test]
    fn test_mark_accessed() {
        let mut engram = Engram::new_episodic("Test".to_string(), vec![0.1]);
        assert_eq!(engram.metadata.access_count, 0);
        engram.mark_accessed();
        assert_eq!(engram.metadata.access_count, 1);
    }

    #[test]
    fn test_strength_calculation() {
        let engram = Engram::new_episodic("Test".to_string(), vec![0.1]);
        let strength = engram.strength();
        assert!(strength > 0.4 && strength < 0.6);
    }

    #[test]
    fn test_should_prune() {
        let mut engram = Engram::new_episodic("Test".to_string(), vec![0.1]);
        assert!(!engram.should_prune(0.1, 30));
        engram.biological.importance = 0.05;
        engram.metadata.last_accessed = Utc::now() - chrono::Duration::days(60);
        assert!(engram.should_prune(0.1, 30));
    }

    #[test]
    fn test_memory_type_parsing() {
        assert_eq!(MemoryType::from_string("episodic"), MemoryType::Episodic);
        assert_eq!(MemoryType::from_string("SEMANTIC"), MemoryType::Semantic);
        assert_eq!(MemoryType::from_string("Procedural"), MemoryType::Procedural);
        assert_eq!(MemoryType::from_string("unknown_fallback"), MemoryType::Episodic);
    }

    #[test]
    fn test_memory_type_display() {
        assert_eq!(MemoryType::Episodic.to_string(), "episodic");
        assert_eq!(MemoryType::Semantic.to_string(), "semantic");
        assert_eq!(MemoryType::Procedural.to_string(), "procedural");
    }

    #[test]
    fn test_memory_type_from_string_handles_mixed_case() {
        assert_eq!(MemoryType::from_string("EpIsOdIc"), MemoryType::Episodic);
        assert_eq!(MemoryType::from_string("SEMANTIC"), MemoryType::Semantic);
        assert_eq!(MemoryType::from_string("Procedural"), MemoryType::Procedural);
    }

    #[test]
    fn test_memory_type_from_string_defaults_to_episodic_for_unknown() {
        assert_eq!(MemoryType::from_string("unknown_type"), MemoryType::Episodic);
        assert_eq!(MemoryType::from_string(""), MemoryType::Episodic);
    }

    #[test]
    fn test_engram_strength_clamps_emotional_boost() {
        let mut engram = Engram::new_episodic("test".into(), vec![0.1; 3]);
        engram.emotional.valence = 1.0;
        engram.biological.importance = 1.0;

        let strength = engram.strength();
        assert!(strength <= 1.2);

        engram.emotional.valence = -1.0;
        let strength_neg = engram.strength();
        assert!(strength_neg <= 1.2);
    }

    #[test]
    fn test_engram_should_prune_exactly_at_boundary() {
        let mut engram = Engram::new_episodic("test".into(), vec![0.1; 3]);
        assert!(!engram.should_prune(0.1, 30));
        engram.biological.importance = 0.05;
        engram.metadata.last_accessed = Utc::now() - chrono::Duration::days(100);
        assert!(engram.should_prune(0.1, 30));
    }

    #[test]
    fn test_feedback_signal_serialization_roundtrip() {
        let signals = vec![
            FeedbackSignal::Positive,
            FeedbackSignal::Negative,
            FeedbackSignal::Ignored,
            FeedbackSignal::ExplicitRemember,
            FeedbackSignal::ExplicitForget,
        ];

        for signal in signals {
            let json = serde_json::to_string(&signal).unwrap();
            let decoded: FeedbackSignal = serde_json::from_str(&json).unwrap();
            assert_eq!(signal, decoded);
        }
    }
}
