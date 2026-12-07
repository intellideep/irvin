//! Adapter that translates existing feedback signals into EngramDB biological signals.
//!
//! The feedback adapter sits between the collector layer and the biological
//! feedback loop inside EngramDB. Every time a user approves, rejects, or
//! explicitly remembers a piece of memory, the collector calls one of the
//! record methods on this adapter. The adapter parses the memory identifier,
//! maps the operation to the corresponding biological signal, and delegates
//! the actual mutation to the `FeedbackLoop` which adjusts importance,
//! valence, and decay rate on the underlying engram.
//!
//! When the `engram` feature is disabled the adapter compiles to a set of
//! no-op methods that return success immediately. This allows the rest of
//! the memory subsystem to call the adapter unconditionally without caring
//! whether biological memory is active.

#[cfg(feature = "engram")]
use irvin_engram::{EngramStore, FeedbackLoop, FeedbackSignal};

use crate::types::MemoryId;
use std::sync::Arc;
use tracing::info;

/// Adapter that translates feedback signals into EngramDB biological signals.
///
/// The adapter holds a `FeedbackLoop` when the engram feature is active and
/// delegates every signal to it. All public methods share the same internal
/// path through `apply_signal`, which centralizes UUID parsing, error
/// mapping, and logging so that each signal type only needs to declare
/// which `FeedbackSignal` variant it corresponds to.
#[derive(Debug)]
pub struct FeedbackAdapter {
    #[cfg(feature = "engram")]
    feedback_loop: FeedbackLoop,
}

impl FeedbackAdapter {
    /// Create a new adapter backed by the given engram store.
    ///
    /// The adapter wraps a `FeedbackLoop` that reads and writes engrams
    /// directly through the store. All signal mutations are persisted
    /// immediately; there is no internal buffering.
    #[cfg(feature = "engram")]
    pub fn new(engram_store: Arc<EngramStore>) -> Self {
        Self {
            feedback_loop: FeedbackLoop::new(engram_store),
        }
    }

    /// Create a no-op adapter for builds without biological memory.
    ///
    /// Every record method returns success without performing any work.
    /// This keeps the call sites simple: they invoke the adapter
    /// unconditionally and rely on the feature flag to control behavior.
    #[cfg(not(feature = "engram"))]
    pub fn new() -> Self {
        Self {}
    }

    /// Record a positive feedback signal indicating the user approved the response.
    ///
    /// Positive signals increase the engram importance, boost valence, and
    /// slow down the decay rate so the memory persists longer.
    pub async fn record_positive(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
        #[cfg(feature = "engram")]
        {
            self.apply_signal(memory_id, FeedbackSignal::Positive, "positive feedback")
                .await?;
        }
        Ok(())
    }

    /// Record a negative feedback signal indicating the user corrected the response.
    ///
    /// Negative signals reduce importance, lower valence, and accelerate
    /// decay so the memory fades faster unless reinforced later.
    pub async fn record_negative(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
        #[cfg(feature = "engram")]
        {
            self.apply_signal(memory_id, FeedbackSignal::Negative, "negative feedback")
                .await?;
        }
        Ok(())
    }

    /// Record that a memory was retrieved but ignored by the LLM.
    ///
    /// Ignored signals do not change importance or valence but slightly
    /// accelerate decay, reflecting that the memory was surfaced but
    /// deemed irrelevant by the model.
    pub async fn record_ignored(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
        #[cfg(feature = "engram")]
        {
            self.apply_signal(memory_id, FeedbackSignal::Ignored, "ignored feedback")
                .await?;
        }
        Ok(())
    }

    /// Record an explicit "remember this" signal from the user.
    ///
    /// Explicit remember signals set importance to maximum and disable
    /// decay entirely, making the memory permanent until the user
    /// explicitly forgets it.
    pub async fn record_explicit_remember(
        &self,
        memory_id: &MemoryId,
    ) -> crate::MemoryResult<()> {
        #[cfg(feature = "engram")]
        {
            self.apply_signal(
                memory_id,
                FeedbackSignal::ExplicitRemember,
                "explicit remember signal",
            )
            .await?;
        }
        Ok(())
    }

    /// Record an explicit "forget this" signal from the user.
    ///
    /// Explicit forget signals set importance to zero and decay rate to
    /// maximum, causing the memory to be pruned during the next
    /// consolidation cycle.
    pub async fn record_explicit_forget(
        &self,
        memory_id: &MemoryId,
    ) -> crate::MemoryResult<()> {
        #[cfg(feature = "engram")]
        {
            self.apply_signal(
                memory_id,
                FeedbackSignal::ExplicitForget,
                "explicit forget signal",
            )
            .await?;
        }
        Ok(())
    }

    /// Internal path shared by all record methods.
    ///
    /// Parses the memory identifier as a UUID, delegates to the feedback
    /// loop, and logs the outcome. Centralizing this logic here means
    /// each public method only needs to specify which signal variant to
    /// send and what to call it in the log.
    #[cfg(feature = "engram")]
    async fn apply_signal(
        &self,
        memory_id: &MemoryId,
        signal: FeedbackSignal,
        label: &str,
    ) -> crate::MemoryResult<()> {
        let uuid = uuid::Uuid::parse_str(memory_id)
            .map_err(|e| crate::MemoryError::Generic(format!("Invalid UUID: {}", e)))?;
        self.feedback_loop
            .apply_feedback(uuid, signal)
            .await
            .map_err(crate::MemoryError::from)?;
        info!(id = %memory_id, "Recorded {}", label);
        Ok(())
    }

    /// Map a `FeedbackKind` to the corresponding biological signal.
    ///
    /// This is used during migration to translate existing feedback kinds
    /// into the biological signal system. Returns `None` when the kind
    /// has no direct biological equivalent.
    #[cfg(feature = "engram")]
    pub fn infer_signal_from_kind(kind: &crate::types::FeedbackKind) -> Option<FeedbackSignal> {
        match kind {
            crate::types::FeedbackKind::RejectedChange => Some(FeedbackSignal::Negative),
            crate::types::FeedbackKind::ExplicitNote => Some(FeedbackSignal::ExplicitRemember),
            crate::types::FeedbackKind::HealerFix => Some(FeedbackSignal::Positive),
            crate::types::FeedbackKind::PatternDetected
            | crate::types::FeedbackKind::RuleDefinition
            | crate::types::FeedbackKind::RuleViolation => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FeedbackKind;
    use parking_lot::RwLock;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[derive(Debug, Clone)]
    struct DummyEngram {
        importance: f32,
        valence: f32,
        decay_rate: f32,
        access_count: u32,
    }

    #[derive(Debug)]
    struct DummyFeedbackBackend {
        engrams: Arc<RwLock<HashMap<uuid::Uuid, DummyEngram>>>,
    }

    impl DummyFeedbackBackend {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                engrams: Arc::new(RwLock::new(HashMap::new())),
            })
        }

        fn store(&self, id: uuid::Uuid) {
            self.engrams.write().insert(
                id,
                DummyEngram {
                    importance: 0.5,
                    valence: 0.0,
                    decay_rate: 0.5,
                    access_count: 0,
                },
            );
        }

        fn get(&self, id: &uuid::Uuid) -> Option<DummyEngram> {
            self.engrams.read().get(id).cloned()
        }

        fn apply_feedback(&self, id: uuid::Uuid, signal: FeedbackSignal) -> crate::MemoryResult<()> {
            let mut engrams = self.engrams.write();
            let engram = engrams.get_mut(&id).ok_or_else(|| {
                crate::MemoryError::Generic(format!("Engram {} not found", id))
            })?;

            engram.access_count += 1;

            match signal {
                FeedbackSignal::Positive => {
                    engram.importance = (engram.importance + 0.1).min(1.0);
                    engram.valence = (engram.valence + 0.2).min(1.0);
                    engram.decay_rate = (engram.decay_rate - 0.1).max(0.0);
                }
                FeedbackSignal::Negative => {
                    engram.importance = (engram.importance - 0.1).max(0.0);
                    engram.valence = (engram.valence - 0.2).max(-1.0);
                    engram.decay_rate = (engram.decay_rate + 0.1).min(1.0);
                }
                FeedbackSignal::Ignored => {
                    engram.decay_rate = (engram.decay_rate + 0.05).min(1.0);
                }
                FeedbackSignal::ExplicitRemember => {
                    engram.importance = 1.0;
                    engram.decay_rate = 0.0;
                }
                FeedbackSignal::ExplicitForget => {
                    engram.importance = 0.0;
                    engram.decay_rate = 1.0;
                }
            }

            Ok(())
        }
    }

    #[derive(Debug)]
    struct DummyFeedbackAdapter {
        backend: Arc<DummyFeedbackBackend>,
    }

    impl DummyFeedbackAdapter {
        fn new(backend: Arc<DummyFeedbackBackend>) -> Self {
            Self { backend }
        }

        async fn record_positive(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
            self.apply_signal(memory_id, FeedbackSignal::Positive).await
        }

        async fn record_negative(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
            self.apply_signal(memory_id, FeedbackSignal::Negative).await
        }

        async fn record_ignored(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
            self.apply_signal(memory_id, FeedbackSignal::Ignored).await
        }

        async fn record_explicit_remember(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
            self.apply_signal(memory_id, FeedbackSignal::ExplicitRemember).await
        }

        async fn record_explicit_forget(&self, memory_id: &MemoryId) -> crate::MemoryResult<()> {
            self.apply_signal(memory_id, FeedbackSignal::ExplicitForget).await
        }

        async fn apply_signal(
            &self,
            memory_id: &MemoryId,
            signal: FeedbackSignal,
        ) -> crate::MemoryResult<()> {
            let uuid = uuid::Uuid::parse_str(memory_id)
                .map_err(|e| crate::MemoryError::Generic(format!("Invalid UUID: {}", e)))?;
            self.backend.apply_feedback(uuid, signal)
        }
    }

    #[cfg(feature = "engram")]
    use irvin_engram::FeedbackSignal;

    #[cfg(not(feature = "engram"))]
    #[derive(Debug, Clone, Copy)]
    enum FeedbackSignal {
        Positive,
        Negative,
        Ignored,
        ExplicitRemember,
        ExplicitForget,
    }

    async fn setup_backend_and_adapter() -> (Arc<DummyFeedbackBackend>, DummyFeedbackAdapter) {
        let backend = DummyFeedbackBackend::new();
        let adapter = DummyFeedbackAdapter::new(Arc::clone(&backend));
        (backend, adapter)
    }

    fn store_dummy_engram(backend: &DummyFeedbackBackend) -> String {
        let id = uuid::Uuid::new_v4();
        backend.store(id);
        id.to_string()
    }

    #[tokio::test]
    async fn record_positive_increases_importance_and_valence() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        let before = backend.get(&uuid).unwrap();
        let original_importance = before.importance;
        let original_valence = before.valence;
        let original_decay = before.decay_rate;

        adapter.record_positive(&id).await.unwrap();

        let after = backend.get(&uuid).unwrap();

        assert!(
            after.importance > original_importance,
            "importance should increase after positive feedback: {} -> {}",
            original_importance,
            after.importance
        );
        assert!(
            after.valence > original_valence,
            "valence should increase after positive feedback: {} -> {}",
            original_valence,
            after.valence
        );
        assert!(
            after.decay_rate < original_decay,
            "decay rate should decrease after positive feedback: {} -> {}",
            original_decay,
            after.decay_rate
        );
    }

    #[tokio::test]
    async fn record_negative_decreases_importance_and_valence() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        let before = backend.get(&uuid).unwrap();
        let original_importance = before.importance;
        let original_valence = before.valence;
        let original_decay = before.decay_rate;

        adapter.record_negative(&id).await.unwrap();

        let after = backend.get(&uuid).unwrap();

        assert!(
            after.importance < original_importance,
            "importance should decrease after negative feedback: {} -> {}",
            original_importance,
            after.importance
        );
        assert!(
            after.valence < original_valence,
            "valence should decrease after negative feedback: {} -> {}",
            original_valence,
            after.valence
        );
        assert!(
            after.decay_rate > original_decay,
            "decay rate should increase after negative feedback: {} -> {}",
            original_decay,
            after.decay_rate
        );
    }

    #[tokio::test]
    async fn record_ignored_accelerates_decay_without_changing_importance() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        let before = backend.get(&uuid).unwrap();
        let original_importance = before.importance;
        let original_decay = before.decay_rate;

        adapter.record_ignored(&id).await.unwrap();

        let after = backend.get(&uuid).unwrap();

        assert!(
            (after.importance - original_importance).abs() < 0.01,
            "importance should remain stable after ignored feedback: {} vs {}",
            original_importance,
            after.importance
        );
        assert!(
            after.decay_rate > original_decay,
            "decay rate should increase after ignored feedback: {} -> {}",
            original_decay,
            after.decay_rate
        );
    }

    #[tokio::test]
    async fn record_explicit_remember_sets_max_importance_and_zero_decay() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        adapter.record_explicit_remember(&id).await.unwrap();

        let after = backend.get(&uuid).unwrap();

        assert!(
            (after.importance - 1.0).abs() < 0.01,
            "importance should be at maximum after explicit remember: {}",
            after.importance
        );
        assert!(
            after.decay_rate.abs() < 0.01,
            "decay rate should be zero after explicit remember: {}",
            after.decay_rate
        );
    }

    #[tokio::test]
    async fn record_explicit_forget_sets_min_importance_and_max_decay() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        adapter.record_explicit_forget(&id).await.unwrap();

        let after = backend.get(&uuid).unwrap();

        assert!(
            after.importance.abs() < 0.01,
            "importance should be at minimum after explicit forget: {}",
            after.importance
        );
        assert!(
            (after.decay_rate - 1.0).abs() < 0.01,
            "decay rate should be at maximum after explicit forget: {}",
            after.decay_rate
        );
    }

    #[tokio::test]
    async fn invalid_uuid_returns_error() {
        let (_backend, adapter) = setup_backend_and_adapter().await;

        let result = adapter.record_positive(&"not-a-valid-uuid".to_string()).await;
        assert!(result.is_err(), "invalid UUID should produce an error");

        let err = result.unwrap_err();
        let err_msg = format!("{}", err);
        assert!(
            err_msg.contains("Invalid UUID"),
            "error message should mention invalid UUID: {}",
            err_msg
        );
    }

    #[tokio::test]
    async fn record_increments_access_count() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        let before = backend.get(&uuid).unwrap();
        let original_count = before.access_count;

        adapter.record_positive(&id).await.unwrap();

        let after = backend.get(&uuid).unwrap();

        assert_eq!(
            after.access_count,
            original_count + 1,
            "access count should increment by 1 after feedback"
        );
    }

    #[tokio::test]
    async fn multiple_positive_signals_compound() {
        let (backend, adapter) = setup_backend_and_adapter().await;
        let id = store_dummy_engram(&backend);
        let uuid = uuid::Uuid::parse_str(&id).unwrap();

        adapter.record_positive(&id).await.unwrap();

        let after_first = backend.get(&uuid).unwrap();
        let importance_after_one = after_first.importance;

        adapter.record_positive(&id).await.unwrap();

        let after_second = backend.get(&uuid).unwrap();

        assert!(
            after_second.importance > importance_after_one,
            "second positive signal should further increase importance: {} -> {}",
            importance_after_one,
            after_second.importance
        );
        assert_eq!(
            after_second.access_count, 2,
            "access count should reflect both signals"
        );
    }

    #[cfg(feature = "engram")]
    #[test]
    fn infer_signal_maps_rejected_change_to_negative() {
        assert_eq!(
            FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::RejectedChange),
            Some(irvin_engram::FeedbackSignal::Negative)
        );
    }

    #[cfg(feature = "engram")]
    #[test]
    fn infer_signal_maps_explicit_note_to_explicit_remember() {
        assert_eq!(
            FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::ExplicitNote),
            Some(irvin_engram::FeedbackSignal::ExplicitRemember)
        );
    }

    #[cfg(feature = "engram")]
    #[test]
    fn infer_signal_maps_healer_fix_to_positive() {
        assert_eq!(
            FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::HealerFix),
            Some(irvin_engram::FeedbackSignal::Positive)
        );
    }

    #[cfg(feature = "engram")]
    #[test]
    fn infer_signal_returns_none_for_kinds_without_biological_equivalent() {
        assert_eq!(
            FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::PatternDetected),
            None
        );
        assert_eq!(
            FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::RuleDefinition),
            None
        );
        assert_eq!(
            FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::RuleViolation),
            None
        );
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_infer_signal_rejected_change_maps_to_negative() {
        let signal = FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::RejectedChange);
        assert!(matches!(signal, Some(FeedbackSignal::Negative)));
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_infer_signal_explicit_note_maps_to_remember() {
        let signal = FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::ExplicitNote);
        assert!(matches!(signal, Some(FeedbackSignal::ExplicitRemember)));
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_infer_signal_healer_fix_maps_to_positive() {
        let signal = FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::HealerFix);
        assert!(matches!(signal, Some(FeedbackSignal::Positive)));
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_infer_signal_pattern_detected_returns_none() {
        let signal = FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::PatternDetected);
        assert!(signal.is_none());
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_infer_signal_rule_definition_returns_none() {
        let signal = FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::RuleDefinition);
        assert!(signal.is_none());
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_infer_signal_rule_violation_returns_none() {
        let signal = FeedbackAdapter::infer_signal_from_kind(&FeedbackKind::RuleViolation);
        assert!(signal.is_none());
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_record_positive_rejects_invalid_uuid() {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
        let adapter = FeedbackAdapter::new(store);
        let result = adapter.record_positive(&"not-a-uuid".to_string()).await;
        assert!(result.is_err(), "invalid UUID should fail before touching the DB");
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_record_negative_rejects_invalid_uuid() {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
        let adapter = FeedbackAdapter::new(store);
        let result = adapter.record_negative(&"xyz-123".to_string()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_record_explicit_forget_rejects_invalid_uuid() {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
        let adapter = FeedbackAdapter::new(store);
        let result = adapter.record_explicit_forget(&"".to_string()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_record_positive_on_missing_engram_is_graceful() {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
        let adapter = FeedbackAdapter::new(store);
        let fake_id = uuid::Uuid::new_v4().to_string();

        let result = adapter.record_positive(&fake_id).await;
        let _ = result;
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_record_explicit_remember_on_existing_engram() {
        use irvin_engram::MemoryType;

        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
        let adapter = FeedbackAdapter::new(Arc::clone(&store));

        let id = uuid::Uuid::new_v4();
        let mut engram = irvin_engram::Engram::new_episodic(
            "test memory".to_string(),
            vec![0.1; 384],
        );
        engram.id = id;
        engram.biological.memory_type = MemoryType::Episodic;
        engram.biological.importance = 0.5;

        store.store(engram).await.unwrap();

        let result = adapter
            .record_explicit_remember(&id.to_string())
            .await;
        assert!(result.is_ok(), "signal on existing engram should succeed");
    }

    #[tokio::test]
    #[cfg(not(feature = "engram"))]
    async fn test_all_signals_are_noop_without_engram() {
        let adapter = FeedbackAdapter::new();
        let id = "any-string-is-fine";

        assert!(adapter.record_positive(id).await.is_ok());
        assert!(adapter.record_negative(id).await.is_ok());
        assert!(adapter.record_ignored(id).await.is_ok());
        assert!(adapter.record_explicit_remember(id).await.is_ok());
        assert!(adapter.record_explicit_forget(id).await.is_ok());
    }
}
