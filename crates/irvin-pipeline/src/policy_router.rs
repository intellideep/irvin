//! Deterministic A/B routing for compression policy variants.
//!
//! Compression policy variants are local ONNX models selected per-session. This module
//! provides deterministic routing: the same session ID always maps to the same variant
//! for a given weight distribution, which is important for reproducible A/B experiments
//! and for correlating downstream metrics with the policy that produced them.
//!
//! The only concrete implementation is `WeightedRouter`, which partitions the unit
//! interval [0, 1) among variants according to their configured traffic weights and
//! maps each session ID to a point in that interval via a hash function. The router
//! supports atomic hot-reload of weights so traffic can be shifted between variants
//! without restarting the SDK or interrupting in-flight sessions.

use irvin_core::{IrvinError, Result};
use parking_lot::RwLock;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use tracing::{debug, info, warn};

/// A/B testing policy router.
///
/// Implementations must be thread-safe and must route deterministically: given the
/// same session ID and the same weight distribution, `get_policy` must always return
/// the same variant. Methods are exposed through the trait so callers do not need
/// to depend on the concrete router type.
pub trait PolicyRouter: Send + Sync + std::fmt::Debug {
    /// Select the policy variant for a given session ID.
    ///
    /// Returns the chosen variant name and the model index within that variant.
    /// The index is currently always zero because each variant exposes a single
    /// ONNX model; it is reserved for future multi-model variants.
    fn get_policy(&self, session_id: &str) -> Result<(String, usize)>;

    /// Return the fallback variant to use when the selected variant fails
    /// during inference.
    fn get_fallback_policy(&self) -> Result<(String, usize)>;

    /// Snapshot of the current weight distribution.
    fn get_weights(&self) -> HashMap<String, f64>;

    /// Ordered list of active variant names.
    fn get_variants(&self) -> Vec<String>;

    /// Name of the control variant used as the fallback target.
    fn control_variant(&self) -> &str;

    /// Atomically replace the weight distribution.
    ///
    /// Either all weights are updated or the router remains in its previous
    /// state. In-flight sessions are not interrupted.
    fn hot_reload_weights(&self, weights: HashMap<String, f64>) -> Result<()>;
}

/// Deterministic weighted router for A/B testing of compression policy variants.
///
/// Sessions are routed by hashing the session ID to a value in [0, 1) and
/// comparing it against cumulative thresholds derived from the configured
/// weights. The same session ID always maps to the same variant under a
/// fixed weight distribution, which keeps A/B metrics stable across
/// repeated calls.
///
/// The router is thread-safe: all mutable state is guarded by a single
/// `parking_lot::RwLock`, and hot-reload is performed by swapping the
/// entire inner state under a write lock.
#[derive(Debug)]
pub struct WeightedRouter {
    inner: RwLock<WeightedRouterInner>,
    control_variant: String,
}

/// Internal state protected by the router's `RwLock`.
///
/// The three collections are kept in sync by `build_inner_state`: `variants`
/// is the ordered list of variant names, `thresholds` contains the cumulative
/// upper bound for each variant, and `weights` is the original distribution
/// used to build the thresholds.
#[derive(Debug)]
struct WeightedRouterInner {
    weights: HashMap<String, f64>,
    thresholds: Vec<(String, f64)>,
    variants: Vec<String>,
}

impl WeightedRouter {
    /// Construct a weighted router from a traffic distribution.
    ///
    /// `weights` maps variant names to their traffic share and must sum to
    /// approximately 1.0 (tolerance of 0.01 to accommodate floating-point
    /// rounding). Variants with zero or negative weight are rejected.
    ///
    /// The first variant in lexicographic order becomes the control variant
    /// and is used as the fallback target.
    pub fn new(weights: HashMap<String, f64>) -> Result<Self> {
        info!("Initializing WeightedRouter with {} variants", weights.len());

        let inner = Self::build_inner_state(weights)?;
        let control_variant = inner
            .variants
            .first()
            .cloned()
            .unwrap_or_else(|| "control".to_string());

        info!(
            "WeightedRouter initialized: variants={:?}, control={}",
            inner.variants, control_variant
        );

        Ok(Self {
            inner: RwLock::new(inner),
            control_variant,
        })
    }

    fn build_inner_state(weights: HashMap<String, f64>) -> Result<WeightedRouterInner> {
        if weights.is_empty() {
            return Err(IrvinError::config("No policy variants provided"));
        }

        let total_weight: f64 = weights.values().sum();
        if (total_weight - 1.0).abs() > 0.01 {
            return Err(IrvinError::config(format!(
                "Policy weights must sum to 1.0, got {:.4}",
                total_weight
            )));
        }

        let mut valid_variants: Vec<String> = weights
            .iter()
            .filter(|(_, &w)| w > 0.0)
            .map(|(v, _)| v.clone())
            .collect();

        if valid_variants.is_empty() {
            return Err(IrvinError::config(
                "No valid policy variants with positive weights",
            ));
        }

        valid_variants.sort();

        let mut thresholds = Vec::with_capacity(valid_variants.len());
        let mut cumsum = 0.0;
        for variant in &valid_variants {
            cumsum += weights.get(variant).copied().unwrap_or(0.0);
            thresholds.push((variant.clone(), cumsum));
        }

        Ok(WeightedRouterInner {
            weights,
            thresholds,
            variants: valid_variants,
        })
    }

    /// Hash a session ID to a value in [0, 1).
    ///
    /// Uses Rust's `DefaultHasher`, which implements SipHash 1-3. The hash is
    /// deterministic within a single process and well-distributed, which is
    /// sufficient for traffic partitioning. Do not rely on cross-process
    /// stability of the hash value.
    fn hash_session_id(session_id: &str) -> f64 {
        let mut hasher = DefaultHasher::new();
        session_id.hash(&mut hasher);
        let hash_u64 = hasher.finish();
        (hash_u64 % 10000) as f64 / 10000.0
    }

    /// Replace the weight distribution atomically.
    ///
    /// The new distribution is fully validated and built before the swap, so
    /// a failed reload leaves the router in its previous state. This is the
    /// mechanism used for gradual rollouts, A/B test adjustments, and
    /// emergency rollbacks.
    pub fn hot_reload(&self, weights: HashMap<String, f64>) -> Result<()> {
        info!("Starting hot-reload of WeightedRouter");

        let new_inner = Self::build_inner_state(weights)?;
        let new_control = new_inner
            .variants
            .first()
            .cloned()
            .unwrap_or_else(|| "control".to_string());
        let new_variants = new_inner.variants.clone();

        {
            let mut inner = self.inner.write();
            *inner = new_inner;
        }

        info!(
            "Hot-reload complete: new variants={:?}, control={}",
            new_variants, new_control
        );

        Ok(())
    }
}

impl PolicyRouter for WeightedRouter {
    fn get_policy(&self, session_id: &str) -> Result<(String, usize)> {
        let inner = self.inner.read();
        let hash_value = Self::hash_session_id(session_id);

        for (variant, threshold) in &inner.thresholds {
            if hash_value < *threshold {
                debug!(
                    "Session '{}' routed to variant '{}' (hash={:.4}, threshold={:.4})",
                    session_id, variant, hash_value, threshold
                );
                return Ok((variant.clone(), 0));
            }
        }

        if let Some(last_variant) = inner.variants.last() {
            warn!(
                "Session '{}' fell through to last variant '{}' (hash={:.4})",
                session_id, last_variant, hash_value
            );
            return Ok((last_variant.clone(), 0));
        }

        Err(IrvinError::internal(
            "WeightedRouter: No valid variants available",
        ))
    }

    fn get_fallback_policy(&self) -> Result<(String, usize)> {
        let inner = self.inner.read();

        if inner.variants.contains(&self.control_variant) {
            debug!("Returning fallback policy: {}", self.control_variant);
            return Ok((self.control_variant.clone(), 0));
        }

        if let Some(first_variant) = inner.variants.first() {
            warn!(
                "Control variant '{}' not found, using '{}' as fallback",
                self.control_variant, first_variant
            );
            return Ok((first_variant.clone(), 0));
        }

        Err(IrvinError::internal(
            "WeightedRouter: No fallback policy available",
        ))
    }

    fn get_weights(&self) -> HashMap<String, f64> {
        self.inner.read().weights.clone()
    }

    fn get_variants(&self) -> Vec<String> {
        self.inner.read().variants.clone()
    }

    fn control_variant(&self) -> &str {
        &self.control_variant
    }

    fn hot_reload_weights(&self, weights: HashMap<String, f64>) -> Result<()> {
        self.hot_reload(weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn control_treatment_weights() -> HashMap<String, f64> {
        let mut weights = HashMap::new();
        weights.insert("control".to_string(), 0.9);
        weights.insert("treatment".to_string(), 0.1);
        weights
    }

    fn create_test_router() -> WeightedRouter {
        WeightedRouter::new(control_treatment_weights()).unwrap()
    }

    #[test]
    fn routing_is_deterministic_for_same_session() {
        let router = create_test_router();
        let (first, _) = router.get_policy("session_123").unwrap();
        for _ in 0..10 {
            let (variant, idx) = router.get_policy("session_123").unwrap();
            assert_eq!(variant, first);
            assert_eq!(idx, 0);
        }
    }

    #[test]
    fn routing_respects_weight_distribution_over_many_sessions() {
        let router = create_test_router();
        let mut counts: HashMap<String, usize> = HashMap::new();
        let n = 10_000;
        for i in 0..n {
            let session_id = format!("session_{}", i);
            let (variant, _) = router.get_policy(&session_id).unwrap();
            *counts.entry(variant).or_insert(0) += 1;
        }
        let control_ratio = *counts.get("control").unwrap_or(&0) as f64 / n as f64;
        assert!(
            (0.85..=0.95).contains(&control_ratio),
            "expected control around 0.90, got {:.4}",
            control_ratio
        );
    }

    #[test]
    fn hash_is_bounded_in_unit_interval() {
        for i in 0..10_000 {
            let session_id = format!("session_{}", i);
            let hash = WeightedRouter::hash_session_id(&session_id);
            assert!((0.0..1.0).contains(&hash), "hash {} out of [0,1)", hash);
        }
    }

    #[test]
    fn hash_handles_unicode_and_empty_strings() {
        let h_empty = WeightedRouter::hash_session_id("");
        let h_unicode = WeightedRouter::hash_session_id("sesión-ñoño-日本");
        assert!((0.0..1.0).contains(&h_empty));
        assert!((0.0..1.0).contains(&h_unicode));
    }

    #[test]
    fn empty_weights_are_rejected() {
        let result = WeightedRouter::new(HashMap::new());
        assert!(result.is_err());
    }

    #[test]
    fn weights_not_summing_to_one_are_rejected() {
        let mut weights = HashMap::new();
        weights.insert("control".to_string(), 0.5);
        assert!(WeightedRouter::new(weights).is_err());
    }

    #[test]
    fn weights_with_only_zero_entries_are_rejected() {
        let mut weights = HashMap::new();
        weights.insert("a".to_string(), 0.0);
        weights.insert("b".to_string(), 0.0);
        assert!(WeightedRouter::new(weights).is_err());
    }

    #[test]
    fn single_variant_receives_all_traffic() {
        let mut weights = HashMap::new();
        weights.insert("only".to_string(), 1.0);
        let router = WeightedRouter::new(weights).unwrap();
        for i in 0..100 {
            let (variant, _) = router.get_policy(&format!("s_{}", i)).unwrap();
            assert_eq!(variant, "only");
        }
        assert_eq!(router.control_variant(), "only");
    }

    #[test]
    fn control_variant_is_first_in_lexicographic_order() {
        let mut weights = HashMap::new();
        weights.insert("zebra".to_string(), 0.4);
        weights.insert("alpha".to_string(), 0.6);
        let router = WeightedRouter::new(weights).unwrap();
        assert_eq!(router.control_variant(), "alpha");
        let (fallback, _) = router.get_fallback_policy().unwrap();
        assert_eq!(fallback, "alpha");
    }

    #[test]
    fn hot_reload_replaces_weights_atomically() {
        let router = create_test_router();
        let initial = router.get_weights();
        assert_eq!(initial.get("control"), Some(&0.9));

        let mut new_weights = HashMap::new();
        new_weights.insert("control".to_string(), 0.5);
        new_weights.insert("treatment".to_string(), 0.5);
        router.hot_reload(new_weights).unwrap();

        let updated = router.get_weights();
        assert_eq!(updated.get("control"), Some(&0.5));
        assert_eq!(updated.get("treatment"), Some(&0.5));
    }

    #[test]
    fn failed_hot_reload_preserves_previous_state() {
        let router = create_test_router();
        let before = router.get_weights();

        let mut bad_weights = HashMap::new();
        bad_weights.insert("control".to_string(), 0.3);
        assert!(router.hot_reload(bad_weights).is_err());

        let after = router.get_weights();
        assert_eq!(before, after);
    }

    #[test]
    fn hot_reload_can_shift_control_variant() {
        let mut weights = HashMap::new();
        weights.insert("alpha".to_string(), 0.5);
        weights.insert("beta".to_string(), 0.5);
        let router = WeightedRouter::new(weights).unwrap();
        assert_eq!(router.control_variant(), "alpha");

        let mut new_weights = HashMap::new();
        new_weights.insert("aaa".to_string(), 0.5);
        new_weights.insert("alpha".to_string(), 0.5);
        router.hot_reload(new_weights).unwrap();

        // control_variant is immutable after construction by design
        assert_eq!(router.control_variant(), "alpha");
        // but the variants list reflects the new lexicographic order
        assert_eq!(router.get_variants(), vec!["aaa".to_string(), "alpha".to_string()]);
    }

    #[test]
    fn routing_distribution_shifts_after_hot_reload() {
        let router = create_test_router();
        let session_id = "sticky_session_42";
        let (before, _) = router.get_policy(session_id).unwrap();

        let mut new_weights = HashMap::new();
        new_weights.insert("control".to_string(), 0.01);
        new_weights.insert("treatment".to_string(), 0.99);
        router.hot_reload(new_weights).unwrap();

        let mut treatment_count = 0;
        for i in 0..1_000 {
            let (variant, _) = router.get_policy(&format!("s_{}", i)).unwrap();
            if variant == "treatment" {
                treatment_count += 1;
            }
        }
        assert!(
            treatment_count > 800,
            "expected treatment ~99%, got {}/1000",
            treatment_count
        );
        let _ = before;
    }

    #[test]
    fn fallback_uses_first_variant_when_control_missing() {
        let mut weights = HashMap::new();
        weights.insert("alpha".to_string(), 0.5);
        weights.insert("zebra".to_string(), 0.5);
        let router = WeightedRouter::new(weights).unwrap();
        assert_eq!(router.control_variant(), "alpha");

        let mut new_weights = HashMap::new();
        new_weights.insert("beta".to_string(), 1.0);
        router.hot_reload(new_weights).unwrap();

        let (fallback, _) = router.get_fallback_policy().unwrap();
        assert_eq!(fallback, "beta");
    }

    #[test]
    fn get_variants_returns_sorted_list() {
        let mut weights = HashMap::new();
        weights.insert("c".to_string(), 0.34);
        weights.insert("a".to_string(), 0.33);
        weights.insert("b".to_string(), 0.33);
        let router = WeightedRouter::new(weights).unwrap();
        let variants = router.get_variants();
        assert_eq!(variants, vec!["a", "b", "c"]);
    }

    #[test]
    fn trait_object_exposes_full_api() {
        let router: Box<dyn PolicyRouter> = Box::new(create_test_router());
        let (variant, _) = router.get_policy("session_123").unwrap();
        assert!(["control", "treatment"].contains(&variant.as_str()));
        assert_eq!(router.control_variant(), "control");
        assert!(!router.get_variants().is_empty());
        assert!(!router.get_weights().is_empty());

        let mut new_weights = HashMap::new();
        new_weights.insert("control".to_string(), 0.5);
        new_weights.insert("treatment".to_string(), 0.5);
        router.hot_reload_weights(new_weights).unwrap();
        assert_eq!(router.get_weights().get("control"), Some(&0.5));
    }

    #[test]
    fn concurrent_reads_and_hot_reload_do_not_panic() {
        let router = Arc::new(create_test_router());
        let mut handles = Vec::new();

        for t in 0..8 {
            let router = Arc::clone(&router);
            handles.push(thread::spawn(move || {
                for i in 0..1_000 {
                    let session_id = format!("session_{}_{}", t, i);
                    let _ = router.get_policy(&session_id);
                    let _ = router.get_fallback_policy();
                    let _ = router.get_weights();
                    let _ = router.get_variants();
                }
            }));
        }

        for t in 0..4 {
            let router = Arc::clone(&router);
            handles.push(thread::spawn(move || {
                for i in 0..50 {
                    let mut w = HashMap::new();
                    let control = (i as f64 * 0.01).clamp(0.01, 0.99);
                    w.insert("control".to_string(), control);
                    w.insert("treatment".to_string(), 1.0 - control);
                    let _ = router.hot_reload(w);
                    let _ = t;
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked");
        }

        let weights = router.get_weights();
        let total: f64 = weights.values().sum();
        assert!(
            (total - 1.0).abs() < 0.01,
            "weights no longer sum to 1.0 after concurrent reloads: {}",
            total
        );
    }

    #[test]
    fn many_variants_partition_unit_interval_correctly() {
        let mut weights = HashMap::new();
        for i in 0..10 {
            weights.insert(format!("v{:02}", i), 0.1);
        }
        let router = WeightedRouter::new(weights).unwrap();

        let mut counts: HashMap<String, usize> = HashMap::new();
        let n = 5_000;
        for i in 0..n {
            let (variant, _) = router.get_policy(&format!("s_{}", i)).unwrap();
            *counts.entry(variant).or_insert(0) += 1;
        }

        for (variant, count) in &counts {
            let ratio = *count as f64 / n as f64;
            assert!(
                (0.05..=0.15).contains(&ratio),
                "variant {} expected ~0.10, got {:.4}",
                variant,
                ratio
            );
        }
    }
}
