//! Multi-tenant workspace isolation trait for storage backends.
//!
//! This module defines [`WorkspaceAware`], the trait that every storage
//! backend in the crate implements in order to scope its keys by workspace.
//! The trait centralizes the key-prefixing logic so that a bug in one
//! backend cannot silently leak data from one tenant into another.
//!
//! # Key schema
//!
//! Every key produced by the trait follows the shape
//! `{workspace_id}:{namespace}:{identifier}`. The namespaces currently in
//! use are `emb` for embeddings, `session` for session state,
//! `graph_snapshot` for the per-workspace code graph, `skill` for
//! synthesized skill bodies and `skill_map` for the skill vector-index
//! mapping. [`WorkspaceAware::skills_pattern`] additionally exposes a
//! wildcard pattern (`{workspace_id}:skill:*`) that backends can hand
//! directly to Redis `KEYS` or equivalent scan APIs.
//!
//! # Validation
//!
//! [`WorkspaceAware::is_valid_workspace_id`] enforces the syntactic
//! contract that every workspace id must satisfy: between one and
//! sixty-four characters, restricted to ASCII alphanumeric, hyphen and
//! underscore. Backends are expected to call this function at construction
//! time and reject invalid ids before any key is ever written.
//!
//! # What this trait does NOT do
//!
//! The trait only governs key shape. Actual tenant isolation (access
//! control, encryption at rest, network segmentation) is the
//! responsibility of the concrete backend and the surrounding engine
//! infrastructure. Do not treat the presence of this trait on a type as
//! evidence of end-to-end isolation on its own.

/// Trait for types that enforce workspace-level tenant isolation on their
/// storage keys.
///
/// Every backend that persists data shared across workspaces must
/// implement this trait and route all its key construction through the
/// provided methods. Direct string concatenation of workspace ids in
/// backend code is considered a bug because it bypasses the centralized
/// schema and risks silent collisions if the format ever changes.
///
/// The trait is object-safe and requires `Send + Sync` so that backends
/// can be stored behind `Arc<dyn StorageBackend>` and shared across Tokio
/// tasks.
pub trait WorkspaceAware: Send + Sync {
    /// Workspace identifier this backend is scoped to.
    ///
    /// Implementations must return the exact value that was passed at
    /// construction time; mutating it mid-life would silently redirect
    /// every subsequent read and write to a different tenant.
    fn workspace_id(&self) -> &str;

    /// Key for an embedding cache entry identified by content hash.
    fn embedding_key(&self, hash: &str) -> String {
        format!("{}:emb:{}", self.workspace_id(), hash)
    }

    /// Key for the serialized SSM hidden state of a user session.
    fn session_key(&self, session_id: &str) -> String {
        format!("{}:session:{}", self.workspace_id(), session_id)
    }

    /// Key for the single graph snapshot owned by this workspace.
    ///
    /// Unlike the other key methods this one takes no identifier because
    /// the engine only ever keeps one graph snapshot per workspace in
    /// storage.
    fn graph_snapshot_key(&self) -> String {
        format!("{}:graph_snapshot", self.workspace_id())
    }

    /// Key for the serialized body of a synthesized skill.
    fn skill_key(&self, skill_id: &str) -> String {
        format!("{}:skill:{}", self.workspace_id(), skill_id)
    }

    /// Key for the skill-id-to-vector-index mapping entry.
    ///
    /// Stored under a different namespace than [`WorkspaceAware::skill_key`]
    /// so that a `KEYS` scan for skill bodies never returns mapping rows
    /// and vice versa.
    fn skill_map_key(&self, skill_id: &str) -> String {
        format!("{}:skill_map:{}", self.workspace_id(), skill_id)
    }

    /// Scan pattern that matches every skill body key of this workspace.
    ///
    /// Intended for Redis `KEYS`/`SCAN` and equivalent APIs on other
    /// backends. The pattern intentionally targets the `skill` namespace
    /// only, leaving `skill_map` entries out of the result set.
    fn skills_pattern(&self) -> String {
        format!("{}:skill:*", self.workspace_id())
    }

    /// Validate that a workspace id conforms to the syntactic contract
    /// enforced by every backend in this crate.
    ///
    /// A valid id is between one and sixty-four characters long and
    /// contains only ASCII alphanumeric characters, hyphens or
    /// underscores. Empty strings, ids longer than sixty-four characters
    /// and ids containing spaces, slashes, dots, `@` signs, control
    /// characters or non-ASCII Unicode are all rejected.
    ///
    /// Callers are expected to invoke this function at construction time
    /// and refuse to build a backend when it returns `false`.
    #[must_use]
    fn is_valid_workspace_id(id: &str) -> bool
    where
        Self: Sized,
    {
        if id.is_empty() || id.len() > 64 {
            return false;
        }
        id.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Minimal implementation used exclusively by the tests in this
    /// module. Holds the workspace id as an owned `String` so that each
    /// test can build an instance with an arbitrary value.
    #[derive(Debug, Clone)]
    struct TestBackend {
        workspace_id: String,
    }

    impl WorkspaceAware for TestBackend {
        fn workspace_id(&self) -> &str {
            &self.workspace_id
        }
    }

    fn backend(id: &str) -> TestBackend {
        TestBackend {
            workspace_id: id.to_string(),
        }
    }

    #[test]
    fn embedding_key_uses_emb_namespace() {
        let b = backend("tenant_abc");
        assert_eq!(b.embedding_key("hash123"), "tenant_abc:emb:hash123");
    }

    #[test]
    fn session_key_uses_session_namespace() {
        let b = backend("tenant_abc");
        assert_eq!(b.session_key("session_1"), "tenant_abc:session:session_1");
    }

    #[test]
    fn graph_snapshot_key_is_singular_per_workspace() {
        let b = backend("tenant_abc");
        assert_eq!(b.graph_snapshot_key(), "tenant_abc:graph_snapshot");
    }

    #[test]
    fn skill_key_and_skill_map_key_use_distinct_namespaces() {
        let b = backend("tenant_abc");
        let skill = b.skill_key("skill_xyz");
        let skill_map = b.skill_map_key("skill_xyz");

        assert_eq!(skill, "tenant_abc:skill:skill_xyz");
        assert_eq!(skill_map, "tenant_abc:skill_map:skill_xyz");
        assert_ne!(
            skill, skill_map,
            "skill and skill_map keys must never collide for the same id"
        );
    }

    #[test]
    fn skills_pattern_targets_skill_namespace_only() {
        let b = backend("tenant_abc");
        let pattern = b.skills_pattern();

        assert_eq!(pattern, "tenant_abc:skill:*");
        assert!(
            pattern.ends_with('*'),
            "pattern must end with a wildcard so backends can hand it to SCAN/KEYS"
        );
        assert!(
            !pattern.contains("skill_map"),
            "pattern must not match skill_map entries"
        );
    }

    #[test]
    fn all_key_methods_are_deterministic() {
        let b = backend("tenant_abc");
        // Calling the same method twice must produce byte-identical keys;
        // backends rely on this to implement cache lookups and upserts.
        assert_eq!(b.embedding_key("h"), b.embedding_key("h"));
        assert_eq!(b.session_key("s"), b.session_key("s"));
        assert_eq!(b.graph_snapshot_key(), b.graph_snapshot_key());
        assert_eq!(b.skill_key("k"), b.skill_key("k"));
        assert_eq!(b.skill_map_key("k"), b.skill_map_key("k"));
        assert_eq!(b.skills_pattern(), b.skills_pattern());
    }

    #[test]
    fn key_methods_accept_empty_identifiers() {
        // The trait itself does not reject empty identifiers; that is the
        // backend's responsibility. We only assert the format is preserved
        // so that an empty id produces a parseable (if degenerate) key.
        let b = backend("ws");
        assert_eq!(b.embedding_key(""), "ws:emb:");
        assert_eq!(b.session_key(""), "ws:session:");
        assert_eq!(b.skill_key(""), "ws:skill:");
        assert_eq!(b.skill_map_key(""), "ws:skill_map:");
    }

    #[test]
    fn key_methods_preserve_special_characters_in_identifiers() {
        // Session ids routinely contain UUID hyphens, skill ids can
        // contain slashes in some backends. The trait must not mangle them.
        let b = backend("ws");
        let uuid = "550e8400-e29b-41d4-a716-446655440000";
        assert_eq!(b.session_key(uuid), format!("ws:session:{}", uuid));

        let slash_id = "org/team/skill-42";
        assert_eq!(b.skill_key(slash_id), format!("ws:skill:{}", slash_id));
    }

    #[test]
    fn different_workspaces_produce_isolated_keys_for_all_methods() {
        let a = backend("tenant_a");
        let b = backend("tenant_b");
        let id = "same_identifier";

        assert_ne!(a.embedding_key(id), b.embedding_key(id));
        assert_ne!(a.session_key(id), b.session_key(id));
        assert_ne!(a.graph_snapshot_key(), b.graph_snapshot_key());
        assert_ne!(a.skill_key(id), b.skill_key(id));
        assert_ne!(a.skill_map_key(id), b.skill_map_key(id));
        assert_ne!(a.skills_pattern(), b.skills_pattern());
    }

    #[test]
    fn workspace_id_appears_as_first_segment_of_every_key() {
        let b = backend("my_workspace-42");
        let keys = [
            b.embedding_key("h"),
            b.session_key("s"),
            b.graph_snapshot_key(),
            b.skill_key("k"),
            b.skill_map_key("k"),
            b.skills_pattern(),
        ];
        for key in keys {
            assert!(
                key.starts_with("my_workspace-42:"),
                "key '{}' must be prefixed by the workspace id",
                key
            );
        }
    }

    #[test]
    fn no_namespace_collisions_across_methods() {
        // Even with a malicious identifier that tries to impersonate
        // another namespace, the keys must stay distinct.
        let b = backend("ws");
        let evil = "emb:foo";

        let session_key = b.session_key(evil);
        let embedding_key = b.embedding_key("foo");

        assert_ne!(
            session_key, embedding_key,
            "session and embedding namespaces must not collide even for crafted ids"
        );
        assert_eq!(session_key, "ws:session:emb:foo");
        assert_eq!(embedding_key, "ws:emb:foo");
    }

    #[test]
    fn validation_accepts_alphanumeric_with_hyphens_and_underscores() {
        assert!(TestBackend::is_valid_workspace_id("tenant_abc"));
        assert!(TestBackend::is_valid_workspace_id("tenant-123"));
        assert!(TestBackend::is_valid_workspace_id("a"));
        assert!(TestBackend::is_valid_workspace_id("ABC_123-xyz"));
    }

    #[test]
    fn validation_accepts_exactly_sixty_four_characters() {
        let max_id = "a".repeat(64);
        assert!(
            TestBackend::is_valid_workspace_id(&max_id),
            "64-char id must be accepted (boundary)"
        );
    }

    #[test]
    fn validation_rejects_empty_string() {
        assert!(!TestBackend::is_valid_workspace_id(""));
    }

    #[test]
    fn validation_rejects_sixty_five_characters() {
        let over = "a".repeat(65);
        assert!(
            !TestBackend::is_valid_workspace_id(&over),
            "65-char id must be rejected (one over boundary)"
        );
    }

    #[test]
    fn validation_rejects_whitespace() {
        assert!(!TestBackend::is_valid_workspace_id("tenant abc"));
        assert!(!TestBackend::is_valid_workspace_id(" tenant"));
        assert!(!TestBackend::is_valid_workspace_id("tenant\nid"));
        assert!(!TestBackend::is_valid_workspace_id("tenant\tid"));
    }

    #[test]
    fn validation_rejects_path_traversal_characters() {
        assert!(!TestBackend::is_valid_workspace_id("tenant/abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant\\abc"));
        assert!(!TestBackend::is_valid_workspace_id("../etc/passwd"));
    }

    #[test]
    fn validation_rejects_punctuation_and_symbols() {
        assert!(!TestBackend::is_valid_workspace_id("tenant.abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant@abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant:abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant*abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant$abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant!abc"));
    }

    #[test]
    fn validation_rejects_unicode_characters() {
        assert!(
            !TestBackend::is_valid_workspace_id("tеnant"),
            "Cyrillic 'е' must be rejected even though it looks like ASCII 'e'"
        );
        assert!(!TestBackend::is_valid_workspace_id("tenant_ñ"));
        assert!(!TestBackend::is_valid_workspace_id("tenant_🔐"));
        assert!(!TestBackend::is_valid_workspace_id("テナント"));
    }

    #[test]
    fn validation_rejects_control_characters() {
        assert!(!TestBackend::is_valid_workspace_id("tenant\x00abc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant\x1fabc"));
        assert!(!TestBackend::is_valid_workspace_id("tenant\x7fabc"));
    }

    #[test]
    fn trait_is_object_safe() {
        // This test fails to compile if WorkspaceAware ever stops being
        // object-safe, which would break every `Arc<dyn StorageBackend>`
        // in the engine.
        fn assert_object_safe(_: &dyn WorkspaceAware) {}

        let b = backend("tenant");
        assert_object_safe(&b);
    }

    #[test]
    fn trait_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TestBackend>();
        assert_send_sync::<Box<dyn WorkspaceAware>>();
        assert_send_sync::<Arc<dyn WorkspaceAware>>();
    }

    #[test]
    fn trait_works_behind_arc() {
        let b: Arc<dyn WorkspaceAware> = Arc::new(backend("arc_tenant"));
        assert_eq!(b.workspace_id(), "arc_tenant");
        assert_eq!(b.embedding_key("h"), "arc_tenant:emb:h");
    }
}
