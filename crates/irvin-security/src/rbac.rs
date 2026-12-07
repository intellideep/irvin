//! Role-based access control for Irvin operations.
//!
//! By default, all users operate with full administrative privileges.
//! Explicit role assignment restricts access to the permissions
//! granted by the assigned roles.

use anyhow::Result;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::str::FromStr;
use std::sync::Arc;
use tracing::debug;

/// Roles available for access control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Full administrative access to all operations.
    Admin,
    /// Development operations including code modification and execution.
    Developer,
    /// Continuous integration operations with limited write access.
    CI,
    /// Read-only access to audit logs and status information.
    ReadOnly,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Admin => write!(f, "admin"),
            Self::Developer => write!(f, "developer"),
            Self::CI => write!(f, "ci"),
            Self::ReadOnly => write!(f, "readonly"),
        }
    }
}

impl FromStr for Role {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "admin" => Ok(Self::Admin),
            "developer" | "dev" => Ok(Self::Developer),
            "ci" => Ok(Self::CI),
            "readonly" | "read_only" | "ro" => Ok(Self::ReadOnly),
            _ => Err(anyhow::anyhow!("Unknown role: {}", s)),
        }
    }
}

impl Role {
    /// Returns all available roles.
    #[must_use]
    pub fn all() -> &'static [Role] {
        &[Role::Admin, Role::Developer, Role::CI, Role::ReadOnly]
    }
}

/// Granular permissions for Irvin operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Permission {
    /// Execute AI-driven intent operations.
    ExecuteIntent,
    /// Modify guardian security rules.
    ModifyGuardianRules,
    /// Delete guardian security rules.
    DeleteGuardianRules,
    /// Execute healer recovery operations.
    ExecuteHealer,
    /// Execute swarm distributed operations.
    ExecuteSwarm,
    /// Execute loop automation operations.
    ExecuteLoop,
    /// Modify system configuration.
    ModifyConfig,
    /// Access audit logs and history.
    AccessAuditLogs,
    /// Modify license settings.
    ModifyLicense,
    /// Execute plan operations.
    ExecutePlan,
    /// Write to git repositories.
    GitWrite,
    /// Write to file system.
    FileWrite,
    /// Approve high-risk operations.
    ApproveHighRisk,
}

impl std::fmt::Display for Permission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExecuteIntent => write!(f, "execute_intent"),
            Self::ModifyGuardianRules => write!(f, "modify_guardian_rules"),
            Self::DeleteGuardianRules => write!(f, "delete_guardian_rules"),
            Self::ExecuteHealer => write!(f, "execute_healer"),
            Self::ExecuteSwarm => write!(f, "execute_swarm"),
            Self::ExecuteLoop => write!(f, "execute_loop"),
            Self::ModifyConfig => write!(f, "modify_config"),
            Self::AccessAuditLogs => write!(f, "access_audit_logs"),
            Self::ModifyLicense => write!(f, "modify_license"),
            Self::ExecutePlan => write!(f, "execute_plan"),
            Self::GitWrite => write!(f, "git_write"),
            Self::FileWrite => write!(f, "file_write"),
            Self::ApproveHighRisk => write!(f, "approve_high_risk"),
        }
    }
}

impl FromStr for Permission {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // Remove underscores, convert to lowercase
        let normalized = s.chars()
            .filter(|c| *c != '_')
            .map(|c| c.to_ascii_lowercase())
            .collect::<String>();

        match normalized.as_str() {
            "executeintent" => Ok(Self::ExecuteIntent),
            "modifyguardianrules" => Ok(Self::ModifyGuardianRules),
            "deleteguardianrules" => Ok(Self::DeleteGuardianRules),
            "executehealer" => Ok(Self::ExecuteHealer),
            "executeswarm" => Ok(Self::ExecuteSwarm),
            "executeloop" => Ok(Self::ExecuteLoop),
            "modifyconfig" => Ok(Self::ModifyConfig),
            "accessauditlogs" => Ok(Self::AccessAuditLogs),
            "modifylicense" => Ok(Self::ModifyLicense),
            "executeplan" => Ok(Self::ExecutePlan),
            "gitwrite" => Ok(Self::GitWrite),
            "filewrite" => Ok(Self::FileWrite),
            "approvehighrisk" => Ok(Self::ApproveHighRisk),
            _ => Err(anyhow::anyhow!("Unknown permission: {}", s)),
        }
    }
}

impl Permission {
    /// Returns all available permissions.
    #[must_use]
    pub fn all() -> &'static [Permission] {
        &[
            Permission::ExecuteIntent,
            Permission::ModifyGuardianRules,
            Permission::DeleteGuardianRules,
            Permission::ExecuteHealer,
            Permission::ExecuteSwarm,
            Permission::ExecuteLoop,
            Permission::ModifyConfig,
            Permission::AccessAuditLogs,
            Permission::ModifyLicense,
            Permission::ExecutePlan,
            Permission::GitWrite,
            Permission::FileWrite,
            Permission::ApproveHighRisk,
        ]
    }
}

/// Role-based access control manager.
///
/// Users without explicit roles operate with full admin privileges.
/// Assigning roles restricts access to only the granted permissions.
#[derive(Debug)]
pub struct RBACManager {
    role_permissions: Arc<RwLock<HashMap<Role, HashSet<Permission>>>>,
    user_roles: Arc<RwLock<HashMap<String, HashSet<Role>>>>,
}

impl RBACManager {
    /// Creates a new RBAC manager with default role permission mappings.
    #[must_use]
    pub fn new() -> Self {
        let role_permissions = Self::build_default_role_permissions();
        Self {
            role_permissions: Arc::new(RwLock::new(role_permissions)),
            user_roles: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    fn build_default_role_permissions() -> HashMap<Role, HashSet<Permission>> {
        let mut map = HashMap::new();

        map.insert(
            Role::Admin,
            Permission::all().iter().copied().collect(),
        );

        map.insert(
            Role::Developer,
            [
                Permission::ExecuteIntent,
                Permission::ModifyGuardianRules,
                Permission::ExecuteHealer,
                Permission::ExecuteSwarm,
                Permission::ExecuteLoop,
                Permission::AccessAuditLogs,
                Permission::ExecutePlan,
                Permission::GitWrite,
                Permission::FileWrite,
            ]
            .iter()
            .copied()
            .collect(),
        );

        map.insert(
            Role::CI,
            [
                Permission::ExecuteIntent,
                Permission::ExecuteHealer,
                Permission::GitWrite,
            ]
            .iter()
            .copied()
            .collect(),
        );

        map.insert(
            Role::ReadOnly,
            [Permission::AccessAuditLogs].iter().copied().collect(),
        );

        map
    }

    /// Assigns a role to a user, restricting their permissions.
    pub fn assign_role(&self, user: &str, role: Role) {
        let mut user_roles = self.user_roles.write();
        user_roles
            .entry(user.to_string())
            .or_insert_with(HashSet::new)
            .insert(role);
        debug!("Assigned role {} to user {}", role, user);
    }

    /// Removes a role from a user.
    pub fn remove_role(&self, user: &str, role: Role) {
        let mut user_roles = self.user_roles.write();
        if let Some(roles) = user_roles.get_mut(user) {
            roles.remove(&role);
            if roles.is_empty() {
                user_roles.remove(user);
            }
            debug!("Removed role {} from user {}", role, user);
        }
    }

    /// Clears all roles from a user, restoring default admin privileges.
    pub fn clear_user_roles(&self, user: &str) {
        let mut user_roles = self.user_roles.write();
        if user_roles.remove(user).is_some() {
            debug!("Cleared all roles from user {}", user);
        }
    }

    /// Checks if a user has a specific permission.
    ///
    /// Users without assigned roles have full admin access by default.
    /// Users with assigned roles are checked against those role permissions.
    #[must_use]
    pub fn has_permission(&self, user: &str, permission: Permission) -> bool {
        let user_roles = self.user_roles.read();
        let roles = match user_roles.get(user) {
            Some(roles) if !roles.is_empty() => roles,
            _ => return true,
        };

        let role_permissions = self.role_permissions.read();
        roles.iter().any(|role| {
            role_permissions
                .get(role)
                .map_or(false, |perms| perms.contains(&permission))
        })
    }

    /// Checks permission and returns an error if denied.
    pub fn check_permission(&self, user: &str, permission: Permission) -> Result<()> {
        if self.has_permission(user, permission) {
            Ok(())
        } else {
            Err(anyhow::anyhow!(
                "Permission denied: user '{}' does not have '{}' permission",
                user,
                permission
            ))
        }
    }

    /// Returns all roles assigned to a user.
    #[must_use]
    pub fn get_user_roles(&self, user: &str) -> Vec<Role> {
        let user_roles = self.user_roles.read();
        user_roles
            .get(user)
            .map(|roles| roles.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Returns all permissions granted by a role.
    #[must_use]
    pub fn get_role_permissions(&self, role: Role) -> Vec<Permission> {
        let role_permissions = self.role_permissions.read();
        role_permissions
            .get(&role)
            .map(|perms| perms.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Returns true if the user has no explicit roles (admin by default).
    #[must_use]
    pub fn is_admin_by_default(&self, user: &str) -> bool {
        let user_roles = self.user_roles.read();
        match user_roles.get(user) {
            Some(roles) => roles.is_empty(),
            None => true,
        }
    }

    /// Returns all users with explicitly assigned roles.
    #[must_use]
    pub fn get_all_users_with_roles(&self) -> Vec<String> {
        let user_roles = self.user_roles.read();
        user_roles.keys().cloned().collect()
    }

    /// Returns the total number of users with assigned roles.
    #[must_use]
    pub fn user_count(&self) -> usize {
        let user_roles = self.user_roles.read();
        user_roles.len()
    }
}

impl Default for RBACManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_display_matches_lowercase_name() {
        assert_eq!(Role::Admin.to_string(), "admin");
        assert_eq!(Role::Developer.to_string(), "developer");
        assert_eq!(Role::CI.to_string(), "ci");
        assert_eq!(Role::ReadOnly.to_string(), "readonly");
    }

    #[test]
    fn role_from_str_accepts_canonical_names() {
        assert_eq!(Role::from_str("admin").unwrap(), Role::Admin);
        assert_eq!(Role::from_str("developer").unwrap(), Role::Developer);
        assert_eq!(Role::from_str("ci").unwrap(), Role::CI);
        assert_eq!(Role::from_str("readonly").unwrap(), Role::ReadOnly);
    }

    #[test]
    fn role_from_str_accepts_aliases() {
        assert_eq!(Role::from_str("dev").unwrap(), Role::Developer);
        assert_eq!(Role::from_str("read_only").unwrap(), Role::ReadOnly);
        assert_eq!(Role::from_str("ro").unwrap(), Role::ReadOnly);
    }

    #[test]
    fn role_from_str_is_case_insensitive() {
        assert_eq!(Role::from_str("ADMIN").unwrap(), Role::Admin);
        assert_eq!(Role::from_str("Developer").unwrap(), Role::Developer);
        assert_eq!(Role::from_str("CI").unwrap(), Role::CI);
    }

    #[test]
    fn role_from_str_rejects_unknown_values() {
        assert!(Role::from_str("unknown").is_err());
        assert!(Role::from_str("").is_err());
    }

    #[test]
    fn role_all_returns_all_variants() {
        let all = Role::all();
        assert_eq!(all.len(), 4);
        assert!(all.contains(&Role::Admin));
        assert!(all.contains(&Role::Developer));
        assert!(all.contains(&Role::CI));
        assert!(all.contains(&Role::ReadOnly));
    }

    #[test]
    fn permission_display_matches_snake_case() {
        assert_eq!(Permission::ExecuteIntent.to_string(), "execute_intent");
        assert_eq!(Permission::ModifyGuardianRules.to_string(), "modify_guardian_rules");
        assert_eq!(Permission::ApproveHighRisk.to_string(), "approve_high_risk");
    }

    #[test]
    fn permission_from_str_accepts_snake_case() {
        assert_eq!(
            Permission::from_str("execute_intent").unwrap(),
            Permission::ExecuteIntent
        );
        assert_eq!(
            Permission::from_str("modify_guardian_rules").unwrap(),
            Permission::ModifyGuardianRules
        );
        assert_eq!(
            Permission::from_str("approve_high_risk").unwrap(),
            Permission::ApproveHighRisk
        );
    }

    #[test]
    fn permission_from_str_is_case_insensitive() {
        assert_eq!(
            Permission::from_str("EXECUTE_INTENT").unwrap(),
            Permission::ExecuteIntent
        );
        assert_eq!(
            Permission::from_str("ExecuteSwarm").unwrap(),
            Permission::ExecuteSwarm
        );
    }

    #[test]
    fn permission_from_str_rejects_unknown_values() {
        assert!(Permission::from_str("unknown").is_err());
        assert!(Permission::from_str("").is_err());
    }

    #[test]
    fn permission_all_returns_all_variants() {
        let all = Permission::all();
        assert_eq!(all.len(), 13);
        assert!(all.contains(&Permission::ExecuteIntent));
        assert!(all.contains(&Permission::ApproveHighRisk));
    }

    #[test]
    fn rbac_manager_new_creates_default_mappings() {
        let manager = RBACManager::new();

        let admin_perms = manager.get_role_permissions(Role::Admin);
        assert_eq!(admin_perms.len(), 13);

        let dev_perms = manager.get_role_permissions(Role::Developer);
        assert_eq!(dev_perms.len(), 9);
        assert!(dev_perms.contains(&Permission::ExecuteIntent));
        assert!(!dev_perms.contains(&Permission::ModifyLicense));

        let ci_perms = manager.get_role_permissions(Role::CI);
        assert_eq!(ci_perms.len(), 3);
        assert!(ci_perms.contains(&Permission::GitWrite));

        let readonly_perms = manager.get_role_permissions(Role::ReadOnly);
        assert_eq!(readonly_perms.len(), 1);
        assert!(readonly_perms.contains(&Permission::AccessAuditLogs));
    }

    #[test]
    fn rbac_manager_default_is_same_as_new() {
        let manager = RBACManager::default();
        let admin_perms = manager.get_role_permissions(Role::Admin);
        assert_eq!(admin_perms.len(), 13);
    }

    #[test]
    fn user_without_roles_has_admin_by_default() {
        let manager = RBACManager::new();

        assert!(manager.is_admin_by_default("alice"));
        assert!(manager.has_permission("alice", Permission::ExecuteIntent));
        assert!(manager.has_permission("alice", Permission::ModifyLicense));
        assert!(manager.has_permission("alice", Permission::ApproveHighRisk));
    }

    #[test]
    fn assign_role_restricts_user_permissions() {
        let manager = RBACManager::new();

        manager.assign_role("bob", Role::Developer);

        assert!(!manager.is_admin_by_default("bob"));
        assert!(manager.has_permission("bob", Permission::ExecuteIntent));
        assert!(manager.has_permission("bob", Permission::GitWrite));
        assert!(!manager.has_permission("bob", Permission::ModifyLicense));
        assert!(!manager.has_permission("bob", Permission::ApproveHighRisk));
    }

    #[test]
    fn assign_multiple_roles_grants_union_of_permissions() {
        let manager = RBACManager::new();

        manager.assign_role("charlie", Role::CI);
        manager.assign_role("charlie", Role::ReadOnly);

        assert!(manager.has_permission("charlie", Permission::ExecuteIntent));
        assert!(manager.has_permission("charlie", Permission::GitWrite));
        assert!(manager.has_permission("charlie", Permission::AccessAuditLogs));
        assert!(!manager.has_permission("charlie", Permission::ModifyConfig));
    }

    #[test]
    fn remove_role_revokes_permissions() {
        let manager = RBACManager::new();

        manager.assign_role("dave", Role::Developer);
        assert!(manager.has_permission("dave", Permission::GitWrite));

        manager.remove_role("dave", Role::Developer);
        assert!(manager.is_admin_by_default("dave"));
        assert!(manager.has_permission("dave", Permission::GitWrite));
    }

    #[test]
    fn remove_nonexistent_role_is_noop() {
        let manager = RBACManager::new();

        manager.assign_role("eve", Role::Developer);
        manager.remove_role("eve", Role::CI);

        let roles = manager.get_user_roles("eve");
        assert_eq!(roles.len(), 1);
        assert!(roles.contains(&Role::Developer));
    }

    #[test]
    fn clear_user_roles_restores_admin_by_default() {
        let manager = RBACManager::new();

        manager.assign_role("frank", Role::ReadOnly);
        assert!(!manager.is_admin_by_default("frank"));

        manager.clear_user_roles("frank");
        assert!(manager.is_admin_by_default("frank"));
        assert!(manager.has_permission("frank", Permission::ModifyLicense));
    }

    #[test]
    fn clear_user_roles_for_unknown_user_is_noop() {
        let manager = RBACManager::new();

        manager.clear_user_roles("unknown");
        assert!(manager.is_admin_by_default("unknown"));
    }

    #[test]
    fn check_permission_succeeds_for_admin_by_default() {
        let manager = RBACManager::new();

        assert!(manager.check_permission("alice", Permission::ModifyLicense).is_ok());
    }

    #[test]
    fn check_permission_succeeds_for_granted_permission() {
        let manager = RBACManager::new();

        manager.assign_role("bob", Role::Developer);
        assert!(manager.check_permission("bob", Permission::GitWrite).is_ok());
    }

    #[test]
    fn check_permission_fails_for_denied_permission() {
        let manager = RBACManager::new();

        manager.assign_role("charlie", Role::ReadOnly);
        let result = manager.check_permission("charlie", Permission::ModifyLicense);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Permission denied"));
        assert!(err_msg.contains("charlie"));
        assert!(err_msg.contains("modify_license"));
    }

    #[test]
    fn get_user_roles_returns_empty_for_unknown_user() {
        let manager = RBACManager::new();

        let roles = manager.get_user_roles("unknown");
        assert!(roles.is_empty());
    }

    #[test]
    fn get_user_roles_returns_assigned_roles() {
        let manager = RBACManager::new();

        manager.assign_role("alice", Role::Developer);
        manager.assign_role("alice", Role::CI);

        let roles = manager.get_user_roles("alice");
        assert_eq!(roles.len(), 2);
        assert!(roles.contains(&Role::Developer));
        assert!(roles.contains(&Role::CI));
    }

    #[test]
    fn get_all_users_with_roles_returns_assigned_users() {
        let manager = RBACManager::new();

        manager.assign_role("alice", Role::Developer);
        manager.assign_role("bob", Role::CI);

        let users = manager.get_all_users_with_roles();
        assert_eq!(users.len(), 2);
        assert!(users.contains(&"alice".to_string()));
        assert!(users.contains(&"bob".to_string()));
    }

    #[test]
    fn user_count_returns_number_of_users_with_roles() {
        let manager = RBACManager::new();

        assert_eq!(manager.user_count(), 0);

        manager.assign_role("alice", Role::Developer);
        assert_eq!(manager.user_count(), 1);

        manager.assign_role("bob", Role::CI);
        assert_eq!(manager.user_count(), 2);

        manager.clear_user_roles("alice");
        assert_eq!(manager.user_count(), 1);
    }

    #[test]
    fn role_serialization_roundtrip() {
        let role = Role::Developer;
        let json = serde_json::to_string(&role).unwrap();
        assert_eq!(json, "\"developer\"");

        let deserialized: Role = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, role);
    }

    #[test]
    fn permission_serialization_roundtrip() {
        let perm = Permission::ExecuteIntent;
        let json = serde_json::to_string(&perm).unwrap();
        assert_eq!(json, "\"execute_intent\"");

        let deserialized: Permission = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, perm);
    }

    #[test]
    fn concurrent_access_is_thread_safe() {
        use std::thread;

        let manager = Arc::new(RBACManager::new());
        let mut handles = vec![];

        for i in 0..10 {
            let manager_clone = Arc::clone(&manager);
            let handle = thread::spawn(move || {
                let user = format!("user_{}", i);
                manager_clone.assign_role(&user, Role::Developer);
                assert!(manager_clone.has_permission(&user, Permission::GitWrite));
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert_eq!(manager.user_count(), 10);
    }
}
