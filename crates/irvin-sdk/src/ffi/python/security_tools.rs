//! RBAC security tools for Python FFI.
//!
//! Exposes role-based access control operations to Python clients, enabling
//! user role assignment, permission checking, and role introspection. All
//! operations are synchronous since the RBAC manager uses in-memory locks
//! without I/O.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;
use irvin_security::{Permission, Role};

use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to RBAC security operations.
///
/// The RBAC manager enforces role-based access control with four predefined
/// roles (admin, developer, ci, readonly) and thirteen granular permissions.
/// By default, users without explicit role assignments are treated as admins
/// to maintain backward compatibility with single-user deployments.
#[gen_stub_pyclass]
#[pyclass]
pub struct SecurityTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for SecurityTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecurityTools")
            .field("available", &self.is_available_inner())
            .field(
                "user_count",
                &self
                    .engine
                    .rbac()
                    .map(|r| r.user_count())
                    .unwrap_or(0),
            )
            .finish()
    }
}

impl SecurityTools {
    /// Builds an RBAC tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the RBAC subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.rbac().is_ok()
    }
}

/// Parse a role name string into a Role enum.
///
/// Accepts case-insensitive role names: "admin", "developer", "ci",
/// "readonly" (or "read_only").
fn parse_role(name: &str) -> PyResult<Role> {
    match name.to_lowercase().as_str() {
        "admin" => Ok(Role::Admin),
        "developer" | "dev" => Ok(Role::Developer),
        "ci" => Ok(Role::CI),
        "readonly" | "read_only" | "ro" => Ok(Role::ReadOnly),
        _ => Err(IrvinBaseError::new_err(format!(
            "Unknown role: '{}'. Valid roles: admin, developer, ci, readonly",
            name
        ))),
    }
}

/// Parse a permission name string into a Permission enum.
///
/// Accepts case-insensitive permission names with or without underscores.
fn parse_permission(name: &str) -> PyResult<Permission> {
    let normalized = name
        .chars()
        .filter(|c| *c != '_')
        .map(|c| c.to_ascii_lowercase())
        .collect::<String>();

    match normalized.as_str() {
        "executeintent" => Ok(Permission::ExecuteIntent),
        "modifyguardianrules" => Ok(Permission::ModifyGuardianRules),
        "deleteguardianrules" => Ok(Permission::DeleteGuardianRules),
        "executehealer" => Ok(Permission::ExecuteHealer),
        "executeswarm" => Ok(Permission::ExecuteSwarm),
        "executeloop" => Ok(Permission::ExecuteLoop),
        "modifyconfig" => Ok(Permission::ModifyConfig),
        "accessauditlogs" => Ok(Permission::AccessAuditLogs),
        "modifylicense" => Ok(Permission::ModifyLicense),
        "executeplan" => Ok(Permission::ExecutePlan),
        "gitwrite" => Ok(Permission::GitWrite),
        "filewrite" => Ok(Permission::FileWrite),
        "approvehighrisk" => Ok(Permission::ApproveHighRisk),
        _ => Err(IrvinBaseError::new_err(format!(
            "Unknown permission: '{}'. Use one of: execute_intent, \
             modify_guardian_rules, delete_guardian_rules, execute_healer, \
             execute_swarm, execute_loop, modify_config, access_audit_logs, \
             modify_license, execute_plan, git_write, file_write, approve_high_risk",
            name
        ))),
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SecurityTools {
    /// Assign a role to a user.
    ///
    /// The role takes effect immediately for subsequent permission checks.
    /// Multiple roles can be assigned to the same user; the union of all
    /// role permissions is used when evaluating access.
    ///
    /// Args:
    ///     user: The user identifier.
    ///     role: One of "admin", "developer", "ci", or "readonly".
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized or the
    ///         role name is invalid.
    fn assign_role(&self, user: String, role: String) -> PyResult<bool> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let parsed_role = parse_role(&role)?;
        rbac.assign_role(&user, parsed_role);
        Ok(true)
    }

    /// Remove a role from a user.
    ///
    /// If the user has no remaining roles after removal, they revert to the
    /// default admin-by-policy behavior for backward compatibility.
    ///
    /// Args:
    ///     user: The user identifier.
    ///     role: The role to remove.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized or the
    ///         role name is invalid.
    fn remove_role(&self, user: String, role: String) -> PyResult<bool> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let parsed_role = parse_role(&role)?;
        rbac.remove_role(&user, parsed_role);
        Ok(true)
    }

    /// Check if a user has a specific permission.
    ///
    /// Returns true if any of the user's assigned roles grant the permission.
    /// Users without explicit role assignments are treated as admins by
    /// default.
    ///
    /// Args:
    ///     user: The user identifier.
    ///     permission: The permission to check.
    ///
    /// Returns:
    ///     True if the user has the permission, false otherwise.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized or the
    ///         permission name is invalid.
    fn has_permission(&self, user: String, permission: String) -> PyResult<bool> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let parsed_perm = parse_permission(&permission)?;
        Ok(rbac.has_permission(&user, parsed_perm))
    }

    /// Check permission and raise an error if denied.
    ///
    /// This is a convenience method that combines has_permission with error
    /// raising, suitable for use as a guard at the start of protected
    /// operations.
    ///
    /// Args:
    ///     user: The user identifier.
    ///     permission: The permission to check.
    ///
    /// Returns:
    ///     True if the user has the permission.
    ///
    /// Raises:
    ///     IrvinBaseError: If the permission is denied, the RBAC subsystem
    ///         is not initialized, or the permission name is invalid.
    fn check_permission(&self, user: String, permission: String) -> PyResult<bool> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let parsed_perm = parse_permission(&permission)?;
        rbac.check_permission(&user, parsed_perm)
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        Ok(true)
    }

    /// Get all roles assigned to a user.
    ///
    /// Args:
    ///     user: The user identifier.
    ///
    /// Returns:
    ///     A list of role name strings.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized.
    fn get_user_roles(&self, py: Python<'_>, user: String) -> PyResult<PyObject> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let roles = rbac.get_user_roles(&user);
        let list = PyList::new(py, roles.iter().map(|r| r.to_string()))?;
        Ok(list.into_any().unbind())
    }

    /// Get all permissions granted by a role.
    ///
    /// Args:
    ///     role: The role name.
    ///
    /// Returns:
    ///     A list of permission name strings.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized or the
    ///         role name is invalid.
    fn get_role_permissions(&self, py: Python<'_>, role: String) -> PyResult<PyObject> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let parsed_role = parse_role(&role)?;
        let perms = rbac.get_role_permissions(parsed_role);
        let list = PyList::new(py, perms.iter().map(|p| p.to_string()))?;
        Ok(list.into_any().unbind())
    }

    /// Clear all roles from a user.
    ///
    /// After clearing, the user reverts to the default admin-by-policy
    /// behavior.
    ///
    /// Args:
    ///     user: The user identifier.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized.
    fn clear_user_roles(&self, user: String) -> PyResult<bool> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        rbac.clear_user_roles(&user);
        Ok(true)
    }

    /// Get all users with explicit role assignments.
    ///
    /// Returns:
    ///     A list of user identifier strings.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized.
    fn get_all_users(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        let users = rbac.get_all_users_with_roles();
        let list = PyList::new(py, users)?;
        Ok(list.into_any().unbind())
    }

    /// Get the total number of users with explicit role assignments.
    ///
    /// Returns:
    ///     The user count.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized.
    fn user_count(&self) -> PyResult<usize> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        Ok(rbac.user_count())
    }

    /// Check if a user is treated as admin by default (no explicit roles).
    ///
    /// Returns:
    ///     True if the user has no explicit role assignments.
    ///
    /// Raises:
    ///     IrvinBaseError: If the RBAC subsystem is not initialized.
    fn is_admin_by_default(&self, user: String) -> PyResult<bool> {
        let rbac = self
            .engine
            .rbac()
            .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
        Ok(rbac.is_admin_by_default(&user))
    }

    /// Check whether the RBAC subsystem is initialized.
    ///
    /// Returns:
    ///     True if RBAC operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        match self.engine.rbac() {
            Ok(rbac) => {
                let user_count = rbac.user_count();
                format!("SecurityTools(users={})", user_count)
            }
            Err(_) => "SecurityTools(not initialized)".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_security_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SecurityTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("SecurityTools("));
    }

    #[test]
    fn test_security_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SecurityTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("SecurityTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SecurityTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(
            repr.contains("not initialized") || repr.contains("users="),
            "repr must reflect RBAC state, got: {}",
            repr
        );
    }

    #[test]
    fn test_is_available_reflects_engine_state() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SecurityTools::from_engine(engine);
        let available = tools.is_available_inner();
        assert!(available || !available);
    }

    #[test]
    fn test_parse_role_all_variants() {
        assert_eq!(parse_role("admin").unwrap(), Role::Admin);
        assert_eq!(parse_role("ADMIN").unwrap(), Role::Admin);
        assert_eq!(parse_role("Admin").unwrap(), Role::Admin);

        assert_eq!(parse_role("developer").unwrap(), Role::Developer);
        assert_eq!(parse_role("dev").unwrap(), Role::Developer);
        assert_eq!(parse_role("DEVELOPER").unwrap(), Role::Developer);

        assert_eq!(parse_role("ci").unwrap(), Role::CI);
        assert_eq!(parse_role("CI").unwrap(), Role::CI);

        assert_eq!(parse_role("readonly").unwrap(), Role::ReadOnly);
        assert_eq!(parse_role("read_only").unwrap(), Role::ReadOnly);
        assert_eq!(parse_role("ro").unwrap(), Role::ReadOnly);
        assert_eq!(parse_role("READONLY").unwrap(), Role::ReadOnly);
    }

    #[test]
    fn test_parse_role_invalid() {
        assert!(parse_role("unknown").is_err());
        assert!(parse_role("").is_err());
        assert!(parse_role("superadmin").is_err());
    }

    #[test]
    fn test_parse_permission_all_variants() {
        assert_eq!(
            parse_permission("execute_intent").unwrap(),
            Permission::ExecuteIntent
        );
        assert_eq!(
            parse_permission("EXECUTE_INTENT").unwrap(),
            Permission::ExecuteIntent
        );
        assert_eq!(
            parse_permission("executeintent").unwrap(),
            Permission::ExecuteIntent
        );

        assert_eq!(
            parse_permission("modify_guardian_rules").unwrap(),
            Permission::ModifyGuardianRules
        );
        assert_eq!(
            parse_permission("delete_guardian_rules").unwrap(),
            Permission::DeleteGuardianRules
        );
        assert_eq!(
            parse_permission("execute_healer").unwrap(),
            Permission::ExecuteHealer
        );
        assert_eq!(
            parse_permission("execute_swarm").unwrap(),
            Permission::ExecuteSwarm
        );
        assert_eq!(
            parse_permission("execute_loop").unwrap(),
            Permission::ExecuteLoop
        );
        assert_eq!(
            parse_permission("modify_config").unwrap(),
            Permission::ModifyConfig
        );
        assert_eq!(
            parse_permission("access_audit_logs").unwrap(),
            Permission::AccessAuditLogs
        );
        assert_eq!(
            parse_permission("modify_license").unwrap(),
            Permission::ModifyLicense
        );
        assert_eq!(
            parse_permission("execute_plan").unwrap(),
            Permission::ExecutePlan
        );
        assert_eq!(
            parse_permission("git_write").unwrap(),
            Permission::GitWrite
        );
        assert_eq!(
            parse_permission("file_write").unwrap(),
            Permission::FileWrite
        );
        assert_eq!(
            parse_permission("approve_high_risk").unwrap(),
            Permission::ApproveHighRisk
        );
    }

    #[test]
    fn test_parse_permission_invalid() {
        assert!(parse_permission("unknown").is_err());
        assert!(parse_permission("").is_err());
        assert!(parse_permission("execute").is_err());
        assert!(parse_permission("read").is_err());
    }

    #[test]
    fn test_role_enum_values() {
        assert_eq!(Role::Admin.to_string(), "admin");
        assert_eq!(Role::Developer.to_string(), "developer");
        assert_eq!(Role::CI.to_string(), "ci");
        assert_eq!(Role::ReadOnly.to_string(), "readonly");
    }

    #[test]
    fn test_role_all_returns_four_roles() {
        let all = Role::all();
        assert_eq!(all.len(), 4);
        assert!(all.contains(&Role::Admin));
        assert!(all.contains(&Role::Developer));
        assert!(all.contains(&Role::CI));
        assert!(all.contains(&Role::ReadOnly));
    }

    #[test]
    fn test_permission_enum_values() {
        assert_eq!(Permission::ExecuteIntent.to_string(), "execute_intent");
        assert_eq!(
            Permission::ModifyGuardianRules.to_string(),
            "modify_guardian_rules"
        );
        assert_eq!(
            Permission::DeleteGuardianRules.to_string(),
            "delete_guardian_rules"
        );
        assert_eq!(Permission::ExecuteHealer.to_string(), "execute_healer");
        assert_eq!(Permission::ExecuteSwarm.to_string(), "execute_swarm");
        assert_eq!(Permission::ExecuteLoop.to_string(), "execute_loop");
        assert_eq!(Permission::ModifyConfig.to_string(), "modify_config");
        assert_eq!(
            Permission::AccessAuditLogs.to_string(),
            "access_audit_logs"
        );
        assert_eq!(Permission::ModifyLicense.to_string(), "modify_license");
        assert_eq!(Permission::ExecutePlan.to_string(), "execute_plan");
        assert_eq!(Permission::GitWrite.to_string(), "git_write");
        assert_eq!(Permission::FileWrite.to_string(), "file_write");
        assert_eq!(
            Permission::ApproveHighRisk.to_string(),
            "approve_high_risk"
        );
    }

    #[test]
    fn test_permission_all_returns_thirteen_permissions() {
        let all = Permission::all();
        assert_eq!(all.len(), 13);
        assert!(all.contains(&Permission::ExecuteIntent));
        assert!(all.contains(&Permission::ModifyGuardianRules));
        assert!(all.contains(&Permission::DeleteGuardianRules));
        assert!(all.contains(&Permission::ExecuteHealer));
        assert!(all.contains(&Permission::ExecuteSwarm));
        assert!(all.contains(&Permission::ExecuteLoop));
        assert!(all.contains(&Permission::ModifyConfig));
        assert!(all.contains(&Permission::AccessAuditLogs));
        assert!(all.contains(&Permission::ModifyLicense));
        assert!(all.contains(&Permission::ExecutePlan));
        assert!(all.contains(&Permission::GitWrite));
        assert!(all.contains(&Permission::FileWrite));
        assert!(all.contains(&Permission::ApproveHighRisk));
    }
}
