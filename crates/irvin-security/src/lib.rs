//! Role-based access control system for Irvin operations.
//!
//! This crate provides a flexible RBAC implementation that follows an "admin by default"
//! security model. All users operate with full administrative privileges unless explicit
//! roles are assigned. This design choice prioritizes developer experience in single-user
//! scenarios while enabling strict access control in multi-user deployments.
//!
//! The security model is built around three core concepts: roles define permission sets,
//! permissions represent granular operations, and the RBACManager coordinates role
//! assignments and permission checks. The default configuration grants Admin role to all
//! users, which includes every available permission. Assigning any role to a user
//! immediately restricts their access to only the permissions granted by their assigned
//! roles.
//!
//! Integration with the broader Irvin ecosystem is straightforward. The RBACManager is
//! designed to be instantiated once and shared across subsystems that need to enforce
//! access control. It integrates naturally with the engine's initialization flow and can
//! be queried synchronously from any async context without blocking.
//!
//! The permission system is intentionally granular to support fine-grained access control
//! policies. Permissions are grouped into logical categories: execution permissions
//! control which operations can run (ExecuteIntent, ExecuteHealer, ExecuteSwarm,
//! ExecuteLoop, ExecutePlan), modification permissions control what can be changed
//! (ModifyGuardianRules, DeleteGuardianRules, ModifyConfig, ModifyLicense), access
//! permissions control what can be read (AccessAuditLogs), and write permissions control
//! filesystem and git operations (GitWrite, FileWrite). The ApproveHighRisk permission
//! is reserved for operations that require explicit human oversight.

pub mod rbac;

pub use rbac::{Permission, RBACManager, Role};
