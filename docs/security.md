# Security (RBAC)

The Security API enforces role-based access control. It uses an **admin-by-default** model. Users without explicit roles operate with full admin privileges. You assign roles to *restrict* access, not to grant it.

You use it to lock down CI/CD pipelines, restrict external contractors, or enforce read-only access for auditing tools.

## Quickstart

Open a session, check a default user, and restrict a service account. 

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # 1. Check a user with no roles (defaults to admin)
        is_admin = session.security.is_admin_by_default("dev-alice")
        print(f"Alice is admin by default: {is_admin}")

        # 2. Restrict a CI bot by assigning a readonly role
        session.security.assign_role("ci-bot", "readonly")

        # 3. Verify the restriction
        can_write = session.security.has_permission("ci-bot", "git_write")
        print(f"CI bot can write: {can_write}")

asyncio.run(main())
```

## The Admin-by-Default Model

Most RBAC systems deny access by default. Irvin does the opposite. 

If a user has zero explicit roles, `has_permission` returns `True` for every operation. This prevents single-user deployments and local development environments from being locked out by missing configuration.

> 🟡 **Warning:** In multi-tenant or automated environments, you must explicitly assign restrictive roles (like `readonly` or `ci`) to service accounts immediately upon creation. Do not rely on an empty role list to mean "no access".

## Managing Roles

Assign roles to restrict a user to a specific subset of permissions. Removing all roles reverts the user to full admin access.

### Assigning and removing roles

```python
async with irvin_session() as session:
    # Restrict a contractor to read-only access
    session.security.assign_role("contractor-joe", "readonly")
    
    # Promote them back to full access by removing the restriction
    session.security.remove_role("contractor-joe", "readonly")
```

### Inspecting roles and permissions

```python
async with irvin_session() as session:
    # See what roles a user currently holds
    roles = session.security.get_user_roles("ci-bot")
    print(f"Roles: {roles}")  # e.g., ['ci']
    
    # See exactly what a specific role allows
    perms = session.security.get_role_permissions("developer")
    print(f"Developer permissions: {perms}")
```

### Available roles

| Role | Purpose |
| :--- | :--- |
| `admin` | Full access to all engine subsystems and configuration. |
| `developer` | Standard access for human engineers (read, write, execute). |
| `ci` | Restricted access for automated pipelines (no interactive swarms). |
| `readonly` | Read-only access to code graph, search, and history. Blocks all mutations. |

## Checking Access

### Soft check (Returns boolean)

Use `has_permission` when you want to handle the denial gracefully in your own logic.

```python
async with irvin_session() as session:
    if session.security.has_permission("dev-alice", "execute_swarm"):
        await run_swarm()
    else:
        print("Swarm execution denied.")
```

### Hard check (Raises error)

Use `check_permission` as a guard at the very top of an API endpoint or CLI command. It fails fast and raises an exception if the user lacks the permission.

```python
async with irvin_session() as session:
    # Raises an error immediately if denied
    session.security.check_permission("ci-bot", "git_write")
    
    # Safe to proceed with the write operation
    await session.git.commit("Automated CI fix")
```

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `Permission denied` (or similar RBAC error) | Called `check_permission` on a restricted user. | Catch the exception and return a 403 Forbidden to the caller, or assign the correct role. |
| `Invalid role name` | Passed a string other than `admin`, `developer`, `ci`, or `readonly`. | Check your spelling and use one of the predefined role constants. |
| `ValueError` | Passed an empty string to a permission or role check. | Ensure the user ID, permission name, and role are valid, non-empty strings. |

## Full Reference

```python
class SecurityAPI:
    def has_permission(self, user: str, permission: str) -> bool: ...
    def check_permission(self, user: str, permission: str) -> bool: ...
    def assign_role(self, user: str, role: str) -> bool: ...
    def remove_role(self, user: str, role: str) -> bool: ...
    def get_user_roles(self, user: str) -> list[str]: ...
    def get_role_permissions(self, role: str) -> list[str]: ...
    def is_admin_by_default(self, user: str) -> bool: ...
```

## Production Checklist

Before deploying Irvin in a shared or automated environment, verify these items:

* [ ] You explicitly assign `ci` or `readonly` roles to all automated service accounts and GitHub App bots.
* [ ] You use `check_permission` at the entry point of your webhooks and API routes to fail fast on unauthorized requests.
* [ ] You understand that deleting a user's last role grants them full admin privileges, rather than locking them out.
* [ ] You audit `get_user_roles` periodically to ensure no stale contractors retain `admin` or `developer` access.
* [ ] You map your internal identity provider (Okta, Auth0, GitHub Teams) to Irvin's predefined roles during session initialization.
* [ ] You remember that all Security API methods are synchronous and do not require `await`.

## What to read next

* [Guardian API](guardian.md): Enforce code-level security rules (regex and AST) that run alongside these user-level RBAC checks.
* [GitHub API](github.md): See how the GitHub App bot identity interacts with the security subsystem when opening pull requests.
* [Stats API](stats.md): Track which users or service accounts are consuming the most LLM tokens and premium requests.
