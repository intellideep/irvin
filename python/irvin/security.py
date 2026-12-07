"""Python API for role-based access control with admin-by-default semantics."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from irvin.irvin_core import SecurityTools


class SecurityAPI:
    """Role-based access control with admin-by-default semantics.

    Users without explicit roles operate with full admin privileges.
    Assigning roles restricts access to specific permissions defined by those roles.
    Example usage involves creating a session and calling has_permission to verify
    access. By default, any user without assigned roles will pass permission checks.
    To restrict a user, assign them a specific role like readonly using assign_role.
    """

    __slots__ = ("_tools",)

    def __init__(self, security_tools: SecurityTools) -> None:
        self._tools = security_tools

    def has_permission(self, user: str, permission: str) -> bool:
        """Checks if a user has a specific permission.

        Returns true by default for users without assigned roles. The permission
        argument should match the internal permission names such as execute_swarm
        or git_write.
        """
        return self._tools.has_permission(user, permission)

    def check_permission(self, user: str, permission: str) -> bool:
        """Verifies a permission and raises an error if the user lacks it.

        This is useful for failing fast in execution flows where a specific
        permission is strictly required.
        """
        return self._tools.check_permission(user, permission)

    def assign_role(self, user: str, role: str) -> bool:
        """Assigns a role to a user, restricting their permissions.

        Valid roles include admin, developer, ci, and readonly. Returns true
        on successful assignment.
        """
        return self._tools.assign_role(user, role)

    def remove_role(self, user: str, role: str) -> bool:
        """Removes a specific role from a user.

        If all roles are removed, the user reverts to the default admin behavior.
        Returns true on successful removal.
        """
        return self._tools.remove_role(user, role)

    def get_user_roles(self, user: str) -> list[str]:
        """Retrieves all roles currently assigned to a user.

        Returns an empty list if the user has no explicit roles and is operating
        with default admin privileges.
        """
        return self._tools.get_user_roles(user)

    def get_role_permissions(self, role: str) -> list[str]:
        """Lists all permissions granted by a specific role.

        This is useful for inspecting what access a role provides before
        assigning it to a user.
        """
        return self._tools.get_role_permissions(role)

    def is_admin_by_default(self, user: str) -> bool:
        """Determines if a user is operating with default admin privileges.

        This returns true when the user has no explicit roles assigned.
        """
        return self._tools.is_admin_by_default(user)
