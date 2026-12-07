"""Production tests for the SecurityAPI module."""
import pytest
from unittest.mock import Mock, MagicMock

from irvin.security import SecurityAPI
from irvin.exceptions import IrvinBaseError


@pytest.fixture
def mock_tools():
    """Creates a mock of the underlying Rust SecurityTools."""
    tools = MagicMock()
    tools.has_permission = Mock(return_value=True)
    tools.check_permission = Mock(return_value=True)
    tools.assign_role = Mock(return_value=True)
    tools.remove_role = Mock(return_value=True)
    tools.get_user_roles = Mock(return_value=["developer"])
    tools.get_role_permissions = Mock(return_value=["execute_swarm", "git_write"])
    tools.is_admin_by_default = Mock(return_value=False)
    return tools


@pytest.fixture
def security_api(mock_tools):
    """Initializes the SecurityAPI with mocked tools."""
    return SecurityAPI(mock_tools)


def test_has_permission_default_true(security_api, mock_tools):
    """Verifies that has_permission delegates correctly and returns the mock value."""
    result = security_api.has_permission("alice", "execute_swarm")

    assert result is True
    mock_tools.has_permission.assert_called_once_with("alice", "execute_swarm")


def test_check_permission_success(security_api, mock_tools):
    """Ensures check_permission returns true when the user has the required access."""
    result = security_api.check_permission("bob", "git_write")

    assert result is True
    mock_tools.check_permission.assert_called_once_with("bob", "git_write")


def test_check_permission_raises_error(security_api, mock_tools):
    """Validates that check_permission propagates exceptions from the Rust layer."""
    mock_tools.check_permission.side_effect = IrvinBaseError("Access denied")

    with pytest.raises(IrvinBaseError, match="Access denied"):
        security_api.check_permission("charlie", "modify_license")


def test_assign_role(security_api, mock_tools):
    """Confirms that assigning a role delegates the exact user and role strings."""
    result = security_api.assign_role("dave", "readonly")

    assert result is True
    mock_tools.assign_role.assert_called_once_with("dave", "readonly")


def test_remove_role(security_api, mock_tools):
    """Checks that removing a role calls the underlying tool correctly."""
    result = security_api.remove_role("eve", "developer")

    assert result is True
    mock_tools.remove_role.assert_called_once_with("eve", "developer")


def test_get_user_roles(security_api, mock_tools):
    """Verifies that fetching user roles returns the list provided by the backend."""
    mock_tools.get_user_roles.return_value = ["admin", "developer"]

    roles = security_api.get_user_roles("frank")

    assert roles == ["admin", "developer"]
    mock_tools.get_user_roles.assert_called_once_with("frank")


def test_get_user_roles_empty(security_api, mock_tools):
    """Ensures an empty list is returned for users with no explicit roles."""
    mock_tools.get_user_roles.return_value = []

    roles = security_api.get_user_roles("grace")

    assert roles == []


def test_get_role_permissions(security_api, mock_tools):
    """Validates that role permissions are retrieved and returned as a list."""
    mock_tools.get_role_permissions.return_value = ["execute_swarm", "execute_loop"]

    permissions = security_api.get_role_permissions("ci")

    assert permissions == ["execute_swarm", "execute_loop"]
    mock_tools.get_role_permissions.assert_called_once_with("ci")


def test_is_admin_by_default_true(security_api, mock_tools):
    """Checks the admin-by-default flag for a user with no assigned roles."""
    mock_tools.is_admin_by_default.return_value = True

    is_admin = security_api.is_admin_by_default("heidi")

    assert is_admin is True
    mock_tools.is_admin_by_default.assert_called_once_with("heidi")


def test_is_admin_by_default_false(security_api, mock_tools):
    """Ensures the flag is false when the user has explicit roles."""
    mock_tools.is_admin_by_default.return_value = False

    is_admin = security_api.is_admin_by_default("ivan")

    assert is_admin is False


def test_slots_optimization(security_api):
    """Confirms that the class uses __slots__ to optimize memory footprint."""
    assert hasattr(SecurityAPI, "__slots__")
    with pytest.raises(AttributeError):
        security_api.arbitrary_attribute = "should fail"
