"""Global configuration and fixtures for Irvin API tests."""
import sys
from pathlib import Path
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

def pytest_configure(config: pytest.Config) -> None:
    """Configure the asyncio event loop policy for cross-platform support.

    On Windows, the default SelectorEventLoop cannot handle certain socket
    operations, so we switch to ProactorEventLoop. On Linux and macOS the
    default policy is already correct and we leave it untouched.

    This replaces the deprecated ``event_loop_policy`` fixture that was
    removed in pytest-asyncio 0.23+.
    """
    if sys.platform == "win32":
        import asyncio

        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
