"""Engine lifecycle management and configuration resolution.

This module is the single entry point for creating an initialized Irvin
engine from Python. It implements a four-level configuration precedence
chain that runs on every call to create_engine: explicit keyword
arguments win first, then values from the workspace .irvin.json file,
then process environment variables, and finally built-in defaults. Every
filesystem path is resolved to its absolute canonical form before it
reaches the Rust boundary, so the engine never has to deal with relative
paths or symlinks.

The module also exposes a small set of pure helper functions used by the
CLI and the test suite. find_workspace walks up the directory tree
looking for a .irvin.json marker. load_workspace_config reads that file
and tolerates missing or malformed JSON so callers never need defensive
guards. The private helpers _env_bool, _load_env_subsystems and
_resolve_config encode the precedence rules in a single place.

Process-scoped settings that the Rust runtime reads directly from the
environment and that cannot be overridden through create_engine include
IRVIN_MODELS_URL, IRVIN_TELEMETRY_PORT, IRVIN_OTLP_ENDPOINT,
IRVIN_OTLP_PROTOCOL, IRVIN_LOG_LEVEL, IRVIN_LOG_FORMAT and
IRVIN_PROXY_URL. LLM provider selection and API keys belong to the Agent
constructor rather than the engine, so they are intentionally absent
from this module.
"""
from __future__ import annotations

import json as _json
import os
from pathlib import Path
from typing import Any, Optional

from . import IrvinEnginePy


def find_workspace(start: Optional[str] = None) -> Path:
    """Walk up from the start directory until a .irvin.json file is found.

    When start is omitted the current working directory is used. The
    search checks the start directory itself and every parent up to the
    filesystem root. If no configuration file exists anywhere in that
    chain, the resolved start directory is returned as a fallback so
    callers always get a valid absolute path.
    """
    initial = Path(start or os.getcwd()).resolve()

    for candidate in [initial, *initial.parents]:
        config_file = candidate / ".irvin.json"
        if config_file.exists() and config_file.is_file():
            return candidate

    return initial


def load_workspace_config(workspace: Path) -> dict[str, Any]:
    """Read .irvin.json from the workspace directory as a dictionary.

    Returns an empty dictionary when the file is missing, is not a
    regular file, or contains invalid JSON. This contract lets callers
    treat the result uniformly without guarding against absent
    configuration.
    """
    config_path = workspace / ".irvin.json"

    if not config_path.exists() or not config_path.is_file():
        return {}

    try:
        content = config_path.read_text(encoding="utf-8")
        return _json.loads(content)
    except (_json.JSONDecodeError, OSError):
        return {}


def _env_bool(name: str, default: bool) -> bool:
    """Return the truthiness of an environment variable.

    Values of 1, true, yes or on in any case count as true and
    everything else counts as false. An unset or blank variable yields
    the default so callers can pass a safe fallback without extra logic.
    """
    value = os.environ.get(name)
    if not value or not value.strip():
        return default

    return value.strip().lower() in ("1", "true", "yes", "on")


def _load_env_subsystems() -> Optional[dict[str, Any]]:
    """Load subsystem settings from the IRVIN_SUBSYSTEMS_CONFIG variable.

    Returns None when the variable is unset or blank. Raises ValueError
    with the original json.JSONDecodeError chained as cause when the
    variable holds malformed JSON, so the caller sees both the context
    message and the parser details in a single traceback.
    """
    raw = os.environ.get("IRVIN_SUBSYSTEMS_CONFIG")

    if not raw or not raw.strip():
        return None

    try:
        return _json.loads(raw)
    except _json.JSONDecodeError as error:
        raise ValueError(
            f"IRVIN_SUBSYSTEMS_CONFIG contains invalid JSON: {error}"
        ) from error


def _resolve_config(
    explicit: Optional[Any],
    config_key: str,
    config: dict[str, Any],
    env_name: Optional[str] = None,
    env_default: Optional[Any] = None,
    fallback: Optional[Any] = None,
) -> Any:
    """Resolve one configuration value through the precedence chain.

    The explicit argument wins first. When it is None the workspace
    configuration dictionary is checked under config_key. When that also
    misses and env_name is provided, the corresponding environment
    variable is read: if env_default is a bool the variable is parsed
    with _env_bool, otherwise its raw string value is returned when
    non-empty. The fallback is the last resort when every other source
    misses.
    """
    if explicit is not None:
        return explicit

    config_value = config.get(config_key)
    if config_value is not None:
        return config_value

    if env_name is not None:
        if isinstance(env_default, bool):
            return _env_bool(env_name, env_default)
        env_value = os.environ.get(env_name)
        if env_value:
            return env_value

    return fallback


async def create_engine(
    workspace_path: Optional[str] = None,
    models_path: Optional[str] = None,
    repo_path: Optional[str] = None,
    redis_url: Optional[str] = None,
    workspace_id: Optional[str] = None,
    enable_lsp: Optional[bool] = None,
    sandbox_disabled: Optional[bool] = None,
    session_budget_usd: Optional[float] = None,
    subsystems: Optional[dict[str, Any]] = None,
) -> IrvinEnginePy:
    """Create and initialize an Irvin engine instance.

    Configuration comes from several sources with a strict precedence:
    explicit arguments first, then the workspace .irvin.json file, then
    environment variables, and finally built-in defaults. The workspace
    is located by searching for .irvin.json from the given path or the
    current directory, and every path is resolved to an absolute form
    before it reaches the engine.

    The session_budget_usd parameter, when provided, must be a positive
    number. A non-positive value raises ValueError with the offending
    amount included in the message so misconfigurations are immediately
    visible in logs and tracebacks.

    Returns an initialized IrvinEnginePy ready for use. Errors from the
    underlying Rust engine propagate as-is so callers can catch specific
    Irvin exception types from the irvin.exceptions module.
    """
    if session_budget_usd is not None and session_budget_usd <= 0:
        raise ValueError(
            f"session_budget_usd must be a positive amount, got {session_budget_usd}"
        )

    workspace = Path(
        workspace_path or os.environ.get("IRVIN_WORKSPACE_PATH") or find_workspace()
    ).resolve()

    config = load_workspace_config(workspace)

    models_dir = _resolve_config(
        models_path,
        "models_path",
        config,
        "IRVIN_MODELS_PATH",
        fallback=str(Path.home() / ".irvin" / "models"),
    )

    repo_dir = _resolve_config(
        repo_path,
        "original_path",
        config,
        "IRVIN_PROJECT_PATH",
        fallback=str(workspace),
    )

    redis = _resolve_config(
        redis_url,
        "redis_url",
        config,
        "IRVIN_REDIS_URL",
        fallback="memory://",
    )

    ws_id = workspace_id or config.get("workspace_id")

    lsp_enabled = _resolve_config(
        enable_lsp,
        "enable_lsp",
        config,
        "IRVIN_ENABLE_LSP",
        env_default=True,
        fallback=True,
    )

    sandbox_off = _resolve_config(
        sandbox_disabled,
        "sandbox_disabled",
        config,
        "IRVIN_SANDBOX_DISABLED",
        env_default=False,
        fallback=False,
    )

    effective_subsystems = (
        subsystems
        or config.get("subsystems")
        or _load_env_subsystems()
    )

    effective_budget = (
        session_budget_usd
        if session_budget_usd is not None
        else config.get("session_budget_usd")
    )

    session_config: dict[str, Any] = {
        "workspace_path": str(workspace),
        "models_path": str(models_dir),
        "repo_path": str(repo_dir),
        "redis_url": redis,
        "enable_lsp": lsp_enabled,
        "sandbox_disabled": sandbox_off,
    }

    if ws_id:
        session_config["workspace_id"] = ws_id

    if effective_subsystems:
        session_config["subsystems"] = effective_subsystems

    if effective_budget is not None:
        session_config["session_budget_usd"] = effective_budget

    return await IrvinEnginePy.create(_json.dumps(session_config))
