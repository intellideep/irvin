"""Internal JSON parsing utilities for the Irvin SDK."""
from __future__ import annotations

import json
from typing import Any, Union

from .exceptions import IrvinInternalError


def safe_json_parse(raw: Union[str, dict, list, Any], context: str = "response") -> Any:
    """Safely parse a JSON string or return the value unchanged.

    The Rust FFI may return either a JSON-encoded string or an already-parsed
    Python object depending on the serialization path. This helper normalizes
    both cases into native Python types and raises IrvinInternalError with
    contextual information when parsing fails.
    """
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        preview = raw[:200] if len(raw) > 200 else raw
        raise IrvinInternalError(
            f"Failed to parse {context}: {error}. Raw JSON: {preview}"
        ) from error


def safe_json_dict(raw: Union[str, dict, Any], context: str = "response") -> dict[str, Any]:
    """Return a dictionary from an FFI payload of any shape.

    Dictionary payloads pass through untouched, valid JSON strings are parsed,
    non-dictionary results and non-string values are wrapped under a raw key,
    and malformed JSON raises IrvinInternalError with a truncated preview of
    the offending payload.
    """
    parsed = safe_json_parse(raw, context=context)
    if isinstance(parsed, dict):
        return parsed
    return {"raw": parsed}


def lenient_json_dict(raw: Union[str, dict, Any], context: str = "payload") -> dict[str, Any]:
    """Normalize a JSON string, dict, or fallback value into a dictionary.

    Used by the pure data types in types.py, which must never raise during
    deserialization because higher level APIs perform their own validation.
    A malformed JSON string degrades to wrapping the original text under a
    value key instead of raising, unlike safe_json_dict which surfaces
    IrvinInternalError. This ValueError-free behavior is intentional and
    keeps DTO parsing total.
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"value": raw}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    return {"value": raw}
