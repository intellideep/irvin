"""Python API for usage statistics and telemetry tracking."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from ._json import safe_json_parse as _safe_json_parse

if TYPE_CHECKING:
    from irvin.irvin_core import StatsTools


class StatsAPI:
    """Usage statistics and telemetry tracking with LLM call history.

    The stats subsystem records every LLM invocation, compression operation,
    skill synthesis, and task resolution across the engine lifetime. Data is
    persisted in SQLite through the UnifiedStatsManager and survives engine
    restarts.

    Aggregate counters track cumulative values for tokens saved, skills
    learned, tasks resolved, active sessions, fallbacks triggered, and
    premium requests used. The summary endpoint combines these with LLM
    call metrics into a single snapshot.

    Call history is stored with full detail including provider, model, token
    counts, latency, cost, cache hit and write tokens, and web search usage.
    Pagination is supported through limit and offset parameters.

    The reset operation clears all counters and call history. It is
    irreversible and should be used only for testing or when starting a
    fresh measurement period.
    """

    __slots__ = ("_tools",)

    def __init__(self, stats_tools: StatsTools) -> None:
        self._tools = stats_tools

    async def get_summary(self) -> dict[str, Any]:
        """Return an aggregated snapshot of all usage statistics.

        The returned dictionary contains total_llm_calls, successful_llm_calls,
        total_input_tokens, total_output_tokens, total_tokens_saved,
        avg_compression_ratio, total_tasks, successful_tasks, total_cost_usd,
        avg_latency_ms, total_cache_hit_tokens, total_web_searches, and
        total_web_search_cost.
        """
        result = await self._tools.get_summary()
        return _safe_json_parse(result, context="stats summary")

    async def get_aggregate(self, key: str) -> int:
        """Return the current value of a named aggregate counter.

        Valid keys are tokens_saved, skills_learned, tasks_resolved,
        active_sessions, fallbacks_triggered, and premium_requests_used.
        Returns zero when the key has never been incremented.
        """
        if not key or not key.strip():
            raise ValueError("aggregate key cannot be empty")
        return await self._tools.get_aggregate(key)

    async def get_llm_calls(
        self,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Return paginated LLM call history ordered by timestamp descending.

        Each record contains id, timestamp, provider, model, prompt_tokens,
        completion_tokens, duration_ms, cost_usd, command, session_id,
        success, cache_hit_tokens, cache_write_tokens, web_search_calls,
        and web_search_cost.

        The limit parameter defaults to 50 when omitted. The offset parameter
        defaults to zero and is used for pagination through large histories.
        """
        effective_limit = limit if limit is not None else 50
        effective_offset = offset if offset is not None else 0

        if effective_limit < 1:
            raise ValueError("limit must be at least 1")
        if effective_offset < 0:
            raise ValueError("offset cannot be negative")

        result = await self._tools.get_llm_calls(effective_limit, effective_offset)
        parsed = _safe_json_parse(result, context="llm calls")
        if isinstance(parsed, list):
            return parsed
        return []

    async def reset(self) -> bool:
        """Clear all usage statistics and call history.

        This operation is irreversible. All aggregate counters are set to
        zero and the LLM call and compression history tables are emptied.
        Returns true on success.
        """
        return await self._tools.reset()
