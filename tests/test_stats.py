"""Production tests for the StatsAPI module."""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from irvin.stats import StatsAPI


@pytest.fixture
def mock_tools():
    """Creates a mock of the underlying Rust StatsTools."""
    tools = MagicMock()
    tools.get_summary = AsyncMock(return_value=json.dumps({
        "total_llm_calls": 142,
        "successful_llm_calls": 138,
        "total_input_tokens": 1_250_000,
        "total_output_tokens": 340_000,
        "total_tokens_saved": 87_500,
        "avg_compression_ratio": 0.72,
        "total_tasks": 45,
        "successful_tasks": 41,
        "total_cost_usd": 3.47,
        "avg_latency_ms": 1820.5,
        "total_cache_hit_tokens": 210_000,
        "total_web_searches": 12,
        "total_web_search_cost": 0.06,
    }))
    tools.get_aggregate = AsyncMock(return_value=87_500)
    tools.get_llm_calls = AsyncMock(return_value=json.dumps([
        {
            "id": 1,
            "timestamp": 1730500000,
            "provider": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "prompt_tokens": 4200,
            "completion_tokens": 850,
            "duration_ms": 2100,
            "cost_usd": 0.0312,
            "command": "edit",
            "session_id": "sess_abc123",
            "success": True,
            "cache_hit_tokens": 1200,
            "cache_write_tokens": 0,
            "web_search_calls": 0,
            "web_search_cost": 0.0,
        },
        {
            "id": 2,
            "timestamp": 1730499500,
            "provider": "openai",
            "model": "gpt-4o",
            "prompt_tokens": 3100,
            "completion_tokens": 620,
            "duration_ms": 1540,
            "cost_usd": 0.0198,
            "command": "swarm",
            "session_id": "sess_def456",
            "success": True,
            "cache_hit_tokens": 0,
            "cache_write_tokens": 500,
            "web_search_calls": 2,
            "web_search_cost": 0.01,
        },
    ]))
    tools.reset = AsyncMock(return_value=True)
    return tools


@pytest.fixture
def stats_api(mock_tools):
    """Initializes the StatsAPI with mocked tools."""
    return StatsAPI(mock_tools)


@pytest.mark.asyncio
async def test_get_summary_parses_json_string(stats_api, mock_tools):
    """Verifies that get_summary parses a JSON string from the FFI layer."""
    result = await stats_api.get_summary()

    assert isinstance(result, dict)
    assert result["total_llm_calls"] == 142
    assert result["successful_llm_calls"] == 138
    assert result["total_tokens_saved"] == 87_500
    assert abs(result["avg_compression_ratio"] - 0.72) < 0.001
    assert abs(result["total_cost_usd"] - 3.47) < 0.001
    mock_tools.get_summary.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_summary_handles_dict_passthrough(stats_api, mock_tools):
    """Ensures get_summary returns a dict directly when FFI does not serialize."""
    raw_dict = {"total_llm_calls": 5, "total_cost_usd": 0.01}
    mock_tools.get_summary = AsyncMock(return_value=raw_dict)

    result = await stats_api.get_summary()

    assert result is raw_dict


@pytest.mark.asyncio
async def test_get_aggregate_returns_integer(stats_api, mock_tools):
    """Confirms that get_aggregate delegates the key and returns the counter."""
    result = await stats_api.get_aggregate("tokens_saved")

    assert result == 87_500
    assert isinstance(result, int)
    mock_tools.get_aggregate.assert_awaited_once_with("tokens_saved")


@pytest.mark.asyncio
async def test_get_aggregate_different_keys(stats_api, mock_tools):
    """Validates that different aggregate keys are forwarded correctly."""
    mock_tools.get_aggregate = AsyncMock(return_value=12)

    result = await stats_api.get_aggregate("skills_learned")

    assert result == 12
    mock_tools.get_aggregate.assert_awaited_once_with("skills_learned")


@pytest.mark.asyncio
async def test_get_aggregate_rejects_empty_key(stats_api):
    """Ensures empty keys are rejected before reaching the FFI layer."""
    with pytest.raises(ValueError, match="cannot be empty"):
        await stats_api.get_aggregate("")

    with pytest.raises(ValueError, match="cannot be empty"):
        await stats_api.get_aggregate("   ")


@pytest.mark.asyncio
async def test_get_llm_calls_parses_json_list(stats_api, mock_tools):
    """Verifies that get_llm_calls parses a JSON string into a list of dicts."""
    result = await stats_api.get_llm_calls()

    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["provider"] == "anthropic"
    assert result[0]["model"] == "claude-sonnet-4-20250514"
    assert result[1]["provider"] == "openai"
    assert result[1]["web_search_calls"] == 2
    mock_tools.get_llm_calls.assert_awaited_once_with(50, 0)


@pytest.mark.asyncio
async def test_get_llm_calls_with_custom_pagination(stats_api, mock_tools):
    """Confirms that limit and offset are forwarded to the FFI layer."""
    mock_tools.get_llm_calls = AsyncMock(return_value="[]")

    result = await stats_api.get_llm_calls(limit=10, offset=20)

    assert result == []
    mock_tools.get_llm_calls.assert_awaited_once_with(10, 20)


@pytest.mark.asyncio
async def test_get_llm_calls_default_pagination(stats_api, mock_tools):
    """Validates that None values resolve to the documented defaults."""
    mock_tools.get_llm_calls = AsyncMock(return_value="[]")

    await stats_api.get_llm_calls(limit=None, offset=None)

    mock_tools.get_llm_calls.assert_awaited_once_with(50, 0)


@pytest.mark.asyncio
async def test_get_llm_calls_rejects_invalid_limit(stats_api):
    """Ensures limit below 1 is rejected before reaching the FFI layer."""
    with pytest.raises(ValueError, match="limit must be at least 1"):
        await stats_api.get_llm_calls(limit=0)

    with pytest.raises(ValueError, match="limit must be at least 1"):
        await stats_api.get_llm_calls(limit=-5)


@pytest.mark.asyncio
async def test_get_llm_calls_rejects_negative_offset(stats_api):
    """Ensures negative offset is rejected before reaching the FFI layer."""
    with pytest.raises(ValueError, match="offset cannot be negative"):
        await stats_api.get_llm_calls(offset=-1)


@pytest.mark.asyncio
async def test_get_llm_calls_handles_empty_result(stats_api, mock_tools):
    """Validates that an empty JSON array is parsed correctly."""
    mock_tools.get_llm_calls = AsyncMock(return_value="[]")

    result = await stats_api.get_llm_calls()

    assert result == []
    assert isinstance(result, list)


@pytest.mark.asyncio
async def test_get_llm_calls_handles_list_passthrough(stats_api, mock_tools):
    """Ensures a pre-parsed list from FFI is returned without re-parsing."""
    raw_list = [{"id": 1, "provider": "test"}]
    mock_tools.get_llm_calls = AsyncMock(return_value=raw_list)

    result = await stats_api.get_llm_calls()

    assert result is raw_list


@pytest.mark.asyncio
async def test_get_llm_calls_handles_non_list_response(stats_api, mock_tools):
    """Validates graceful handling when FFI returns an unexpected type."""
    mock_tools.get_llm_calls = AsyncMock(return_value='{"error": "no data"}')

    result = await stats_api.get_llm_calls()

    assert result == []


@pytest.mark.asyncio
async def test_reset_returns_true(stats_api, mock_tools):
    """Confirms that reset delegates to the FFI layer and returns success."""
    result = await stats_api.reset()

    assert result is True
    mock_tools.reset.assert_awaited_once()


@pytest.mark.asyncio
async def test_reset_returns_false_on_failure(stats_api, mock_tools):
    """Validates that reset propagates failure from the FFI layer."""
    mock_tools.reset = AsyncMock(return_value=False)

    result = await stats_api.reset()

    assert result is False


def test_slots_optimization(stats_api):
    """Confirms that the class uses __slots__ to optimize memory footprint."""
    assert hasattr(StatsAPI, "__slots__")
    with pytest.raises(AttributeError):
        stats_api.arbitrary_attribute = "should fail"


def test_slots_prevents_dict_creation(stats_api):
    """Ensures no __dict__ is allocated per instance thanks to __slots__."""
    assert not hasattr(stats_api, "__dict__")