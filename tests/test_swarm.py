"""Production tests for the SwarmAPI module."""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, Mock
from irvin.swarm import (
    AgentSpec,
    JudgeSpec,
    SwarmAPI,
    _agent_spec_to_dict,
    _judge_spec_to_dict,
)
from irvin.exceptions import IrvinValidationError


class FakeAsyncJsonStream:
    """Lightweight stand-in for the Rust AsyncJsonStream PyO3 class."""
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)


@pytest.fixture
def mock_tools():
    """Creates a mock of the underlying Rust SwarmTools."""
    tools = MagicMock()
    tools.create_swarm = AsyncMock(return_value=json.dumps({
        "swarm_id": "swarm_abc12345", "status": "started", "goal": "refactor auth module",
    }))
    tools.create_swarm_with_agents = AsyncMock(return_value=json.dumps({
        "swarm_id": "swarm_def67890", "status": "started", "goal": "implement payment gateway",
    }))
    tools.get_status = AsyncMock(return_value=json.dumps({
        "swarm_id": "swarm_abc12345", "goal": "refactor auth module", "status": "completed",
        "max_agents": 3, "created_at": 1730500000, "completed_at": 1730500120, "report_json": None,
    }))
    tools.cancel = AsyncMock(return_value=json.dumps({
        "swarm_id": "swarm_abc12345", "cancelled": True,
    }))
    tools.events = AsyncMock(return_value=FakeAsyncJsonStream([
        json.dumps({"type": "started", "swarm_id": "swarm_abc12345", "goal": "test", "max_agents": 2}),
        json.dumps({"type": "agent_started", "swarm_id": "swarm_abc12345", "agent_id": "a1", "role": "backend"}),
        json.dumps({"type": "completed", "swarm_id": "swarm_abc12345", "report": {"success": True}}),
    ]))
    tools.pending_swarm_ids = Mock(return_value=["swarm_abc12345", "swarm_def67890"])
    tools.is_available = Mock(return_value=True)
    return tools


@pytest.fixture
def swarm_api(mock_tools):
    return SwarmAPI(mock_tools)


@pytest.mark.asyncio
async def test_orchestrate_with_agent_specs(swarm_api, mock_tools):
    agents = [
        AgentSpec(id="agent-1", role="backend", provider="openai", model="gpt-4o"),
        AgentSpec(id="agent-2", role="frontend", provider="anthropic", seeds=["React", "App"]),
    ]
    result = await swarm_api.orchestrate("implement feature X", agents)
    assert result["swarm_id"] == "swarm_def67890"
    assert result["status"] == "started"
    mock_tools.create_swarm_with_agents.assert_awaited_once()
    call_args = mock_tools.create_swarm_with_agents.call_args
    assert call_args[0][0] == "implement feature X"
    agents_json = json.loads(call_args[0][1])
    assert len(agents_json) == 2
    assert agents_json[0]["id"] == "agent-1"
    assert agents_json[0]["provider"] == "openai"
    assert agents_json[1]["seeds"] == ["React", "App"]
    assert call_args[0][2] is None


@pytest.mark.asyncio
async def test_orchestrate_with_dict_agents(swarm_api, mock_tools):
    agents = [{"id": "raw-agent", "role": "tests", "provider": "deepseek"}]
    result = await swarm_api.orchestrate("run tests", agents)
    assert result["swarm_id"] == "swarm_def67890"
    call_args = mock_tools.create_swarm_with_agents.call_args
    agents_json = json.loads(call_args[0][1])
    assert agents_json[0]["id"] == "raw-agent"
    assert agents_json[0]["provider"] == "deepseek"


@pytest.mark.asyncio
async def test_orchestrate_with_judge(swarm_api, mock_tools):
    agents = [AgentSpec(id="a1", role="backend", provider="openai")]
    judge = JudgeSpec(provider="anthropic", max_rounds=5, top_k_for_refinement=3)
    result = await swarm_api.orchestrate("complex refactor", agents, judge=judge)
    assert result["swarm_id"] == "swarm_def67890"
    call_args = mock_tools.create_swarm_with_agents.call_args
    judge_json = json.loads(call_args[0][2])
    assert judge_json["provider"] == "anthropic"
    assert judge_json["max_rounds"] == 5
    assert judge_json["top_k_for_refinement"] == 3
    assert judge_json["use_llm_judge"] is True


@pytest.mark.asyncio
async def test_orchestrate_with_dict_judge(swarm_api, mock_tools):
    agents = [AgentSpec(id="a1", role="backend", provider="openai")]
    judge_dict = {"provider": "gemini", "max_rounds": 2}
    await swarm_api.orchestrate("goal", agents, judge=judge_dict)
    call_args = mock_tools.create_swarm_with_agents.call_args
    judge_json = json.loads(call_args[0][2])
    assert judge_json["provider"] == "gemini"
    assert judge_json["max_rounds"] == 2


@pytest.mark.asyncio
async def test_orchestrate_rejects_empty_goal(swarm_api):
    with pytest.raises(IrvinValidationError, match="goal cannot be empty"):
        await swarm_api.orchestrate("", [AgentSpec(id="a", role="r", provider="p")])
    with pytest.raises(IrvinValidationError, match="goal cannot be empty"):
        await swarm_api.orchestrate("   ", [AgentSpec(id="a", role="r", provider="p")])


@pytest.mark.asyncio
async def test_orchestrate_rejects_empty_agents(swarm_api):
    with pytest.raises(IrvinValidationError, match="at least one agent"):
        await swarm_api.orchestrate("valid goal", [])


@pytest.mark.asyncio
async def test_orchestrate_legacy(swarm_api, mock_tools):
    result = await swarm_api.orchestrate_legacy("refactor auth module")
    assert result["swarm_id"] == "swarm_abc12345"
    assert result["status"] == "started"
    mock_tools.create_swarm.assert_awaited_once_with("refactor auth module", None)


@pytest.mark.asyncio
async def test_orchestrate_legacy_with_max_agents(swarm_api, mock_tools):
    result = await swarm_api.orchestrate_legacy("big task", max_agents=4)
    assert result["swarm_id"] == "swarm_abc12345"
    mock_tools.create_swarm.assert_awaited_once_with("big task", 4)


@pytest.mark.asyncio
async def test_orchestrate_legacy_rejects_empty_goal(swarm_api):
    with pytest.raises(IrvinValidationError, match="goal cannot be empty"):
        await swarm_api.orchestrate_legacy("")


@pytest.mark.asyncio
async def test_orchestrate_legacy_rejects_invalid_max_agents(swarm_api):
    with pytest.raises(IrvinValidationError, match="max_agents must be at least 1"):
        await swarm_api.orchestrate_legacy("valid goal", max_agents=0)
    with pytest.raises(IrvinValidationError, match="max_agents must be at least 1"):
        await swarm_api.orchestrate_legacy("valid goal", max_agents=-3)


@pytest.mark.asyncio
async def test_status(swarm_api, mock_tools):
    result = await swarm_api.status("swarm_abc12345")
    assert result["status"] == "completed"
    assert result["swarm_id"] == "swarm_abc12345"
    assert result["max_agents"] == 3
    mock_tools.get_status.assert_awaited_once_with("swarm_abc12345")


@pytest.mark.asyncio
async def test_status_rejects_empty_id(swarm_api):
    with pytest.raises(IrvinValidationError, match="swarm_id cannot be empty"):
        await swarm_api.status("")


@pytest.mark.asyncio
async def test_cancel(swarm_api, mock_tools):
    result = await swarm_api.cancel("swarm_abc12345")
    assert result["cancelled"] is True
    mock_tools.cancel.assert_awaited_once_with("swarm_abc12345")


@pytest.mark.asyncio
async def test_cancel_rejects_empty_id(swarm_api):
    with pytest.raises(IrvinValidationError, match="swarm_id cannot be empty"):
        await swarm_api.cancel("")


@pytest.mark.asyncio
async def test_events_returns_stream(swarm_api, mock_tools):
    stream = await swarm_api.events("swarm_abc12345")
    mock_tools.events.assert_awaited_once_with("swarm_abc12345")
    assert isinstance(stream, FakeAsyncJsonStream)


@pytest.mark.asyncio
async def test_events_rejects_empty_id(swarm_api):
    with pytest.raises(IrvinValidationError, match="swarm_id cannot be empty"):
        await swarm_api.events("")


@pytest.mark.asyncio
async def test_orchestrate_and_stream_yields_parsed_events(swarm_api, mock_tools):
    events = []
    async for event in swarm_api.orchestrate_and_stream("test goal"):
        events.append(event)
    assert len(events) == 3
    assert events[0]["type"] == "started"
    assert events[1]["type"] == "agent_started"
    assert events[1]["agent_id"] == "a1"
    assert events[2]["type"] == "completed"
    assert events[2]["report"]["success"] is True


@pytest.mark.asyncio
async def test_orchestrate_and_stream_with_max_agents(swarm_api, mock_tools):
    events = []
    async for event in swarm_api.orchestrate_and_stream("goal", max_agents=2):
        events.append(event)
    mock_tools.create_swarm.assert_awaited_once_with("goal", 2)
    assert len(events) == 3


def test_pending_swarm_ids(swarm_api, mock_tools):
    ids = swarm_api.pending_swarm_ids()
    assert ids == ["swarm_abc12345", "swarm_def67890"]
    mock_tools.pending_swarm_ids.assert_called_once()


def test_pending_swarm_ids_handles_non_list(swarm_api, mock_tools):
    mock_tools.pending_swarm_ids = Mock(return_value="{}")
    ids = swarm_api.pending_swarm_ids()
    assert ids == []


def test_is_available_true(swarm_api, mock_tools):
    available = swarm_api.is_available()
    assert available is True
    mock_tools.is_available.assert_called_once()


def test_is_available_false(swarm_api, mock_tools):
    mock_tools.is_available = Mock(return_value=False)
    available = swarm_api.is_available()
    assert available is False


def test_agent_spec_to_dict_full():
    spec = AgentSpec(
        id="agent-1", role="backend", provider="openai",
        model="gpt-4o", seeds=["auth", "jwt"],
    )
    result = _agent_spec_to_dict(spec)
    assert result == {
        "id": "agent-1", "role": "backend", "provider": "openai",
        "model": "gpt-4o", "seeds": ["auth", "jwt"],
    }


def test_agent_spec_to_dict_minimal():
    spec = AgentSpec(id="a1", role="tests", provider="deepseek")
    result = _agent_spec_to_dict(spec)
    assert result == {"id": "a1", "role": "tests", "provider": "deepseek"}
    assert "model" not in result
    assert "seeds" not in result


def test_agent_spec_to_dict_passthrough_dict():
    raw = {"id": "raw", "role": "frontend", "provider": "anthropic"}
    result = _agent_spec_to_dict(raw)
    assert result is raw


def test_judge_spec_to_dict_full():
    spec = JudgeSpec(
        provider="anthropic", max_rounds=5,
        use_llm_judge=False, top_k_for_refinement=4,
    )
    result = _judge_spec_to_dict(spec)
    assert result == {
        "provider": "anthropic", "max_rounds": 5,
        "use_llm_judge": False, "top_k_for_refinement": 4,
    }


def test_judge_spec_to_dict_no_provider():
    spec = JudgeSpec()
    result = _judge_spec_to_dict(spec)
    assert "provider" not in result
    assert result["max_rounds"] == 3
    assert result["use_llm_judge"] is True
    assert result["top_k_for_refinement"] == 2


def test_slots_optimization(swarm_api):
    assert hasattr(SwarmAPI, "__slots__")
    with pytest.raises(AttributeError):
        swarm_api.arbitrary_attribute = "should fail"


def test_slots_prevents_dict_creation(swarm_api):
    assert not hasattr(swarm_api, "__dict__")
