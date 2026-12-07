"""Production tests for the SkillsAPI module."""
import pytest
from unittest.mock import AsyncMock, MagicMock, Mock
from irvin.skills import SkillsAPI


class FakeSkillMatch:
    """Lightweight stand-in for the Rust SkillMatch PyO3 class."""
    __slots__ = ("skill_id", "content", "relevance", "source")

    def __init__(self, skill_id: str, content: str, relevance: float, source: str) -> None:
        self.skill_id = skill_id
        self.content = content
        self.relevance = relevance
        self.source = source


@pytest.fixture
def mock_tools():
    """Creates a mock of the underlying Rust SkillTools."""
    tools = MagicMock()
    tools.recall = AsyncMock(return_value=[
        FakeSkillMatch("skill_abc12345", "LEARNED MACRO: For auth...", 0.92, "synthesized"),
        FakeSkillMatch("skill_def67890", "LEARNED MACRO: For db...", 0.81, "heuristic"),
    ])
    tools.synthesize = AsyncMock(return_value=True)
    tools.skill_count = Mock(return_value=42)  # SÍNCRONO
    tools.is_available = Mock(return_value=True)  # SÍNCRONO
    return tools


@pytest.fixture
def skills_api(mock_tools):
    """Initializes the SkillsAPI with mocked tools."""
    return SkillsAPI(mock_tools)


@pytest.mark.asyncio
async def test_recall_returns_normalized_dicts(skills_api, mock_tools):
    """Verifies that recall converts FFI SkillMatch objects into plain dicts."""
    results = await skills_api.recall("fix authentication bug")
    assert len(results) == 2
    assert results[0] == {
        "skill_id": "skill_abc12345",
        "content": "LEARNED MACRO: For auth...",
        "relevance": 0.92,
        "source": "synthesized",
    }
    assert results[1]["relevance"] == 0.81
    mock_tools.recall.assert_awaited_once_with("fix authentication bug", None)


@pytest.mark.asyncio
async def test_recall_passes_top_k_through(skills_api, mock_tools):
    """Confirms that the top_k parameter is forwarded to the Rust layer."""
    mock_tools.recall.return_value = []
    results = await skills_api.recall("deploy to production", top_k=3)
    assert results == []
    mock_tools.recall.assert_awaited_once_with("deploy to production", 3)


@pytest.mark.asyncio
async def test_recall_empty_index_returns_empty_list(skills_api, mock_tools):
    """Ensures an empty skill index produces an empty list, not None."""
    mock_tools.recall.return_value = []
    results = await skills_api.recall("nonexistent topic")
    assert results == []
    assert isinstance(results, list)


@pytest.mark.asyncio
async def test_synthesize_delegates_to_rust(skills_api, mock_tools):
    """Validates that synthesize forwards both arguments unchanged."""
    result = await skills_api.synthesize(
        "fix the database connection timeout",
        "Added retry logic with exponential backoff",
    )
    assert result is True
    mock_tools.synthesize.assert_awaited_once_with(
        "fix the database connection timeout",
        "Added retry logic with exponential backoff",
    )


@pytest.mark.asyncio
async def test_synthesize_returns_false_on_failure(skills_api, mock_tools):
    """Handles the case where the Rust layer rejects the synthesis."""
    mock_tools.synthesize.return_value = False
    result = await skills_api.synthesize("prompt", "action")
    assert result is False


def test_skill_count_returns_integer(skills_api, mock_tools):
    """Confirms that skill_count exposes the Rust index size."""
    count = skills_api.skill_count()
    assert count == 42
    assert isinstance(count, int)
    mock_tools.skill_count.assert_called_once()


def test_skill_count_zero_when_empty(skills_api, mock_tools):
    """Handles a freshly initialized synthesizer with no patterns yet."""
    mock_tools.skill_count = Mock(return_value=0)
    count = skills_api.skill_count()
    assert count == 0


def test_is_available_true_when_licensed(skills_api, mock_tools):
    """Returns true when the Pro license and embedder are active."""
    available = skills_api.is_available()
    assert available is True
    mock_tools.is_available.assert_called_once()


def test_is_available_false_on_free_tier(skills_api, mock_tools):
    """Returns false when the license tier does not support skill synthesis."""
    mock_tools.is_available = Mock(return_value=False)
    available = skills_api.is_available()
    assert available is False


def test_slots_optimization(skills_api):
    """Confirms that the class uses __slots__ to optimize memory footprint."""
    assert hasattr(SkillsAPI, "__slots__")
    with pytest.raises(AttributeError):
        skills_api.arbitrary_attribute = "should fail"


def test_slots_prevents_dict_creation(skills_api):
    """Ensures no __dict__ is allocated per instance thanks to __slots__."""
    assert not hasattr(skills_api, "__dict__")
