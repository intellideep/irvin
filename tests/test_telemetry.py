"""Production tests for the TelemetryAPI module."""
import json
import pytest
from unittest.mock import MagicMock, Mock
from irvin.telemetry import TelemetryAPI
from irvin.exceptions import IrvinValidationError


@pytest.fixture
def mock_tools():
    """Creates a mock of the underlying Rust TelemetryTools."""
    tools = MagicMock()
    tools.get_metrics = Mock(return_value=(  # SÍNCRONO
        "# HELP irvin_compression_requests_total Total compression requests\n"
        "# TYPE irvin_compression_requests_total counter\n"
        'irvin_compression_requests_total{variant="control"} 142\n'
        "# HELP irvin_llm_calls_total Total LLM API calls\n"
        "# TYPE irvin_llm_calls_total counter\n"
        'irvin_llm_calls_total{provider="anthropic",status="success"} 87\n'
    ))
    tools.get_health = Mock(return_value=json.dumps({  # SÍNCRONO
        "status": "running", "is_operational": True, "uptime_secs": 3842,
        "timestamp_unix": 1730500000,
        "subsystems": {
            "graph": {"available": True, "nodes": 12450},
            "lsp": {"available": True},
            "memory": {"available": True, "entries": 342},
            "search": {"available": True, "chunks": 8921},
            "skills": {"available": True, "count": 47},
            "historian": {"available": True, "entries": 1523},
            "stats": {"available": True},
            "circuit_breakers": {"available": True},
        },
    }))
    tools.record_compression = Mock(return_value=True)
    tools.record_llm_call = Mock(return_value=True)
    tools.record_fallback = Mock(return_value=True)
    tools.record_cache_hit = Mock(return_value=True)
    tools.record_cache_write = Mock(return_value=True)
    tools.record_web_search = Mock(return_value=True)
    return tools


@pytest.fixture
def telemetry_api(mock_tools):
    return TelemetryAPI(mock_tools)


def test_get_metrics_returns_prometheus_text(telemetry_api, mock_tools):
    result = telemetry_api.get_metrics()
    assert "prometheus_format" in result
    text = result["prometheus_format"]
    assert "irvin_compression_requests_total" in text
    assert "irvin_llm_calls_total" in text
    assert 'variant="control"' in text
    mock_tools.get_metrics.assert_called_once()


def test_get_metrics_empty_returns_empty_string(telemetry_api, mock_tools):
    mock_tools.get_metrics = Mock(return_value="")
    result = telemetry_api.get_metrics()
    assert result["prometheus_format"] == ""


def test_get_health_parses_json(telemetry_api, mock_tools):
    result = telemetry_api.get_health()
    assert result["status"] == "running"
    assert result["is_operational"] is True
    assert result["uptime_secs"] == 3842
    assert result["subsystems"]["graph"]["available"] is True
    assert result["subsystems"]["graph"]["nodes"] == 12450
    assert result["subsystems"]["memory"]["entries"] == 342
    assert result["subsystems"]["search"]["chunks"] == 8921
    mock_tools.get_health.assert_called_once()


def test_get_health_degraded_status(telemetry_api, mock_tools):
    mock_tools.get_health = Mock(return_value=json.dumps({
        "status": "degraded", "is_operational": False, "uptime_secs": 120,
        "timestamp_unix": 1730500000,
        "subsystems": {
            "graph": {"available": False},
            "lsp": {"available": True},
        },
    }))
    result = telemetry_api.get_health()
    assert result["status"] == "degraded"
    assert result["is_operational"] is False
    assert result["subsystems"]["graph"]["available"] is False


def test_record_compression_success(telemetry_api, mock_tools):
    result = telemetry_api.record_compression(
        latency_ms=42.5, tokens_saved=1500, ratio=0.35,
        integrity=0.92, variant="control", graph_nodes=8,
    )
    assert result is True
    mock_tools.record_compression.assert_called_once_with(42.5, 1500, 0.35, 0.92, "control", 8)


def test_record_compression_default_graph_nodes(telemetry_api, mock_tools):
    result = telemetry_api.record_compression(
        latency_ms=10.0, tokens_saved=500, ratio=0.5,
        integrity=0.85, variant="speculative",
    )
    assert result is True
    mock_tools.record_compression.assert_called_once_with(10.0, 500, 0.5, 0.85, "speculative", 0)


def test_record_compression_boundary_values(telemetry_api, mock_tools):
    result = telemetry_api.record_compression(
        latency_ms=0.0, tokens_saved=0, ratio=0.0,
        integrity=1.0, variant="edge",
    )
    assert result is True
    mock_tools.record_compression.assert_called_once_with(0.0, 0, 0.0, 1.0, "edge", 0)


def test_record_compression_rejects_empty_variant(telemetry_api):
    with pytest.raises(IrvinValidationError, match="variant cannot be empty"):
        telemetry_api.record_compression(10.0, 100, 0.5, 0.9, "")
    with pytest.raises(IrvinValidationError, match="variant cannot be empty"):
        telemetry_api.record_compression(10.0, 100, 0.5, 0.9, "   ")


def test_record_compression_rejects_negative_latency(telemetry_api):
    with pytest.raises(IrvinValidationError, match="latency_ms cannot be negative"):
        telemetry_api.record_compression(-1.0, 100, 0.5, 0.9, "v")


def test_record_compression_rejects_negative_tokens(telemetry_api):
    with pytest.raises(IrvinValidationError, match="tokens_saved cannot be negative"):
        telemetry_api.record_compression(10.0, -1, 0.5, 0.9, "v")


def test_record_compression_rejects_invalid_ratio(telemetry_api):
    with pytest.raises(IrvinValidationError, match="ratio must be between"):
        telemetry_api.record_compression(10.0, 100, 1.5, 0.9, "v")
    with pytest.raises(IrvinValidationError, match="ratio must be between"):
        telemetry_api.record_compression(10.0, 100, -0.1, 0.9, "v")


def test_record_compression_rejects_invalid_integrity(telemetry_api):
    with pytest.raises(IrvinValidationError, match="integrity must be between"):
        telemetry_api.record_compression(10.0, 100, 0.5, 1.5, "v")
    with pytest.raises(IrvinValidationError, match="integrity must be between"):
        telemetry_api.record_compression(10.0, 100, 0.5, -0.1, "v")


def test_record_compression_rejects_negative_graph_nodes(telemetry_api):
    with pytest.raises(IrvinValidationError, match="graph_nodes cannot be negative"):
        telemetry_api.record_compression(10.0, 100, 0.5, 0.9, "v", -1)


def test_record_llm_call_success(telemetry_api, mock_tools):
    result = telemetry_api.record_llm_call(provider="anthropic", status="success", latency_ms=1250.0)
    assert result is True
    mock_tools.record_llm_call.assert_called_once_with("anthropic", "success", 1250.0)


def test_record_llm_call_zero_latency(telemetry_api, mock_tools):
    result = telemetry_api.record_llm_call("openai", "error", 0.0)
    assert result is True
    mock_tools.record_llm_call.assert_called_once_with("openai", "error", 0.0)


def test_record_llm_call_rejects_empty_provider(telemetry_api):
    with pytest.raises(IrvinValidationError, match="provider cannot be empty"):
        telemetry_api.record_llm_call("", "success", 100.0)


def test_record_llm_call_rejects_empty_status(telemetry_api):
    with pytest.raises(IrvinValidationError, match="status cannot be empty"):
        telemetry_api.record_llm_call("openai", "", 100.0)


def test_record_llm_call_rejects_negative_latency(telemetry_api):
    with pytest.raises(IrvinValidationError, match="latency_ms cannot be negative"):
        telemetry_api.record_llm_call("openai", "success", -1.0)


def test_record_fallback_success(telemetry_api, mock_tools):
    result = telemetry_api.record_fallback()
    assert result is True
    mock_tools.record_fallback.assert_called_once()


def test_record_cache_hit_success(telemetry_api, mock_tools):
    result = telemetry_api.record_cache_hit(provider="anthropic", tokens=4500)
    assert result is True
    mock_tools.record_cache_hit.assert_called_once_with("anthropic", 4500)


def test_record_cache_hit_zero_tokens(telemetry_api, mock_tools):
    result = telemetry_api.record_cache_hit("openai", 0)
    assert result is True
    mock_tools.record_cache_hit.assert_called_once_with("openai", 0)


def test_record_cache_hit_rejects_empty_provider(telemetry_api):
    with pytest.raises(IrvinValidationError, match="provider cannot be empty"):
        telemetry_api.record_cache_hit("", 100)


def test_record_cache_hit_rejects_negative_tokens(telemetry_api):
    with pytest.raises(IrvinValidationError, match="tokens cannot be negative"):
        telemetry_api.record_cache_hit("openai", -1)


def test_record_cache_write_success(telemetry_api, mock_tools):
    result = telemetry_api.record_cache_write(provider="anthropic", tokens=2000)
    assert result is True
    mock_tools.record_cache_write.assert_called_once_with("anthropic", 2000)


def test_record_cache_write_rejects_empty_provider(telemetry_api):
    with pytest.raises(IrvinValidationError, match="provider cannot be empty"):
        telemetry_api.record_cache_write("", 100)


def test_record_cache_write_rejects_negative_tokens(telemetry_api):
    with pytest.raises(IrvinValidationError, match="tokens cannot be negative"):
        telemetry_api.record_cache_write("openai", -1)


def test_record_web_search_success(telemetry_api, mock_tools):
    result = telemetry_api.record_web_search(provider="openai", calls=3, cost_usd=0.015)
    assert result is True
    mock_tools.record_web_search.assert_called_once_with("openai", 3, 0.015)


def test_record_web_search_zero_values(telemetry_api, mock_tools):
    result = telemetry_api.record_web_search("gemini", 0, 0.0)
    assert result is True
    mock_tools.record_web_search.assert_called_once_with("gemini", 0, 0.0)


def test_record_web_search_rejects_empty_provider(telemetry_api):
    with pytest.raises(IrvinValidationError, match="provider cannot be empty"):
        telemetry_api.record_web_search("", 1, 0.01)


def test_record_web_search_rejects_negative_calls(telemetry_api):
    with pytest.raises(IrvinValidationError, match="calls cannot be negative"):
        telemetry_api.record_web_search("openai", -1, 0.01)


def test_record_web_search_rejects_negative_cost(telemetry_api):
    with pytest.raises(IrvinValidationError, match="cost_usd cannot be negative"):
        telemetry_api.record_web_search("openai", 1, -0.01)


def test_slots_optimization(telemetry_api):
    assert hasattr(TelemetryAPI, "__slots__")
    with pytest.raises(AttributeError):
        telemetry_api.arbitrary_attribute = "should fail"


def test_slots_prevents_dict_creation(telemetry_api):
    assert not hasattr(telemetry_api, "__dict__")
