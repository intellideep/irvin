"""Production tests for irvin.loops module."""
import json

import pytest
from unittest.mock import AsyncMock, Mock, patch

from irvin.loops import (
    IterationSummary,
    Loop,
    LoopReport,
    LoopRuntimeError,
    LoopSet,
)
from irvin.exceptions import IrvinValidationError


class TestIterationSummary:
    """Tests for IterationSummary dataclass."""

    def test_construction_with_all_fields(self):
        summary = IterationSummary(
            iteration=3,
            score=92,
            integrity=0.95,
            duration_secs=12.5,
            files_changed=["src/main.rs", "src/lib.rs"],
            error=None,
        )

        assert summary.iteration == 3
        assert summary.score == 92
        assert summary.integrity == 0.95
        assert summary.duration_secs == 12.5
        assert summary.files_changed == ["src/main.rs", "src/lib.rs"]
        assert summary.error is None

    def test_construction_with_error(self):
        summary = IterationSummary(
            iteration=1,
            score=0,
            integrity=0.0,
            duration_secs=5.0,
            files_changed=[],
            error="Compilation failed",
        )

        assert summary.error == "Compilation failed"

    def test_default_files_changed_is_empty_list(self):
        summary = IterationSummary(
            iteration=1,
            score=85,
            integrity=0.9,
            duration_secs=10.0,
        )

        assert summary.files_changed == []

    def test_default_error_is_none(self):
        summary = IterationSummary(
            iteration=1,
            score=85,
            integrity=0.9,
            duration_secs=10.0,
        )

        assert summary.error is None

    def test_from_dict_complete(self):
        data = {
            "iteration": 5,
            "score": 88,
            "integrity": 0.92,
            "duration_secs": 15.3,
            "files_changed": ["a.rs", "b.rs"],
            "error": None,
        }

        summary = IterationSummary.from_dict(data)

        assert summary.iteration == 5
        assert summary.score == 88
        assert summary.integrity == 0.92
        assert summary.duration_secs == 15.3
        assert summary.files_changed == ["a.rs", "b.rs"]
        assert summary.error is None

    def test_from_dict_minimal(self):
        summary = IterationSummary.from_dict({})

        assert summary.iteration == 0
        assert summary.score == 0
        assert summary.integrity == 0.0
        assert summary.duration_secs == 0.0
        assert summary.files_changed == []
        assert summary.error is None

    def test_from_dict_with_error(self):
        data = {
            "iteration": 2,
            "score": 0,
            "integrity": 0.0,
            "duration_secs": 3.0,
            "error": "Healer exhausted after 3 attempts",
        }

        summary = IterationSummary.from_dict(data)

        assert summary.error == "Healer exhausted after 3 attempts"

    def test_to_dict_round_trip(self):
        original = IterationSummary(
            iteration=7,
            score=95,
            integrity=0.98,
            duration_secs=20.1,
            files_changed=["x.rs", "y.rs", "z.rs"],
            error=None,
        )

        data = original.to_dict()
        restored = IterationSummary.from_dict(data)

        assert restored.iteration == original.iteration
        assert restored.score == original.score
        assert restored.integrity == original.integrity
        assert restored.duration_secs == original.duration_secs
        assert restored.files_changed == original.files_changed
        assert restored.error == original.error

    def test_to_dict_returns_independent_list(self):
        original_files = ["a.rs"]
        summary = IterationSummary(
            iteration=1,
            score=80,
            integrity=0.8,
            duration_secs=5.0,
            files_changed=original_files,
        )

        data = summary.to_dict()
        data["files_changed"].append("b.rs")

        assert "b.rs" not in summary.files_changed

    def test_is_successful_when_no_error(self):
        summary = IterationSummary(
            iteration=1,
            score=90,
            integrity=0.9,
            duration_secs=10.0,
        )

        assert summary.is_successful is True

    def test_is_successful_when_error_present(self):
        summary = IterationSummary(
            iteration=1,
            score=0,
            integrity=0.0,
            duration_secs=5.0,
            error="test failed",
        )

        assert summary.is_successful is False

    def test_total_files_changed_empty(self):
        summary = IterationSummary(
            iteration=1,
            score=80,
            integrity=0.8,
            duration_secs=5.0,
        )

        assert summary.total_files_changed == 0

    def test_total_files_changed_with_files(self):
        summary = IterationSummary(
            iteration=1,
            score=80,
            integrity=0.8,
            duration_secs=5.0,
            files_changed=["a.rs", "b.rs", "c.rs"],
        )

        assert summary.total_files_changed == 3


class TestLoopReport:
    """Tests for LoopReport dataclass."""

    def test_from_dict_completed_event_envelope(self):
        """from_dict unwraps the nested completed event envelope."""
        data = {
            "type": "completed",
            "data": {
                "report": {
                    "goal": "Fix the flaky test",
                    "success": True,
                    "agent_name": "fixer",
                    "iterations": [
                        {
                            "iteration": 1,
                            "score": 45,
                            "integrity": 0.7,
                            "duration_secs": 10.0,
                            "files_changed": ["test.rs"],
                            "error": "test failed",
                        },
                        {
                            "iteration": 2,
                            "score": 92,
                            "integrity": 0.95,
                            "duration_secs": 8.0,
                            "files_changed": ["test.rs"],
                        },
                    ],
                    "best_score": 92,
                    "avg_integrity": 0.825,
                    "total_duration_secs": 18.0,
                }
            },
        }

        report = LoopReport.from_dict(data)

        assert report.goal == "Fix the flaky test"
        assert report.success is True
        assert report.kind == "loop"
        assert report.agent_name == "fixer"
        assert len(report.iterations) == 2
        assert report.iterations[0].score == 45
        assert report.iterations[0].error == "test failed"
        assert report.iterations[1].score == 92
        assert report.best_score == 92
        assert report.avg_integrity == 0.825
        assert report.duration_secs == 18.0
        assert "fixer" in report.agents
        assert report.agents["fixer"].status == "success"

    def test_from_dict_flat_payload(self):
        data = {
            "goal": "Optimize query",
            "success": True,
            "agent_name": "optimizer",
            "best_score": 88,
            "avg_integrity": 0.9,
            "total_duration_secs": 30.0,
        }

        report = LoopReport.from_dict(data)

        assert report.goal == "Optimize query"
        assert report.success is True
        assert report.best_score == 88
        assert report.iterations == []

    def test_from_dict_without_agent_name(self):
        data = {
            "goal": "Test",
            "success": False,
            "best_score": 0,
        }

        report = LoopReport.from_dict(data)

        assert report.agent_name == ""
        assert report.agents == {}
        assert report.success is False

    def test_from_dict_failed_report(self):
        data = {
            "goal": "Impossible task",
            "success": False,
            "agent_name": "worker",
            "total_duration_secs": 60.0,
        }

        report = LoopReport.from_dict(data)

        assert report.success is False
        assert report.agents["worker"].status == "failed"

    def test_from_dict_with_loop_id_and_summary(self):
        data = {
            "goal": "Refactor auth",
            "success": True,
            "agent_name": "refactorer",
            "loop_id": "loop-abc-123",
            "summary": "Completed in 3 iterations",
            "best_score": 95,
            "avg_integrity": 0.9,
            "iterations": [
                {"iteration": 1, "score": 80, "integrity": 0.85, "duration_secs": 15.0, "files_changed": ["auth.rs"]},
                {"iteration": 2, "score": 90, "integrity": 0.9, "duration_secs": 15.0, "files_changed": ["auth.rs"]},
                {"iteration": 3, "score": 95, "integrity": 0.95, "duration_secs": 15.0, "files_changed": ["auth.rs", "lib.rs"]},
            ],
            "files_changed": ["auth.rs", "lib.rs"],
            "total_duration_secs": 45.0,
        }
        report = LoopReport.from_dict(data)
        assert report.loop_id == "loop-abc-123"
        assert report.summary == "Completed in 3 iterations"
        assert report.total_iterations == 3
        assert report.files_changed == ["auth.rs", "lib.rs"]

    def test_to_dict_round_trip(self):
        original = LoopReport(
            goal="Refactor auth module",
            success=True,
            kind="loop",
            agent_name="refactorer",
            iterations=[
                IterationSummary(
                    iteration=1,
                    score=70,
                    integrity=0.85,
                    duration_secs=12.0,
                    files_changed=["auth.rs"],
                ),
            ],
            best_score=70,
            avg_integrity=0.85,
            duration_secs=12.0,
        )
        data = original.to_dict()
        restored = LoopReport.from_dict(data)
        assert restored.goal == original.goal
        assert restored.success == original.success
        assert restored.agent_name == original.agent_name
        assert len(restored.iterations) == 1
        assert restored.iterations[0].score == 70
        assert restored.best_score == original.best_score

    def test_total_iterations_property(self):
        report = LoopReport(
            iterations=[
                IterationSummary(iteration=1, score=50, integrity=0.5, duration_secs=5.0),
                IterationSummary(iteration=2, score=70, integrity=0.7, duration_secs=5.0),
                IterationSummary(iteration=3, score=90, integrity=0.9, duration_secs=5.0),
            ]
        )

        assert report.total_iterations == 3

    def test_total_iterations_empty(self):
        report = LoopReport()
        assert report.total_iterations == 0

    def test_successful_iterations_property(self):
        report = LoopReport(
            iterations=[
                IterationSummary(iteration=1, score=50, integrity=0.5, duration_secs=5.0, error="fail"),
                IterationSummary(iteration=2, score=70, integrity=0.7, duration_secs=5.0),
                IterationSummary(iteration=3, score=90, integrity=0.9, duration_secs=5.0),
            ]
        )

        assert report.successful_iterations == 2

    def test_failed_iterations_property(self):
        report = LoopReport(
            iterations=[
                IterationSummary(iteration=1, score=0, integrity=0.0, duration_secs=5.0, error="fail1"),
                IterationSummary(iteration=2, score=70, integrity=0.7, duration_secs=5.0),
                IterationSummary(iteration=3, score=0, integrity=0.0, duration_secs=5.0, error="fail2"),
            ]
        )

        assert report.failed_iterations == 2

    def test_converged_when_successful_with_score(self):
        report = LoopReport(success=True, best_score=90)

        assert report.converged is True

    def test_converged_when_successful_but_zero_score(self):
        report = LoopReport(success=True, best_score=0)

        assert report.converged is False

    def test_converged_when_failed(self):
        report = LoopReport(success=False, best_score=90)

        assert report.converged is False


class TestLoop:
    """Tests for Loop class."""

    @pytest.fixture
    def mock_agent(self):
        agent = Mock()
        agent.name = "test-agent"
        agent.ssm_recurrent = False
        agent.share_skills = True
        agent.consolidate_on_finish = False
        agent._metrics_lock = AsyncMock()
        agent._metrics_lock.__aenter__ = AsyncMock(return_value=None)
        agent._metrics_lock.__aexit__ = AsyncMock(return_value=None)
        agent._metrics = Mock()
        agent._metrics.runs = 0
        agent._metrics.ssm_iterations = 0
        agent._metrics.successes = 0
        agent._metrics.failures = 0
        agent._live_agent = AsyncMock()
        return agent

    def test_init_basic(self, mock_agent):
        loop = Loop(agent=mock_agent)

        assert loop.agent is mock_agent
        assert loop.max_iterations == 100
        assert loop.threshold == 85
        assert loop.timeout_secs == 3600
        assert loop.auto_commit is False
        assert loop.enable_learning is True
        assert loop.verify_command is None

    def test_init_custom_parameters(self, mock_agent):
        loop = Loop(
            agent=mock_agent,
            max_iterations=50,
            threshold=90,
            timeout_secs=1800,
            auto_commit=True,
            enable_learning=False,
            verify_command="cargo test",
        )

        assert loop.max_iterations == 50
        assert loop.threshold == 90
        assert loop.timeout_secs == 1800
        assert loop.auto_commit is True
        assert loop.enable_learning is False
        assert loop.verify_command == "cargo test"

    def test_init_rejects_none_agent(self):
        with pytest.raises(IrvinValidationError, match="agent cannot be None"):
            Loop(agent=None)

    def test_init_rejects_zero_max_iterations(self, mock_agent):
        with pytest.raises(IrvinValidationError, match="max_iterations must be at least 1"):
            Loop(agent=mock_agent, max_iterations=0)

    def test_init_rejects_negative_max_iterations(self, mock_agent):
        with pytest.raises(IrvinValidationError, match="max_iterations must be at least 1"):
            Loop(agent=mock_agent, max_iterations=-5)

    def test_init_rejects_threshold_below_zero(self, mock_agent):
        with pytest.raises(IrvinValidationError, match="threshold must be between 0 and 100"):
            Loop(agent=mock_agent, threshold=-1)

    def test_init_rejects_threshold_above_100(self, mock_agent):
        with pytest.raises(IrvinValidationError, match="threshold must be between 0 and 100"):
            Loop(agent=mock_agent, threshold=101)

    def test_init_accepts_threshold_boundaries(self, mock_agent):
        loop_zero = Loop(agent=mock_agent, threshold=0)
        loop_hundred = Loop(agent=mock_agent, threshold=100)

        assert loop_zero.threshold == 0
        assert loop_hundred.threshold == 100

    def test_init_rejects_zero_timeout(self, mock_agent):
        with pytest.raises(IrvinValidationError, match="timeout_secs must be positive"):
            Loop(agent=mock_agent, timeout_secs=0)

    def test_init_rejects_negative_timeout(self, mock_agent):
        with pytest.raises(IrvinValidationError, match="timeout_secs must be positive"):
            Loop(agent=mock_agent, timeout_secs=-10)

    def test_build_config_basic(self, mock_agent):
        loop = Loop(agent=mock_agent, max_iterations=25, threshold=80, timeout_secs=600)

        config = loop._build_config()

        assert config["max_iterations"] == 25
        assert config["evaluation_threshold"] == 80
        assert config["timeout_seconds"] == 600
        assert config["auto_commit"] is False
        assert config["enable_learning"] is True
        assert config["agent_id"] == "test-agent"
        assert config["ssm_recurrent"] is False
        assert config["share_skills"] is True
        assert config["consolidate_on_finish"] is False
        assert "verify_command" not in config

    def test_build_config_with_verify_command(self, mock_agent):
        loop = Loop(agent=mock_agent, verify_command="pytest -q")

        config = loop._build_config()

        assert config["verify_command"] == "pytest -q"

    def test_build_config_with_ssm_recurrent_agent(self, mock_agent):
        mock_agent.ssm_recurrent = True
        loop = Loop(agent=mock_agent)

        config = loop._build_config()

        assert config["ssm_recurrent"] is True

    @pytest.mark.asyncio
    async def test_run_rejects_empty_goal(self, mock_agent):
        loop = Loop(agent=mock_agent)

        with pytest.raises(IrvinValidationError, match="goal cannot be empty"):
            await loop.run("")

    @pytest.mark.asyncio
    async def test_run_rejects_whitespace_goal(self, mock_agent):
        loop = Loop(agent=mock_agent)

        with pytest.raises(IrvinValidationError, match="goal cannot be empty"):
            await loop.run("   ")

    @pytest.mark.asyncio
    async def test_run_completed_event(self, mock_agent):
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        async def _mock_event_stream():
            yield json.dumps({
                "type": "completed",
                "data": {
                    "report": {
                        "goal": "Fix bug",
                        "success": True,
                        "agent_name": "test-agent",
                        "iterations": [
                            {
                                "iteration": 1,
                                "score": 90,
                                "integrity": 0.95,
                                "duration_secs": 10.0,
                                "files_changed": ["main.rs"],
                            }
                        ],
                        "best_score": 90,
                        "avg_integrity": 0.95,
                        "total_duration_secs": 10.0,
                    }
                },
            })

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(agent=mock_agent, threshold=85)
        report = await loop.run("Fix bug")

        assert isinstance(report, LoopReport)
        assert report.success is True
        assert report.best_score == 90
        assert report.agent_name == "test-agent"
        assert len(report.iterations) == 1

    @pytest.mark.asyncio
    async def test_run_failed_event_raises(self, mock_agent):
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        async def _mock_event_stream():
            yield json.dumps({
                "type": "failed",
                "data": {"error": "Healer exhausted after 3 attempts"},
            })

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(agent=mock_agent)

        with pytest.raises(LoopRuntimeError, match="Healer exhausted"):
            await loop.run("Impossible task")

    @pytest.mark.asyncio
    async def test_run_cancelled_event_raises(self, mock_agent):
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        async def _mock_event_stream():
            yield json.dumps({
                "type": "cancelled",
                "data": {"error": "User cancelled"},
            })

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(agent=mock_agent)

        with pytest.raises(LoopRuntimeError, match="User cancelled"):
            await loop.run("Long task")

    @pytest.mark.asyncio
    async def test_run_empty_stream_raises(self, mock_agent):
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        async def _mock_event_stream():
            return
            yield  # make it an async generator

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(agent=mock_agent)

        with pytest.raises(LoopRuntimeError, match="terminated without completion"):
            await loop.run("Test goal")

    @pytest.mark.asyncio
    async def test_run_handles_dict_events(self, mock_agent):
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        async def _mock_event_stream():
            yield {
                "type": "completed",
                "data": {
                    "report": {
                        "goal": "Test",
                        "success": True,
                        "agent_name": "test-agent",
                        "best_score": 95,
                        "total_duration_secs": 5.0,
                    }
                },
            }

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(agent=mock_agent)
        report = await loop.run("Test")

        assert report.success is True
        assert report.best_score == 95

    @pytest.mark.asyncio
    async def test_run_passes_config_to_live_agent(self, mock_agent):
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        async def _mock_event_stream():
            yield {
                "type": "completed",
                "data": {
                    "report": {
                        "goal": "Test goal",
                        "success": True,
                        "best_score": 90,
                        "total_duration_secs": 1.0,
                    }
                },
            }

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(agent=mock_agent, max_iterations=42, threshold=77)
        await loop.run("Test goal")

        mock_live.as_loop.assert_called_once()
        call_args = mock_live.as_loop.call_args
        assert call_args[0][0] == "Test goal"
        config = json.loads(call_args[0][1])
        assert config["max_iterations"] == 42
        assert config["evaluation_threshold"] == 77

    @pytest.mark.asyncio
    async def test_merge_metrics_on_success(self, mock_agent):
        loop = Loop(agent=mock_agent, threshold=85)
        report = LoopReport(
            success=True,
            best_score=90,
            iterations=[
                IterationSummary(iteration=1, score=90, integrity=0.9, duration_secs=5.0),
                IterationSummary(iteration=2, score=85, integrity=0.85, duration_secs=5.0),
            ],
        )
        await loop._merge_metrics(report)
        assert mock_agent._metrics.runs == 1
        assert mock_agent._metrics.ssm_iterations == 2
        assert mock_agent._metrics.successes == 1
        assert mock_agent._metrics.failures == 0

    @pytest.mark.asyncio
    async def test_merge_metrics_on_failure(self, mock_agent):
        loop = Loop(agent=mock_agent, threshold=85)

        report = LoopReport(
            success=False,
            best_score=60,
            iterations=[
                IterationSummary(iteration=1, score=60, integrity=0.6, duration_secs=5.0),
            ],
        )

        await loop._merge_metrics(report)

        assert mock_agent._metrics.runs == 1
        assert mock_agent._metrics.ssm_iterations == 1
        assert mock_agent._metrics.successes == 0
        assert mock_agent._metrics.failures == 1

    def test_add_two_loops_creates_loopset(self, mock_agent):
        loop1 = Loop(agent=mock_agent)
        loop2 = Loop(agent=mock_agent)

        result = loop1 + loop2

        assert isinstance(result, LoopSet)
        assert len(result) == 2

    def test_add_loop_to_loopset(self, mock_agent):
        loop1 = Loop(agent=mock_agent)
        loop2 = Loop(agent=mock_agent)
        loop3 = Loop(agent=mock_agent)

        loopset = loop1 + loop2
        result = loopset + loop3

        assert isinstance(result, LoopSet)
        assert len(result) == 3

    def test_add_loop_to_invalid_type(self, mock_agent):
        loop = Loop(agent=mock_agent)

        result = loop.__add__(42)

        assert result is NotImplemented

    def test_repr(self, mock_agent):
        loop = Loop(agent=mock_agent, max_iterations=50, threshold=90)

        result = repr(loop)

        assert "test-agent" in result
        assert "50" in result
        assert "90" in result


class TestLoopSet:
    """Tests for LoopSet class."""

    @pytest.fixture
    def mock_agents(self):
        agents = []
        for i in range(3):
            agent = Mock()
            agent.name = f"agent-{i}"
            agent.ssm_recurrent = False
            agent.share_skills = True
            agent.consolidate_on_finish = False
            agent._metrics_lock = AsyncMock()
            agent._metrics_lock.__aenter__ = AsyncMock(return_value=None)
            agent._metrics_lock.__aexit__ = AsyncMock(return_value=None)
            agent._metrics = Mock()
            agent._metrics.runs = 0
            agent._metrics.ssm_iterations = 0
            agent._metrics.successes = 0
            agent._metrics.failures = 0
            agent._live_agent = AsyncMock()
            agents.append(agent)
        return agents

    def test_init_single_loop(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        assert len(loopset) == 1
        assert loopset.loops[0] is loop

    def test_init_multiple_loops(self, mock_agents):
        loops = [Loop(agent=a) for a in mock_agents]
        loopset = LoopSet(loops)

        assert len(loopset) == 3

    def test_init_rejects_empty_list(self):
        with pytest.raises(IrvinValidationError, match="requires at least one loop"):
            LoopSet([])

    def test_agents_property(self, mock_agents):
        loops = [Loop(agent=a) for a in mock_agents[:2]]
        loopset = LoopSet(loops)

        agents = loopset.agents

        assert len(agents) == 2
        assert agents[0] is mock_agents[0]
        assert agents[1] is mock_agents[1]

    def test_judged_by_sets_judge(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        judge = mock_agents[1]
        loopset = LoopSet([loop])

        result = loopset.judged_by(judge)

        assert result is loopset
        assert loopset._judge is judge

    def test_judged_by_rejects_none(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        with pytest.raises(IrvinValidationError, match="judge cannot be None"):
            loopset.judged_by(None)

    def test_with_strategy_sets_strategy(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        result = loopset.with_strategy("tournament", max_rounds=5)

        assert result is loopset
        assert loopset._strategy == "tournament"
        assert loopset._strategy_kwargs == {"max_rounds": 5}

    def test_with_strategy_rejects_empty(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        with pytest.raises(IrvinValidationError, match="strategy cannot be empty"):
            loopset.with_strategy("")

    def test_with_strategy_rejects_whitespace(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        with pytest.raises(IrvinValidationError, match="strategy cannot be empty"):
            loopset.with_strategy("   ")

    @pytest.mark.asyncio
    async def test_run_rejects_empty_goal(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        with pytest.raises(IrvinValidationError, match="goal cannot be empty"):
            await loopset.run("")

    @pytest.mark.asyncio
    async def test_run_delegates_to_agent_set(self, mock_agents):
        loops = [Loop(agent=a) for a in mock_agents[:2]]
        loopset = LoopSet(loops)

        mock_report = Mock()
        mock_report.success = True

        with patch("irvin.agent.AgentSet") as MockAgentSet:
            mock_team = Mock()
            mock_team.judged_by = Mock(return_value=mock_team)
            mock_team.with_strategy = Mock(return_value=mock_team)
            mock_team.run = AsyncMock(return_value=mock_report)
            MockAgentSet.return_value = mock_team

            result = await loopset.run("Test goal")

            MockAgentSet.assert_called_once()
            mock_team.with_strategy.assert_called_once_with("tournament", max_rounds=3)
            mock_team.run.assert_called_once_with("Test goal")
            assert result is mock_report

    @pytest.mark.asyncio
    async def test_run_with_judge(self, mock_agents):
        loops = [Loop(agent=a) for a in mock_agents[:2]]
        loopset = LoopSet(loops).judged_by(mock_agents[2])

        mock_report = Mock()

        with patch("irvin.agent.AgentSet") as MockAgentSet:
            mock_team = Mock()
            mock_team.judged_by = Mock(return_value=mock_team)
            mock_team.with_strategy = Mock(return_value=mock_team)
            mock_team.run = AsyncMock(return_value=mock_report)
            MockAgentSet.return_value = mock_team

            await loopset.run("Test goal")

            mock_team.judged_by.assert_called_once_with(mock_agents[2])

    @pytest.mark.asyncio
    async def test_run_with_custom_strategy(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop]).with_strategy("parallel", timeout=600)

        mock_report = Mock()

        with patch("irvin.agent.AgentSet") as MockAgentSet:
            mock_team = Mock()
            mock_team.with_strategy = Mock(return_value=mock_team)
            mock_team.run = AsyncMock(return_value=mock_report)
            MockAgentSet.return_value = mock_team

            await loopset.run("Test goal")

            mock_team.with_strategy.assert_called_once_with("parallel", timeout=600)

    def test_add_loopset_to_loop(self, mock_agents):
        loop1 = Loop(agent=mock_agents[0])
        loop2 = Loop(agent=mock_agents[1])
        loop3 = Loop(agent=mock_agents[2])

        loopset = LoopSet([loop1, loop2])
        result = loop3 + loopset

        assert isinstance(result, LoopSet)
        assert len(result) == 3

    def test_add_two_loopsets(self, mock_agents):
        loop1 = Loop(agent=mock_agents[0])
        loop2 = Loop(agent=mock_agents[1])
        loop3 = Loop(agent=mock_agents[2])

        set1 = LoopSet([loop1])
        set2 = LoopSet([loop2, loop3])
        result = set1 + set2

        assert isinstance(result, LoopSet)
        assert len(result) == 3

    def test_add_loopset_to_invalid_type(self, mock_agents):
        loop = Loop(agent=mock_agents[0])
        loopset = LoopSet([loop])

        result = loopset.__add__(42)

        assert result is NotImplemented

    def test_repr(self, mock_agents):
        loops = [Loop(agent=a) for a in mock_agents[:2]]
        loopset = LoopSet(loops)

        result = repr(loopset)

        assert "2 loops" in result
        assert "agent-0" in result
        assert "agent-1" in result


class TestLoopIntegration:
    """Integration tests for Loop with realistic scenarios."""

    @pytest.fixture
    def mock_agent(self):
        agent = Mock()
        agent.name = "fixer-agent"
        agent.ssm_recurrent = True
        agent.share_skills = True
        agent.consolidate_on_finish = True
        agent._metrics_lock = AsyncMock()
        agent._metrics_lock.__aenter__ = AsyncMock(return_value=None)
        agent._metrics_lock.__aexit__ = AsyncMock(return_value=None)
        agent._metrics = Mock()
        agent._metrics.runs = 0
        agent._metrics.ssm_iterations = 0
        agent._metrics.successes = 0
        agent._metrics.failures = 0
        agent._live_agent = AsyncMock()
        return agent

    @pytest.mark.asyncio
    async def test_full_loop_lifecycle_converging(self, mock_agent):
        """Test a loop that converges after multiple iterations."""
        mock_live = AsyncMock()
        mock_stream = AsyncMock()

        events = [
            {"type": "iteration_started", "data": {"iteration": 1}},
            {"type": "iteration_completed", "data": {"iteration": 1, "score": 45}},
            {"type": "iteration_started", "data": {"iteration": 2}},
            {"type": "iteration_completed", "data": {"iteration": 2, "score": 70}},
            {"type": "iteration_started", "data": {"iteration": 3}},
            {
                "type": "completed",
                "data": {
                    "report": {
                        "goal": "Fix auth bug",
                        "success": True,
                        "agent_name": "fixer-agent",
                        "iterations": [
                            {"iteration": 1, "score": 45, "integrity": 0.6, "duration_secs": 10.0, "error": "test failed"},
                            {"iteration": 2, "score": 70, "integrity": 0.8, "duration_secs": 8.0, "error": "lint error"},
                            {"iteration": 3, "score": 92, "integrity": 0.95, "duration_secs": 6.0},
                        ],
                        "best_score": 92,
                        "avg_integrity": 0.78,
                        "total_iterations": 3,
                        "total_duration_secs": 24.0,
                    }
                },
            },
        ]

        async def _mock_event_stream():
            for e in events:
                yield json.dumps(e)

        mock_stream.__aiter__ = Mock(return_value=_mock_event_stream())
        mock_live.as_loop = AsyncMock(return_value=mock_stream)
        mock_agent._live_agent = AsyncMock(return_value=mock_live)

        loop = Loop(
            agent=mock_agent,
            max_iterations=10,
            threshold=85,
            verify_command="cargo test",
        )

        report = await loop.run("Fix auth bug")

        assert report.success is True
        assert report.best_score == 92
        assert report.total_iterations == 3
        assert report.successful_iterations == 1
        assert report.failed_iterations == 2
        assert report.converged is True

    @pytest.mark.asyncio
    async def test_hybrid_swarm_of_loops(self, mock_agent):
        """Test composing multiple loops into a tournament."""
        agent2 = Mock()
        agent2.name = "optimizer-agent"
        agent2.ssm_recurrent = False
        agent2.share_skills = True
        agent2.consolidate_on_finish = False
        agent2._metrics_lock = AsyncMock()
        agent2._metrics_lock.__aenter__ = AsyncMock(return_value=None)
        agent2._metrics_lock.__aexit__ = AsyncMock(return_value=None)
        agent2._metrics = Mock()

        judge = Mock()
        judge.name = "judge-agent"

        loop1 = Loop(agent=mock_agent, max_iterations=20, threshold=90)
        loop2 = Loop(agent=agent2, max_iterations=20, threshold=90)

        hybrid = (loop1 + loop2).judged_by(judge)

        assert isinstance(hybrid, LoopSet)
        assert len(hybrid) == 2
        assert hybrid._judge is judge

    def test_loop_config_propagation(self, mock_agent):
        """Loop configuration propagates to build_config correctly."""
        mock_agent.ssm_recurrent = True
        mock_agent.share_skills = False
        mock_agent.consolidate_on_finish = True

        loop = Loop(
            agent=mock_agent,
            max_iterations=30,
            threshold=95,
            timeout_secs=900,
            auto_commit=True,
            enable_learning=False,
            verify_command="pytest -x",
        )

        config = loop._build_config()

        assert config["max_iterations"] == 30
        assert config["evaluation_threshold"] == 95
        assert config["timeout_seconds"] == 900
        assert config["auto_commit"] is True
        assert config["enable_learning"] is False
        assert config["ssm_recurrent"] is True
        assert config["share_skills"] is False
        assert config["consolidate_on_finish"] is True
        assert config["verify_command"] == "pytest -x"
        assert config["agent_id"] == "fixer-agent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
