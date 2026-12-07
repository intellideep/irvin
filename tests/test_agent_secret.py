"""Tests for Secret serialization and Agent healer parameters."""
import json

import pytest

from irvin.agent import Agent, AgentBuildError, Provider, Secret


ADJACENT_SHAPES = {
    "env": {"type": "env", "value": "OPENAI_KEY"},
    "literal": {"type": "value", "value": "sk-abc123"},
    "keyring": {"type": "config", "value": "my_key"},
}


class TestSecretToDict:
    def test_env_uses_adjacent_tag(self):
        assert Secret.env("OPENAI_KEY").to_dict() == ADJACENT_SHAPES["env"]

    def test_literal_uses_value_variant(self):
        assert Secret.literal("sk-abc123").to_dict() == ADJACENT_SHAPES["literal"]

    def test_keyring_maps_to_config_variant(self):
        assert Secret.keyring("my_key").to_dict() == ADJACENT_SHAPES["keyring"]

    def test_all_emitted_shapes_are_json_serializable(self):
        for secret in (
            Secret.env("E"),
            Secret.literal("L"),
            Secret.keyring("K"),
        ):
            json.dumps(secret.to_dict())

    def test_no_legacy_kind_keys(self):
        for secret in (Secret.env("E"), Secret.literal("L"), Secret.keyring("K")):
            assert "kind" not in secret.to_dict()


class TestSecretPath:
    def test_path_resolves_file_contents_to_value_variant(self, tmp_path):
        f = tmp_path / "secret.txt"
        f.write_text("  sk-from-file \n", encoding="utf-8")
        assert Secret.path(str(f)).to_dict() == {"type": "value", "value": "sk-from-file"}

    def test_path_missing_file_raises_agent_build_error(self, tmp_path):
        missing = tmp_path / "nope.txt"
        with pytest.raises(AgentBuildError):
            Secret.path(str(missing)).to_dict()


class TestSecretRoundTrip:
    @pytest.mark.parametrize("kind", ["env", "literal", "keyring"])
    def test_round_trip_preserves_payload(self, kind):
        factories = {
            "env": lambda: Secret.env("OPENAI_KEY"),
            "literal": lambda: Secret.literal("sk-abc123"),
            "keyring": lambda: Secret.keyring("my_key"),
        }
        original = factories[kind]()
        restored = Secret.from_dict(json.loads(json.dumps(original.to_dict())))
        assert restored.kind == original.kind
        assert restored.name_or_value == original.name_or_value

    def test_from_dict_accepts_legacy_kind_shape(self):
        s = Secret.from_dict({"kind": "env", "name": "OLD_VAR"})
        assert s.kind == "env"
        assert s.name_or_value == "OLD_VAR"

    def test_from_dict_rejects_unknown_type(self):
        with pytest.raises(ValueError):
            Secret.from_dict({"type": "vault", "value": "x"})

    def test_repr_never_leaks_literal(self):
        assert "***" in repr(Secret.literal("sk-secret"))

    def test_from_any_with_secret_instance(self):
        secret = Secret.env("TEST_KEY")
        result = Secret.from_any(secret)
        assert result is secret

    def test_from_any_with_string(self):
        result = Secret.from_any("plain-string")
        assert result.kind == "literal"
        assert result.name_or_value == "plain-string"

    def test_from_any_with_none(self):
        result = Secret.from_any(None)
        assert result is None

    def test_from_any_with_invalid_type_raises(self):
        with pytest.raises(TypeError):
            Secret.from_any(123)


class TestAgentHealerParams:
    def _make_agent(self, session, **kwargs):
        return Agent(
            session=session,
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_KEY"),
            model="gpt-4o-mini",
            name="fixer",
            **kwargs,
        )

    def test_defaults_are_none_in_spec(self):
        agent = self._make_agent(object())
        spec = agent.to_spec()
        assert spec["verify_command"] is None
        assert spec["healer_max_attempts"] is None
        assert spec["healer_timeout_secs"] is None

    def test_params_flow_into_spec(self):
        agent = self._make_agent(
            object(),
            verify_command="cargo test",
            healer_max_attempts=3,
            healer_timeout_secs=60,
        )
        spec = agent.to_spec()
        assert spec["verify_command"] == "cargo test"
        assert spec["healer_max_attempts"] == 3
        assert spec["healer_timeout_secs"] == 60

    def test_judge_spec_includes_healer_params(self):
        agent = self._make_agent(object(), verify_command="pytest -q")
        assert agent.to_judge_spec()["verify_command"] == "pytest -q"

    def test_clone_with_preserves_healer_params(self):
        agent = self._make_agent(
            object(),
            verify_command="make check",
            healer_max_attempts=5,
            healer_timeout_secs=90,
        )
        clone = agent.clone_with(model="gpt-4o")
        spec = clone.to_spec()
        assert spec["verify_command"] == "make check"
        assert spec["healer_max_attempts"] == 5
        assert spec["healer_timeout_secs"] == 90
        assert spec["model"] == "gpt-4o"

    def test_clone_with_overrides_healer_params(self):
        agent = self._make_agent(object(), healer_max_attempts=5)
        clone = agent.clone_with(healer_max_attempts=7)
        assert clone.to_spec()["healer_max_attempts"] == 7
        assert agent.to_spec()["healer_max_attempts"] == 5


class TestAgentSpecSecretIntegration:
    def test_api_key_serialized_as_adjacent_tag(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_KEY"),
            model="gpt-4o-mini",
            name="agent-sec",
        )
        spec = agent.to_spec()
        assert spec["api_key"] == {"type": "env", "value": "OPENAI_KEY"}
        json.dumps(spec)

    def test_string_api_key_becomes_value_variant(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key="sk-plain",
            model="gpt-4o-mini",
            name="agent-lit",
        )
        assert agent.to_spec()["api_key"] == {"type": "value", "value": "sk-plain"}

    def test_path_api_key_is_resolved_before_send(self, tmp_path):
        f = tmp_path / "key.txt"
        f.write_text("sk-file-key\n", encoding="utf-8")
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.path(str(f)),
            model="gpt-4o-mini",
            name="agent-path",
        )
        assert agent.to_spec()["api_key"] == {"type": "value", "value": "sk-file-key"}

    def test_none_api_key_omits_key_from_spec(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=None,
            model="gpt-4o-mini",
            name="agent-no-key",
        )
        assert "api_key" not in agent.to_spec()


class TestAgentSpecRoleContract:
    def _make_agent(self, role):
        return Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_KEY"),
            model="gpt-4o-mini",
            name="role-agent",
            role=role,
        )

    @pytest.mark.parametrize("role", ["backend", "frontend", "tests", "docs", "config", "generic"])
    def test_canonical_roles_emitted_as_plain_strings(self, role):
        assert self._make_agent(role).to_spec()["role"] == role

    def test_custom_role_emitted_as_plain_string(self):
        assert self._make_agent("assistant").to_spec()["role"] == "assistant"

    def test_role_survives_json_serialization(self):
        spec = self._make_agent("backend").to_spec()
        assert json.loads(json.dumps(spec))["role"] == "backend"

    def test_clone_with_preserves_role(self):
        clone = self._make_agent("tests").clone_with(model="gpt-4o")
        assert clone.to_spec()["role"] == "tests"

    def test_judge_spec_omits_role(self):
        assert "role" not in self._make_agent("backend").to_judge_spec()

    def test_judge_spec_omits_seeds(self):
        agent = self._make_agent("backend")
        agent._seeds = ["seed1", "seed2"]
        assert "seeds" not in agent.to_judge_spec()

    def test_judge_spec_omits_sharing_config(self):
        agent = self._make_agent("backend")
        judge_spec = agent.to_judge_spec()
        assert "share_skills" not in judge_spec
        assert "share_memory" not in judge_spec
        assert "share_engrams" not in judge_spec
        assert "consolidate_on_finish" not in judge_spec


class TestToSpecMatchesAgentRuntimeInputContract:
    """Every key emitted by Agent.to_spec() must exist as a field on the Rust
    AgentRuntimeInput (serde ignores unknown fields, so drift would be silent)."""

    ALLOWED_KEYS = {
        "id", "role", "provider_id", "model", "api_key", "base_url",
        "temperature", "top_p", "max_tokens", "stop", "frequency_penalty",
        "presence_penalty", "seed", "thinking_budget_tokens",
        "enable_prompt_caching", "seeds", "share_skills", "share_memory",
        "share_engrams", "consolidate_on_finish", "ssm_recurrent",
        "budget_usd", "headers", "method", "body_template", "content_type",
        "timeout_secs", "stream", "verify_command", "healer_max_attempts",
        "healer_timeout_secs",
    }

    def _make_full_agent(self):
        return Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("OPENAI_KEY"),
            model="gpt-4o-mini",
            role="backend",
            name="contract-agent",
            temperature=0.2,
            top_p=0.9,
            max_tokens=512,
            stop=["END"],
            frequency_penalty=0.1,
            presence_penalty=0.2,
            seed=42,
            thinking_budget_tokens=1024,
            enable_prompt_caching=True,
            base_url="https://example.test/v1",
            share_memory=False,
            share_engrams=False,
            share_skills=False,
            consolidate_on_finish=True,
            ssm_recurrent=True,
            budget_usd=1.5,
            headers={"X-Test": "1"},
            method="POST",
            body_template='{"q": "{prompt}"}',
            content_type="application/json",
            timeout_secs=30,
            stream=True,
            verify_command="pytest -q",
            healer_max_attempts=3,
            healer_timeout_secs=60,
        )

    def test_to_spec_keys_are_subset_of_rust_contract(self):
        spec = self._make_full_agent().to_spec()
        assert set(spec) <= self.ALLOWED_KEYS

    def test_minimal_spec_keys_are_subset_of_rust_contract(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.literal("sk-x"),
            model="gpt-4o-mini",
            name="minimal",
        )
        assert set(agent.to_spec()) <= self.ALLOWED_KEYS

    def test_healer_params_present_in_full_spec(self):
        spec = self._make_full_agent().to_spec()
        assert spec["verify_command"] == "pytest -q"
        assert spec["healer_max_attempts"] == 3
        assert spec["healer_timeout_secs"] == 60

    def test_sampling_params_present_in_full_spec(self):
        spec = self._make_full_agent().to_spec()
        assert spec["frequency_penalty"] == 0.1
        assert spec["presence_penalty"] == 0.2
        assert spec["thinking_budget_tokens"] == 1024
        assert spec["enable_prompt_caching"] is True

    def test_api_key_uses_adjacent_shape_in_full_spec(self):
        spec = self._make_full_agent().to_spec()
        assert spec["api_key"] == {"type": "env", "value": "OPENAI_KEY"}

    def test_provider_id_uses_enum_value(self):
        spec = self._make_full_agent().to_spec()
        assert spec["provider_id"] == "openai"

    def test_custom_endpoint_overrides_present(self):
        spec = self._make_full_agent().to_spec()
        assert spec["headers"] == {"X-Test": "1"}
        assert spec["method"] == "POST"
        assert spec["body_template"] == '{"q": "{prompt}"}'
        assert spec["content_type"] == "application/json"
        assert spec["timeout_secs"] == 30

    def test_sharing_config_present(self):
        spec = self._make_full_agent().to_spec()
        assert spec["share_memory"] is False
        assert spec["share_engrams"] is False
        assert spec["share_skills"] is False
        assert spec["consolidate_on_finish"] is True
        assert spec["ssm_recurrent"] is True


class TestAgentProperties:
    def test_name_property(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test-agent",
        )
        assert agent.name == "test-agent"

    def test_provider_property(self):
        agent = Agent(
            session=object(),
            provider=Provider.Anthropic,
            api_key=Secret.env("KEY"),
            model="claude-3",
            name="test-agent",
        )
        assert agent.provider == Provider.Anthropic

    def test_model_property(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4-turbo",
            name="test-agent",
        )
        assert agent.model == "gpt-4-turbo"

    def test_role_property(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test-agent",
            role="backend",
        )
        assert agent.role == "backend"

    def test_seeds_property_returns_copy(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test-agent",
            seeds=["seed1", "seed2"],
        )
        seeds = agent.seeds
        seeds.append("seed3")
        assert "seed3" not in agent.seeds

    def test_stop_property_returns_copy(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test-agent",
            stop=["END", "STOP"],
        )
        stop = agent.stop
        stop.append("HALT")
        assert "HALT" not in agent.stop


class TestAgentValidation:
    def test_temperature_validation(self):
        with pytest.raises(AgentBuildError, match="temperature must be between"):
            Agent(
                session=object(),
                provider=Provider.OpenAI,
                api_key=Secret.env("KEY"),
                model="gpt-4",
                name="test",
                temperature=3.0,
            )

    def test_frequency_penalty_validation(self):
        with pytest.raises(AgentBuildError, match="frequency_penalty must be between"):
            Agent(
                session=object(),
                provider=Provider.OpenAI,
                api_key=Secret.env("KEY"),
                model="gpt-4",
                name="test",
                frequency_penalty=-3.0,
            )

    def test_presence_penalty_validation(self):
        with pytest.raises(AgentBuildError, match="presence_penalty must be between"):
            Agent(
                session=object(),
                provider=Provider.OpenAI,
                api_key=Secret.env("KEY"),
                model="gpt-4",
                name="test",
                presence_penalty=3.0,
            )

    def test_custom_provider_requires_base_url(self):
        with pytest.raises(AgentBuildError, match="Provider.Custom requires base_url"):
            Agent(
                session=object(),
                provider=Provider.Custom,
                api_key=Secret.env("KEY"),
                model="custom-model",
                name="test",
            )

    def test_custom_provider_with_base_url_works(self):
        agent = Agent(
            session=object(),
            provider=Provider.Custom,
            api_key=Secret.env("KEY"),
            model="custom-model",
            name="test",
            base_url="https://custom.api.com/v1",
        )
        assert agent.base_url == "https://custom.api.com/v1"


class TestAgentWithMethods:
    def test_with_role(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test",
            role="backend",
        )
        new_agent = agent.with_role("frontend")
        assert new_agent.role == "frontend"
        assert agent.role == "backend"

    def test_with_seeds(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test",
            seeds=["seed1"],
        )
        new_agent = agent.with_seeds(["seed2", "seed3"])
        assert new_agent.seeds == ["seed2", "seed3"]
        assert agent.seeds == ["seed1"]


class TestAgentMetrics:
    def test_metrics_initial_state(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test",
        )
        metrics = agent.metrics()
        assert metrics.runs == 0
        assert metrics.llm_calls == 0
        assert metrics.successes == 0
        assert metrics.failures == 0
        assert metrics.cost_usd == 0.0

    def test_metrics_to_dict(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test",
        )
        metrics_dict = agent.metrics().to_dict()
        assert "runs" in metrics_dict
        assert "llm_calls" in metrics_dict
        assert "cost_usd" in metrics_dict


class TestAgentRepr:
    def test_repr_contains_essential_info(self):
        agent = Agent(
            session=object(),
            provider=Provider.OpenAI,
            api_key=Secret.env("KEY"),
            model="gpt-4",
            name="test-agent",
            role="backend",
        )
        repr_str = repr(agent)
        assert "test-agent" in repr_str
        assert "openai" in repr_str
        assert "gpt-4" in repr_str
        assert "backend" in repr_str
