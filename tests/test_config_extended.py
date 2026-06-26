"""
Extended unit tests for maida.config.

Covers the gaps in the existing test_config.py: _load_yaml edge cases,
_apply_yaml per-key logic, _guardrails_from_dict, _apply_env_to_guardrails,
load_config with user config, and YAML/env interaction for all guardrail params.
"""

from pathlib import Path

import pytest

from maida.config import (
    _apply_env_to_guardrails,
    _apply_yaml,
    _guardrails_from_dict,
    _load_yaml,
    load_config,
)
from maida.guardrails import GuardrailParams


# All env keys the config loader inspects.
_ENV_KEYS = [
    "MAIDA_REDACT",
    "MAIDA_REDACT_KEYS",
    "MAIDA_MAX_FIELD_BYTES",
    "MAIDA_LOOP_WINDOW",
    "MAIDA_LOOP_REPETITIONS",
    "MAIDA_DATA_DIR",
    "MAIDA_STOP_ON_LOOP",
    "MAIDA_STOP_ON_LOOP_MIN_REPETITIONS",
    "MAIDA_MAX_LLM_CALLS",
    "MAIDA_MAX_TOOL_CALLS",
    "MAIDA_MAX_EVENTS",
    "MAIDA_MAX_DURATION_S",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _write_yaml(directory: Path, content: str) -> Path:
    from maida.constants import LOCAL_DIR_NAME

    cfg_dir = directory / LOCAL_DIR_NAME
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    cfg_file.write_text(content, encoding="utf-8")
    return cfg_file


# ====================================================================
# _load_yaml
# ====================================================================


class TestLoadYaml:
    def test_missing_file(self, tmp_path):
        assert _load_yaml(tmp_path / "no.yaml") == {}

    def test_valid_yaml(self, tmp_path):
        f = tmp_path / "test.yaml"
        f.write_text("redact: true\nmax_field_bytes: 500\n", encoding="utf-8")
        result = _load_yaml(f)
        assert result["redact"] is True
        assert result["max_field_bytes"] == 500

    def test_non_dict_yaml(self, tmp_path):
        f = tmp_path / "test.yaml"
        f.write_text("- one\n- two\n", encoding="utf-8")
        assert _load_yaml(f) == {}

    def test_invalid_yaml(self, tmp_path):
        f = tmp_path / "test.yaml"
        f.write_text("{ bad yaml::: [\n", encoding="utf-8")
        assert _load_yaml(f) == {}

    def test_yaml_none_content(self, tmp_path):
        f = tmp_path / "test.yaml"
        f.write_text("", encoding="utf-8")
        assert _load_yaml(f) == {}

    def test_yaml_unavailable(self, tmp_path, monkeypatch):
        """When yaml module is None, returns {}."""
        import maida.config as cfg_mod

        f = tmp_path / "test.yaml"
        f.write_text("redact: true\n", encoding="utf-8")
        monkeypatch.setattr(cfg_mod, "yaml", None)
        assert _load_yaml(f) == {}


# ====================================================================
# _apply_yaml
# ====================================================================


class TestApplyYaml:
    def test_key_absent_returns_default(self):
        assert _apply_yaml({}, "redact", True) is True

    def test_redact_true(self):
        assert _apply_yaml({"redact": True}, "redact", False) is True

    def test_redact_false(self):
        assert _apply_yaml({"redact": False}, "redact", True) is False

    def test_redact_none_returns_default(self):
        assert _apply_yaml({"redact": None}, "redact", True) is True

    def test_redact_keys_valid(self):
        keys = ["a", "b"]
        assert _apply_yaml({"redact_keys": keys}, "redact_keys", []) == ["a", "b"]

    def test_redact_keys_invalid_type(self):
        assert _apply_yaml({"redact_keys": "not-a-list"}, "redact_keys", ["d"]) == ["d"]

    def test_redact_keys_invalid_items(self):
        assert _apply_yaml({"redact_keys": [1, 2]}, "redact_keys", ["d"]) == ["d"]

    def test_max_field_bytes_valid(self):
        assert _apply_yaml({"max_field_bytes": 500}, "max_field_bytes", 20000) == 500

    def test_max_field_bytes_below_minimum(self):
        assert _apply_yaml({"max_field_bytes": 10}, "max_field_bytes", 20000) == 100

    def test_max_field_bytes_invalid(self):
        assert (
            _apply_yaml({"max_field_bytes": "bad"}, "max_field_bytes", 20000) == 20000
        )

    def test_loop_window_valid(self):
        assert _apply_yaml({"loop_window": 8}, "loop_window", 12) == 8

    def test_loop_window_below_minimum(self):
        assert _apply_yaml({"loop_window": 1}, "loop_window", 12) == 4

    def test_loop_window_invalid(self):
        assert _apply_yaml({"loop_window": "x"}, "loop_window", 12) == 12

    def test_loop_repetitions_valid(self):
        assert _apply_yaml({"loop_repetitions": 5}, "loop_repetitions", 3) == 5

    def test_loop_repetitions_below_minimum(self):
        assert _apply_yaml({"loop_repetitions": 1}, "loop_repetitions", 3) == 2

    def test_loop_repetitions_invalid(self):
        assert _apply_yaml({"loop_repetitions": None}, "loop_repetitions", 3) == 3

    def test_data_dir_string(self):
        result = _apply_yaml({"data_dir": "/tmp/data"}, "data_dir", Path("."))
        assert result == Path("/tmp/data")

    def test_data_dir_path(self):
        result = _apply_yaml({"data_dir": Path("/tmp/d")}, "data_dir", Path("."))
        assert result == Path("/tmp/d")

    def test_data_dir_none_returns_default(self):
        default = Path("/default")
        assert _apply_yaml({"data_dir": None}, "data_dir", default) == default

    def test_data_dir_invalid_type(self):
        default = Path("/default")
        assert _apply_yaml({"data_dir": 123}, "data_dir", default) == default

    def test_unknown_key_returns_default(self):
        assert _apply_yaml({"unknown": "val"}, "unknown", "fallback") == "fallback"


# ====================================================================
# _guardrails_from_dict
# ====================================================================


class TestGuardrailsFromDict:
    def test_none_input(self):
        result = _guardrails_from_dict(None)
        assert result == GuardrailParams()

    def test_empty_dict(self):
        result = _guardrails_from_dict({})
        assert result == GuardrailParams()

    def test_non_dict_input(self):
        result = _guardrails_from_dict("not a dict")
        assert result == GuardrailParams()

    def test_stop_on_loop(self):
        result = _guardrails_from_dict({"stop_on_loop": True})
        assert result.stop_on_loop is True

    def test_stop_on_loop_min_repetitions(self):
        result = _guardrails_from_dict({"stop_on_loop_min_repetitions": 5})
        assert result.stop_on_loop_min_repetitions == 5

    def test_stop_on_loop_min_repetitions_below_minimum(self):
        result = _guardrails_from_dict({"stop_on_loop_min_repetitions": 1})
        assert result.stop_on_loop_min_repetitions == 2

    def test_stop_on_loop_min_repetitions_invalid(self):
        result = _guardrails_from_dict({"stop_on_loop_min_repetitions": "bad"})
        assert result.stop_on_loop_min_repetitions == 3

    def test_max_llm_calls(self):
        result = _guardrails_from_dict({"max_llm_calls": 50})
        assert result.max_llm_calls == 50

    def test_max_llm_calls_none(self):
        result = _guardrails_from_dict({"max_llm_calls": None})
        assert result.max_llm_calls is None

    def test_max_llm_calls_invalid(self):
        result = _guardrails_from_dict({"max_llm_calls": "x"})
        assert result.max_llm_calls is None

    def test_max_tool_calls(self):
        result = _guardrails_from_dict({"max_tool_calls": 30})
        assert result.max_tool_calls == 30

    def test_max_tool_calls_invalid(self):
        result = _guardrails_from_dict({"max_tool_calls": []})
        assert result.max_tool_calls is None

    def test_max_events(self):
        result = _guardrails_from_dict({"max_events": 100})
        assert result.max_events == 100

    def test_max_events_invalid(self):
        result = _guardrails_from_dict({"max_events": "bad"})
        assert result.max_events is None

    def test_max_duration_s(self):
        result = _guardrails_from_dict({"max_duration_s": 60.0})
        assert result.max_duration_s == 60.0

    def test_max_duration_s_invalid(self):
        result = _guardrails_from_dict({"max_duration_s": "bad"})
        assert result.max_duration_s is None

    def test_all_params(self):
        result = _guardrails_from_dict(
            {
                "stop_on_loop": True,
                "stop_on_loop_min_repetitions": 4,
                "max_llm_calls": 10,
                "max_tool_calls": 20,
                "max_events": 100,
                "max_duration_s": 120.5,
            }
        )
        assert result.stop_on_loop is True
        assert result.stop_on_loop_min_repetitions == 4
        assert result.max_llm_calls == 10
        assert result.max_tool_calls == 20
        assert result.max_events == 100
        assert result.max_duration_s == 120.5


# ====================================================================
# _apply_env_to_guardrails
# ====================================================================


class TestApplyEnvToGuardrails:
    def test_no_env_returns_unchanged(self):
        params = GuardrailParams(max_llm_calls=10)
        result = _apply_env_to_guardrails(params)
        assert result.max_llm_calls == 10

    def test_stop_on_loop_env(self, monkeypatch):
        monkeypatch.setenv("MAIDA_STOP_ON_LOOP", "true")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.stop_on_loop is True

    def test_stop_on_loop_env_false(self, monkeypatch):
        monkeypatch.setenv("MAIDA_STOP_ON_LOOP", "false")
        result = _apply_env_to_guardrails(GuardrailParams(stop_on_loop=True))
        assert result.stop_on_loop is False

    def test_stop_on_loop_min_repetitions_env(self, monkeypatch):
        monkeypatch.setenv("MAIDA_STOP_ON_LOOP_MIN_REPETITIONS", "5")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.stop_on_loop_min_repetitions == 5

    def test_stop_on_loop_min_repetitions_env_invalid(self, monkeypatch):
        monkeypatch.setenv("MAIDA_STOP_ON_LOOP_MIN_REPETITIONS", "bad")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.stop_on_loop_min_repetitions == 3

    def test_max_llm_calls_env(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_LLM_CALLS", "25")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_llm_calls == 25

    def test_max_llm_calls_env_invalid(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_LLM_CALLS", "abc")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_llm_calls is None

    def test_max_tool_calls_env(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_TOOL_CALLS", "15")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_tool_calls == 15

    def test_max_tool_calls_env_invalid(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_TOOL_CALLS", "abc")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_tool_calls is None

    def test_max_events_env(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_EVENTS", "200")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_events == 200

    def test_max_events_env_invalid(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_EVENTS", "xyz")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_events is None

    def test_max_duration_s_env(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_DURATION_S", "90.5")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_duration_s == 90.5

    def test_max_duration_s_env_invalid(self, monkeypatch):
        monkeypatch.setenv("MAIDA_MAX_DURATION_S", "bad")
        result = _apply_env_to_guardrails(GuardrailParams())
        assert result.max_duration_s is None


# ====================================================================
# load_config (extended)
# ====================================================================


class TestLoadConfigExtended:
    def test_user_config_overrides_defaults(self, tmp_path, monkeypatch):
        """~/.maida/config.yaml is used as the user config layer."""
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

        _write_yaml(
            fake_home,
            "redact: false\nmax_field_bytes: 999\nloop_window: 6\n",
        )

        cfg = load_config(project_root=tmp_path / "empty_proj")
        assert cfg.redact is False
        assert cfg.max_field_bytes == 999
        assert cfg.loop_window == 6

    def test_project_config_overrides_user_config(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

        _write_yaml(fake_home, "max_field_bytes: 500\nloop_window: 6\n")

        project = tmp_path / "project"
        project.mkdir()
        _write_yaml(project, "max_field_bytes: 1000\n")

        cfg = load_config(project_root=project)
        assert cfg.max_field_bytes == 1000
        assert cfg.loop_window == 6

    def test_env_overrides_all(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

        _write_yaml(fake_home, "redact: false\nmax_field_bytes: 500\n")
        project = tmp_path / "project"
        project.mkdir()
        _write_yaml(project, "max_field_bytes: 1000\n")

        monkeypatch.setenv("MAIDA_REDACT", "true")
        monkeypatch.setenv("MAIDA_MAX_FIELD_BYTES", "2000")

        cfg = load_config(project_root=project)
        assert cfg.redact is True
        assert cfg.max_field_bytes == 2000

    def test_env_redact_keys(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_REDACT_KEYS", "key1,key2, key3 ")

        cfg = load_config(project_root=tmp_path)
        assert cfg.redact_keys == ["key1", "key2", "key3"]

    def test_env_loop_window(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_LOOP_WINDOW", "20")

        cfg = load_config(project_root=tmp_path)
        assert cfg.loop_window == 20

    def test_env_loop_window_invalid(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_LOOP_WINDOW", "bad")

        cfg = load_config(project_root=tmp_path)
        assert cfg.loop_window == 12

    def test_env_loop_repetitions(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_LOOP_REPETITIONS", "7")

        cfg = load_config(project_root=tmp_path)
        assert cfg.loop_repetitions == 7

    def test_env_loop_repetitions_invalid(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_LOOP_REPETITIONS", "bad")

        cfg = load_config(project_root=tmp_path)
        assert cfg.loop_repetitions == 3

    def test_env_data_dir(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_DATA_DIR", str(tmp_path / "custom"))

        cfg = load_config(project_root=tmp_path)
        assert cfg.data_dir == tmp_path / "custom"

    def test_env_data_dir_empty_ignored(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_DATA_DIR", "  ")

        cfg = load_config(project_root=tmp_path)
        assert cfg.data_dir == fake_home / ".maida"

    def test_env_max_field_bytes_invalid(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        monkeypatch.setenv("MAIDA_MAX_FIELD_BYTES", "not_int")

        cfg = load_config(project_root=tmp_path)
        assert cfg.max_field_bytes == 20000

    def test_user_guardrails_yaml(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

        _write_yaml(
            fake_home,
            "guardrails:\n  stop_on_loop: true\n  max_llm_calls: 50\n",
        )

        cfg = load_config(project_root=tmp_path / "empty")
        assert cfg.guardrails.stop_on_loop is True
        assert cfg.guardrails.max_llm_calls == 50

    def test_project_guardrails_override_user(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

        _write_yaml(fake_home, "guardrails:\n  max_llm_calls: 50\n")
        project = tmp_path / "project"
        project.mkdir()
        _write_yaml(project, "guardrails:\n  max_llm_calls: 100\n")

        cfg = load_config(project_root=project)
        assert cfg.guardrails.max_llm_calls == 100

    def test_yaml_redact_keys(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        _write_yaml(fake_home, "redact_keys:\n  - custom_secret\n  - my_token\n")

        cfg = load_config(project_root=tmp_path / "empty")
        assert cfg.redact_keys == ["custom_secret", "my_token"]

    def test_data_dir_from_yaml(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        _write_yaml(fake_home, f"data_dir: {tmp_path / 'yaml_data'}\n")

        cfg = load_config(project_root=tmp_path / "empty")
        assert cfg.data_dir == tmp_path / "yaml_data"

    def test_loop_repetitions_from_yaml(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        _write_yaml(fake_home, "loop_repetitions: 8\n")

        cfg = load_config(project_root=tmp_path / "empty")
        assert cfg.loop_repetitions == 8
