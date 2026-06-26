"""
Unit tests for maida._tracing._context.

Covers: has_active_run, _entrypoint, _resolve_run_name,
_run_end_payload, _run_start_payload_for_event,
_finalize_implicit_run, _append_event_and_check_guardrails,
and _ensure_run (implicit-run path).
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from maida._tracing._context import (
    _counts_var,
    _config_var,
    _event_count_var,
    _event_window_var,
    _guardrail_params_var,
    _loop_emitted_var,
    _run_id_var,
    _started_at_var,
    _append_event_and_check_guardrails,
    _entrypoint,
    _resolve_run_name,
    _run_end_payload,
    _run_start_payload_for_event,
    _finalize_implicit_run,
    _ensure_run,
    has_active_run,
)
from maida.config import MaidaConfig
from maida.guardrails import GuardrailParams


# ---- Fixtures ---------------------------------------------------------------

_ENV_KEYS = [
    "MAIDA_RUN_NAME",
    "MAIDA_IMPLICIT_RUN",
    "MAIDA_DATA_DIR",
    "MAIDA_REDACT",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def dummy_config(tmp_path):
    return MaidaConfig(
        redact=True,
        redact_keys=["api_key"],
        max_field_bytes=20000,
        loop_window=12,
        loop_repetitions=3,
        data_dir=tmp_path,
        guardrails=GuardrailParams(),
    )


# ---- has_active_run ---------------------------------------------------------


def test_has_active_run_no_span():
    """No OTel span active → False."""
    assert has_active_run() is False


def test_has_active_run_with_contextvars(dummy_config):
    """Returns True when run_id, counts, and config are set AND a recording span exists."""
    tok_rid = _run_id_var.set("abc")
    tok_cnt = _counts_var.set(
        {"llm_calls": 0, "tool_calls": 0, "errors": 0, "loop_warnings": 0}
    )
    tok_cfg = _config_var.set(dummy_config)
    try:
        mock_span = MagicMock()
        mock_span.is_recording.return_value = True
        with patch(
            "maida._tracing._context.trace.get_current_span", return_value=mock_span
        ):
            assert has_active_run() is True
    finally:
        _run_id_var.reset(tok_rid)
        _counts_var.reset(tok_cnt)
        _config_var.reset(tok_cfg)


def test_has_active_run_missing_counts(dummy_config):
    """Returns False if counts is None even when span is recording."""
    tok_rid = _run_id_var.set("abc")
    tok_cfg = _config_var.set(dummy_config)
    try:
        mock_span = MagicMock()
        mock_span.is_recording.return_value = True
        with patch(
            "maida._tracing._context.trace.get_current_span", return_value=mock_span
        ):
            assert has_active_run() is False
    finally:
        _run_id_var.reset(tok_rid)
        _config_var.reset(tok_cfg)


# ---- _entrypoint ------------------------------------------------------------


def test_entrypoint_with_code():
    def my_func():
        pass

    result = _entrypoint(my_func)
    assert result.endswith(":my_func")


def test_entrypoint_no_code():
    obj = MagicMock(spec=[])
    obj.__name__ = "mock_fn"
    result = _entrypoint(obj)
    assert result == "mock_fn"


def test_entrypoint_no_name():
    obj = object()
    result = _entrypoint(obj)
    assert result == "run"


def test_entrypoint_relpath_error():
    """When os.path.relpath raises, falls back to absolute path."""

    def func():
        pass

    with patch("os.path.relpath", side_effect=ValueError("cross-device")):
        result = _entrypoint(func)
    assert ":func" in result


# ---- _resolve_run_name ------------------------------------------------------


def test_resolve_run_name_env(monkeypatch):
    monkeypatch.setenv("MAIDA_RUN_NAME", "  env-name  ")
    assert _resolve_run_name("explicit", lambda: None) == "env-name"


def test_resolve_run_name_explicit():
    result = _resolve_run_name("explicit-name", None)
    assert result == "explicit-name"


def test_resolve_run_name_from_func():
    def my_agent():
        pass

    result = _resolve_run_name(None, my_agent)
    assert "my_agent" in result
    assert datetime.now().strftime("%Y-%m-%d") in result


def test_resolve_run_name_fallback():
    result = _resolve_run_name(None, None)
    assert result.startswith("run -")


# ---- _run_end_payload -------------------------------------------------------


def test_run_end_payload_basic():
    started = "2025-01-01T00:00:00.000Z"
    counts = {"llm_calls": 5, "tool_calls": 3, "errors": 1, "loop_warnings": 0}
    payload = _run_end_payload("ok", counts, started)
    assert payload["status"] == "ok"
    assert payload["summary"]["llm_calls"] == 5
    assert payload["summary"]["tool_calls"] == 3
    assert payload["summary"]["errors"] == 1
    assert payload["summary"]["duration_ms"] >= 0


def test_run_end_payload_invalid_started_at():
    """Invalid started_at produces duration_ms=0."""
    counts = {"llm_calls": 0, "tool_calls": 0, "errors": 0, "loop_warnings": 0}
    payload = _run_end_payload("error", counts, "not-a-date")
    assert payload["summary"]["duration_ms"] == 0


# ---- _run_start_payload_for_event -------------------------------------------


def test_run_start_payload(dummy_config):
    payload = _run_start_payload_for_event("test-run", dummy_config)
    assert payload["run_name"] == "test-run"
    assert "python_version" in payload
    assert "platform" in payload
    assert "cwd" in payload
    assert "argv" in payload


# ---- _append_event_and_check_guardrails -------------------------------------


def test_append_event_no_guardrails():
    """No crash when guardrail_params is None."""
    tok = _guardrail_params_var.set(None)
    try:
        _append_event_and_check_guardrails(
            "run-1", {"event_type": "LLM_CALL"}, MagicMock(), {}
        )
    finally:
        _guardrail_params_var.reset(tok)


def test_append_event_increments_count():
    params = GuardrailParams()
    tok_g = _guardrail_params_var.set(params)
    tok_c = _event_count_var.set(0)
    tok_s = _started_at_var.set("2025-01-01T00:00:00.000Z")
    try:
        config = MagicMock()
        _append_event_and_check_guardrails(
            "run-1", {"event_type": "LLM_CALL"}, config, {}
        )
        assert _event_count_var.get() == 1
        _append_event_and_check_guardrails(
            "run-1", {"event_type": "TOOL_CALL"}, config, {}
        )
        assert _event_count_var.get() == 2
    finally:
        _guardrail_params_var.reset(tok_g)
        _event_count_var.reset(tok_c)
        _started_at_var.reset(tok_s)


def test_append_event_no_started_at():
    """When started_at is None, guardrail check is skipped (no crash)."""
    params = GuardrailParams()
    tok_g = _guardrail_params_var.set(params)
    tok_c = _event_count_var.set(0)
    tok_s = _started_at_var.set(None)
    try:
        _append_event_and_check_guardrails(
            "run-1", {"event_type": "LLM_CALL"}, MagicMock(), {}
        )
        assert _event_count_var.get() == 1
    finally:
        _guardrail_params_var.reset(tok_g)
        _event_count_var.reset(tok_c)
        _started_at_var.reset(tok_s)


# ---- _finalize_implicit_run -------------------------------------------------


def test_finalize_implicit_run_noop_when_not_started():
    """When no implicit run exists, finalize is a no-op."""
    import maida._tracing._context as ctx

    old_id = ctx._implicit_run_id
    ctx._implicit_run_id = None
    try:
        _finalize_implicit_run()
    finally:
        ctx._implicit_run_id = old_id


def test_finalize_implicit_run_clears_state():
    """When an implicit run is started, finalize clears all state."""
    import maida._tracing._context as ctx

    mock_span = MagicMock()

    ctx._implicit_run_id = "test-run-id"
    ctx._implicit_counts = {
        "llm_calls": 1,
        "tool_calls": 2,
        "errors": 0,
        "loop_warnings": 0,
    }
    ctx._implicit_config = MagicMock()
    ctx._implicit_started_at = "2025-01-01T00:00:00.000Z"
    ctx._implicit_event_window = [{"test": True}]
    ctx._implicit_loop_emitted = {"a"}
    ctx._implicit_root_span = mock_span
    ctx._implicit_otel_token = MagicMock()

    try:
        _finalize_implicit_run()
    finally:
        pass

    assert ctx._implicit_run_id is None
    assert ctx._implicit_counts is None
    assert ctx._implicit_config is None
    assert ctx._implicit_started_at is None
    assert ctx._implicit_event_window == []
    assert ctx._implicit_loop_emitted == set()
    assert ctx._implicit_root_span is None
    assert ctx._implicit_otel_token is None

    mock_span.set_attribute.assert_any_call("maida.llm_calls", 1)
    mock_span.set_attribute.assert_any_call("maida.tool_calls", 2)
    mock_span.end.assert_called_once()


def test_finalize_implicit_run_span_exception_ignored():
    """If the span operations raise, finalize still clears state."""
    import maida._tracing._context as ctx

    mock_span = MagicMock()
    mock_span.set_attribute.side_effect = RuntimeError("otel failure")

    ctx._implicit_run_id = "test-run-id"
    ctx._implicit_counts = {
        "llm_calls": 0,
        "tool_calls": 0,
        "errors": 0,
        "loop_warnings": 0,
    }
    ctx._implicit_config = MagicMock()
    ctx._implicit_started_at = "2025-01-01T00:00:00.000Z"
    ctx._implicit_root_span = mock_span
    ctx._implicit_otel_token = None

    _finalize_implicit_run()

    assert ctx._implicit_run_id is None
    assert ctx._implicit_root_span is None


# ---- _ensure_run (explicit run path) ----------------------------------------


def test_ensure_run_returns_none_without_context(monkeypatch):
    """No run_id set and MAIDA_IMPLICIT_RUN not set → None."""
    monkeypatch.delenv("MAIDA_IMPLICIT_RUN", raising=False)
    tok = _run_id_var.set(None)
    try:
        assert _ensure_run() is None
    finally:
        _run_id_var.reset(tok)


def test_ensure_run_returns_tuple_with_explicit_run(dummy_config):
    """When contextvars are set, returns the tuple."""
    counts = {"llm_calls": 0, "tool_calls": 0, "errors": 0, "loop_warnings": 0}
    tok_rid = _run_id_var.set("run-abc")
    tok_cnt = _counts_var.set(counts)
    tok_cfg = _config_var.set(dummy_config)
    tok_win = _event_window_var.set(None)
    tok_emit = _loop_emitted_var.set(None)
    try:
        result = _ensure_run()
        assert result is not None
        run_id, c, cfg, window, emitted = result
        assert run_id == "run-abc"
        assert c is counts
        assert cfg is dummy_config
        assert isinstance(window, list)
        assert isinstance(emitted, set)
    finally:
        _run_id_var.reset(tok_rid)
        _counts_var.reset(tok_cnt)
        _config_var.reset(tok_cfg)
        _event_window_var.reset(tok_win)
        _loop_emitted_var.reset(tok_emit)


def test_ensure_run_implicit_creates_run(monkeypatch, tmp_path):
    """MAIDA_IMPLICIT_RUN=1 creates a run when none is active."""
    import maida._tracing._context as ctx

    monkeypatch.setenv("MAIDA_IMPLICIT_RUN", "1")
    monkeypatch.setenv("MAIDA_DATA_DIR", str(tmp_path))

    # Clear any prior implicit run
    ctx._implicit_run_id = None
    ctx._implicit_counts = None
    ctx._implicit_config = None
    ctx._implicit_started_at = None

    tok = _run_id_var.set(None)
    try:
        result = _ensure_run()
        assert result is not None
        run_id, counts, config, window, emitted = result
        assert isinstance(run_id, str) and len(run_id) > 0
        assert counts["llm_calls"] == 0
        assert isinstance(window, list)
        assert isinstance(emitted, set)
    finally:
        _run_id_var.reset(tok)
        # Clean up the implicit run
        _finalize_implicit_run()


def test_ensure_run_implicit_reuses_existing(monkeypatch, tmp_path):
    """Second call to _ensure_run with MAIDA_IMPLICIT_RUN=1 returns the same run."""
    import maida._tracing._context as ctx

    monkeypatch.setenv("MAIDA_IMPLICIT_RUN", "1")
    monkeypatch.setenv("MAIDA_DATA_DIR", str(tmp_path))

    ctx._implicit_run_id = None
    ctx._implicit_counts = None
    ctx._implicit_config = None
    ctx._implicit_started_at = None

    tok = _run_id_var.set(None)
    try:
        r1 = _ensure_run()
        r2 = _ensure_run()
        assert r1 is not None and r2 is not None
        assert r1[0] == r2[0]
    finally:
        _run_id_var.reset(tok)
        _finalize_implicit_run()
