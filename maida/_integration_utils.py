"""
Internal integration run lifecycle registry.

Integrations register run_enter and run_exit callbacks; the outermost run boundary
invokes them at RUN_START and in the finally block (with exception info).
No plugin discovery or auto-loading; registration is explicit on integration import.
"""

import logging
from types import TracebackType
from typing import Callable

logger = logging.getLogger(__name__)

# Callbacks: run_enter() takes no args; run_exit(run_id, exc_type, exc_value, traceback).
_run_enter_callbacks: list[Callable[[], None]] = []
_run_exit_callbacks: list[
    Callable[
        [
            str,
            type[BaseException] | None,
            BaseException | None,
            TracebackType | None,
        ],
        None,
    ]
] = []


def register_run_enter(fn: Callable[[], None]) -> None:
    """Register a callback to run at outermost run start. Idempotent (same fn not added twice)."""
    if fn not in _run_enter_callbacks:
        _run_enter_callbacks.append(fn)


def register_run_exit(
    fn: Callable[
        [
            str,
            type[BaseException] | None,
            BaseException | None,
            TracebackType | None,
        ],
        None,
    ],
) -> None:
    """Register a callback to run at outermost run exit (finally). Receives run_id, exc_type, exc_value, traceback. Idempotent."""
    if fn not in _run_exit_callbacks:
        _run_exit_callbacks.append(fn)


def _invoke_run_enter() -> None:
    """Invoke all registered run_enter callbacks. One failure does not stop others."""
    for cb in _run_enter_callbacks:
        try:
            cb()
        except Exception:
            logger.debug("run_enter callback %r failed", cb, exc_info=True)


def _invoke_run_exit(
    run_id: str,
    exc_type: type[BaseException] | None,
    exc_value: BaseException | None,
    traceback: TracebackType | None,
) -> None:
    """Invoke all registered run_exit callbacks with run_id and exception info. One failure does not stop others."""
    for cb in _run_exit_callbacks:
        try:
            cb(run_id, exc_type, exc_value, traceback)
        except Exception:
            logger.debug(
                "run_exit callback %r failed (run_id=%s)",
                cb,
                run_id,
                exc_info=True,
            )


def _clear_test_run_lifecycle_registry() -> None:
    """Clear all registered callbacks. For tests only."""
    _run_enter_callbacks.clear()
    _run_exit_callbacks.clear()
