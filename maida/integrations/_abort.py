"""Shared abort-state management for integration adapters."""

from __future__ import annotations

from maida.guardrails import GuardrailExceeded


class GuardrailAbortMixin:
    """Mixin providing abort-state management for integration adapters.

    Stores the GuardrailExceeded exception when a guardrail fires and provides
    abort_exception (property), raise_if_aborted(), and reset() methods.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._abort_exception: GuardrailExceeded | None = None

    @property
    def abort_exception(self) -> GuardrailExceeded | None:
        """The guardrail exception if one fired during the last run, or None."""
        return self._abort_exception

    def raise_if_aborted(self) -> None:
        """Re-raise the guardrail exception if one was captured during the last run."""
        if self._abort_exception is not None:
            raise self._abort_exception

    def reset(self) -> None:
        """Clear abort state so the handler can be reused for a new run."""
        self._abort_exception = None
