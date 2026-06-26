"""
Unit tests for maida._utils (deprecated decorator backport for Python < 3.13).

Covers: class decoration, function decoration, category=None, non-callable error,
invalid message type, coroutine marking, and __init_subclass__ forwarding.
"""

import warnings

import pytest


# ---------------------------------------------------------------------------
# Helper: force the backport path regardless of runtime Python version
# ---------------------------------------------------------------------------


def _get_deprecated_backport():
    """Import the backport ``deprecated`` class directly, even on 3.13+."""
    import importlib
    import types

    source = importlib.util.find_spec("maida._utils").origin
    mod = types.ModuleType("_utils_backport")
    # Trick the module into thinking we're on <3.13 so the class is defined
    code = open(source, encoding="utf-8").read()
    code = code.replace(
        "if _PY_VERSION < (3, 13):",
        "if True:",
    )
    exec(compile(code, source, "exec"), mod.__dict__)
    return mod.deprecated


@pytest.fixture()
def deprecated():
    return _get_deprecated_backport()


# ---------------------------------------------------------------------------
# 1. Decorating a callable (function)
# ---------------------------------------------------------------------------


def test_deprecated_function_emits_warning(deprecated):
    @deprecated("use new_fn instead")
    def old_fn(x):
        return x + 1

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = old_fn(5)
    assert result == 6
    assert len(w) == 1
    assert "use new_fn instead" in str(w[0].message)
    assert w[0].category is DeprecationWarning
    assert old_fn.__deprecated__ == "use new_fn instead"


# ---------------------------------------------------------------------------
# 2. Decorating a class
# ---------------------------------------------------------------------------


def test_deprecated_class_emits_warning_on_instantiation(deprecated):
    @deprecated("OldClass is deprecated")
    class OldClass:
        def __init__(self, val):
            self.val = val

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        obj = OldClass(42)
    assert obj.val == 42
    assert len(w) == 1
    assert "OldClass is deprecated" in str(w[0].message)
    assert OldClass.__deprecated__ == "OldClass is deprecated"


def test_deprecated_class_no_args(deprecated):
    """Class whose __init__ is object.__init__ and __new__ is object.__new__."""

    @deprecated("gone")
    class Simple:
        pass

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        obj = Simple()
    assert isinstance(obj, Simple)
    assert len(w) == 1


def test_deprecated_class_no_args_rejects_extra(deprecated):
    """object.__new__ raises TypeError when args are passed but __init__ is default."""

    @deprecated("gone")
    class NoInit:
        pass

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="takes no arguments"):
            NoInit(1)


# ---------------------------------------------------------------------------
# 3. category=None suppresses the warning and just sets __deprecated__
# ---------------------------------------------------------------------------


def test_deprecated_category_none_no_warning(deprecated):
    @deprecated("silent", category=None)
    def fn():
        return "ok"

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert fn() == "ok"
    assert len(w) == 0
    assert fn.__deprecated__ == "silent"


# ---------------------------------------------------------------------------
# 4. Non-callable, non-class argument raises TypeError
# ---------------------------------------------------------------------------


def test_deprecated_non_callable_raises(deprecated):
    d = deprecated("nope")
    with pytest.raises(TypeError, match="class or callable"):
        d(42)


# ---------------------------------------------------------------------------
# 5. Bad message type raises TypeError
# ---------------------------------------------------------------------------


def test_deprecated_bad_message_type(deprecated):
    with pytest.raises(TypeError, match="str"):
        deprecated(123)


# ---------------------------------------------------------------------------
# 6. Subclass of deprecated class triggers warning via __init_subclass__
# ---------------------------------------------------------------------------


def test_deprecated_class_subclass_warning(deprecated):
    @deprecated("Base is old")
    class Base:
        pass

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        class Child(Base):
            pass

    assert any("Base is old" in str(x.message) for x in w)


def test_deprecated_class_with_init_subclass(deprecated):
    """If the class defines __init_subclass__, the wrapper should call it."""
    calls = []

    @deprecated("ISC")
    class WithISC:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            calls.append(cls.__name__)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        class Sub(WithISC):
            pass

    assert "Sub" in calls
    assert any("ISC" in str(x.message) for x in w)


# ---------------------------------------------------------------------------
# 7. Coroutine detection
# ---------------------------------------------------------------------------


def test_deprecated_coroutine_marked(deprecated):
    import inspect

    @deprecated("old coro")
    async def old_coro():
        return 1

    assert inspect.iscoroutinefunction(old_coro)
    assert old_coro.__deprecated__ == "old coro"


# ---------------------------------------------------------------------------
# 8. __wrapped__ / functools.wraps metadata preserved
# ---------------------------------------------------------------------------


def test_deprecated_preserves_name(deprecated):
    @deprecated("old")
    def my_function():
        """My docstring."""
        pass

    assert my_function.__name__ == "my_function"
    assert my_function.__doc__ == "My docstring."
