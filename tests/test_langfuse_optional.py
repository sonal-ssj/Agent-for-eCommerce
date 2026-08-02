"""Langfuse is optional by construction. A fresh checkout must run the CLI,
the demo script, and the whole test suite with nothing but the pinned
requirements.txt installed — a missing key, or a missing `langfuse` package
entirely, must never break it."""
import subprocess
import sys

from agent.observability.langfuse_handler import build_callbacks


def test_no_callbacks_without_keys(monkeypatch):
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert build_callbacks() == []


def test_no_callbacks_with_only_one_key_set(monkeypatch):
    """Both keys are required — a partially configured environment must not
    half-enable tracing."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert build_callbacks() == []


def test_import_does_not_require_the_package(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    result = subprocess.run(
        [sys.executable, "-c",
         "from agent.observability.langfuse_handler import build_callbacks; "
         "assert build_callbacks() == []; print('ok')"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_broken_configuration_degrades_instead_of_raising(monkeypatch):
    """Keys are set but the langfuse package is not installed in this test
    environment (requirements.txt does not pin it) -- build_callbacks must
    swallow the resulting ImportError, not let it escape."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    assert build_callbacks() == []
