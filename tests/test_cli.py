"""The CLI's own argument parsing must work with zero API keys set -- argparse
itself needs no network and no credentials. These are smoke tests only;
an actual conversational turn needs a real ANTHROPIC_API_KEY and is exercised
manually (see README.md), not in the automated suite."""
import subprocess
import sys


def test_cli_help_runs_without_api_keys():
    result = subprocess.run(
        [sys.executable, "-m", "agent.cli", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "--retriever" in result.stdout


def test_cli_rejects_an_unknown_retriever():
    result = subprocess.run(
        [sys.executable, "-m", "agent.cli", "--retriever", "magic"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_build_deps_wires_a_real_customer(tmp_path):
    """No LLM call happens here -- just confirms the dependency graph for a
    real fixture customer constructs cleanly (stores, retriever, manifest,
    tool client, tracer all wire up without error)."""
    from agent.cli import build_deps

    deps = build_deps("CUST-01", "bm25", str(tmp_path / "trace.jsonl"))
    assert deps.session.customer_id == "CUST-01"
    assert deps.session.risk_tier == "normal"
    assert deps.retriever.name == "bm25"


def test_build_deps_rejects_an_unknown_customer(tmp_path):
    import pytest

    from agent.cli import build_deps

    with pytest.raises(ValueError):
        build_deps("CUST-DOES-NOT-EXIST", "bm25", str(tmp_path / "trace.jsonl"))
