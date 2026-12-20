"""Exercise published scanner selection and the native consumer fixture gate."""

import json
import os
import sysconfig
from importlib.metadata import version
from pathlib import Path

import pytest
from research_repo_tools.process import run_command
from research_repo_tools.semgrep_tool import verify

ROOT = Path(__file__).resolve().parents[2]


def test_semgrep_telemetry_exports_and_propagates_locally(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the installed scanner and its own OpenTelemetry family without a network exporter."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    from semgrep.telemetry import Telemetry

    monkeypatch.setenv("SEMGREP_DEPLOYMENT_ENV", "test")
    telemetry = Telemetry()
    telemetry.configure(enabled=False, trace_endpoint=None)
    assert telemetry.resource is not None
    provider = TracerProvider(resource=telemetry.resource, shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        carrier: dict[str, str] = {}
        propagator = TraceContextTextMapPropagator()
        with provider.get_tracer("consumer").start_as_current_span("fixture") as span:
            expected = span.get_span_context()
            assert expected.is_valid
            assert telemetry.get_trace_id() == expected.trace_id
            propagator.inject(carrier)
        restored = trace.get_current_span(propagator.extract(carrier)).get_span_context()
        assert restored.trace_id == expected.trace_id
        assert restored.span_id == expected.span_id
        (exported,) = exporter.get_finished_spans()
        assert exported.context == expected
    finally:
        provider.shutdown()


def test_published_verifier_selects_the_declared_scanner() -> None:
    """Match the installed scanner and native executable against the project lock."""
    scanner = verify(ROOT)
    expected = Path(sysconfig.get_path("scripts")) / ("semgrep.exe" if os.name == "nt" else "semgrep")
    assert scanner.path.samefile(expected)
    assert scanner.version == version("semgrep")


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    [("print('blocked')", ""), ("print('allowed')", "expected finding not reported"), ("print('blocked')\nprint('blocked')", "unexpected finding")],
)
def test_native_fixture_gate_preserves_success_and_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, diagnostic: str) -> None:
    """The installed command rejects missing and extra findings through native scans."""
    configuration = tmp_path / "scanner.toml"
    configuration.write_text(
        '[semgrep]\nconfig = "rules.yaml"\nfixtures = "fixture.py"\nnamespace = "mcmc."\ncwd = "."\n',
        encoding="utf-8",
        newline="\n",
    )
    (tmp_path / "rules.yaml").write_text(
        json.dumps(
            {"rules": [{"id": "mcmc.fixture", "languages": ["python"], "message": "fixture violation", "severity": "ERROR", "pattern": "print('blocked')"}]}
        ),
        encoding="utf-8",
        newline="\n",
    )
    (tmp_path / "fixture.py").write_text(f"# ruleid: mcmc.fixture\n{source}\n# ok: mcmc.fixture\nprint('allowed')\n", encoding="utf-8", newline="\n")
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    for name in ("semgrep", "pysemgrep"):
        binary = ambient / name
        binary.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8", newline="\n")
        binary.chmod(0o755)
        if os.name == "nt":
            (ambient / f"{name}.cmd").write_text("@echo off\nexit /b 97\n", encoding="utf-8", newline="\n")
    monkeypatch.setenv("PATH", os.pathsep.join([str(ambient), os.environ["PATH"]]))
    result = run_command(
        "uv",
        ["run", "--locked", "--group", "dev", "research-repo-tools", "--config", str(configuration), "--root", str(tmp_path), "semgrep", "check-fixtures"],
        cwd=ROOT,
        env=dict(os.environ),
        timeout=120,
        check=False,
    )
    assert result.returncode == (1 if diagnostic else 0), result.stderr
    if diagnostic:
        assert "mcmc.fixture" in result.stderr
        assert diagnostic in result.stderr
    else:
        assert not result.stderr
