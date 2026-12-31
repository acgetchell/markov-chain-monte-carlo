"""MCMC's first-comparison boundary and shared report validation."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from research_repo_tools.cli import main
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.performance_reports import load_report_plan

from tests.tooling.support_evidence import RETAINED_V053, initial_report_configuration

ROOT = Path(__file__).resolve().parents[2]
REPORT = "docs/performance/current.md"
CONFIGURATION = "tooling/performance-report.toml"


def _project(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the actual recipe/configuration and the already locked test environment."""
    for name in (
        "justfile",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "tooling/measurement-release-signal.toml",
    ):
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    (root / CONFIGURATION).write_bytes(initial_report_configuration())
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", sys.prefix)


def _check(root: Path) -> subprocess.CompletedProcess[str]:
    """Run just performance-check in the fixture checkout and retain the exit status and both output streams."""
    executable = shutil.which("just")
    assert executable is not None
    return subprocess.run(  # noqa: S603 - resolved executable and fixed consumer recipe.
        [executable, "performance-check"],
        cwd=root,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )


def test_unrelated_recipes_ignore_unreadable_performance_pointer(tmp_path: Path) -> None:
    shutil.copyfile(ROOT / "justfile", tmp_path / "justfile")
    (tmp_path / "docs/performance/runs/latest.json").mkdir(parents=True)
    assert "cargo fmt" in dry_run(tmp_path, "fmt-check").stderr


def test_only_retained_v053_report_uses_the_original_declaration() -> None:
    """Offline checks reproduce v0.5.3, but explicit promotion always enforces the active policy."""
    assert not load_report_plan(ROOT, CONFIGURATION).changed_paths
    with pytest.raises(ValueError, match="scheduled acquisition declaration changed"):
        load_report_plan(ROOT, CONFIGURATION, payload=f"{RETAINED_V053}/run.json", manifest=f"{RETAINED_V053}/evidence.json")


def test_retained_measurement_requires_its_indexed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _project(tmp_path, monkeypatch)
    shutil.copyfile(ROOT / CONFIGURATION, tmp_path / CONFIGURATION)
    result = _check(tmp_path)
    assert result.returncode != 0
    assert "retained measurements require indexed runs" in result.stderr


def test_empty_active_series_passes_without_writing_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _project(tmp_path, monkeypatch)
    result = _check(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Report inventory: uninitialized." in result.stdout
    assert not (tmp_path / REPORT).exists()


@pytest.mark.parametrize(
    "artifact",
    [
        "docs/performance/runs/partial.comparison.json",
        "docs/performance/runs/unexpected.txt",
        "docs/performance/runs/empty-run",
        "target/bench-reports/preparation.json",
        "target/bench-reports/performance.run.json",
        "target/bench-reports/performance.evidence.json",
        "docs/assets/release-performance.csv",
        "docs/assets/release-performance.svg",
    ],
)
def test_new_namespace_rejects_every_orphan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], artifact: str) -> None:
    _project(tmp_path, monkeypatch)
    destination = tmp_path / artifact
    destination.parent.mkdir(parents=True)
    if destination.name == "empty-run":
        destination.mkdir()
    else:
        destination.write_bytes(b"incomplete output\r\n")
    assert main(["--root", str(tmp_path), "performance", "promote", "tooling/performance-report.toml", "--check"]) == 1
    diagnostic = capsys.readouterr().err
    assert "uninitialized report has orphaned inventory" in diagnostic
    assert artifact in diagnostic
    assert not (tmp_path / REPORT).exists()


def test_active_archive_must_be_a_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _project(tmp_path, monkeypatch)
    archive = tmp_path / "docs/performance/runs"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"invalid inventory")
    result = _check(tmp_path)
    assert result.returncode != 0
    assert "inventory directory must be a regular directory" in result.stderr


def test_active_archive_cannot_escape_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "checkout"
    _project(root, monkeypatch)
    config = root / CONFIGURATION
    config.write_bytes(config.read_bytes().replace(b'archive = "docs/performance/runs"', b'archive = "../outside"'))
    result = _check(root)
    assert result.returncode != 0
    assert "normalized repository-relative path: '../outside'" in result.stderr
    assert not (tmp_path / "outside").exists()
