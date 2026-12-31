"""Check the installed release controller against MCMC's deployed workflow contracts."""

import os
import tomllib
from pathlib import Path

import pytest
import yaml
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.process import run_command

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/prepare-release.yml"


@pytest.mark.parametrize(
    ("recipe", "operation", "arguments"),
    [
        ("release-evidence", "evidence accept", []),
        ("release-preflight", "workflow preflight", []),
        ("release-stage", "workflow stage", ["--recover-draft", "17", "23"]),
        ("release-benchmarks", "workflow benchmarks", ["v0.5.4", "--recover-run", "53"]),
        ("release-benchmarks", "workflow benchmarks", ["v0.5.4", "--resume-fetch", "53"]),
        ("release-inspect", "workflow inspect", ["v0.5.4"]),
        ("release-review", "workflow review", ["v0.5.4"]),
        ("release-publish", "workflow publish", ["v0.5.4"]),
        ("release-recover-event", "workflow recover-event", ["v0.5.4", "--run-id", "41", "--target-dir", "target"]),
        ("release-upload", "workflow upload", ["v0.5.4", "71"]),
        ("release-verify", "workflow verify", ["v0.5.4"]),
    ],
)
def test_recipes_select_the_shared_locked_controller(recipe: str, operation: str, arguments: list[str]) -> None:
    command = dry_run(ROOT, recipe, arguments).stderr
    assert "release-run --exec-uv " in command
    assert ".controllers/" in command.replace("\\", "/")
    assert "--locked --active --only-group tooling" in command
    assert f"release {operation}" in command


def test_draft_policy_names_the_original_workflow_jobs_and_journals() -> None:
    policy = tomllib.loads((ROOT / "tooling/draft-receipt.toml").read_text(encoding="utf-8"))
    workflow = yaml.safe_load((ROOT / policy["workflow"]).read_bytes())
    assert workflow["name"] == policy["workflow-name"]
    for requirement in policy["jobs"]:
        job = workflow["jobs"][requirement["name"]]
        assert [job["runs-on"]] == requirement["runner-labels"]
        assert set(requirement["steps"]) <= {step.get("name") for step in job["steps"]}
    writer = workflow["jobs"]["prepare"]
    assert writer["needs"] == "verify"
    assert writer["permissions"]["contents"] == "write"
    assert all("checkout@" not in step.get("uses", "") for step in writer["steps"])
    assert writer["steps"][-1]["if"] == writer["steps"][-2]["if"] == "always()"
    assert "draft-state/*" in writer["steps"][-1]["with"]["path"]
    assert "draft-state/draft-receipt.json" in writer["steps"][-2]["with"]["path"]


def test_benchmark_jobs_allow_the_full_github_read_budget() -> None:
    workflow = yaml.safe_load((WORKFLOW.parent / "release-benchmarks.yml").read_bytes())
    # Retrieval has a shared 300-minute deadline for inventory checks and downloads.
    assert workflow["jobs"]["fetch"]["timeout-minutes"] >= 300 + 30
    confirm = workflow["jobs"]["confirm-draft"]
    # Confirmation reads the release, assets, tag ref and at most five tag objects.
    # Leave room for setup, retry delays and the transient-read marker.
    read_minutes = (3 + 5) * 3 * 10
    assert confirm["timeout-minutes"] >= read_minutes + 30


def test_publication_event_and_registry_dispatch_bind_the_original_receipts() -> None:
    policy = tomllib.loads((ROOT / "tooling/release-workflow.toml").read_text(encoding="utf-8"))
    benchmark = yaml.safe_load((ROOT / ".github/workflows" / policy["benchmark-workflow"]).read_bytes())
    registry = yaml.safe_load((ROOT / policy["registry-workflow"]).read_bytes())
    event = yaml.safe_load((ROOT / ".github/workflows/verify-release.yml").read_bytes())
    assert event[True] == {"release": {"types": ["published"]}}
    assert event["name"] == "Verify published GitHub release"
    verifier = event["jobs"]["published-release"]
    assert verifier["runs-on"] == "ubuntu-24.04"
    assert any("release workflow event-receipt" in step.get("run", "") for step in verifier["steps"])
    upload, retry, retain = verifier["steps"][-3:]
    assert upload["with"]["name"] == "published-release-${{ github.run_id }}-${{ github.run_attempt }}"
    assert upload["with"]["path"] == "${{ runner.temp }}/published-release.json"
    assert upload["with"]["overwrite"] is False
    assert retry["with"] == upload["with"]
    assert retry["uses"] == upload["uses"]
    assert retry["if"] == "steps.upload.outcome == 'failure'"
    assert upload["continue-on-error"] is retry["continue-on-error"] is True
    assert 0 < upload["timeout-minutes"] == retry["timeout-minutes"] <= 2
    assert verifier["timeout-minutes"] >= 20 + sum(step["timeout-minutes"] for step in (upload, retry, retain))
    assert retain["name"] == "Retain published release receipt"
    assert retain["env"]["UPLOAD"] == "${{ steps.upload.outcome }}"
    assert retain["env"]["RETRY"] == "${{ steps.retry.outcome }}"
    for workflow, inputs in ((benchmark, {"tag", "transfer", "digest"}), (registry, {"tag", "transfer", "proof"})):
        assert set(workflow[True]["workflow_dispatch"]["inputs"]) == inputs
    assert policy["benchmark-asset"] == "markov-chain-monte-carlo-v{version}-criterion-baseline.tar.gz"
    assert policy["native-policy"] == "tooling/release-evidence.toml"


@pytest.mark.parametrize(
    ("outcome", "downloads", "status"),
    [("uploaded", 0, 0), ("retried", 0, 0), ("lost-response", 1, 0), ("transient", 2, 0), ("different", 1, 1), ("absent", 3, 1)],
)
def test_retention_reconciles_only_original_receipt_bytes(tmp_path: Path, outcome: str, downloads: int, status: int) -> None:
    workflow = yaml.safe_load((WORKFLOW.parent / "verify-release.yml").read_bytes())
    retain = workflow["jobs"]["published-release"]["steps"][-1]
    assert 0 < retain["timeout-minutes"] <= 3
    receipt = tmp_path / "published-release.json"
    receipt.write_bytes(b'{"release_id":42}\n')
    provider = """RUNNER_TEMP=$PWD
    calls=0
    sleep() { :; }
    timeout() { [[ "$1" == 45s ]] || return 98; shift; "$@"; }
    gh() {
        calls=$((calls + 1))
        [[ "$#" == 9 && "${*:1:5}" == "run download 123 --repo acgetchell/markov-chain-monte-carlo" ]] || return 92
        [[ "${*:6:3}" == "--name published-release-123-1 --dir" && -d "$9" && ! -e "$9/published-release.json" ]] || return 92
        case "$OUTCOME" in
            transient) if [[ "$calls" == 1 ]]; then echo partial > "$9/published-release.json"; return 93; fi ;;
            different) printf other > "$9/published-release.json"; return 0 ;;
            absent) return 93 ;;
        esac
        cp published-release.json "$9/"
    }
"""
    env = os.environ | {
        "OUTCOME": outcome,
        "GITHUB_REPOSITORY": "acgetchell/markov-chain-monte-carlo",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
        "UPLOAD": "success" if outcome == "uploaded" else "failure",
        "RETRY": {"uploaded": "skipped", "retried": "success"}.get(outcome, "failure"),
    }
    result = run_command("bash", ["-euc", provider + retain["run"]], cwd=tmp_path, env=env, check=False)
    assert result.returncode == status, result.stderr
    assert len(list(tmp_path.glob("retained-receipt.*"))) == downloads


def test_dependency_audit_push_checks_branches_while_release_preparation_checks_tags() -> None:
    audit = yaml.safe_load((ROOT / ".github/workflows/audit.yml").read_bytes())[True]
    assert audit["push"] == {"branches": ["**"], "paths": audit["pull_request"]["paths"]}
    assert "**/Cargo.lock" in audit["push"]["paths"]
    assert audit["schedule"] == [{"cron": "0 6 * * 1"}]
    assert "workflow_dispatch" in audit
    preparation = yaml.safe_load(WORKFLOW.read_bytes())[True]
    assert preparation == {"push": {"tags": ["v*"]}}
    steps = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["verify"]["steps"]
    assert any("research-repo-tools release dependency-builds" in step.get("run", "") for step in steps)


def test_draft_workflow_avoids_actionlint_prestart_pipe_deadlock() -> None:
    """The pinned linter writes Bash scripts before starting their pipe reader."""
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "run" in step and step.get("shell", "bash").split()[0] in {"bash", "sh"}:
                payload = ("set -eo pipefail\n" + step["run"] + "\n").encode("utf-8")
                assert len(payload) <= 4096, f"{step['name']} sends {len(payload)} bytes to actionlint's pre-start Windows pipe"
