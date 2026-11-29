"""Exercise release command transport and the installed retained-draft handoff."""

import base64
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from research_repo_tools import draft_workflow, release_assets, release_drafts, release_evidence, release_publishing, release_validation
from research_repo_tools.cli import main as shared_main
from research_repo_tools.evidence import deterministic_json
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.process import run_command

from tests.tooling.support_evidence import COMMIT, POLICY, REPOSITORY, TOOLING_VERSION, EvidenceProvider, install_clean_checkout

TOOLING_REQUIREMENT = f"research-repo-tools=={TOOLING_VERSION}"
TOOLING_CUTOFF = "2026-11-27T20:53:45Z"

ROOT = Path(__file__).resolve().parents[2]
TAG = "v0.5.42"
WORKFLOW = ROOT / ".github/workflows/prepare-release.yml"
DRAFT_WRITER_ENV = {
    "GITHUB_REPOSITORY": REPOSITORY,
    "GITHUB_RUN_ID": "77",
    "GITHUB_RUN_ATTEMPT": "1",
    "GITHUB_EVENT_NAME": "push",
    "GITHUB_REF": f"refs/tags/{TAG}",
    "GITHUB_SHA": COMMIT,
    "RELEASE_TAG": TAG,
    "RELEASE_COMMIT": COMMIT,
    "HANDOFF_ID": "88",
    "HANDOFF_SHA256": "d" * 64,
    "VALIDATED_ATTEMPT": "1",
}


def bash_environment() -> dict[str, str]:
    """Keep user Bash startup files and options out of recorded workflow steps."""
    return {key: value for key, value in os.environ.items() if key not in {"BASH_ENV", "SHELLOPTS", "BASHOPTS"}}


def capture_uv_call(script: str, cwd: Path, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the real shell step with a recorder that preserves empty and quoted arguments."""
    return run_command(
        "bash",
        ["--noprofile", "--norc", "-euc", "uv() { printf '%s\\0' \"$@\"; }\n" + script],
        cwd=cwd,
        env=bash_environment() | environment,
        check=False,
    )


def release_arguments(stdout: str) -> list[str]:
    """Verify the pinned uv invocation and strip its prefix and final NUL, preserving empty release arguments."""
    arguments = stdout.split("\0")
    prefix = [
        "run",
        "--no-config",
        "--no-project",
        "--isolated",
        "--no-cache",
        "--managed-python",
        "--exclude-newer",
        TOOLING_CUTOFF,
        "--with",
        TOOLING_REQUIREMENT,
        "python",
        "-I",
        "-m",
        "research_repo_tools",
    ]
    assert arguments[: len(prefix)] == prefix
    assert arguments[-1] == ""
    return arguments[len(prefix) : -1]


def capture_draft_writer(cwd: Path, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the draft workflow's shell with a recording uv substitute and return the captured process result."""
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    script = next(step["run"] for step in workflow["jobs"]["prepare"]["steps"] if "run" in step)
    return capture_uv_call(script, cwd, environment)


def test_draft_verification_handoff_uses_the_installed_cli_path_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the workflow shell, then replay its evidence call with the real parser."""
    checkout, runner = tmp_path / "checkout with spaces", tmp_path / "runner temp"
    (checkout / "tooling").mkdir(parents=True)
    runner.mkdir()
    (checkout / "Cargo.toml").write_text('[package]\nname = "markov-chain-monte-carlo"\nversion = "0.5.42"\n', encoding="utf-8", newline="\n")
    (checkout / "pyproject.toml").write_text(
        '[tool.research-repo-tools.publishing]\nregistry = "crates-io"\npackage = "markov-chain-monte-carlo"\n'
        'repository = "acgetchell/markov-chain-monte-carlo"\n'
        'required-checks = [{name = "build", app-id = 15368}]\n',
        encoding="utf-8",
        newline="\n",
    )
    policy = (ROOT / "tooling/release-evidence.toml").read_bytes()
    (checkout / "tooling/release-evidence.toml").write_bytes(policy)
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    step = next(step for step in workflow["jobs"]["verify"]["steps"] if step.get("id") == "source")
    shell = (
        'git() { if [[ "$2" == rev-parse ]]; then printf "%s\\n" "$GITHUB_SHA"; else [[ "$2" == merge-base && "$3" == --is-ancestor ]]; fi; }\n' + step["run"]
    )
    output = runner / "github-output"
    output.touch()
    result = capture_uv_call(
        shell,
        checkout,
        {
            "GITHUB_WORKSPACE": checkout.as_posix(),
            "RUNNER_TEMP": runner.as_posix(),
            "RELEASE_TAG": TAG,
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_REF": f"refs/tags/{TAG}",
            "GITHUB_SHA": COMMIT,
            "GITHUB_REPOSITORY": REPOSITORY,
            "GITHUB_OUTPUT": output.as_posix(),
        },
    )
    assert result.returncode == 0, result.stderr
    arguments = release_arguments(result.stdout)
    assert arguments[:5] == ["--root", checkout.as_posix(), "release", "assets", "plan"]
    provider = EvidenceProvider()
    provider.install(monkeypatch)
    install_clean_checkout(monkeypatch, checkout, COMMIT)
    monkeypatch.setattr(draft_workflow, "api", provider.api)

    # Source/check gates have separate installed-CLI tests. Keep the planner,
    # signed native selection and durable output transaction real here.
    def source(_settings: object, tag: str, *, commit: str) -> str:
        assert tag == TAG
        assert commit == COMMIT
        return commit

    monkeypatch.setattr(draft_workflow, "check_release_source", source)
    monkeypatch.setattr(draft_workflow, "notes", lambda *_args: ("Original generated notes\r\n", "fixture"))
    assert shared_main(arguments) == 0
    assert output.read_bytes() == f"commit={COMMIT}\n".encode()
    handoff = json.loads((runner / "handoff/handoff.json").read_bytes())
    assert handoff["evidence_policy"].encode() == policy
    assert handoff["notes"] == "Original generated notes\r\n"
    selected = handoff["selection"]
    assert selected["run"]["id"] == 101
    assert selected["run"]["head_sha"] == COMMIT


@pytest.mark.parametrize("outcome", ["success", "automatic", "dispatch-failure", "missing", "wrong-tag", "malformed"])
def test_benchmark_recipe_forwards_one_tag_and_independent_transfer(tmp_path: Path, outcome: str) -> None:
    transfer = tmp_path / "owner's transfer $literal.json"
    data = {
        "schema": "research-repo-tools/release-asset-batch/v1",
        "state": "complete",
        "target": {"repository": REPOSITORY, "tag": TAG, "expected_title": TAG},
    }
    if outcome == "wrong-tag":
        data["target"]["tag"] = "v9.9.9"
    transfer.write_text("invalid" if outcome == "malformed" else json.dumps(data), encoding="utf-8", newline="\n")
    calls = tmp_path / "calls.json"
    provider = tmp_path / "provider.py"
    provider.write_text(
        "import json, os, pathlib, sys\n"
        'pathlib.Path(os.environ["FIXTURE_CALLS"]).write_text(json.dumps(sys.argv[1:]), encoding="utf-8", newline="\\n")\n'
        'sys.exit(int(os.environ["FIXTURE_STATUS"]))\n',
        encoding="utf-8",
        newline="\n",
    )
    script = tmp_path / "dispatch.sh"
    script.write_text(
        'sha256sum() { echo "fixture host has no GNU coreutils" >&2; return 127; }\n'
        f'gh() {{ {shlex.quote(Path(sys.executable).as_posix())} {shlex.quote(provider.as_posix())} "$@"; }}\n'
        'just() { [[ "$#" == 6 && "$1 $2 $3" == "--quiet _release-candidate record" '
        '&& -z "$4" && "$5 $6" == "--selection reviewed" ]] || return 90; '
        '[[ "$FIXTURE_AUTOMATIC" == true ]] || { echo "no original Step 1 owner selection" >&2; return 2; }; printf "%s\\n" "$FIXTURE_TRANSFER"; }\n'
        + dry_run(ROOT, "release-benchmarks", [TAG]).stderr,
        encoding="utf-8",
        newline="\n",
    )
    env = {key: value for key, value in os.environ.items() if key not in {"BASH_ENV", "SHELLOPTS", "BASHOPTS", "CANDIDATE_TRANSFER_FILE"}}
    env.update(FIXTURE_CALLS=calls.as_posix(), FIXTURE_STATUS="17" if outcome == "dispatch-failure" else "0")
    env.update(FIXTURE_AUTOMATIC=str(outcome == "automatic").lower(), FIXTURE_TRANSFER=transfer.as_posix())
    if outcome not in {"missing", "automatic"}:
        env["CANDIDATE_TRANSFER_FILE"] = transfer.as_posix()
    result = run_command("bash", ["--noprofile", "--norc", "-eu", script.as_posix()], cwd=tmp_path, env=env, check=False)
    if outcome in {"success", "automatic", "dispatch-failure"}:
        assert result.returncode == (17 if outcome == "dispatch-failure" else 0), result.stderr
        assert json.loads(calls.read_text(encoding="utf-8")) == [
            "workflow",
            "run",
            "release-benchmarks.yml",
            "--repo",
            REPOSITORY,
            "--ref",
            TAG,
            "-f",
            f"tag={TAG}",
            "-F",
            f"candidate=@{transfer.as_posix()}",
            "-f",
            f"digest={hashlib.sha256(transfer.read_bytes()).hexdigest()}",
        ]
    else:
        assert result.returncode != 0
        assert not calls.exists()
        if outcome == "missing":
            assert "no original Step 1 owner selection" in result.stderr


def test_benchmark_dispatch_requires_an_argument() -> None:
    result = run_command("just", ["release-benchmarks"], cwd=ROOT, check=False)
    assert result.returncode == 1
    assert "got 0 positional arguments" in result.stderr


def test_benchmark_dispatch_uses_the_explicit_owner_and_selection() -> None:
    command = dry_run(ROOT, "release-benchmarks", [TAG, "owner path", "renewed-ci"]).stderr
    assert "_release-candidate record 'owner path' --selection 'renewed-ci'" in command


@pytest.mark.parametrize("tag", ["", "main", "v01.2.3", "v1.2.3; touch injected"])
def test_benchmark_dispatch_rejects_noncanonical_or_shell_tags(tmp_path: Path, tag: str) -> None:
    script = tmp_path / "invalid-tag.sh"
    script.write_text("gh() { exit 91; }\n" + dry_run(ROOT, "release-benchmarks", [tag]).stderr, encoding="utf-8", newline="\n")
    result = run_command("bash", ["--noprofile", "--norc", "-eu", script.as_posix()], cwd=tmp_path, check=False)
    assert result.returncode == 2
    assert "A canonical stable tag is required" in result.stderr
    assert not (tmp_path / "injected").exists()


def draft_provider(state: dict[str, Any], args: list[str]) -> bytes:
    """Serve release observations while retaining requests and exact notes."""
    assert args[0] == "api"
    if "POST" in args:
        request = json.loads(Path(args[-1]).read_bytes())
        state["posts"].append(request)
        state["release"] = {**request, "id": 42, "url": f"https://api.github.com/repos/{REPOSITORY}/releases/42", "immutable": False, "assets": []}
        return json.dumps(state["release"]).encode()
    endpoint = args[-1]
    if endpoint.endswith("releases?per_page=100"):
        return json.dumps([[state["release"]] if state["release"] else []]).encode()
    if endpoint.endswith("releases/42"):
        return json.dumps(state["release"]).encode()
    if endpoint.endswith("releases/42/assets?per_page=100"):
        return b"[[]]"
    if endpoint.endswith(f"git/ref/tags/{TAG}"):
        return json.dumps({"ref": f"refs/tags/{TAG}", "object": {"type": "tag", "sha": "b" * 40}}).encode()
    assert endpoint.endswith("git/tags/" + "b" * 40), args
    return json.dumps({"sha": "b" * 40, "object": {"type": "commit", "sha": COMMIT}}).encode()


@pytest.fixture
def draft_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Keep the real evidence verifier, draft CLI, receipt and workflow shell."""
    provider = EvidenceProvider()
    provider.install(monkeypatch)
    selection = release_evidence.verify_release_evidence(POLICY, "0.5.42", COMMIT, lambda endpoint: provider.api(endpoint, repository=REPOSITORY))
    notes = b"Generated notes with `code`, $literal and CRLF\r\n"
    current = {
        "id": 77,
        "workflow_id": 9,
        "run_attempt": 1,
        "event": "push",
        "head_branch": TAG,
        "head_sha": COMMIT,
        "path": ".github/workflows/prepare-release.yml",
        "name": "Prepare GitHub release",
        "pull_requests": [],
        "repository": {"id": 11, "full_name": REPOSITORY},
        "head_repository": {"id": 11, "full_name": REPOSITORY},
        "status": "in_progress",
        "conclusion": None,
    }
    artifact = {
        "id": 88,
        "expired": False,
        "name": "draft-handoff-77-1",
        "digest": "sha256:" + "d" * 64,
        "size_in_bytes": 512,
        "workflow_run": {"id": 77, "head_branch": TAG, "head_sha": COMMIT, "repository_id": 11, "head_repository_id": 11},
    }
    state: dict[str, Any] = {"release": None, "posts": [], "current": current, "artifact": artifact, "history": [deepcopy(current)]}
    for key, value in DRAFT_WRITER_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    workflow_bytes = WORKFLOW.read_bytes()
    workflow_source = {
        "type": "file",
        "path": ".github/workflows/prepare-release.yml",
        "encoding": "base64",
        "size": len(workflow_bytes),
        "sha": hashlib.sha1(b"blob " + str(len(workflow_bytes)).encode() + b"\0" + workflow_bytes, usedforsecurity=False).hexdigest(),
        "content": base64.b64encode(workflow_bytes).decode(),
    }
    job = {
        "id": 91,
        "name": "verify",
        "run_id": 77,
        "run_attempt": 1,
        "head_branch": TAG,
        "head_sha": COMMIT,
        "status": "completed",
        "conclusion": "success",
        "labels": ["ubuntu-latest"],
        "steps": [{"name": "Verify tagged source and freeze native evidence and notes", "number": 1, "status": "completed", "conclusion": "success"}],
    }

    responses = {
        "actions/artifacts/88": artifact,
        "actions/runs/77": current,
        "actions/workflows/9/runs?per_page=100&page=1": {"workflow_runs": state["history"]},
        "actions/workflows/prepare-release.yml": {
            "id": 9,
            "path": ".github/workflows/prepare-release.yml",
            "name": "Prepare GitHub release",
            "state": "active",
        },
        f"contents/.github/workflows/prepare-release.yml?ref={COMMIT}": workflow_source,
        "actions/runs/77/attempts/1/jobs?per_page=100&page=1": {"jobs": [job]},
    }

    def api(endpoint: str, *, repository: str) -> Any:
        assert repository == REPOSITORY
        return deepcopy(responses[endpoint]) if endpoint in responses else provider.api(endpoint, repository=repository)

    def download(repository: str, _artifact: object, destination: Path, names: tuple[str, ...], **_bounds: int) -> None:
        assert repository == REPOSITORY
        assert names == ("handoff.json",)
        destination.mkdir(exist_ok=True)
        (destination / "handoff.json").write_bytes(
            deterministic_json(
                {
                    "schema": "research-repo-tools/draft-handoff/v1",
                    "repository": REPOSITORY,
                    "source": {"ref": f"refs/tags/{TAG}", "commit": COMMIT},
                    "event": "push",
                    "title": TAG,
                    "notes": notes.decode(),
                    "evidence_policy": (ROOT / "tooling/release-evidence.toml").read_text(encoding="utf-8"),
                    "selection": json.loads(selection),
                    "checks": [{"name": "build", "app_id": 15368}],
                }
            )
        )

    def gh(_root: Path, args: list[str]) -> bytes:
        return draft_provider(state, args)

    monkeypatch.setattr(release_validation, "api", api)
    monkeypatch.setattr(release_drafts, "api", api)
    monkeypatch.setattr(draft_workflow, "api", api)
    monkeypatch.setattr(draft_workflow, "download_artifact", download)
    source_responses = {
        "": {"full_name": REPOSITORY, "default_branch": "main"},
        "branches/main": {"name": "main", "protected": True},
        f"compare/{COMMIT}...main": {"status": "identical"},
        f"commits/{COMMIT}/check-runs?filter=latest&per_page=100": [
            {
                "total_count": 1,
                "check_runs": [
                    {"id": 17, "name": "build", "head_sha": COMMIT, "app": {"id": 15368}, "status": "completed", "conclusion": "success"},
                ],
            }
        ],
    }
    monkeypatch.setattr(release_publishing, "_api", lambda _root, _repo, endpoint, **_kwargs: source_responses[endpoint])
    monkeypatch.setattr(release_drafts, "_api", lambda _root, _repo, endpoint, **_kwargs: source_responses[endpoint])
    monkeypatch.setattr(release_publishing, "_remote_commit", lambda *_args: COMMIT)
    monkeypatch.setattr(release_assets, "_gh", gh)
    monkeypatch.setattr(release_drafts, "_gh", gh)

    def run_writer() -> int:
        result = capture_draft_writer(tmp_path, DRAFT_WRITER_ENV)
        assert result.returncode == 0, result.stderr
        arguments = release_arguments(result.stdout)
        assert arguments[:3] == ["release", "assets", "prepare-authenticated"]
        with monkeypatch.context() as cli:
            # Step 2 must never launch builds, tests or acquisition, even on retries.
            cli.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("draft inspection must launch no build/test/acquisition command"))
            return shared_main(arguments)

    return {**state, "provider": provider, "run_writer": run_writer}


@pytest.mark.parametrize("suffix", ["", "@refs/tags/" + TAG, "@" + TAG])
def test_actual_writer_creates_once_and_retains_exact_draft(draft_handoff: dict[str, Any], tmp_path: Path, suffix: str) -> None:
    draft_handoff["current"]["path"] += suffix
    assert draft_handoff["run_writer"]() == 0
    original = (tmp_path / "draft-state/draft-receipt.json").read_bytes()
    assert draft_handoff["run_writer"]() == 0
    assert len(draft_handoff["posts"]) == 1
    assert (tmp_path / "draft-state/draft-receipt.json").read_bytes() == original
    assert {path.name for path in (tmp_path / "draft-state").iterdir()} == {"producer.json", "handoff.json", "draft-receipt.json", "target.json"}
    target = release_assets.parse_release_target((tmp_path / "draft-state/target.json").read_bytes())
    assert (target.tag, target.commit, target.release_id, target.expected_title) == (TAG, COMMIT, 42, TAG)


@pytest.mark.parametrize(("journal", "has_target"), [("pending", False), ("captured", False), ("captured", True)])
def test_recovery_workflow_authenticates_original_state_without_creating_a_second_draft(
    draft_handoff: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, *, has_target: bool
) -> None:
    assert draft_handoff["run_writer"]() == 0
    original = tmp_path / "draft-state"
    draft_handoff["current"].update(status="completed", conclusion="failure")
    state = {file.name: file.read_bytes() for file in original.iterdir()}
    if not has_target:
        state.pop("target.json")
    if journal == "pending":
        state["draft-receipt.json"] = deterministic_json(json.loads(state["draft-receipt.json"]) | {"state": "pending", "release_id": None})
    original_api = release_validation.api

    def api(endpoint: str, *, repository: str) -> Any:
        if endpoint == "actions/runs/79":
            return {"id": 79, "run_attempt": 1, "repository": {"full_name": REPOSITORY}}
        if endpoint == "actions/artifacts/89":
            return draft_handoff["artifact"] | {"id": 89, "name": "draft-state-77-1", "digest": "sha256:" + "f" * 64}
        return original_api(endpoint, repository=repository)

    def download(repository: str, artifact: dict[str, Any], destination: Path, names: tuple[str, ...], **_bounds: int) -> None:
        assert (repository, artifact["id"], set(names)) == (REPOSITORY, 89, set(state))
        destination.mkdir()
        for name in names:
            (destination / name).write_bytes(state[name])

    monkeypatch.setattr(release_validation, "api", api)
    monkeypatch.setattr(release_validation, "download_artifact", download)
    recovered = tmp_path / "recovery job"
    recovered.mkdir()
    monkeypatch.chdir(recovered)
    inputs = {
        "TAG": TAG,
        "COMMIT": COMMIT,
        "ORIGINAL_RUN": "77",
        "STATE_ARTIFACT": "89",
        "STATE_SHA256": "f" * 64,
        "RELEASE_ID": "42",
        "HAS_TARGET": json.dumps(has_target),
        "GITHUB_RUN_ID": "79",
    }
    for key, value in inputs.items():
        monkeypatch.setenv(key, value)
    workflow = yaml.safe_load((ROOT / ".github/workflows/recover-release-draft.yml").read_bytes())
    script = next(step["run"] for step in workflow["jobs"]["recover"]["steps"] if "run" in step)
    # Capture the Python program actually supplied to the isolated interpreter.
    source = run_command("bash", ["--noprofile", "--norc", "-euc", "uv() { cat; }\n" + script], cwd=recovered, env=bash_environment()).stdout
    program = recovered / "workflow.py"
    program.write_text(source, encoding="utf-8", newline="\n")
    runpy.run_path(str(program))
    assert len(draft_handoff["posts"]) == 1
    for name in ("draft-receipt.json", "target.json"):
        assert (recovered / "draft-state" / name).read_bytes() == (original / name).read_bytes()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("GITHUB_REF", "refs/tags/v0.5.43"),
        ("GITHUB_SHA", "b" * 40),
        ("GITHUB_RUN_ATTEMPT", "2"),
        ("GITHUB_RUN_ATTEMPT", "01"),
        ("VALIDATED_ATTEMPT", "01"),
    ],
    ids=["ref", "commit", "attempt", "attempt-spelling", "validated-attempt"],
)
def test_writer_rejects_drifted_tag_push_before_invoking_uv(tmp_path: Path, variable: str, value: str) -> None:
    result = capture_draft_writer(tmp_path, DRAFT_WRITER_ENV | {variable: value})
    assert result.returncode == 2
    assert "original exact tag push" in result.stderr
    assert result.stdout == ""
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("artifact", "handoff artifact differs from independent ID/digest assertions"),
        ("digest", "handoff artifact differs from independent ID/digest assertions"),
        ("expired", "missing, expired or mismatched draft-handoff"),
        ("history", "missing or ambiguous original tag-push run"),
        ("workflow", "expected the exact source's original tag-push run"),
        ("native", "did not succeed"),
    ],
)
def test_writer_rejects_changed_handoff_without_creating_a_draft(
    draft_handoff: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: str, diagnostic: str
) -> None:
    if failure in {"artifact", "digest", "expired"}:
        key, value = {"artifact": ("id", 89), "digest": ("digest", "sha256:" + "e" * 64), "expired": ("expired", True)}[failure]
        draft_handoff["artifact"][key] = value
    elif failure == "history":
        draft_handoff["history"].append({**draft_handoff["current"], "id": 76})
    elif failure == "workflow":
        draft_handoff["current"]["path"] = ".github/workflows/other.yml"
    else:
        draft_handoff["provider"].jobs[0]["conclusion"] = "failure"
    assert draft_handoff["run_writer"]() == 1
    assert diagnostic in capsys.readouterr().err
    assert draft_handoff["posts"] == []
    assert not (tmp_path / "draft-state").exists()


def test_draft_workflow_keeps_the_writer_isolated_and_recovery_explicit() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    assert workflow[True] == {"push": {"tags": ["v*"]}}
    assert workflow["concurrency"] == {"group": "release-draft-${{ github.repository }}-${{ github.ref_name }}", "cancel-in-progress": False}
    writer = workflow["jobs"]["prepare"]
    assert writer["needs"] == "verify"
    assert writer["permissions"] == {"actions": "read", "contents": "write"}
    assert all(not step.get("uses", "").startswith("./") and "checkout@" not in step.get("uses", "") for step in writer["steps"])
    step = writer["steps"][1]
    assert step["shell"] == "bash"
    assert step["working-directory"] == "${{ runner.temp }}"
    assert writer["steps"][-1]["if"] == "always()"
    assert "draft-state/*" in writer["steps"][-1]["with"]["path"]
    assert "draft-state/draft-receipt.json" in writer["steps"][-2]["with"]["path"]
    assert all(step.get("with", {}).get("enable-cache", False) is False for step in writer["steps"])


def test_dependency_audit_push_checks_branches_while_release_preparation_checks_tags() -> None:
    audit = yaml.safe_load((ROOT / ".github/workflows/audit.yml").read_bytes())[True]
    assert audit["push"] == {"branches": ["**"], "paths": audit["pull_request"]["paths"]}
    assert "**/Cargo.lock" in audit["push"]["paths"]
    assert audit["schedule"] == [{"cron": "0 6 * * 1"}]
    assert "workflow_dispatch" in audit
    preparation = yaml.safe_load(WORKFLOW.read_bytes())[True]
    assert preparation == {"push": {"tags": ["v*"]}}
    steps = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["verify"]["steps"]
    assert any(step.get("run") == "just release-dependency-builds" for step in steps)


def test_draft_workflow_avoids_actionlint_prestart_pipe_deadlock() -> None:
    """The pinned linter writes Bash scripts before starting their pipe reader."""
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "run" in step and step.get("shell", "bash").split()[0] in {"bash", "sh"}:
                payload = ("set -eo pipefail\n" + step["run"] + "\n").encode("utf-8")
                assert len(payload) <= 4096, f"{step['name']} sends {len(payload)} bytes to actionlint's pre-start Windows pipe"
