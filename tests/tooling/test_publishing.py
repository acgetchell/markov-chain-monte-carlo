"""Exercise markov-chain-monte-carlo's published release contract without credentials or uploads."""

import json
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from research_repo_tools import changelog, config, dependency_provenance, release_publishing
from research_repo_tools.cli import main
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.process import run_command
from research_repo_tools.registry import PublishedCrate, RegistryVersion
from research_repo_tools.release_assets import ReleaseTarget, serialize_release_target
from research_repo_tools.release_publishing import require_checks

from tests.tooling.support_evidence import TOOLING_VERSION, install_clean_checkout

REPO_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "acgetchell/markov-chain-monte-carlo"
COMMIT = "a" * 40
WORKFLOW = REPO_ROOT / ".github/workflows/publish-crates.yml"
POLICY = config.load(root=REPO_ROOT)
VERSION = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
TAG = f"v{VERSION}"
CHECKS = (
    "repository-tooling",
    "build (ubuntu-latest)",
    "build (macos-latest)",
    "build (windows-latest)",
    "Clippy SARIF Analysis",
    "Repository Rule SARIF Analysis",
)


def test_publishing_policy_requires_native_scientific_gates_and_the_criterion_asset() -> None:
    assert POLICY.release.published_dependencies == ("research-repo-tools",)
    assert POLICY.publishing is not None
    assert (POLICY.publishing.registry, POLICY.publishing.package, POLICY.publishing.repository) == (
        "crates-io",
        "markov-chain-monte-carlo",
        "acgetchell/markov-chain-monte-carlo",
    )
    assert tuple((check.name, check.app_id) for check in POLICY.publishing.required_checks) == tuple((name, 15368) for name in CHECKS)
    assert POLICY.publishing.required_assets == ("markov-chain-monte-carlo-v{version}-criterion-baseline.tar.gz", "markov-chain-monte-carlo-{version}.crate")
    assert POLICY.publishing.expected_title == "tag"
    assert POLICY.publishing.generated_notes
    assert POLICY.publishing.require_immutable


@pytest.fixture
def release_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Supply only provider/read-only Git evidence to the installed release CLI."""
    event = {
        "action": "published",
        "repository": {"full_name": "acgetchell/markov-chain-monte-carlo"},
        "release": {"id": 42, "tag_name": TAG, "draft": False, "prerelease": False},
    }
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(event), encoding="utf-8", newline="\n")
    for key, value in {
        "GITHUB_EVENT_NAME": "release",
        "GITHUB_REPOSITORY": "acgetchell/markov-chain-monte-carlo",
        "GITHUB_SHA": COMMIT,
        "GITHUB_REF": f"refs/tags/{TAG}",
        "GITHUB_EVENT_PATH": str(event_file),
    }.items():
        monkeypatch.setenv(key, value)

    def git(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args in (["--no-pager", "rev-parse", "HEAD"], ["--no-pager", "status", "--porcelain", "--untracked-files=all"])
        return subprocess.CompletedProcess(args, 0, stdout=COMMIT if "rev-parse" in args else "", stderr="")

    checks = [
        {"id": index, "name": name, "head_sha": COMMIT, "app": {"id": 15368}, "status": "completed", "conclusion": "success"}
        for index, name in enumerate(CHECKS, 1)
    ]
    responses: dict[str, object] = {
        "": {"full_name": "acgetchell/markov-chain-monte-carlo", "default_branch": "main"},
        "branches/main": {"name": "main", "protected": True},
        f"compare/{COMMIT}...main": {"status": "identical"},
        f"commits/{COMMIT}/check-runs?filter=latest&per_page=100": [{"total_count": len(checks), "check_runs": checks}],
    }
    monkeypatch.setattr(release_publishing, "run_git_command", git)

    # These fixtures model a published supplier while testing native release
    # identities. Separate consumer tests exercise the real development-pin gate.
    def published(root: Path, *, packages: tuple[str, ...] | None = None) -> tuple[dependency_provenance.DependencyIdentity, ...]:
        assert root == REPO_ROOT
        assert packages == ("research-repo-tools",)
        return (dependency_provenance.DependencyIdentity("research-repo-tools", TOOLING_VERSION, "https://pypi.org/simple"),)

    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", published)
    install_clean_checkout(monkeypatch, REPO_ROOT, COMMIT)
    monkeypatch.setattr(release_publishing, "_api", lambda _root, _repo, endpoint, **_kwargs: responses[endpoint])
    monkeypatch.setattr(release_publishing, "_remote_commit", lambda *_args: COMMIT)
    release = release_publishing.GitHubRelease(
        repository="acgetchell/markov-chain-monte-carlo",
        tag=TAG,
        identifier=42,
        draft=False,
        immutable=True,
        prerelease=False,
        assets=(
            (f"markov-chain-monte-carlo-{TAG}-criterion-baseline.tar.gz", 7, 100, "b" * 64),
            (f"markov-chain-monte-carlo-{VERSION}.crate", 8, 120, "c" * 64),
        ),
        asset_states=((7, "uploaded"), (8, "uploaded")),
        title=TAG,
        body=changelog.notes(POLICY, TAG)[0],
    )
    monkeypatch.setattr(release_publishing, "lookup_release", lambda *_args: release)
    return {"checks": checks, "release": release, "event_file": event_file}


@pytest.mark.usefixtures("release_event")
def test_installed_gate_accepts_actual_metadata_and_required_native_results() -> None:
    assert main(["--root", str(REPO_ROOT), "release", "gate", TAG]) == 0


@pytest.mark.parametrize("name", CHECKS)
def test_each_configured_native_check_is_required(release_event: dict[str, Any], capsys: pytest.CaptureFixture[str], name: str) -> None:
    check = next(item for item in release_event["checks"] if item["name"] == name)
    check["name"] = "unrelated check"
    assert main(["--root", str(REPO_ROOT), "release", "gate", TAG]) == 1
    diagnostic = capsys.readouterr().err
    assert f"Unmet release checks on exact commit {COMMIT}:" in diagnostic
    assert f"required check {name!r} (app ID 15368): missing" in diagnostic


@pytest.mark.parametrize(("immutable", "diagnostic"), [(False, "must be immutable"), (None, "lifecycle fields")])
def test_installed_gate_requires_immutable_publication(
    release_event: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *, immutable: bool | None, diagnostic: str
) -> None:
    release = replace(release_event["release"], immutable=immutable)
    monkeypatch.setattr(release_publishing, "lookup_release", lambda *_args: release)
    assert main(["--root", str(REPO_ROOT), "release", "gate", TAG]) == 1
    assert diagnostic in capsys.readouterr().err


@pytest.mark.parametrize("mismatch", ["title", "notes", "crlf"])
def test_installed_gate_checks_generated_body_and_title(
    release_event: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mismatch: str
) -> None:
    release = release_event["release"]
    body = release.body.replace("\n", "\r\n") if mismatch == "crlf" else "wrong" if mismatch == "notes" else release.body
    release = replace(release, title="wrong" if mismatch == "title" else TAG, body=body)
    monkeypatch.setattr(release_publishing, "lookup_release", lambda *_args: release)
    assert main(["--root", str(REPO_ROOT), "release", "gate", TAG]) == (0 if mismatch == "crlf" else 1)
    if mismatch != "crlf":
        assert ("release title differs" if mismatch == "title" else "release body differs") in capsys.readouterr().err


@pytest.mark.parametrize("drift", ["none", "notes", "tag", "registry-checksum", "missing-crate"])
def test_post_upload_verification_rechecks_the_reviewed_release(
    release_event: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], drift: str
) -> None:
    release = release_event["release"]
    if drift == "missing-crate":
        release = replace(release, assets=release.assets[:1], asset_states=release.asset_states[:1])
    commit = COMMIT
    target = tmp_path / "owner's approved target.json"
    target.write_bytes(serialize_release_target(ReleaseTarget(REPOSITORY, TAG, release.identifier, commit, TAG)))

    def wait(registry: str, package: str, version: str, *, attempts: int, interval: int) -> RegistryVersion:
        nonlocal release, commit
        assert (registry, package, version, attempts, interval) == ("crates-io", "markov-chain-monte-carlo", VERSION, 7, 10)
        if drift == "notes":
            release = replace(release, body="Edited after upload\n")
        elif drift == "tag":
            commit = "b" * 40
        checksum = ("d" if drift == "registry-checksum" else "c") * 64
        return RegistryVersion(package=package, version=version, status=PublishedCrate(checksum))

    monkeypatch.setattr(release_publishing, "lookup_release", lambda *_args: release)
    monkeypatch.setattr(release_publishing, "_remote_commit", lambda *_args: commit)
    monkeypatch.setattr(release_publishing, "wait_for_version", wait)
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    script = workflow["jobs"]["publish"]["steps"][-1]["run"]
    values = {"$RELEASE_TAG": TAG, "$RUNNER_TEMP/target.json": str(target)}
    command = [values.get(arg, arg) for arg in shlex.split(script.replace("\\\n", ""))]
    assert main(["--root", str(REPO_ROOT), *command[command.index("release") :]]) == (0 if drift == "none" else 1)
    if drift != "none":
        diagnostic = {
            "notes": "release body differs from generated changelog notes",
            "tag": "published tag differs from captured source",
            "registry-checksum": "expected " + "c" * 64 + " from the retained .crate",
            "missing-crate": f"required release asset 'markov-chain-monte-carlo-{VERSION}.crate' is missing, empty or incomplete",
        }[drift]
        assert diagnostic in capsys.readouterr().err


def test_release_notes_stdout_excludes_setup_diagnostics() -> None:
    # The real notes recipe must produce only the installed generator's notes.
    script = dry_run(REPO_ROOT, "release-notes", [TAG]).stderr
    runner = (
        "uv() {\n"
        '  [[ "$1 $2 $3 $4 $5" == "run --locked --group dev research-repo-tools" ]] || return 90\n'
        "  shift 5\n"
        f'  {shlex.quote(sys.executable)} -m research_repo_tools --root {shlex.quote(str(REPO_ROOT))} "$@"\n'
        "}\n"
    )
    result = run_command("bash", ["--noprofile", "--norc", "-euc", runner + script], cwd=REPO_ROOT, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == changelog.notes(POLICY, TAG)[0]


def test_protected_publisher_reproduces_verified_bytes_before_authentication() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    assert workflow["concurrency"] == {"group": "publish-crates-markov-chain-monte-carlo", "cancel-in-progress": False}
    verify, publish = (workflow["jobs"][name] for name in ("verify", "publish"))
    assert publish["environment"] == "crates-io"
    assert publish["needs"] == "verify"
    assert "id-token" not in verify["permissions"]
    assert publish["permissions"]["id-token"] == "write"
    for job in (verify, publish):
        assert "github.actor == 'acgetchell'" in job["if"]
        assert "github.triggering_actor == 'acgetchell'" in job["if"]
    assert "cargo publish --dry-run --locked" in " ".join(step.get("run", "") for step in verify["steps"])
    steps = publish["steps"]
    auth = next(i for i, step in enumerate(steps) if step.get("id") == "auth")
    before = "\n".join(step.get("run", "") for step in steps[:auth])
    assert before.index("cargo package --no-verify") < before.index("release workflow check-dispatch") < before.index('sha256sum "$RUNNER_TEMP/candidate')
    assert steps[auth - 1]["env"]["RELEASE_TAG"] == "${{ inputs.tag }}"
    assert steps[auth - 1]["run"] == 'research-repo-tools release registry "$RELEASE_TAG" --expect absent'
    assert re.fullmatch(r"rust:[0-9.]+-bookworm@sha256:[0-9a-f]{64}", publish["env"]["UPLOAD_IMAGE"])
    assert before.index("toolchain run --tool cargo -- rustc --print sysroot") < before.index("docker run")
    compare = next(step["run"] for step in steps[:auth] if "docker run" in step.get("run", ""))
    for command in (compare, steps[auth + 1]["run"]):
        assert "dst=/source,readonly" in command
        assert 'src=$UPLOAD_SYSROOT,dst=/opt/rust,readonly" --env PATH=/opt/rust/bin:/usr/bin:/bin' in command
    assert 'CARGO_REGISTRY_TOKEN "$UPLOAD_IMAGE" cargo publish --locked --no-verify' in steps[auth + 1]["run"]
    assert "steps.auth.outcome == 'success'" in steps[auth + 2]["if"]
    assert "--require-crate-asset" in steps[auth + 2]["run"]


@pytest.mark.parametrize("image_archive", [b"signed crate", b"different crate"])
def test_upload_image_must_reproduce_the_signed_archive(tmp_path: Path, image_archive: bytes) -> None:
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    steps = workflow["jobs"]["publish"]["steps"]
    compare = next(step["run"] for step in steps if step.get("name") == "Compare the upload image archive with the verified signed crate")
    crate = "markov-chain-monte-carlo-0.5.4.crate"
    for directory, content in (("candidate", b"signed crate"), ("image", image_archive)):
        package = tmp_path / directory / "package"
        package.mkdir(parents=True)
        (package / crate).write_bytes(content)
    (tmp_path / "event.json").write_bytes(json.dumps({"inputs": {"transfer": json.dumps({"target": {}})}}).encode())
    # Execute both workflow shells with the two package files standing in for native and container Cargo output.
    fixture = """RUNNER_TEMP=$PWD GITHUB_WORKSPACE=$PWD GITHUB_EVENT_PATH=event.json RELEASE_TAG=v0.5.4 UPLOAD_IMAGE=fixture-image
    UPLOAD_SYSROOT="$PWD/managed rust"
    if [[ "$OSTYPE" == darwin* ]]; then
        sha256sum() { /usr/bin/shasum -a 256 "$@"; }
        export -f sha256sum
    fi
    cargo() { [[ "$*" == 'package --locked --no-verify --package markov-chain-monte-carlo' ]]; }
    export -f cargo
    docker() {
        while [[ "$#" -gt 0 && "$1" != "$UPLOAD_IMAGE" ]]; do
            case "$1" in EXPECTED_SHA=*) export EXPECTED_SHA="${1#*=}" ;; CRATE=*) export CRATE="${1#*=}" ;; esac
            shift
        done
        shift
        CARGO_TARGET_DIR="$PWD/image" "$@"
    }
"""
    result = run_command("bash", ["-euc", fixture + compare], cwd=tmp_path, check=False)
    assert (result.returncode == 0) == (image_archive == b"signed crate"), result.stderr


@pytest.mark.parametrize("failure", ["pending", "failed", "provider", "commit", "ambiguous"])
def test_actual_required_scientific_checks_fail_closed(failure: str) -> None:
    settings = POLICY.publishing
    assert settings is not None
    runs: list[dict[str, Any]] = [
        {"id": index, "name": check.name, "head_sha": COMMIT, "status": "completed", "conclusion": "success", "app": {"id": check.app_id}}
        for index, check in enumerate(settings.required_checks, 1)
    ]
    if failure == "pending":
        runs[-1].update(status="in_progress", conclusion=None)
    elif failure == "failed":
        runs[-1]["conclusion"] = "failure"
    elif failure == "provider":
        runs[-1]["app"] = {"id": 1}
    elif failure == "commit":
        runs[-1]["head_sha"] = "b" * 40
    else:
        runs.append({**runs[-1], "id": len(runs) + 1})
    message = {
        "pending": "pending/running",
        "failed": "unsuccessful",
        "provider": "same name observed from app IDs",
        "commit": "different release commit",
        "ambiguous": "ambiguous",
    }[failure]
    with pytest.raises(ValueError, match=message):
        require_checks([{"total_count": len(runs), "check_runs": runs}], COMMIT, settings.required_checks)


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ({"draft": True}, "published and stable"),
        ({"prerelease": True}, "published and stable"),
        ({"id": 0}, "invalid release identity"),
        ({"tag_name": "v0.5.1-rc.1"}, "stable"),
    ],
)
def test_consumer_gate_rejects_invalid_event_before_network(
    release_event: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], change: dict[str, object], diagnostic: str
) -> None:
    def unexpected_lookup(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid events must fail before remote lookup")

    for name in ("_api", "_remote_commit", "lookup_release"):
        monkeypatch.setattr(release_publishing, name, unexpected_lookup)
    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", unexpected_lookup)
    event = release_event["event_file"]
    payload = json.loads(event.read_bytes())
    payload["release"].update(change)
    event.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    assert main(["--root", str(REPO_ROOT), "release", "gate", TAG]) == 1
    assert diagnostic in capsys.readouterr().err


def test_settings_payloads_restrict_deployments_and_allow_only_pinned_authentication() -> None:
    settings = REPO_ROOT / ".github/settings"
    environment = json.loads((settings / "crates-io-environment.json").read_bytes())
    assert environment["reviewers"] == [{"type": "User", "id": 434849}]
    assert environment["can_admins_bypass"] is False
    assert environment["deployment_branch_policy"] == {"protected_branches": False, "custom_branch_policies": True}
    assert json.loads((settings / "crates-io-tags.json").read_bytes()) == {"name": "v*", "type": "tag"}
    actions = json.loads((settings / "actions-selected.json").read_bytes())
    auth = [entry for entry in actions["patterns_allowed"] if entry.startswith("rust-lang/")]
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    step = next(step for step in workflow["jobs"]["publish"]["steps"] if step.get("id") == "auth")
    # Permit main and the independently reviewed #219 upgrade during adoption.
    approved = {
        "rust-lang/crates-io-auth-action@c6f97d42243bad5fab37ca0427f495c86d5b1a18",
        "rust-lang/crates-io-auth-action@3268eb413133e2960fa4ae0e963ca76380c54cd9",
    }
    assert len(auth) == len(approved)
    assert set(auth) == approved
    assert step["uses"] in approved
