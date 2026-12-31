"""Independent release evidence and provider fixtures shared by consumer tests."""

import gzip
import hashlib
import io
import json
import os
import shlex
import subprocess
import tarfile
import tomllib
import zipfile
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomli_w
from research_repo_tools import release_assets, release_interfaces, release_publishing, release_validation
from research_repo_tools.evidence import deterministic_json
from research_repo_tools.process import run_git_bytes
from research_repo_tools.release_assets import GitHubRelease, serialize_release_target
from research_repo_tools.release_interfaces import load_evidence_policy

if TYPE_CHECKING:
    import pytest
    from research_repo_tools.release_assets import ReleaseTarget

REPO_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "acgetchell/markov-chain-monte-carlo"
RETAINED_V053 = "docs/performance/runs/runs/8b1c72b02458bd215d6eff0f58dfb8720bcd807ac7238e440e9146e3e6c104fa"
TOOLING_VERSION = version("research-repo-tools")
COMMIT = "a" * 40
DIGEST = "sha256:" + "b" * 64
RUN_ENDPOINT = "actions/runs/101"
JOBS_ENDPOINT = "actions/runs/101/attempts/2/jobs?per_page=100&page=1"
ARTIFACTS_ENDPOINT = "actions/runs/101/artifacts?per_page=100&page=1"
ARTIFACT_ENDPOINT = "actions/artifacts/301"
POLICY = load_evidence_policy(REPO_ROOT / "tooling/release-evidence.toml")
NATIVE_GATES = tuple((name, steps, 201 + index) for index, (name, steps) in enumerate(POLICY.validation.required_steps))
NATIVE_RUNNERS = {name: list(labels) for name, labels in POLICY.validation.runner_labels}
assert POLICY.signing_job is not None
SIGNING_STEPS = POLICY.signing_job[1]
CARGO_TOOLS = {"cargo": "cargo 1.101.0 (fixture)", "rustc": "rustc 1.101.0 (fixture)"}


def isolate_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep inherited repository selectors and user configuration out of fixture Git commands."""
    for name in tuple(os.environ):
        if name.upper().startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "absent-gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def fixture_git(root: Path, *args: str) -> None:
    """Mutate only the disposable fixture repository, never the user's checkout."""
    run_git_bytes(["--no-pager", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *args], cwd=root)


def initial_report_configuration() -> bytes:
    """Start a synthetic archive without the real checkout's indexed release identities."""
    config = tomllib.loads((REPO_ROOT / "tooling/performance-report.toml").read_text(encoding="utf-8"))
    del config["retained-measurements"]
    return tomli_w.dumps(config).encode("utf-8")


def install_clean_checkout(patch: pytest.MonkeyPatch, checkout: Path, commit: str) -> None:
    """Supply read-only Git responses to the installed checkout verifier."""
    options = ("--no-pager", "--no-optional-locks", "--no-replace-objects", "-c", "core.fsmonitor=false", "-c", "diff.autoRefreshIndex=false")

    def git(executable: str | Path, args: list[str], *, cwd: Path, timeout: int, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert cwd.samefile(checkout)
        assert timeout == 30
        assert Path(executable).is_absolute()
        assert tuple(args[: len(options)]) == options
        command = tuple(args[len(options) :])
        responses = {
            ("rev-parse", "HEAD"): f"{commit}\n".encode("ascii"),
            ("ls-files", "-v", "-z"): b"H Cargo.toml\0",
            ("submodule", "foreach", "--quiet", "--recursive", shlex.join((Path(executable).as_posix(), *options, "ls-files", "-v", "-z"))): b"",
            ("status", "--porcelain", "-z", "--untracked-files=all", "--ignore-submodules=none"): b"",
        }
        assert command in responses, f"unexpected read-only Git command: {command}"
        return subprocess.CompletedProcess(args, 0, stdout=responses[command], stderr=b"")

    patch.setattr(release_assets, "run_command_bytes", git)


def cargo_package(version: str, commit: str, *, extra: bytes = b"") -> bytes:
    """Create real Cargo archive metadata and exact deterministic bytes."""
    package = "markov-chain-monte-carlo"
    prefix = f"{package}-{version}"
    files = {
        ".cargo_vcs_info.json": deterministic_json({"git": {"sha1": commit}, "path_in_vcs": ""}),
        "Cargo.toml": f'[package]\nname = "{package}"\nversion = "{version}"\n'.encode(),
        "README.md": b"Cargo evidence fixture\n" + extra,
    }
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{prefix}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(output.getvalue(), mtime=0)


def staging_receipt(target: ReleaseTarget, payloads: dict[str, bytes]) -> dict[str, Any]:
    """Construct the public RRT staging format independently of production."""
    inputs = {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in payloads.items()}
    return {
        "schema": "research-repo-tools/release-asset-batch/v1",
        "state": "complete",
        "target": json.loads(serialize_release_target(target)),
        "inputs": inputs,
        "assets": {name: {"id": identifier, **item} for identifier, (name, item) in enumerate(inputs.items(), 1)},
        "dependencies_sha256": "d" * 64,
    }


def install_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: ReleaseTarget, payloads: dict[str, bytes], *, published: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the original receipt and the independent live asset inventory."""
    data = staging_receipt(target, payloads)
    observed = deepcopy(data["assets"])
    for key, value in {
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_EVENT_PATH": str(tmp_path / "event.json"),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_REF": f"refs/tags/{target.tag}",
        "GITHUB_SHA": target.commit,
        "RELEASE_TAG": target.tag,
        "GITHUB_ACTOR": "acgetchell",
        "GITHUB_TRIGGERING_ACTOR": "acgetchell",
        "GITHUB_WORKFLOW_REF": f"{REPOSITORY}/.github/workflows/release-benchmarks.yml@refs/tags/{target.tag}",
    }.items():
        monkeypatch.setenv(key, value)

    def release(*_args: object, **_kwargs: object) -> GitHubRelease:
        return GitHubRelease(
            repository=REPOSITORY,
            tag=target.tag,
            identifier=target.release_id,
            draft=not published,
            immutable=published,
            prerelease=False,
            assets=tuple((name, item["id"], item["size"], item["sha256"]) for name, item in observed.items()),
            asset_states=tuple((item["id"], "uploaded") for item in observed.values()),
            title=target.tag,
            body="Fixture release notes",
        )

    def download(_root: Path, repository: str, identifier: int, limit: int) -> bytes:
        assert repository == target.repository
        name = next(name for name, item in observed.items() if item["id"] == identifier)
        assert limit == observed[name]["size"]
        return payloads[name]

    monkeypatch.setattr("research_repo_tools.release_staging._observe_release_target", release)
    monkeypatch.setattr("research_repo_tools.staged_benchmark._observe_release_target", release)
    if published:
        monkeypatch.setattr(release_publishing, "lookup_release", release)
    monkeypatch.setattr("research_repo_tools.release_staging._download", download)
    return data, observed


class EvidenceProvider:
    """Keep signed inputs independent from live provider responses."""

    def __init__(self, commit: str = COMMIT) -> None:
        """Create independent signed and provider identities for one CI attempt."""
        self.run: dict[str, Any] = {
            "id": 101,
            "run_attempt": 2,
            "workflow_id": 9,
            "path": ".github/workflows/ci.yml",
            "name": "CI",
            "event": "push",
            "head_branch": "main",
            "head_sha": commit,
            "pull_requests": [],
            "repository": {"id": 11, "full_name": REPOSITORY},
            "head_repository": {"id": 11, "full_name": REPOSITORY},
            "status": "completed",
            "conclusion": "success",
        }
        gates = [*NATIVE_GATES, ("release-evidence", SIGNING_STEPS, 206)]
        self.jobs: list[dict[str, Any]] = [
            {
                "id": identifier,
                "name": name,
                "run_id": 101,
                "run_attempt": 2,
                "head_branch": "main",
                "head_sha": commit,
                "status": "completed",
                "conclusion": "success",
                "labels": NATIVE_RUNNERS.get(name, ["ubuntu-latest"]).copy(),
                "steps": [{"number": number, "name": step, "status": "completed", "conclusion": "success"} for number, step in enumerate(steps, 1)],
            }
            for name, steps, identifier in gates
        ]
        self.artifact: dict[str, Any] = {
            "id": 301,
            "name": "release-evidence-101-2",
            "expired": False,
            "digest": DIGEST,
            "size_in_bytes": 512,
            "workflow_run": {"id": 101, "head_sha": commit, "head_branch": "main", "repository_id": 11, "head_repository_id": 11},
        }
        self.crate = cargo_package("0.5.42", commit)
        self.checks: list[dict[str, Any]] = [
            {"id": index, "name": name, "app": {"id": 15368}, "head_sha": commit, "status": "completed", "conclusion": "success"}
            for index, name in enumerate((*NATIVE_RUNNERS, "Clippy SARIF Analysis", "Repository Rule SARIF Analysis"), 1)
        ]
        self.document: dict[str, Any] = {
            "schema": "research-repo-tools/release-evidence/v1",
            "policy": {
                "repository": REPOSITORY,
                "workflow": ".github/workflows/ci.yml",
                "workflow_name": "CI",
                "ref": "refs/heads/main",
                "event": "push",
                "required_steps": {name: list(steps) for name, steps, _ in NATIVE_GATES},
                "runner_labels": deepcopy(NATIVE_RUNNERS),
                "artifact_prefix": "release-evidence",
                "guarantee": "cargo-archive",
                "signing_job": {"release-evidence": list(SIGNING_STEPS)},
                "path_in_vcs": "",
            },
            "run": {
                "id": 101,
                "run_attempt": 2,
                "head_sha": commit,
                "head_branch": "main",
                "workflow_id": 9,
                "path": ".github/workflows/ci.yml",
                "name": "CI",
                "event": "push",
                "repository_id": 11,
                "head_repository_id": 11,
            },
            "package": {"name": "markov-chain-monte-carlo", "version": "0.5.42"},
            "archive": {"file": "markov-chain-monte-carlo-0.5.42.crate", "sha256": hashlib.sha256(self.crate).hexdigest(), "tools": CARGO_TOOLS.copy()},
        }
        self.certificate = {"runInvocationURI": f"https://github.com/{REPOSITORY}/actions/runs/101/attempts/2", "buildTrigger": "push"}
        self.responses: dict[str, Any] = {
            "actions/workflows/ci.yml": {"id": 9, "path": ".github/workflows/ci.yml", "name": "CI", "state": "active"},
            f"actions/workflows/9/runs?event=push&branch=main&head_sha={commit}&per_page=100&page=1": {"workflow_runs": [self.run]},
            RUN_ENDPOINT: self.run,
            JOBS_ENDPOINT: {"jobs": self.jobs},
            ARTIFACTS_ENDPOINT: {"artifacts": [self.artifact]},
            ARTIFACT_ENDPOINT: self.artifact,
        }

    def api(self, endpoint: str, *, repository: str) -> Any:
        """Return an isolated response to an authenticated request."""
        assert repository == REPOSITORY
        assert endpoint in self.responses, f"unexpected authenticated request: {endpoint}"
        return deepcopy(self.responses[endpoint])

    def gh(self, *args: str) -> str:
        """Return the selected attestation response without a provider process."""
        assert args[:2] == ("attestation", "verify")
        return json.dumps([{"verificationResult": {"signature": {"certificate": self.certificate}}}])

    def install(self, patch: pytest.MonkeyPatch) -> None:
        """Fake authenticated provider services, leaving policy and Git checks real."""

        def check_runs(_root: Path, repository: str, endpoint: str, *, paginate: bool) -> object:
            assert repository == REPOSITORY
            assert paginate
            assert endpoint == f"commits/{self.run['head_sha']}/check-runs?filter=latest&per_page=100"
            return [{"total_count": len(self.checks), "check_runs": deepcopy(self.checks)}]

        patch.setattr(release_publishing, "_api", check_runs)
        patch.setattr(release_interfaces, "api", self.api)
        patch.setattr(release_validation, "gh", self.gh)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("validation.json", deterministic_json(self.document))
            archive.writestr("validation.sigstore.json", b'{"fixture":"signed bundle"}')
            archive.writestr(self.document["archive"]["file"], self.crate)
        payload = buffer.getvalue()
        self.artifact.update(digest="sha256:" + hashlib.sha256(payload).hexdigest(), size_in_bytes=len(payload))
        patch.setattr(release_validation, "_download_zip", lambda *_args: payload)
        patch.setattr(release_validation, "api", self.api)
