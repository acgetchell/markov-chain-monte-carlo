"""Independent release evidence and provider fixtures shared by consumer tests."""

import gzip
import hashlib
import io
import json
import os
import shlex
import subprocess
import tarfile
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from research_repo_tools import release_assets, release_evidence, release_interfaces, release_publishing, release_validation
from research_repo_tools.cli import main as shared_main
from research_repo_tools.evidence import deterministic_json
from research_repo_tools.process import run_command
from research_repo_tools.release_assets import GitHubRelease, serialize_release_target
from research_repo_tools.release_interfaces import load_evidence_policy
from tooling import release_candidate as candidate

if TYPE_CHECKING:
    import pytest
    from research_repo_tools.release_assets import ReleaseTarget

REPO_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "acgetchell/markov-chain-monte-carlo"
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
CARGO_TOOLS = {"cargo": "cargo 1.100.0 (fixture)", "rustc": "rustc 1.100.0 (fixture)"}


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


def install_transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: ReleaseTarget, payloads: dict[str, bytes]) -> dict[str, Any]:
    """Install provider responses under the real RRT receipt reader."""
    data = staging_receipt(target, payloads)
    observed = deepcopy(data["assets"])
    for key, value in {
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REPOSITORY": candidate.REPOSITORY,
        "GITHUB_REF": f"refs/tags/{target.tag}",
        "GITHUB_SHA": target.commit,
        "RELEASE_TAG": target.tag,
        "GITHUB_ACTOR": "acgetchell",
        "GITHUB_TRIGGERING_ACTOR": "acgetchell",
        "GITHUB_WORKFLOW_REF": f"{candidate.REPOSITORY}/.github/workflows/release-benchmarks.yml@refs/tags/{target.tag}",
    }.items():
        monkeypatch.setenv(key, value)
    calls: list[str] = []

    def release(*_args: object, **_kwargs: object) -> GitHubRelease:
        calls.append("identity")
        return GitHubRelease(
            repository=candidate.REPOSITORY,
            tag=target.tag,
            identifier=target.release_id,
            draft=True,
            immutable=False,
            prerelease=False,
            assets=tuple((name, item["id"], item["size"], item["sha256"]) for name, item in observed.items()),
            asset_states=tuple((item["id"], "uploaded") for item in observed.values()),
            title=target.tag,
        )

    def download(_root: Path, repository: str, identifier: int, limit: int) -> bytes:
        assert repository == target.repository
        calls.append("download")
        name = next(name for name, item in observed.items() if item["id"] == identifier)
        assert limit == observed[name]["size"]
        return payloads[name]

    monkeypatch.setattr("research_repo_tools.release_staging._observe_release_target", release)
    monkeypatch.setattr("research_repo_tools.release_staging._download", download)
    monkeypatch.setattr(candidate, "revalidate_release_target", release)
    return {"data": data, "observed": observed, "payloads": payloads, "calls": calls, "target": target, "release": release}


def fetch_staged_assets(root: Path, transfer: bytes, digest: str, monkeypatch: pytest.MonkeyPatch) -> int:
    """Run the workflow shell and replay its exact argv against the installed RRT CLI."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/release-benchmarks.yml").read_bytes())
    step = next(item for item in workflow["jobs"]["fetch"]["steps"] if "release assets receive" in item.get("run", ""))
    script = "uv() { printf '%s\\0' \"$@\"; }\n" + step["run"]
    result = run_command(
        "bash",
        ["--noprofile", "--norc", "-euc", script],
        cwd=root,
        env={
            **{key: value for key, value in os.environ.items() if key not in {"BASH_ENV", "SHELLOPTS", "BASHOPTS"}},
            "TRANSFER": transfer.decode(),
            "TRANSFER_SHA256": digest,
        },
        check=False,
    )
    if result.returncode:
        return result.returncode
    argv = result.stdout.split("\0")
    assert argv[: argv.index("release")] == [
        "run",
        "--no-config",
        "--no-project",
        "--isolated",
        "--managed-python",
        "--exclude-newer",
        "2026-11-27T20:53:45Z",
        "--with",
        f"research-repo-tools=={TOOLING_VERSION}",
        "python",
        "-I",
        "-m",
        "research_repo_tools",
    ]
    with monkeypatch.context() as scoped:
        scoped.chdir(root)
        return shared_main(argv[argv.index("release") : -1])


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
            "archive": {"file": "markov-chain-monte-carlo-0.5.42.crate", "sha256": hashlib.sha256(self.crate).hexdigest(), "tools": CARGO_TOOLS},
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

    def download(self, repository: str, artifact: dict[str, Any], directory: Path, names: tuple[str, ...], **bounds: int) -> None:
        """Write the independently authored evidence and signature fixture."""
        # ZIP authentication and extraction are covered by the shared package.
        # This boundary supplies the original extracted package and signer files.
        assert repository == REPOSITORY
        assert artifact["id"] == self.artifact["id"]
        assert names == ("validation.json", "validation.sigstore.json", "markov-chain-monte-carlo-0.5.42.crate")
        assert bounds == {"max_bytes": 32 * 1024 * 1024, "max_expanded_bytes": 32 * 1024 * 1024}
        directory.mkdir()
        (directory / "validation.json").write_text(json.dumps(self.document), encoding="utf-8", newline="\n")
        (directory / "validation.sigstore.json").write_text('{"fixture":"signed bundle"}', encoding="utf-8", newline="\n")
        (directory / names[2]).write_bytes(self.crate)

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
        patch.setattr(release_evidence, "download_artifact", self.download)
