"""Resolve original release ownership and receipt selections without shell state."""

import base64
import hashlib
import json
import shlex
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from research_repo_tools import process, release_interfaces, release_receipts
from research_repo_tools.process import run_command
from research_repo_tools.release_assets import GitHubRelease, ReleaseTarget, serialize_release_target
from research_repo_tools.release_drafts import RECEIPT_SCHEMA
from research_repo_tools.release_interfaces import load_receipt_policy
from tooling import release_candidate as candidate

from tests.tooling.support_evidence import staging_receipt

ROOT = Path(__file__).resolve().parents[2]
TAG = "v0.5.42"
SHA = "a" * 40


@pytest.mark.parametrize("selection", ["checkout", "inside", "parent"])
def test_owner_directory_rejects_overlap_through_checkout_alias(tmp_path: Path, selection: str) -> None:
    root = tmp_path / "checkout"
    (root / "nested").mkdir(parents=True)
    alias = root / "nested" / ".."
    selected = {"checkout": root, "inside": root / "owner", "parent": tmp_path}[selection]
    with pytest.raises(ValueError, match="separate from the checkout"):
        candidate.owner_directory(alias, "", selected)


def test_owner_directory_accepts_canonical_external_selection(tmp_path: Path) -> None:
    root = tmp_path / "checkout"
    (root / "nested").mkdir(parents=True)
    owner = tmp_path / "external owner"
    owner.mkdir()
    assert candidate.owner_directory(root / "nested" / "..", "", owner / ".." / owner.name) == owner.resolve()


@pytest.fixture
def owner_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Provide an isolated checkout, home and external owner with controlled policy and digest checks for selection tests."""
    root, owner = tmp_path / "checkout", tmp_path / "original owner"
    root.mkdir()
    owner.mkdir()
    (root / "Cargo.toml").write_text('[package]\nname = "markov-chain-monte-carlo"\nversion = "0.5.42"\n', encoding="utf-8", newline="\n")
    (owner / "policy.json").write_bytes(b"original policy")
    (owner / "publication.json").write_bytes(b"original publisher receipt\r\n")
    (owner / "acquisition.sha256").write_text("b" * 64, encoding="utf-8", newline="\n")
    (owner / "publication.sha256").write_text(hashlib.sha256((owner / "publication.json").read_bytes()).hexdigest(), encoding="utf-8", newline="\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    # The complete acquisition fixture separately exercises the real policy parser/digest.
    monkeypatch.setattr(candidate, "parse_candidate_policy", lambda _payload: SimpleNamespace(tag=TAG))
    monkeypatch.setattr(candidate, "acquisition_assertion_digest", lambda _policy: "b" * 64)
    return root, owner


def test_owner_discovery_requires_the_original_step_one_registration(owner_record: tuple[Path, Path]) -> None:
    root, owner = owner_record
    with pytest.raises(ValueError, match="no original Step 1 owner selection"):
        candidate.selected_owner(root)
    assert not candidate.selection_directory(root).exists()
    candidate.remember_owner(root, owner)
    assert candidate.selected_owner(root) == owner.resolve()
    retained = (candidate.selection_directory(root) / "owner.json").read_bytes()
    other = owner.parent / "other owner"
    other.mkdir()
    for source in owner.iterdir():
        (other / source.name).write_bytes(source.read_bytes())
    assert candidate.selected_owner(root, str(other)) == other.resolve()
    with pytest.raises(ValueError, match="immutable output differs"):
        candidate.remember_owner(root, other)
    assert (candidate.selection_directory(root) / "owner.json").read_bytes() == retained


@pytest.mark.parametrize("failure", ["tag", "checkout", "owner", "schema", "digest", "publication"])
def test_owner_discovery_rejects_stale_or_changed_records(owner_record: tuple[Path, Path], failure: str) -> None:
    root, owner = owner_record
    candidate.remember_owner(root, owner)
    path = candidate.selection_directory(root) / "owner.json"
    data = json.loads(path.read_bytes())
    if failure == "digest":
        (owner / "acquisition.sha256").write_text("c" * 64, encoding="utf-8", newline="\n")
    elif failure == "publication":
        (owner / "publication.json").write_bytes(b"changed receipt")
    else:
        data[failure] = {"tag": "v9.9.9", "checkout": "other", "owner": str(root), "schema": True}[failure]
        path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=r"selection differs|separate from the checkout|assertions changed|publication receipt differs"):
        candidate.selected_owner(root)


@pytest.fixture
def receipt_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Keep the installed tag-aware verifier and immutable CLI output transaction."""
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    owner.mkdir()
    (root / "Cargo.toml").write_text('[package]\nname = "markov-chain-monte-carlo"\nversion = "0.5.42"\n', encoding="utf-8", newline="\n")
    (root / "tooling").mkdir()
    (root / "tooling/draft-receipt.toml").write_bytes((ROOT / "tooling/draft-receipt.toml").read_bytes())
    final = candidate.final_directory(owner, SHA, "reviewed")
    final.mkdir(parents=True)
    native = final / "native.json"
    native.write_bytes(b"original verified native evidence\r\n")
    policy = load_receipt_policy(root / "tooling/draft-receipt.toml")
    target = ReleaseTarget(candidate.REPOSITORY, TAG, 42, SHA, TAG)
    target_bytes = serialize_release_target(target)
    receipt = json.dumps(
        {
            "schema": RECEIPT_SCHEMA,
            "repository": candidate.REPOSITORY,
            "tag": TAG,
            "commit": SHA,
            "title": TAG,
            "notes_sha256": "b" * 64,
            "selection_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
            "state": "captured",
            "release_id": 42,
        }
    ).encode()
    repository = {"id": 11, "full_name": candidate.REPOSITORY}
    run = {
        "id": 77,
        "run_attempt": 1,
        "workflow_id": 9,
        "path": policy.workflow,
        "name": policy.workflow_name,
        "event": "push",
        "head_branch": TAG,
        "head_sha": SHA,
        "pull_requests": [],
        "repository": repository,
        "head_repository": repository,
        "status": "completed",
        "conclusion": "success",
    }
    artifact = {
        "id": 88,
        "name": "draft-receipt-77-1",
        "digest": "sha256:" + "d" * 64,
        "expired": False,
        "size_in_bytes": 512,
        "workflow_run": {"id": 77, "head_branch": TAG, "head_sha": SHA, "repository_id": 11, "head_repository_id": 11},
    }
    jobs = [
        {
            "id": index,
            "name": name,
            "run_id": 77,
            "run_attempt": 1,
            "head_branch": TAG,
            "head_sha": SHA,
            "status": "completed",
            "conclusion": "success",
            "labels": ["ubuntu-latest"],
            "steps": [{"name": step, "number": number, "status": "completed", "conclusion": "success"} for number, step in enumerate(steps, 1)],
        }
        for index, (name, steps) in enumerate(policy.required_steps, 91)
    ]
    workflow_bytes = (ROOT / policy.workflow).read_bytes()
    source = {
        "type": "file",
        "path": policy.workflow,
        "encoding": "base64",
        "size": len(workflow_bytes),
        "sha": hashlib.sha1(b"blob " + str(len(workflow_bytes)).encode() + b"\0" + workflow_bytes, usedforsecurity=False).hexdigest(),
        "content": base64.b64encode(workflow_bytes).decode(),
    }
    responses: dict[str, Any] = {
        "actions/workflows/prepare-release.yml": {"id": 9, "path": policy.workflow, "name": policy.workflow_name, "state": "active"},
        "actions/workflows/9/runs?per_page=100&page=1": {"workflow_runs": [run]},
        "actions/runs/77": run,
        "actions/runs/77/attempts/1/jobs?per_page=100&page=1": {"jobs": jobs},
        "actions/runs/77/artifacts?per_page=100&page=1": {"artifacts": [artifact]},
        "actions/artifacts/88": artifact,
        f"contents/{policy.workflow}?ref={SHA}": source,
        f"git/ref/tags/{TAG}": {"ref": f"refs/tags/{TAG}", "object": {"type": "commit", "sha": SHA}},
    }
    calls: list[str] = []

    def api(endpoint: str, *, repository: str) -> Any:
        assert repository == candidate.REPOSITORY
        calls.append(endpoint)
        assert endpoint in responses, endpoint
        return deepcopy(responses[endpoint])

    def download(repository: str, observed: dict[str, Any], destination: Path, names: tuple[str, ...], **_bounds: int) -> None:
        assert repository == candidate.REPOSITORY
        assert observed["id"] == 88
        assert names == ("draft-receipt.json", "target.json")
        destination.mkdir()
        (destination / "target.json").write_bytes(target_bytes)
        (destination / "draft-receipt.json").write_bytes(receipt)

    monkeypatch.setattr(release_interfaces, "api", api)
    monkeypatch.setattr(release_receipts, "download_artifact", download)
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    monkeypatch.setattr(candidate, "require_release_checkout", lambda *_args: None)
    return {"root": root, "owner": owner, "run": run, "artifact": artifact, "jobs": jobs, "calls": calls, "responses": responses, "native": native}


@pytest.mark.parametrize("failure", ["none", "source", "rerun", "digest", "release", "native", "changed artifact"])
def test_stage_recovery_binds_the_reviewed_dispatch_to_the_original_draft(
    receipt_provider: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    fixture = receipt_provider
    final = fixture["native"].parent
    run, artifact = fixture["run"], fixture["artifact"]
    run.update(
        event="workflow_dispatch",
        head_branch="main",
        path=".github/workflows/recover-release-draft.yml",
        actor={"login": "acgetchell"},
        triggering_actor={"login": "acgetchell"},
    )
    artifact.update(name="recovered-draft-77-1")
    artifact["workflow_run"]["head_branch"] = "main"
    monkeypatch.setattr(candidate, "api", release_interfaces.api)
    monkeypatch.setattr(candidate, "download_artifact", release_receipts.download_artifact)
    recovery = ("77", "88", "d" * 64, "42")
    if failure == "source":
        run.update(path=".github/workflows/unrelated.yml")
    elif failure == "rerun":
        run.update(run_attempt=2)
    elif failure == "digest":
        artifact.update(digest="sha256:" + "e" * 64)
    elif failure == "release":
        recovery = (*recovery[:3], "43")
    elif failure == "native":
        fixture["native"].write_bytes(b"renewed selection")
    if failure in {"none", "changed artifact"}:
        path = candidate.recovered_target(final, TAG, SHA, recovery)
        assert path.read_bytes() == serialize_release_target(ReleaseTarget(candidate.REPOSITORY, TAG, 42, SHA, TAG))
        assert candidate.recovered_target(final, TAG, SHA, recovery) == path
        if failure == "none":
            monkeypatch.setattr(candidate, "workflow_run", lambda *_: (75, True, False))
            draft = GitHubRelease(candidate.REPOSITORY, TAG, 42, draft=True, immutable=False, prerelease=False, assets=(), title=TAG)
            monkeypatch.setattr(candidate, "lookup_release", lambda *_: draft)
            context = (str(fixture["owner"]), "reviewed")
            assert candidate.hosted_release_step(fixture["root"], final, TAG, SHA, context) == ("just", "release-stage-recovered", *recovery, *context)
            artifact["expired"] = True
            with pytest.raises(ValueError, match="expired"):
                candidate.recovered_target(final, TAG, SHA, recovery)
            assert path.is_file()
            return
        original = (final / "recovery/selection.json").read_bytes()
        artifact.update(digest="sha256:" + "e" * 64)
        with pytest.raises(ValueError, match="immutable output differs"):
            candidate.recovered_target(final, TAG, SHA, ("77", "88", "e" * 64, "42"))
        assert (final / "recovery/selection.json").read_bytes() == original
        return
    with pytest.raises(ValueError, match=r"draft recovery dispatch|recovery artifact|recovered (target|receipt)"):
        candidate.recovered_target(final, TAG, SHA, recovery)
    assert not (final / "recovery").exists()


def test_automatic_receipt_retrieval_reuses_original_frozen_identity(receipt_provider: dict[str, Any]) -> None:
    fixture = receipt_provider
    target = candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed")
    original = {path.name: path.read_bytes() for path in target.parent.iterdir()}
    assert json.loads(target.read_bytes())["release_id"] == 42
    fixture["calls"].clear()
    assert candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed") == target
    assert {path.name: path.read_bytes() for path in target.parent.iterdir()} == original
    assert not any("actions/workflows/9/runs" in endpoint for endpoint in fixture["calls"])
    with pytest.raises(RuntimeError, match="retrieval failed"):
        candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed", run_id="78")
    fixture["artifact"]["digest"] = "sha256:" + "e" * 64
    with pytest.raises(RuntimeError, match="retrieval failed"):
        candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed")
    assert {path.name: path.read_bytes() for path in target.parent.iterdir()} == original


@pytest.mark.parametrize("native_matches", [True, False])
def test_manual_run_requires_original_native_selection(receipt_provider: dict[str, Any], *, native_matches: bool) -> None:
    fixture = receipt_provider
    if native_matches:
        target = candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed", run_id="77")
        assert json.loads(target.read_bytes())["release_id"] == 42
    else:
        fixture["native"].write_bytes(b"different native evidence")
        with pytest.raises(RuntimeError, match="retrieval failed"):
            candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed", run_id="77")
        assert not (fixture["owner"] / "final" / SHA / "reviewed/preparation").exists()


@pytest.mark.parametrize("failure", ["attempt", "step", "missing", "ambiguous", "native"])
def test_automatic_receipt_selection_stops_without_output_on_invalid_evidence(receipt_provider: dict[str, Any], failure: str) -> None:
    fixture = receipt_provider
    if failure == "attempt":
        fixture["run"]["run_attempt"] = 2
    elif failure == "step":
        fixture["jobs"][1]["steps"][-1]["conclusion"] = "skipped"
    elif failure == "native":
        fixture["native"].write_bytes(b"replacement native evidence")
    else:
        history = fixture["responses"]["actions/workflows/9/runs?per_page=100&page=1"]["workflow_runs"]
        history[:] = [] if failure == "missing" else [*history, {**fixture["run"], "id": 78}]
    with pytest.raises(RuntimeError, match="retrieval failed"):
        candidate.preparation_target(fixture["root"], fixture["owner"], "reviewed")
    assert not (fixture["owner"] / "final" / SHA / "reviewed/preparation").exists()


@pytest.mark.parametrize("failure", ["none", "missing-review", "changed-review", "different-acceptance", "mutable-release", "dispatch"])
def test_registry_dispatch_sends_the_reviewed_snapshot_and_reports_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], failure: str
) -> None:
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    final = candidate.final_directory(owner, SHA, "reviewed")
    final.mkdir(parents=True)
    publication = final / "transfer.json"
    target = ReleaseTarget(candidate.REPOSITORY, TAG, 42, SHA, TAG)
    accepted = final / "acceptance.json"
    reviewed = b"original full acceptance\r\n"
    files = {
        "policy.json": b"policy",
        "acceptance.json": reviewed,
        candidate.archive_name(TAG): b"benchmark",
        candidate.crate_name(TAG): b"crate",
    }
    original = json.dumps(staging_receipt(target, files)).encode() + b"\r\n"
    digest = hashlib.sha256(original).hexdigest()
    candidate.freeze(final, {publication.name: original, "target.json": serialize_release_target(target), "reviewed.sha256": digest.encode()})
    if failure != "missing-review":
        accepted.write_bytes(b"later acceptance" if failure == "different-acceptance" else reviewed)
    monkeypatch.setattr(candidate, "release_tag", lambda _root: TAG)
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    verified: list[Path] = []

    def verify(_root: Path, _owner: Path, _selection: str, *, commit: str) -> Path:
        assert commit == SHA
        verified.append(accepted)
        assert accepted.read_bytes() == reviewed
        if failure == "changed-review":
            message = "original reviewed native attempt changed"
            raise ValueError(message)
        return accepted

    def immutable(*_args: object) -> None:
        if failure == "mutable-release":
            message = "published release is not immutable"
            raise ValueError(message)

    calls: list[list[str]] = []
    run_url = f"https://github.com/{candidate.REPOSITORY}/actions/runs/123"
    real_run = subprocess.run

    def resolve(executable: str, *, cwd: Path, env: object) -> Path:
        assert (executable, cwd, env) == ("gh", root, None)
        return Path(sys.executable)

    def dispatch(
        argv: list[str], *, cwd: Path, check: bool, timeout: float | None, capture_output: bool = False, **_options: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert cwd == root
        args = argv[1:]
        assert args[:9] == ["workflow", "run", "publish-crates.yml", "--repo", candidate.REPOSITORY, "--ref", TAG, "-f", f"tag={TAG}"]
        assert args[-2:] == ["-f", "acceptance=" + hashlib.sha256(reviewed).hexdigest()]
        assert args[-4:-2] == ["-f", f"digest={digest}"]
        assert Path(args[10].removeprefix("candidate=@")).read_bytes() == original
        calls.append(args)
        code = (
            "import sys; sys.stderr.buffer.write(b'fixture dispatch rejected\\n'); raise SystemExit(17)"
            if failure == "dispatch"
            else f"import sys; sys.stdout.buffer.write({(run_url + '\n').encode('ascii')!r})"
        )
        # Use pytest's redirected descriptors explicitly for the fixture child.
        return real_run(
            [argv[0], "-I", "-c", code],
            cwd=cwd,
            check=check,
            timeout=timeout,
            stdout=subprocess.PIPE if capture_output else sys.stdout.fileno(),
            stderr=subprocess.PIPE if capture_output else sys.stderr.fileno(),
        )

    monkeypatch.setattr(candidate, "verify_existing", verify)
    monkeypatch.setattr(candidate, "check_published_transfer", immutable)
    monkeypatch.setattr(process, "resolve_executable", resolve)
    monkeypatch.setattr(subprocess, "run", dispatch)
    assert_dispatch_outcome(root, owner, verified, failure)
    assert capfd.readouterr() == (run_url + "\n" if failure == "none" else "", "fixture dispatch rejected\n" if failure == "dispatch" else "")
    assert len(calls) == (1 if failure in {"none", "dispatch"} else 0)
    assert publication.read_bytes() == original


def assert_dispatch_outcome(root: Path, owner: Path, verified: list[Path], failure: str) -> None:
    """Require each injected boundary failure to retain its intended diagnostic."""
    if failure == "none":
        candidate.upload_dispatch(root, owner, "reviewed", TAG)
    elif failure == "dispatch":
        with pytest.raises(subprocess.CalledProcessError) as stopped:
            candidate.upload_dispatch(root, owner, "reviewed", TAG)
        assert stopped.value.returncode == 17
    elif failure == "missing-review":
        with pytest.raises(FileNotFoundError, match=r"acceptance\.json"):
            candidate.upload_dispatch(root, owner, "reviewed", TAG)
        assert verified == []
    else:
        with pytest.raises(ValueError, match=r"native attempt changed|not immutable|bytes differ from the staging receipt"):
            candidate.upload_dispatch(root, owner, "reviewed", TAG)


def test_downstream_checks_never_create_missing_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    owner.mkdir()
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    monkeypatch.setattr(candidate, "shared_main", lambda *_args: pytest.fail("tagging or publication must not create a new review"))
    with pytest.raises(FileNotFoundError, match=r"acceptance\.json"):
        candidate.verify_existing(root, owner, "reviewed")
    assert list(owner.iterdir()) == []


def test_capture_cli_reports_success_only_after_owner_registration(
    owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, owner = owner_record
    candidate.remember_owner(root, owner)
    other = owner.parent / "other owner"
    other.mkdir()
    for source in owner.iterdir():
        (other / source.name).write_bytes(source.read_bytes())
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["release_candidate.py", "capture", str(other)])
    monkeypatch.setattr(candidate, "capture", lambda *_args, **_kwargs: {"owner_directory": str(other)})

    with pytest.raises(SystemExit) as failure:
        candidate.main()

    captured = capsys.readouterr()
    assert failure.value.code == 2
    assert captured.out == ""
    assert "immutable output differs" in captured.err
    assert "Traceback" not in captured.err
    assert candidate.selected_owner(root) == owner.resolve()


@pytest.mark.parametrize("owner_argument", [[], [""]])
def test_cli_recovers_the_registered_owner_without_shell_context(
    owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], owner_argument: list[str]
) -> None:
    root, owner = owner_record
    candidate.remember_owner(root, owner)
    accepted = owner / "acceptance.json"
    accepted.write_bytes(b"reviewed acceptance")
    monkeypatch.chdir(root)
    monkeypatch.setattr("sys.argv", ["release_candidate.py", "verify", *owner_argument])
    received: list[Path] = []

    def verify(_root: Path, selected: Path, selection: str) -> Path:
        assert _root == root
        assert selection == "reviewed"
        received.append(selected)
        return accepted

    monkeypatch.setattr(candidate, "verify", verify)
    candidate.main()
    assert received == [owner.resolve()]
    assert json.loads(capsys.readouterr().out)["sha256"] == hashlib.sha256(accepted.read_bytes()).hexdigest()


@pytest.mark.parametrize("explicit_owner", [False, True])
def test_status_uses_original_checkpoint_and_raw_evidence_before_registration(
    owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *, explicit_owner: bool
) -> None:
    root, _unused_owner = owner_record
    checkpoint = "target/original checkpoint"
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    monkeypatch.setattr(candidate, "load_performance_release", lambda *_args: SimpleNamespace(payload="scratch.run", manifest="scratch.evidence"))
    checkpoint_path = root / checkpoint
    checkpoint_path.mkdir(parents=True)
    owner = root.parent / "selected owner" if explicit_owner else candidate.owner_directory(root, checkpoint)
    explicit = str(owner) if explicit_owner else ""
    owner.mkdir(parents=True)
    with pytest.raises(ValueError, match="preparation"):
        candidate.release_status(root, explicit, "reviewed", checkpoint)
    assert "Next:" not in capsys.readouterr().out
    (owner / "preparation.json").write_bytes(b"original preparation")
    with pytest.raises(ValueError, match="checkpoint header"):
        candidate.release_status(root, explicit, "reviewed", checkpoint)
    (checkpoint_path / "header.json").write_bytes(b"original checkpoint header")
    candidate.release_status(root, explicit, "reviewed", checkpoint)
    expected = ["Next:", "just", "performance-resume", checkpoint]
    if explicit_owner:
        expected.extend(["--owner-directory", str(owner)])
    assert shlex.split(capsys.readouterr().out.splitlines()[-1]) == expected
    assert not (candidate.selection_directory(root) / "owner.json").exists()

    (root / "scratch.run").write_bytes(b"original run")
    with pytest.raises(ValueError, match="without a complete matching handoff"):
        candidate.release_status(root, explicit, "reviewed", checkpoint)
    (root / "scratch.evidence").write_bytes(b"original evidence")
    # Capture can stop after freezing the policy and before writing the publication receipt.
    (owner / "policy.json").write_bytes(b"original policy")
    candidate.release_status(root, explicit, "reviewed", checkpoint)
    assert shlex.split(capsys.readouterr().out.splitlines()[-1]) == ["Next:", "just", "performance-capture", str(owner), "--retained-scratch"]

    (owner / "run.json").write_bytes(b"original run")
    (owner / "evidence.json").write_bytes(b"original evidence")
    candidate.release_status(root, explicit, "reviewed", checkpoint)
    assert shlex.split(capsys.readouterr().out.splitlines()[-1]) == ["Next:", "just", "performance-capture", str(owner)]
    assert sorted(path.name for path in owner.iterdir()) == ["evidence.json", "policy.json", "preparation.json", "run.json"]
    (owner / "preparation.json").unlink()
    with pytest.raises(ValueError, match="without a complete matching handoff"):
        candidate.release_status(root, explicit, "reviewed", checkpoint)


def test_status_suggests_removing_only_an_empty_abandoned_reservation(owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = owner_record
    checkpoint = "target/original checkpoint"
    owner = candidate.owner_directory(root, checkpoint)
    pending = owner.with_name(owner.name + ".pending")
    pending.mkdir(parents=True)
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    monkeypatch.setattr(candidate, "load_performance_release", lambda *_args: SimpleNamespace(payload="scratch.run", manifest="scratch.evidence"))
    with pytest.raises(ValueError, match="Confirm no acquisition writer is active") as error:
        candidate.release_status(root, "", "reviewed", checkpoint)
    assert shlex.join(("rmdir", str(pending))) in str(error.value)
    assert list(pending.iterdir()) == []

    saved = pending / "preparation.json"
    saved.write_bytes(b"original preparation")
    with pytest.raises(ValueError, match="move the reservation intact"):
        candidate.release_status(root, "", "reviewed", checkpoint)
    assert saved.read_bytes() == b"original preparation"


@pytest.mark.parametrize("index_contents", [None, b"prior index"])
def test_report_status_requires_every_publication_output(
    owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], index_contents: bytes | None
) -> None:
    root, owner = owner_record
    current, index, latest = "current.md", "runs/index.json", "runs/latest.json"
    outputs = {current: b"promoted report", index: b"promoted index", latest: b"promoted latest pointer"}
    (root / "runs").mkdir()
    for name in (current, latest):
        (root / name).write_bytes(outputs[name])
    if index_contents is not None:
        (root / index).write_bytes(index_contents)
    (owner / "publication.json").write_bytes(
        json.dumps({"current": current, "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in outputs.items()}}).encode()
    )
    payload, manifest = "original.run.json", "original.evidence.json"
    for name, original in ((payload, "run.json"), (manifest, "evidence.json")):
        (root / name).write_bytes(original.encode())
        (owner / original).write_bytes(original.encode())
    monkeypatch.setattr(candidate, "load_performance_release", lambda *_args: SimpleNamespace(payload=payload, manifest=manifest))

    assert candidate.report_release_step(root, owner, ()) == ("just", "performance-doc", "--payload", payload, "--manifest", manifest)
    assert index in capsys.readouterr().out

    (root / manifest).write_bytes(b"other acquisition")
    with pytest.raises(ValueError, match="scratch evidence differs"):
        candidate.report_release_step(root, owner, ())
    assert (root / manifest).read_bytes() == b"other acquisition"

    (root / index).write_bytes(outputs[index])
    assert candidate.report_release_step(root, owner, ()) == ("just", "release-evidence")


@pytest.mark.parametrize("phase", ["restore-scratch", "promote-report", "review", "tag", "push", "prepare", "stage"])
def test_fresh_shell_status_uses_the_existing_selection_and_exact_ref(
    owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], phase: str
) -> None:
    root, owner = owner_record
    report = b"promoted report"
    awaiting_report = phase in {"restore-scratch", "promote-report"}
    if not awaiting_report:
        (root / "current.md").write_bytes(report)
    receipt = json.dumps({"current": "current.md", "outputs": {"current.md": {"sha256": hashlib.sha256(report).hexdigest()}}}).encode()
    (owner / "publication.json").write_bytes(receipt)
    (owner / "publication.sha256").write_bytes(hashlib.sha256(receipt).hexdigest().encode())
    candidate.remember_owner(root, owner)
    selection = "renewed-ci" if phase == "stage" else "reviewed"
    final = candidate.final_directory(owner, SHA, selection)
    reviewed = not awaiting_report and phase != "review"
    if reviewed:
        final.mkdir(parents=True)
        (final / "acceptance.json").write_bytes(b"original reviewed bytes")
    payload, manifest = "target/original.run.json", "target/original.evidence.json"
    (owner / "run.json").write_bytes(b"retained payload")
    (owner / "evidence.json").write_bytes(b"retained manifest")
    if phase == "promote-report":
        (root / "target").mkdir()
        (root / payload).write_bytes(b"retained payload")
        (root / manifest).write_bytes(b"retained manifest")
    monkeypatch.setattr(candidate, "load_performance_release", lambda *_args: SimpleNamespace(payload=payload, manifest=manifest))
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["release_candidate.py", "status", "--checkpoint", "target/checkpoint", "--selection", selection])
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    monkeypatch.setattr(candidate, "require_release_checkout", lambda *_args: None)
    ref = f"refs/tags/{TAG}"

    def git(args: list[str], *, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[bytes]:
        assert cwd == root
        if args[1] == "ls-remote":
            assert reviewed
            assert not check
            assert args[2:] == ["--exit-code", "--tags", f"https://github.com/{candidate.REPOSITORY}.git", ref, f"{ref}^{{}}"]
            if phase in {"prepare", "stage"}:
                return subprocess.CompletedProcess(args, 0, f"{'b' * 40}\t{ref}\n{SHA}\t{ref}^{{}}\n".encode())
            return subprocess.CompletedProcess(args, 2, b"")
        assert (args[1], phase) in {("show-ref", "tag"), ("show-ref", "push"), ("--no-replace-objects", "push")}
        return subprocess.CompletedProcess(args, 1 if phase == "tag" else 0, b"")

    def gh(executable: str, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[bytes]:
        assert executable == "gh"
        assert cwd == root
        assert args[:12] == [
            "run",
            "list",
            "--repo",
            candidate.REPOSITORY,
            "--workflow",
            "prepare-release.yml",
            "--event",
            "push",
            "--branch",
            TAG,
            "--commit",
            SHA,
        ]
        run = {
            "databaseId": 73,
            "attempt": 1,
            "status": "queued" if phase == "prepare" else "completed",
            "conclusion": "" if phase == "prepare" else "success",
            "headBranch": TAG,
            "headSha": SHA,
            "event": "push",
        }
        return subprocess.CompletedProcess(args, 0, json.dumps([run]).encode())

    monkeypatch.setattr(candidate, "run_git_bytes", git)
    monkeypatch.setattr(candidate, "run_command_bytes", gh)
    draft = GitHubRelease(candidate.REPOSITORY, TAG, 42, draft=True, immutable=False, prerelease=False, assets=(), title=TAG)
    monkeypatch.setattr(candidate, "lookup_release", lambda *_args: draft)
    expected = {
        "restore-scratch": ["just", "performance-capture", str(owner)],
        "promote-report": ["just", "performance-doc", "--payload", payload, "--manifest", manifest],
        "review": ["just", "release-evidence"],
        "tag": ["just", "tag", TAG, "--commit", SHA],
        "push": ["git", "push", "origin", ref],
        "prepare": ["gh", "run", "watch", "73", "--repo", candidate.REPOSITORY],
        "stage": ["just", "release-stage", "", "", "renewed-ci"],
    }
    candidate.main()
    assert shlex.split(capsys.readouterr().out.splitlines()[-1]) == ["Next:", *expected[phase]]
    if reviewed:
        assert {path.name: path.read_bytes() for path in final.iterdir()} == {"acceptance.json": b"original reviewed bytes"}


def test_conflicting_owner_selection_stops_before_acquisition(owner_record: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    root, owner = owner_record
    candidate.remember_owner(root, owner)
    other = owner.parent / "new acquisition"
    monkeypatch.setattr(candidate, "load_performance_release", lambda *_args: None)
    monkeypatch.setattr(candidate, "measure_and_retain", lambda *_args, **_kwargs: pytest.fail("a known owner conflict must not start acquisition"))
    with pytest.raises(ValueError, match="already selects a different original owner"):
        candidate.acquire(root, other, "target/new-checkpoint", resume=False, progress=candidate.ProgressReporter(mode="none"))
    assert not other.exists()


@pytest.mark.parametrize(("tag", "diagnostic"), [(TAG, "acceptance.json"), ("v9.9.9", "requested publication tag differs")])
def test_publish_recipe_rejects_wrong_tag_or_missing_review_before_publication(tmp_path: Path, tag: str, diagnostic: str) -> None:
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    owner.mkdir()
    (root / "Cargo.toml").write_bytes(f'[package]\nname = "markov-chain-monte-carlo"\nversion = "{TAG[1:]}"\n'.encode())
    source = (ROOT / "justfile").read_text(encoding="utf-8")
    header = next(line for line in source.splitlines() if line.startswith("release-publish "))
    bootstrap = root / "candidate-bootstrap.py"
    bootstrap.write_text(
        "import sys\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tooling import release_candidate as candidate\n"
        f"candidate.resolve_revision = lambda *_args: {SHA!r}\n"
        'def unexpected(*_args):\n    raise RuntimeError("invoked RRT before verifying the existing review")\n'
        "candidate.shared_main = unexpected\ncandidate.main()\n",
        encoding="utf-8",
        newline="\n",
    )
    marker = root / "published"
    overrides = (
        "\n[positional-arguments]\n_release-candidate *args:\n    "
        f'{shlex.quote(Path(sys.executable).as_posix())} -I {shlex.quote(bootstrap.as_posix())} "$@"\n\n'
        + header
        + f"\n    touch {shlex.quote(marker.as_posix())}\n"
    )
    (root / "justfile").write_text("set allow-duplicate-recipes\n" + source + overrides, encoding="utf-8", newline="\n")
    result = run_command("just", ["release-publish", tag, str(owner)], cwd=root, check=False)
    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert "invoked RRT before verifying the existing review" not in result.stderr
    assert not marker.exists()
