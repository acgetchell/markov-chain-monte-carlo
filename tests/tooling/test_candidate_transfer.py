"""Exercise the actual shared handoff and MCMC's review and registry policy."""

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from research_repo_tools import release_publishing, release_staging
from research_repo_tools.cli import main as shared_main
from research_repo_tools.evidence import deterministic_json
from research_repo_tools.registry import RegistryVersion
from research_repo_tools.release_assets import GitHubRelease, ReleaseTarget, serialize_release_target
from tooling import release_candidate as candidate

from tests.tooling.support_evidence import fetch_staged_assets, install_transfer

SHA = "a" * 40
TAG = "v0.5.3"
CRATE = candidate.crate_name(TAG)
BENCHMARK = candidate.archive_name(TAG)


@pytest.fixture
def transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Select the four release assets and independent provider observations."""
    target = ReleaseTarget(candidate.REPOSITORY, TAG, 42, SHA, TAG)
    payloads = {name: name.encode() + b"\r\n\xff" for name in ("policy.json", "acceptance.json", BENCHMARK, CRATE)}
    return install_transfer(tmp_path, monkeypatch, target, payloads)


@pytest.mark.parametrize("failure", ["none", "ref", "commit", "actor", "assumed-digest", "asset-id", "bytes"])
def test_actual_fetch_handoff_rejects_replacement(transfer: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    payload = deterministic_json(transfer["data"])
    digest = hashlib.sha256(payload).hexdigest()
    if failure in {"ref", "commit", "actor"}:
        monkeypatch.setenv({"ref": "GITHUB_REF", "commit": "GITHUB_SHA", "actor": "GITHUB_TRIGGERING_ACTOR"}[failure], "changed")
    elif failure == "assumed-digest":
        digest = "b" * 64
    elif failure == "asset-id":
        transfer["observed"][BENCHMARK]["id"] += 100
    elif failure == "bytes":
        original = transfer["payloads"][BENCHMARK]
        transfer["payloads"][BENCHMARK] = b"X" + original[1:]
    output = tmp_path / "incoming-candidate"
    status = fetch_staged_assets(tmp_path, payload, digest, monkeypatch)
    if failure == "none":
        assert status == 0
        assert {path.name: path.read_bytes() for path in output.iterdir()} == transfer["payloads"]
    else:
        assert status != 0
        assert not output.exists()
        if failure in {"ref", "commit", "actor", "assumed-digest", "asset-id"}:
            assert "download" not in transfer["calls"]


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("duplicate", "duplicate JSON key"),
        ("missing", "asset inventory"),
        ("extra", "asset inventory"),
        ("state", "complete RRT"),
        ("legacy", "complete RRT"),
        ("bool-id", "asset identity or size"),
        ("digest", "full SHA-256"),
        ("alias", "distinct IDs"),
        ("input", "input selection"),
        ("dependencies", "SHA-256"),
        ("oversize", "size"),
        ("repository", "this repository"),
        ("title", "exact release title"),
    ],
)
def test_consumer_parser_rejects_invalid_receipt_fields(transfer: dict[str, Any], failure: str, diagnostic: str) -> None:
    data = transfer["data"]
    if failure == "missing":
        del data["assets"][BENCHMARK]
    elif failure == "extra":
        data["assets"]["other.tar.gz"] = data["assets"][BENCHMARK]
    elif failure == "state":
        data["state"] = "staging"
    elif failure == "legacy":
        data["schema"] = 1
    elif failure == "bool-id":
        data["assets"][BENCHMARK]["id"] = True
    elif failure == "digest":
        data["assets"][BENCHMARK]["sha256"] = "short"
    elif failure == "alias":
        data["assets"][BENCHMARK]["id"] = data["assets"]["policy.json"]["id"]
    elif failure == "input":
        data["inputs"][BENCHMARK]["sha256"] = "0" * 64
    elif failure == "dependencies":
        del data["dependencies_sha256"]
    elif failure == "oversize":
        data["assets"][BENCHMARK]["size"] = data["inputs"][BENCHMARK]["size"] = 2**60
    elif failure in {"repository", "title"}:
        data["target"]["repository" if failure == "repository" else "expected_title"] = "acgetchell/other" if failure == "repository" else "Other release"
    payload = deterministic_json(data)
    if failure == "duplicate":
        payload = payload.replace(b'"state": "complete"', b'"state": "complete", "state": "complete"')
        assert payload != deterministic_json(data)
    with pytest.raises(ValueError, match=diagnostic):
        candidate.parse_transfer(payload, hashlib.sha256(payload).hexdigest())


def test_receive_reports_missing_dispatch_input_before_reading_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "output"
    missing_approval = tmp_path / "unavailable approval.json"
    monkeypatch.delenv("CANDIDATE_TRANSFER", raising=False)
    monkeypatch.setattr(sys, "argv", ["release_candidate.py", "receive", str(destination), "--published", "--expected", str(missing_approval)])
    with pytest.raises(SystemExit) as failure:
        candidate.main()
    assert failure.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "receive requires CANDIDATE_TRANSFER from the workflow dispatch" in captured.err
    assert not destination.exists()


@pytest.mark.parametrize("key", ["GITHUB_ACTOR", "GITHUB_TRIGGERING_ACTOR", "GITHUB_EVENT_NAME", "GITHUB_WORKFLOW_REF", "GITHUB_SHA", "GITHUB_REF"])
def test_dispatch_authentication_precedes_provider_access(transfer: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv(key, "untrusted")
    payload = deterministic_json(transfer["data"])
    with pytest.raises(ValueError, match="maintainer's exact workflow/tag dispatch"):
        candidate.receive(tmp_path / "checkout", tmp_path / "output", payload, hashlib.sha256(payload).hexdigest(), source=tmp_path)
    assert transfer["calls"] == []
    assert not (tmp_path / "output").exists()


@pytest.fixture
def local_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transfer: dict[str, Any]) -> tuple[Path, Path, Path, Path]:
    """Set up the independently approved inputs and record the retained-crate request."""
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    final = candidate.final_directory(owner, SHA, "reviewed")
    final.mkdir(parents=True)
    for name, payload in transfer["payloads"].items():
        if name != CRATE:
            (final / name).write_bytes(payload)
    for name in ("acquisition.sha256", "publication.sha256"):
        (owner / name).write_bytes(b"a" * 64)
    (final / "native.json").write_bytes(b"original signed selection")
    prepared = tmp_path / "prepared-target.json"
    prepared.write_bytes(serialize_release_target(transfer["target"]))
    monkeypatch.setattr(candidate, "preparation_target", lambda *_args, **_kwargs: prepared)
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    monkeypatch.setattr(candidate, "release_tag", lambda *_args: TAG)
    monkeypatch.setattr(candidate, "verify_existing", lambda *_args, **_kwargs: final / "acceptance.json")
    monkeypatch.setattr(candidate, "parse_candidate_policy", lambda *_args: SimpleNamespace(tag=TAG))
    monkeypatch.setattr(candidate, "archive", lambda *_args: final / BENCHMARK)
    monkeypatch.setattr("research_repo_tools.dependency_provenance.check_release_dependencies", lambda *_args, **_kwargs: ())

    def retain(arguments: list[str]) -> int:
        assert arguments[2:6] == ["release", "evidence", "verify", "tooling/release-evidence.toml"]
        assert Path(arguments[arguments.index("--expected") + 1]).read_bytes() == b"original signed selection"
        output = Path(arguments[arguments.index("--retain-crate") + 1])
        output.mkdir(exist_ok=True)
        (output / CRATE).write_bytes(transfer["payloads"][CRATE])
        return 0

    monkeypatch.setattr(candidate, "shared_main", retain)
    return root, owner, final, prepared


def test_staging_retry_keeps_original_draft_before_any_upload(
    local_stage: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, transfer: dict[str, Any]
) -> None:
    root, owner, final, prepared = local_stage
    target = transfer["target"]

    def interrupted(*_args: object, **_kwargs: object) -> None:
        assert (final / "target.json").read_bytes() == serialize_release_target(target)
        message = "interrupted upload"
        raise OSError(message)

    monkeypatch.setattr(candidate, "stage_release_assets", interrupted)
    with pytest.raises(OSError, match="interrupted upload"):
        candidate.stage(root, owner, "reviewed")
    prepared.write_bytes(serialize_release_target(replace(target, release_id=43)))
    with pytest.raises(ValueError, match="immutable output differs"):
        candidate.stage(root, owner, "reviewed")


@pytest.mark.parametrize("field", ["digest", "commit", "tag", "title"])
def test_stage_checks_owner_assertions_and_prepared_target_before_writing(
    local_stage: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, transfer: dict[str, Any], field: str
) -> None:
    root, owner, final, prepared = local_stage
    if field == "digest":
        (owner / "acquisition.sha256").write_bytes(b"invalid")
    else:
        target = transfer["target"]
        changes = {"commit": {"commit": "b" * 40}, "tag": {"tag": "v9.9.9"}, "title": {"expected_title": "different title"}}[field]
        prepared.write_bytes(serialize_release_target(replace(target, **changes)))
    monkeypatch.setattr(candidate, "stage_release_assets", lambda *_args, **_kwargs: pytest.fail("invalid selection must stop before uploading"))
    diagnostic = "full SHA-256 assertions" if field == "digest" else "staging target differs"
    with pytest.raises(ValueError, match=diagnostic):
        candidate.stage(root, owner, "reviewed")
    assert not (final / "target.json").exists()


def test_shared_batch_retains_original_ids_and_signed_crate(
    local_stage: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, transfer: dict[str, Any]
) -> None:
    root, owner, final, _prepared = local_stage
    observed = transfer["observed"]
    observed.clear()
    target = transfer["target"]
    calls: list[str] = []

    def upload(_root: Path, selected: ReleaseTarget, name: str, payload: bytes, **_kwargs: object) -> tuple[str, int, int, str]:
        assert selected == target
        assert payload == transfer["payloads"][name]
        if name in observed:
            entry = observed[name]
            return name, int(entry["id"]), int(entry["size"]), str(entry["sha256"])
        calls.append(name)
        identifier, size, digest = len(observed) + 1, len(payload), hashlib.sha256(payload).hexdigest()
        observed[name] = {"id": identifier, "size": size, "sha256": digest}
        return name, identifier, size, digest

    monkeypatch.setattr(release_staging, "_upload_asset", upload)
    receipt = candidate.stage(root, owner, "reviewed")
    original = receipt.read_bytes()
    assert candidate.stage(root, owner, "reviewed").read_bytes() == original
    selected = candidate.parse_transfer(original, hashlib.sha256(original).hexdigest())
    assert selected.target == target
    assert set(selected.assets) == {BENCHMARK, CRATE, "acceptance.json", "policy.json"}
    assert selected.assets[CRATE][2] == hashlib.sha256((final / "package" / CRATE).read_bytes()).hexdigest()
    assert (final / "staging.json").read_bytes() == original
    assert set(calls) == set(selected.assets)
    observed[BENCHMARK]["id"] = 999
    with pytest.raises(ValueError, match="previously verified asset ID was replaced"):
        candidate.stage(root, owner, "reviewed")
    assert receipt.read_bytes() == original


def test_owner_records_reject_overwrite_and_path_escape(tmp_path: Path) -> None:
    owner, root = tmp_path / "owner", tmp_path / "checkout"
    root.mkdir()
    owner.mkdir()
    candidate.freeze(owner, {"record.json": b"original\r\n"})
    with pytest.raises(ValueError, match="immutable output differs"):
        candidate.freeze(owner, {"record.json": b"replacement\r\n"})
    with pytest.raises(ValueError, match="separate from the checkout"):
        candidate.owner_directory(root, "", root)
    assert (owner / "record.json").read_bytes() == b"original\r\n"


@pytest.mark.parametrize("phase", ["dispatch", "verifying", "review", "publish", "upload", "approval", "verify"])
def test_status_finds_publication_phase_without_repeating_a_write(
    tmp_path: Path, transfer: dict[str, Any], monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    final = tmp_path / "owner's final selection"
    final.mkdir()
    payload = deterministic_json(transfer["data"])
    digest = hashlib.sha256(payload).hexdigest()
    (final / "transfer.json").write_bytes(payload)
    (final / "target.json").write_bytes(serialize_release_target(transfer["target"]))
    published = phase in {"upload", "approval", "verify"}
    if published or phase == "publish":
        (final / "reviewed.sha256").write_bytes(digest.encode())
    release = replace(transfer["release"](), draft=not published, immutable=published)

    def run(_root: Path, workflow: str, tag: str, commit: str, *, title: str | None = None) -> tuple[int, bool, bool] | None:
        assert (tag, commit) == (TAG, SHA)
        if workflow == "prepare-release.yml":
            return 77, True, True
        assert workflow == ("publish-crates.yml" if published else "release-benchmarks.yml")
        if not published:
            assert title == f"Verify {tag} benchmark receipt {digest}"
        # A later failed verification cannot invalidate the already reviewed receipt.
        return {"verifying": (79, False, False), "review": (79, True, True), "publish": (79, True, False), "approval": (80, False, False)}.get(phase)

    monkeypatch.setattr(candidate, "workflow_run", run)
    monkeypatch.setattr(candidate, "lookup_release", lambda *_args: release)
    monkeypatch.setattr(candidate, "lookup_version", lambda registry, package, version: RegistryVersion(registry, package, version, phase == "verify"))
    context = (str(final.parent), "reviewed")
    expected = {
        "dispatch": ("just", "release-benchmarks", TAG, *context),
        "verifying": ("gh", "run", "watch", "79", "--repo", candidate.REPOSITORY),
        "review": ("just", "release-review", TAG, *context),
        "publish": ("just", "release-publish", TAG, *context),
        "upload": ("just", "release-upload", TAG, *context),
        "approval": ("gh", "run", "view", "80", "--repo", candidate.REPOSITORY),
        "verify": ("just", "release-verify", TAG, str(final / "target.json")),
    }
    before = {path.name: path.read_bytes() for path in final.iterdir()}
    assert candidate.hosted_release_step(tmp_path, final, TAG, SHA, context) == expected[phase]
    assert before == {path.name: path.read_bytes() for path in final.iterdir()}


@pytest.mark.parametrize("failure", ["missing-hosted", "acceptance", "crate", "asset-id", "extra-asset", "none"])
def test_review_reconciles_hosted_receipt_and_signed_archive(
    local_stage: tuple[Path, Path, Path, Path], transfer: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    root, owner, final, prepared = local_stage
    receipt = deterministic_json(transfer["data"])
    digest = hashlib.sha256(receipt).hexdigest()
    (final / "target.json").write_bytes(prepared.read_bytes())
    (final / "transfer.json").write_bytes(receipt)
    (final / "package").mkdir()
    (final / "package" / CRATE).write_bytes(b"changed crate" if failure == "crate" else transfer["payloads"][CRATE])
    if failure == "acceptance":
        (final / "acceptance.json").write_bytes(b"different local acceptance")
    if failure == "asset-id":
        transfer["observed"][BENCHMARK]["id"] += 100
    if failure == "extra-asset":
        transfer["observed"]["unreviewed.json"] = {"id": 90, "size": 2, "sha256": "b" * 64}

    def hosted(_root: Path, tag: str, commit: str, sha: str) -> tuple[int, bool, bool] | None:
        assert (tag, commit, sha) == (TAG, SHA, digest)
        return None if failure == "missing-hosted" else (79, True, True)

    def verify_archive(path: Path, _policy: object, accepted: bytes, *, target: ReleaseTarget) -> None:
        assert target == transfer["target"]
        assert accepted == transfer["payloads"]["acceptance.json"]
        assert path.read_bytes() == transfer["payloads"][BENCHMARK]

    monkeypatch.setattr(candidate, "benchmark_run", hosted)
    monkeypatch.setattr(candidate, "verify_candidate_archive", verify_archive)
    if failure == "none":
        reviewed = candidate.review(root, owner, "reviewed")
        assert reviewed.read_text(encoding="ascii").strip() == digest
    else:
        with pytest.raises(ValueError, match=r"must succeed|differ|identity changed"):
            candidate.review(root, owner, "reviewed")
        assert not (final / "reviewed.sha256").exists()


@pytest.mark.parametrize("failure", ["none", "missing-review", "receipt", "acceptance", "target", "extra-asset", "changed-asset", "after-write"])
def test_rrt_publisher_requires_exact_review_before_mutation(
    local_stage: tuple[Path, Path, Path, Path], transfer: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    root, owner, final, prepared = local_stage
    receipt = deterministic_json(transfer["data"])
    digest = hashlib.sha256(receipt).hexdigest()
    (final / "transfer.json").write_bytes(receipt + (b" " if failure == "receipt" else b""))
    target = transfer["target"]
    (final / "target.json").write_bytes(serialize_release_target(replace(target, release_id=43)) if failure == "target" else prepared.read_bytes())
    if failure != "missing-review":
        (final / "reviewed.sha256").write_bytes(digest.encode())
    if failure == "acceptance":
        (final / "acceptance.json").write_bytes(b"replacement acceptance")
    if failure == "extra-asset":
        transfer["observed"]["unreviewed.json"] = {"id": 90, "size": 2, "sha256": "b" * 64}
    if failure == "changed-asset":
        transfer["observed"][CRATE]["id"] += 100
    calls: list[ReleaseTarget] = []

    def publish(_root: Path, selected: ReleaseTarget) -> GitHubRelease:
        calls.append(selected)
        if failure == "after-write":
            transfer["observed"][CRATE]["id"] += 100
        observed = transfer["release"]()
        assert isinstance(observed, GitHubRelease)
        return replace(observed, draft=False, immutable=True)

    monkeypatch.setattr(candidate, "shared_main", shared_main)
    monkeypatch.setattr(release_publishing, "run_git_command", lambda *_args, **_kwargs: SimpleNamespace(stdout=SHA))
    monkeypatch.setattr(release_publishing, "check_release_source", lambda *_args, **_kwargs: SHA)
    monkeypatch.setattr(release_publishing, "_check_release_source", lambda *_args, **_kwargs: SHA)
    monkeypatch.setattr(release_publishing, "_check_reviewed_target", transfer["release"])
    monkeypatch.setattr(release_publishing, "revalidate_release_target", transfer["release"])
    monkeypatch.setattr(release_publishing, "_release_assertions", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(release_publishing, "_publish_release", publish)
    if failure == "none":
        candidate.publish(root, owner, "reviewed", TAG)
    else:
        with pytest.raises((ValueError, RuntimeError, FileNotFoundError), match=r"differ|failed with exit|reviewed\.sha256"):
            candidate.publish(root, owner, "reviewed", TAG)
    assert calls == ([target] if failure in {"none", "after-write"} else [])


@pytest.mark.parametrize("failure", ["missing", "malformed", "replaced"])
def test_approval_receipt_requires_independent_identity(failure: str) -> None:
    reviewed = b"owner-reviewed full acceptance\r\n"
    digest = hashlib.sha256(reviewed).hexdigest()
    selected = "" if failure == "missing" else "a" * 63 if failure == "malformed" else digest
    expected = reviewed + b"replacement" if failure == "replaced" else None
    diagnostic = "approval receipt differs" if failure == "replaced" else "independently reviewed full acceptance"
    with pytest.raises(ValueError, match=diagnostic):
        candidate.ReviewedAcceptance(selected, Path(CRATE), Path("tools.json"), expected=expected)


def test_explicit_review_selection_preserves_previous_acceptance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    owner.mkdir()
    for name in ("policy.json", "acquisition.sha256", "publication.sha256"):
        (owner / name).write_bytes(b"a" * 64)
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: SHA)
    requests: list[list[str]] = []

    def shared(arguments: list[str]) -> int:
        requests.append(arguments)
        output = Path(arguments[arguments.index("--output") + 1])
        assert Path(arguments[arguments.index("--policy") + 1]) == owner / "policy.json"
        assert arguments[arguments.index("--commit") + 1] == SHA
        selected = Path(arguments[arguments.index("--policy-output") + 1]).parent.name
        value = selected.encode()
        if "--acceptance" in arguments:
            expected = Path(arguments[arguments.index("--acceptance") + 1])
            assert expected != output
            assert expected.read_bytes() == value
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(value)
        return 0

    monkeypatch.setattr(candidate, "shared_main", shared)
    first = candidate.verify(root, owner)
    assert candidate.verify(root, owner) == first
    second = candidate.verify(root, owner, "retry-2")
    assert first.read_bytes() == b"reviewed"
    assert second.read_bytes() == b"retry-2"
    assert ["--acceptance" in arguments for arguments in requests] == [False, True, False]


def test_existing_review_pins_one_commit_and_its_acceptance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, owner = tmp_path / "checkout", tmp_path / "owner"
    root.mkdir()
    other_commit = "c" * 40
    accepted = candidate.final_directory(owner, SHA, "reviewed") / "acceptance.json"
    accepted.parent.mkdir(parents=True)
    previous = b"original reviewed acceptance\r\n"
    accepted.write_bytes(previous)
    for name in ("acquisition.sha256", "publication.sha256"):
        (owner / name).write_bytes(b"a" * 64)

    revisions = iter((SHA, other_commit))
    monkeypatch.setattr(candidate, "resolve_revision", lambda *_args: next(revisions))

    def shared(arguments: list[str]) -> int:
        assert arguments[arguments.index("--commit") + 1] == SHA
        assert "--required-checks" in arguments
        assert Path(arguments[arguments.index("--output") + 1]) == accepted.with_name("revalidated.json")
        expected = Path(arguments[arguments.index("--acceptance") + 1])
        assert expected == accepted
        assert expected.read_bytes() == previous
        return 0

    monkeypatch.setattr(candidate, "shared_main", shared)
    assert candidate.verify_existing(root, owner, "reviewed") == accepted
    assert accepted.read_bytes() == previous
    assert next(revisions) == other_commit
    assert not candidate.final_directory(owner, other_commit, "reviewed").exists()
