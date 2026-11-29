"""MCMC acquisition orchestration aligned with la-stack v0.5.4.

Based on the released adapter at 560b8dd736cdc83441e888e36c25dc5ddc069fea.
RRT owns evidence verification, staging and GitHub publication. MCMC owns its
benchmark declarations and registry dispatch.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from research_repo_tools.archives import ArchiveLimits
from research_repo_tools.benchmark_series import SeriesBaseline, SeriesPair
from research_repo_tools.candidate_handoff import capture_candidate_handoff
from research_repo_tools.candidate_reuse import (
    acquisition_assertion_digest,
    parse_candidate_policy,
    plan_candidate_archive,
    verify_candidate_archive,
    verify_candidate_release,
)
from research_repo_tools.cli import main as shared_main
from research_repo_tools.config import load as load_config
from research_repo_tools.dependency_provenance import check_release_dependencies
from research_repo_tools.evidence import deterministic_json
from research_repo_tools.files import replace_many
from research_repo_tools.measurement import load_measurement, resolve_revision
from research_repo_tools.performance_acquisition import measure_and_retain
from research_repo_tools.performance_progress import ProgressReporter
from research_repo_tools.performance_release import (
    load_performance_release,
    load_preparation,
    load_readme_plan,
    parse_preparation,
    serialize_preparation,
)
from research_repo_tools.process import ExecutableNotFoundError, format_exception_diagnostics, run_command_bytes, run_command_live, run_git_bytes
from research_repo_tools.publication import publish_publication
from research_repo_tools.registry import lookup_version
from research_repo_tools.release_assets import (
    download_release_asset,
    lookup_release,
    parse_release_target,
    require_release_checkout,
    revalidate_release_target,
    serialize_release_target,
)
from research_repo_tools.release_drafts import RECEIPT_SCHEMA
from research_repo_tools.release_interfaces import load_evidence_policy
from research_repo_tools.release_metadata import read_package_info
from research_repo_tools.release_publishing import ReviewedRelease, check_release_source, check_reviewed_release
from research_repo_tools.release_staging import receive_release_assets, stage_release_assets
from research_repo_tools.release_validation import api, artifact_identity, download_artifact, parse_release_json, redact_release_diagnostic
from research_repo_tools.report_inventory import report_configuration
from research_repo_tools.suite_measurement import SuiteMeasurementPlan

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from research_repo_tools.performance_release import PerformanceRelease, Preparation
    from research_repo_tools.release_assets import GitHubRelease, ReleaseTarget

SETTINGS = "tooling/performance-release.toml"
REPOSITORY = "acgetchell/markov-chain-monte-carlo"
BATCH_SCHEMA = "research-repo-tools/release-asset-batch/v1"


def release_tag(root: Path) -> str:
    """Derive the canonical release identity from the observed package."""
    tag = "v" + read_package_info(root).version
    if re.fullmatch(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", tag) is None:
        message = "release context requires a canonical stable package version"
        raise ValueError(message)
    return tag


def selection_directory(root: Path) -> Path:
    """Address one original selection by checkout and tag, never by latest time."""
    checkout = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()
    directory = Path.home() / ".local/state/markov-chain-monte-carlo/releases" / checkout / release_tag(root)
    return owner_directory(root, "", directory)


def owner_directory(root: Path, checkpoint: str, selected: Path | None = None) -> Path:
    """Keep the operator's immutable record outside candidate-controlled files."""
    root = root.resolve()
    if selected is None:
        identity = hashlib.sha256(str((root / checkpoint).resolve()).encode("utf-8")).hexdigest()
        selected = Path.home() / ".local/state/markov-chain-monte-carlo/acquisitions" / release_tag(root) / identity
    directory = selected.expanduser().resolve()
    if directory.is_relative_to(root) or root.is_relative_to(directory):
        message = "acquisition owner directory must be separate from the checkout"
        raise ValueError(message)
    return directory


def freeze(directory: Path, files: dict[str, bytes]) -> None:
    """Retain files under exclusive writer control and reject conflicting bytes.

    A caught write failure triggers rollback. A process crash can leave a partial
    group. See docs/dev/release-recovery.md before retrying an interrupted write.
    """
    directory = directory.resolve(strict=True)
    updates = {directory / name: data for name, data in files.items()}
    if any(not path.resolve().is_relative_to(directory) for path in updates):
        message = "owner files must remain within their record directory"
        raise ValueError(message)

    def unchanged() -> None:
        for path, data in updates.items():
            if path.exists() and path.read_bytes() != data:
                message = f"immutable output differs: {path.name}"
                raise ValueError(message)

    unchanged()
    replace_many(updates, verify=unchanged)


def remember_owner(root: Path, owner: Path) -> None:
    """Register the original Step 1 assertions frozen by the acquisition owner."""
    policy = parse_candidate_policy((owner / "policy.json").read_bytes())
    if policy.tag != release_tag(root):
        message = "acquisition tag differs from the package release context"
        raise ValueError(message)
    directory = selection_directory(root)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = {
        "schema": 1,
        "repository": REPOSITORY,
        "checkout": str(root.resolve()),
        "tag": policy.tag,
        "owner": str(owner.resolve()),
        "acquisition": (owner / "acquisition.sha256").read_text(encoding="ascii").strip(),
        "publication": (owner / "publication.sha256").read_text(encoding="ascii").strip(),
    }
    freeze(directory, {"owner.json": json.dumps(record, sort_keys=True).encode("utf-8") + b"\n"})


def selected_owner(root: Path, explicit: str = "") -> Path:
    """Check that an explicit owner is separate from the checkout.

    With no explicit path, verify the registered checkout, tag, policy and
    independent digests before returning the recorded owner directory.
    """
    if explicit:
        return owner_directory(root, "", Path(explicit))
    path = selection_directory(root) / "owner.json"
    try:
        data = parse_release_json(path.read_bytes())
    except FileNotFoundError as error:
        message = "no original Step 1 owner selection; restore its external owner.json or pass the original owner directory explicitly"
        raise ValueError(message) from error
    fields = {"schema", "repository", "checkout", "tag", "owner", "acquisition", "publication"}
    if (
        not isinstance(data, dict)
        or set(data) != fields
        or type(data["schema"]) is not int
        or data["schema"] != 1
        or (data["repository"], data["checkout"], data["tag"]) != (REPOSITORY, str(root.resolve()), release_tag(root))
        or not isinstance(data["owner"], str)
        or not Path(data["owner"]).is_absolute()
    ):
        message = "original owner selection differs from this checkout and release"
        raise ValueError(message)
    owner = owner_directory(root, "", Path(data["owner"]))
    for field in ("acquisition", "publication"):
        digest = data[field]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            message = "owner selection requires original SHA-256 assertions"
            raise ValueError(message)
        if (owner / f"{field}.sha256").read_text(encoding="ascii").strip() != digest:
            message = "original owner assertions changed; restore the retained selection"
            raise ValueError(message)
    policy = parse_candidate_policy((owner / "policy.json").read_bytes())
    if policy.tag != data["tag"] or acquisition_assertion_digest(policy) != data["acquisition"]:
        message = "original owner policy differs from the retained selection"
        raise ValueError(message)
    if hashlib.sha256((owner / "publication.json").read_bytes()).hexdigest() != data["publication"]:
        message = "original publication receipt differs from the retained selection"
        raise ValueError(message)
    return owner


def preparation_record(owner: Path) -> Path:
    """Use the captured owner record or its independent pre-measurement reservation."""
    original = owner / "preparation.json"
    reserved = owner.with_name(owner.name + ".pending") / "preparation.json"
    if reserved.parent.is_symlink() or reserved.parent.is_junction() or reserved.is_symlink():
        message = "acquisition preparation reservation must not be a link"
        raise ValueError(message)
    if not reserved.is_file():
        return original
    if original.is_file() and original.read_bytes() != reserved.read_bytes():
        message = "captured preparation differs from the original acquisition"
        raise ValueError(message)
    return reserved


def _capture_preparation(root: Path, settings: PerformanceRelease, owner: Path) -> Preparation:
    """Load the verified preparation, restoring missing scratch from the owner's original."""
    original = preparation_record(owner).read_bytes()
    path = root.resolve() / settings.preparation
    with ExitStack() as rollback:
        try:
            preparation = load_preparation(root, settings)
        except FileNotFoundError as error:
            # Only restore the scratch file after the shared loader has checked its path.
            if error.filename != str(path):
                raise
            freeze(root, {settings.preparation: original})
            rollback.callback(path.unlink)
            preparation = load_preparation(root, settings)
        if serialize_preparation(preparation) != original or path.read_bytes() != original:
            message = "independent preparation changed since acquisition"
            raise ValueError(message)
        rollback.pop_all()
    return preparation


def capture(root: Path, owner: Path, *, retained_scratch: bool = False) -> dict[str, str]:
    """Finish the trusted owner's receipt from its already retained original bytes."""
    settings = load_performance_release(root, SETTINGS)
    preparation = _capture_preparation(root, settings, owner)
    if not retained_scratch:
        freeze(root, {settings.payload: (owner / "run.json").read_bytes(), settings.manifest: (owner / "evidence.json").read_bytes()})
    # RRT validates both scratch files before freezing them together with the receipt.
    _plan, acquisition, publication = capture_candidate_handoff(root, settings, owner)
    if preparation_record(owner).read_bytes() != serialize_preparation(preparation):
        message = "captured preparation differs from the original acquisition"
        raise ValueError(message)
    return {"owner_directory": str(owner), "acquisition_sha256": acquisition, "publication_sha256": publication}


def retained_capture_command(root: Path, owner: Path, payload: str, manifest: str) -> tuple[str, ...] | None:
    """Prefer the owner's raw pair, or select retained scratch with the original preparation.

    Return None when neither location has raw evidence. Raise on incomplete evidence
    so that a retry cannot start a new acquisition.
    """
    originals = (owner / "run.json", owner / "evidence.json")
    scratch = (root / payload, root / manifest)
    if preparation_record(owner).is_file():
        if all(path.is_file() for path in originals):
            return ("just", "performance-capture", str(owner))
        if all(path.is_file() for path in scratch):
            return ("just", "performance-capture", str(owner), "--retained-scratch")
    if any(path.exists() for path in (*originals, *scratch)):
        message = "retained evidence exists without a complete matching handoff; reconcile the original owner and scratch before acquisition"
        raise ValueError(message)
    return None


@contextmanager
def acquisition_preparation(root: Path, settings: PerformanceRelease, owner: Path, checkpoint: str, *, resume: bool) -> Iterator[Preparation]:
    """Reserve a fresh preparation until RRT starts its journal, or reuse the original on resume."""
    if resume:
        yield _capture_preparation(root, settings, owner)
        return
    preparation = load_preparation(root, settings)
    journal = root / checkpoint
    if owner.exists() or journal.exists():
        message = f"fresh acquisition requires an unused owner and checkpoint: {owner}, {journal}"
        raise ValueError(message)
    pending = owner.with_name(owner.name + ".pending")
    original = serialize_preparation(preparation)
    pending.mkdir(mode=0o700, parents=True)
    try:
        freeze(pending, {"preparation.json": original})
        yield preparation
    except Exception as error:
        # A normal preflight failure precedes journal creation and every timed unit.
        try:
            if not any(path.exists() for path in (journal, owner, root / settings.payload, root / settings.manifest)):
                saved = pending / "preparation.json"
                entries = set(pending.iterdir())
                if entries == {saved} and saved.is_file() and saved.read_bytes() == original:
                    saved.unlink()
                    entries.clear()
                if not entries:
                    pending.rmdir()
        except OSError as cleanup:
            error.add_note(f"Could not clean up acquisition reservation {pending}: {cleanup}")
        raise


def acquire(root: Path, owner: Path, checkpoint: str, *, resume: bool, progress: ProgressReporter) -> dict[str, str]:
    """Measure the reserved preparation and register RRT's complete handoff before promotion."""
    settings = load_performance_release(root, SETTINGS)
    if (selection_directory(root) / "owner.json").exists() and selected_owner(root) != owner.resolve():
        message = "this checkout/tag already selects a different original owner; use that record or explicitly reconcile the release before acquisition"
        raise ValueError(message)
    if recovery := retained_capture_command(root, owner, settings.payload, settings.manifest):
        message = f"raw acquisition already retained; use {shlex.join(recovery)}"
        raise ValueError(message)
    with acquisition_preparation(root, settings, owner, checkpoint, resume=resume) as preparation:
        check_release_dependencies(root)
        measurement = load_measurement(root, settings.measurement)
        _, report = report_configuration(root, settings.report)
        if (
            not isinstance(measurement, SuiteMeasurementPlan)
            or (measurement.schedule is None and measurement.benchmark_series is None)
            or type(report["schema"]) is not int
            or report["schema"] != 2
        ):
            message = "candidate capture requires a scheduled suite or a declared series baseline and a schema-2 complete-run report"
            raise ValueError(message)
        for suite in measurement.suites:
            context = dict(suite.measurement.measurement.context)
            if (context.get("repository"), context.get("acquisition-owner")) != (settings.repository, "local"):
                message = "candidate suite must declare its repository and local acquisition owner"
                raise ValueError(message)
        original = serialize_preparation(preparation)

        def verify_preparation() -> None:
            preparation.verify(root)
            if (root / settings.preparation).read_bytes() != original:
                message = "independent preparation changed since acquisition"
                raise ValueError(message)

        verify_preparation()
        measure_and_retain(
            root,
            settings.measurement,
            preparation.pair,
            payload=settings.payload,
            manifest=settings.manifest,
            working_tree=preparation.working_tree,
            allow_git_mutations=True,
            verify=verify_preparation,
            checkpoint=checkpoint,
            resume=resume,
            progress=progress,
            read_release=partial(api, repository=settings.repository) if isinstance(preparation.pair, (SeriesBaseline, SeriesPair)) else None,
        )
        with progress.stage("publication"):
            verify_preparation()
            plan, acquisition, publication = capture_candidate_handoff(root, settings, owner)
            if preparation_record(owner).read_bytes() != original:
                message = "captured preparation differs from the original acquisition"
                raise ValueError(message)
            remember_owner(root, owner)
            publish_publication(plan)
    return {"owner_directory": str(owner), "acquisition_sha256": acquisition, "publication_sha256": publication}


def final_directory(owner: Path, commit: str, selection: str) -> Path:
    """Name an explicit immutable review slot; never replace an earlier selection."""
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", selection) is None:
        message = "final evidence requires a full commit and a short lowercase review selection name"
        raise ValueError(message)
    return owner / "final" / commit / selection


def candidate_inputs(root: Path, owner: Path, commit: str) -> list[str]:
    """Select the same original evidence and assertions before and after merge."""
    return [
        "--checkout",
        str(root),
        "--policy",
        str(owner / "policy.json"),
        "--commit",
        commit,
        "--payload",
        str(owner / "run.json"),
        "--manifest",
        str(owner / "evidence.json"),
        "--publication-receipt",
        str(owner / "publication.json"),
        "--acquisition-sha256",
        (owner / "acquisition.sha256").read_text(encoding="ascii").strip(),
        "--publication-sha256",
        (owner / "publication.sha256").read_text(encoding="ascii").strip(),
    ]


def preflight(root: Path, owner: Path, commit: str) -> None:
    """Check the preparation commit against the original acquisition before merge."""
    status = shared_main(["--root", str(root), "release", "evidence", "candidate-preflight", *candidate_inputs(root, owner, commit)])
    if status:
        message = f"candidate preflight failed with exit {status}"
        raise RuntimeError(message)
    preparation = parse_preparation((owner / "preparation.json").read_bytes())
    readme = load_readme_plan(root, load_performance_release(root, SETTINGS), identities=preparation.identities)
    if readme.changed_paths:
        changed = ", ".join(path.relative_to(root).as_posix() for path in readme.changed_paths)
        message = f"committed README publication differs from the original acquisition: {changed}"
        raise ValueError(message)


def verify(root: Path, owner: Path, selection: str = "reviewed", *, commit: str | None = None, require_existing: bool = False) -> Path:
    """Bind the separately trusted record to clean HEAD and signed native CI."""
    if commit is None:
        commit = resolve_revision(root, "HEAD")
    final = final_directory(owner, commit, selection)
    accepted = final / "acceptance.json"
    existing = accepted.is_file()
    if require_existing and not existing:
        raise FileNotFoundError(accepted)
    arguments = [
        "--root",
        str(root),
        "release",
        "evidence",
        "candidate",
        "tooling/release-evidence.toml",
        *candidate_inputs(root, owner, commit),
        "--required-checks",
        "--policy-output",
        str(final / "policy.json"),
        "--native-output",
        str(final / "native.json"),
        "--output",
        str(final / "revalidated.json" if existing else accepted),
        "--format",
        "summary",
    ]
    if existing:
        arguments.extend(("--acceptance", str(accepted)))
    with redirect_stdout(sys.stderr):
        status = shared_main(arguments)
    if status:
        message = f"candidate verification failed with exit {status}"
        raise RuntimeError(message)
    return accepted


def verify_existing(root: Path, owner: Path, selection: str, *, commit: str | None = None) -> Path:
    """Revalidate an already reviewed commit without silently creating a selection."""
    return verify(root, owner, selection, commit=commit, require_existing=True)


def archive(owner: Path, commit: str, selection: str = "reviewed") -> Path:
    """Derive an immutable release archive without acquisition or native work."""
    final = final_directory(owner, commit, selection)
    policy = parse_candidate_policy((final / "policy.json").read_bytes())
    if policy.commit != commit:
        message = "selected candidate policy differs from the independently selected commit"
        raise ValueError(message)
    prefix = final.relative_to(owner).as_posix()
    output = f"{prefix}/{archive_name(policy.tag)}"
    publish_publication(plan_candidate_archive(owner, "run.json", "evidence.json", f"{prefix}/policy.json", f"{prefix}/acceptance.json", output))
    verify_candidate_archive(owner / output, policy, (final / "acceptance.json").read_bytes())
    return owner / output


def archive_name(tag: str) -> str:
    """Name the single canonical benchmark asset for the release."""
    return f"markov-chain-monte-carlo-{tag}-criterion-baseline.tar.gz"


def crate_name(tag: str) -> str:
    """Name the Cargo archive bound to this release."""
    return f"markov-chain-monte-carlo-{tag.removeprefix('v')}.crate"


def transfer_digest(value: object) -> str:
    """Require an independently selected SHA-256."""
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        message = "candidate transfer requires full SHA-256 assertions"
        raise ValueError(message)
    return value


@dataclass(frozen=True, slots=True)
class StagedRelease:
    """MCMC's exact asset names and provider identities from an RRT receipt."""

    target: ReleaseTarget
    assets: Mapping[str, tuple[int, int, str]]

    def check_inventory(self, release: GitHubRelease) -> None:
        """Require the complete reviewed set, including each uploaded state."""
        observed = {name: (identifier, size, digest) for name, identifier, size, digest in release.assets}
        states = {identifier: "uploaded" for identifier, _, _ in self.assets.values()}
        if len(release.assets) != len(self.assets) or observed != self.assets or dict(release.asset_states) != states:
            message = "release asset inventory differs from the reviewed transfer"
            raise ValueError(message)

    def check_file(self, directory: Path, name: str) -> bytes:
        """Verify inert bytes delivered by the unprivileged workflow handoff."""
        _, size, digest = self.assets[name]
        source = directory / name
        if not source.is_symlink() and source.is_file() and source.stat().st_size == size:
            with source.open("rb") as stream:
                data = stream.read(size + 1)
            if len(data) == size and hashlib.sha256(data).hexdigest() == digest:
                return data
        message = f"transported candidate bytes differ from the staging receipt: {name}"
        raise ValueError(message)


def parse_transfer(payload: bytes, digest: str) -> StagedRelease:
    """Read MCMC policy fields from an independently selected complete RRT batch."""
    if len(payload) > 1024 * 1024 or hashlib.sha256(payload).hexdigest() != transfer_digest(digest):
        message = "staging receipt differs from the independently selected digest"
        raise ValueError(message)
    data = parse_release_json(payload)
    if not isinstance(data, dict) or data.get("schema") != BATCH_SCHEMA or data.get("state") != "complete":
        message = "expected a complete RRT staging receipt"
        raise ValueError(message)
    transfer_digest(data.get("dependencies_sha256"))
    if set(data) != {"schema", "state", "target", "inputs", "assets", "dependencies_sha256"}:
        message = "unexpected staging receipt fields"
        raise ValueError(message)
    target = parse_release_target(deterministic_json(data.get("target")))
    if target.repository != REPOSITORY or target.expected_title != target.tag:
        message = "staging receipt must select this repository and its exact release title"
        raise ValueError(message)
    assets = data.get("assets")
    if not isinstance(assets, dict) or set(assets) != {"policy.json", "acceptance.json", archive_name(target.tag), crate_name(target.tag)}:
        message = "unexpected staging receipt asset inventory"
        raise ValueError(message)
    inputs = data.get("inputs")
    if not isinstance(inputs, dict) or inputs.keys() != assets.keys():
        message = "staged assets differ from the input selection"
        raise ValueError(message)
    inventory: dict[str, tuple[int, int, str]] = {}
    limits = ArchiveLimits()
    for name, asset in assets.items():
        if not isinstance(asset, dict) or set(asset) != {"id", "size", "sha256"}:
            message = "invalid staged asset identity"
            raise ValueError(message)
        identifier, size = asset.get("id"), asset.get("size")
        if type(identifier) is not int or identifier <= 0 or type(size) is not int or not 0 < size <= limits.archive_bytes:
            message = "invalid staged asset identity or size"
            raise ValueError(message)
        asset_digest = transfer_digest(asset.get("sha256"))
        if deterministic_json(inputs[name]) != deterministic_json({"size": size, "sha256": asset_digest}):
            message = f"staged asset differs from the input selection: {name}"
            raise ValueError(message)
        inventory[name] = identifier, size, asset_digest
    if len({identifier for identifier, _, _ in inventory.values()}) != len(inventory):
        message = "staged assets must have distinct IDs"
        raise ValueError(message)
    return StagedRelease(target, MappingProxyType(inventory))


def preparation_target(root: Path, owner: Path, selection: str, *, commit: str | None = None, run_id: str = "") -> Path:
    """Retrieve the original authenticated target through the installed supplier."""
    if commit is None:
        commit = resolve_revision(root, "HEAD")
    require_release_checkout(root, commit)
    final = final_directory(owner, commit, selection)
    output = final / "preparation"
    native_sha256 = hashlib.sha256((final / "native.json").read_bytes()).hexdigest()
    status = shared_main(
        [
            "--root",
            str(root),
            "release",
            "assets",
            "retrieve",
            "tooling/draft-receipt.toml",
            "--commit",
            commit,
            "--tag",
            release_tag(root),
            "--expected-native-sha256",
            native_sha256,
            *(["--run-id", run_id] if run_id else []),
            "--output",
            str(output),
        ]
    )
    if status:
        message = f"original preparation retrieval failed with exit {status}"
        raise RuntimeError(message)
    return output / "target.json"


def recovered_target(final: Path, tag: str, commit: str, recovery: tuple[str, str, str, str]) -> Path:
    """Authenticate the maintainer-selected recovery artifact against the original draft and native selection."""
    run_id, artifact_id, digest, release_id = recovery
    if any(re.fullmatch(r"[1-9][0-9]*", value) is None for value in (run_id, artifact_id, release_id)):
        message = "recovery requires positive run, artifact, and release IDs"
        raise ValueError(message)
    transfer_digest(digest)
    run = api(f"actions/runs/{run_id}", repository=REPOSITORY)
    if (
        run["id"] != int(run_id)
        or run["repository"]["full_name"] != REPOSITORY
        or run["head_repository"]["full_name"] != REPOSITORY
        or (run["actor"]["login"], run["triggering_actor"]["login"]) != ("acgetchell", "acgetchell")
        or (run["event"], run["head_branch"]) != ("workflow_dispatch", "main")
        or run["path"] not in {".github/workflows/recover-release-draft.yml" + suffix for suffix in ("", "@main", "@refs/heads/main")}
        or (run["status"], run["conclusion"], run["run_attempt"]) != ("completed", "success", 1)
    ):
        message = "expected a successful original draft recovery dispatch from main"
        raise ValueError(message)
    artifact = artifact_identity(api(f"actions/artifacts/{artifact_id}", repository=REPOSITORY), run, f"recovered-draft-{run_id}-1", max_bytes=1024 * 1024)
    if artifact["id"] != int(artifact_id) or artifact["digest"] != f"sha256:{digest}":
        message = "recovery artifact differs from the independently reviewed ID or digest"
        raise ValueError(message)
    with tempfile.TemporaryDirectory(prefix="mcmc-draft-recovery-") as temporary:
        source = Path(temporary) / "receipt"
        download_artifact(REPOSITORY, artifact, source, ("draft-receipt.json", "target.json"), max_bytes=1024 * 1024)
        receipt_bytes = (source / "draft-receipt.json").read_bytes()
        target_bytes = (source / "target.json").read_bytes()
    target = parse_release_target(target_bytes)
    receipt = parse_release_json(receipt_bytes)
    if (target.repository, target.tag, target.commit, target.expected_title, target.release_id) != (REPOSITORY, tag, commit, tag, int(release_id)):
        message = "recovered target differs from the independently reviewed draft"
        raise ValueError(message)
    if not isinstance(receipt, dict) or deterministic_json(receipt) != deterministic_json(
        {
            "schema": RECEIPT_SCHEMA,
            "repository": REPOSITORY,
            "tag": tag,
            "commit": commit,
            "title": tag,
            "state": "captured",
            "release_id": target.release_id,
            "notes_sha256": transfer_digest(receipt.get("notes_sha256")),
            "selection_sha256": hashlib.sha256((final / "native.json").read_bytes()).hexdigest(),
        }
    ):
        message = "recovered receipt differs from the captured target or original native selection"
        raise ValueError(message)
    directory = final / "recovery"
    directory.mkdir(mode=0o700, exist_ok=True)
    freeze(
        directory,
        {"selection.json": deterministic_json({"run": int(run_id), "artifact": artifact}), "draft-receipt.json": receipt_bytes, "target.json": target_bytes},
    )
    return directory / "target.json"


def stage(root: Path, owner: Path, selection: str, run_id: str = "", *, recovery: tuple[str, str, str, str] | None = None) -> Path:
    """Stage every release asset, including the canonical archive, in one RRT batch."""
    for name in ("acquisition.sha256", "publication.sha256"):
        transfer_digest((owner / name).read_text(encoding="ascii").strip())
    commit = resolve_revision(root, "HEAD")
    accepted = verify_existing(root, owner, selection, commit=commit)
    final = final_directory(owner, commit, selection)
    policy = parse_candidate_policy((final / "policy.json").read_bytes())
    if recovery is None:
        target_path = preparation_target(root, owner, selection, commit=commit, run_id=run_id)
    else:
        target_path = recovered_target(final, policy.tag, commit, recovery)
    target = parse_release_target(target_path.read_bytes())
    if (target.repository, target.tag, target.commit, target.expected_title) != (REPOSITORY, policy.tag, commit, policy.tag):
        message = "staging target differs from the accepted candidate"
        raise ValueError(message)
    freeze(final, {"target.json": serialize_release_target(target)})
    artifact = archive(owner, commit, selection)
    crate_directory = final / "package"
    status = shared_main(
        [
            "--root",
            str(root),
            "release",
            "evidence",
            "verify",
            "tooling/release-evidence.toml",
            "--checkout",
            str(root),
            "--commit",
            commit,
            "--version",
            policy.tag.removeprefix("v"),
            "--expected",
            str(final / "native.json"),
            "--output",
            str(final / "native-rechecked.json"),
            "--retain-crate",
            str(crate_directory),
        ]
    )
    if status:
        message = f"signed Cargo archive retention failed with exit {status}"
        raise RuntimeError(message)
    destination = final / "transfer.json"
    stage_release_assets(
        root,
        target,
        (final / "policy.json", accepted, artifact, crate_directory / crate_name(policy.tag)),
        journal=final / "staging.json",
        destination=destination,
        approve=True,
        checkout=root,
        dependencies=load_config(root=root).release.published_dependencies,
    )
    return destination


def retained_transfer(final: Path, tag: str, commit: str, *, reviewed: bool) -> tuple[bytes, str, StagedRelease]:
    """Load a staged receipt against the captured target and, when needed, explicit review."""
    payload = (final / "transfer.json").read_bytes()
    digest = (final / "reviewed.sha256").read_text(encoding="ascii").strip() if reviewed else hashlib.sha256(payload).hexdigest()
    record = parse_transfer(payload, digest)
    target = parse_release_target((final / "target.json").read_bytes())
    if record.target != target or (target.tag, target.commit) != (tag, commit):
        message = "saved transfer differs from the current release checkout or captured draft"
        raise ValueError(message)
    return payload, digest, record


def record_path(root: Path, owner: Path, selection: str) -> Path:
    """Locate the staged receipt for this exact clean release checkout."""
    commit = resolve_revision(root, "HEAD")
    require_release_checkout(root, commit)
    final = final_directory(owner, commit, selection)
    retained_transfer(final, release_tag(root), commit, reviewed=False)
    return final / "transfer.json"


def benchmark_run(root: Path, tag: str, commit: str, digest: str) -> tuple[int, bool, bool] | None:
    """Find the hosted verification for the exact staged receipt."""
    return workflow_run(root, "release-benchmarks.yml", tag, commit, title=f"Verify {tag} benchmark receipt {digest}")


def review(root: Path, owner: Path, selection: str) -> Path:
    """Reconcile the original staged files and retain the explicit review digest."""
    commit = resolve_revision(root, "HEAD")
    accepted = verify_existing(root, owner, selection, commit=commit)
    final = accepted.parent
    tag = release_tag(root)
    payload, digest, record = retained_transfer(final, tag, commit, reviewed=False)
    benchmark = benchmark_run(root, tag, commit, digest)
    if benchmark is None or not benchmark[2]:
        message = "the hosted benchmark verification for this staging receipt must succeed before review"
        raise ValueError(message)
    with tempfile.TemporaryDirectory(prefix="markov-chain-monte-carlo-review-") as temporary:
        directory = Path(temporary).resolve() / "reviewed"
        receive_release_assets(root, record.target, payload, transfer_sha256=digest, output=directory)
        # The receiver verified the downloaded files. Bind the local selections to the same receipt.
        policy = parse_candidate_policy(record.check_file(final, "policy.json"))
        verify_candidate_archive(directory / archive_name(tag), policy, record.check_file(final, accepted.name), target=record.target)
        record.check_file(final / "package", crate_name(tag))
    record.check_inventory(revalidate_release_target(root, record.target, checkout=root))
    if (final / "transfer.json").read_bytes() != payload:
        message = "staging receipt changed during review"
        raise ValueError(message)
    freeze(final, {"reviewed.sha256": (digest + "\n").encode("ascii")})
    return final / "reviewed.sha256"


def publish(root: Path, owner: Path, selection: str, tag: str) -> None:
    """Revalidate the named acceptance and invoke RRT's reviewed publisher."""
    commit = resolve_revision(root, "HEAD")
    accepted = verify_existing(root, owner, selection, commit=commit)
    final = accepted.parent
    _, digest, record = retained_transfer(final, tag, commit, reviewed=True)
    record.check_file(final, accepted.name)
    status = shared_main(
        [
            "--root",
            str(root),
            "release",
            "publish",
            tag,
            "--approve",
            "--target",
            str(final / "target.json"),
            "--asset-transfer",
            str(final / "transfer.json"),
            "--transfer-sha256",
            digest,
        ]
    )
    if status:
        message = f"RRT release publication failed with exit {status}; inspect the GitHub release before retrying"
        raise RuntimeError(message)


def workflow_run(root: Path, workflow: str, tag: str, commit: str, *, title: str | None = None) -> tuple[int, bool, bool] | None:
    """Return (run_id, completed, succeeded) for the latest matching run, or None if absent.

    A failed GitHub command or an invalid provider response raises an exception.
    """
    event = "push" if workflow == "prepare-release.yml" else "workflow_dispatch"
    result = run_command_bytes(
        "gh",
        [
            "run",
            "list",
            "--repo",
            REPOSITORY,
            "--workflow",
            workflow,
            "--event",
            event,
            "--branch",
            tag,
            "--commit",
            commit,
            "--limit",
            "50" if title is not None else "1",
            "--json",
            "databaseId,attempt,status,conclusion,headBranch,headSha,event,displayTitle",
        ],
        cwd=root,
    )
    runs = parse_release_json(result.stdout)
    if not isinstance(runs, list) or any(not isinstance(item, dict) for item in runs):
        message = "invalid GitHub workflow run list"
        raise ValueError(message)
    run = next((item for item in runs if title is None or item.get("displayTitle") == title), None)
    if run is None:
        return None
    identifier, attempt = run.get("databaseId"), run.get("attempt")
    status, conclusion = run.get("status"), run.get("conclusion")
    if (
        (run.get("headBranch"), run.get("headSha"), run.get("event")) != (tag, commit, event)
        or type(identifier) is not int
        or identifier <= 0
        or type(attempt) is not int
        or attempt <= 0
        or not isinstance(status, str)
        or not isinstance(conclusion, str)
    ):
        message = "GitHub workflow run differs from the selected release"
        raise ValueError(message)
    print(f"{workflow} run {identifier}, attempt {attempt}: {conclusion or status}")
    return identifier, status == "completed", status == "completed" and conclusion == "success"


def draft_release_step(root: Path, final: Path, release: GitHubRelease, commit: str, context: tuple[str, ...]) -> tuple[str, ...]:
    """Find the next draft action for this exact staged receipt."""
    tag = release.tag
    transfer_path = final / "transfer.json"
    if not transfer_path.is_file():
        if (final / "recovery/selection.json").is_file():
            target = parse_release_target((final / "recovery/target.json").read_bytes())
            if (target.repository, target.tag, target.commit, target.release_id, target.expected_title) != (REPOSITORY, tag, commit, release.identifier, tag):
                message = "recovered staging target differs from the observed draft"
                raise ValueError(message)
            record = parse_release_json((final / "recovery/selection.json").read_bytes())
            if (
                not isinstance(record, dict)
                or type(run := record.get("run")) is not int
                or run <= 0
                or not isinstance(artifact := record.get("artifact"), dict)
                or type(identifier := artifact.get("id")) is not int
                or identifier <= 0
                or artifact.get("name") != f"recovered-draft-{run}-1"
                or not isinstance(digest := artifact.get("digest"), str)
                or not digest.startswith("sha256:")
            ):
                message = "invalid retained recovery selection"
                raise ValueError(message)
            return ("just", "release-stage-recovered", str(run), str(identifier), transfer_digest(digest[7:]), str(target.release_id), *context)
        stage_context = (context[0], "", context[1]) if context else ()
        return ("just", "release-stage", *stage_context)
    reviewed = (final / "reviewed.sha256").is_file()
    _, digest, transfer = retained_transfer(final, tag, commit, reviewed=reviewed)
    target = transfer.target
    if (target.repository, target.tag, target.commit, target.release_id) != (REPOSITORY, tag, commit, release.identifier):
        message = "staged transfer differs from the observed GitHub draft"
        raise ValueError(message)
    transfer.check_inventory(release)
    if reviewed:
        return ("just", "release-publish", tag, *context)
    attachment = benchmark_run(root, tag, commit, digest)
    if attachment is not None and attachment[2]:
        return ("just", "release-review", tag, *context)
    if attachment is None:
        return ("just", "release-benchmarks", tag, *context)
    run, completed, _success = attachment
    return ("gh", "run", "view" if completed else "watch", str(run), "--repo", REPOSITORY)


def published_release_step(root: Path, final: Path, release: GitHubRelease, commit: str, context: tuple[str, ...]) -> tuple[str, ...]:
    """Find the next Cargo action without retrying a potentially completed write."""
    tag = release.tag
    _, _, reviewed = retained_transfer(final, tag, commit, reviewed=True)
    target = reviewed.target
    if not release.immutable or (target.repository, target.tag, target.commit, target.release_id) != (REPOSITORY, tag, commit, release.identifier):
        message = "published release differs from the reviewed staging receipt"
        raise ValueError(message)
    reviewed.check_inventory(release)
    if lookup_version("crates-io", "markov-chain-monte-carlo", tag[1:]).present:
        print(f"crates.io lists {tag[1:]}.")
        return ("just", "release-verify", tag, str(final / "target.json"))
    publication = workflow_run(root, "publish-crates.yml", tag, commit)
    if publication is None:
        return ("just", "release-upload", tag, *context)
    print("Inspect the existing run for deployment approval or recovery before dispatching again.")
    return ("gh", "run", "view", str(publication[0]), "--repo", REPOSITORY)


def hosted_release_step(root: Path, final: Path, tag: str, commit: str, context: tuple[str, ...]) -> tuple[str, ...]:
    """Check the original tag-push workflow before inspecting its release."""
    preparation = workflow_run(root, "prepare-release.yml", tag, commit)
    if preparation is None:
        return ("gh", "run", "list", "--repo", REPOSITORY, "--workflow", "prepare-release.yml", "--event", "push", "--branch", tag, "--commit", commit)
    run, completed, success = preparation
    recovered = completed and (final / "recovery/target.json").is_file() and (final / "recovery/selection.json").is_file()
    if not success and not recovered:
        return ("gh", "run", "view" if completed else "watch", str(run), "--repo", REPOSITORY)
    release = lookup_release(root, REPOSITORY, tag)
    print(f"GitHub release {release.identifier}: {'draft' if release.draft else 'published'}")
    if release.prerelease or release.title != tag:
        message = "GitHub release differs from the prepared stable release"
        raise ValueError(message)
    step = draft_release_step if release.draft else published_release_step
    return step(root, final, release, commit, context)


def tagged_release_step(root: Path, final: Path, tag: str, commit: str, context: tuple[str, ...]) -> tuple[str, ...]:
    """Check the exact annotated tag locally and on the canonical remote."""
    require_release_checkout(root, commit)
    ref = f"refs/tags/{tag}"
    remote = run_git_bytes(
        ["--no-pager", "ls-remote", "--exit-code", "--tags", f"https://github.com/{REPOSITORY}.git", ref, f"{ref}^{{}}"],
        cwd=root,
        check=False,
    )
    if remote.returncode != 2:
        remote.check_returncode()
        if f"{commit}\t{ref}^{{}}".encode("ascii") not in remote.stdout.splitlines():
            message = "remote annotated tag differs from the accepted commit"
            raise ValueError(message)
        return hosted_release_step(root, final, tag, commit, context)

    local = run_git_bytes(["--no-pager", "show-ref", "--verify", "--quiet", ref], cwd=root, check=False)
    if local.returncode == 1:
        return ("just", "tag", tag, *context, "--commit", commit)
    local.check_returncode()
    run_git_bytes(["--no-pager", "--no-replace-objects", "rev-parse", "--verify", f"{ref}^{{tag}}"], cwd=root)
    if resolve_revision(root, tag) != commit:
        message = "local annotated tag differs from the accepted commit"
        raise ValueError(message)
    print(f"Local annotated tag: {tag} at {commit}")
    return ("git", "push", "origin", ref)


def report_release_step(root: Path, owner: Path, context: tuple[str, ...]) -> tuple[str, ...]:
    """Detect a captured report whose promotion was interrupted."""
    receipt = parse_release_json((owner / "publication.json").read_bytes())
    if (
        not isinstance(receipt, dict)
        or not isinstance(current := receipt.get("current"), str)
        or not isinstance(outputs := receipt.get("outputs"), dict)
        or current not in outputs
    ):
        message = "original publication receipt lacks the current report"
        raise TypeError(message)
    incomplete = []
    for name, entry in outputs.items():
        if not isinstance(entry, dict):
            message = "original publication receipt lacks an output digest"
            raise TypeError(message)
        output = (root / name).resolve()
        if not output.is_relative_to(root):
            message = "retained report output paths must be inside the checkout"
            raise ValueError(message)
        expected = transfer_digest(entry.get("sha256"))
        if not output.is_file() or hashlib.sha256(output.read_bytes()).hexdigest() != expected:
            incomplete.append(name)
    if not incomplete:
        print("Before merge, run just release-preflight with the clean preparation commit SHA. After merge, wait for the exact main-push and SARIF checks.")
        return ("just", "release-evidence", *context)

    print(f"Report publication is incomplete: {', '.join(incomplete)}")
    print("If publication was interrupted during writes, restore a consistent report history before retrying. See docs/dev/release-recovery.md.")
    settings = load_performance_release(root, SETTINGS)
    missing = False
    for scratch, original in ((root / settings.payload, owner / "run.json"), (root / settings.manifest, owner / "evidence.json")):
        if not scratch.exists():
            missing = True
        elif scratch.read_bytes() != original.read_bytes():
            message = f"scratch evidence differs from the original acquisition; reconcile {scratch} with {original} before report promotion"
            raise ValueError(message)
    if missing:
        return ("just", "performance-capture", str(owner))
    return ("just", "performance-doc", "--payload", settings.payload, "--manifest", settings.manifest)


def missing_acquisition(owner: Path, pending: Path) -> str:
    """Describe recovery after ruling out the checkpoint and retained raw evidence."""
    if not owner.exists() and pending.is_dir():
        entries = {path.name for path in pending.iterdir()}
        if not entries:
            command = shlex.join(("rmdir", str(pending)))
            return f"empty acquisition reservation. Confirm no acquisition writer is active, then run {command} and retry the original fresh acquisition"
        if entries == {"preparation.json"}:
            return (
                f"saved acquisition reservation {pending} has no checkpoint. Restore the original checkpoint if timing began. "
                "If no writer is active and no measurements were retained, move the reservation intact to an unused backup path and retry the fresh acquisition"
            )
    return "original evidence or matching checkpoint is unavailable; restore the owner record before continuing"


def release_status(root: Path, explicit: str, selection: str, checkpoint: str) -> None:
    """Recover release phase from the existing checkpoint, owner, refs and transfers."""
    tag, commit = release_tag(root), resolve_revision(root, "HEAD")
    print(f"Release {tag} at {commit}")
    registration = selection_directory(root) / "owner.json"
    registered = registration.exists()
    owner = selected_owner(root, explicit) if explicit or registered else owner_directory(root, checkpoint)
    final = final_directory(owner, commit, selection)
    print(f"Checkpoint: {root / checkpoint}")
    print(f"Independent owner: {owner}")
    print(f"Review selection: {final}")
    context = (explicit, selection) if explicit or selection != "reviewed" else ()
    next_command: tuple[str, ...]
    handoff_files = ("acquisition.sha256", "evidence.json", "policy.json", "preparation.json", "publication.json", "publication.sha256", "run.json")
    captured = all((owner / name).is_file() for name in handoff_files) if explicit else registered
    if not captured:
        settings = load_performance_release(root, SETTINGS)
        pending = owner.with_name(owner.name + ".pending")
        if recovery := retained_capture_command(root, owner, settings.payload, settings.manifest):
            next_command = recovery
        elif (root / checkpoint).exists():
            if not (root / checkpoint / "header.json").is_file() or not preparation_record(owner).is_file():
                message = (
                    "restore the original preparation and matching checkpoint header before resuming. "
                    "If timing never began, confirm no writer is active and preserve both the partial checkpoint and the reservation before a fresh retry"
                )
                raise ValueError(message)
            next_command = ("just", "performance-resume", checkpoint)
            if explicit:
                next_command += ("--owner-directory", str(owner))
        elif explicit or owner.exists() or pending.exists():
            raise ValueError(missing_acquisition(owner, pending))
        else:
            print("Prepare dependency evidence with just release-dependency-builds before starting.")
            next_command = ("just", "performance-release", "human", "300", checkpoint)
    elif not (accepted := final / "acceptance.json").is_file():
        next_command = report_release_step(root, owner, context)
    else:
        print(f"Retained acceptance: {hashlib.sha256(accepted.read_bytes()).hexdigest()}")
        for record in ("staging.json", "transfer.json", "reviewed.sha256"):
            if (final / record).is_file():
                print(f"Retained {record}: {final / record}")
        next_command = tagged_release_step(root, final, tag, commit, context)
    print(f"Next: {shlex.join(next_command)}")


def upload_dispatch(root: Path, owner: Path, selection: str, tag: str) -> None:
    """Dispatch registry publication using only the existing reviewed acceptance."""
    if tag != release_tag(root):
        message = "dispatch tag differs from the package release"
        raise ValueError(message)
    commit = resolve_revision(root, "HEAD")
    final = final_directory(owner, commit, selection)
    transfer_bytes, digest, transfer = retained_transfer(final, tag, commit, reviewed=True)
    accepted = final / "acceptance.json"
    if not accepted.is_file():
        raise FileNotFoundError(accepted)
    expected = transfer.check_file(final, accepted.name)
    if verify_existing(root, owner, selection, commit=commit).read_bytes() != expected:
        message = "reviewed acceptance changed before publication dispatch"
        raise ValueError(message)
    check_published_transfer(root, transfer)
    if (final / "transfer.json").read_bytes() != transfer_bytes or accepted.read_bytes() != expected:
        message = "publication assertions changed before dispatch"
        raise ValueError(message)
    # Snapshot the same original bytes sent by the prior explicit CLI procedure.
    with tempfile.TemporaryDirectory(prefix="markov-chain-monte-carlo-publication-dispatch-") as temporary:
        snapshot = Path(temporary) / "transfer.json"
        snapshot.write_bytes(transfer_bytes)
        run_command_live(
            "gh",
            [
                "workflow",
                "run",
                "publish-crates.yml",
                "--repo",
                REPOSITORY,
                "--ref",
                tag,
                "-f",
                f"tag={tag}",
                "-F",
                f"candidate=@{snapshot}",
                "-f",
                f"digest={digest}",
                "-f",
                f"acceptance={hashlib.sha256(expected).hexdigest()}",
            ],
            cwd=root,
        )


def require_dispatch(target: ReleaseTarget, *, published: bool) -> None:
    """Bind the independent receipt to the allowed operator, workflow and tag."""
    workflow = "publish-crates.yml" if published else "release-benchmarks.yml"
    expected = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_REF": f"refs/tags/{target.tag}",
        "GITHUB_SHA": target.commit,
        "GITHUB_WORKFLOW_REF": f"{REPOSITORY}/.github/workflows/{workflow}@refs/tags/{target.tag}",
        "GITHUB_ACTOR": "acgetchell",
        "GITHUB_TRIGGERING_ACTOR": "acgetchell",
        "RELEASE_TAG": target.tag,
    }
    if any(os.environ.get(key) != value for key, value in expected.items()):
        message = "candidate handoff requires the maintainer's exact workflow/tag dispatch"
        raise ValueError(message)


def check_published_transfer(root: Path, transfer: StagedRelease) -> None:
    """Require the immutable release and its complete reviewed asset inventory."""
    target = transfer.target
    release = check_reviewed_release(
        load_config(root=root), target.tag, event=ReviewedRelease(target.tag, target.commit, target.release_id), target=target, require_crate_asset=True
    )
    if not release.immutable:
        message = "published candidate release must be immutable"
        raise ValueError(message)
    transfer.check_inventory(release)


@dataclass(frozen=True, slots=True)
class ReviewedAcceptance:
    """Independent owner digest, optionally paired with the frozen approval bytes."""

    sha256: str
    reproduced_archive: Path
    tools: Path
    expected: bytes | None = None

    def __post_init__(self) -> None:
        """Reject missing review identity or a different approval receipt."""
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            message = "publication requires the independently reviewed full acceptance SHA-256"
            raise ValueError(message)
        if self.expected is not None and (not isinstance(self.expected, bytes) or hashlib.sha256(self.expected).hexdigest() != self.sha256):
            message = "approval receipt differs from independently reviewed acceptance"
            raise ValueError(message)


def receive(root: Path, destination: Path, payload: bytes, digest: str, *, source: Path | ReviewedAcceptance) -> Path:
    """Verify the original scientific acquisition and the separately reviewed native evidence."""
    transfer = parse_transfer(payload, digest)
    require_dispatch(transfer.target, published=isinstance(source, ReviewedAcceptance))
    destination = owner_directory(root, "", destination)
    name = archive_name(transfer.target.tag)

    with tempfile.TemporaryDirectory(prefix="markov-chain-monte-carlo-transfer-") as temporary:
        directory = Path(temporary).resolve()
        reproduced_archive = None
        reproduced_tools = None
        if isinstance(source, ReviewedAcceptance):
            if source.sha256 != transfer.assets["acceptance.json"][2]:
                message = "reviewed acceptance digest differs from the immutable staging receipt"
                raise ValueError(message)
            crate = crate_name(transfer.target.tag)
            if source.reproduced_archive.name != crate:
                message = "reproduced Cargo archive must use the reviewed crate filename"
                raise ValueError(message)
            transfer.check_file(source.reproduced_archive.parent, crate)
            reproduced_archive = source.reproduced_archive
            reproduced_tools = parse_release_json(source.tools.read_bytes())
            check_published_transfer(root, transfer)
            for asset, (_, _, sha256) in transfer.assets.items():
                if asset != crate:
                    download_release_asset(root, REPOSITORY, transfer.target.tag, asset, directory / asset, expected_sha256=sha256)
            check_published_transfer(root, transfer)
        else:
            check_release_source(load_config(root=root), transfer.target.tag, commit=transfer.target.commit)
            for asset in transfer.assets:
                (directory / asset).write_bytes(transfer.check_file(source, asset))
        policy = parse_candidate_policy((directory / "policy.json").read_bytes())
        accepted = (directory / "acceptance.json").read_bytes()
        archive_path = directory / name
        evidence = verify_candidate_archive(archive_path, policy, accepted, target=transfer.target)
        binding = parse_release_json(accepted)["binding"]
        if not isinstance(binding, dict) or not isinstance(binding.get("publication"), dict):
            message = "acceptance requires a bound publication receipt"
            raise TypeError(message)
        actual = verify_candidate_release(
            root,
            evidence,
            policy,
            load_evidence_policy(root / "tooling/release-evidence.toml"),
            partial(api, repository=REPOSITORY),
            acquisition_sha256=acquisition_assertion_digest(policy),
            publication_receipt=deterministic_json(binding["publication"]),
            publication_sha256=transfer_digest(binding.get("publication_sha256")),
            expected=accepted,
            reproduced_archive=reproduced_archive,
            reproduced_tools=reproduced_tools,
        )
        if isinstance(source, ReviewedAcceptance):
            if hashlib.sha256(actual).hexdigest() != source.sha256:
                message = "verified acceptance differs from the independently reviewed digest"
                raise ValueError(message)
            check_published_transfer(root, transfer)
        destination.mkdir(parents=True, exist_ok=True)
        freeze(destination, {"acceptance.json": actual})
    return destination / "acceptance.json"


def dispatch_source(options: argparse.Namespace) -> Path | ReviewedAcceptance:
    """Parse mutually exclusive draft transport and published approval inputs."""
    if options.published:
        if options.reproduced_archive is None or options.tools is None:
            message = "published verification requires a reproduced Cargo archive and tool identities"
            raise ValueError(message)
        return ReviewedAcceptance(
            os.environ.get("CANDIDATE_ACCEPTANCE", ""),
            options.reproduced_archive,
            options.tools,
            expected=options.expected.read_bytes() if options.expected is not None else None,
        )
    if any(path is not None for path in (options.expected, options.reproduced_archive, options.tools)):
        message = "draft verification requires inert files and no publication approval override"
        raise ValueError(message)
    return Path(options.incoming)


def argument_parser() -> argparse.ArgumentParser:
    """Declare explicit recovery inputs alongside automatic retained context."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    measurement = commands.add_parser("acquire")
    measurement.add_argument("--checkpoint", required=True)
    measurement.add_argument("--resume", action="store_true")
    measurement.add_argument("--owner-directory", type=Path)
    measurement.add_argument("--progress", choices=("human", "json", "none"), default="human")
    measurement.add_argument("--progress-cadence", type=float, default=300)
    preparation = commands.add_parser("preflight")
    preparation.add_argument("commit", help="full commit SHA of the clean preparation checkout")
    preparation.add_argument("owner_directory", nargs="?", default="")
    for name in ("capture", "verify", "reviewed", "archive", "stage", "review", "record", "publish", "upload", "status"):
        command = commands.add_parser(name)
        if name in {"review", "publish", "upload"}:
            command.add_argument("tag")
        if name == "reviewed":
            command.add_argument("--tag", help="require the requested publication tag to match the checkout")
            command.add_argument("--commit", help="require the existing review for this full commit SHA")
        command.add_argument("owner_directory", nargs="?", default="")
        if name == "capture":
            command.add_argument("--retained-scratch", action="store_true", help="explicitly retry retention of the original locally controlled acquisition")
        else:
            command.add_argument("--selection", default="reviewed", help="immutable review record; choose a new name to review a different native CI attempt")
            if name == "stage":
                source = command.add_mutually_exclusive_group()
                source.add_argument("--run-id", default="", help="retrieve the authenticated receipt from this original preparation run")
                source.add_argument("--recovery", nargs=4, metavar=("RUN", "ARTIFACT", "SHA256", "RELEASE"), help="stage from a reviewed recovery dispatch")
            if name == "status":
                command.add_argument("--checkpoint", required=True, help="original checkout-relative benchmark checkpoint")
    receiver = commands.add_parser("receive", description="Verify the dispatched staging receipt and retain the resulting acceptance.")
    receiver.add_argument("destination", type=Path, help="acceptance directory outside the checkout")
    transport = receiver.add_mutually_exclusive_group(required=True)
    transport.add_argument("--published", action="store_true", help="verify the immutable release using --reproduced-archive and --tools")
    transport.add_argument("--incoming", type=Path, help="directory containing the four assets retrieved from the draft")
    receiver.add_argument("--expected", type=Path, help="frozen acceptance file to recheck after registry approval")
    receiver.add_argument("--reproduced-archive", type=Path, help="locally reproduced .crate file for published verification")
    receiver.add_argument("--tools", type=Path, help="JSON identities of the Cargo and rustc used for reproduction")
    return parser


def run_owner_operation(root: Path, options: argparse.Namespace) -> None:
    """Route operations after resolving their independent acquisition owner."""
    if options.operation in {"reviewed", "review", "publish"} and options.tag is not None and options.tag != release_tag(root):
        message = "requested publication tag differs from the package release"
        raise ValueError(message)
    owner = selected_owner(root, options.owner_directory)
    if options.operation == "capture":
        assertions = capture(root, owner, retained_scratch=options.retained_scratch)
        remember_owner(root, owner)
        print(json.dumps(assertions))
    elif options.operation == "preflight":
        preflight(root, owner, options.commit)
    elif options.operation == "verify":
        accepted = verify(root, owner, options.selection)
        print(json.dumps({"acceptance": str(accepted), "sha256": hashlib.sha256(accepted.read_bytes()).hexdigest()}))
    elif options.operation == "reviewed":
        print(verify_existing(root, owner, options.selection, commit=options.commit))
    elif options.operation == "archive":
        print(archive(owner, resolve_revision(root, "HEAD"), options.selection))
    elif options.operation == "stage":
        print(stage(root, owner, options.selection, options.run_id, recovery=options.recovery))
    elif options.operation == "review":
        print(review(root, owner, options.selection))
    elif options.operation == "record":
        print(record_path(root, owner, options.selection))
    elif options.operation == "publish":
        publish(root, owner, options.selection, options.tag)
    elif options.operation == "upload":
        upload_dispatch(root, owner, options.selection, options.tag)
    else:
        message = f"unknown candidate owner operation: {options.operation}"
        raise ValueError(message)


def run_operation(root: Path, options: argparse.Namespace) -> None:
    """Dispatch one parsed candidate operation from the release checkout."""
    if options.operation == "acquire":
        owner = owner_directory(root, options.checkpoint, options.owner_directory)
        print(f"Independent acquisition record: {owner}", file=sys.stderr, flush=True)
        result = acquire(
            root,
            owner,
            options.checkpoint,
            resume=options.resume,
            progress=ProgressReporter(mode=options.progress, cadence=options.progress_cadence),
        )
        print(json.dumps(result))
    elif options.operation == "receive":
        payload = os.environ.get("CANDIDATE_TRANSFER")
        if not payload:
            message = "receive requires CANDIDATE_TRANSFER from the workflow dispatch"
            raise ValueError(message)
        print(receive(root, options.destination, payload.encode("utf-8"), os.environ.get("CANDIDATE_DIGEST", ""), source=dispatch_source(options)))
    elif options.operation == "status":
        release_status(root, options.owner_directory, options.selection, options.checkpoint)
    else:
        run_owner_operation(root, options)


def main() -> None:
    """Report expected operational errors through the command-line interface."""
    parser = argument_parser()
    options = parser.parse_args()
    try:
        run_operation(Path.cwd().resolve(), options)
    except (ExecutableNotFoundError, OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as error:
        parser.error(f"{redact_release_diagnostic(format_exception_diagnostics(error))}. See docs/dev/release-recovery.md.")


if __name__ == "__main__":
    main()
