"""Real MCMC candidate capture, publication, final binding and archive reuse.

The fixture supplies synthetic Criterion bytes and inert provider responses;
it never times Rust or represents the data as scientific measurements.
"""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import textwrap
import tomllib
from contextlib import redirect_stderr
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import tomli_w
from research_repo_tools import (
    common_measurement,
    criterion_inventory,
    dependency_provenance,
    measurement,
    performance_release,
    release_validation,
    staged_benchmark,
)
from research_repo_tools.benchmark_series import SeriesBaseline, SeriesPair
from research_repo_tools.candidate_reuse import parse_candidate_policy, plan_candidate_archive, verify_candidate_archive
from research_repo_tools.cli import main as shared_main
from research_repo_tools.common_measurement import DiscoveryPolicy
from research_repo_tools.evidence import deterministic_json, parse_evidence, serialize_evidence
from research_repo_tools.host_metadata import HostMetadata
from research_repo_tools.measurement import load_measurement, resolve_revision
from research_repo_tools.process import run_command, run_git_bytes
from research_repo_tools.publication import publish_publication
from research_repo_tools.registry import AbsentVersion, RegistryVersion
from research_repo_tools.release_assets import ReleaseTarget
from research_repo_tools.release_backup import acquisition_directory, evidence_directory
from research_repo_tools.releases import PublishedRelease
from research_repo_tools.scheduled_runs import parse_scheduled_run
from research_repo_tools.suite_measurement import SuiteMeasurementPlan
from research_repo_tools.suite_runs import parse_suite_run

from tests.tooling.support_evidence import CARGO_TOOLS, EvidenceProvider, install_transfer

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "acgetchell/markov-chain-monte-carlo"
SETTINGS = "tooling/performance-release.toml"


def git(root: Path, *args: str) -> None:
    """Mutate only the disposable fixture repository, never the user's checkout."""
    run_git_bytes(["--no-pager", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *args], cwd=root)


def commit(root: Path) -> str:
    """Stage the disposable checkout and return the new HEAD, allowing an empty commit."""
    git(root, "add", ".")
    git(root, "commit", "--quiet", "--allow-empty", "-m", "fixture")
    return resolve_revision(root, "HEAD")


def configure_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the fixture's home and exclude the user's global and system Git settings."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "absent-gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("RRT_RELEASE_ACQUISITION", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path / "fixture-home"))


def fixture_checkout(tmp_path: Path) -> Path:
    """Create baseline and prospective source in a disposable Git repository."""
    root = tmp_path / "consumer checkout"
    root.mkdir()
    for name in (
        "tooling/performance-release.toml",
        "tooling/measurement-release-signal.toml",
        "tooling/performance-report.toml",
        "tooling/performance-publication.toml",
        "tooling/performance-release-interpretation.md",
        "tooling/release-evidence.toml",
        "tooling/release-workflow.toml",
        "benches/stepping.rs",
        "rust-toolchain.toml",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    (root / "src").mkdir()
    (root / "src/lib.rs").write_bytes(b"pub fn fixture() -> u8 { 1 }\n")
    (root / "Cargo.lock").write_bytes(b'version = 4\n[[package]]\nname = "criterion"\nversion = "0.8.2"\n')
    publishing = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["research-repo-tools"]["publishing"]
    project = {"name": "fixture", "version": "0.0.0", "requires-python": ">=3.15"}
    (root / "pyproject.toml").write_bytes(tomli_w.dumps({"project": project, "tool": {"research-repo-tools": {"publishing": publishing}}}).encode())
    (root / ".gitignore").write_bytes(b"/target/\n")
    (root / "README.md").write_bytes(b"# Fixture\n\n<!-- PERFORMANCE:BEGIN -->\nPending\n<!-- PERFORMANCE:END -->\n")
    package = root / "Cargo.toml"
    package.write_bytes(b'[package]\nname = "markov-chain-monte-carlo"\nversion = "0.5.2"\n')
    git(root, "init", "--quiet")
    commit(root)
    git(root, "-c", "tag.gpgsign=false", "tag", "v0.5.2")
    package.write_bytes(package.read_bytes().replace(b'"0.5.2"', b'"0.5.42"'))
    commit(root)
    return root


def install_synthetic_criterion(root: Path, monkeypatch: pytest.MonkeyPatch, *, interrupt: bool = False) -> list[tuple[str, ...]]:
    """Supply deterministic raw Criterion files for the actual 22 MCMC workloads."""
    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", lambda *_args, **_kwargs: ())
    plan = load_measurement(root, "tooling/measurement-release-signal.toml")
    assert isinstance(plan, SuiteMeasurementPlan)
    policy = plan.suites[0].measurement.current.policy
    assert isinstance(policy, DiscoveryPolicy)
    cases = policy.discovery.required
    assert len(cases) == 22
    calls: list[tuple[str, ...]] = []
    timed = 0
    interrupted = False

    def process(executable: str | Path, args: Sequence[str], *, cwd: Path, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal timed, interrupted
        command = (str(executable), *args)
        assert command[:6] == ("cargo", "bench", "--locked", "--bench", "stepping", "--")
        calls.append(command)
        if "--list" in args:
            return subprocess.CompletedProcess(command, 0, "".join(f"{name}: benchmark\n" for name in cases), "")
        if "--test" not in args:
            assert "--save-baseline=retained" in args
            if interrupt and timed == 2 and not interrupted:
                interrupted = True
                message = "fixture interruption before the second trial"
                raise RuntimeError(message)
            for index, name in enumerate(cases):
                raw = {
                    "benchmark.json": {"full_id": name},
                    "sample.json": {"iters": [1] * 100, "times": [5] * 100},
                    "estimates.json": {
                        statistic: {"point_estimate": 5, "confidence_interval": {"confidence_level": 0.95, "lower_bound": 4, "upper_bound": 6}}
                        for statistic in ("mean", "median")
                    },
                    "tukey.json": [1, 2, 3, 4],
                }
                for sample in ("new", "retained"):
                    directory = cwd / "target/criterion" / str(index) / sample
                    directory.mkdir(parents=True)
                    for filename, data in raw.items():
                        (directory / filename).write_bytes((json.dumps(data) + "\r\n").encode())
            timed += 1
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(common_measurement, "run_command_live", process)
    monkeypatch.setattr(criterion_inventory, "run_command", process)
    host = HostMetadata(
        "fixture-os",
        "fixture-arch",
        "fixture-cpu",
        4,
        8,
        1024,
        tuple((name, f"fixture {name}") for name, _command in plan.suites[0].measurement.measurement.probes),
    )
    monkeypatch.setattr(measurement, "capture_host", lambda *_args, **_kwargs: host)
    return calls


def acquire_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Return a disposable checkout and its independent owner after a resumed acquisition.

    Synthetic Criterion samples drive the real capture path. Interrupt the second
    trial, resume it, and commit the resulting publication in the checkout.
    """
    configure_git(tmp_path, monkeypatch)
    root = fixture_checkout(tmp_path)
    calls = install_synthetic_criterion(root, monkeypatch, interrupt=True)
    monkeypatch.setattr(performance_release, "published_releases", lambda *_args, **_kwargs: (PublishedRelease("v0.5.2", datetime(2026, 10, 1, tzinfo=UTC)),))
    settings = performance_release.load_performance_release(root, SETTINGS)
    checkpoint = "target/checkpoint"
    performance_release.prepare_performance(root, settings, release_intent=True, checkpoint=checkpoint)
    owner = acquisition_directory(root, REPOSITORY, "v0.5.42")
    with pytest.raises(RuntimeError, match="fixture interruption"):
        performance_release.measure_release(root, settings, release_intent=True, checkpoint=checkpoint)
    assert sum("--save-baseline=retained" in command for command in calls) == 3
    assert not owner.exists()
    with pytest.raises(ValueError, match="existing acquisition"):
        performance_release.prepare_performance(root, settings, release_intent=True, checkpoint=checkpoint)
    performance_release.measure_release(root, settings, release_intent=True, checkpoint=checkpoint, resume=True)
    assert sum("--save-baseline=retained" in command for command in calls) == 5
    evidence = parse_evidence((owner / "run.json").read_bytes(), (owner / "evidence.json").read_bytes())
    assert len(parse_scheduled_run(evidence).trials) == 2
    forbid_acquisition(monkeypatch)
    with pytest.raises(ValueError, match="already exists"):
        performance_release.measure_release(root, settings, release_intent=True, checkpoint=checkpoint, resume=True)
    publish_publication(performance_release.load_readme_plan(root, settings))
    commit(root)
    return root, owner


def forbid_acquisition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on discovery, timing or build subprocesses during verification and recovery."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Step 2/retry invoked acquisition, discovery, gate, or a Cargo build")

    monkeypatch.setattr(common_measurement, "run_command_live", forbidden)
    monkeypatch.setattr(criterion_inventory, "run_command", forbidden)
    monkeypatch.setattr(measurement, "measure_pair", forbidden)


def configure_series(root: Path, *, initial: bool) -> None:
    """Apply the operator's series declaration only inside the disposable checkout."""
    directory = root / "tooling"
    name = "benchmark-series/stepping.toml"
    source = "tooling/measurement-release-signal.toml"
    plan = tomllib.loads((root / source).read_text(encoding="utf-8"))
    cases = plan["suites"][0]["measurement"]["phases"]["current"]["discovery"]["required"]
    plan["benchmark-series"] = {"id": "stepping", "first-release": "v0.5.42", "workloads": {"stepping": cases}}
    publication = tomllib.loads((ROOT / "tooling/performance-publication.toml").read_text(encoding="utf-8"))
    publication["measurement"] = name
    if initial:
        plan["schema"] = 5
        del plan["schedule"]
        for key in ("trial", "comparisons", "svg", "prose-file"):
            del publication[key]
        publication["series"] = [series for series in publication["series"] if series["name"] == "stepping/current"]
        publication["provenance"] = {"current": {}}
        publication["references"] = [ref for ref in publication["references"] if ref["source"] != "previous-tag"]
        publication["references"][1]["count"] = 1
        publication["table"] = {"intervals": "below", "timing-legend": True}
    (root / name).parent.mkdir(exist_ok=True)
    (root / name).write_bytes(tomli_w.dumps(plan).encode())
    (directory / "performance-publication.toml").write_bytes(tomli_w.dumps(publication).encode())
    for filename in ("performance-release.toml", "performance-report.toml"):
        config = tomllib.loads((ROOT / "tooling" / filename).read_text(encoding="utf-8"))
        config["measurement"] = name
        if filename == "performance-release.toml":
            config["order"] = "version"
            if not initial:
                for key in ("preparation", "payload", "manifest"):
                    config[key] = config[key].replace("bench-reports/", "bench-reports/successor/")
        (directory / filename).write_bytes(tomli_w.dumps(config).encode())


def accept_original(root: Path, owner: Path, final: str) -> Path:
    """Recheck signed native evidence and the original acquisition for the committed candidate."""
    args = ["--root", str(root), "release"]
    assert shared_main([*args, "workflow", "preflight"]) == 0
    assert shared_main([*args, "evidence", "accept"]) == 0
    state = evidence_directory(root, REPOSITORY, "v0.5.42", final).parent
    acceptance = (state / "acceptance.json").read_bytes()
    assert shared_main([*args, "evidence", "accept"]) == 0
    assert (state / "acceptance.json").read_bytes() == acceptance
    policy = parse_candidate_policy((state / "policy.json").read_bytes())
    assert policy.commit == final
    assert policy.candidate.revision != final
    for name in ("run.json", "evidence.json"):
        shutil.copyfile(owner / name, state / name)
    archive = plan_candidate_archive(state, "run.json", "evidence.json", "policy.json", "acceptance.json", "benchmark.tar.gz")
    publish_publication(archive)
    assert serialize_evidence(verify_candidate_archive(state / "benchmark.tar.gz", policy, acceptance)) == (
        (owner / "run.json").read_bytes(),
        (owner / "evidence.json").read_bytes(),
    )
    return state


def test_approved_series_initialization_then_counterbalanced_successor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    operator_owner = tmp_path / "operator handoff"
    monkeypatch.setenv("RRT_RELEASE_ACQUISITION", str(operator_owner))
    configure_git(tmp_path, monkeypatch)
    root = fixture_checkout(tmp_path)
    calls = install_synthetic_criterion(root, monkeypatch)
    published = {"v0.5.2": resolve_revision(root, "v0.5.2")}

    def history(endpoint: str, *, repository: str) -> object:
        assert repository == REPOSITORY
        if endpoint == "releases?per_page=100&page=1":
            return [
                {"id": i, "tag_name": tag, "draft": False, "prerelease": False, "published_at": "2026-10-01T00:00:00Z"} for i, tag in enumerate(published, 41)
            ]
        if endpoint == "releases/tags/v0.5.42":
            return {
                "id": 42,
                "tag_name": "v0.5.42",
                "url": f"https://api.github.com/repos/{repository}/releases/42",
                "draft": False,
                "prerelease": False,
                "immutable": True,
            }
        tag = endpoint.removeprefix("git/ref/tags/")
        return {"ref": f"refs/tags/{tag}", "object": {"type": "commit", "sha": published[tag]}}

    monkeypatch.setattr(release_validation, "api", history)
    configure_series(root, initial=True)
    settings = performance_release.load_performance_release(root, SETTINGS)
    assert isinstance(performance_release.prepare_performance(root, settings).pair, SeriesBaseline)
    owner = acquisition_directory(root, REPOSITORY, "v0.5.42")
    performance_release.measure_release(root, settings, release_intent=True, checkpoint="target/initial-checkpoint")
    original = (owner / "run.json").read_bytes(), (owner / "evidence.json").read_bytes()
    run = parse_suite_run(parse_evidence(*original))
    assert run.series_baseline
    assert run.current_only
    assert sum("--save-baseline=retained" in command for command in calls) == 1
    with monkeypatch.context() as review:
        forbid_acquisition(review)
        publish_publication(performance_release.load_readme_plan(root, settings))
        readme = (root / "README.md").read_bytes()
        assert b"| By-value step | 5<br>[4, 6] |" in readme
        assert b"Confidence level: 95%" in readme
        assert b"Baseline / current" not in readme
        final = commit(root)
        provider = EvidenceProvider(final)
        for endpoint in ("releases?per_page=100&page=1", "git/ref/tags/v0.5.2"):
            provider.responses[endpoint] = history(endpoint, repository=REPOSITORY)
        provider.install(review)
        state = accept_original(root, owner, final)
        check_benchmark(root, state, final, provider, review)

        git(root, "-c", "tag.gpgsign=false", "tag", "v0.5.42")
        published["v0.5.42"] = final
        for endpoint in ("releases?per_page=100&page=1", "git/ref/tags/v0.5.42", "releases/tags/v0.5.42"):
            provider.responses[endpoint] = history(endpoint, repository=REPOSITORY)
        check_published_approval(root, owner, state, provider, review)

    check_paired_successor(root, final)
    assert sum("--save-baseline=retained" in command for command in calls) == 5
    assert ((owner / "run.json").read_bytes(), (owner / "evidence.json").read_bytes()) == original
    assert not operator_owner.exists()


def check_paired_successor(root: Path, final: str) -> None:
    """Select the inaugurated series as baseline and retain both alternating trials."""
    package = root / "Cargo.toml"
    package.write_bytes(package.read_bytes().replace(b"0.5.42", b"0.5.43"))
    configure_series(root, initial=False)
    successor = performance_release.load_performance_release(root, SETTINGS)
    pair = performance_release.prepare_performance(root, successor).pair
    assert isinstance(pair, SeriesPair)
    assert pair.history.predecessor == ("v0.5.42", final)
    next_owner = acquisition_directory(root, REPOSITORY, "v0.5.43")
    performance_release.measure_release(root, successor, release_intent=True, checkpoint="target/successor-checkpoint")
    paired = parse_scheduled_run(parse_evidence((next_owner / "run.json").read_bytes(), (next_owner / "evidence.json").read_bytes()))
    assert len(paired.trials) == 2
    publish_publication(performance_release.load_readme_plan(root, successor))
    assert b"Baseline / current" in (root / "README.md").read_bytes()
    assert (root / "docs/assets/release-performance.svg").is_file()


@pytest.fixture(scope="module")
def retained_acquisition(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """One real capture supplies read-only templates for independent verification cases."""
    with pytest.MonkeyPatch.context() as patch:
        return acquire_fixture(tmp_path_factory.mktemp("candidate template"), patch)


@pytest.fixture
def evidence_provider(retained_acquisition: tuple[Path, Path]) -> EvidenceProvider:
    root, _ = retained_acquisition
    return EvidenceProvider(resolve_revision(root, "HEAD"))


@pytest.fixture
def acquired(
    retained_acquisition: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence_provider: EvidenceProvider
) -> tuple[Path, Path]:
    """Copy the checkout and owner for one test, omitting target and substituting provider responses.

    Discovery and timing are disabled so recovery must use retained evidence.
    """
    source, record = retained_acquisition
    configure_git(tmp_path, monkeypatch)
    root = shutil.copytree(source, tmp_path / source.name, ignore=shutil.ignore_patterns("target"))
    owner = shutil.copytree(record, acquisition_directory(root, REPOSITORY, "v0.5.42"))
    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", lambda *_args, **_kwargs: ())
    forbid_acquisition(monkeypatch)
    evidence_provider.install(monkeypatch)
    return root, owner


def check_benchmark(root: Path, state: Path, final: str, provider: EvidenceProvider, patch: pytest.MonkeyPatch) -> None:
    """Verify the staged bytes and confirm the original asset identities before review."""
    tag = "v0.5.42"
    target = ReleaseTarget(REPOSITORY, tag, 42, final, tag)
    crate = f"markov-chain-monte-carlo-{tag[1:]}.crate"
    files = {name: (state / name).read_bytes() for name in ("policy.json", "acceptance.json")}
    files[f"markov-chain-monte-carlo-{tag}-criterion-baseline.tar.gz"] = (state / "benchmark.tar.gz").read_bytes()
    patch.setattr(staged_benchmark, "api", provider.api)
    for altered in (False, True):
        work = state / ("substituted" if altered else "original")
        work.mkdir()
        inputs = files | {crate: provider.crate + (b"changed" if altered else b"")}
        receipt, observed = install_transfer(work, patch, target, inputs)
        transfer = deterministic_json(receipt)
        event = {"inputs": {"tag": tag, "transfer": transfer.decode(), "digest": hashlib.sha256(transfer).hexdigest()}}
        (work / "event.json").write_bytes(deterministic_json(event))
        directory = ["--directory", str(work / "incoming")]
        command = ["--root", str(root), "release", "workflow"]
        assert shared_main([*command, "receive-benchmark", "--repository", REPOSITORY, *directory]) == 0
        with redirect_stderr(io.StringIO()) as errors:
            status = shared_main([*command, "check-benchmark", *directory])
        if altered:
            assert status == 1
            assert "staged Cargo archive differs from the independently signed native artifact" in errors.getvalue()
        else:
            assert status == 0, errors.getvalue()
            confirm = [*command, "confirm-benchmark", "--repository", REPOSITORY]
            assert shared_main(confirm) == 0
            # Re-uploading the same bytes replaces the live asset without changing its digest.
            observed[crate]["id"] = len(observed) + 1
            with redirect_stderr(io.StringIO()) as errors:
                assert shared_main(confirm) == 1
                assert "release assets differ from the reviewed inventory" in errors.getvalue()


def check_published_approval(root: Path, owner: Path, state: Path, provider: EvidenceProvider, patch: pytest.MonkeyPatch) -> None:
    """Replay the crates.io approval job with the exact assets previously verified on the draft."""
    tag = "v0.5.42"
    final = resolve_revision(root, tag)
    target = ReleaseTarget(REPOSITORY, tag, 42, final, tag)
    work = state / "approval"
    package = work / "package"
    package.mkdir(parents=True)
    original = state / "original"
    staged = json.loads((original / "event.json").read_bytes())["inputs"]
    inventory = json.loads(staged["transfer"])["assets"]
    assets = {name: (original / "incoming" / name).read_bytes() for name in sorted(inventory, key=lambda name: inventory[name]["id"])}
    crate = f"markov-chain-monte-carlo-{tag[1:]}.crate"
    (package / crate).write_bytes(provider.crate)
    install_transfer(work, patch, target, assets, published=True)
    receipt = {"acceptance_sha256": hashlib.sha256(assets["acceptance.json"]).hexdigest(), "crate_sha256": hashlib.sha256(assets[crate]).hexdigest()}
    proof = {
        "run": 102,
        "attempt": 1,
        "artifact": 302,
        "digest": "sha256:" + "b" * 64,
        "transfer": staged["digest"],
        "acceptance": receipt["acceptance_sha256"],
        **{name: (owner / f"{name}.sha256").read_text(encoding="ascii").strip() for name in ("acquisition", "publication")},
    }
    (work / "event.json").write_bytes(deterministic_json({"inputs": {"tag": tag, "transfer": staged["transfer"], "proof": json.dumps(proof)}}))

    def download(_root: Path, repository: str, release: str, name: str, destination: Path, *, expected_sha256: str) -> None:
        assert (repository, release) == (REPOSITORY, tag)
        assert hashlib.sha256(assets[name]).hexdigest() == expected_sha256
        destination.write_bytes(assets[name])

    patch.setattr("research_repo_tools.published_event.api", provider.api)
    patch.setattr("research_repo_tools.published_event.download_release_asset", download)
    patch.setattr("research_repo_tools.published_event._receive_event", lambda *_args: (receipt, lambda: None))
    patch.setattr("research_repo_tools.registry_dispatch._tools", lambda _root: CARGO_TOOLS)
    patch.setattr(
        "research_repo_tools.registry_dispatch.lookup_version",
        lambda registry, name, version: RegistryVersion(package=name, version=version, status=AbsentVersion(registry)),
    )
    patch.setattr("research_repo_tools.release_publishing._remote_commit", lambda *_args: final)
    patch.setattr("research_repo_tools.changelog.notes", lambda *_args: ("Fixture release notes", tag))
    patch.setattr("research_repo_tools.release_publishing.check_release_source", lambda *_args, **_kwargs: final)
    approve = ["--root", str(root), "release", "workflow", "check-dispatch", "--target-dir", str(work)]
    with redirect_stderr(io.StringIO()) as errors:
        assert shared_main(approve) == 0, errors.getvalue()
        with patch.context() as moved:
            moved.setitem(
                provider.responses, f"git/ref/tags/{tag}", {"ref": f"refs/tags/{tag}", "object": {"type": "commit", "sha": resolve_revision(root, "v0.5.2")}}
            )
            assert shared_main(approve) == 1
            assert "tag, commit or workload contract differs" in errors.getvalue()
        assert shared_main(approve) == 0, errors.getvalue()
    assert (state / "acceptance.json").read_bytes() == assets["acceptance.json"]


def test_real_candidate_reuses_one_acquisition_for_report_readme_and_archive(
    acquired: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, evidence_provider: EvidenceProvider
) -> None:
    root, owner = acquired
    final = resolve_revision(root, "HEAD")
    state = accept_original(root, owner, final)
    check_benchmark(root, state, final, evidence_provider, monkeypatch)
    assert (root / "docs/performance/current.md").is_file()
    assert (root / "docs/assets/release-performance.csv").is_file()
    assert (root / "docs/assets/release-performance.svg").is_file()


def test_recover_promotion_from_the_original_raw_acquisition(acquired: tuple[Path, Path]) -> None:
    root, owner = acquired
    preparation = (owner / "preparation.json").read_bytes()
    git(root, "checkout", "--quiet", "--detach", performance_release.parse_preparation(preparation).current_revision)
    settings = performance_release.load_performance_release(root, SETTINGS)
    scratch = root / settings.preparation
    scratch.parent.mkdir(parents=True)
    scratch.write_bytes(preparation)
    (root / settings.payload).write_bytes((owner / "run.json").read_bytes())
    original = (owner / "evidence.json").read_bytes()
    manifest = root / settings.manifest
    manifest.write_bytes(b"{}\n")
    capture = ["--root", str(root), "performance", "capture", SETTINGS, "--release-intent", "--promote"]
    assert shared_main(capture) == 1
    assert not (root / "docs/performance/current.md").exists()
    assert (owner / "evidence.json").read_bytes() == original
    manifest.write_bytes(original)
    assert shared_main(capture) == 0
    assert (root / "docs/performance/current.md").is_file()
    assert (owner / "evidence.json").read_bytes() == original


def test_pending_sarif_check_blocks_first_acceptance(acquired: tuple[Path, Path], evidence_provider: EvidenceProvider) -> None:
    root, _ = acquired
    final = resolve_revision(root, "HEAD")
    next(check for check in evidence_provider.checks if check["name"] == "Clippy SARIF Analysis").update(status="in_progress", conclusion=None)
    assert shared_main(["--root", str(root), "release", "evidence", "accept"]) == 1
    assert not (evidence_directory(root, REPOSITORY, "v0.5.42", final).parent / "acceptance.json").exists()


def test_shared_tagger_leaves_ref_absent_until_dependency_preflight_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_git(tmp_path, monkeypatch)
    root = tmp_path / "tag checkout"
    root.mkdir()
    (root / "Cargo.toml").write_bytes(b'[package]\nname = "fixture"\nversion = "1.2.3"\n')
    (root / "Cargo.lock").write_bytes(b'version = 4\n[[package]]\nname = "fixture"\nversion = "1.2.3"\n')
    (root / "pyproject.toml").write_bytes(b'[project]\nname = "fixture"\nversion = "1.2.3"\n\n[tool.research-repo-tools.release]\ndate-policy = "declared"\n')
    (root / "CHANGELOG.md").write_bytes(b"# Changelog\n\n## [1.2.3] - 2026-11-21\n\n- Fixture release.\n")
    git(root, "init", "--quiet", "--template=")
    git(root, "config", "user.name", "Fixture")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "config", "tag.gpgSign", "false")
    revision = commit(root)
    arguments = ["--root", str(root), "changelog", "tag", "v1.2.3", "--commit", revision]

    def unavailable(checkout: Path, **_kwargs: object) -> None:
        assert checkout.samefile(root)
        message = "fixture dependency unavailable in the managed Cargo cache"
        raise ValueError(message)

    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", unavailable)
    assert shared_main(arguments) == 1
    assert "dependency unavailable in the managed Cargo cache" in capsys.readouterr().err
    assert run_git_bytes(["--no-pager", "tag", "--list"], cwd=root).stdout == b""

    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", lambda *_args, **_kwargs: ())
    assert shared_main(arguments) == 0
    assert f"Created local annotated tag v1.2.3 at {revision}" in capsys.readouterr().out
    assert run_git_bytes(["--no-pager", "cat-file", "-t", "refs/tags/v1.2.3"], cwd=root).stdout.strip() == b"tag"
    assert resolve_revision(root, "v1.2.3") == revision


@pytest.mark.parametrize(
    "changed",
    ["src/lib.rs", "benches/stepping.rs", "Cargo.lock", "tooling/measurement-release-signal.toml", "docs/performance/current.md", "docs/RELEASING.md"],
)
def test_real_candidate_rejects_changed_scientific_inputs_or_generated_report(
    acquired: tuple[Path, Path], changed: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = acquired
    path = root / changed
    with path.open("ab") as stream:
        stream.write(b"\n# changed input\n")
    final = commit(root)
    expected = "committed generated output differs" if changed == "docs/performance/current.md" else "performance-relevant or undeclared final-tree differences"
    assert shared_main(["--root", str(root), "release", "workflow", "preflight"]) == 1
    diagnostic = capsys.readouterr().err
    assert expected in diagnostic
    assert changed in diagnostic
    assert not (evidence_directory(root, REPOSITORY, "v0.5.42", final).parent / "acceptance.json").exists()


def test_preflight_reproduces_committed_readme_csv_from_original_acquisition(acquired: tuple[Path, Path]) -> None:
    root, _ = acquired
    # Run the repository recipe with the installed interpreter on the disposable checkout.
    source = run_command("just", ["--show", "_release-readme-check"], cwd=ROOT).stdout
    script = textwrap.dedent(source.split("_release-readme-check:\n")[1])
    assert run_command(sys.executable, ["-I", "-c", script], cwd=root, check=False).returncode == 0
    (root / "docs/assets/release-performance.csv").write_bytes(b"stale CSV\n")
    commit(root)
    result = run_command(sys.executable, ["-I", "-c", script], cwd=root, check=False)
    assert result.returncode == 1
    assert "docs/assets/release-performance.csv" in result.stderr


def test_active_inventory_rejects_malformed_retained_manifest(acquired: tuple[Path, Path]) -> None:
    root, owner = acquired
    report = root / "docs/performance/current.md"
    original = report.read_bytes()
    (manifest,) = root.glob("docs/performance/runs/runs/*/evidence.json")
    assert manifest.read_bytes() == (owner / "evidence.json").read_bytes()
    manifest.write_bytes(b"{\r\n")
    assert shared_main(["--root", str(root), "performance", "promote", "tooling/performance-report.toml", "--check"]) == 1
    assert report.read_bytes() == original
    assert manifest.read_bytes() == b"{\r\n"
