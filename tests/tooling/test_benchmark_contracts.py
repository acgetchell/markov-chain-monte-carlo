"""MCMC workload lifecycles and declared measurement policy."""

import json
import re
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from research_repo_tools import performance_release
from research_repo_tools.common_measurement import CompleteMeasurementPlan, DiscoveryPolicy
from research_repo_tools.complete_runs import UniformCount
from research_repo_tools.host_metadata import capture_host
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.measurement import MeasurementConfig, load_measurement
from research_repo_tools.performance_release import load_performance_release
from research_repo_tools.release_discovery import PublishedRelease
from research_repo_tools.release_metadata import PackageInfo
from research_repo_tools.suite_measurement import SuiteMeasurementPlan
from research_repo_tools.trial_schedule import AlternatingOrder

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_HARNESS = REPO_ROOT / "benches" / "stepping.rs"
STEADY_STATE_BENCHMARKS = {
    "chain/step_by_value": ("scalar_chain", "StdRng::seed_from_u64"),
    "chain/step_mut_accept": ("spin_chain", "StdRng::seed_from_u64"),
    "chain/step_mut_reject_rollback": ("spin_chain", "StdRng::seed_from_u64"),
    "chain/step_delayed_accept_reflection": ("scalar_chain", "StdRng::seed_from_u64"),
    "chain/step_delayed_reject_reflection": ("scalar_chain", "StdRng::seed_from_u64"),
    "chain/step_delayed_no_plan": ("scalar_chain", "StdRng::seed_from_u64"),
    "sampler/run_by_value_100": ("Sampler::new", "StdRng::seed_from_u64"),
    "sampler/run_mut_100": ("Sampler::new", "StdRng::seed_from_u64"),
    "sampler/run_delayed_reflection_100": ("Sampler::new", "StdRng::seed_from_u64"),
    "observing/run_observing_buffer_100": ("Sampler::new", "StdRng::seed_from_u64"),
}
FRESH_BATCH_BENCHMARKS = {
    "observing/manual_online_sum_100",
    "observing/run_observing_into_online_stats_100",
    "observing/run_observing_into_binning_100",
}


def _benchmark_block(source: str, name: str) -> str:
    """Extract one benchmark closure's Rust source using the harness's Criterion registration layout."""
    pattern = re.compile(
        rf'^    c\.bench_function\("{re.escape(name)}", \|b\| \{{(?P<body>.*?)^    \}}\);',
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(source)
    assert match is not None, name
    start, end = match.span("body")
    return source[start:end]


def test_release_signal_benchmark_names_are_explicit_contracts() -> None:
    source = BENCHMARK_HARNESS.read_text(encoding="utf-8")
    registered = set(re.findall(r'c\.bench_function\("([^"]+)"', source))

    assert registered == set(STEADY_STATE_BENCHMARKS) | FRESH_BATCH_BENCHMARKS


def test_steady_state_contracts_construct_fixtures_before_timing() -> None:
    source = BENCHMARK_HARNESS.read_text(encoding="utf-8")

    for name, setup_markers in STEADY_STATE_BENCHMARKS.items():
        block = _benchmark_block(source, name)
        setup, separator, timed = block.partition("b.iter(||")
        assert separator, name
        assert "iter_batched" not in timed, name
        for marker in setup_markers:
            assert marker in setup, f"{name}: {marker} must remain outside the timed loop"


def _uses_fresh_batch_setup(block: str) -> bool:
    compact = "".join(block.split())
    setup, separator, timed = compact.partition(",|(")
    return (
        separator != ""
        and setup.endswith("b.iter_batched(||(scalar_chain(&target),StdRng::seed_from_u64(SEED))")
        and "scalar_chain(" not in timed
        and "StdRng::seed_from_u64(" not in timed
    )


def test_fresh_batch_contracts_use_criterion_batch_setup() -> None:
    source = BENCHMARK_HARNESS.read_text(encoding="utf-8")
    for name in FRESH_BATCH_BENCHMARKS:
        assert _uses_fresh_batch_setup(_benchmark_block(source, name)), name


@pytest.mark.parametrize("setup", ["scalar_chain(&target)", "StdRng::seed_from_u64(SEED)"])
def test_fresh_batch_rejects_setup_in_the_timed_closure(setup: str) -> None:
    block = "b.iter_batched(|| (scalar_chain(&target), StdRng::seed_from_u64(SEED)), |(chain, rng)| { run(chain, rng) }, BatchSize::SmallInput)"
    assert _uses_fresh_batch_setup(block)
    moved = block.replace(setup, "()").replace("run(chain, rng)", f"{setup}; run(chain, rng)")
    assert not _uses_fresh_batch_setup(moved)
    assert not _uses_fresh_batch_setup(block.replace("run(chain, rng)", f"{setup}; run(chain, rng)"))


def test_measurement_configuration_preserves_the_release_signal() -> None:
    config = load_measurement(REPO_ROOT, "tooling/benchmark.toml")
    assert isinstance(config, MeasurementConfig)
    assert config.command == ("cargo", "bench", "--locked", "--bench", "stepping")
    assert config.sample == "new"
    assert config.statistic == "median"
    assert config.unit == "ns"
    assert config.sources == ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src/**/*.rs", "benches/stepping.rs")
    assert config.harness == ("benches/stepping.rs",)
    assert config.compatible == ("context.os", "context.architecture", "context.cpu")
    assert dict(config.context) == {"suite": "stepping", "scope": "release-signal"}


@pytest.mark.parametrize(
    ("setting", "first", "second"),
    [("CARGO_PROFILE_BENCH_LTO", "thin", "fat"), ("CARGO_BUILD_PROFILE", "dev", "release")],
)
def test_cargo_build_probe_runs_from_an_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, first: str, second: str) -> None:
    """Both declarations must work with the installed CLI from a directory containing only Cargo.toml."""
    local = load_measurement(REPO_ROOT, "tooling/benchmark.toml")
    scheduled = load_measurement(REPO_ROOT, "tooling/measurement-release-signal.toml")
    assert isinstance(local, MeasurementConfig)
    assert isinstance(scheduled, SuiteMeasurementPlan)
    release = scheduled.suites[0].measurement.measurement
    probe = dict(release.probes)["build-policy"]
    assert probe == dict(local.probes)["build-policy"] == ("research-repo-tools", "performance", "cargo-fingerprint")
    assert release.dependency_records == (("criterion", "Cargo.lock"),)
    assert "criterion" not in dict(release.probes)
    assert {"context.tool.build-policy", "context.dependency.criterion", "context.dependency-record.criterion"} <= set(release.compatible)
    shutil.copyfile(REPO_ROOT / "Cargo.toml", tmp_path / "Cargo.toml")

    def observe(value: str) -> str:
        monkeypatch.setenv(setting, value)
        host = capture_host(tmp_path, probes=(("build-policy", probe),))
        result = dict(host.tools)["build-policy"]
        assert result is not None
        record = json.loads(result)
        assert record["schema"] == "research-repo-tools/cargo-build-fingerprint/v1"
        digest = record["environment_sha256"]
        assert isinstance(digest, str)
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        return digest

    assert observe(first) != observe(second)


def test_complete_release_declaration_covers_every_native_workload() -> None:
    scheduled = load_measurement(REPO_ROOT, "tooling/measurement-release-signal.toml")
    assert isinstance(scheduled, SuiteMeasurementPlan)
    assert scheduled.schedule is not None
    assert isinstance(scheduled.schedule.order, AlternatingOrder)
    assert scheduled.schedule.phases == (("baseline", "current"), ("current", "baseline"))
    (suite,) = scheduled.suites
    assert suite.name == "stepping"
    plan = suite.measurement
    assert isinstance(plan, CompleteMeasurementPlan)
    assert (plan.schema, plan.harness_mode, plan.backend) == (4, "common", "export")
    source = BENCHMARK_HARNESS.read_text(encoding="utf-8")
    unthinned = set(STEADY_STATE_BENCHMARKS) | FRESH_BATCH_BENCHMARKS
    groups = set(re.findall(r'c\.benchmark_group\("([^"]+)"', source))
    assert groups == {"sampler/run_by_value_thinned_100", "sampler/run_mut_thinned_100", "sampler/run_delayed_thinned_100"}
    intervals = re.search(r"const THIN_INTERVALS: \[usize; 3\] = \[([^]]+)\];", source)
    assert intervals is not None
    assert tuple(int(value.strip()) for value in intervals[1].split(",")) == (1, 2, 16)
    expected = unthinned | {f"{group}/{interval}" for group in groups for interval in (1, 2, 16)}
    assert len(expected) == 22
    assert ".sample_size(" not in source
    assert "config =" not in source
    assert plan.measurement.harness == ("benches/stepping.rs",)
    assert plan.measurement.workloads == ("benches/stepping.rs",)
    assert plan.saved_sample == "retained"
    assert plan.raw_files == ("tukey.json",)
    for phase in (plan.baseline, plan.current):
        assert isinstance(phase.policy, DiscoveryPolicy)
        assert set(phase.policy.discovery.required) == expected
        assert phase.policy.sampling == UniformCount(100)
        assert phase.policy.statistics == ("mean", "median")
        assert phase.policy.confidence_level == 0.95
        assert phase.command == ("cargo", "bench", "--locked", "--bench", "stepping", "--", "--save-baseline=retained", "--noplot")
        assert phase.gate == ("cargo", "bench", "--locked", "--bench", "stepping", "--", "--test")
        assert len(phase.policy.discovery.suites) == 1
        assert phase.policy.discovery.suites[0].command == ("cargo", "bench", "--locked", "--bench", "stepping", "--", "--list")
    publication = tomllib.loads((REPO_ROOT / "tooling/performance-publication.toml").read_text(encoding="utf-8"))
    assert publication["trial"] == 1
    assert set(scheduled.outputs) == {publication[field] for field in ("document", "csv", "svg")}
    assert {series["name"] for series in publication["series"]} == {"stepping/baseline", "stepping/current"}
    assert {row["key"] for row in publication["rows"]} == unthinned
    assert len(publication["rows"]) == 13
    for series in publication["series"]:
        assert series["rows"] == {name: name for name in unthinned}


def test_preparation_infers_both_releases_from_package_and_published_history(monkeypatch: pytest.MonkeyPatch) -> None:
    workflow = load_performance_release(REPO_ROOT, "tooling/performance-release.toml")
    assert (workflow.selection, workflow.order) == ("infer-release", "published")
    monkeypatch.setattr(performance_release, "read_package_info", lambda _root: PackageInfo("markov-chain-monte-carlo", "0.5.3"))
    # Out-of-order input proves selection comes from publication chronology.
    releases = (PublishedRelease("v0.5.2", datetime(2026, 10, 28, tzinfo=UTC)), PublishedRelease("v0.5.1", datetime(2026, 10, 21, tzinfo=UTC)))
    monkeypatch.setattr(performance_release, "published_releases", lambda _root, **_kwargs: tuple(reversed(releases)))
    pair, working_tree = performance_release.select_measurement_pair(
        REPO_ROOT, workflow.measurement, repository=workflow.repository, selection=workflow.selection, order=workflow.order
    )
    assert (pair.current, pair.baseline, working_tree) == ("v0.5.3", "v0.5.2", True)


@pytest.mark.parametrize(
    ("recipe", "operation", "arguments"),
    [
        ("performance-prepare", "prepare", []),
        ("performance-readme", "readme", ["--preview"]),
    ],
)
def test_release_recipes_keep_preparation_measurement_and_publication_separate(recipe: str, operation: str, arguments: list[str]) -> None:
    commands = dry_run(REPO_ROOT, recipe, arguments).stderr.splitlines()
    performance = [line for line in commands if "research-repo-tools performance " in line]
    assert len(performance) == 1
    executable = shutil.which("bash")
    assert executable is not None
    provider = 'uv() { printf "%s\\0" "$@"; }\n'
    result = subprocess.run(  # noqa: S603 - inert uv provider captures real shell argument forwarding without acquisition.
        [executable, "-c", provider + performance[0], recipe, *arguments], check=True, capture_output=True
    )
    command = result.stdout.decode("utf-8").rstrip("\0").split("\0")
    start = command.index("performance")
    assert command[start:] == ["performance", operation, "tooling/performance-release.toml", *arguments]
    assert not {"--allow-git-mutations", "--fetch-tags", "--current", "--baseline"} & set(command)
