"""MCMC command scope, validation coverage, and release credential boundaries."""

import base64
import json
import os
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from research_repo_tools.cargo_examples import discover_examples
from research_repo_tools.just_inspect import dry_run, inspect_justfile
from research_repo_tools.process import run_command

from tests.tooling.support_evidence import RETAINED_V053, fixture_git, isolate_git

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_offline_reporting_and_explicit_measurement_boundary() -> None:
    for name in ("performance-doc", "performance-readme"):
        result = dry_run(REPO_ROOT, name)
        assert "performance " in result.stderr
        assert "--allow-git-mutations" not in result.stderr
        assert "cargo bench" not in result.stderr
    assert "--allow-git-mutations" in dry_run(REPO_ROOT, "performance-local").stderr
    for gate in ("check", "ci", "setup", "update"):
        assert "research-repo-tools review " not in dry_run(REPO_ROOT, gate).stderr


def test_shared_cleanup_forwards_preview_and_retention_separately_from_cargo() -> None:
    preview = dry_run(REPO_ROOT, "clean", ["--dry-run", "--keep-root", "../another project"])
    assert shlex.split(preview.stderr) == ["uv", "run", "--no-cache", "--locked", "--no-sync", "--no-python-downloads", "research-repo-tools", "clean", "$@"]
    assert dry_run(REPO_ROOT, "clean-build").stderr.rstrip().endswith("toolchain run -- cargo clean")


def test_scientific_checks_and_full_platform_ci_remain_wired() -> None:
    recipes = inspect_justfile(REPO_ROOT).recipes
    ci = {item["recipe"] for item in recipes["ci"]["dependencies"]}
    assert {"test-python", "notebook-check", "validate-examples", "test-rust-ci"} <= ci
    notebook = dry_run(REPO_ROOT, "notebook-execute-fast").stderr
    assert "uv run --isolated --locked --managed-python --only-group tooling research-repo-tools notebooks sync" in notebook
    producer = "research-repo-tools validation cargo-examples"
    consumer = "research-repo-tools notebooks execute"
    assert notebook.count(producer) == 1
    assert "tooling/ising-example.toml" in notebook
    assert notebook.count(consumer) == 1
    assert notebook.index(producer) < notebook.index(consumer)
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    build = yaml.safe_load(workflow)["jobs"]["build"]
    platforms = {"ubuntu-latest", "macos-latest", "windows-latest"}
    assert build["runs-on"] == "${{ matrix.os }}"
    assert build.get("name", "build") == "build"
    assert set(build["strategy"]["matrix"]) == {"os"}
    assert sorted(build["strategy"]["matrix"]["os"]) == sorted(platforms)
    assert any(step.get("run") == "just ci-native" for step in build["steps"])
    evidence = tomllib.loads((REPO_ROOT / "tooling/release-evidence.toml").read_text(encoding="utf-8"))
    jobs = {job["name"]: job["runner-labels"] for job in evidence["jobs"] if job["name"].startswith("build (")}
    assert jobs == {f"build ({platform})": [platform] for platform in platforms}


@pytest.mark.parametrize("recipe", ["diagnostic-plots-figures", "notebook-ising-figure"])
@pytest.mark.parametrize("override", ["MCMC_NOTEBOOK_OUTPUT_DIR", "MCMC_DIAGNOSTICS_PATH", "MCMC_TRACE_PATH", "MCMC_REPO_ROOT"])
@pytest.mark.parametrize("value", ["", "redirected"])
def test_tracked_figure_refresh_rejects_redirected_output(recipe: str, override: str, value: str, tmp_path: Path) -> None:
    """A redirected render must never cause a stale default figure to be promoted."""
    shutil.copyfile(REPO_ROOT / "justfile", tmp_path / "justfile")
    name = "diagnostics/rank_overlays.png" if recipe == "diagnostic-plots-figures" else "ising_energy_trace.png"
    stale = tmp_path / "target/notebooks" / name
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    # Setting an empty value via the Windows CRT can remove the variable.
    # Supply the complete child environment, including the empty entry.
    environment = os.environ.copy()
    for key in ("MCMC_NOTEBOOK_OUTPUT_DIR", "MCMC_DIAGNOSTICS_PATH", "MCMC_TRACE_PATH", "MCMC_REPO_ROOT"):
        environment.pop(key, None)
    environment[override] = value
    executable = shutil.which("just")
    assert executable is not None
    result = subprocess.run(  # noqa: S603
        [executable, recipe], cwd=tmp_path, env=environment, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode != 0
    assert "Unset notebook path overrides" in result.stderr
    assert stale.read_bytes() == b"old"
    assert not (tmp_path / "docs").exists()


@pytest.mark.parametrize(("status_exit", "status_output", "expected_dirty"), [(0, "", "false"), (0, " M src/lib.rs", "true"), (128, "", None)])
def test_example_build_requires_successful_source_status(status_exit: int, status_output: str, expected_dirty: str | None) -> None:
    """Run the actual recipe with process-boundary stand-ins, without invoking Git or Cargo."""
    executable = shutil.which("bash")
    assert executable is not None
    recipe = dry_run(REPO_ROOT, "_run-examples", ["tooling/examples.toml"]).stderr
    stand_ins = f"""
git() {{
    if [ "$2" = rev-parse ]; then
        printf '%s\\n' fixture-revision
    else
        printf '%s' {shlex.quote(status_output)}
        return {status_exit}
    fi
}}
uv() {{ printf 'build:%s:%s\\n' "$MCMC_SOURCE_REVISION" "$MCMC_SOURCE_DIRTY"; }}
"""
    result = subprocess.run(  # noqa: S603 - resolved Bash executes a repository recipe with inert process stand-ins.
        [executable], input=stand_ins + recipe, check=False, capture_output=True, encoding="utf-8"
    )
    assert result.stderr == ""
    if expected_dirty is None:
        assert result.returncode == status_exit
        assert result.stdout == ""
    else:
        assert result.returncode == 0
        assert result.stdout == f"build:fixture-revision:{expected_dirty}\n"


def test_every_example_runs_once_in_full_ci_through_shared_validation() -> None:
    configuration = tomllib.loads((REPO_ROOT / "tooling/examples.toml").read_text(encoding="utf-8"))
    discovery = discover_examples(REPO_ROOT)
    examples = {example.name for example in discovery}
    selected = []
    features = set(tomllib.loads((REPO_ROOT / "Cargo.toml").read_bytes().decode("utf-8"))["features"])
    for line in dry_run(REPO_ROOT, "ci").stderr.splitlines():
        if "research-repo-tools validation cargo-examples " in line:
            plan = tomllib.loads((REPO_ROOT / shlex.split(line)[-1]).read_text(encoding="utf-8"))
            assert plan["profile"] == "dev"
            assert plan["timeout"] == 300
            assert plan["build-timeout"] == 1800
            names = set(plan.get("include", examples)) - set(plan.get("exclude", []))
            for name in names:
                policy = plan["examples"][name]
                assert policy["expect"]
                assert set(policy["features"]) == features
            selected.extend(names)
    assert set(configuration["examples"]) == examples - {"ising_1d"}
    assert sorted(selected) == sorted(examples)
    for example in discovery:
        assert set(example.required_features) <= features


def test_coverage_workflow_uses_shared_report_validation_after_generation() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/codecov.yml").read_bytes())
    steps = workflow["jobs"]["coverage"]["steps"]
    run = next(step for step in steps if step.get("name") == "Run coverage")
    assert run["run"] == "just coverage-ci"
    assert not run.get("continue-on-error", False)
    commands = dry_run(REPO_ROOT, "coverage-ci").stderr
    assert commands.index("--cobertura --output-path coverage/cobertura.xml") < commands.index("just coverage-report")
    summary = shlex.split(dry_run(REPO_ROOT, "coverage-report").stderr)
    assert summary == ["uv", "run", "--locked", "--group", "dev", "research-repo-tools", "coverage", "report", "$@"]
    upload = next(step for step in steps if step.get("uses", "").startswith("codecov/codecov-action@"))
    assert upload["with"]["files"] == "coverage/cobertura.xml"


@pytest.mark.parametrize("failure", [None, "cargo", "converter", "formatter"])
def test_clippy_sarif_analysis_propagates_pipeline_failures(failure: str | None, tmp_path: Path) -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/rust-clippy.yml").read_bytes())
    steps = workflow["jobs"]["clippy-sarif"]["steps"]
    analysis = next(step for step in steps if step.get("name") == "Run clippy with SARIF output")
    assert analysis["shell"] == "bash"
    assert not analysis.get("continue-on-error", False)
    executable = shutil.which("bash")
    assert executable is not None
    providers = (
        f"uv() {{ printf '%s\\n' '{{}}'; return {7 if failure == 'cargo' else 0}; }}\n"
        f"clippy-sarif() {{ cat; return {7 if failure == 'converter' else 0}; }}\n"
        f"sarif-fmt() {{ cat; return {7 if failure == 'formatter' else 0}; }}\n"
    )
    result = subprocess.run(  # noqa: S603 - actual pipeline with inert providers under the Actions Bash policy.
        [executable, "--noprofile", "--norc", "-e", "-o", "pipefail"],
        input=(providers + analysis["run"]).encode("utf-8"),
        cwd=tmp_path,
        check=False,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == (0 if failure is None else 7), result.stderr
    assert (tmp_path / "rust-clippy-results.sarif").read_bytes() == b"{}\n"
    upload = next(step for step in steps if step.get("name") == "Upload SARIF results")
    assert "always()" in upload["if"]


def test_benchmark_workflow_verifies_and_confirms_the_same_transfer() -> None:
    jobs = yaml.safe_load((REPO_ROOT / ".github/workflows/release-benchmarks.yml").read_bytes())["jobs"]
    assert set(jobs) == {"runtime", "fetch", "verify", "confirm-draft"}
    authorization = jobs["runtime"]["if"]
    assert "github.actor == 'acgetchell'" in authorization
    assert "github.triggering_actor == 'acgetchell'" in authorization
    assert "github.ref == format('refs/tags/{0}', inputs.tag)" in authorization
    assert "github.run_attempt" not in authorization
    assert jobs["fetch"]["needs"] == "runtime"
    assert set(jobs["verify"]["needs"]) == {"fetch", "runtime"}
    assert set(jobs["confirm-draft"]["needs"]) == {"runtime", "verify"}
    for name, step_id in (("fetch", "retrieve"), ("confirm-draft", "confirm")):
        job = jobs[name]
        assert job["permissions"] == {"actions": "read", "contents": "write"}
        assert all("actions/checkout@" not in step.get("uses", "") for step in job["steps"])
        assert job["env"]["HANDOFF_ATTEMPT"] == "${{ needs.runtime.outputs.attempt }}"
        marker = next(step for step in job["steps"] if step.get("name") == "Confirm exhausted GitHub read retries")
        assert marker["if"] == f"failure() && steps.{step_id}.outcome == 'failure' && steps.{step_id}.outputs.transient_read == 'true'"
    assert jobs["verify"]["permissions"] == {"contents": "read", "checks": "read", "actions": "read"}
    assert "release workflow receive-benchmark" in yaml.safe_dump(jobs["fetch"])
    assert "release workflow check-benchmark" in yaml.safe_dump(jobs["verify"])
    assert "check_release_source" in yaml.safe_dump(jobs["verify"])
    assert "release workflow confirm-benchmark" in yaml.safe_dump(jobs["confirm-draft"])
    assert "performance measure" not in yaml.safe_dump(jobs)


def test_tools_check_inspects_the_existing_environment_without_sync() -> None:
    commands = [shlex.split(line) for line in dry_run(REPO_ROOT, "tools-check").stderr.splitlines()]
    assert any(command[-3:] == ["validation", "require", "jq"] for command in commands)
    for command in commands:
        assert {"--locked", "--no-sync", "--no-python-downloads"} <= set(command)
    assert commands[-1][-3:] == ["toolchain", "check", "$@"]


def test_setup_separates_full_installation_from_selected_tools() -> None:
    # RRT starts from tooling alone, then replaces the environment with dev.
    groups = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["dependency-groups"]
    assert {"include-group": "tooling"} in groups["dev"]
    setup = yaml.safe_load((REPO_ROOT / ".github/actions/setup-toolchain/action.yml").read_bytes())
    setup_steps = setup["runs"]["steps"]
    installer = next(step for step in setup_steps if step.get("run", "").endswith("research-repo-tools setup"))
    assert installer["run"] == "uv run --locked --managed-python --only-group tooling research-repo-tools setup"
    assert installer["env"]["GITHUB_TOKEN"] == "${{ github.token }}"  # noqa: S105 - literal Actions expression, not a credential.
    scanner = next(step for step in setup_steps if step.get("name") == "Set up the declared scanner through the shared API")
    selected = next(step for step in setup_steps if "SELECTED_TOOL" in step.get("env", {}))
    assert installer["if"] == "inputs.scanner == '' && inputs.tool == ''"
    assert selected["if"] == "inputs.scanner == '' && inputs.tool != ''"
    assert 'toolchain sync --tool "$SELECTED_TOOL"' in selected["run"]
    assert scanner["if"] == "inputs.scanner != ''"
    assert all("GITHUB_TOKEN" not in step.get("env", {}) for step in setup_steps if step not in (installer, scanner, selected))


def test_release_version_check_uses_shared_final_metadata_validation(capsys: pytest.CaptureFixture[str]) -> None:
    from research_repo_tools.cli import main

    version = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    assert main(["--root", str(REPO_ROOT), "release", "check", "--final-release"]) == 0
    assert f"Release metadata is synchronized at {version}." in capsys.readouterr().out
    assert "release check --final-release" in dry_run(REPO_ROOT, "release-version-check").stderr


@pytest.mark.parametrize("tag", ["v0.4.2", "0.5.0", "v0.5.0-rc.1", "v0.5.0+build.1", "v00.5.0", "v0.5.0\n"])
def test_shared_release_policy_rejects_wrong_or_noncanonical_tag(tag: str) -> None:
    from research_repo_tools.cli import main

    assert main(["--root", str(REPO_ROOT), "release", "check", tag]) == 1


def test_python_gates_delegate_to_shared_validation_and_keep_fixture_coverage() -> None:
    from research_repo_tools.selection import select_files

    for recipe, action in (("python-check", "check"), ("python-fix", "fix"), ("python-typecheck", "typecheck")):
        commands = [shlex.split(line) for line in dry_run(REPO_ROOT, recipe).stderr.splitlines() if "research-repo-tools python " in line]
        assert commands == [["uv", "run", "--locked", "--no-sync", "--no-python-downloads", "research-repo-tools", "python", action]]
    selected = select_files(REPO_ROOT, include=("*.py", "*.pyi"))
    assert "tests/semgrep/tests/tooling/subprocess_mocks.py" in selected
    assert "tests/tooling/test_commands.py" in selected
    recipes = inspect_justfile(REPO_ROOT).recipes
    for gate in ("ci", "check-repository-tooling"):
        assert "python-check" in {item["recipe"] for item in recipes[gate]["dependencies"]}
    assert "check-repository-tooling" in {item["recipe"] for item in recipes["check"]["dependencies"]}
    assert "notebook-lint" in {item["recipe"] for item in recipes["check-repository-tooling"]["dependencies"]}
    assert "notebook-lint" in {item["recipe"] for item in recipes["notebook-check"]["dependencies"]}
    assert "--include '*.ipynb'" in dry_run(REPO_ROOT, "notebook-lint").stderr


def test_dependabot_caller_uses_shared_approval_without_personal_tokens() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/dependabot-auto-merge.yml").read_bytes())
    events = workflow.get("on", workflow.get(True))  # PyYAML's YAML 1.1 resolver treats unquoted "on" as True.
    assert set(events) == {"pull_request_target"}
    assert events["pull_request_target"]["branches"] == ["main"]
    assert workflow["permissions"] == {}
    assert len(workflow["jobs"]) == 1
    job = workflow["jobs"]["approve-and-enable-auto-merge"]
    assert job["uses"].split("@")[0] == "acgetchell/research-repo-tools/.github/workflows/dependabot-approve.yml"
    assert "steps" not in job
    assert "secrets" not in job
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert job["with"]["repository"] == "acgetchell/markov-chain-monte-carlo"
    policy = json.loads(job["with"]["policy"])
    assert set(policy) == {"cargo", "uv", "github_actions"}
    assert set(policy["cargo"]["files"]) == {"Cargo.toml", "Cargo.lock"}
    assert set(policy["uv"]["files"]) == {"pyproject.toml", "uv.lock"}
    actions = {
        path.relative_to(REPO_ROOT).as_posix()
        for directory in (REPO_ROOT / ".github/workflows", REPO_ROOT / ".github/actions")
        for path in directory.rglob("*")
        if path.suffix in {".yml", ".yaml"}
    }
    # Credentialed publication requires maintainer review.
    assert set(policy["github_actions"]["files"]) == actions - {".github/workflows/publish-crates.yml"}
    for path in (REPO_ROOT / ".github").rglob("*"):
        if path.is_file():
            assert b"CODERABBIT_REVIEW_TOKEN" not in path.read_bytes()


def test_security_workflows_cover_owned_inputs_and_fail_on_findings() -> None:
    from research_repo_tools.selection import select_files

    osv = shlex.split(dry_run(REPO_ROOT, "audit").stderr)
    lockfiles = osv[osv.index("osv") + 1 :]
    assert set(lockfiles) == set(select_files(REPO_ROOT, include=("Cargo.lock", "**/Cargo.lock", "uv.lock", "**/uv.lock")))
    assert shlex.split(dry_run(REPO_ROOT, "security-secrets").stderr)[-3:] == ["security", "secrets", "$@"]
    for scanner, recipe in (("osv", "audit"), ("gitleaks", "security-secrets")):
        workflow = yaml.safe_load((REPO_ROOT / f".github/workflows/{scanner}.yml").read_bytes())
        events = workflow.get("on", workflow.get(True))
        assert {"pull_request", "push", "schedule", "workflow_dispatch"} <= set(events)
        assert "pull_request_target" not in events
        assert workflow["permissions"] == {"contents": "read"}
        job = workflow["jobs"]["scan"]
        assert not job.get("continue-on-error", False)
        checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
        assert checkout["with"]["persist-credentials"] is False
        if scanner == "gitleaks":
            assert checkout["with"]["fetch-depth"] == 0
        scan = next(step for step in job["steps"] if step.get("id") == "scan")
        assert scan["run"] == f"just {recipe}"
        assert not scan.get("continue-on-error", False)
        upload = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/upload-artifact@"))
        assert upload["if"] == "${{ !cancelled() && steps.scan.outcome != 'skipped' }}"
        assert upload["with"]["path"] == f"target/security/{scanner}-*"
        assert upload["with"]["if-no-files-found"] == "error"


@pytest.fixture
def secret_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Scan a disposable checkout with MCMC's pinned scanner and no ambient Git settings."""
    isolate_git(tmp_path, monkeypatch)
    for name in ("pyproject.toml", ".python-version", "rust-toolchain.toml"):
        shutil.copyfile(REPO_ROOT / name, tmp_path / name)
    fixture_git(tmp_path, "init", "--quiet", "--template=")
    fixture_git(tmp_path, "commit", "--quiet", "--allow-empty", "-m", "fixture")
    return tmp_path


def test_gitleaks_verified_release_can_be_audited(secret_checkout: Path) -> None:
    from research_repo_tools import config, security

    assert not (REPO_ROOT / ".gitleaks.toml").exists()
    settings = config.load(root=secret_checkout)
    run = secret_checkout / RETAINED_V053
    run.mkdir(parents=True)
    for name in ("run.json", "evidence.json"):
        shutil.copyfile(REPO_ROOT / RETAINED_V053 / name, run / name)
    assert security.scan_secrets(settings) == 0
    assert security.scan_secrets(settings, include_verified_tukey=True) == 1
    (run / "run.json").write_bytes((run / "run.json").read_bytes() + b"\n")
    assert security.scan_secrets(settings) == 1


@pytest.mark.parametrize(
    ("record", "archived"),
    [
        ('  "tukey.json": "{fences}"', True),
        ('  "tukey.json": "{prefix}', True),
        ('key.json": "{fences}"', True),
        ('  "key.json": "{fences}"', True),
        ('  "api_key": "{other}"', True),
        ('  "tukey.json": "{other}"', True),
        ('  "tukey.json": "{fences}"', False),
    ],
)
def test_gitleaks_benchmark_scope(secret_checkout: Path, record: str, *, archived: bool) -> None:
    """Unverified fragments must block the scan even inside the real archive layout."""
    from research_repo_tools import config, security

    archive = Path("docs/performance/runs/runs") / ("a" * 64)
    source = secret_checkout / (archive if archived else Path("other")) / "run.json"
    source.parent.mkdir(parents=True)
    fences = base64.b64encode(b"[14181.6878609986,12.872,73.30,57.8]").decode("ascii")
    other = base64.b64encode(b'[14181.6878609986,12.872,73.30,"public fixture"]').decode("ascii")
    source.write_bytes(record.format(fences=fences, prefix=fences[:37], other=other).encode("ascii") + b"\n")

    assert security.scan_secrets(config.load(root=secret_checkout)) == 1
    findings = json.loads((secret_checkout / "target/security/gitleaks-working.json").read_bytes())
    assert {Path(item["File"]) for item in findings} == {source.relative_to(secret_checkout)}


def test_python_annotation_policy_and_review_exclusions_remain_precise() -> None:
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lint = manifest["tool"]["ruff"]["lint"]
    assert {"ANN001", "ANN002", "ANN003", "ANN201", "ANN202", "ANN204", "ANN205", "ANN206"} <= set(lint["extend-select"])
    assert {"TC", "UP"} <= set(lint["select"])
    assert lint["flake8-type-checking"]["strict"] is True
    fixture = "tests/semgrep/tests/tooling/subprocess_mocks.py"
    assert not {rule for rule in lint["per-file-ignores"][fixture] if rule.startswith(("ANN", "TC", "UP"))}
    review = yaml.safe_load((REPO_ROOT / ".coderabbit.yml").read_bytes())["reviews"]
    assert review["path_filters"] == ["!tests/semgrep/**"]
    assert review["pre_merge_checks"]["docstrings"]["mode"] == "off"


def test_managed_update_preserves_python_tool_policy_without_setup() -> None:
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_bytes().decode("utf-8"))
    config = manifest["tool"]["research-repo-tools"]
    assert config["toolchain"]["inherit-python"] is True
    assert config["toolchain"]["inherit-python-tools"] is True
    assert config["toolchain"]["inherit-rust"] is True
    assert config["toolchain"]["inherit-rust-msrv"] is True
    assert config["toolchain"]["rust-msrv-projects"] == ["diagnostic-backends"]
    assert all(tool in manifest["dependency-groups"]["dev"] for tool in ("pytest", "ruff", "ty"))
    for name in ("dprint", "rumdl"):
        assert name in config["toolchain"]["binaries"]
        assert name not in config["toolchain"]["cargo"]
    update = dry_run(REPO_ROOT, "update-tools").stderr
    assert "deps update-uv" in update
    assert "toolchain upgrade" in update
    assert "research-repo-tools setup" not in update
    python_update = dry_run(REPO_ROOT, "update-python-dependencies").stderr
    assert "uv run --isolated --locked --only-group tooling" in python_update
    assert "deps update-python --all-projects --adopt-supplier tooling" in python_update


def test_diagnostic_backend_profiles_match_the_managed_root() -> None:
    """Guard the independent workspace until RRT can check secondary profiles (RRT #417)."""
    root = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    diagnostic = tomllib.loads((REPO_ROOT / "benches/diagnostic_backends/Cargo.toml").read_text(encoding="utf-8"))
    for profile in ("dev", "release"):
        assert diagnostic["profile"][profile]["trim-paths"] == root["profile"][profile]["trim-paths"] == "all"


def test_supplier_workflows_follow_the_locked_release() -> None:
    from importlib.metadata import version

    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_bytes().decode("utf-8"))
    policies = manifest["tool"]["research-repo-tools"]["toolchain"]["supplier-workflows"]
    signer, caller = sorted(policies, key=lambda item: item["path"])
    assert signer == {"path": ".github/workflows/ci.yml", "job": "release-evidence", "runner": "uvx"}
    assert caller == {"path": ".github/workflows/dependabot-auto-merge.yml", "job": "approve-and-enable-auto-merge", "reusable": "dependabot-approve.yml"}
    steps = yaml.safe_load((REPO_ROOT / signer["path"]).read_bytes())["jobs"][signer["job"]]["steps"]
    setup = next(step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv@"))
    assert "==" + setup["with"]["version"] == manifest["tool"]["uv"]["required-version"]
    pin = version("research-repo-tools")
    assert any(f"--from research-repo-tools=={pin} " in step.get("run", "") for step in steps)
    assert f" # v{pin}" in (REPO_ROOT / caller["path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("unapproved", [False, True])
def test_shared_allowlist_covers_the_actual_composite_action(tmp_path: Path, *, unapproved: bool) -> None:
    """Exercise the composite document through the same gate as CI."""
    from research_repo_tools.cli import main

    action = yaml.safe_load((REPO_ROOT / ".github/actions/setup-toolchain/action.yml").read_bytes())
    if unapproved:
        action["runs"]["steps"][0]["uses"] = "untrusted/setup-uv@" + "a" * 40
    composite = tmp_path / "action.yml"
    composite.write_text(yaml.safe_dump(action), encoding="utf-8", newline="\n")
    policy = tmp_path / "actions.json"
    policy.write_bytes((REPO_ROOT / ".github/settings/actions-selected.json").read_bytes())
    assert main(["--root", str(tmp_path), "actions", "allowlist", "--policy", str(policy), str(composite)]) == int(unapproved)
    recipes = inspect_justfile(REPO_ROOT).recipes
    for gate in ("ci", "check-repository-tooling"):
        assert "workflow-allowlist-check" in {item["recipe"] for item in recipes[gate]["dependencies"]}
    command = shlex.split(dry_run(REPO_ROOT, "workflow-allowlist-check").stderr)
    assert command[command.index("actions") :] == [
        "actions",
        "allowlist",
        "--policy",
        ".github/settings/actions-selected.json",
        ".github/workflows",
        ".github/actions/setup-toolchain/action.yml",
    ]


def test_zizmor_local_and_sarif_workflow_share_the_declared_policy() -> None:
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["research-repo-tools"]
    assert manifest["zizmor"]["persona"] == "regular"
    prefix = ["uv", "run", "--locked", "--only-group", "tooling", "research-repo-tools", "zizmor", "check"]
    assert shlex.split(dry_run(REPO_ROOT, "zizmor").stderr) == [*prefix, "$@", ".github"]
    recipe = inspect_justfile(REPO_ROOT).recipes["zizmor"]
    assert "positional-arguments" in recipe["attributes"]
    assert [(parameter["name"], parameter["kind"]) for parameter in recipe["parameters"]] == [("args", "star")]
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/zizmor.yml").read_bytes())
    job = workflow["jobs"]["analyze"]
    assert job["permissions"] == {"actions": "read", "contents": "read", "security-events": "write"}
    steps = job["steps"]
    assert any(step.get("uses") == "$/.github/actions/setup-toolchain" for step in steps)
    audit = next(step for step in steps if step.get("id") == "audit")
    sarif = next(step for step in steps if step.get("id") == "sarif")
    assert audit["run"] == "just zizmor --require-online"
    assert not audit.get("continue-on-error", False)
    assert sarif["run"] == 'just zizmor --require-online --format sarif > "$RUNNER_TEMP/zizmor.sarif"'
    assert sarif["if"] == "${{ !cancelled() && steps.audit.outcome != 'skipped' }}"
    for step in (audit, sarif):
        assert step["env"] == {"ZIZMOR_GITHUB_TOKEN": "${{ github.token }}"}
    upload = next(step for step in steps if step.get("uses", "").startswith("github/codeql-action/upload-sarif@"))
    assert upload["with"]["sarif_file"] == "${{ runner.temp }}/zizmor.sarif"
    assert upload["with"]["category"] == "zizmor"
    assert "!cancelled() && steps.sarif.outcome == 'success'" in upload["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in upload["if"]
    assert "github.actor != 'dependabot[bot]'" in upload["if"]


@pytest.mark.parametrize("scanner", ["zizmor", "gitleaks", "osv-scanner", "cargo"])
def test_scanner_setup_forwards_only_allowlisted_tools(scanner: str, monkeypatch: pytest.MonkeyPatch) -> None:
    action = yaml.safe_load((REPO_ROOT / ".github/actions/setup-toolchain/action.yml").read_bytes())
    steps = action["runs"]["steps"]
    step = next(step for step in steps if step.get("name") == "Set up the declared scanner through the shared API")
    monkeypatch.setenv("SCANNER", scanner)
    script = 'uv() { printf "%s\\n" "$*"; }\n' + step["run"]
    result = run_command("bash", ["--noprofile", "--norc", "-euc", script], cwd=REPO_ROOT, check=False)
    if scanner == "cargo":
        assert result.returncode == 2
        assert result.stdout == ""
        assert "Unsupported scanner: cargo" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    base = "run --locked --managed-python --only-group tooling research-repo-tools toolchain"
    assert result.stdout.splitlines() == [f"{base} {operation} --tool {scanner}" for operation in ("sync", "export")]
    assert next(step for step in steps if step.get("name") == "Expose checked tools to workflow actions")["if"] == "inputs.scanner == ''"
    filename = "osv" if scanner == "osv-scanner" else scanner
    workflow = yaml.safe_load((REPO_ROOT / f".github/workflows/{filename}.yml").read_bytes())
    job = next(iter(workflow["jobs"].values()))
    setup = next(step for step in job["steps"] if step.get("uses") == "$/.github/actions/setup-toolchain")
    assert setup["with"] == {"scanner": scanner}


def test_scan_excludes_nested_negative_fixtures_but_keeps_consumer_tests() -> None:
    from research_repo_tools import config
    from research_repo_tools.selection import select_files
    from research_repo_tools.semgrep import configured_rules

    command = shlex.split(dry_run(REPO_ROOT, "semgrep").stderr.replace("\\\n", " "))
    assert command[:8] == ["uv", "run", "--locked", "--group", "dev", "research-repo-tools", "semgrep", "scan"]
    includes = tuple(command[index + 1] for index, argument in enumerate(command) if argument == "--include")
    excludes = tuple(command[index + 1] for index, argument in enumerate(command) if argument == "--exclude")
    rules = configured_rules(config.load(root=REPO_ROOT))
    assert {"rrt.github-actions.external-action-sha-pinned", "rrt.github-actions.external-action-version-comment"} <= rules.keys()
    rule_paths = {path.removeprefix("/") for rule in rules.values() for path in rule["paths"]["include"] if not path.startswith("/tests/semgrep/")}
    assert set(includes) == {f":(glob){path}" if "*" in path else path for path in rule_paths}
    selected = select_files(REPO_ROOT, include=includes, exclude=excludes)
    assert {".github/workflows/ci.yml", ".github/actions/setup-toolchain/action.yml"} <= set(selected)
    assert {"src/lib.rs", "tests/public_api.rs", "tests/tooling/test_commands.py", "benches/diagnostic_backends/src/lib.rs", "docs/BENCHMARKING.md"} <= set(
        selected
    )
    assert not any(name.startswith("tests/semgrep/") for name in selected)
    assert not any(name.startswith("docs/performance/") for name in selected)


def test_semgrep_sarif_uses_canonical_scan_and_only_current_reports() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/semgrep-sarif.yml").read_bytes())
    steps = workflow["jobs"]["semgrep-sarif"]["steps"]
    scan = next(step for step in steps if step.get("id") == "semgrep")
    assert scan["run"] == "uv run --locked --managed-python --group dev just semgrep"
    assert scan["continue-on-error"] is True
    canonical = shlex.split(dry_run(REPO_ROOT, "semgrep").stderr.replace("\\\n", " "))
    destination = canonical[canonical.index("--output") + 1]
    reports = next(step for step in steps if step.get("id") == "reports")
    assert reports["run"] == f"uv run --locked --managed-python --group dev research-repo-tools semgrep check-reports --output {destination}"
    assert reports["if"] == "always() && !cancelled()"
    assert reports["continue-on-error"] is True
    settings = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["research-repo-tools"]["semgrep"]
    assert settings["report-layout"] == "aggregate"
    assert settings["target-timeout"] == 30
    assert settings["inline-suppressions"] is True
    upload = next(step for step in steps if step.get("uses", "").startswith("github/codeql-action/upload-sarif@"))
    assert upload["with"]["sarif_file"] == f"{destination}/semgrep.sarif"
    assert upload["with"]["category"] == settings["report-category"]
    assert "always()" in upload["if"]
    assert "steps.reports.outcome == 'success'" in upload["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in upload["if"]
    gate = next(step for step in steps if step.get("name") == "Fail on repository rule findings or invalid reports")
    assert gate["if"] == "always() && (steps.semgrep.outcome != 'success' || steps.reports.outcome != 'success')"
    assert gate["run"] == "exit 1"
