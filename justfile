# Justfile for markov-chain-monte-carlo development workflow
# Install just: https://github.com/casey/just
# Usage: just <command> or just --list

# Read the retained report pointer only when a recipe needs it.
set lazy
set shell := ["bash", "-euo", "pipefail", "-c"]

# Prepare native source receipts and registry inputs before release provenance checks.
release-dependency-builds:
    uv sync --locked --group dev
    uv run --locked --no-sync research-repo-tools release cargo-fetch
    uv run --locked --no-sync research-repo-tools toolchain run --tool cargo -- research-repo-tools release dependency-builds

# Authenticate declared registry graphs and this machine's installed dependency bytes.
release-dependencies:
    {{ _run }} research-repo-tools release dependencies

# Preview a declared source change; pass --apply to reconcile its manifest and lock.
[positional-arguments]
dependency-source name *args:
    {{ _run }} research-repo-tools deps source "$@"

rrt := "uv run --locked --group dev research-repo-tools"
_run := rrt + " toolchain run --"
# Keep the locked verifier outside the checkout at the same path across staging retries.
release_environment := absolute_path("../release-handoffs/.controllers/" + sha256(justfile_directory()))
release_run := "just --justfile " + quote(justfile()) + " release-run --exec-uv "
release_controller := release_run + quote(release_environment) + " run --locked --active --only-group tooling --no-build --no-python-downloads --cache-dir ../release-handoffs/.uv-cache python -I -m research_repo_tools"
release_uv := release_run + "''"
release_tooling := if path_exists("Cargo.toml") == "true" { "toolchain run --tool cargo -- research-repo-tools " } else { "" }
actions_inputs := quote(".github/workflows") + " " + quote(".github/actions/setup-toolchain/action.yml")

# Validate coupled Actions pins without network access or environment sync.
[group('validation')]
actions-check:
    uv run --no-sync --no-python-downloads --offline research-repo-tools actions check --policy .github/action-updates.toml {{ actions_inputs }}

# Preview with --dry-run; reconcile each selected Action across the same inputs.
[group('build and setup')]
[positional-arguments]
update-actions *args:
    uv run --locked --only-group tooling --inexact research-repo-tools actions update --policy .github/action-updates.toml {{ actions_inputs }} "$@"

fast_notebooks := "notebooks/ising_trace_analysis.ipynb notebooks/diagnostic_plots.ipynb"
slow_notebooks := ""

# Common cargo-llvm-cov arguments for all coverage runs.
# Excludes examples from reports while allowing tests to exercise library code.
_coverage_base_args := '''--ignore-filename-regex '(^|/)examples/' \
  --workspace --all-features --lib --tests \
  --verbose'''

# Examples
_run-examples configuration:
    #!/usr/bin/env bash
    set -euo pipefail
    revision="$(git --no-pager rev-parse HEAD)"
    source_status="$(git --no-pager status --porcelain --untracked-files=normal)"
    dirty=false
    if [ -n "$source_status" ]; then
        dirty=true
    fi
    MCMC_SOURCE_REVISION="$revision" MCMC_SOURCE_DIRTY="$dirty" {{ _run }} research-repo-tools validation cargo-examples {{ quote(configuration) }}

# System prerequisites remain outside the shared managed toolchain.
_ensure-jq:
    uv run --locked --only-group tooling research-repo-tools validation require jq

_ensure-uv-stable:
    uv run --no-config --no-sync --no-python-downloads research-repo-tools deps check-uv

_notebook-all mode:
    uv run --locked --group dev --group notebook research-repo-tools files run --include '*.ipynb' --exclude '*/.ipynb_checkpoints/*' -- research-repo-tools notebooks {{ quote(mode) }}

# GitHub Actions workflow validation
[group('validation')]
action-lint:
    # actionlint 1.7.12 predates $/ syntax; remove this exception when issue #711 is released.
    uv run --locked --group dev research-repo-tools files run --include '.github/workflows/*.yml' --include '.github/workflows/*.yaml' -- actionlint -ignore '^specifying action "\$/\.github/actions/setup-toolchain" in invalid format because ref is missing\.'

# Audit every maintained Python and Rust lockfile without executing dependency code.
[group('security')]
audit:
    uv run --locked --only-group tooling research-repo-tools security osv uv.lock Cargo.lock benches/diagnostic_backends/Cargo.lock

# Run the fixed-seed stepping benchmark suite.
[group('benchmarks and performance')]
bench:
    {{ _run }} cargo bench --locked --bench stepping

# Render existing Criterion measurements against an explicit saved baseline.
[group('benchmarks and performance')]
bench-compare baseline="last": sync
    uv run --locked --group dev research-repo-tools performance compare target/criterion target/criterion --baseline-sample {{ quote(baseline) }} --format markdown --output target/bench-reports/performance.md

# Compile benchmark harnesses without running Criterion measurements.
[group('benchmarks and performance')]
bench-compile:
    {{ _run }} cargo bench --locked --all-features --no-run

# Run latest measurements and compare them with a saved Criterion baseline.
[group('benchmarks and performance')]
bench-latest-vs-last baseline="last": bench (bench-compare baseline)

# Save the complete MCMC release-signal set under a Criterion baseline name.
[group('benchmarks and performance')]
bench-save-baseline tag:
    {{ _run }} cargo bench --locked --bench stepping -- --save-baseline {{ quote(tag) }}

# Build the library.
[group('build and setup')]
build:
    {{ _run }} cargo build --locked

# Changelog generation (git-cliff + post-processing)
[group('release')]
changelog: sync
    {{ _run }} research-repo-tools changelog generate

# Rotate completed minor series without regenerating history
[group('release')]
changelog-archive: sync
    uv run --locked --group dev research-repo-tools changelog archive

# Strictly validate the root changelog and every archive
[group('release')]
changelog-check: sync
    uv run --locked --group dev research-repo-tools changelog check

# Preview generated history; tagged previews default to the prepared citation date.
[group('release')]
[positional-arguments]
changelog-preview *args: sync
    {{ _run }} research-repo-tools changelog generate --dry-run "$@"

# Preview a rebuild of the entire changelog history, or apply it with --apply.
[group('release')]
[positional-arguments]
changelog-rebuild *args: sync
    {{ _run }} research-repo-tools changelog rebuild "$@"

# Generate a prospective release using the citation date unless an ISO date is supplied.
[group('release')]
changelog-release tag date="": sync
    #!/usr/bin/env bash
    set -euo pipefail
    args=(--tag {{ quote(tag) }})
    date={{ quote(date) }}
    if [[ -n "$date" ]]; then
        args+=(--date "$date")
    fi
    {{ _run }} research-repo-tools changelog generate "${args[@]}"

alias changelog-unreleased := changelog-release

# Non-mutating validation gate
[group('workflows')]
check: check-rust check-repository-tooling
    @echo "✅ Checks complete!"

# Fast compile check (no binary produced)
[group('build and setup')]
check-fast:
    {{ _run }} cargo check --locked

# Repository tooling that does not need to be repeated across operating systems.
[group('validation')]
check-repository-tooling: changelog-check python-check notebook-lint validate-json yaml-check action-lint actions-check workflow-allowlist-check zizmor justfile-fmt-check toml-fmt-check toml-lint markdown-check spell-check release-version-check performance-check semgrep-test semgrep
    @echo "✅ Repository tooling checks complete!"

# Rust validation that is meaningful for source portability and user-facing API correctness.
[group('validation')]
check-rust: fmt-check clippy
    @echo "✅ Rust checks complete!"

# Runnable Rust unit and integration tests share one release-profile nextest pass;
# rustdoc doctests remain separate because nextest does not execute them.
# Run repository validators, all-target Clippy, tests, docs, examples, and benchmark compilation.
[group('workflows')]
ci: changelog-check action-lint actions-check workflow-allowlist-check zizmor justfile-fmt-check markdown-check spell-check release-version-check performance-check validate-json toml-fmt-check toml-lint yaml-check python-check notebook-lint fmt-check semgrep-test semgrep test-python notebook-check clippy-all-targets doc test-rust-ci test-doc bench-compile validate-examples
    @echo "🎯 CI checks complete!"

# CI subset for macOS and Windows portability confidence.
[group('workflows')]
ci-portability: check-fast test-rust-ci test-doc validate-examples
    @echo "✅ Portability CI checks complete!"

# Native Rust, Python and notebook checks run on every supported operating system.
[group('workflows')]
ci-native: python-check notebook-lint test-python notebook-check clippy-all-targets doc test-rust-ci test-doc bench-compile validate-examples
    @echo "✅ Native CI checks complete!"

# Platform-independent configuration, documentation and source policy checks.
[group('workflows')]
ci-repository-tooling: changelog-check action-lint actions-check workflow-allowlist-check zizmor justfile-fmt-check markdown-check spell-check release-version-check performance-check validate-json toml-fmt-check toml-lint yaml-check fmt-check semgrep-test semgrep
    @echo "✅ Repository tooling CI checks complete!"

# CI subset for Rust correctness.
[group('workflows')]
ci-rust: check-rust doc test-rust-ci test-doc validate-examples
    @echo "✅ Rust CI checks complete!"

# Clean build artifacts
[group('build and setup')]
clean:
    {{ _run }} cargo clean
    rm -rf target/llvm-cov
    rm -rf coverage

# Fast core-library Clippy linting used by `just check`.
[group('validation')]
clippy:
    CARGO_BUILD_WARNINGS=deny {{ _run }} cargo clippy --locked --workspace --all-features --lib -- -W clippy::pedantic -W clippy::nursery -W clippy::cargo -A clippy::multiple_crate_versions

# Full Cargo-target Clippy sweep used by `just ci` and the GitHub SARIF workflow.
[group('validation')]
clippy-all-targets:
    CARGO_BUILD_WARNINGS=deny {{ _run }} cargo clippy --locked --workspace --all-features --all-targets -- -W clippy::pedantic -W clippy::nursery -W clippy::cargo -A clippy::multiple_crate_versions

# Coverage analysis for local development (HTML output)
[group('tests and coverage')]
coverage:
    #!/usr/bin/env bash
    set -euo pipefail

    mkdir -p target/llvm-cov
    {{ _run }} cargo llvm-cov {{ _coverage_base_args }} --open --output-dir target/llvm-cov
    echo "Coverage report generated: target/llvm-cov/html/index.html"

# Coverage analysis for CI (XML output for codecov)
[group('tests and coverage')]
coverage-ci:
    #!/usr/bin/env bash
    set -euo pipefail

    mkdir -p coverage
    {{ _run }} cargo llvm-cov {{ _coverage_base_args }} --cobertura --output-path coverage/cobertura.xml
    just coverage-report

# Summarize existing Cobertura data without rerunning instrumented tests.
[group('tests and coverage')]
[positional-arguments]
coverage-report *args:
    uv run --locked --group dev research-repo-tools coverage report "$@"

# List all public recipes when Just is invoked without a recipe.
[default]
[private]
default:
    @just --justfile {{ quote(justfile()) }} --list

# Build rustdoc for the library.
[group('validation')]
doc:
    {{ _run }} cargo doc --locked --all-features --no-deps --document-private-items

# Run one example by name, e.g. `just example ising_1d`.
[group('tests and coverage')]
example name:
    {{ _run }} cargo run --locked --all-features --example "{{ name }}"

# Build and run every Rust example.
[group('tests and coverage')]
examples: validate-examples

# Fix (mutating): apply formatters
[group('workflows')]
fix: fmt justfile-fmt markdown-fix yaml-fix python-fix toml-fix
    @echo "✅ Fixes applied!"

# Format Rust source files.
[group('validation')]
fmt:
    {{ _run }} cargo fmt --all

# Check Rust source formatting without modifying files.
[group('validation')]
fmt-check:
    {{ _run }} cargo fmt --all -- --check

# Format the Just command layer canonically.
[group('validation')]
justfile-fmt:
    {{ _run }} just --fmt

# Check Justfile formatting without modifying it.
[group('validation')]
justfile-fmt-check:
    {{ _run }} just --fmt --check

# All linting: code + documentation + configuration
[group('validation')]
lint: lint-code lint-docs lint-config

# Check Rust, Python, and repository-owned Semgrep rules.
[group('validation')]
lint-code: fmt-check clippy python-check semgrep-test semgrep

# Check JSON, TOML, YAML, GitHub Actions, and Just configuration.
[group('validation')]
lint-config: validate-json toml-fmt-check toml-lint yaml-check action-lint workflow-allowlist-check zizmor justfile-fmt-check

# Check Markdown and spelling.
[group('validation')]
lint-docs: markdown-check spell-check

# Check Markdown formatting and lint rules.
[group('validation')]
markdown-check:
    {{ _run }} research-repo-tools files run --include '*.md' --exclude CHANGELOG.md --exclude 'docs/performance/**' -- rumdl check

# Apply Markdown formatting and lint fixes.
[group('validation')]
markdown-fix:
    {{ _run }} research-repo-tools files run --include '*.md' --exclude CHANGELOG.md --exclude 'docs/performance/**' -- rumdl check --fix

# Lint and execute the configured fast notebook set.
[group('notebooks')]
notebook-check: notebook-lint notebook-execute-fast
    @echo "📓 Fast notebook checks complete!"

# Lint and execute the configured fast and slow notebook sets.
[group('notebooks')]
notebook-check-slow: notebook-check notebook-execute-slow
    @echo "📓 Slow notebook checks complete!"

# Clear outputs from every source notebook explicitly.
[group('notebooks')]
notebook-clear-outputs-all: (_notebook-all 'clear')

# Execute the configured fast notebook set headlessly.
[group('notebooks')]
notebook-execute-fast: notebook-sync diagnostic-plots-data
    #!/usr/bin/env bash
    set -euo pipefail
    notebooks=( {{ fast_notebooks }} )
    uv run --locked --group dev --group notebook research-repo-tools notebooks execute "${notebooks[@]}"

# Export reproducible rank/prefix data with build-time source provenance.
[group('notebooks')]
diagnostic-plots-data: validate-ising-example

# Render original-chain ranks and prefix ESS efficiency from Rust exports.
[group('notebooks')]
diagnostic-plots: notebook-sync diagnostic-plots-data
    uv run --locked --group dev --group notebook research-repo-tools notebooks execute notebooks/diagnostic_plots.ipynb

# Tracked figures must use the example outputs and standard destination.
_check-figure-inputs:
    @if [[ -n "${MCMC_NOTEBOOK_OUTPUT_DIR+x}${MCMC_DIAGNOSTICS_PATH+x}${MCMC_TRACE_PATH+x}${MCMC_REPO_ROOT+x}" ]]; then echo "Unset notebook path overrides before regenerating tracked figures." >&2; exit 1; fi

# Regenerate the analysis guide's rank and ESS figures from the notebook.
[group('notebooks')]
diagnostic-plots-figures: _check-figure-inputs diagnostic-plots
    cp target/notebooks/diagnostics/rank_overlays.png docs/assets/diagnostic_rank_overlays.png
    cp target/notebooks/diagnostics/ess_efficiency.png docs/assets/diagnostic_ess_efficiency.png

# Execute the explicitly configured slow notebook set headlessly.
[group('notebooks')]
notebook-execute-slow:
    #!/usr/bin/env bash
    set -euo pipefail
    notebooks=( {{ slow_notebooks }} )
    if [ "${#notebooks[@]}" -eq 0 ]; then
        echo "No slow notebooks configured."
        exit 0
    fi
    just notebook-sync
    uv run --locked --group dev --group notebook research-repo-tools notebooks execute "${notebooks[@]}" --timeout 1800

# Regenerate the tracked Ising figure from the example trace and notebook.
[group('notebooks')]
notebook-ising-figure: _check-figure-inputs notebook-check
    cp target/notebooks/ising_energy_trace.png docs/assets/ising_energy_trace.png

# Validate source notebook structure and native notebook Python without execution.
[group('notebooks')]
notebook-lint: (_notebook-all 'lint')

# Synchronize notebook dependencies and register the project-local kernel.
[group('notebooks')]
notebook-sync:
    uv run --isolated --locked --managed-python --only-group tooling research-repo-tools notebooks sync

# Forward explicit shared performance operations.
[group('benchmarks and performance')]
[positional-arguments]
performance +args:
    {{ _run }} research-repo-tools performance "$@"

# Measure a clean tagged checkout and package its shared release baseline.
[group('benchmarks and performance')]
performance-baseline tag:
    {{ _run }} research-repo-tools performance baseline tooling/benchmark.toml {{ quote(tag) }} {{ quote("markov-chain-monte-carlo-" + tag + "-criterion-baseline.tar.gz") }}

# Only the exact v0.5.3 latest pointer selects the original build probe.
latest_run := justfile_directory() / "docs/performance/runs/latest.json"
latest_digest := if path_exists(latest_run) == "true" { sha256_file(latest_run) } else { "" }
active_report := "tooling/performance-report.toml"
retained_report := if latest_digest == "bcd3d5607b9a0eeb2ded59cd12ef82e2a9c9380886319317766ed76801fb3142" { "tooling/performance-report-v0.5.3.toml" } else { active_report }

# Verify the active report and its retained run inventory without measuring.
[group('validation')]
performance-check:
    uv run --locked --group dev research-repo-tools performance promote {{ retained_report }} --check

# Rebuild and promote the shared report from retained or explicitly saved evidence.
[group('benchmarks and performance')]
[positional-arguments]
performance-doc *args: sync
    uv run --locked --group dev research-repo-tools performance promote {{ if args =~ '^(--check|--preview)?$' { retained_report } else { active_report } }} "$@"

# Compare historical two-file GitHub Release assets without local benchmark runs.
[group('benchmarks and performance')]
[positional-arguments]
performance-github-assets *tags: sync
    uv run --locked --group dev research-repo-tools performance assets "$@" --order published --repository acgetchell/markov-chain-monte-carlo --asset-template 'markov-chain-monte-carlo-{tag}-criterion-baseline.tar.gz' --payload target/bench-reports/github-assets.comparison.json --manifest target/bench-reports/github-assets.evidence.json --report target/bench-reports/github-assets.md

# Compare the current tree with the latest stable published release locally.
[group('benchmarks and performance')]
performance-local: sync
    {{ _run }} research-repo-tools performance measure tooling/benchmark.toml --mode current-vs-latest --order published --allow-git-mutations --payload target/bench-reports/local.comparison.json --manifest target/bench-reports/local.evidence.json --report target/bench-reports/local.md

# Publish the README table, SVG, and pinned links from validated retained release evidence.
[group('benchmarks and performance')]
[positional-arguments]
performance-readme *args: sync
    uv run --locked --group dev research-repo-tools performance readme tooling/performance-release.toml "$@"

# Capture release identities and the reviewed measurement plan without measuring.
[group('benchmarks and performance')]
[positional-arguments]
performance-prepare *args: sync
    {{ _run }} research-repo-tools performance prepare tooling/performance-release.toml "$@"

# Measure the prepared pair and retain/promote its report; README is independent.
[group('benchmarks and performance')]
[positional-arguments]
performance-release *args:
    case "${1-}" in \
        '') if [[ ! -e target/bench-reports/preparation.json && ! -L target/bench-reports/preparation.json ]]; then \
                {{ _run }} research-repo-tools performance prepare tooling/performance-release.toml --fetch-tags --allow-git-mutations --release-intent --checkpoint target/bench-reports/release-checkpoint || exit $?; \
            fi; set -- tooling/performance-release.toml --release-intent --checkpoint target/bench-reports/release-checkpoint ;; \
        --resume) shift; set -- tooling/performance-release.toml --release-intent --checkpoint target/bench-reports/release-checkpoint --resume "$@" ;; \
    esac; {{ _run }} research-repo-tools performance release "$@"

# Verify the same clean default/all-feature package contract as main CI.
[group('release')]
publish-check: release-package

# Check all Python files and fixtures with the complete configured Ruff and Ty policy.
[group('validation')]
python-check: sync
    uv run --locked --no-sync --no-python-downloads research-repo-tools python check

# Apply configured Ruff fixes and formatting to all Python files and fixtures.
[group('validation')]
python-fix: sync
    uv run --locked --no-sync --no-python-downloads research-repo-tools python fix

# Type-check every discovered Python file and fixture with Ty.
[group('validation')]
python-typecheck: sync
    uv run --locked --no-sync --no-python-downloads research-repo-tools python typecheck

# Prepare drafts, retrieve original receipts, verify targets, or upload attachments.
[group('release')]
[positional-arguments]
release-assets +args:
    {{ release_uv }} run --locked --group dev research-repo-tools release assets "$@"

# Dispatch verification of the configured benchmark attachment.
[group('release')]
[positional-arguments]
release-benchmarks tag *args:
    {{ release_controller }} {{ release_tooling }}release workflow benchmarks "$@"

# Create or verify evidence; add --format summary for human-readable verification.
[group('release')]
[positional-arguments]
release-evidence *args:
    case "${1-}" in \
        '') {{ release_controller }} {{ release_tooling }}release evidence accept ;; \
        accept) {{ release_controller }} {{ release_tooling }}release evidence "$@" ;; \
        *) {{ release_uv }} run --locked --group dev research-repo-tools release evidence "$@" ;; \
    esac

# Compare the captured GitHub draft and changelog with the staged transfer.
[group('release')]
[positional-arguments]
release-inspect tag:
    {{ release_controller }} {{ release_tooling }}release workflow inspect "$1"

# Verify retained candidate evidence against the clean release commit.
[group('release')]
[positional-arguments]
release-preflight:
    {{ release_controller }} {{ release_tooling }}release workflow preflight
    just _release-readme-check

# Compare the MCMC README, CSV and SVG with the original acquisition on the final commit.
[private]
[script("uv", "run", "--isolated", "--locked", "--only-group", "tooling", "python", "-I")]
_release-readme-check:
    from pathlib import Path
    from research_repo_tools.performance_release import load_performance_release, load_readme_plan, parse_preparation
    from research_repo_tools.release_backup import acquisition_directory
    from research_repo_tools.release_metadata import read_package_info

    root = Path.cwd()
    settings = load_performance_release(root, "tooling/performance-release.toml")
    owner = acquisition_directory(root, settings.repository, "v" + read_package_info(root).version)
    preparation = parse_preparation((owner / "preparation.json").read_bytes())
    changed = load_readme_plan(root, settings, identities=preparation.identities).changed_paths
    if changed:
        raise SystemExit("Committed README publication differs: " + ", ".join(path.relative_to(root).as_posix() for path in changed))

# Publish the reviewed GitHub draft using its frozen full inventory.
[group('release')]
[positional-arguments]
release-publish tag *args:
    {{ release_controller }} {{ release_tooling }}release workflow publish "$@" --approve

# Recover the original failed published event using the reviewed Cargo candidate.
[group('release')]
[positional-arguments]
release-recover-event tag +args:
    {{ release_controller }} {{ release_tooling }}release workflow recover-event "$@"

# Check the configured package's exact registry version without uploading.
[group('release')]
[positional-arguments]
release-registry tag +args:
    {{ release_uv }} run --locked --group dev research-repo-tools release registry "$@"

# Compare the full draft inventory with the accepted files and freeze its digest.
[group('release')]
[positional-arguments]
release-review tag *args:
    {{ release_controller }} {{ release_tooling }}release workflow review "$@"

# Invoke a Just recipe under the reviewed exact uv, including from a mismatched shell.
[env("RRT_RELEASE_JUSTFILE", justfile())]
[env("RRT_RELEASE_PATH", env("PATH"))]
[env("RRT_RELEASE_UV", env("UV", ""))]
[env("RRT_RELEASE_UV_RUN_RECURSION_DEPTH", env("UV_RUN_RECURSION_DEPTH", ""))]
[env("RRT_RELEASE_VIRTUAL_ENV", env("VIRTUAL_ENV", ""))]
[group('release')]
[positional-arguments]
[script("uv", "run", "--no-config", "--no-project", "--isolated", "--python", ">=3.11,<4", "python", "-I")]
release-run +args:
    import os, re, subprocess, sys, tomllib
    with open("pyproject.toml", "rb") as manifest:
        tool = tomllib.load(manifest).get("tool")
    uv = tool.get("uv") if isinstance(tool, dict) else None
    pin = uv.get("required-version") if isinstance(uv, dict) else None
    if not isinstance(pin, str) or not re.fullmatch(r"==(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", pin):
        sys.exit("release-run requires [tool.uv].required-version = ==X.Y.Z")

    # The bootstrap interpreter is temporary. Restore the caller's resolver and controller identity.
    for key in ("PATH", "UV", "UV_RUN_RECURSION_DEPTH", "VIRTUAL_ENV"):
        original = os.environ.pop("RRT_RELEASE_" + key)
        if original:
            os.environ[key] = original
        else:
            os.environ.pop(key, None)
    selected = os.environ.pop("RRT_RELEASE_JUSTFILE")
    args = sys.argv[1:]
    if args[0] == "--exec-uv":
        if len(args) < 3:
            sys.exit("release-run --exec-uv requires an environment argument and a uv command")
        environment, *arguments = args[1:]
        if environment:
            os.environ["VIRTUAL_ENV"] = environment
        command = ["uv", *arguments]
    else:
        command = ["just", "--justfile", selected, *args]
    if subprocess.check_output(["uv", "--version"], text=True).split()[:2] != ["uv", pin[2:]]:
        command = ["uv", "tool", "run", "--no-config", "--isolated", "--from", "uv" + pin, "--", *command]
    sys.exit(subprocess.run(command).returncode)

# Stage or resume the authenticated release on its original draft.
[group('release')]
[positional-arguments]
release-stage *args:
    {{ release_controller }} {{ release_tooling }}release workflow stage "$@" --approve

# Inspect the retained records for this release commit.
[group('release')]
[positional-arguments]
release-status *args:
    {{ release_controller }} {{ release_tooling }}release workflow status "$@"

# Request the protected registry deployment or resume its existing run.
[group('release')]
[positional-arguments]
release-upload tag *args:
    {{ release_controller }} {{ release_tooling }}release workflow upload "$@" --approve

# Verify the exact published package against the reviewed assets.
[group('release')]
[positional-arguments]
release-verify tag *args:
    {{ release_controller }} {{ release_tooling }}release workflow verify "$@"

# Extract release notes from the root changelog or its archives
[group('release')]
release-notes tag:
    {{ rrt }} changelog notes {{ quote(tag) }}

# Verify clean default and all-feature packages and optionally retain their matching bytes.
[group('release')]
release-package directory="":
    {{ _run }} research-repo-tools validation cargo-package --package markov-chain-monte-carlo{{ if directory == "" { "" } else { " --output " + quote(directory) } }}

# Require matching final changelog, package and citation metadata.
[group('release')]
release-version-check:
    {{ rrt }} release check --final-release

# Review committed and local changes against the PR base with CodeRabbit.
[group('review')]
review base="origin/main":
    uv run --locked --group dev research-repo-tools review branch --base={{ quote(base) }}

# Review staged, unstaged, and new files without committed branch changes.
[group('review')]
review-uncommitted:
    uv run --locked --group dev research-repo-tools review uncommitted

# Run the network-dependent vulnerability and full-history secret gates.
[group('security')]
security: audit security-secrets

# Compare a proposed Gitleaks policy with the active policy on the same scan inputs.
[group('security')]
[positional-arguments]
security-check-exceptions candidate *args:
    uv run --locked --only-group tooling research-repo-tools security check-exceptions "$@"

# Summarize the retained redacted Gitleaks reports.
[group('security')]
[positional-arguments]
security-findings *args:
    uv run --locked --only-group tooling research-repo-tools security findings "$@"

# Scan all reachable Git history and current tracked/nonignored files with redacted reports.
[group('security')]
security-secrets:
    uv run --locked --only-group tooling research-repo-tools security secrets

# Repository-owned Semgrep rules for project-specific diagnostics.
# Git glob mode includes both direct and nested files; keep scope aligned with semgrep.yaml.
[group('validation')]
semgrep:
    {{ rrt }} semgrep scan \
        --include ':(glob)src/**/*.rs' --include ':(glob)tests/**/*.rs' \
        --include ':(glob)examples/**/*.rs' --include ':(glob)benches/**/*.rs' \
        --include ':(glob).github/workflows/**/*.yml' --include ':(glob).github/workflows/**/*.yaml' \
        --include ':(glob).github/actions/**/*.yml' --include ':(glob).github/actions/**/*.yaml' \
        --include ':(glob)github-actions/**/*.yml' --include ':(glob)github-actions/**/*.yaml' \
        --include AGENTS.md --include CONTRIBUTING.md --include README.md \
        --include ':(glob)docs/**/*.md' --include justfile --include ':(glob)tests/tooling/**/*.py' \
        --exclude 'tests/semgrep/**' --exclude 'docs/performance/**' --output target/security/semgrep

# Validate repository-owned Semgrep rules against annotated fixtures.
[group('validation')]
semgrep-test:
    {{ rrt }} semgrep check-fixtures

# Validate rule syntax with the locked scanner and Semgrep's rule-lint pack.
[group('validation')]
semgrep-validate:
    {{ rrt }} semgrep validate

# Install managed tools and verify system prerequisites.
[group('build and setup')]
setup: _ensure-jq
    uv run --locked --managed-python --only-group tooling research-repo-tools setup

# Preview a shared-package/Python migration outside the current environment.
[group('build and setup')]
[positional-arguments]
shared-python-plan version:
    uvx --no-config --isolated --managed-python --from "research-repo-tools==$1" research-repo-tools toolchain adopt --dry-run

# Adopt the selected shared package and its Python baseline, environment, and kernel.
[group('build and setup')]
[positional-arguments]
shared-python-update version:
    uvx --no-config --isolated --managed-python --from "research-repo-tools==$1" research-repo-tools toolchain adopt --apply

# Check repository spelling.
[group('validation')]
spell-check:
    {{ _run }} typos --config typos.toml --force-exclude .

# Synchronize the locked development environment with the declared toolchain.
[group('build and setup')]
sync:
    {{ _run }} uv sync --locked --managed-python --group dev

# Create a local annotated release tag after checking final metadata.
[group('release')]
[positional-arguments]
tag tag *args:
    {{ release_controller }} {{ release_tooling }}changelog tag "$@"

# Preview the release annotation without changing Git state.
[group('release')]
[positional-arguments]
tag-preview tag *args:
    {{ release_controller }} {{ release_tooling }}changelog tag "$@" --dry-run

# Focused local Rust buckets: unit tests plus rustdoc doctests.
[group('tests and coverage')]
test: test-unit test-doc

# Broad Rust correctness plus Python tooling tests.
[group('tests and coverage')]
test-all: test-rust test-python
    @echo "✅ All tests passed"

# Run rustdoc doctests.
[group('tests and coverage')]
test-doc:
    {{ _run }} cargo test --locked --all-features --doc --verbose

# Run integration tests across all public features.
[group('tests and coverage')]
test-integration:
    {{ _run }} cargo nextest run --locked --all-features --test '*' --verbose

# Run Python consumer integration tests.
[group('tests and coverage')]
test-python: sync
    {{ _run }} pytest -q

# Broad Rust test workflow; doctests remain a separate cargo-test bucket.
[group('tests and coverage')]
test-rust: test-rust-ci test-doc
    @echo "✅ Rust tests passed"

# Broad release-profile Rust CI bucket: lib unit and integration tests together.
[group('tests and coverage')]
test-rust-ci:
    {{ _run }} cargo nextest run --locked --release --profile ci --all-features --lib --tests --example ising_1d --verbose

# Focused library unit tests for changed-surface validation.
[group('tests and coverage')]
test-unit:
    {{ _run }} cargo nextest run --locked --lib --verbose

# Apply canonical TOML formatting.
[group('validation')]
toml-fix:
    {{ _run }} research-repo-tools files run --include '*.toml' -- taplo fmt

# Check tracked TOML formatting without modifying files.
[group('validation')]
toml-fmt-check:
    {{ _run }} research-repo-tools files run --include '*.toml' -- taplo fmt --check

# Lint tracked TOML files.
[group('validation')]
toml-lint:
    {{ _run }} research-repo-tools files run --include '*.toml' -- taplo lint

# Inspect declared tools without installing or synchronizing anything.
[group('build and setup')]
tools-check: _ensure-jq
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain check

# Preview obsolete shared tool installs; --apply removes them, --keep-root retains other consumers' pins.
[group('build and setup')]
[positional-arguments]
tools-clean *args:
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain clean "$@"

# Install or repair verified release binaries without rebuilding Cargo tools.
[group('build and setup')]
tools-sync-binaries:
    uv run --locked --no-sync --no-python-downloads python -I -X utf8 -m research_repo_tools toolchain sync-binaries

# Upgrade tools, then Cargo and Python dependencies.
[group('build and setup')]
update: update-tools update-dependencies
    @echo "✅ Repository dependencies and tools updated."

# Advance Cargo dependency requirements and lockfile entries.
[group('build and setup')]
update-cargo-dependencies:
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain run -- cargo upgrade --incompatible allow
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain run -- cargo update

# Upgrade declared Cargo tools and publish their verified TOML pins.
[group('build and setup')]
update-cargo-tools:
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain upgrade

# Advance Cargo and Python requirements and their lockfiles.
[group('build and setup')]
update-dependencies: update-cargo-dependencies update-python-dependencies

# Adopt newer compatible tooling, then refresh and sync the shared Python environment.
[group('build and setup')]
update-python-dependencies: _ensure-uv-stable
    uv run --isolated --locked --only-group tooling research-repo-tools deps update-python --all-projects --adopt-supplier tooling

# Upgrade uv and declared tools without repeating contributor setup.
[group('build and setup')]
update-tools: update-uv update-cargo-tools

# Upgrade uv through its installation owner and reconcile the exact project pin.
[group('build and setup')]
update-uv:
    uv run --no-config --no-sync --no-python-downloads research-repo-tools deps update-uv

# Update release metadata; optional date and predecessor arguments support offline preparation.
[group('release')]
[positional-arguments]
update-version tag *args:
    {{ rrt }} release update "$@"
    {{ _run }} cargo metadata --locked --format-version 1 --no-deps > /dev/null

# Validate the Ising example once while generating the notebook input trace.
# Validate example output (seeded, deterministic)
[group('tests and coverage')]
validate-examples: validate-ising-example (_run-examples 'tooling/examples.toml')

# Validate the Ising example output and produce its trace for notebook checks.
[group('tests and coverage')]
validate-ising-example: (_run-examples 'tooling/ising-example.toml')

# Validate tracked JSON files.
[group('validation')]
validate-json: _ensure-jq
    uv run --locked --group dev research-repo-tools files run --include '*.json' --batch-size 1 -- jq empty

# Check external step and reusable-workflow identities against one strict policy.
[group('validation')]
workflow-allowlist-check:
    uv run --locked --group dev research-repo-tools actions allowlist --policy .github/settings/actions-selected.json {{ actions_inputs }}

# YAML formatting check
[group('validation')]
yaml-check:
    {{ _run }} research-repo-tools files run --include '*.yml' --include '*.yaml' -- dprint check

# YAML formatting
[group('validation')]
yaml-fix:
    {{ _run }} research-repo-tools files run --include '*.yml' --include '*.yaml' -- dprint fmt

# GitHub Actions security analysis
[group('validation')]
[positional-arguments]
zizmor *args:
    uv run --locked --only-group tooling research-repo-tools zizmor check "$@" .github
