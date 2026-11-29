# Justfile for markov-chain-monte-carlo development workflow
# Install just: https://github.com/casey/just
# Usage: just <command> or just --list

# Use bash with strict error handling for all recipes
set shell := ["bash", "-euo", "pipefail", "-c"]

# Prepare native source receipts and registry inputs before release provenance checks.
release-dependency-builds:
    uv sync --locked --group dev
    uv run --locked --no-sync research-repo-tools toolchain run --tool cargo -- cargo fetch --locked
    uv run --locked --no-sync research-repo-tools toolchain run --tool cargo -- cargo fetch --locked --manifest-path benches/diagnostic_backends/Cargo.toml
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
release_rrt := "uv run --no-config --no-project --isolated --managed-python --exclude-newer 2026-11-27T20:53:45Z --with research-repo-tools==0.3.3 python -I -m research_repo_tools"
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

# Regenerate the analysis guide's rank and ESS figures from the notebook.
[group('notebooks')]
diagnostic-plots-figures: diagnostic-plots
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
notebook-ising-figure: notebook-check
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

# Verify the active report and its retained run inventory without measuring.
[group('validation')]
performance-check:
    uv run --locked --group dev research-repo-tools performance promote tooling/performance-report.toml --check

# Rebuild and promote the shared report from retained or explicitly saved evidence.
[group('benchmarks and performance')]
[positional-arguments]
performance-doc *args: sync
    uv run --locked --group dev research-repo-tools performance promote tooling/performance-report.toml "$@"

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
    uv run --locked --group dev research-repo-tools performance prepare tooling/performance-release.toml "$@"

# Acquire once under the original external owner; resume uses the same checkpoint.
[arg('owner', long='owner-directory')]
[group('benchmarks and performance')]
performance-release progress="human" cadence="300" checkpoint="target/bench-reports/release-checkpoint" mode="fresh" owner="": sync
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target/bench-reports/release-signal
    started=$(date +%s)
    trap 'status=$?; elapsed=$(($(date +%s) - started)); printf "performance-release: %s seconds; exit %s\n" "$elapsed" "$status" | tee target/bench-reports/release-signal/runtime.txt' EXIT
    args=(--checkpoint {{ quote(checkpoint) }}{{ if owner == "" { "" } else { " --owner-directory " + quote(owner) } }})
    case {{ quote(mode) }} in
        fresh)
            if [[ -e {{ quote(checkpoint) }} ]]; then
                echo "Checkpoint exists; use performance-resume or select a new checkpoint." >&2
                exit 2
            fi
            {{ _run }} research-repo-tools performance prepare tooling/performance-release.toml --fetch-tags --allow-git-mutations --release-intent
            ;;
        resume) args+=(--resume) ;;
        *) echo "mode must be fresh or resume" >&2; exit 2 ;;
    esac
    {{ _run }} python -I tooling/release_candidate.py acquire --progress {{ quote(progress) }} --progress-cadence {{ quote(cadence) }} "${args[@]}"

# Resume eligible missing work without repeating complete suite pairs.
[arg('owner', long='owner-directory')]
[group('benchmarks and performance')]
performance-resume checkpoint="target/bench-reports/release-checkpoint" progress="human" cadence="300" owner="": (performance-release progress cadence checkpoint "resume" owner)

# Retry original receipt capture independently of acquisition and report promotion.
[group('benchmarks and performance')]
[positional-arguments]
performance-capture owner *args:
    uv run --locked --no-sync python -I tooling/release_candidate.py capture "$@"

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

# Dispatch verification of the original complete staging receipt.
[group('release')]
release-benchmarks tag owner="" selection="reviewed": _ensure-jq
    #!/usr/bin/env bash
    set -euo pipefail
    tag={{ quote(tag) }}
    [[ "$tag" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] || { echo "A canonical stable tag is required." >&2; exit 2; }
    if [[ -n "${CANDIDATE_TRANSFER_FILE+x}" && ( -n {{ quote(owner) }} || {{ quote(selection) }} != reviewed ) ]]; then
        echo "Select the transfer file or the release owner and selection." >&2
        exit 2
    fi
    transfer="${CANDIDATE_TRANSFER_FILE-$(just --quiet _release-candidate record {{ quote(owner) }} --selection {{ quote(selection) }})}"
    [[ -f "$transfer" && -r "$transfer" ]] || { echo "The selected transfer must be a readable file." >&2; exit 2; }
    jq -e --arg tag "$tag" '.schema == "research-repo-tools/release-asset-batch/v1" and .state == "complete" and .target.repository == "acgetchell/markov-chain-monte-carlo" and .target.tag == $tag and .target.expected_title == $tag' -- "$transfer" >/dev/null
    digest=$(uv run --locked --no-sync --project {{ quote(justfile_directory()) }} python -I -c 'import hashlib, sys; print(hashlib.file_digest(sys.stdin.buffer, "sha256").hexdigest())' < "$transfer")
    gh workflow run release-benchmarks.yml --repo acgetchell/markov-chain-monte-carlo --ref "$tag" -f "tag=$tag" -F "candidate=@$transfer" -f "digest=$digest"

# Bind the original acquisition to clean HEAD and signed native/package evidence.
[group('release')]
release-evidence owner="" selection="reviewed": (_release-candidate "verify" owner "--selection" selection)

# Check the clean preparation commit against the original benchmark handoff before merge.
[group('release')]
release-preflight commit owner="": (_release-candidate "preflight" commit owner)

# Inspect retained release state and print the next command without advancing it.
[arg('checkpoint', long)]
[group('release')]
release-status owner="" selection="reviewed" checkpoint="target/bench-reports/release-checkpoint": (_release-candidate "status" owner "--selection" selection "--checkpoint" checkpoint)

# Run the released reference's local orchestration from an external supplier runtime.
[group('release')]
[positional-arguments]
[private]
[script("uv", "run", "--no-config", "--no-project", "--isolated", "--managed-python", "--exclude-newer", "2026-11-27T20:53:45Z", "--with", "research-repo-tools==0.3.3", "python", "-I")]
_release-candidate *args:
    import runpy
    from pathlib import Path
    from research_repo_tools.config import load
    from research_repo_tools.release_runtime import isolated_release_runtime
    root = Path.cwd().resolve()
    with isolated_release_runtime(load(root=root)):
        runpy.run_path(str(root / "tooling/release_candidate.py"), run_name="__main__")

# Derive the accepted archive offline from the retained original measurements.
[group('release')]
release-archive owner="" selection="reviewed": (_release-candidate "archive" owner "--selection" selection)

# Retrieve authenticated draft receipts or resume an original shared writer journal.
[group('release')]
[positional-arguments]
release-assets +args:
    {{ release_rrt }} release --isolated-runtime assets "$@"

# Stage the signed Cargo archive and the accepted benchmark evidence in one batch.
[group('release')]
release-stage owner="" run_id="" selection="reviewed": (_release-candidate "stage" owner "--selection" selection "--run-id" run_id)

# Stage the same captured draft from an independently reviewed recovery artifact.
[group('release')]
release-stage-recovered run_id artifact_id artifact_sha256 release_id owner="" selection="reviewed": (_release-candidate "stage" owner "--selection" selection "--recovery" run_id artifact_id artifact_sha256 release_id)

# Review the complete RRT staging receipt before GitHub publication.
[group('release')]
release-review tag owner="" selection="reviewed": (_release-candidate "review" tag owner "--selection" selection)

# Verify independent maintainer dispatch inputs without builds or acquisition.
[group('release')]
[positional-arguments]
release-receive destination *args:
    just _release-candidate receive "$@"

# Reproduce and verify the signed package under the same gates on both sides of approval.
[positional-arguments]
[private]
_registry-candidate work *approval:
    #!/usr/bin/env bash
    set -euo pipefail
    work=$1
    shift
    just release-dependency-builds
    just release-reproduce "$work/reproduced"
    just release-receive "$work/accepted-candidate" --published "$@" \
        --reproduced-archive "$work/reproduced/package/markov-chain-monte-carlo-${RELEASE_TAG#v}.crate" --tools "$work/reproduced/tools.json"

# Dispatch Cargo publication from the existing independently reviewed acceptance.
[group('release')]
release-upload tag owner="" selection="reviewed": (_release-candidate "upload" tag owner "--selection" selection)

# Native-only diagnostic; candidate reuse requires release-evidence.
[group('release')]
[positional-arguments]
[script("uv", "run", "--no-config", "--no-project", "--isolated", "--managed-python", "--exclude-newer", "2026-11-27T20:53:45Z", "--with", "research-repo-tools==0.3.3", "python", "-I")]
release-native-evidence *args:
    import sys
    import tempfile
    from pathlib import Path
    from research_repo_tools.cli import main
    from research_repo_tools.config import load
    from research_repo_tools.measurement import resolve_revision
    from research_repo_tools.release_metadata import read_package_info
    from research_repo_tools.release_runtime import isolated_release_runtime
    root = Path.cwd().resolve()
    with isolated_release_runtime(load(root=root)), tempfile.TemporaryDirectory(prefix="mcmc-native-evidence-") as temporary:
        sys.exit(main(["release", "evidence", "verify", "tooling/release-evidence.toml", "--checkout", str(root), "--commit", resolve_revision(root, "HEAD"), "--version", read_package_info(root).version, "--output", str(Path(temporary).resolve() / "selection.json"), *sys.argv[1:]]))

# Require the exact reviewed immutable release and shared publishing assertions.
[group('release')]
release-gate tag:
    {{ rrt }} release gate {{ quote(tag) }}

# Extract release notes from the root changelog or its archives
[group('release')]
release-notes tag:
    {{ rrt }} changelog notes {{ quote(tag) }}

# Verify clean default and all-feature packages and optionally retain their matching bytes.
[group('release')]
release-package directory="":
    {{ _run }} research-repo-tools validation cargo-package --package markov-chain-monte-carlo{{ if directory == "" { "" } else { " --output " + quote(directory) } }}

# Reproduce the Cargo archive and tool identities before obtaining registry credentials.
[group('release')]
release-reproduce directory:
    #!/usr/bin/env bash
    set -euo pipefail
    destination={{ quote(directory) }}
    mkdir "$destination"
    {{ rrt }} toolchain run --tool cargo -- cargo package --locked --package markov-chain-monte-carlo --no-verify --target-dir "$destination"
    cargo_identity=$({{ rrt }} toolchain run --tool cargo -- cargo --version)
    rustc_identity=$({{ rrt }} toolchain run --tool cargo -- rustc --version --verbose)
    jq -n --arg cargo "$cargo_identity" --arg rustc "$rustc_identity" '{cargo: $cargo, rustc: $rustc}' > "$destination/tools.json"

# Approve GitHub publication after rechecking the existing review and archive.
[group('release')]
release-publish tag owner="" selection="reviewed": (_release-candidate "publish" tag owner "--selection" selection)

# Require the stable GitHub Release/assets and exact published registry version.
[group('release')]
release-verify tag target="":
    {{ rrt }} release verify {{ quote(tag) }} --require-crate-asset --attempts 7 --interval 10{{ if target == "" { "" } else { " --target " + quote(target) } }}

# Observe immutable GitHub assets and the exact registry version without using the checkout.
[group('release')]
release-visibility tag target="":
    {{ release_rrt }} release visibility --repository acgetchell/markov-chain-monte-carlo --registry crates-io --package markov-chain-monte-carlo --required-asset {{ quote("markov-chain-monte-carlo-" + tag + "-criterion-baseline.tar.gz") }} --required-asset {{ quote("markov-chain-monte-carlo-" + replace_regex(tag, "^v", "") + ".crate") }} --attempts 7 --interval 10{{ if target == "" { "" } else { " --target " + quote(target) } }} -- {{ quote(tag) }}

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

# Create or explicitly replace a local annotated tag after full review (maintainer only).
[arg('commit', long)]
[arg('force', long, value='--force')]
[group('release')]
tag version owner="" selection="reviewed" commit="" force="": (_release-tag version owner selection commit force "")

# Preview the annotation for the reviewed commit without creating the tag.
[arg('commit', long)]
[arg('force', long, value='--force')]
[group('release')]
tag-preview version owner="" selection="reviewed" commit="" force="": (_release-tag version owner selection commit force "--dry-run")

[private]
_release-tag version owner selection commit force mode:
    #!/usr/bin/env bash
    set -euo pipefail
    commit={{ quote(commit) }}
    if [[ -z "$commit" ]]; then
        commit="$(git --no-pager rev-parse HEAD)"
    fi
    just _release-candidate reviewed {{ quote("--tag=" + version) }} {{ quote(owner) }} --selection {{ quote(selection) }} --commit "$commit"
    {{ rrt }} toolchain run --tool cargo -- research-repo-tools changelog tag {{ quote(version) }} --commit "$commit"{{ if force == "" { "" } else { " " + quote(force) } }}{{ if mode == "" { "" } else { " " + quote(mode) } }}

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
    {{ _run }} cargo nextest run --locked --release --profile ci --all-features --lib --tests --verbose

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
