# Contributing to markov-chain-monte-carlo

Thank you for your interest in contributing to the [**markov-chain-monte-carlo**][mcmc-lib] crate! This document is a practical guide for contributors. AI
agents and autonomous tooling should follow [`AGENTS.md`](AGENTS.md), which is the canonical rule set; this file mirrors the human-facing parts of those rules.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Environment Setup](#development-environment-setup)
- [Project Structure](#project-structure)
- [Development Workflow](#development-workflow)
- [Code Style and Standards](#code-style-and-standards)
- [Testing](#testing)
- [Documentation](#documentation)
- [Performance and Benchmarking](#performance-and-benchmarking)
- [Submitting Changes](#submitting-changes)
- [Types of Contributions](#types-of-contributions)
- [AI-Assisted Development](#ai-assisted-development)
- [Release Process](#release-process)
- [Getting Help](#getting-help)

## Code of Conduct

This project is governed by [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). The community is built on:

- **Respectful collaboration** in scientific computing and statistics
- **Inclusive participation** regardless of background or experience level
- **Excellence in numerical correctness** and idiomatic Rust
- **Open knowledge sharing** about MCMC, Metropolis–Hastings, and proposal design

## Getting Started

### Prerequisites

Before you begin, ensure you have:

1. **Git, Bash, and POSIX sh**, plus a native compiler/linker (Xcode Command Line Tools on macOS, a C/C++ toolchain on Linux, or Visual Studio C++ Build Tools
   on Windows).
2. **uv**, at the exact version declared in `[tool.uv].required-version` in [pyproject.toml](pyproject.toml). Install it through its owning package manager or
   the [official installer][uv].
3. **jq**, installed through your system package manager.

Windows needs Git for Windows' `bin` directory, containing `bash.exe` and `sh.exe`, on PATH.

### Quick Start

1. **Fork and clone** the repository:

   ```bash
   git clone https://github.com/yourusername/markov-chain-monte-carlo.git
   cd markov-chain-monte-carlo
   ```

2. **Setup the development environment** (installs repository-managed tools and verifies system prerequisites — see
   [Development Environment Setup](#development-environment-setup) for what gets installed or checked):

   ```bash
   uv run --locked --managed-python --only-group tooling research-repo-tools setup
   ```

   Run bare `just` to list every public recipe with its arguments and description.

3. **Run tests**:

   ```bash
   just test            # Focused unit + doc tests (fast)
   just test-all        # Broad release Rust + doc + Python tooling tests
   ```

4. **Try the examples**:

   ```bash
   just examples        # Runs all examples, including additive-target and delayed-telemetry workflows
   ```

5. **Run benchmarks** (optional):

   ```bash
   just bench-compile   # Compile Criterion benchmarks without measuring
   just bench           # Run Criterion benchmarks
   ```

6. **Code-quality checks**:

   ```bash
   just check           # Run all non-mutating linters / validators
   just ci              # Full local CI simulation (mirrors .github/workflows/ci.yml)
   just fix             # Apply formatters / auto-fixes (mutating)
   ```

## Development Environment Setup

### Declarations and installation

The published `research-repo-tools==0.3.8` package owns setup and checked execution. It installs the declared Python, Rust 1.101.0 components/targets, and Cargo
tools in isolated managed locations. It supplies Just through its pinned `rust-just` dependency, installs a persistent user command with uv, and configures
shell PATH. Open a new terminal if setup reports a PATH change.

Hosted CI runs repository configuration, documentation and source-policy checks
once on Linux through `just ci-repository-tooling`. Each native Linux, macOS and
Windows job runs `just ci-native`, retaining Python tests, notebooks, Rust tests,
Clippy, docs, doctests, examples and benchmark compilation. Local `just ci`
continues to run the complete gate. Main-push CI also packages clean source and
signs its validation receipt; `just release-evidence` verifies that receipt
before tagging. See [the release procedure](docs/RELEASING.md).

| Declaration | Authority |
| --- | --- |
| uv | `[tool.uv].required-version` in `pyproject.toml` |
| Python | Installed shared baseline; `.python-version` and `project.requires-python` are checked mirrors |
| Rust compiler and crate MSRV | RRT's Rust channel, mirrored in `rust-toolchain.toml`, both Cargo manifests and `clippy.toml` |
| Rust components and targets, including coverage tools | `rust-toolchain.toml` |
| Cargo tools | `[tool.research-repo-tools.toolchain.cargo]` in `pyproject.toml` |
| Release binaries (dprint, rumdl, Gitleaks, OSV-Scanner) | `[tool.research-repo-tools.toolchain.binaries]` in `pyproject.toml` |
| Python tools and shared package | Dependency groups and `uv.lock` |

After initial setup, run `just setup` again when declarations change, or `just tools-check` for a read-only inventory. Setup does not upgrade declared versions.
Managed Rust/Cargo installations live under `~/.cache/research-repo-tools`; set an absolute `RESEARCH_REPO_TOOLS_HOME` to choose another location. Prefer a
short path on Windows. Normal recipes select the checked tool paths through `toolchain run`.

For an exact RRT upgrade, align Clippy's MSRV with the selected compiler and run `just shared-python-plan VERSION`. Review both Cargo minimums,
the Python and Rust toolchains, the isolated signer and the reusable Dependabot workflow. Run `just shared-python-update VERSION PLAN_ID`
with the ID from that preview, then align `dependency-sources.toml` with the exact pin. See the
[adoption checklist](docs/dev/DEVELOPING.md#adopt-a-shared-tooling-release) for automatic selection and verification.

The Python 3.15 dev group requests RRT's `semgrep` extra. The root `pyproject.toml` requires a native wheel and `uv.lock` selects the exact scanner.
Use `just semgrep-validate` after editing rules. `just update-python-dependencies`, security scans and Dependabot use the shared lockfile. RRT handles
the Linux stack-limit workaround required by Semgrep on Python 3.15. Local and SARIF validation use the same `just semgrep` recipe.

Git, Bash/sh, the native compiler/linker, uv, and jq remain external prerequisites. Release discovery/publication additionally needs an authenticated
[GitHub CLI](https://cli.github.com/). CodeRabbit has separate opt-in installation and authentication.

CI uses the same declarations through `.github/actions/setup-toolchain`, with OS/architecture-specific caches, including both SARIF converters. See
[the migration record](docs/dev/shared-maintenance-migration.md) for ownership and validation.

Dependabot approvals and native auto-merge use the shared SHA-pinned GitHub workflow with `GITHUB_TOKEN`.
See [Dependabot automation](docs/dev/DEVELOPING.md#dependabot-automation) for repository settings, required checks, and personal-token retirement.

Run `just audit` for the shared OSV dependency scan, or `just security` to include the Gitleaks secret scan. These separate security workflows run on PRs,
pushes to `main`, and weekly;
the README badges link to their results. OSV requires network access, and Gitleaks requires a complete Git checkout. Both retain JSON/SARIF reports under
`target/security`, with secret findings redacted. See [dependency and secret scanning](docs/dev/DEVELOPING.md#dependency-and-secret-scanning) for scope.

## Project Structure

This crate is a single Rust library (no `src/main.rs`). The detailed file/module map lives in [`docs/code_organization.md`](docs/code_organization.md); use it
when asking, "I'm adding a new function/type/trait, which file owns it?"

At a high level:

- `src/` contains the public library modules and the canonical crate-level `//!` documentation.
- `examples/` contains complete runnable workflows.
- `tests/` and `benches/` contain integration validation and Criterion benchmarks.
- `docs/` contains topic guides such as scientific scope, proposal validation, roadmap, release, and Rust tooling notes.
- `tooling/` contains declarative workload, release-evidence, and example policies. Shared tooling owns reusable execution and publication.
- `tests/tooling/` contains consumer integration and scientific checks. Python dependencies use a non-package uv project; there are no local console scripts.
- See the [shared changelog pilot](docs/dev/shared-changelog-pilot.md) for migration status, ownership, and package upgrades.
- Root configuration files (`justfile`, `Cargo.toml`, `rust-toolchain.toml`, `semgrep.yaml`, `dprint.json`, `typos.toml`) define automation, build
  metadata, validation, formatting, and release behavior.

This file (`CONTRIBUTING.md`) covers contributor workflow and tooling. [`docs/code_organization.md`](docs/code_organization.md) covers the narrower
architectural placement question.

## Development Workflow

### Just Command Runner

This project uses [Just] as the primary task automation tool. The justfile defines every dev workflow.
Run bare `just` (equivalent to `just --list`) for the complete grouped recipe reference, including arguments and descriptions.
Help is generated from the documented recipes, which are kept in lexicographic source order.

**Essential Just commands:**

```bash
just setup           # Install managed tools / verify system prerequisites
just update          # Update dependencies, managed Cargo tools, and tool pins
just check           # Run linters / validators (non-mutating)
just ci              # Full local CI simulation (mirrors .github/workflows/ci.yml)
just fix             # Apply formatters / auto-fixes (mutating)
just test            # Focused unit + doc tests (fast)
just test-rust       # Broad release Rust tests + doctests
just test-all        # Broad Rust + Python tooling tests
just examples        # Run all examples
just bench           # Run Criterion benchmarks
just bench-compile   # Compile benchmarks without measuring
just changelog      # Regenerate CHANGELOG.md from git history
just clean --dry-run # Preview RRT cleanup. Omit --dry-run to apply and prune the shared uv cache
just clean-build     # Remove Cargo build artifacts
```

`just update` first upgrades uv through its installation owner (supported standalone or Homebrew installations) and reconciles its exact pin. It then upgrades
declared Cargo tools and release binaries, then updates Cargo and Python dependencies. Candidate pins are published only after every new tool installs and
verifies successfully. Setup remains explicit when declarations change. Unsupported uv installation owners receive manual update guidance.
dprint and rumdl use checksum-verified release binaries. `just tools-sync-binaries` installs or repairs
those declared binaries without rebuilding Cargo tools. The pinned `research-repo-tools[python-tools]` extra owns Ruff, Ty, and pytest versions through
`inherit-python-tools`; their direct dev requirements stay unversioned. Adopt a newer shared package to advance these tools together.

Use `just update-tools`, `just update-dependencies`, `just update-cargo-tools`, or `just update-python-dependencies` for narrower updates. Python updates can
adopt a newer compatible exact RRT pin and source selection, refresh the full lock, and synchronize dev. Review the changed manifests, locks, and declarations
before committing. If RRT advanced, complete the [adoption checklist](docs/dev/DEVELOPING.md#adopt-a-shared-tooling-release). Upgrading user-level uv also
affects other checkouts with exact uv pins.

### Typical Development Cycle

For an optional local CodeRabbit review, use `just review [base]` for branch changes plus local edits (default base: `origin/main`), or
`just review-uncommitted` for only staged, unstaged, and new files. CodeRabbit is separate from `just check` and `just ci`, requires its separately installed
and authenticated CLI, and agents invoke it only when explicitly requested. See [local CodeRabbit review](docs/dev/DEVELOPING.md#local-coderabbit-review) for
scope and follow-up guidance. The default base must match the live remote; a stale ref stops review with fetch instructions.

1. **Start a feature/fix branch.** Prefer `{type}/{issue}-descriptor`, e.g. `fix/307-acceptance-rate`, `feat/315-thinning-helpers`, `doc/329-citation-notes`:

   ```bash
   git checkout -b feat/your-feature
   ```

2. **Iterate with the smallest changed-surface validator.** Run `just check` before applying formatter fixes:

   ```bash
   # edit code and docs
   just test-unit       # library unit-test changes
   just test-doc        # doctest-only changes
   just test-integration # one integration-test crate or the integration bucket
   just notebook-lint   # notebook or notebook-checker changes
   just fix             # apply formatters
   ```

3. **Compose each relevant focused bucket once for final non-core changes.** For core Rust changes or a GitHub-equivalent
   local run, use the full gate, which already includes those checks:

   ```bash
   just ci              # flat GitHub-equivalent validation union
   ```

4. **Submit:**

   ```bash
   git commit           # see commit-message rules below
   git push origin feat/your-feature
   # open a pull request
   ```

## Code Style and Standards

### Rust Code Style

- **Edition**: Rust 2024
- **MSRV**: 1.101.0 (pinned in `rust-toolchain.toml`)
- **Formatting**: `cargo fmt --all` (configured in `rustfmt.toml`)
- **Linting**: strict clippy with warnings as errors

### Python Tooling Style

- Keep Python helpers and tests portable across Linux, macOS, and Windows. Use `pathlib`, avoid platform-reserved fixture names, compare paths using native
  `Path` values or normalized relative POSIX text as appropriate, and sort filesystem-derived output with explicit platform-neutral keys.

### Linting Configuration

The fast `just clippy` recipe checks the core library surface used by `just check`:

```bash
CARGO_BUILD_WARNINGS=deny cargo clippy --locked --workspace --all-features --lib -- -W clippy::pedantic -W clippy::nursery -W clippy::cargo -A clippy::multiple_crate_versions
```

Cargo owns the warning-as-error policy so changing the policy does not invalidate compiled artifacts. The explicit `-W` flags remain because they enable
Clippy lint groups; `CARGO_BUILD_WARNINGS=deny` changes the severity of enabled lints but does not select those groups. The crate forbids `unsafe_code` and
warns on `missing_docs`; broken intra-doc links are denied. The full `just ci` gate uses `just clippy-all-targets` to match the GitHub Clippy SARIF workflow.
Focused test, example, and benchmark validators still provide execution or compile-contract evidence because ordinary compilation does not execute Clippy
lints.

### API Style

- **Prefer borrowed APIs by default.** Take references (`&T`, `&mut T`, `&[T]`) and return borrowed views when possible. Take ownership or return `Vec` only
  when required.
- **Log-space numerics.** Targets and proposal ratios cross the API boundary as `f64` log weights. `NaN` and `+∞` are explicit error conditions
  ([`McmcError`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/enum.McmcError.html)); `-∞` is a legal "impossible state" marker.
- **Defined floating-point semantics.** The five `f64::algebraic_{add,sub,mul,div,rem}` methods are forbidden throughout repository-owned Rust because their
  unspecified transformations can change precision, non-finite and signed-zero behavior, acceptance decisions, and reproducibility. Ordinary IEEE-754
  arithmetic and deliberate `f64::mul_add` use remain allowed. Any other relaxed or fast-math facility requires a separate tracked scientific review.
- **Fused multiply-add by default.** Prefer `f64::mul_add` for multiply-add/subtract expressions and ordinary product accumulation when the mathematical
  contract permits one rounding. Keep separate operations where intermediate rounding is required, including compensated summation and independent
  unfused test oracles. Validate numerical changes against independent references; measure before claiming a speedup.
- **Rollback safety.** `ProposalMut::propose_mut` must pair with `undo` so that a rejected mutation leaves state observably unchanged. `DelayedProposal::commit`
  errors are reserved for genuinely exceptional failures applying an already-accepted concrete move.
- **Detailed balance.** New proposal kinds should ship with a `verify_detailed_balance*` test for representative discrete transitions.

### Project-Specific Semgrep Rules

The repo enforces some project conventions via Semgrep (`semgrep.yaml`). They cover things like avoiding `stdio` diagnostics in `src/`, banning `Box<dyn Error>`
in `src/`/examples/benches/doctests, banning `unwrap()`/`expect()` in doctests/examples/benches (prefer `?` and concrete errors, or a benches fixture helper),
requiring `expect()` reasons, forbidding unwrap-default-on-non-finite, and rejecting `f64::algebraic_*` operations while preserving `mul_add`. Run them with
`just semgrep` and `just semgrep-test`.

## Testing

### Test Categories

- **Library tests** — inline `#[cfg(test)] mod tests` in each source file:

  ```bash
  just test-unit
  ```

- **Doctests** — examples in `///` and `//!` doc comments:

  ```bash
  just test-doc
  ```

- **Integration tests** — `tests/` directory:

  ```bash
  just test-integration
  ```

- **Python consumer tests** — `pytest` over `tests/tooling/`:

  ```bash
  just test-python
  ```

- **Benchmark compilation** (no measurement):

  ```bash
  cargo bench --no-run
  ```

- **Broad Rust CI tests** — all-feature library unit and integration tests share one optimized build, while doctests remain separate:

  ```bash
  just test-rust-ci
  just test-doc
  ```

- **Notebooks** — validate JSON, stable cells, output hygiene, cell compilation, Ruff formatting/linting, and Ty before headless execution:

  ```bash
  just notebook-lint
  just notebook-check
  just notebook-check-slow       # only explicitly configured heavy notebooks
  just notebook-clear-outputs-all # mutating cleanup before committing
  ```

  Executed notebooks and runtime caches are written under `target/notebooks/`; source notebooks are never overwritten by validation.

`just test` runs focused library tests through nextest plus rustdoc doctests through `cargo test --doc`; `just test-all` runs the broad release-profile Rust
test bucket, rustdoc doctests, and Python tooling tests.

### Property-Based Tests

For numerical/statistical invariants, use [proptest](https://docs.rs/proptest/) (already a dev-dependency). Put property-based Rust tests in integration
files named `tests/proptest_*.rs`; keep `src` unit tests focused on deterministic local behavior unless a private helper cannot be reached otherwise. Seed
RNGs explicitly so failing cases reproduce.

### Test Conventions

- Use deterministic seeds (`StdRng::seed_from_u64(...)`) for randomized tests.
- Keep individual unit tests under ~1 second.
- For detailed-balance diagnostics, exercise both the per-transition and batch helpers.
- Doctests are part of the API contract — when you change behavior, update the doctest, don't `,no_run`/`,ignore` it away.

## Documentation

This crate carries a layered documentation set: a README landing page that is included at the top of docs.rs, a long-form `//!` block appended below it on
docs.rs, per-topic docs under `docs/`, and academic references in `REFERENCES.md`.

### Documentation Layout

`src/lib.rs` includes the README during rustdoc builds:

```rust
#![cfg_attr(any(doc, doctest), doc = include_str!("../README.md"))]
```

Rules:

- Edit `README.md` directly for the public landing page: badges, pitch/status, install snippet, MSRV, Cargo features, minimal quick start, API-choice guide,
  examples, docs, contributing, citation, and ecosystem links.
- Keep README code examples valid as doctests. The README is included during `cargo test --doc`.
- Keep `src/lib.rs //!` focused on programming-contract material that should appear below the README on docs.rs: API semantics, numerical behavior, proposal
  responsibilities, checkpoint behavior, detailed-balance diagnostics, and streaming statistics.
- Avoid duplicating long-form content between README and `src/lib.rs //!`. Short orientation overlap is fine; scientific scope belongs in `docs/`, API behavior
  belongs in `src/lib.rs //!`, and landing-page prose belongs in README.

For the full agent-facing rule set, see the `## Documentation generation` section of [`AGENTS.md`](AGENTS.md).
The [documentation ownership and filename policy](docs/code_organization.md#documentation-ownership-and-names) covers Contents navigation, early API/scope
guidance, method ordering, stable citation identifiers, and task-guide names.

### Other Documentation Standards

- **Public APIs**: every public function, struct, trait, and module needs a `///` (or `//!` for modules) doc comment. The crate has `missing_docs = "warn"`.
- **Worked examples**: include a runnable doctest for non-trivial public items.
- **Mathematical context**: explain the statistical / numerical meaning of values, especially log-space conventions and where `NaN` / `±∞` are meaningful.
- **References**: when adding a new method or paper, add an entry to [`REFERENCES.md`](REFERENCES.md) and cite it from the relevant doc.

### Generating Docs Locally

```bash
just doc                                   # cargo doc --all-features --no-deps --document-private-items
RUSTDOCFLAGS="-D warnings" cargo doc       # fail on rustdoc warnings
```

### Per-topic docs

Long-form discussion lives under `docs/`. Update these alongside code changes that affect them.

- [`docs/code_organization.md`](docs/code_organization.md) — per-module "where does new code go?" guidance for `src/*.rs`
- [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) — local regression checks, release comparisons, durable assets, and report promotion
- [`docs/reviewer_guide.md`](docs/reviewer_guide.md) — short reading path for scientific and engineering reviewers
- [`docs/scientific_basis.md`](docs/scientific_basis.md) — Metropolis–Hastings contract and scope discussion that expands the README scientific-basis summary
- [`docs/VALIDATING_PROPOSALS.md`](docs/VALIDATING_PROPOSALS.md) — proposal-author testing patterns and `verify_detailed_balance*` usage
- [`docs/ANALYZING_CHAINS.md`](docs/ANALYZING_CHAINS.md) — scalar diagnostics, trace selection, and notebook/export workflow
- [`docs/roadmap.md`](docs/roadmap.md) — planned feature work
- [`docs/dev/DEVELOPING.md`](docs/dev/DEVELOPING.md) — Rust toolchain notes and tooling deep-dive
- [`docs/RELEASING.md`](docs/RELEASING.md) — release procedure

## Performance and Benchmarking

Benchmarks live in [`benches/`](benches/) and use [Criterion](https://docs.rs/criterion).

```bash
just bench                  # run the fixed-seed stepping benchmark suite
just bench-latest-vs-last   # rerun and compare with the saved local baseline
just performance-local      # compare the current tree with the latest stable release
just performance-prepare    # infer release identities without measuring
just performance-doc   # rebuild the curated report from saved release measurements
just performance-readme    # publish the README table and SVG from retained evidence
just bench-compile          # compile benchmark harness without measuring
cargo bench --bench stepping <filter>   # run a subset
```

Use `just bench-save-baseline last` before the first `bench-latest-vs-last` run. Historical timings are available in the
[v0.5.2 archive](https://github.com/acgetchell/markov-chain-monte-carlo/tree/v0.5.2/docs/performance/v1).
For release preparation, `just performance-prepare` selects the release, `just performance-release` retains complete evidence under `docs/performance/runs/`,
and `just performance-doc` reproduces `docs/performance/current.md`. `just performance-readme` uses the independently reviewed
`tooling/performance-publication.toml` selection and preparation identities. `just performance-github-assets CURRENT BASELINE` compares historical two-file
release assets. See [GitHub Release Assets](docs/BENCHMARKING.md#github-release-assets) for complete candidate archive inspection and comparison limits.

Performance guidelines:

- profile before optimizing
- prefer borrowed APIs and streaming accumulators (`OnlineStats` uses constant memory; `BinningAnalysis` uses logarithmic memory) for hot loops
- avoid intermediate `Vec` allocations in step / observe paths
- be honest about what hot-path work crosses the API boundary as log weights vs. internal exact arithmetic

Coverage:

The declared `llvm-tools-preview` component supplies coverage tools through shared setup locally and in Codecov CI.

```bash
just coverage        # local HTML report (target/llvm-cov/html/index.html)
just coverage-ci     # cobertura.xml for CI
```

## Submitting Changes

### Pull Request Process

1. Fork and create a feature branch (`{type}/{issue}-descriptor`).
2. Make changes following the coding standards above.
3. Add tests for new functionality.
4. Run `just check` (or `just ci` for the full local simulation).
5. Update relevant `docs/*.md` and add to `REFERENCES.md` if you introduced a new method/paper.
6. Open a pull request with a descriptive title and body.

### Commit Messages

Commit subjects and bodies feed `CHANGELOG.md` through `git-cliff`. Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>: <summary>

Optional body explaining the change in plain prose.

- specific change
- another specific change

Refs: #123
```

Valid `<type>` values:

- `feat` — Added (new feature)
- `fix` — Fixed (bug fix)
- `perf` — Performance
- `docs` — Documentation
- `refactor` / `test` / `style` — Changed
- `build` / `chore` / `ci` — Maintenance

Breaking changes use bang notation (`feat!: remove deprecated API`) or a `BREAKING CHANGE:` footer trailer so `git-cliff` detects them.

Avoid Markdown headings (`#` through `###`) in the body — they conflict with changelog section headings. Use plain labels like `Refs:` or `Migration:` instead.

Do not include test commands, validation results, or `Tests:` sections in commit messages unless explicitly requested. Put validation summaries in PR
descriptions or review notes instead.

### Pull Request Checklist

- [ ] Tests pass (`just test-all`)
- [ ] Code is formatted (`cargo fmt`)
- [ ] No clippy warnings (`just clippy`)
- [ ] Doctests pass (`cargo test --doc`)
- [ ] Relevant `docs/*.md` updated
- [ ] No long-form API/contract content duplicated between the README and `src/lib.rs //!`; short landing-summary overlap is fine
- [ ] `just check` passes (`fmt-check`, `clippy`, `python-check`, `notebook-lint`, `validate-json`, `yaml-check`, `action-lint`, `actions-check`,
      `workflow-allowlist-check`, `zizmor`, `justfile-fmt-check`, `toml-fmt-check`, `toml-lint`, `markdown-check`, `spell-check`, `changelog-check`,
      `release-version-check`, `performance-check`, `semgrep`, `semgrep-test`). See the [lint subset](docs/dev/DEVELOPING.md#validation).
- [ ] `just security` passes (OSV dependency audit and Gitleaks secret scan); resolve all findings before submitting the PR
- [ ] Commit message follows the Conventional Commits format above

## Types of Contributions

### Bug Reports

- File an issue on GitHub
- Provide a minimal reproduction, ideally as a failing test or doctest
- Include relevant numerical context (state size, seed, dimensions, etc.)

### Feature Requests

- Open a discussion or issue first for non-trivial features
- Describe the use case and the proposed API surface
- Consider whether it belongs in this crate (sampling) or in a sibling crate (`delaunay`, `causal-triangulations`)

### Code Contributions

- Start with a focused PR (one feature or one fix)
- Add tests, including detailed-balance checks for new proposal kinds
- Document the numerical/statistical contract (log-space conventions, when `NaN`/`±∞` is rejected, what rollback guarantees hold)

### Documentation Contributions

- Fix typos and improve clarity
- Add worked examples to `///` or `//!` doc comments
- Improve `docs/*.md` topic guides
- Add references to [`REFERENCES.md`](REFERENCES.md) and cite them from the relevant docs

## AI-Assisted Development

This repository contains an [`AGENTS.md`](AGENTS.md) file, which defines the canonical rules and invariants for AI coding assistants and autonomous agents
working on this codebase.

AI tools, including ChatGPT, Claude, CodeRabbit, and Codex, are expected to read and follow `AGENTS.md` when proposing or applying changes.

Portions of this library were developed with the assistance of these tools:

- [ChatGPT](https://openai.com/chatgpt)
- [Claude](https://www.anthropic.com/claude)
- [CodeRabbit](https://coderabbit.ai/)
- [Codex](https://openai.com/codex)

All AI-assisted work must be reviewed and validated by a human maintainer before it is merged.

For full tool citation metadata, see the [AI-assisted development tools](REFERENCES.md#ai-assisted-development-tools) section of
[`REFERENCES.md`](REFERENCES.md).

## Release Process

The full release procedure lives in [`docs/RELEASING.md`](docs/RELEASING.md). Highlights:

1. Run `just update`; review, validate, and land dependency/tool upgrades separately before preparing the release PR.
2. Set `TAG` and run `just update-version "$TAG"`, then `just changelog-release "$TAG"` using the prepared citation date and committed history.
3. Run `just release-dependency-builds` and `just performance-release`. Review both trials against the predeclared selection, then preview and publish
   the [README performance table and assets](docs/BENCHMARKING.md#release-preparation-and-readme-publication) with `just performance-readme`.
4. Review the candidate, run `just release-version-check`, and commit the reviewed files. On the clean preparation commit, run
   `just release-preflight` and `just publish-check`, followed by `just security`, `just ci`, and `just review origin/main`.
5. Push the reviewed branch and open the release PR. After merge, sync `main` and verify the trusted CI run for the exact release commit.
   Run `just release-evidence` before `just tag "$TAG"`. Inspect the annotated tag and push it.
6. [Verify the original draft](docs/RELEASING.md#23-verify-the-original-draft). Follow the guide's backup procedure for each handoff.
   Run `just release-stage` and `just release-benchmarks "$TAG"`. Wait for `verify` and `confirm-draft` to pass in the same authorized attempt.
7. Inspect the draft and all four assets, record acceptance with `just release-review "$TAG"`, then run `just release-publish "$TAG"`.
   Preserve the original publication receipt before `just release-upload "$TAG"`. Approve the crates.io deployment and run `just release-verify "$TAG"`.
   Complete the downstream and Zenodo checks before deleting the release branch.

Doc-only changes still require a version bump on crates.io, so prefer to land documentation updates **before** publishing.

Breaking API changes and MSRV bumps are allowed in any release up to and including v1.0.0, including patch releases. The release number during this
pre-stability period reflects project scope. Mark breaking changes with a bang after the commit type (for example, `fix!`) or a `BREAKING CHANGE:` trailer.

After v1.0.0, this project follows [Semantic Versioning](https://semver.org/):

- **MAJOR**: breaking API changes (also flagged by `feat!`/`BREAKING CHANGE:` in commit messages)
- **MINOR**: new features (backwards compatible)
- **PATCH**: bug fixes and improvements

## Getting Help

- **GitHub Issues** — bug reports and feature requests
- **GitHub Discussions** — general questions and design discussion
- **`docs/`** — topic guides
- **`REFERENCES.md`** — academic references and AI-assisted-development tool citations
- **`AGENTS.md`** — canonical rules for AI assistants (mirrors a subset here)
- **`just`** — all public recipes, arguments, and descriptions

For mathematical / statistical questions about the underlying algorithms (Metropolis–Hastings, detailed balance, autocorrelation analysis), see the references
cited from [`docs/scientific_basis.md`](docs/scientific_basis.md) and [`REFERENCES.md`](REFERENCES.md).

---

Thank you for contributing!

[mcmc-lib]: https://github.com/acgetchell/markov-chain-monte-carlo
[Just]: https://github.com/casey/just
[uv]: https://docs.astral.sh/uv/
