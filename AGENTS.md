# AGENTS.md

Essential guidance for AI assistants working in this repository.

## Priorities

When making changes in this repo, prioritize (in order):

- Correctness
- Speed
- Coverage (but keep the code idiomatic Rust)

## Core Rules

- **Scientific correctness is the acceptance criterion.** Passing tests alone do not establish mathematical or statistical validity. When a legitimate
  regression test fails, agents MUST correct the production code while preserving the original input and intended behavior. Never weaken assertions,
  substitute easier fixtures, reduce coverage, skip the test, or replace expected success with accepted failure merely to obtain a green run. Change a
  test's contract only when independent evidence demonstrates that its mathematics, fixture, or expectation is wrong; explain that evidence and preserve
  meaningful regression coverage. Typed errors and rollback are required safeguards, not substitutes for supported successful behavior.

### Git Operations

- **Mutate version-control state only with explicit user approval.** Keep branch creation, staging, commits, pushes, tags, and other ref/index changes
  within the approved scope. Approval may cover multiple named operations for a task and remains valid for that task; do not ask again unless the scope
  changes. Once approved, perform the authorized operations. Without approval, suggest commands for the user to run manually.
- **ALLOWED**: Run read-only git commands (e.g. `git --no-pager status`, `git --no-pager diff`, `git --no-pager log`, `git --no-pager show`,
  `git --no-pager blame`) to inspect changes/history
- **ALWAYS** use `git --no-pager` when reading git output
- When suggesting branch names, prefer `{type}/{issue}-descriptor-or-two`, e.g. `fix/307-acceptance-rate`, `ci/312-rust-tooling`, or `doc/329-citation-notes`.
  If an environment requires an owner/tool prefix, keep this structure after the prefix, e.g. `codex/ci/312-rust-tooling`.

### Commit Message Generation

When generating commit messages:

1. Run `git --no-pager diff --cached --stat`
2. Use conventional commits: `<type>: <summary>`
3. Valid types: `feat`, `fix`, `refactor`, `perf`, `docs`, `test`, `chore`, `style`, `ci`, `build`
4. Include bullet-point body describing key changes
5. Do not include test commands, validation results, or `Tests:` sections unless the user explicitly asks for them
6. Unless committing is explicitly authorized, present inside a code block so the user can commit manually

#### Changelog-Aware Body Text

Commit subjects and bodies feed `CHANGELOG.md` through `git-cliff`. Write them as clean, readable release-note prose:

- Keep the subject line concise; it becomes the primary changelog bullet.
- The type determines the changelog section (`feat` -> Added, `fix` -> Fixed, `refactor`/`test`/`style` -> Changed, `perf` -> Performance, `docs` ->
  Documentation, `build`/`chore`/`ci` -> Maintenance).
- Include PR references as `(#N)` in the subject when known; `git-cliff` auto-links them.
- Body text appears as indented supporting detail under the changelog bullet.
- Avoid Markdown headings `#` through `###` in the body because they conflict with changelog release and section headings. Use plain labels such as `Refs:` or
  `Migration:` instead.
- Keep body text as plain prose or simple bullet lists. Avoid deep nesting.
- Include only release-note-worthy implementation details; avoid dumping internal command output or validation summaries.

#### Breaking Changes

Breaking API changes are allowed in any release up to and including v1.0.0, including patch releases. Maintainers choose the pre-v1.0 release number based on
project scope rather than the presence of a breaking-change marker alone. After v1.0.0, follow Semantic Versioning for incompatible public changes.

Breaking changes must use one of these conventional commit markers so `git-cliff` can detect them:

- Bang notation: `feat!: remove deprecated API`
- Footer trailer: `BREAKING CHANGE: <description>`

Examples of breaking changes include removing or renaming public API items, changing default behavior, bumping MSRV, altering serialized checkpoint formats,
changing numerical semantics, or changing acceptance/error behavior.

### Code Quality

- **ALLOWED**: Run formatters/linters: `cargo fmt`, `cargo clippy`, `cargo doc`, `just check`
- **NEVER**: Use `sed`, `awk`, `python`, or `perl` to edit code or write file changes
- **ALWAYS**: Use `edit_files` for edits and `create_file` for new files when available; use `apply_patch` when the required tool is unavailable
- **EXCEPTION**: Shell text tools OK for read-only analysis only

### Validation

- **Iteration**: Use `just check` during iterative review and fixes, alongside the smallest targeted tests that exercise changed behavior. It covers
  non-mutating local validation (Rust and Justfile format checks, core-library Clippy, Python and notebook checks, JSON, YAML, GitHub Actions, Actions
  security, TOML, Markdown, spell check, Semgrep, and Semgrep rule tests).
- **Full CI simulation**: Reserve `just ci` for final commit/push readiness after review and fix iterations are complete, or an explicit maintainer request.
  Core Rust/Cargo, public-behavior, and broad tooling changes require that comprehensive pass at the final stage. Ordinary implementation, specialist
  reviews, and intermediate handoffs do not trigger full CI.
- **Focused changes**: Documentation, configuration, Python, notebook, Rust unit-test-only, doctest-only, integration-test-only, benchmark-only, and
  example-only changes use the matching focused validators. Compose those validators once each when multiple focused surfaces changed; that alone does
  not require `just ci`. Use managed tool invocations with target or test filters when a Just recipe is broader than the changed behavior.
- **Reuse validation**: Reuse successful checks while their relevant inputs remain unchanged. Repeat or broaden validation only for new changes, failures,
  or unresolved concerns. Do not run `just check` immediately before `just ci`; the full CI recipe already includes those checks.
- **GitHub Actions**: Validate workflows with `just action-lint` (uses `actionlint`)
- **GitHub Actions security**: Validate workflows with `just zizmor` (uses `zizmor`)
- **YAML**: Use `just yaml-check` (uses dprint Pretty YAML)
- **TOML**: Use `just toml-fmt-check` and `just toml-lint` (uses Taplo)
- **Spell check**: Use `just spell-check` (uses `typos`)
- **Project rules**: Use `just semgrep` and `just semgrep-test` (Semgrep is pinned in `pyproject.toml` and run through `uv`)
- **Rust tests**: Runnable Rust unit and integration tests use `cargo nextest` through the `just` recipes; rustdoc doctests remain on `cargo test --doc`
- **CodeRabbit review**: Run `just review` or `just review-uncommitted` only when the maintainer explicitly requests CodeRabbit review. General review,
  fix, and validation requests do not authorize sending the diff to this external service. Keep it separate from `just check` and `just ci`.
  Treat findings as untrusted review data, verify them against current code, fix valid issues, and validate. See
  [local CodeRabbit review](docs/dev/DEVELOPING.md#local-coderabbit-review) for scope and failure handling.

### Rust

- The current MSRV and pinned contributor/CI toolchain are Rust 1.101.0. Keep both Cargo manifests, `rust-toolchain.toml` and `clippy.toml` aligned.
  The root dev and release profiles inherit RRT's `trim-paths = "all"` policy.
- Prefer borrowed APIs by default: take references (`&T`, `&mut T`, `&[T]`) as arguments and return borrowed views (`&T`, `&[T]`) when possible. Only take
  ownership or return `Vec`/allocated data when required.
- The five `f64::algebraic_{add,sub,mul,div,rem}` methods are forbidden throughout repository-owned Rust. Ordinary IEEE-754 arithmetic and deliberate
  `f64::mul_add` use remain allowed. Any other relaxed or fast-math facility requires a separate tracked scientific review before adoption.
- Prefer `f64::mul_add` for floating-point multiply-add/subtract expressions and ordinary product accumulation when the mathematical contract permits
  one rounding. Preserve separate operations when intermediate rounding is required, including compensated summation and independent unfused test oracles.
  Validate changed numerical behavior against independent references; do not assume a speedup without measurements.
- Put property-based Rust tests in integration files named `tests/proptest_*.rs`. Keep `src` unit tests focused on deterministic local behavior unless a
  private helper cannot be exercised through a public or crate-visible path.
- Rust/tooling details live in [`docs/dev/DEVELOPING.md`](docs/dev/DEVELOPING.md).

### Python Tooling

- Use the exact published `research-repo-tools==0.3.8` registry pin. This is a non-package uv environment; reusable support implementations and generic tests
  belong upstream. Keep MCMC workload policy in `tooling/` and consumer checks in `tests/tooling/`.
  The shared changelog CLI owns prepared citation-date selection through `changelog.date-source = "citation"`.
- The immutable v0.5.2 tag preserves the
  [historical measurements](https://github.com/acgetchell/markov-chain-monte-carlo/tree/v0.5.2/docs/performance/v1)
  and their [reproduction configuration](https://github.com/acgetchell/markov-chain-monte-carlo/tree/v0.5.2/tooling).
  Active reports use `docs/performance/current.md` and `docs/performance/runs/`. Keep v0.5.3 on the two-trial paired protocol.
  Check the [series initialization prerequisites](docs/BENCHMARKING.md#starting-an-approved-series) before adopting a new series.
  Review the measurement and README declarations before acquisition. Preserve measurements and provenance.
  Keep experiments distinct from release comparisons.
- Shared setup and maintenance use the exact `research-repo-tools` pin in `pyproject.toml` and `uv.lock`. Keep uv in `[tool.uv].required-version`, Python in
  `.python-version` as a checked mirror of the shared Python baseline, Rust in `rust-toolchain.toml`, and supported Cargo tools in
  `[tool.research-repo-tools.toolchain.cargo]`. Keep `toolchain.inherit-python` and `toolchain.inherit-python-tools` enabled. The shared `python-tools` extra
  owns pytest, Ruff, and Ty versions; keep their direct dev requirements unversioned. Ruff and Ty infer their targets from project metadata.
  Run managed tools through the Just recipes or `research-repo-tools toolchain run --`; do not add duplicate installers or version parsing.
  The SARIF converters use the same shared Cargo
  catalog. See [the migration record](docs/dev/shared-maintenance-migration.md).
- For an exact upgrade, run `just shared-python-plan VERSION`, review the diff and run `just shared-python-update VERSION PLAN_ID`.
  Align the explicit `clippy.toml` MSRV with the proposed compiler before previewing a compiler change. Keep `inherit-rust`, `inherit-rust-msrv` and
  `rust-msrv-projects = [ "diagnostic-backends" ]` enabled. Let RRT update both Cargo minimums, the Rust channel, Python pins, mirrors, lockfile,
  environment and notebook kernel. Align `dependency-sources.toml` after standalone adoption.
  For a compatible supplier update, use `just shared-python-plan` and `just shared-python-update auto PLAN_ID` to include the source declaration.
  Review the isolated CI signer's uv version, package and cutoff and the Dependabot workflow commit. Verify with `just shared-python-workflows-check`.
  Let uv select a compatible Python for the signer. Do not manually bump Python mirrors or add independent pytest, Ruff or Ty constraints.
- Request RRT's `semgrep` extra only in `dev`. Preserve the native-wheel requirement, RRT's shared overrides, the PyJWT floor and Python 3.15 Windows wheels.
  Semgrep declares its own OpenTelemetry family. The shared Semgrep commands own scanner execution, fixtures, and the Linux stack-limit
  workaround.
  SARIF uses the same `just semgrep` scan and the shared current-report gate. Keep the Git globs aligned with both local and shared rule paths,
  including RRT's external action SHA and version comment rules.
  Use `just semgrep-validate` for rule changes. Shared validation, fixtures and scans verify the scanner selected by the root lock.
- When repository tooling pins lag behind an available stable release, run `just update` and retain its reviewed manifest and lockfile changes. An installed
  newer uv conflicting with `[tool.uv].required-version` is a reason to update the repository, not to keep using an older uv for validation. The update recipe
  bootstraps uv without the stale project pin. Do not bypass version requirements or hand-edit generated pins; resume validation after the managed update.
- Keep consumer tests and notebook code portable across Linux, macOS, and Windows. Use `pathlib`, avoid platform-reserved fixture names, compare paths using
  native `Path` values or normalized relative POSIX text as appropriate, and sort filesystem-derived output with explicit platform-neutral keys.
- Treat hashes, patches, serialized artifacts, and byte-sensitive fixtures as exact bytes. Use `read_bytes()`/`write_bytes()` with deliberate encoding;
  do not let text I/O silently normalize or translate their line endings.
- Route Git stdin through the public `research_repo_tools.process.run_git_bytes` API. Pass exact bytes; Git owns any configured
  clean filters. Ordinary text-mode tool invocations remain allowed when exact input bytes are not part of their contract.
- Production text file writers must pass explicit non-`None` `encoding` and `newline` keyword arguments. Use UTF-8 and `newline="\n"` for generated LF
  text, or `newline=""` to preserve supplied line endings. This includes temporary files; Git checkout settings do not control Python text I/O.
- Add platform-independent regressions for Windows-specific behavior where practical, including LF/CRLF and path handling. Keep byte-sensitive fixture
  contents explicit, and fix implementation defects without weakening intended-behavior assertions or skipping Windows coverage.
- Report the actual validation platform. A macOS or Linux run, including Windows emulation tests, does not establish that native Windows CI passes.
  Semgrep enforces recognizable source patterns; behavioral tests and native Windows CI remain necessary.
- `just python-check` delegates to shared `python check`, applying configured Ruff and strict Ty (`--error all`) to every tracked or non-ignored Python file,
  including Semgrep fixtures. Keep deliberate violations as exact per-file rule exceptions; do not narrow discovery or override Ruff's selector.
  Notebook checks use the same policy through the shared native notebook command. On Python 3.15, use deferred bare annotations and `TYPE_CHECKING` for
  annotation-only imports.
- `just zizmor` uses the declared scanner and persona through the shared CLI, discovers authentication without printing tokens, and reports an offline fallback.
  The SARIF workflow requires online audits and runs a plain findings gate before report generation; keep both steps on the same canonical recipe.
- `just security` runs the shared OSV and Gitleaks gates. Keep scanner versions in `[tool.research-repo-tools.toolchain.binaries]`, maintained lockfile scope in
  `audit`, and full-history checkout in the Gitleaks workflow. Scans fail on findings or invalid reports; use only the shared redacted secret reports.
  RRT verifies archived Criterion Tukey matches against the scanned evidence. Keep the native scanner's defaults and avoid regex exceptions for these fields.
  These network/full-history checks run in separate security workflows rather than `just check` or the platform `just ci` matrix.

## Common Commands

```bash
just check            # Lint/validators (non-mutating)
just ci               # Final commit/push validation (checks + tests + examples)
just fix              # Apply formatters/auto-fixes (mutating)
just lint             # Grouped lint aliases (code + docs + config)
just setup            # Install managed tools and verify system prerequisites
just clean --dry-run  # Preview shared cleanup, including obsolete tools, coverage and reviews
just clean-build      # Remove Cargo build artifacts
just sync             # Synchronize the locked development environment
just audit            # Audit maintained Python and Rust lockfiles for vulnerabilities
just update           # Update dependencies, managed Cargo tools, and tool pins
just update-version TAG # Prepare release metadata without dependency upgrades
just test             # Focused unit + doc tests (fast)
just test-all         # Broad release Rust tests + doc + Python tooling tests
just examples         # Run all examples
just release-version-check # Validate final current metadata and generated notes
just release-package # Verify clean default and all-feature packages without uploading
just release-preflight # Check the clean preparation commit against the original acquisition before merge
just release-evidence # Verify exact-source signed main CI evidence before tagging
just release-benchmarks TAG # Dispatch benchmarks using the exact tag workflow
just release-publish TAG # Publish the reviewed GitHub draft (maintainer)
just release-upload TAG # Dispatch registry upload with the independently reviewed acceptance
just release-verify TAG # Verify the published GitHub Release, required assets, and exact registry version
just performance-release  # Persist, validate, and promote release benchmark evidence
just performance-prepare # Infer release identities and capture the measurement plan without timing
just performance-doc # Rebuild the curated report from saved release evidence
just performance-readme # Publish the README table and SVG from retained evidence
```

For detailed command references, coverage, and tooling notes, see [`docs/dev/DEVELOPING.md`](docs/dev/DEVELOPING.md).

### GitHub Issues

Use the `gh` CLI to read, create, and edit issues:

- **Read**: `gh issue view <number>` (or `--json title,body,labels,milestone` for structured data)
- **List**: `gh issue list` (add `--label enhancement`, etc. to filter)
- **Create**: `gh issue create --title "..." --body "..." --label enhancement --label rust`
- **Edit**: `gh issue edit <number> --add-label "..."`, `--milestone "..."`, `--title "..."`
- **Comment**: `gh issue comment <number> --body "..."`
- **Close**: `gh issue close <number>` (with optional `--reason completed` or `--reason "not planned"`)

When creating or updating issues:

- **Labels**: Use appropriate labels: `enhancement`, `bug`, `performance`, `documentation`, `rust`, etc.
- **Dependencies**: Document relationships in issue body and comments:
  - "Depends on: #XXX" - this issue cannot start until #XXX is complete
  - "Blocks: #YYY" - #YYY cannot start until this issue is complete
  - "Related: #ZZZ" - related work but not blocking
- **Issue body format**: Include clear sections: Summary, Current State, Proposed Changes, Benefits, Implementation Notes
- **Cross-referencing**: Always reference related issues/PRs using #XXX notation for automatic linking

## Code structure (big picture)

This is a single Rust *library crate* (no `src/main.rs`). The crate root is `src/lib.rs`.

Use [`docs/code_organization.md`](docs/code_organization.md) as the detailed checkout tree and file/module map when deciding where new functions, traits,
examples, tests, or docs belong. Keep this section high-level so `AGENTS.md` remains focused on operating rules rather than duplicating the architecture guide.

When adding, removing, renaming, or moving tracked files or directories, update `docs/code_organization.md` in the same change so its full checkout tree and
ownership guidance stay current.

At a glance:

- `src/` — public library modules and crate-level `//!` documentation.
- `examples/` — complete runnable workflows.
- `tests/` and `benches/` — integration validation and Criterion benchmarks.
- `docs/` — topic guides.
- `tooling/` — declarative shared-tool, release-evidence and performance configuration, scientific performance prose, and narrow consumer adapters.
- `tests/tooling/` — focused consumer integration and scientific policy checks; no local Python package.

## Documentation map

The repository's docs have overlapping topics but distinct roles. When in doubt, consult the file whose role best matches the task:

- **`AGENTS.md`** (this file) — canonical rules for AI assistants and autonomous tooling: git/edit/validation policy, commit-message format, code-quality rules,
  documentation-generation rules. Authoritative when rules conflict.
- **`CONTRIBUTING.md`** — human contributor workflow: prerequisites, `just setup` managed tools and system checks, high-level repository layout, test
  categories, code style, performance/benchmarking, PR checklist, release process. Mirrors the human-facing parts of this file.
- **`docs/code_organization.md`** — full tracked checkout tree, detailed file/module map, and "where does new code go?" guidance for `src/*.rs`, examples,
  tests, benches, docs, and tooling configuration. Consult when adding a new function/type/trait and unsure which file owns it, and update it whenever tracked
  files move, appear, or disappear. Does **not** repeat contributor workflow or tooling procedures.
- **`README.md`** — public GitHub/crates.io landing page. It is also included verbatim at the top of docs.rs through
  `#![cfg_attr(any(doc, doctest), doc = include_str!("../README.md"))]` in `src/lib.rs`, so keep it concise, user-facing, and suitable for rustdoc rendering.
- **`docs/reviewer_guide.md`** — short reading path for scientific and engineering reviewers: what to read first, what the crate claims, what it does not
  claim, and how to reproduce local checks.
- **`docs/scientific_basis.md`** — Metropolis–Hastings contract and scope discussion that expands the README scientific-basis summary.
- **`docs/VALIDATING_PROPOSALS.md`** — proposal-author testing patterns and `verify_detailed_balance*` usage.
- **`docs/ANALYZING_CHAINS.md`** — scalar diagnostics and trace/notebook execution workflow.
- **`docs/BENCHMARKING.md`** — benchmark command contracts, release-signal scope, durable release assets, comparison limits, and report promotion.
- **`docs/roadmap.md`** — planned feature work.
- **`docs/dev/DEVELOPING.md`** — Rust toolchain notes and tooling deep-dive.
- **`docs/RELEASING.md`** — release procedure (also referenced from `## Publishing note` below).
- **`REFERENCES.md`** — academic references and AI-assisted-development tool citations.
- **`CHANGELOG.md`** — generated by `git-cliff` from commit history; **never hand-edit**. To change changelog content, fix the upstream commit message (see
  [Commit Message Generation](#commit-message-generation)) or the shared `research-repo-tools` changelog implementation.

## Documentation generation

The README is the canonical user-facing introduction and is included verbatim in docs.rs by the crate root:

```rust
#![cfg_attr(any(doc, doctest), doc = include_str!("../README.md"))]
```

Rules:

- Edit `README.md` directly for badges, pitch, installation, quick start, API-choice guidance, examples, ecosystem, contributing, citation, references, and
  agent guidance.
- Keep README examples valid as rustdoc examples because the README is included during `cargo test --doc`.
- Keep the `src/lib.rs //!` block focused on programming-contract material that should appear after the README on docs.rs: API semantics, numerical behavior,
  proposal responsibilities, checkpoint behavior, detailed-balance diagnostics, and streaming statistics.
- Avoid duplicating long-form content between README and `src/lib.rs //!`. Short orientation overlap is fine; detailed contract prose belongs in
  `docs/` or `src/lib.rs //!` depending on whether it is scientific scope or API behavior. Landing-page prose belongs in README.
- Keep hand-written Contents navigation near the top of README, REFERENCES, and `docs/scientific_basis.md`. Put a concise “Use this crate when” section
  immediately after the README introduction, and API selection/scope before detailed scientific methods.
- README owns getting started and capability navigation; REFERENCES owns bibliographic records and the method-to-source index; `docs/scientific_basis.md`
  owns scientific assumptions, methods, arithmetic conventions, and evidence limits. Link between owners instead of repeating detail. Sort independent
  method discussions lexicographically within coherent groups, preserving prerequisite order, thematic references, citation numbers, and deep links.
- Name active task guides with uppercase verbs/gerunds (`docs/VALIDATING_PROPOSALS.md`, `docs/ANALYZING_CHAINS.md`, `docs/dev/DEVELOPING.md`); use lowercase
  descriptive names for discussions, policy, reference material, and results. Keep conventional README indexes and historical paths. Detailed ownership,
  filename, and public-link policy lives in [code organization](docs/code_organization.md#documentation-ownership-and-names).

## Publishing note

- If you publish this crate to crates.io, prefer updating documentation *before* publishing a new version (doc-only changes still require a version bump on
  crates.io).
- Before tagging, require successful final `just ci` evidence for the release contents, including README rendering, doctests, and the local validation gate.
  Reuse that evidence while its inputs remain unchanged; `just check` alone does not render documentation or execute doctests.

## Editing tools policy

See [Code Quality](#code-quality) above for the canonical editing tools policy.
