# Shared maintenance adoption

MCMC pins the published `research-repo-tools==0.3.8` registry distribution.
The dev, tooling and notebook groups use the same exact version. `uv.lock`
records PyPI wheel/sdist hashes. No sibling checkout, editable package, local wheel,
or private import is needed. This completes the initial local extraction planned in #166
after #164; hosted CI and the first live release-asset pair remain separate evidence.

## v0.3.8 adoption

RRT now updates both Cargo minimums to Rust 1.101.0 and enables path trimming in the root development and release profiles.
The [adoption plan](DEVELOPING.md#adopt-a-shared-tooling-release) covers the CI signer and reusable Dependabot workflow.
Python stays at 3.15 with pytest 9.2.0, Ruff 0.17.8, ty 1.5.0 and the shared Semgrep override for wcmatch 13.0.2.

RRT checks the complete Criterion package record and resolves the original v0.5.3 policy from the indexed run ID.
This retires the active Python lockfile probe, the Just pointer checksum and the second report configuration.
Shared Semgrep rules and fixtures enforce external action pins and version comments. Gitleaks uses RRT's evidence verification for Criterion
outlier fences. [Managed cleanup](DEVELOPING.md#clean-managed-tools) uses the shared command, with Cargo cleanup available as `just clean-build`.

Benchmark retrieval allows 330 minutes for RRT's shared read deadline and job overhead. Draft confirmation retains its 270-minute budget.
The [protected publisher](crates-io-publishing.md#gate-and-recovery-contract) mounts the verified Rust toolchain read-only for both container runs.

## v0.3.7 adoption

The dev group selects RRT's Semgrep extra and shared compatibility constraints. Semgrep 1.190.0 allows the lock to select OpenTelemetry 1.45.3
and 0.66b3 instrumentation without the five overrides tracked in [#205](https://github.com/acgetchell/markov-chain-monte-carlo/issues/205).
See the corresponding [mcmc-learned-proposals change](https://github.com/acgetchell/mcmc-learned-proposals/issues/49).
Semgrep also pins the Python 3.15 Windows dependency `pywin32==312` directly.

For [#255](https://github.com/acgetchell/markov-chain-monte-carlo/issues/255), RRT supplies the Rust channel and root MSRV, exact Actions previews
and the final live draft confirmation. The [release controller](release-flow-integration.md) verifies both benchmark jobs on one attempt and can
recover transient draft reads and failed receipt retention. Both benchmark declarations use RRT's
[Cargo build fingerprint](https://github.com/acgetchell/research-repo-tools/issues/344) for new acquisitions.
The release probe still compares [complete Criterion lock records](https://github.com/acgetchell/research-repo-tools/issues/375).
The Just recipes select the [original v0.5.3 policy](https://github.com/acgetchell/research-repo-tools/issues/376) only for its retained report.

## v0.3.6 adoption

The development environment and isolated release runners use RRT 0.3.6 on Python 3.15.
The release cutoff includes the final PyPI upload for 0.3.6, and the reusable Dependabot
workflow uses the commit from the same tag. The shared Python tools advance to pytest 9.2.0,
Ruff 0.17.6, and ty 1.2.0. The root environment pins Semgrep 1.188.0 to meet RRT's scanner minimum.

RRT’s locked release controller now owns acquisition handoff, signed evidence acceptance, draft staging, review, publication and registry recovery. MCMC retains
the paired workload declaration, README reproduction check, signed Cargo policy and protected upload image. See the [release procedure](../RELEASING.md) and
[recovery commands](../RECOVERING_RELEASES.md).

## v0.3.3 adoption

The locked environment, isolated release runners, and reusable Dependabot
workflow use v0.3.3. The isolated resolution cutoff follows the last upload
recorded in the lockfile at adoption.

`just release-package` delegates both clean Cargo dry runs and archive
comparison to RRT. The offline Actions check pins the three CodeQL subpaths
to one reviewed release commit. The active benchmark report uses renderer 4
with the original samples. The retained v0.5.3 report still verifies with
renderer 3.

The release handoff follows [CDT #336](https://github.com/acgetchell/causal-triangulations/pull/336).
RRT stages the signed crate and the accepted benchmark in one receipt, verifies
the draft batch, publishes the reviewed inventory, and checks the crates.io
checksum against the immutable crate asset.

RRT runs fresh acquisitions and resumes their checkpoints. MCMC preserves
the independent preparation and can recover interrupted acquisitions from
existing owner records. After GitHub publication, MCMC compares the complete
immutable asset inventory with the reviewed staging receipt before Cargo
upload. The upstream replacement is tracked in
[RRT #288](https://github.com/acgetchell/research-repo-tools/issues/288)
and [RRT #285](https://github.com/acgetchell/research-repo-tools/issues/285).

## v0.3.2 adoption

The active report uses one shared inventory check. The retired Bash classifier,
v1 declarations, reports and experiment bytes are preserved in the
[v0.5.2 checkout](https://github.com/acgetchell/markov-chain-monte-carlo/tree/v0.5.2).
The [v0.5.3 validation record](https://github.com/acgetchell/markov-chain-monte-carlo/issues/229#issuecomment-7253342489)
documents the first active report and archive checks after publication.

The locked development environment, isolated release runners, and reusable Dependabot workflow use v0.3.2.
`just release-preflight COMMIT` checks the prepared source and committed benchmark outputs against the original acquisition before merge.
`just release-evidence` still verifies the final main commit and signed CI after merge. The local review wrapper reports skipped files and provider failures.
For historical changelog corrections, `just changelog-rebuild` previews the full rebuild and `just changelog-rebuild --apply` writes the reviewed changes.

## v0.3.1 adoption

The standalone adoption recipes advance the exact pins and the lockfile on Python 3.15. The isolated release runners resolve the same supplier with
a cutoff after its final locked upload. The Dependabot workflow uses the v0.3.1 commit.

`just update-python-dependencies` now lets RRT adopt a newer compatible published supplier and reconcile the source policy, manifest, and lock.
The [adoption checklist](DEVELOPING.md#adopt-a-shared-tooling-release) covers the follow-up pins for the isolated runners and reusable workflow.

Tagging and annotation preview pass the same full commit to MCMC's acceptance check and RRT's tag command. The shared Gitleaks commands summarize
redacted findings and compare a proposed exception policy against the same working snapshot and Git history. The existing release and changelog recipes
pick up RRT's dependency verification and changelog fixes through the pin.

The setup composite now uses the shared `toolchain sync --tool` and `toolchain export --tool` commands for scanner-only jobs.
Notebook setup launches RRT in isolation. The shared sync step owns the project environment.

## v0.3.0 adoption

The managed upgrade advances both registry pins on the existing Python 3.15
baseline. The isolated runners use the same package with a cutoff after the
latest upload in the lockfile. `just update` refreshes the root Cargo and Python
lockfiles and advances Semgrep to 1.186.0 and rumdl to 0.3.5. The diagnostic
backend comparison uses its own lockfile to pin the experiment. The generated
changelog archives retain their list spacing through a file-scoped rumdl rule
exception.

The draft job invokes `release assets prepare-authenticated` from the isolated
supplier. Post-upload CI passes the previously verified target to `release verify`
to recheck generated notes, the release ID, the tag commit, and registry visibility.
The separate `release-visibility` recipe provides a remote asset and registry check.
`just tag` forwards an explicit `--force` after checking final metadata and the
selected evidence.

`tooling/release_candidate.py` still owns MCMC's external acquisition owner,
review selection, and four-asset transfer. Release measurements invoke the
stepping benchmark through `cargo bench`. RRT's opt-in preparation reuse
requires an export-relative benchmark executable named directly by both
discovery and sampling.

## v0.2.9 adoption

The official `shared-python-plan 0.2.9` and `shared-python-update 0.2.9` recipes
advance both exact registry pins and the lockfile while retaining the shared
Python 3.15 baseline and inherited Python tools. Rust moves to 1.100.0 across the
library, contributor toolchain, Clippy configuration, and diagnostic workspace.
The OpenTelemetry overrides advance together to 1.45.2 and matching 0.66b2
instrumentation, resolving the API trace-context parsing advisory
[GHSA-mf5v-w3w3-f6cg](https://github.com/open-telemetry/opentelemetry-python/security/advisories/GHSA-mf5v-w3w3-f6cg).

`just update` refreshes the managed tool declarations and dependency locks. The
isolated registry runners use the adopted package and uv pin, with their resolution
cutoff after every upload retained in the root lockfile. The reusable Dependabot
workflow selects the v0.2.9 commit; its bytes are unchanged from v0.2.8.

### Retained v0.2.8 integration

The published scanner setup and fixture APIs now read the locked Semgrep version;
the temporary version adapter from #222 has been removed. Runtime, notebook, and
isolated workflow pins select the same published supplier. The reusable Dependabot
workflow retains the reviewed implementation adopted with v0.2.8.

`dependency-sources.toml` owns the root Python and Cargo graphs and the locked
source-build policy. Run `just release-dependency-builds` before
`just release-dependencies` on each native release machine. This prepares Cargo's
offline inputs for both Cargo locks and authenticates native Python wheels through
locked builders. v0.2.8 supports the larger winapi archives from
[upstream #214](https://github.com/acgetchell/research-repo-tools/issues/214)
and declares the diagnostic benchmark as a standalone workspace owned by the
root crate using [upstream #217](https://github.com/acgetchell/research-repo-tools/issues/217).
The isolated evidence and draft runners use the shared external runtime API.

Managed Cargo compilation has a separate cache keyed by OS, architecture,
toolchain, declarations, and locks. Release jobs disable cache reuse. Fresh release
jobs prepare their native inputs before the isolated registry verifier runs.

Semgrep 1.185.0 still requires the OpenTelemetry 1.37 family in its published
metadata. The aligned compatibility overrides remain necessary for #205.

### Current ownership and remaining shared capabilities

Local scans and SARIF now use the shared strict `semgrep scan` command through
one canonical recipe. Explicit Git glob patterns cover the rule scopes, including
both direct and nested files. Consumer tests keep this selection aligned with
`semgrep.yaml`. RRT owns the locked scanner, Linux stack workaround, bounded native
batches, paired reports, and report-currentness verification. The workflow retains
only invocation, upload permissions, and the final findings/report gate.

The ownership table distinguishes adopted shared capabilities from remaining
consumer wiring. No private package imports or local generic verification engine
are needed.

| Local surface | Ownership and replacement |
| --- | --- |
| Scanner-only setup | v0.3.1 replaces the Python heredoc with shared selection, installation and environment export. Scanner choice and workflow permissions remain local. |
| Draft preparation | Adopted the installed `release assets plan` and authenticated shared writer from la-stack v0.5.4; retired `tooling/prepare_release.py`. Package/source and receipt policy remain declarative. |
| Release title, notes and immutability | Adopted shared publishing declarations; removed the superseded local notes shell checker. |
| Retained benchmark handoff | RRT retains the acquisition, stages it with the signed crate and confirms the live draft inventory. MCMC declares the paired workload and README selection. |
| Isolated release runtime | RRT records and authenticates the locked runtime for the hosted release jobs. Staging resumes in the stable controller selected by the shared Just recipe. |
| Evidence recipe arguments and example provenance | Thin consumer wiring supplies package/source assertions and MCMC build-time provenance to shared commands. |
| Frozen v1 report guard | The original integration retained the local guard. The v0.3.2 adoption retired it and uses the shared validator for active inventories. |
| Scientific fixtures, notebook calculations and performance declarations | MCMC owns the mathematics, workloads, thresholds and scientific evidence. RRT owns execution, maintenance, rendering and generic transport. |

Consumer tests protect these declarations and representative integration behavior.
Generic implementation and failure matrices move upstream with their replacement;
scientific regression coverage stays in MCMC.

### Hosted CI timing baseline

GitHub job timestamps show the following historical runs. Elapsed time spans
workflow creation through the last completed job. Runner time sums successful
job start-to-completion intervals, including setup and cleanup.

| Run | First job wait | Elapsed | Runner time |
| --- | ---: | ---: | ---: |
| [v0.5.2 PR, repeated tooling](https://github.com/acgetchell/markov-chain-monte-carlo/actions/runs/40064151056) | 0:02 | 49:45 | 106:05 |
| [v0.5.2 main, repeated tooling](https://github.com/acgetchell/markov-chain-monte-carlo/actions/runs/40067414448) | 0:02 | 52:56 | 126:41 |
| [November 9 PR, split tooling](https://github.com/acgetchell/markov-chain-monte-carlo/actions/runs/42644302879) | 0:02 | 15:40 | 34:36 |
| [November 9 main, split tooling and evidence](https://github.com/acgetchell/markov-chain-monte-carlo/actions/runs/42644271585) | 0:02 | 46:28 | 62:07 |

The November 9 main package job spent 22:30 in setup and 0:12 in Cargo package
verification. The earlier runs used different revisions and cache states are
unclassified, so these observations do not quantify the effect of splitting the
jobs or enabling the compilation cache. The
[matched comparison for the adoption revision](https://github.com/acgetchell/markov-chain-monte-carlo/issues/229#issuecomment-7253342489)
records the cache state, setup time and validation time for each job.

### Release flow and Actions consistency (#220, #223, #231)

The original integration adopted published la-stack v0.5.4 at
`560b8dd736cdc83441e888e36c25dc5ddc069fea`, using the normally resolved RRT 0.2.9
distribution. See the [integration record](release-flow-integration.md) for the
command map, justified MCMC differences and remaining hosted acceptance.
Step 2 verifies retained candidate and signed native/package evidence without
sampling or repeating Cargo verification builds. Immutable publication, independent
asset IDs/hashes and full acceptance remain frozen across environment approval.

The shared offline Actions checker and updater use one policy and scan scope.
Setup-uv occurrences advance together; the three CodeQL subpaths share one explicit
stable target. Dependabot ownership and publication review rules are preserved.

## v0.2.5 adoption

The managed migration preserves the Python 3.15 baseline and both exact registry
requirements. The subsequent `just update` uses the shared downgrade guards and
existing compatibility overrides: Semgrep advances to 1.183.0 while Click 8.4.2
and Rich 15.0.0 remain unchanged. Generic updater code stays upstream.

The published v0.2.5 scanner helper still expects its bundled Semgrep 1.182.1.
An explicitly temporary local adapter selects exactly 1.183.0 for the shared
setup and fixture commands and restores the module state afterward. The unchanged helper
continues verifying Python, distribution and native executable versions.
[Upstream #178](https://github.com/acgetchell/research-repo-tools/issues/178)
targets v0.2.6; [MCMC #222](https://github.com/acgetchell/markov-chain-monte-carlo/issues/222)
requires verified registry publication and adoption before removing the adapter.

Citation-backed changelog dates now use the installed CLI directly. Consumer
tests retain quoted leap dates, repeated generation, preview, explicit overrides,
invalid/duplicate/mismatched metadata and byte-preserving failure cases.

Hosted CI runs configuration, documentation and source-policy checks once on
Linux. All three native jobs retain Python tests, notebooks, Clippy, Rust tests,
doctests, examples, documentation and benchmark compilation. A trusted main-push
attempt additionally verifies clean default/all-feature packages and signs its
source-validation receipt. Publication freezes and revalidates that same receipt
across approval. This is signed-source validation, not byte-identical archive
promotion or cross-commit PR evidence reuse. Real main-push verification remains
required before tagging; PR tests do not supply that evidence.

The future tag-push workflow prepares the draft automatically through a narrow
consumer orchestration of public shared APIs. It checks protected-main source,
metadata, signed evidence, exact required checks, notes and release target
identity before creation; an identical existing mutable draft is retained
without editing its assets. This PR does not create a tag or draft.

The v0.2.5 integration selected `docs/performance/current.md` and the dedicated
`docs/performance/runs/` inventory for future reports. It kept a separate guard for the
frozen v1 reports because their README and experiment shared the inventory directory.
The [v0.3.2 adoption](#v032-adoption) records the guard's subsequent retirement.

The new complete-run declaration retains all 22 stepping workloads with their
original timed boundaries. `performance-prepare` captures independently verified
identities, `performance-release` measures each phase once, and report/README
commands consume that retained run. The package version and latest published
stable predecessor supply labels and provenance automatically. The legacy
single-tag baseline asset declaration and old README selection stay frozen.

## v0.2.3 adoption

The managed adoption command advances both shared-package pins and the root Python
baseline to 3.15, refreshes the lock, and rebuilds the environment and notebook kernel.
Semgrep initially used an independent Python 3.14 project. Following Delaunay,
it now shares the root Python 3.15 environment and lockfile, retaining its exact pin,
PyJWT compatibility floor, patched MCP 1.x and OpenTelemetry family, and Python 3.15
Windows wheels. Its source distribution cannot substitute for the native engine.
Local scans and fixtures retain the Linux stack-limit workaround, as does SARIF.

`just update-python-dependencies` refreshes the shared lock. Local scans, rule fixtures,
SARIF, OSV, Dependabot and the dependency approval file policy use the root manifest
and lock. Registry-only release jobs pin v0.2.3 and the declared
uv version, with their resolution cutoff aligned to the adopted root lock.

Python check, fix, and typecheck recipes now call the shared Python gates, including
strict Ty diagnostics and the complete source/fixture inventory. The shared `python-tools`
extra owns pytest, Ruff, and Ty versions with `inherit-python-tools` enabled. Both exact
shared-package requirements select that extra; direct tool requirements stay unversioned.
The managed adoption command synchronizes those versions and the notebook kernel.
Release preflight delegates tag, version, metadata and release-note validation to
`release check TAG`; the local recipe retains only the current-version default and
MCMC crate-name assertion.

## Remaining v0.2.3 capability adoption (#208 and #210)

This follow-up consumes the same exact published package with its notebook and Python-tool extras. The package owns tool versions; MCMC retains its lint,
typing, and fixture policy. Other dependency updates remain independent of shared Python-tool adoption.

- The shared Actions YAML checker now enforces the strict committed selected-actions policy in local checks and CI. Explicit GitHub-owned action identities
  and CodeQL subpaths replace the broad exemption and duplicated Semgrep allowlist. Existing SHA and version-comment rules remain. The shared checker accepts
  workflows, so a focused consumer test passes the actual setup composite's steps through the same policy. This is the only composite adaptation; no local
  allowlist parser or production wrapper was added. The authentication workflow and its regression retain the exact reviewed commit.
- Trusted benchmark preflight captures the repository, tag, release ID, full commit, and title assertion. Job outputs preserve that target independently of
  measured checkout files. Checkout/HEAD/tag checks bind measurement to the captured commit; registry-only upload uses the original `--target` outside the
  checkout. Focused integrations exercise the installed capture/upload commands, missing or malformed handoffs, changed identities, and checkout mismatches.
- Notebook tests use public `notebook_testing.isolated_project`, `NotebookProject.execute`, and returned reports. They retain explicit MCMC environment
  cleanup, source-byte preservation, injected scientific assertion cells, trace roots, timing/ACF/ESS/R-hat semantics, figures, and exact retained evidence.
- Command and publication tests use public `just_inspect.inspect_justfile` and `dry_run`. Four generic helpers (`notebook_project`, `execute`, `_run_just`,
  and `_recipes`) are removed. One consumer fixture retains notebook selection and MCMC environment cleanup. The command/notebook files retain all 56
  collected cases and add three policy cases, for 59; no scientific cases were removed. The separate publishing file adds ten handoff cases to its existing
  17. Generic copying, interpreter setup, TOML slicing, subprocess discovery, Just JSON parsing, and sidecar reconstruction now belong to the package.
- Shared `validation cargo-examples` discovers binary targets and compiler-reported executable paths. The separate Ising selection prepares notebook inputs
  first; the remaining plan discovers all other targets. Both retain all three features, development builds, 300-second execution and 1800-second build
  budgets, unchanged scientific markers, and build-time revision/dirty-state provenance. CI checks Cargo metadata coverage and runs each example once.
- dprint and rumdl move to checksum-verified managed release binaries at their existing versions. `tools-sync-binaries` supports installation/repair;
  `update-tools` upgrades tools without repeating setup. Contributor setup remains explicit when declarations change.

The report-inventory classifier remains locally owned under #209. Its prerequisite,
[research-repo-tools #133](https://github.com/acgetchell/research-repo-tools/issues/133), is still open and absent from published v0.2.3 as checked on
October 23, 2026. Retain initialized reproduction and empty/orphan/path regressions until an equivalent shared interface is published. This change does not
acquire release benchmark measurements, regenerate retained performance evidence, modify the README, publish a release, or apply GitHub settings.
Native Linux/Windows and hosted workflow execution still require CI on the eventual adoption revision; local validation records macOS arm64 only.

On October 23, 2026, the uncommitted adoption worktree based on `53e42e1163db43a50e2576577a593e6d08be7f7e` passed `just ci` on native macOS arm64 with
installed registry `research-repo-tools==0.2.3` and Python 3.15.1. This includes 160 Python consumer cases, 415 Rust nextest cases, 216 doctests,
both scientific notebooks, all eight Cargo examples, benchmark compilation, and repository validators. Zizmor 1.31.1 used authenticated online audits.
Focused installed-command
handoff, composite-policy, inventory, and notebook integrations preceded the aggregate. Jupyter execution required local kernel sockets outside the sandbox;
no regression was skipped or weakened. Both pre-existing staged uv lockfiles remain byte-for-byte unchanged. Linux/Windows and live release handoff remain
pending their native/hosted execution; no throwaway release or release benchmark measurement was used as a handoff test.

## Artifact promotion assessment (#202)

This adoption retains native Cargo build/package verification and the existing
registry publication controls. Trusted main-artifact promotion is deferred:
shared immutable-selection/download primitives do not establish native package
validity, scientific correctness, benchmark freshness, or source/harness provenance.
The earlier release process measured and attached the tagged benchmark
baseline before publishing the draft GitHub Release.

Rust artifact reuse needs a separately reviewed producer, native validation and
promotion contract bound to the exact commit, artifact IDs and digests. The
reviewed publication flow was tracked in #176. Issue #182 owned adoption of the
shared release-guide procedure and publishing/verification recipes.

## Reviewed release adoption (#176 and #182)

The v0.5.2 implementation used Delaunay's release procedure and recipe interfaces,
backed by the already-published v0.2.3 shared implementation. `update-version TAG`,
`release-version-check`, `tag TAG`, `release-package`, `release-publish TAG` and
`release-verify TAG` replace transitional wrappers. CI delegates final metadata
checks to the shared CLI without a local Cargo version/name parser. Each crate
retains its scientific validation, feature selections and benchmark evidence.

Benchmark preparation attached its asset and left the release in draft.
Human-reviewed GitHub publication triggered a separate crates.io workflow using
the shared event gate, actual native CI check/provider identities, clean native
Cargo package verification and environment-scoped OIDC. The consumer also binds
the published GitHub title/notes to the tag and shared changelog output, and
requires an immutable published release. Registry checks block
already-published versions and uncertain lookup results; post-upload verification
still runs after a Cargo visibility timeout. No second manual upload is needed.

The existing exact package pins, lock and inherited Python baseline satisfied
the published-package prerequisite. Historical settings evidence lives in
[crates.io deployment setup](crates-io-publishing.md). See [release tracking](release-flow-integration.md#release-tracking)
for current validation. Trusted main-artifact promotion remains deferred.

## Ownership inventory

| Consumer surface | Disposition and replacement |
| --- | --- |
| Four production Python modules (1,991 lines) | Removed; public shared performance, publication, and release CLI |
| Release update wrapper and callback | Replaced by canonical-stable policy, DOI/link rules, and version-independent examples |
| Release discovery, worktrees, binary patches, untracked files | Shared `performance measure`; explicit Git mutation opt-in, publication-order selection |
| Stepping execution, sample selection, source/host/toolchain capture | Shared measurement; `tooling/benchmark.toml` retains MCMC command, inventories, and compatibility policy |
| Criterion comparison, CSV/evidence serialization, reports, SVG/table rendering | Shared models and renderers; scientific prose and row selection in `tooling/` |
| Historical CSV/provenance interpretation | Retired with the old performance series during #154; new series uses native shared evidence |
| Authenticated release assets | Shared `performance assets`; only native shared archives are supported after the reset |
| Archival, index/link updates, immutable pairs, promotion | Shared `performance promote`; new paths under `docs/performance/v1/` |
| Current-version checks, future-release preparation, tagged blobs, stale inputs | Shared `performance publish`; construct reviewed publication TOML when the first new pair exists |
| Release workflow inline Python, packaging, draft checks, retry/upload/publish shell | Shared `performance baseline/release-draft/release-upload`; separate read-only benchmark and registry-only writer jobs |
| Setup composite inline environment exporter | Shared `toolchain export`; uv/cache inputs remain thin workflow configuration |
| Just file discovery, batching, prerequisites and metadata validation | Shared `files run` and `validation require/cargo-metadata` |
| Example discovery, builds, executable paths and output loops | Shared `validation cargo-examples`; scientific contracts in `tooling/examples.toml` and `tooling/ising-example.toml` |
| Notebook parser, kernel/lint/execution, cleanup and provenance | Shared notebook CLI; fast/slow selection, Ising trace ordering and figure destination remain in Just |
| SARIF and coverage | Native report producers; shared `coverage report` validates and summarizes Cobertura, with no local parser or converter |
| Obsolete managed installations | Shared `toolchain clean`; `tools-clean` previews by default and accepts other consumers' retention roots |
| Rust test/check gates, CodeQL, audit, cache/permission policy | Native tools/actions and thin Just composition retained |
| Dependabot approval and auto-merge | SHA-pinned shared workflow; local repository and file policy |
| Dependency and secret scans | Shared OSV/Gitleaks commands and managed binaries; local lockfile scope, schedules, and badges |
| Local package/build/console scripts and wheel/entry-point tests | Obsolete and removed; dependency-only uv environment |
| Production-only Python portability rules/fixtures | Obsolete locally after deletion; shared package owns byte transport and text publication |
| Generic parser, process, worktree, rendering, rollback and upload tests | Shared upstream; local duplicates removed |
| Scientific workload, notebook, release policy and representative integration tests | Retained under `tests/tooling/` |

After the initial extraction, no executable production Python remained. Shell was limited to native command composition,
explicit slow-notebook selection, coverage-directory creation, and normal CI pipelines.
The later draft and scanner adapters are listed in the current ownership table above.

## Environment and release policy

The uv pin advances from 0.12.17 to the installed stable 0.12.18, matching the shared
v0.1.5 release's tool baseline. Rust remains 1.98.1 and all Cargo-tool pins remain
unchanged. Setup/cache keys still use OS, architecture, tool declarations and lock identity.

The environment has `tool.uv.package=false`, no build backend, console scripts, or
self-referencing extras. Its placeholder version is independent of the Rust release.
The notebook group directly selects the shared notebook extra plus Matplotlib and Polars.

Release checks remain offline. Three fixed DOI assertions, required publication files,
active README source links, and historical artifact exclusions remain declared in
`pyproject.toml`. The current command, `just update-version TAG --previous-release PREVIOUS_TAG --date RELEASE_DATE --offline --dry-run`,
previews the complete release plan offline. No callback advances benchmark examples.

## Performance series reset

The maintainer requested a fresh start during #154. Earlier release-performance reports, the original CSV/provenance/SVG files, converted shared companions,
and the old README comparison have been removed. The legacy asset-layout adapter and publication selection were also retired. This supersedes the original
migration's historical-byte preservation requirement. No old measurements are relabeled as current data.

The reset allowed local Criterion baselines without Git changes. The tagged v0.5.0 release became the baseline for the prepared v0.5.1 comparison.
The v0.5.2 tag preserves the
[series, report index and diagnostic-backend experiment](https://github.com/acgetchell/markov-chain-monte-carlo/tree/v0.5.2/docs/performance/v1)
and the [README selection used at that release](https://github.com/acgetchell/markov-chain-monte-carlo/blob/v0.5.2/tooling/performance-readme.toml).
See [benchmarking](../BENCHMARKING.md#shared-reports-and-the-first-baseline) for the active report and its inventory check.

## Regression ownership and reduction

The baseline at `b717f48` contains 1,991 production Python lines, 2,987 test Python
lines, and 217 collected tests. Counts exclude notebook cells, embedded workflow
programs, and deliberately invalid Semgrep fixtures.

| Python surface | Before extraction | After initial extraction |
| --- | ---: | ---: |
| Production lines | 1,991 | 0 |
| Test lines (including initializer) | 2,987 | 535 |
| Collected tests | 217 | 28 |

Retained tests cover:

- `test_benchmark_contracts.py`: workload names, fixture construction outside timed
  regions, fresh batches, stepping configuration, and same-host eligibility policy.
- `test_notebooks.py`: explicit trace/root semantics, unchanged notebook source,
  and selected figure destinations exercised through shared execution.
- `test_release_policy.py`: MCMC's fixed concept DOI, active source links and
  historical exclusions, using copies of the actual metadata and release policy.
- `test_commands.py`: actual scan exclusions, Python policy, scientific CI dependencies,
  release writer pins and credential separation; review remains outside validation.
- `test_performance_evidence.py`: the empty first-report state, rejection of orphaned release artifacts, and delegation to shared report validation.

Generic implementation tests now run upstream. Wheel/entry-point tests are obsolete;
existing release-workflow tests are replaced by a consumer wiring/permission check.
The shared upstream suite owns saved-sample comparison, notebook lint/provenance,
final-changelog enforcement, and review argument/failure matrices. Local tests do not
repeat those suites; representative integrations exercise MCMC's actual configuration
and content. Native notebook linting remains part of the regular validation gate.
The scientific benchmark lifecycle and notebook tests were retained, not traded for
a smaller count.

## v0.1.7 adoption and further reduction

The official `toolchain adopt` preview and apply commands updated both exact registry
pins and `uv.lock`, preserving all other locked dependency versions. The environment
opts into `toolchain.inherit-python`; the installed package owns the Python baseline
and checks `.python-version`, the dependency-only runtime requirement and package pins.
Ruff and Ty infer their targets from project metadata, replacing two redundant targets
and local pin assertions. `python-typecheck` runs the shared drift check before Ty.

`shared-python-plan VERSION` and `shared-python-update VERSION` expose the upstream standalone preview and apply commands without starting the old environment.
A future package release can therefore carry its Python baseline, package pins, lockfile, environment and notebook kernel into MCMC together.
The registry-only release jobs select a package-compatible interpreter without a numeric Python override. Their separate package pins and resolution cutoffs
remain reviewed release inputs and must be aligned when adopting another shared release.

Consumer Python tests shrink from 788 to 664 lines and from 40 to 29 collected cases,
including the new Dependabot caller/token and security-workflow boundary checks.
Generic recipe shape/help checks, shared review argument checks, required-file failure
cases and document/SVG renderer checks are removed. Release-policy fixtures now copy
the actual metadata instead of constructing a second release and editing its policy.
`performance-check` owns offline report reproduction. The initial adoption removed the unused CSV conversion configuration; #154 subsequently retired
that historical evidence series and replaced its preservation tests with first-report state checks.

At that adoption, the registry-only release writer jobs used v0.1.7 and uv 0.12.19. Their resolution cutoff
was after both v0.1.7 PyPI artifacts were uploaded. Native Rust, scientific notebook,
benchmark lifecycle, project-rule fixtures and consumer security boundaries remain
locally owned. At v0.1.7 adoption, the existing batched native Semgrep scan stayed in place:
the then-shared per-file JSON/SARIF scan did not replace its command and performance contract.
The v0.2.8 adoption above supersedes that limitation with shared bounded batches.
Dependabot approval now calls the separately SHA-pinned shared workflow. The caller
owns only repository identity and dependency-file policy; signed-head eligibility,
approval and native auto-merge live upstream. The personal-token CodeRabbit request
is removed. See [Dependabot automation](DEVELOPING.md#dependabot-automation) for GitHub
settings, the required-check boundary, and token removal after merging the caller.

OSV-Scanner and Gitleaks use exact managed binary pins and shared report handling.
OSV covers all maintained Python and Rust lockfiles; Gitleaks covers full reachable history
and current tracked/nonignored files. Dedicated security workflows retain native
JSON/SARIF reports, with Gitleaks findings redacted, and supply README badges.
The consumer test checks lockfile coverage, full-history checkout, and failure
propagation; scanner implementation and generic report tests remain upstream.

The #13 completion audit also exposes `tools-clean` without changing the existing build cleanup command, and `coverage-report` for saved Cobertura XML.
`coverage-ci` now calls that shared parser after generation; the workflow no longer duplicates directory setup and shell file-existence checks.
The scalar diagnostics example joins the shared example-output inventory and final CI selection. Numerical diagnostic tests remain Rust-owned;
consumer checks protect example inventory coverage and the actual Codecov recipe, while generic XML parsing and tool-retention tests stay upstream.

## Documentation and remaining v0.1.7 wiring (#154)

The documentation ownership refactor retains the exact v0.1.7 pins and shared performance workflow; the maintainer-requested performance reset is described
above. At that point, active README guide links followed `main` through a fixed-value release rule, while source, image, and metadata links used the current
tag. The v0.5.0 release preparation briefly changed active guides to the declared release tag, breaking navigation before that tag existed.
Active repository links now follow `main`, and API links use docs.rs `latest`, independently of release metadata. See the current
[documentation ownership and public-link policy](../code_organization.md#documentation-ownership-and-names).

Notebook linting now opts into shared `notebooks.prohibit-installs`, so literal dependency-install cells fail the locked-environment policy. The setup
composite supplies the job's GitHub token only to shared setup for authenticated scanner release-metadata reads; it retains the caller's permissions.
Consumer checks exercise install rejection, release-link revision boundaries, and token scope. The shared package owns their generic implementations.

## Audit and Python policy adoption (#150 and #153)

The v0.1.6 update consumes the shared zizmor command and complete Python selection.
The local and SARIF recipes verify the existing zizmor 1.30.1 Cargo pin and explicit
regular persona. Shared token discovery and reported offline fallback serve local
contributors; the SARIF workflow requires online audits, fails on findings through
plain output, and generates SARIF separately even after findings. Fork and Dependabot
runs retain the audit gate but skip privileged upload. This replaces zizmor-action,
so an action-specific scanner-input rule is no longer needed.

`python-check` is the direct CI dependency for both consumer and fixture linting.
It applies the complete configured Ruff policy and Ty to every selected `.py` and
`.pyi`; notebook discovery covers every source `.ipynb`. Missing annotations,
annotation-only imports and quoted annotations are governed by ANN, strict TC and UP.
The existing tests and scientific notebook satisfy this policy. The deliberate
exception fixture has exact per-file rule exceptions, including only ANN201 from
the typing rules. CodeRabbit excludes Semgrep fixtures and disables its duplicate
docstring-percentage check. Local Ruff, Ty and Semgrep still validate those fixtures.

Three consumer checks protect this wiring and policy. Generic authentication,
discovery and failure matrices remain upstream. Both registry-only release writer
steps also use v0.1.6 with a resolution cutoff after its PyPI publication.

For the v0.1.5 extraction, local macOS arm64 validation on 2026-09-23 passed `just check` and `just ci`,
including 274 Rust nextest tests, 188 doctests, notebook execution,
example validation and benchmark compilation. After test deduplication, `just check`
and all 28 retained Python tests passed again. The real offline release dry-run
for the next Cargo version proposed only Cargo metadata, citation and README changes;
it left the dependency-only Python environment and historical artifacts unchanged.

The v0.1.6 adoption also passed both gates on macOS arm64 on 2026-09-23, including
31 Python tests, 274 Rust nextest tests, 188 doctests, notebook execution, examples
and benchmark compilation. Authenticated online, explicit offline and unauthenticated
fallback scans reported no findings; the online SARIF command produced a valid
2.1.0 report from zizmor 1.30.1. The registry-only release command resolved under
its new cutoff. Workflow wiring is covered locally; hosted SARIF upload and the
native Linux/Windows runs still require GitHub Actions evidence.

Use `just check` during iteration and `just ci` for final readiness without immediately
repeating the smaller gate. The full gate remains configured for native Linux,
macOS and Windows. A local macOS arm64 pass does not prove native Linux or Windows
success. Live worktree measurement requires maintainer execution under the repository's
Git policy; live asset publication requires the next release pair. Local fixture evidence
must not be presented as either. No CodeRabbit review is part of these gates.
