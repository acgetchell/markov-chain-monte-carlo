# Release flow integration

The original integration for #220, #223 and #231 used published
[la-stack v0.5.4](https://github.com/acgetchell/la-stack/releases/tag/v0.5.4),
commit `560b8dd736cdc83441e888e36c25dc5ddc069fea`, and the registry
`research-repo-tools==0.2.9` distribution used for the original integration.
The [shared maintenance record](shared-maintenance-migration.md) tracks supplier upgrades.
The executable procedure lives in [RELEASING.md](../RELEASING.md).
The signed Cargo archive and reviewed RRT batch follow
[CDT's adoption in #336](https://github.com/acgetchell/causal-triangulations/pull/336).

## Command and ownership map

| Entry point | Shared work and retained boundary | Acceptance |
| --- | --- | --- |
| `performance-release` / `performance-resume` | Infer the pair for a fresh acquisition or reuse the original preparation when resuming. Freeze the external owner record and publisher receipt before report promotion. | Consumer acquisition and failure/retry fixtures |
| `performance-readme` | Publish the reviewed trial/row selection from the same retained run | Existing MCMC workload and publication-policy tests |
| `release-preflight COMMIT` | Compare the clean preparation commit with the original acquisition and reproduce the README section, CSV, and SVG | Candidate integration tests reject undeclared changes and stale generated files |
| `release-evidence` | Independently bind original measured source to clean final HEAD and signed native/package evidence; freeze named acceptance | Installed native verifier and candidate handoff tests; final main-push proof remains required |
| `release-status` | Inspect retained checkpoint, owner, acceptance, ref, and hosted state; print a continuation without advancing it | Disposable local and provider fixtures |
| `tag TAG [OWNER] [SELECTION] [--commit SHA] [--force]` | Require reviewed acceptance and run shared tag preflight with managed Cargo | Source-bound review, command wiring and failed-prerequisite tests |
| Tag push / Prepare GitHub release | Read-only `release assets plan`, checkout-free `release assets prepare-authenticated`, original run/attempt receipt and durable journal | Installed CLI path, real writer transport, partial-effect/recovery fixtures |
| `release-stage` / `release-benchmarks TAG` | Stage one batch with the canonical benchmark and signed crate; verify the same receipt in the exact tag workflow | Installed RRT receipt reader, retry/conflict and dispatch tests |
| `release-review TAG` / `release-publish TAG` | Freeze the original receipt digest after verification; RRT rechecks the exact inventory and publishes the draft | Real shared publication and operator-selection tests |
| Protected `crates-io` job | Same approval artifact and run attempt, signed archive reproduction, acceptance recheck, registry absence, then OIDC and Cargo upload | Shell failure guards, archive and frozen-selection tests |
| Post-upload `release-verify TAG [TARGET]` | Require the exact crates.io checksum to match the immutable release crate. The captured target also pins the release ID and tag commit. | Installed CLI regressions for checksum mismatch and release drift |
| `actions-check` / `update-actions` | Offline coupled pin validation and shared update with one policy/scope | Installed-package partial-pin rejection and CI wiring tests |

The release adapter follows the tagged reference protocol. MCMC declarations
retain its repository/crate identity, native Linux/macOS/Windows checks,
repository tooling and independent SARIF gates, scientific tests, and clean
default/all-feature Cargo verification. The measurement policy retains all 22
stepping workloads, two alternating paired trials and 100 raw samples per case.
README publication still selects all 13 unthinned workloads from trial 1.
The diagnostic workspace remains available. The v0.5.2 tag preserves the
[v1 evidence](https://github.com/acgetchell/markov-chain-monte-carlo/tree/v0.5.2/docs/performance/v1) and its
[original validation recipe](https://github.com/acgetchell/markov-chain-monte-carlo/blob/v0.5.2/justfile).

The final trusted main-push attempt retains the matching archive bytes from
the two package checks. The checkout-free signer authenticates the producer
artifact and signs its archive manifest. Registry approval reproduces the
signed archive and its tool identities in a disposable build container. The
upload image independently packages the read-only checkout before authentication.
A fresh instance receives the short-lived token for `cargo publish --locked --no-verify`.
RRT checks the registry checksum against the immutable crate.

The release path uses complete candidate archives with the full paired run. The
historical two-file asset inspector has its own command and evidence boundary.
See [GitHub Release Assets](../BENCHMARKING.md#github-release-assets).

## Validation and remaining hosted acceptance

Local checks run on macOS arm64. Fixtures replace provider/process boundaries;
they do not establish native Linux/Windows success, cold hosted setup time,
real scientific comparability or a live release handoff. No benchmark campaign,
tag, provider upload, publication or account-setting change is part of this adoption.

For the reviewed adoption revision, the maintainer must retain:

1. Required hosted repository tooling and native Linux/macOS/Windows results.
2. A complete original trusted main-push attempt containing native checks,
   default/all-feature package verification and signed evidence. On clean final
   main, run `just release-evidence` before creating any tag.
3. During the actual release, the Step 1 owner/raw bytes and final acceptance,
   authenticated draft receipt, staged receipt and review digest, verification run/attempt,
   and approval artifact/publication/registry evidence.
4. Cold bootstrap and composed-job elapsed time for the draft, verification
   and publication jobs, including setup and dependency authentication. Compare
   each measured duration with its own workflow job timeout to establish hosted
   margin.

## Release tracking

Record hosted timings, publication evidence and downstream resolution in the
release tracker for the version being published. For v0.5.3, implementation
issues #176, #182, #220, #223 and #231 are closed, and the
[completed validation record](https://github.com/acgetchell/markov-chain-monte-carlo/issues/229#issuecomment-7253342489)
contains the signed-source evidence, benchmark archive and registry checksum.
