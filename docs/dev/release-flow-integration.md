# Release flow integration

The [release guide](../RELEASING.md) and [recovery guide](../RECOVERING_RELEASES.md) follow RRT 0.3.6's shipped Cargo workflow. The Just recipes invoke the
locked controller. Each clean checkout uses a stable external controller environment so a fresh shell can resume the same journal.

| MCMC policy | What the shared commands verify |
| --- | --- |
| `tooling/measurement-release-signal.toml` | Both counterbalanced trials, all 22 workloads and the original acquired bytes. |
| `tooling/performance-publication.toml` | The predeclared trial-1 README selection. Preflight also reproduces the committed CSV and SVG. |
| `tooling/release-evidence.toml` | Exact main-push source, successful native validation, default and all-feature package verification, and signed Cargo archive. |
| `tooling/draft-receipt.toml` | The original tag-push writer, draft ID and journal. |
| `tooling/release-workflow.toml` | Staging and benchmark verification of the signed crate, archive, policy and acceptance. Review freezes the draft wording and asset inventory. |
| `pyproject.toml` publishing policy | Exact immutable GitHub release and crates.io checksum. The protected workflow authenticates the publication event and the verified dispatch attempt before upload. |

## Rehearsing the release

The MCMC candidate integration fixture interrupts the second trial, resumes the checkpoint, commits the report and accepts signed CI evidence.
It runs both hosted benchmark commands with all four assets and a substituted crate. The publishing fixture checks the immutable target and registry checksum.

RRT's public consumer fixtures exercise the provider operations in disposable repositories. With the v0.3.6 supplier source at `$RRT_SOURCE`,
run these from the prepared MCMC environment. The fixture scripts import the installed package and supply GitHub and crates.io responses locally.

```bash
uv run --locked --group dev python -I "$RRT_SOURCE/tests/releases/public_workflow_consumer.py" \
  TestMaintainerWorkflow.test_staging_controller_resumes_the_original_journal_across_processes
uv run --locked --group dev python -I "$RRT_SOURCE/tests/releases/public_registry_workflow_consumer.py" \
  TestRegistryWorkflows.test_cargo_release_stages_reviews_dispatches_resumes_and_verifies
```

The staging test checks the saved asset ID and original journal across separate processes. The registry test checks reviewed publication, a pending deployment
and a visible version after an uncertain upload. Conflicting provider records must fail before another dispatch.

## Release tracking

Record hosted timings, publication evidence and downstream resolution in the
release tracker for the version being published. For v0.5.3, implementation
issues #176, #182, #220, #223 and #231 are closed, and the
[completed validation record](https://github.com/acgetchell/markov-chain-monte-carlo/issues/229#issuecomment-7253342489)
contains the signed-source evidence, benchmark archive and registry checksum.
