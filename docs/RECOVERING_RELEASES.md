# Recovering an unfinished release

Restore the original checkout and `TAG` in the new shell. Use the acquisition directory recorded at
[benchmark acquisition (1.10)](RELEASING.md#110-acquire-the-paired-benchmarks), including its `RRT_RELEASE_ACQUISITION` override if set.
Run `just release-status` to locate the commit directory and its workflow receipts. For an uncertain write, check the recorded identity against the provider.

## Choose a recovery path

| Where the release stopped | Recovery instructions |
| --- | --- |
| Setup, authentication or a mid-release update | [Environment](#recover-the-release-environment) · [Unintended update](#recover-after-an-unintended-update) |
| Release branch, metadata, changelog, dependency receipts or tests | [Branch and metadata](#recover-the-branch-metadata-or-notes) · [Release checks](#recover-the-release-checks) |
| Paired benchmarks or generated outputs | [Acquisition](#recover-the-benchmark-acquisition) · [Report](#recover-report-promotion) · [README, CSV and SVG](#recover-the-readme-publication) |
| Staging, staged review, commit or dry run | [Index and commit](#recover-candidate-staging-and-commit) · [Preflight and packaging](#recover-the-release-commit-checks) |
| Local gates, branch push or PR | [Push gates](#recover-the-push-gates) · [Release PR](#recover-the-release-pr) |
| Merge checkout, main CI, acceptance or backup | [Commit](#check-out-the-release-commit) · [CI and acceptance](#recover-the-original-signed-evidence) · [Backup](#preserve-the-accepted-evidence) |
| Tag push, draft writer or partial staging | [Tag](#reconcile-the-tag-push) · [Writer](#recover-draft-preparation) · [Staging journal](#recover-staging) |
| Benchmark dispatch, draft inspection or review | [Benchmark run](#recover-the-benchmark-dispatch) · [Draft and review](#recover-draft-inspection-and-review) |
| GitHub publication or its verification receipt | [Release](#recover-github-publication) · [Original event](#recover-the-published-event-receipt) |
| crates.io dispatch, approval or upload | [Registration](#recover-the-publisher-registration) · [Registry workflow](#recover-registry-approval-and-upload) |
| Registry checksum, downstream build or release record | [Checksum](#recover-downstream-verification) · [Consumer](#verify-a-fresh-cargo-consumer) · [Tracker](#recover-the-release-record) |
| Merged branch still present | [Branch cleanup](#recover-branch-cleanup) |

## Recover the release environment

In a fresh shell, restore `TAG`, the checkout and the matching external handoff. `git --no-pager status --short --branch` identifies the branch and local
changes. Check `uv --version` against `[tool.uv].required-version`. Return to [environment setup (1.1)](RELEASING.md#11-prepare-the-environment) to restore the
pinned tools. If setup passed, restore the maintainer’s GitHub session and repeat [the access check (1.2)](RELEASING.md#12-check-github-access) before using it
for a release operation.

## Recover after an unintended update

Inspect the changes before continuing.

```bash
git --no-pager status --short --branch
git --no-pager diff HEAD -- pyproject.toml uv.lock Cargo.toml Cargo.lock benches/diagnostic_backends/Cargo.lock dependency-sources.toml
```

Restore the reviewed manifests, locks, tool versions and any release metadata from the intended branch or merge commit.
Repeat [setup (1.1)](RELEASING.md#11-prepare-the-environment) with its pinned `uv` and run `just tools-check`. If the update touched measured inputs, follow
[benchmark recovery](#recover-the-benchmark-acquisition) before resuming the first unfinished substep.

## Recover the branch, metadata or notes

- **Branch.** Inspect `git --no-pager branch --list "release/$TAG"`. If absent, return to [branch creation (1.3)](RELEASING.md#13-create-the-release-branch). If
  present, confirm the intended base and switch to that branch with a clean checkout.
- **Metadata.** Inspect both Cargo manifests and locks, the installation examples and `CITATION.cff`. Complete
  [the metadata update (1.4)](RELEASING.md#14-update-the-release-metadata) for the same tag.
- **Notes.** If the metadata agrees, return to [changelog generation (1.5)](RELEASING.md#15-generate-the-release-notes) using the prepared citation date. Review
  the entry and any rotated archives.

## Recover the release checks

- **Build receipt missing.** Restore the build prerequisites and repeat [dependency receipt generation (1.6)](RELEASING.md#16-build-the-dependency-receipts) for
  both locked Cargo graphs and the Python environment.
- **Provenance mismatch.** Compare the reported dependency with its reviewed lock and source. Once reconciled, repeat
  [published dependency verification (1.7)](RELEASING.md#17-verify-the-published-dependencies).
- **Version or date mismatch.** Correct the prepared metadata, regenerate its notes if needed, then repeat
  [the version and date check (1.8)](RELEASING.md#18-check-the-release-version-and-date).
- **Failed or interrupted tests.** Preserve the original failing inputs and assertions, correct the cause, and rerun
  [the release tests (1.9)](RELEASING.md#19-run-the-release-tests) on the candidate.

## Recover the benchmark acquisition

Read `just release-status` at the measured revision. Check the recorded identities, toolchain and the original `target/bench-reports/release-checkpoint`. With a
partially completed pair, return to [benchmark acquisition (1.10)](RELEASING.md#110-acquire-the-paired-benchmarks) using `just performance-release --resume`. It
reuses the completed measurements. If the raw run and manifest already exist, go directly to [report promotion](#recover-report-promotion).

If HEAD or a correctness input changed, preserve any promoted outputs and verify the backup of the previous acquisition owner if it exists. An interruption
during timing can leave only the preparation and checkpoint. Keep those files for the old candidate. To start a corrected acquisition, select a fresh owner
outside the checkout.

```bash
ROOT=$(git --no-pager rev-parse --show-toplevel) &&
  RECOVERY=$(mktemp -d "$(dirname "$ROOT")/mcmc-acquisition.XXXXXX") &&
  export RRT_RELEASE_ACQUISITION="$RECOVERY/acquisition" &&
  printf '%s\n' "$RRT_RELEASE_ACQUISITION"
```

Record the printed absolute path in the release tracker **before moving scratch files or starting measurement**. In each new shell, export
`RRT_RELEASE_ACQUISITION` with that saved value. Archive the old scratch directory once, preserving its preparation, checkpoint and any raw files together.

```bash
ROOT=$(git --no-pager rev-parse --show-toplevel) && cd "$ROOT" &&
  ARCHIVE="$(dirname "${RRT_RELEASE_ACQUISITION:?Restore the recorded path}")/previous-bench-reports" &&
  if test -d target/bench-reports; then
    test ! -e "$ARCHIVE" && mv target/bench-reports "$ARCHIVE"
  fi
```

Once the scratch paths are free, return to [acquisition (1.10)](RELEASING.md#110-acquire-the-paired-benchmarks) and run `just performance-release`.
It creates the selected owner and writes the corrected checkpoint and raw pair under `target/bench-reports/`. If interrupted, resume
[this acquisition (1.10)](RELEASING.md#110-acquire-the-paired-benchmarks) with `just performance-release --resume`. Keep the same owner for
[promotion](#recover-report-promotion), [committed preflight (1.17)](RELEASING.md#117-verify-the-committed-benchmark-evidence)
and [signed acceptance (2.3)](RELEASING.md#23-accept-the-signed-evidence).

## Recover report promotion

At the measured revision, compare `preparation.json`, `performance.run.json` and `performance.evidence.json` under `target/bench-reports/` with the
original acquisition. If both raw files and the preparation agree, promote them again without timing.

```bash
just performance capture tooling/performance-release.toml --release-intent --promote
```

Reconcile any conflicting file with the original backup. Return to [report verification (1.11)](RELEASING.md#111-verify-the-promoted-report) before regenerating
the README.

## Recover the README publication

Check the promoted run and `tooling/performance-publication.toml` at the measured revision. Repeat
[the README preview (1.12)](RELEASING.md#112-preview-the-readme-measurements) against the retained trial-1 selection. If output is absent or partial, repeat
[the README update (1.13)](RELEASING.md#113-update-the-readme-measurements) and review the table, CSV and SVG together. Keep the 22-workload archive intact.

## Recover candidate staging and commit

Inspect the working tree, index and latest commit before repeating a write.

```bash
git --no-pager status --short --untracked-files=all
git --no-pager diff --cached --name-status
git --no-pager log -1 --oneline --stat
```

- **Files missing from the index or unrelated files staged.** Preserve unrelated work, reconcile the reviewed file list and return to
  [candidate staging (1.14)](RELEASING.md#114-stage-the-candidate-files).
- **Review interrupted or the index changed.** Repeat [the complete staged-diff review (1.15)](RELEASING.md#115-review-the-staged-diff), including added run
  records and deleted files.
- **Commit outcome unknown.** Compare HEAD and the index with the reviewed diff. If the candidate is still staged, return to
  [the candidate commit (1.16)](RELEASING.md#116-commit-the-candidate). If HEAD already contains it and the tree is clean, go directly to
  [benchmark preflight (1.17)](RELEASING.md#117-verify-the-committed-benchmark-evidence).

## Recover the release commit checks

For a preflight failure, compare each reported path with the acquisition. Reproduce declared outputs from the original measurements at the measured revision. If
source or an undeclared path changed, including documentation, [acquire the corrected candidate](#recover-the-benchmark-acquisition). Review, stage and commit
corrected outputs before repeating [benchmark preflight (1.17)](RELEASING.md#117-verify-the-committed-benchmark-evidence) on the clean commit.

If Cargo packaging failed, inspect the default and all-feature archive or build diagnostics. Resolve the discrepancy, recheck any affected acquisition,
then repeat [the Cargo dry run (1.18)](RELEASING.md#118-dry-run-cargo-publication).

## Recover the push gates

Compare the outgoing commit with the SHA covered by each gate. On the same content, resume the first interrupted gate at
[security (1.19)](RELEASING.md#119-run-the-security-checks), [local CI (1.20)](RELEASING.md#120-run-local-ci) or
[local review (1.21)](RELEASING.md#121-review-the-outgoing-changes). Verify findings against the source. For a changed candidate, repeat all three gates before
pushing. Follow the [local review procedure](dev/DEVELOPING.md#local-coderabbit-review) for partial reviews or a request for paid continuation.

## Recover the release PR

```bash
git --no-pager rev-parse HEAD
git --no-pager ls-remote --heads origin "refs/heads/release/$TAG"
gh pr list --head "release/$TAG" --base main --state all --json number,state,isDraft,url,headRefOid,mergeCommit
```

- If the remote confirms absence, return to [the branch push (1.22)](RELEASING.md#122-push-the-release-branch). If the remote tip differs from the reviewed
  candidate, reconcile the commits first.
- If the branch matches and no PR exists, return to [PR creation (1.23)](RELEASING.md#123-open-the-release-pr). If the draft already exists, use its number and
  [mark it ready (1.24)](RELEASING.md#124-mark-the-pr-ready-for-review) when reviewed.
- For an open, ready PR, resume [hosted checks and reviews (1.25)](RELEASING.md#125-wait-for-the-pr-checks-and-reviews) on its head SHA. Once approved, return
  to [merge (1.26)](RELEASING.md#126-merge-the-release-pr).
- If merged, keep its full merge SHA and [check out that commit (2.1)](RELEASING.md#21-check-out-the-release-commit). If closed unmerged, inspect the PR history
  before reopening it.

## Check out the release commit

Confirm the merged PR’s base is `main` and read its full `mergeCommit.oid`. If `main` advanced, fetch `origin/main` and check out that verified SHA detached in
the clean release checkout. Compare `git --no-pager rev-parse HEAD` with the PR again at
[release commit checkout (2.1)](RELEASING.md#21-check-out-the-release-commit). Use that commit through publication.

## Recover the original signed evidence

At [main CI (2.2)](RELEASING.md#22-wait-for-ci-on-the-merge-commit), locate the original push for the full merge SHA and both required SARIF results. Wait for a
complete successful native attempt and its checkout-free signer. At [evidence acceptance (2.3)](RELEASING.md#23-accept-the-signed-evidence), rerun
`just release-evidence` on the same clean commit. Before the final rename, `evidence/` is absent. After it, RRT revalidates the saved `selection.json`,
`acceptance.json` and original ZIPs against the live identities.

If only benchmark acceptance failed, confirm the selected native attempt and unexpired artifacts, restore the original acquisition inputs and retry in place.
If original files are damaged, follow [evidence backup and restoration](#preserve-the-accepted-evidence).

**Renewal before tagging.** First [check both tag refs](#reconcile-the-tag-push). For expired or changed native evidence, obtain and independently review a
complete signed main attempt on the same commit. With maintainer approval, move the entire previous commit directory from `just release-status` to an unused
sibling. Preserve its native ZIPs, benchmark acceptance, original acquisition and independent digests. Repeat
[evidence acceptance (2.3)](RELEASING.md#23-accept-the-signed-evidence) and [the backup (2.4)](RELEASING.md#24-back-up-the-accepted-evidence) before creating
the tag.

For an existing unpublished draft, compare its original tag-push receipt with any renewed selection. If the receipt names the old evidence or is unavailable,
preserve the draft, receipts and transfer for reconciliation. A replacement candidate needs its own pre-tag acceptance and original draft-writer receipt.

## Preserve the accepted evidence

Return to [the evidence backup (2.4)](RELEASING.md#24-back-up-the-accepted-evidence) and compare the complete copy with the commit directory printed by
`just release-status`. Preserve the layout and exact bytes, including every ZIP. If restoration is needed, wait for all handoff users to finish, prepare the
complete original directory from an independent backup in a sibling location, and move the damaged directory aside before replacing it. Rerun
[evidence acceptance (2.3)](RELEASING.md#23-accept-the-signed-evidence) on the restored selection.

## Reconcile the tag push

```bash
git --no-pager rev-parse HEAD
git --no-pager show-ref --verify "refs/tags/$TAG"
git --no-pager ls-remote origin "refs/tags/$TAG" "refs/tags/$TAG^{}"
```

If both lookups confirm absence, resume [local tag creation (2.5)](RELEASING.md#25-create-the-annotated-tag). If only the local annotated tag exists, inspect
its annotation and peeled commit and rerun `just release-evidence`. When it matches the accepted commit and the remote confirms absence, resume
[the explicit tag push (2.6)](RELEASING.md#26-push-the-annotated-tag). If tag objects and peeled commits match on both sides,
[wait for the original draft writer (2.7)](RELEASING.md#27-wait-for-draft-preparation). Preserve conflicting refs for reconciliation.

### Renew evidence for a local-only tag

If the saved evidence expired before the push, pause other publishers. Confirm from GitHub that the tag was never pushed,
there is no release or preparation run for it, and the registry version is absent. An unavailable provider or evidence of
an earlier push requires reconciliation with that provider. With maintainer approval, preserve the original annotated object
under a local recovery ref and remove only the original local tag. Run this on the clean reviewed commit.

```bash
(
  set -eu
  remote=$(git ls-remote --refs origin "refs/tags/${TAG:?}")
  test -z "$remote"
  old=$(git rev-parse --verify "refs/tags/$TAG^{tag}")
  test "$(git rev-parse "$old^{commit}")" = "$(git rev-parse HEAD)"
  printf 'create refs/release-recovery/%s/%s %s\ndelete refs/tags/%s %s\n' "$TAG" "$old" "$old" "$TAG" "$old" |
    git update-ref --stdin
)
```

After the transaction, [renew the evidence](#recover-the-original-signed-evidence) and retain the old handoff. Return to
[tag creation (2.5)](RELEASING.md#25-create-the-annotated-tag), then [the tag push (2.6)](RELEASING.md#26-push-the-annotated-tag).

## Recover draft preparation

Return to [draft preparation (2.7)](RELEASING.md#27-wait-for-draft-preparation) and inspect the original tag-push run, its `verify` job, preparation handoff,
writer journal and receipt. If the writer lost its creation response, independently confirm the original numeric release ID from the creation or provider audit
record. At [staging (2.8)](RELEASING.md#28-stage-the-signed-crate-and-benchmark-assets), pass both IDs.

```bash
just release-stage --recover-draft "$WRITER_RUN_ID" "$ORIGINAL_RELEASE_ID"
```

Keep the writer and release IDs. Supply the same `--recover-draft "$WRITER_RUN_ID" "$ORIGINAL_RELEASE_ID"` arguments at
[draft review (2.12)](RELEASING.md#212-record-the-draft-review) and [GitHub publication (2.13)](RELEASING.md#213-publish-the-github-release). Without an
authenticated original ID and handoff, retain the records for reconciliation.
[Original writer evidence](https://github.com/acgetchell/research-repo-tools/blob/main/docs/PREPARING_DRAFTS.md#stage-after-the-original-writer-lost-the-creation-response).

## Recover staging

For a TLS timeout, missing `draft/target.json` or partial upload, reopen the same clean checkout and external handoff. Use `just release-status` and compare the
draft ID with the tag-push receipt. Return to [asset staging (2.8)](RELEASING.md#28-stage-the-signed-crate-and-benchmark-assets). RRT confirms already uploaded
asset IDs and bytes and resumes the missing entries. Preserve the journal, target and transfer on any competing draft, extra asset or changed ID or digest.

`just --evaluate release_environment` prints the stable controller path under `../release-handoffs/.controllers/`. Keep its original environment, resolver
settings and managed Cargo cache. For an older staging record missing `staged-content.sha256`, repeat staging to capture the draft wording, then inspect it.
For a release begun with the retired MCMC adapter, use the original tag checkout, lock, owner and journals.
[Historical recovery instructions](dev/release-recovery.md).

## Recover the benchmark dispatch

At [benchmark dispatch (2.9)](RELEASING.md#29-dispatch-benchmark-verification), repeat `just release-benchmarks "$TAG"` to print the retained run URL. If
GitHub’s response was lost, keep `benchmark-dispatch.json` in the commit directory printed by `just release-status`. Identify the original run for this tag and
commit, then restore its receipt.

```bash
just release-benchmarks "$TAG" --recover-run "$BENCHMARK_RUN_ID"
```

The command checks that run’s original inputs against the journal. If multiple runs match, restore `benchmark-dispatch.run.json` from an independent backup.
Its `run` field is the original integer ID and `request_sha256` hashes the exact request bytes. For a confirmed provider rejection before run creation,
see [rejected dispatches](#retry-a-rejected-dispatch).

Return to [benchmark verification (2.10)](RELEASING.md#210-wait-for-benchmark-verification) on the recovered run. If verification failed, compare the crate
with the signed manifest and the archive, policy and acceptance with the staged transfer. Preserve any conflicting evidence for investigation.

If the original run ended in failure, cancellation or timeout with matching inputs, hold draft review and publication. Save the run ID, attempt, logs, both
dispatch records and the unchanged draft and signed handoff. RRT 0.3.6 binds review and publication to attempt 1 of that run. Reopening the dispatch returns
its existing receipt, and a GitHub rerun increments the attempt. Keep the original journal in place while the shared controller's recovery is tracked in
[RRT #351](https://github.com/acgetchell/research-repo-tools/issues/351).
[Benchmark receipt format](https://github.com/acgetchell/research-repo-tools/blob/main/docs/REUSING_BENCHMARKS.md#recover-a-lost-benchmark-dispatch-response).

## Recover draft inspection and review

Return to [draft inspection (2.11)](RELEASING.md#211-inspect-the-draft) using the original draft ID. Compare its title and notes with the changelog and its full
asset inventory with the staged transfer. Reconcile changes to wording, IDs, sizes or digests before approving. If review alone was interrupted, return to
[recording the review (2.12)](RELEASING.md#212-record-the-draft-review) in the same maintainer session and check its frozen inventory. Use the original writer
IDs if the draft required recovery.

## Recover GitHub publication

Read the numeric release ID in `target.json` and inspect that release on GitHub. If the same draft is mutable and still matches the frozen review, return to
[GitHub publication (2.13)](RELEASING.md#213-publish-the-github-release). If the same immutable release already has all reviewed asset IDs and bytes, continue
at [published-event verification (2.14)](RELEASING.md#214-verify-the-published-event). Hold publication and registry dispatch if the ID, tag or inventory
differs.

## Recover the published event receipt

At [published-event verification (2.14)](RELEASING.md#214-verify-the-published-event), inspect attempt 1 of **Verify published GitHub release** for the
immutable release ID, tag and commit. A successful first attempt requires its original receipt artifact. If setup failed before verification and receipt upload,
the frozen acquisition, staging transfer and signed native acceptance can authenticate the original event. Set `PUBLISHED_EVENT_RUN` to its numeric run ID and
`TARGET_DIR` to the Cargo target directory at the exact release checkout.

```bash
uv run --locked --only-group tooling research-repo-tools toolchain run --tool cargo -- \
  cargo package --locked --no-verify --package markov-chain-monte-carlo --target-dir "${TARGET_DIR:?}"
just release-recover-event "$TAG" --run-id "$PUBLISHED_EVENT_RUN" --target-dir "$TARGET_DIR"
```

Keep the immutable release and hold dispatch if the original event is unavailable, verification itself failed, or the reviewed assets or signed evidence differ.
A later attempt cannot supply the first attempt’s approval. Once the receipt verifies,
[confirm Trusted Publishing (2.15)](RELEASING.md#215-confirm-cratesio-trusted-publishing).

If verification passed and receipt upload failed, the job retries the upload once in the same attempt. After an uncertain response it tries up to three
downloads into fresh directories. A successful download must match the original bytes. If retention still fails, hold crates.io dispatch and keep the
original run, release ID, tag, commit, artifact metadata and signed handoff.
Recovery after that attempt has ended is tracked in [RRT #352](https://github.com/acgetchell/research-repo-tools/issues/352).

## Recover the publisher registration

Compare the crate’s registration on crates.io and GitHub’s deployment environment with the [repository’s publisher settings](dev/crates-io-publishing.md).
Correct the repository, workflow filename, environment or reviewer settings as needed and repeat
[the registration check (2.15)](RELEASING.md#215-confirm-cratesio-trusted-publishing) before dispatch.

## Recover registry approval and upload

- **Dispatch outcome unknown.** At [registry dispatch (2.16)](RELEASING.md#216-dispatch-the-cratesio-workflow), `just release-upload "$TAG"` reconciles the
  saved request and returns the existing run URL. If the dispatch response was lost, wait for the original verification job’s dispatch-input receipt, then
  repeat the command. If that receipt was never retained, restore the original local `.run.json` from a trusted handoff backup. Preserve conflicting inputs.
- **Verification running.** Return to [registry verification (2.17)](RELEASING.md#217-wait-for-registry-verification). Match the selected run ID and attempt.
  For a failed verify job, inspect whether any attempt reached the publisher before considering a retry.
- **Deployment pending.** Open the existing run and return to [approval (2.18)](RELEASING.md#218-approve-the-cratesio-deployment) for its verified attempt.
- **Upload running or uncertain.** Check the original publisher at [the upload (2.19)](RELEASING.md#219-wait-for-the-crate-upload). If its outcome is unknown,
  run `just release-registry "$TAG" --expect present`. If the version exists, compare the checksum at
  [registry checksum verification (2.20)](RELEASING.md#220-verify-the-registry-checksum). A match completes the upload. A conflicting checksum requires
  maintainer reconciliation.

If the original dispatch reached the publisher, confirm it has stopped and use its retained numeric `REGISTRY_RUN_ID`. Once a lookup confirms absence,
rerun **all jobs on that same dispatch**.

```bash
just release-registry "$TAG" --expect absent && gh run rerun "${REGISTRY_RUN_ID:?Set the original registry dispatch ID}"
```

Wait for [verification on the new attempt (2.17)](RELEASING.md#217-wait-for-registry-verification), then reopen it with `just release-upload "$TAG"` and
[approve that attempt (2.18)](RELEASING.md#218-approve-the-cratesio-deployment).

If every previous attempt failed `verify` and skipped `publish`, restore the failed prerequisite. With the exact version confirmed absent, supply the
latest failed run’s ID to `just release-upload "$TAG" "$FAILED_RUN_ID"`. RRT checks the run history and registry absence before requesting a new dispatch.
For an explicit rejection before GitHub created a run, follow [rejected dispatches](#retry-a-rejected-dispatch).

If `verify` was canceled or timed out before any publisher started, inspect the job conclusions for every attempt and the exact registry version.
If the version is present, [verify its checksum (2.20)](RELEASING.md#220-verify-the-registry-checksum). If it is absent and every publisher was skipped,
hold the upload and retain the original dispatch inputs, run ID and attempt history for the RRT maintainer. RRT 0.3.6 requires a failed verifier for a
replacement dispatch or a previously started publisher for a same-run retry.

### Retry a rejected dispatch

If GitHub explicitly rejected the workflow dispatch before creating a run (for example, HTTP 401 for an expired credential),
save the response, correct its cause, and recheck the workflow history for the exact tag and commit. For a registry dispatch, also confirm the
version is absent. Coordinate with other publishers before moving the request. Keep the claim in place for timeouts, lost responses, an existing
run receipt, or any uncertainty about whether GitHub accepted the request.

For a confirmed rejection with no new run or receipt, set `REQUEST` to the original journal path printed by the failed command.
Archive that single request in a new directory beside it. Keep the reviewed transfer and all earlier run receipts in place.

```bash
test -f "$REQUEST" && test ! -e "${REQUEST%.json}.run.json" && \
  REJECTED=$(mktemp -d "$(dirname "$REQUEST")/rejected-dispatch.XXXXXX") && \
  mv "$REQUEST" "$REJECTED/"
```

After the move succeeds, return to the original [benchmark dispatch (2.9)](RELEASING.md#29-dispatch-benchmark-verification) or
[crates.io dispatch (2.16)](RELEASING.md#216-dispatch-the-cratesio-workflow) with the same arguments. Keep the rejection and archived request.

## Recover downstream verification

Repeat [the registry checksum check (2.20)](RELEASING.md#220-verify-the-registry-checksum) against the same immutable release and exact crates.io version. If
visibility is delayed, keep the original upload receipt and recheck. If the digest differs, preserve both digests, the release ID and upload attempt for
reconciliation. After a match, test the consumer.

## Verify a fresh Cargo consumer

Repeat [the consumer check (2.21)](RELEASING.md#221-test-the-published-crate) in a fresh project and Cargo home using the same exact version. Record which of
default or expanded features failed and the Cargo diagnostic. A matching published checksum and a consumer failure belong in the release tracker for
investigation.

## Recover the release record

If the Zenodo record is delayed, keep the verified crates.io checksum and return to [Zenodo verification (2.22)](RELEASING.md#222-verify-the-zenodo-record) when
the record appears. For missing tracker evidence, recover the original run IDs, hashes and consumer results, then return to
[tracker completion (2.23)](RELEASING.md#223-complete-the-release-tracker).

## Recover branch cleanup

Compare the release PR’s merged head SHA with the local branch at [local cleanup (2.24)](RELEASING.md#224-remove-the-merged-release-branch-locally) and the
remote branch at [GitHub cleanup (2.25)](RELEASING.md#225-remove-the-merged-release-branch-on-github). An absent branch is already clean. Preserve any moved tip
or unmerged local commits for inspection.
