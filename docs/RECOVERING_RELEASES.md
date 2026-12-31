# Recovering an unfinished release

Use the same step number as in [Releasing markov-chain-monte-carlo](RELEASING.md#contents). Resume at the first unfinished command.
If a response was lost, check the original ID and provider state before repeating a write. Keep every journal and receipt while the outcome is uncertain.

Restore the release checkout, `TAG`, `RELEASE_TRACKER` and the recorded paths and IDs for the current step. For the default acquisition, keep the sibling
`release-handoffs/` directory. For a custom owner, export `RRT_RELEASE_ACQUISITION` with its original absolute path.

After merge, restore `RELEASE_COMMIT` and run `just release-status` there. After evidence acceptance, set `COMMIT_DIR` to the printed directory,
restore `RELEASE_BACKUP` and run the [backup function block in 2.1](RELEASING.md#21-accept-signed-evidence) in the new shell.
If the handoff is damaged, [restore the original evidence](#preserve-the-accepted-evidence) first.

## Choose a recovery path

| [Prepare the release PR](#preparing-the-release-pr) | [Publish after merge](#publishing-after-merge) |
| --- | --- |
| [1.1 Start the release branch](#11-start-the-release-branch) | [2.1 Accept signed evidence](#21-accept-signed-evidence) |
| [1.2 Verify metadata and dependencies](#12-verify-metadata-and-dependencies) | [2.2 Tag the reviewed commit](#22-tag-the-reviewed-commit) |
| [1.3 Acquire and back up benchmarks](#13-acquire-and-back-up-benchmarks) | [2.3 Verify the original draft](#23-verify-the-original-draft) |
| [1.4 Review and commit the candidate](#14-review-and-commit-the-candidate) | [2.4 Stage and verify the assets](#24-stage-and-verify-the-assets) |
| [1.5 Run the push gates](#15-run-the-push-gates) | [2.5 Review and publish on GitHub](#25-review-and-publish-on-github) |
| [1.6 Open and merge the release PR](#16-open-and-merge-the-release-pr) | [2.6 Request publication to crates.io](#26-request-publication-to-cratesio) |
|  | [2.7 Approve and watch the upload](#27-approve-and-watch-the-upload) |
|  | [2.8 Check the published crate](#28-check-the-published-crate) |
|  | [2.9 Complete the release](#29-complete-the-release) |

[Changed inputs after measurement](#correct-a-candidate-after-acquisition) · [Rejected dispatch](#retry-a-rejected-dispatch) ·
[Uncertain upload](#recover-registry-approval-and-upload)

## Preparing the release PR

### 1.1 Start the release branch

#### Recover the release environment

Check the checkout, `origin`, authenticated maintainer and open release tracker. Match `uv --version` to `[tool.uv].required-version` and use `just setup`
with the reviewed pins. If authentication failed, restore access and repeat `gh auth status`.

```bash
git --no-pager status --short --branch
git --no-pager branch --list "release/$TAG"
```

If the branch exists, verify its base and resume there. Otherwise, confirm that the maintenance PR merged and start from a clean, current `main`.

#### Recover after an unintended update

```bash
git --no-pager diff HEAD -- pyproject.toml uv.lock Cargo.toml Cargo.lock \
  benches/diagnostic_backends/Cargo.toml benches/diagnostic_backends/Cargo.lock dependency-sources.toml
```

Preserve the diff. Restore the reviewed manifests, locks, tools and release metadata from the intended branch or merge commit.
Run `just setup && just tools-check`. If measured inputs changed, [reconcile the acquisition](#correct-a-candidate-after-acquisition).

[Resume at 1.1](RELEASING.md#11-start-the-release-branch).

### 1.2 Verify metadata and dependencies

#### Recover the branch, metadata or notes

Confirm the [release branch](#11-start-the-release-branch) and intended tag. Compare both Cargo manifests and lockfiles, installation examples and
`CITATION.cff`. Finish `just update-version "$TAG"` if needed. When the metadata agrees, regenerate missing or stale notes with
`just changelog-release "$TAG"` using the prepared citation date. Review the entry and any rotated archives.

#### Recover the release checks

- **Version or date mismatch.** Correct the metadata, regenerate the notes and repeat `just release-version-check`.
- **Missing receipt.** Restore build prerequisites and repeat `just release-dependency-builds` for both locked Cargo graphs and the Python environment.
- **Provenance mismatch.** Reconcile the reported dependency with the reviewed lock and source before repeating `just release-dependencies`.
- **Failed tests.** Preserve the original inputs and assertions, correct the cause and repeat `just test-all`.

[Resume at 1.2](RELEASING.md#12-verify-metadata-and-dependencies).

### 1.3 Acquire and back up benchmarks

#### Recover the benchmark acquisition

At the measured revision, check `just release-status`, the original host and toolchain, `target/bench-reports/preparation.json` and
`target/bench-reports/release-checkpoint`. Choose the first applicable path.

- **Inputs changed.** [Prepare a corrected acquisition](#correct-a-candidate-after-acquisition).
- **Report already promoted.** Verify it with `just performance-check` and finish the backup below.
- **Raw run and manifest present.** [Recover promotion](#recover-report-promotion) without timing again.
- **Pair interrupted.** Run `just performance-release --resume` with the original checkpoint. It preserves completed pairs and repeats the interrupted pair
  in its declared order.
- **Prepared but timing never started.** Confirm the saved plan and run `just performance-release` once. If preparation never completed, reconcile partial
  files with the original owner before restarting preparation.

#### Recover report promotion

Compare `preparation.json`, `performance.run.json` and `performance.evidence.json` under `target/bench-reports/` with the original acquisition.
Resolve any conflict against the backup. When all three agree, promote the retained pair at the measured revision.

```bash
just performance capture tooling/performance-release.toml --release-intent --promote && just performance-check
```

**Interrupted backup.** Check the complete original directory against the copy with `diff -qr "$ACQUISITION" "$RELEASE_BACKUP/acquisition"`.
Keep partial copies separate and make a fresh verified copy if needed. Retain the original owner for preflight and signed acceptance.

#### Correct a candidate after acquisition

For a changed measured revision, source, harness or undeclared path, including documentation, preserve the old preparation, checkpoint, raw files
and promoted outputs. Verify the original backup if available. Select a fresh acquisition directory outside the checkout.

```bash
ROOT=$(git --no-pager rev-parse --show-toplevel) &&
  RECOVERY=$(mktemp -d "$(dirname "$ROOT")/mcmc-acquisition.XXXXXX") &&
  export RRT_RELEASE_ACQUISITION="$RECOVERY/acquisition" &&
  printf '%s\n' "$RRT_RELEASE_ACQUISITION"
```

Save the printed absolute path privately **before moving scratch files or starting measurement**. In each new shell, export
`RRT_RELEASE_ACQUISITION` with that saved value. Archive the old scratch directory once, preserving its preparation, checkpoint and any raw files together.

```bash
ROOT=$(git --no-pager rev-parse --show-toplevel) && cd "$ROOT" &&
  ARCHIVE="$(dirname "${RRT_RELEASE_ACQUISITION:?Restore the recorded path}")/previous-bench-reports" &&
  if test -d target/bench-reports; then
    test ! -e "$ARCHIVE" && mv target/bench-reports "$ARCHIVE"
  fi
```

Review the corrected inputs and dependency receipts. With the scratch paths free, start a fresh preparation and acquisition under the new owner.
Use that same directory for any resume, promotion, [preflight](#15-run-the-push-gates) and [signed acceptance](#21-accept-signed-evidence).

[Resume at 1.3](RELEASING.md#13-acquire-and-back-up-benchmarks).

### 1.4 Review and commit the candidate

#### Recover the README publication

At the measured revision, check the promoted run and `tooling/performance-publication.toml`. Repeat `just performance-readme --preview` for trial 1's
13 unthinned workflows. For missing or partial output, run `just performance-readme` and review the table, CSV and SVG together.
Keep the full 22-workload archive intact.

#### Recover candidate staging and commit

```bash
git --no-pager status --short --untracked-files=all
git --no-pager diff --cached --name-status
git --no-pager log -1 --oneline --stat
```

- **Index incomplete or changed.** Preserve unrelated work. Reconcile the reviewed file list and repeat the full staged-diff review, including additions
  and deletions.
- **Commit outcome uncertain.** Compare HEAD and the index with the reviewed diff. Commit only if the candidate remains staged and uncommitted.
  If HEAD contains the candidate and the tree is clean, record `PREPARATION_SHA` and continue to [preflight](RELEASING.md#15-run-the-push-gates).

[Resume at 1.4](RELEASING.md#14-review-and-commit-the-candidate).

### 1.5 Run the push gates

#### Recover the release commit checks

If `just release-preflight` fails, compare each reported path with the original acquisition. Reproduce declared outputs at the measured revision.
For changed inputs outside those outputs, [prepare a corrected acquisition](#correct-a-candidate-after-acquisition).
Review, stage and commit corrections before repeating preflight on a clean commit.

For a failed `just publish-check`, compare the default and all-feature archives and build diagnostics. Resolve the discrepancy,
recheck any affected acquisition and repeat the package check.

#### Recover the push gates

Compare the outgoing SHA and local content with each completed gate. For unchanged content, resume at the interrupted gate, in order
`just security`, `just ci`, then `just review origin/main`. Verify findings against the source. A changed candidate needs all three gates again.
For an incomplete review or paid continuation request, stop and follow the [local review procedure](dev/DEVELOPING.md#local-coderabbit-review).

[Resume at 1.5](RELEASING.md#15-run-the-push-gates).

### 1.6 Open and merge the release PR

#### Recover the release PR

```bash
git --no-pager rev-parse HEAD
git --no-pager ls-remote --heads origin "refs/heads/release/$TAG"
gh pr list --head "release/$TAG" --base main --state all --json number,state,isDraft,url,headRefOid,mergeCommit
```

- **Already merged.** Record the PR number, head and full merge SHA. Continue to [signed evidence](RELEASING.md#21-accept-signed-evidence).
- **Open PR.** Confirm the head matches `PREPARATION_SHA`. Review the existing draft before marking it ready. For a ready PR, wait for checks,
  reviews and any merge queue. Investigate a closed, unmerged PR before reopening it.
- **No PR.** If the remote confirms the branch is absent, resume the push after verifying the gates. If the branch matches, open the draft.
  Reconcile a different remote tip before pushing.

[Resume at 1.6](RELEASING.md#16-open-and-merge-the-release-pr).

## Publishing after merge

### 2.1 Accept signed evidence

#### Check out the release commit

Check `gh pr view "$RELEASE_PR" --json state,baseRefName,mergeCommit` for a merge into `main`.
If `main` advanced, set `RELEASE_COMMIT` to the PR's full `mergeCommit.oid`. From a clean release checkout, fetch the branch and detach at that SHA.

```bash
git fetch origin main && git switch --detach "${RELEASE_COMMIT:?Set RELEASE_COMMIT}" &&
  git --no-pager rev-parse HEAD
```

Match HEAD to the PR and stay on that commit through publication.

#### Recover the original signed evidence

**Wait for the original main push** and both required SARIF results on the same SHA. Require a complete successful native attempt and its
checkout-free signer. Repeat `just release-evidence` on that clean commit. Before the final rename, `evidence/` is absent. Afterward RRT revalidates
`selection.json`, `acceptance.json` and the original ZIPs against the live identities.

If only benchmark acceptance failed, verify the selected native attempt and unexpired artifacts, restore the acquisition inputs and retry in place.

**Renewal before tagging.** [Check both tag refs](#reconcile-the-tag-push) first. For expired or changed evidence, obtain and independently review a complete
signed main attempt on the same commit. With maintainer approval, move the entire previous commit directory from `just release-status` to an unused sibling.
Keep the native ZIPs, benchmark acceptance, original acquisition and independent digests. Repeat acceptance and backup before tagging.

For an existing draft, compare the original tag-push receipt with any renewed selection. If it names the old evidence or is missing, preserve the draft,
receipts and transfer for reconciliation. A replacement candidate needs its own pre-tag acceptance and original draft-writer receipt.

#### Preserve the accepted evidence

Compare the backup with the complete commit directory printed by `just release-status`, including every ZIP. Preserve the layout and exact bytes.
For restoration, wait for all handoff users to finish. Prepare the complete original directory from an independent backup in a sibling location.
Move the damaged directory aside before replacing it. Rerun `just release-evidence` on the restored selection and verify a fresh backup.

[Resume at 2.1](RELEASING.md#21-accept-signed-evidence).

### 2.2 Tag the reviewed commit

#### Reconcile the tag push

```bash
git --no-pager rev-parse HEAD
git --no-pager show-ref --verify "refs/tags/$TAG"
git --no-pager ls-remote origin "refs/tags/$TAG" "refs/tags/$TAG^{}"
```

- **Both absent.** After confirming both lookups completed, resume tag creation.
- **Local annotated tag only.** Inspect the annotation and peeled commit. Revalidate `just release-evidence` and confirm remote absence before pushing.
- **Objects and peeled commits match.** Continue to [the original draft writer](RELEASING.md#23-verify-the-original-draft).
- **Conflicting or unknown state.** Preserve the refs and investigate before any write.

#### Renew evidence for a local-only tag

If evidence expired before the push, pause other publishers. Confirm with GitHub that the tag was **never pushed** and no release or preparation run exists.
Confirm the exact registry version is absent. Stop if the provider is unavailable or an earlier push is possible.

With maintainer approval, run the following on the clean reviewed commit. It preserves the annotated object under a local recovery ref and removes only
that local tag in one transaction.

```bash
(
  set -eu
  remote=$(git --no-pager ls-remote --refs origin "refs/tags/${TAG:?}")
  test -z "$remote"
  old=$(git --no-pager rev-parse --verify "refs/tags/$TAG^{tag}")
  test "$(git --no-pager rev-parse "$old^{commit}")" = "$(git --no-pager rev-parse HEAD)"
  printf 'create refs/release-recovery/%s/%s %s\ndelete refs/tags/%s %s\n' "$TAG" "$old" "$old" "$TAG" "$old" |
    git update-ref --stdin
)
```

[Renew the evidence](#recover-the-original-signed-evidence), retain the old handoff and verify the new backup before recreating and pushing the tag.

[Resume at 2.2](RELEASING.md#22-tag-the-reviewed-commit).

### 2.3 Verify the original draft

#### Recover draft preparation

Inspect attempt 1 of the original `prepare-release.yml` tag push, its `verify` job, the preparation handoff, writer journal and receipt.
If the writer lost the creation response, independently confirm the original numeric release ID from the creation or provider audit record.
Keep `WRITER_RUN_ID` and `ORIGINAL_RELEASE_ID`. Without an authenticated original ID and handoff, stop and preserve the records.

At [staging](RELEASING.md#24-stage-and-verify-the-assets), use the recovery form once.

```bash
with_evidence_backup just release-stage --recover-draft "$WRITER_RUN_ID" "$ORIGINAL_RELEASE_ID"
```

Append the same `--recover-draft "$WRITER_RUN_ID" "$ORIGINAL_RELEASE_ID"` arguments to `just release-review "$TAG"` and `just release-publish "$TAG"`
in [2.5](RELEASING.md#25-review-and-publish-on-github). See [original writer evidence][writer].

[Resume at 2.3](RELEASING.md#23-verify-the-original-draft).

### 2.4 Stage and verify the assets

#### Recover staging

For a TLS timeout, missing `draft/target.json` or partial upload, restore the clean checkout and external handoff.
Run `just release-status` and match the draft ID to the tag-push receipt. Resume staging with the original arguments.
RRT confirms existing asset IDs and bytes before uploading missing entries. Preserve the journal, target and transfer if a competing draft,
extra asset, changed ID or digest appears.

Keep the original controller environment, resolver settings and managed Cargo cache. `just --evaluate release_environment` prints the stable path
under `../release-handoffs/.controllers/`. For an older record missing `staged-content.sha256`, repeat staging to capture the wording and inspect it.
For a release begun with the retired adapter, use the original tag checkout, lock, owner and [recovery instructions](dev/release-recovery.md).

#### Recover the benchmark dispatch

With a saved run receipt, repeat `with_evidence_backup just release-benchmarks "$TAG"` to display the existing URL.
After a lost response, keep `benchmark-dispatch.json`. Identify the original run for this tag and commit and restore its receipt.

```bash
with_evidence_backup just release-benchmarks "$TAG" --recover-run "${BENCHMARK_RUN_ID:?Set the original benchmark run ID}"
```

RRT compares the inputs with the journal. If multiple runs match, restore `benchmark-dispatch.run.json` from an independent backup.
Its `run` field is the original integer ID and `request_sha256` hashes the exact request bytes. See the [benchmark receipt format][benchmark].
For a confirmed rejection before run creation, follow [rejected dispatches](#retry-a-rejected-dispatch).

**Wait for the original run.** Check the crate against the signed manifest and the archive, policy and acceptance against the staged transfer.
The `fetch` job shares a 300-minute deadline across inventory checks, recovery and downloads. Its job limit is 330 minutes.
The `confirm-draft` job allows 270 minutes. Only if one of these jobs alone failed and its **Confirm exhausted GitHub read retries** step
succeeded, request recovery on that run.

```bash
with_evidence_backup just release-benchmarks "$TAG" --resume-fetch "${BENCHMARK_RUN_ID:?Set the original benchmark run ID}"
```

RRT checks the failed attempt, original inputs and live draft before requesting a full rerun. Preserve the `benchmark-recovery-*.json` authorization
and both dispatch records. After an explicit rejection, correct the cause and repeat the recovery command. For an uncertain result, keep the claim
and check the original run for its next attempt. Require `verify` and `confirm-draft` to pass on the same authorized attempt.

For cancellation, timeout, failed content verification or an unproven read failure, hold review and publication. Keep the run ID, attempt, logs,
dispatch records, unchanged draft and signed handoff. A manual GitHub rerun lacks the controller's recovery authorization.

[Resume at 2.4](RELEASING.md#24-stage-and-verify-the-assets).

### 2.5 Review and publish on GitHub

#### Recover draft inspection and review

Repeat `just release-inspect "$TAG"` on the original draft. Reconcile changes to title, notes, asset IDs, names, sizes or digests against the changelog
and staged transfer. If only review was interrupted, record approval in the same maintainer session and check its frozen inventory.
Use the [original writer IDs](#recover-draft-preparation) for a recovered draft.

#### Recover GitHub publication

Read the numeric ID in `draft/target.json` and inspect that release on GitHub.

- **Same mutable draft and unchanged frozen review.** Resume publication in the reviewing session.
- **Same immutable release with all reviewed asset IDs and bytes.** Continue with the original published event.
- **Different ID, tag or inventory.** Hold publication and registry dispatch for reconciliation.

#### Recover the published event receipt

Inspect attempt 1 of **Verify published GitHub release** for the immutable release ID, tag and commit. A successful attempt requires its original receipt.
If verification succeeded but receipt upload failed, the job retries once and checks for the original bytes after an uncertain response.
**Wait for retention to finish.**

Recover only if setup failed before verification or verification succeeded and only **Retain published release receipt** failed.
Keep the run, artifact metadata, signed handoff and staged transfer. RRT authenticates any retained receipt against the original event and candidate.
Set `PUBLISHED_EVENT_RUN` to the original numeric run ID and `TARGET_DIR` to the Cargo target directory at the exact release checkout.

```bash
uv run --locked --only-group tooling research-repo-tools toolchain run --tool cargo -- \
  cargo package --locked --no-verify --package markov-chain-monte-carlo --target-dir "${TARGET_DIR:?}" &&
  with_evidence_backup just release-recover-event "$TAG" --run-id "${PUBLISHED_EVENT_RUN:?}" --target-dir "$TARGET_DIR"
```

If the event is unavailable, verification itself failed, or the assets or signed evidence differ, keep the immutable release and hold dispatch.
A later attempt cannot supply the first attempt's approval. Once the receipt verifies,
[check Trusted Publishing](RELEASING.md#26-request-publication-to-cratesio).

[Resume at 2.5](RELEASING.md#25-review-and-publish-on-github).

### 2.6 Request publication to crates.io

#### Recover the publisher registration

Compare the crate's registration and deployment environment with [the publisher settings](dev/crates-io-publishing.md#publisher-identity).
Correct the repository, workflow filename, environment, reviewer or tag policy before dispatch.

#### Recover the registry dispatch

Run `with_evidence_backup just release-upload "$TAG"` with the original request to reconcile a saved dispatch and reopen its URL.
If the response was lost, wait for the original verification job's dispatch-input receipt before repeating the command.
If the receipt was never retained, restore the original local `.run.json` from a trusted handoff backup. Stop on conflicting inputs.
For a run that already exists, [check its attempts](#recover-registry-approval-and-upload).

#### Retry a rejected dispatch

Use this path only when GitHub explicitly rejected a benchmark or registry request before creating a run. Save the response, correct the cause and
recheck the workflow history for this exact tag and commit. For the registry, confirm the exact version is absent. Coordinate with other publishers.
Keep the claim in place after a timeout, a lost response, an existing receipt or any uncertainty about acceptance.

For a confirmed rejection with no new run or receipt, set `REQUEST` to the original journal path printed by the failed command.
Archive that single request beside the original. Leave the reviewed transfer and all previous run receipts in place.

```bash
test -f "$REQUEST" && test ! -e "${REQUEST%.json}.run.json" && \
  REJECTED=$(mktemp -d "$(dirname "$REQUEST")/rejected-dispatch.XXXXXX") && \
  mv "$REQUEST" "$REJECTED/"
```

After the move succeeds, repeat the original [benchmark dispatch](RELEASING.md#24-stage-and-verify-the-assets) or
[registry dispatch](RELEASING.md#26-request-publication-to-cratesio) with the same arguments. Retain the rejection and archived request.

[Resume at 2.6](RELEASING.md#26-request-publication-to-cratesio).

### 2.7 Approve and watch the upload

#### Recover registry approval and upload

Match the run ID and attempt before acting. Inspect **every attempt** to determine whether `publish` ever started.

- **Verification running.** Wait for `verify` on the original dispatch.
- **Deployment pending.** Open the verified attempt and approve its `crates-io` deployment.
- **Upload running.** Wait for that publisher to stop. For an uncertain result, check `just release-registry "$TAG" --expect present`.
  If the exact version exists, [compare the checksum](#recover-downstream-verification). A match completes the upload.
  Stop on a mismatch or inconclusive lookup.

**Publisher started and stopped, version confirmed absent.** Use the original numeric `REGISTRY_RUN_ID`. Rerun all jobs on that same dispatch.

```bash
just release-registry "$TAG" --expect absent &&
  gh run rerun "${REGISTRY_RUN_ID:?Set the original registry dispatch ID}"
```

**Wait for verification on the new attempt.** Reopen it with `with_evidence_backup just release-upload "$TAG"`, update `ATTEMPT` and approve that attempt.

**Every attempt failed verification and skipped publication.** Repair the prerequisite. With the version confirmed absent, supply the latest
failed run's ID. RRT checks the history and registry absence before requesting a new dispatch.

```bash
with_evidence_backup just release-upload "$TAG" "${FAILED_RUN_ID:?Set the latest failed registry run ID}"
```

Record the new dispatch and return to [2.6](RELEASING.md#26-request-publication-to-cratesio).

**Verification canceled or timed out before any publisher started.** Check the exact version. If present, verify its checksum. If absent, hold the upload
and retain the dispatch inputs, ID and attempt history for the RRT maintainer. RRT 0.3.8 requires a failed verifier for a replacement dispatch
or a previously started publisher for a same-run retry.

[Resume at 2.7](RELEASING.md#27-approve-and-watch-the-upload).

### 2.8 Check the published crate

#### Recover downstream verification

Repeat `just release-verify "$TAG"` against the same immutable release and exact crates.io version. If visibility is delayed, keep the original upload
receipt and recheck. If the checksum differs, preserve both digests, the release ID and upload attempt for reconciliation. Proceed only after a match.

#### Verify a fresh Cargo consumer

Use a fresh project and Cargo home for the same exact version. Record whether the default or expanded feature check failed and retain the Cargo
diagnostic. Investigate a consumer failure in the release tracker even when the published checksum matches.

[Resume at 2.8](RELEASING.md#28-check-the-published-crate).

### 2.9 Complete the release

#### Recover the release record

For a delayed Zenodo record, keep the verified crates.io checksum and wait for the version-specific DOI. Recover missing run IDs, hashes and consumer
results from the original receipts. Leave the release tracker open until its acceptance criteria are met.

#### Recover branch cleanup

Check the merged PR's `headRefOid` against each local and remote branch tip. An absent branch is already clean. Preserve any moved tip or unmerged
local commits for inspection.

[Resume at 2.9](RELEASING.md#29-complete-the-release).

[writer]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.8/docs/PREPARING_DRAFTS.md#stage-after-the-original-writer-lost-the-creation-response
[benchmark]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.8/docs/REUSING_BENCHMARKS.md#recover-a-lost-benchmark-dispatch-response
