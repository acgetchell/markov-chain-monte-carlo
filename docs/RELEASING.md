# Releasing markov-chain-monte-carlo

Run the commands from the repository root in one Bash or zsh session. Stop at the first failure. Save the tag, paths and IDs as you go.
**Wait** means check the original operation while it is pending. If it fails or its outcome is uncertain, follow the matching recovery step before retrying.

## Contents

| [Prepare the release PR](#step-1-prepare-the-release-pr) | [Publish after merge](#step-2-publish-after-the-pr-is-merged) |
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

[Resume a release](RECOVERING_RELEASES.md) · [Correct a measured candidate](RECOVERING_RELEASES.md#correct-a-candidate-after-acquisition)

## Step 1. Prepare the release PR

<a id="11-prepare-the-environment"></a><a id="12-check-github-access"></a><a id="13-create-the-release-branch"></a>

### 1.1 Start the release branch

Run `just update` in a separate maintenance PR. **Wait for that PR to merge.** Use the reviewed manifests, lockfiles and tools through registry verification.
Replace `vX.Y.Z` and `NNN` with the stable tag and the open release tracker number.

```bash
TAG=vX.Y.Z
RELEASE_TRACKER=NNN
git --no-pager status --short --branch
git --no-pager remote get-url origin
gh auth status
gh issue view "$RELEASE_TRACKER" --json title,state,milestone,url
```

Confirm a clean checkout of `acgetchell/markov-chain-monte-carlo`, the maintainer account and the correct milestone.

```bash
git switch main && git pull --ff-only origin main && just setup &&
  git switch -c "release/$TAG"
```

[Recovery for 1.1](RECOVERING_RELEASES.md#11-start-the-release-branch).

<a id="14-update-the-release-metadata"></a><a id="15-generate-the-release-notes"></a><a id="16-build-the-dependency-receipts"></a>
<a id="17-verify-the-published-dependencies"></a><a id="18-check-the-release-version-and-date"></a><a id="19-run-the-release-tests"></a>

### 1.2 Verify metadata and dependencies

```bash
just update-version "$TAG" && just changelog-release "$TAG" && just release-version-check
```

Review the two Cargo manifests and locks, installation examples, version and date in `CITATION.cff`, generated notes and any rotated archives.
The changelog uses the prepared citation date.

```bash
just release-dependency-builds && just release-dependencies && just test-all
```

Verify the Python build receipts, installed artifacts and both locked Cargo graphs, including `benches/diagnostic_backends/`, on the measurement host.
Require the release-profile Rust tests, doctests and Python tooling tests to pass.

[Recovery for 1.2](RECOVERING_RELEASES.md#12-verify-metadata-and-dependencies).

<a id="110-acquire-the-paired-benchmarks"></a><a id="111-verify-the-promoted-report"></a>

### 1.3 Acquire and back up benchmarks

For a custom acquisition directory, export `RRT_RELEASE_ACQUISITION` as an absolute path outside the checkout before preparation.
For a fresh run, prepare the plan and check the candidate, latest published stable predecessor and
[paired protocol](BENCHMARKING.md#release-preparation-and-readme-publication).

```bash
just performance-prepare --release-intent --fetch-tags --allow-git-mutations --checkpoint target/bench-reports/release-checkpoint
```

Start the measurement once. For an interrupted run, [resume the original acquisition](RECOVERING_RELEASES.md#recover-the-benchmark-acquisition).

```bash
just performance-release && just performance-check
```

**Wait for both counterbalanced trials and report promotion.** Check all 22 stepping workloads in `docs/performance/current.md` and
`docs/performance/runs/` against the preparation. Keep the checkpoint and raw samples. Set `BACKUP_ROOT` to an existing private directory
on independent storage outside the checkout and acquisition.

```bash
ACQUISITION="${RRT_RELEASE_ACQUISITION:-$PWD/../release-handoffs/acgetchell/markov-chain-monte-carlo/$TAG/acquisition}"
RELEASE_BACKUP=$(mktemp -d "${BACKUP_ROOT:?Set BACKUP_ROOT}/mcmc-$TAG.XXXXXX") &&
  cp -R "$ACQUISITION" "$RELEASE_BACKUP/acquisition" &&
  diff -qr "$ACQUISITION" "$RELEASE_BACKUP/acquisition" &&
  printf 'Acquisition %s\nBackup %s\n' "$ACQUISITION" "$RELEASE_BACKUP"
```

Save both paths privately. Continue with the original acquisition.

[Recovery for 1.3](RECOVERING_RELEASES.md#13-acquire-and-back-up-benchmarks).

<a id="112-preview-the-readme-measurements"></a><a id="113-update-the-readme-measurements"></a><a id="114-stage-the-candidate-files"></a>
<a id="115-review-the-staged-diff"></a><a id="116-commit-the-candidate"></a>

### 1.4 Review and commit the candidate

```bash
just performance-readme --preview
```

Match the 13 unthinned workflows to trial 1 as declared in `tooling/performance-publication.toml`. Keep both trials and all nine thinning cases in the report.

```bash
just performance-readme &&
  git --no-pager status --short --untracked-files=all &&
  git --no-pager diff
```

Inspect the README, `docs/assets/release-performance.csv` and `docs/assets/release-performance.svg` together. Check metadata, notes, archives, report and run
records, including new files and deletions. Stage everything only when **every change belongs to the candidate**. Preserve and resolve unrelated work first.

```bash
git add -A -- . &&
  git --no-pager diff --cached --check &&
  git --no-pager diff --cached --stat &&
  git --no-pager diff --cached &&
  git --no-pager status --short
```

When the index matches the reviewed outputs and nothing is missing, commit and record the preparation SHA.

```bash
git commit -m "chore(release): release $TAG" &&
  PREPARATION_SHA=$(git --no-pager rev-parse HEAD) && printf '%s\n' "$PREPARATION_SHA"
```

[Recovery for 1.4](RECOVERING_RELEASES.md#14-review-and-commit-the-candidate).

<a id="117-verify-the-committed-benchmark-evidence"></a><a id="118-dry-run-cargo-publication"></a><a id="119-run-the-security-checks"></a>
<a id="120-run-local-ci"></a><a id="121-review-the-outgoing-changes"></a>

### 1.5 Run the push gates

On the clean preparation commit, check the original acquisition, report and reproduced README, CSV and SVG. Verify that the default and all-feature
Cargo packages have identical archive bytes.

```bash
just release-preflight && just publish-check
```

Confirm the outgoing review scope, including untracked files. Follow the [verified payload procedure](dev/DEVELOPING.md#reviewing-a-release-benchmark-payload)
for a predeclared oversized Criterion payload.

```bash
just security && just ci && just review origin/main
```

**Wait for all three gates to pass on the outgoing commit.** An incomplete [local review](dev/DEVELOPING.md#local-coderabbit-review) blocks the push.
Stop for any paid continuation request. For corrections, [reconcile the acquisition](RECOVERING_RELEASES.md#recover-the-release-commit-checks)
and repeat the gates on the final commit.

[Recovery for 1.5](RECOVERING_RELEASES.md#15-run-the-push-gates).

<a id="122-push-the-release-branch"></a><a id="123-open-the-release-pr"></a><a id="124-mark-the-pr-ready-for-review"></a>
<a id="125-wait-for-the-pr-checks-and-reviews"></a><a id="126-merge-the-release-pr"></a>

### 1.6 Open and merge the release PR

```bash
git push -u origin "release/$TAG" &&
  gh pr create --draft --base main --head "release/$TAG" --title "chore(release): release $TAG"
```

Link the release tracker and record the preparation SHA, acquisition, preflight, package check and push-gate results. Set `RELEASE_PR` to the returned
PR number. Compare the PR diff and head with the reviewed candidate before marking it ready.

```bash
gh pr ready "$RELEASE_PR" && gh pr checks "$RELEASE_PR" --required --watch
gh pr view "$RELEASE_PR" --json headRefOid,reviewDecision,mergeStateStatus,url
```

**Wait for required checks and reviews** on `PREPARATION_SHA`. Merge through the PR and **wait for any merge queue**.

```bash
gh pr view "$RELEASE_PR" --json state,baseRefName,headRefOid,mergeCommit,url
```

Confirm the PR merged into `main`. Set `RELEASE_COMMIT` to the full `mergeCommit.oid`. Record the PR number and both SHAs in the tracker.

[Recovery for 1.6](RECOVERING_RELEASES.md#16-open-and-merge-the-release-pr).

## Step 2. Publish after the PR is merged

<a id="21-check-out-the-release-commit"></a><a id="22-wait-for-ci-on-the-merge-commit"></a><a id="23-accept-the-signed-evidence"></a>
<a id="24-back-up-the-accepted-evidence"></a>

### 2.1 Accept signed evidence

Match the clean checkout to the PR's merge commit. If `main` advanced, [check out the exact commit](RECOVERING_RELEASES.md#check-out-the-release-commit).

```bash
git switch main && git pull --ff-only origin main &&
  test "$(git --no-pager rev-parse HEAD)" = "${RELEASE_COMMIT:?Set RELEASE_COMMIT}" &&
  changes=$(git --no-pager status --porcelain --untracked-files=all) && test -z "$changes"
```

**Wait for the original push to `main`.** Repeat the listing until **CI**, **Clippy Security Analysis** and **Repository Rule SARIF** pass on this SHA.

```bash
gh run list --event push --branch main --commit "$RELEASE_COMMIT" --json workflowName,databaseId,attempt,status,conclusion,url
```

Require one successful CI attempt covering repository tooling, Linux, macOS, Windows, Cargo packaging and the checkout-free signer.
Confirm the required jobs **Clippy SARIF Analysis** and **Repository Rule SARIF Analysis** succeeded on the same SHA.

```bash
just release-evidence && just release-status
```

Match the commit, run, attempt, artifact IDs and signed crate checksum. Confirm the benchmark acceptance names the original acquisition.
Set `COMMIT_DIR` to the printed commit directory. Keep the selection, acceptance and original artifact ZIPs together.

Define this function in the release shell and verify a backup before tagging. It saves a new copy after each wrapped command, even on failure.
If the command or backup fails, stop and reconcile the outcome before retrying.

```bash
with_evidence_backup() (
  src=${COMMIT_DIR:?Set COMMIT_DIR}
  test -f "$src/policy.json" && test -f "$src/acceptance.json" && test -f "$src/evidence/acceptance.json" || exit 1
  copy=$(mktemp -d "${RELEASE_BACKUP:?Restore RELEASE_BACKUP}/signed.XXXXXX") || exit 1
  result=0
  "$@" || result=$?
  cp -R "$src/." "$copy/" && diff -qr "$src" "$copy" || exit 1
  printf 'Verified backup %s\n' "$copy"
  exit "$result"
)
with_evidence_backup
```

[Recovery for 2.1](RECOVERING_RELEASES.md#21-accept-signed-evidence).

<a id="25-create-the-annotated-tag"></a><a id="26-push-the-annotated-tag"></a>

### 2.2 Tag the reviewed commit

```bash
just tag "$TAG" &&
  git --no-pager show --no-patch "$TAG" &&
  test "$(git --no-pager rev-parse "refs/tags/$TAG^{commit}")" = "${RELEASE_COMMIT:?Set RELEASE_COMMIT}"
```

Read the annotation and confirm the peeled commit matches the accepted merge SHA. Push only this tag.

```bash
git push origin "refs/tags/$TAG"
```

[Recovery for 2.2](RECOVERING_RELEASES.md#22-tag-the-reviewed-commit).

<a id="27-wait-for-draft-preparation"></a>

### 2.3 Verify the original draft

**Wait for the original tag push** in **Prepare GitHub release draft**. Stop if more than one run could match.

```bash
gh run list --workflow prepare-release.yml --event push --branch "$TAG" --commit "$RELEASE_COMMIT" \
  --json databaseId,attempt,status,conclusion,url
```

Set `WRITER_RUN_ID` to the original run ID. **Wait for `verify` and `prepare` to succeed on attempt 1.**

```bash
gh run view "$WRITER_RUN_ID" --attempt 1 --json headSha,attempt,status,conclusion,jobs,url
```

Save the handoff and draft state before the Actions artifacts expire.

```bash
gh run download "$WRITER_RUN_ID" --dir "${RELEASE_BACKUP:?Restore RELEASE_BACKUP}/writer-$WRITER_RUN_ID" \
  --name "draft-handoff-$WRITER_RUN_ID-1" --name "draft-state-$WRITER_RUN_ID-1"
```

Match `handoff.json`, `draft-receipt.json` and `target.json` to the repository, tag and accepted commit. Record the numeric release ID before staging.

[Recovery for 2.3](RECOVERING_RELEASES.md#23-verify-the-original-draft).

<a id="28-stage-the-signed-crate-and-benchmark-assets"></a><a id="29-dispatch-benchmark-verification"></a>
<a id="210-wait-for-benchmark-verification"></a>

### 2.4 Stage and verify the assets

```bash
with_evidence_backup just release-stage
```

Compare the draft ID and `transfer.json` with `markov-chain-monte-carlo-${TAG#v}.crate`, `markov-chain-monte-carlo-$TAG-criterion-baseline.tar.gz`,
`policy.json` and `acceptance.json`. Keep `staging.json` and `draft/target.json`. Verification reuses the original measurements.

```bash
with_evidence_backup just release-benchmarks "$TAG"
```

**Wait for the original Release Benchmarks dispatch.** Set `BENCHMARK_RUN_ID` from the returned URL. Keep the dispatch journal and run receipt.

```bash
gh run watch "$BENCHMARK_RUN_ID" --exit-status &&
  gh run view "$BENCHMARK_RUN_ID" --json attempt,headSha,conclusion,jobs,url
```

Require `verify` and `confirm-draft` to pass in the same authorized attempt. The first checks the signed crate and benchmark evidence.
The second checks that the live draft still holds the exact staged assets. Save the attempt and both job IDs.

[Recovery for 2.4](RECOVERING_RELEASES.md#24-stage-and-verify-the-assets).

<a id="211-inspect-the-draft"></a><a id="212-record-the-draft-review"></a><a id="213-publish-the-github-release"></a>
<a id="214-verify-the-published-event"></a>

### 2.5 Review and publish on GitHub

**Wait for all draft writers to finish.** Keep exclusive control of the draft and its assets through publication.

```bash
just release-inspect "$TAG"
```

Open the draft. Compare its ID, tag, commit, title and notes with the receipt and changelog. Match all four asset IDs, names, sizes and SHA-256 digests
against the transfer, including the crate bytes against the signed CI manifest. Record approval in the same maintainer session.

```bash
with_evidence_backup just release-review "$TAG"
```

Check the frozen inventory, original benchmark run and any authorized recovery. Publish only after accepting that review.

```bash
with_evidence_backup just release-publish "$TAG"
```

Compare the immutable release ID and assets with the review. **Wait for Verify published GitHub release** on the original `release.published` event.

```bash
gh run list --workflow verify-release.yml --event release --commit "$RELEASE_COMMIT" \
  --json databaseId,attempt,status,conclusion,displayTitle,url
```

Match the release ID, tag and commit. Retain the original `published-release-RUN_ID-1` receipt. If setup or retention failed,
[recover the original event](RECOVERING_RELEASES.md#recover-the-published-event-receipt) before dispatch.

[Recovery for 2.5](RECOVERING_RELEASES.md#25-review-and-publish-on-github).

<a id="215-confirm-cratesio-trusted-publishing"></a><a id="216-dispatch-the-cratesio-workflow"></a>

### 2.6 Request publication to crates.io

Confirm the crate's [Trusted Publisher](dev/crates-io-publishing.md#publisher-identity) names `acgetchell/markov-chain-monte-carlo`,
`publish-crates.yml` and `crates-io`. Check the required maintainer review, disabled administrator bypass and `v*` tag restriction.

```bash
with_evidence_backup just release-upload "$TAG"
```

**Wait for the returned Publish to crates.io run** to appear. Keep the transfer, event proof and `dispatch.json`.

```bash
gh run list --workflow publish-crates.yml --event workflow_dispatch --branch "$TAG" --commit "$RELEASE_COMMIT" \
  --json databaseId,attempt,status,url
```

Set `REGISTRY_RUN_ID` and `ATTEMPT` from that dispatch. Reconcile a lost response before requesting another upload.

[Recovery for 2.6](RECOVERING_RELEASES.md#26-request-publication-to-cratesio).

<a id="217-wait-for-registry-verification"></a><a id="218-approve-the-cratesio-deployment"></a><a id="219-wait-for-the-crate-upload"></a>

### 2.7 Approve and watch the upload

**Wait for `verify` on that attempt.** Check the release, tag and commit. Require the dry run to reproduce the archive and verify its signed bytes.

```bash
gh run view "$REGISTRY_RUN_ID" --attempt "$ATTEMPT" --json displayTitle,headSha,attempt,status,jobs,url
```

When `verify` succeeds and `publish` awaits approval, open that run.

```bash
gh run view "$REGISTRY_RUN_ID" --web
```

Choose **Review deployments → crates-io → Approve and deploy**. **Wait for the approved publisher.**
It checks the crate again in the digest-pinned image before obtaining a short-lived token.

```bash
gh run watch "$REGISTRY_RUN_ID" --exit-status
```

Keep the run result. Check registry visibility before retrying any uncertain upload.

[Recovery for 2.7](RECOVERING_RELEASES.md#27-approve-and-watch-the-upload).

<a id="220-verify-the-registry-checksum"></a><a id="221-test-the-published-crate"></a>

### 2.8 Check the published crate

**Wait for registry visibility.** Compare the exact crates.io version and SHA-256 with the immutable GitHub crate asset and signed CI archive.
Stop on a mismatch.

```bash
just release-verify "$TAG"
```

From the release checkout, use the pinned Cargo with a fresh registry cache and consumer. Check defaults first, then `benchmarks`, `serde` and `tracing`.

```bash
uv run --locked --only-group tooling research-repo-tools toolchain run --tool cargo -- sh -eu -c '
  consumer=$(mktemp -d)
  CARGO_HOME=$(mktemp -d)
  export CARGO_HOME
  cargo init --vcs none --name mcmc_release_check "$consumer"
  printf "%s\n" "use markov_chain_monte_carlo as _;" "fn main() {}" > "$consumer/src/main.rs"
  manifest="$consumer/Cargo.toml"
  dependency="markov-chain-monte-carlo@=${1#v}"
  cargo add --manifest-path "$manifest" "$dependency"
  cargo check --locked --manifest-path "$manifest"
  cargo add --manifest-path "$manifest" "$dependency" --features benchmarks,serde,tracing
  cargo check --locked --manifest-path "$manifest"
' sh "$TAG"
```

[Recovery for 2.8](RECOVERING_RELEASES.md#28-check-the-published-crate).

<a id="222-verify-the-zenodo-record"></a><a id="223-complete-the-release-tracker"></a><a id="224-remove-the-merged-release-branch-locally"></a>
<a id="225-remove-the-merged-release-branch-on-github"></a>

### 2.9 Complete the release

**Wait for [Zenodo](https://doi.org/10.5281/zenodo.20033111)** to list this version under the concept DOI in `CITATION.cff`.
Verify the version, date, authors, ORCID and license. Save the version-specific DOI.

```bash
gh issue view "$RELEASE_TRACKER" --web
```

Record the tag, merge SHA, workflow IDs and attempts, artifact IDs and digests, registry checksum, downstream results and Zenodo record.
Close the [release tracker](dev/release-flow-integration.md#release-tracking) once its acceptance criteria are met.

From `main`, compare both release branch tips with the merged PR head.

```bash
git switch main &&
  git --no-pager branch --list --verbose --no-abbrev "release/$TAG" &&
  git --no-pager ls-remote --heads origin "refs/heads/release/$TAG"
```

Remove the matching merged local branch with `git branch -d "release/$TAG"`. If GitHub kept the remote branch, delete it from the merged PR
only if its tip still matches the reviewed PR head.

[Recovery for 2.9](RECOVERING_RELEASES.md#29-complete-the-release).
