# Releasing markov-chain-monte-carlo

Land dependency and tool updates with `just update` in a maintenance PR before release preparation. Use the reviewed lockfiles and pinned tools through
crates.io verification. In a fresh shell, restore `TAG` and run `just release-status` from the release checkout to locate the original handoff.
[Recover after an unintended update](RECOVERING_RELEASES.md#recover-after-an-unintended-update).

## Contents

| [Step 1. Prepare the release PR](#step-1-prepare-the-release-pr) | [Step 2. Publish after merge](#step-2-publish-after-the-pr-is-merged) |
| --- | --- |
| [1.1 Prepare the environment](#11-prepare-the-environment) | [2.1 Check out the release commit](#21-check-out-the-release-commit) |
| [1.2 Check GitHub access](#12-check-github-access) | [2.2 Wait for CI on the merge commit](#22-wait-for-ci-on-the-merge-commit) |
| [1.3 Create the release branch](#13-create-the-release-branch) | [2.3 Accept the signed evidence](#23-accept-the-signed-evidence) |
| [1.4 Update the release metadata](#14-update-the-release-metadata) | [2.4 Back up the accepted evidence](#24-back-up-the-accepted-evidence) |
| [1.5 Generate the release notes](#15-generate-the-release-notes) | [2.5 Create the annotated tag](#25-create-the-annotated-tag) |
| [1.6 Build the dependency receipts](#16-build-the-dependency-receipts) | [2.6 Push the annotated tag](#26-push-the-annotated-tag) |
| [1.7 Verify the published dependencies](#17-verify-the-published-dependencies) | [2.7 Wait for draft preparation](#27-wait-for-draft-preparation) |
| [1.8 Check the release version and date](#18-check-the-release-version-and-date) | [2.8 Stage the signed crate and benchmark assets](#28-stage-the-signed-crate-and-benchmark-assets) |
| [1.9 Run the release tests](#19-run-the-release-tests) | [2.9 Dispatch benchmark verification](#29-dispatch-benchmark-verification) |
| [1.10 Acquire the paired benchmarks](#110-acquire-the-paired-benchmarks) | [2.10 Wait for benchmark verification](#210-wait-for-benchmark-verification) |
| [1.11 Verify the promoted report](#111-verify-the-promoted-report) | [2.11 Inspect the draft](#211-inspect-the-draft) |
| [1.12 Preview the README measurements](#112-preview-the-readme-measurements) | [2.12 Record the draft review](#212-record-the-draft-review) |
| [1.13 Update the README measurements](#113-update-the-readme-measurements) | [2.13 Publish the GitHub Release](#213-publish-the-github-release) |
| [1.14 Stage the candidate files](#114-stage-the-candidate-files) | [2.14 Verify the published event](#214-verify-the-published-event) |
| [1.15 Review the staged diff](#115-review-the-staged-diff) | [2.15 Confirm crates.io Trusted Publishing](#215-confirm-cratesio-trusted-publishing) |
| [1.16 Commit the candidate](#116-commit-the-candidate) | [2.16 Dispatch the crates.io workflow](#216-dispatch-the-cratesio-workflow) |
| [1.17 Verify the committed benchmark evidence](#117-verify-the-committed-benchmark-evidence) | [2.17 Wait for registry verification](#217-wait-for-registry-verification) |
| [1.18 Dry-run Cargo publication](#118-dry-run-cargo-publication) | [2.18 Approve the crates.io deployment](#218-approve-the-cratesio-deployment) |
| [1.19 Run the security checks](#119-run-the-security-checks) | [2.19 Wait for the crate upload](#219-wait-for-the-crate-upload) |
| [1.20 Run local CI](#120-run-local-ci) | [2.20 Verify the registry checksum](#220-verify-the-registry-checksum) |
| [1.21 Review the outgoing changes](#121-review-the-outgoing-changes) | [2.21 Test the published crate](#221-test-the-published-crate) |
| [1.22 Push the release branch](#122-push-the-release-branch) | [2.22 Verify the Zenodo record](#222-verify-the-zenodo-record) |
| [1.23 Open the release PR](#123-open-the-release-pr) | [2.23 Complete the release tracker](#223-complete-the-release-tracker) |
| [1.24 Mark the PR ready for review](#124-mark-the-pr-ready-for-review) | [2.24 Remove the merged release branch locally](#224-remove-the-merged-release-branch-locally) |
| [1.25 Wait for the PR checks and reviews](#125-wait-for-the-pr-checks-and-reviews) | [2.25 Remove the merged release branch on GitHub](#225-remove-the-merged-release-branch-on-github) |
| [1.26 Merge the release PR](#126-merge-the-release-pr) |  |

## Step 1: Prepare the release PR

### 1.1 Prepare the environment

Start from a clean, current `main` in the repository root. In Bash or zsh, set the intended stable tag and install the pinned tools.

```bash
TAG=vX.Y.Z
just setup
```

[Environment recovery](RECOVERING_RELEASES.md#recover-the-release-environment).

### 1.2 Check GitHub access

```bash
gh auth status
```

Use the maintainer account for `acgetchell/markov-chain-monte-carlo`. Keep the tag and the release tracker at hand.

[Environment recovery](RECOVERING_RELEASES.md#recover-the-release-environment).

### 1.3 Create the release branch

```bash
git switch -c "release/$TAG"
```

[Branch and metadata recovery](RECOVERING_RELEASES.md#recover-the-branch-metadata-or-notes).

### 1.4 Update the release metadata

```bash
just update-version "$TAG"
```

Review both Cargo manifests and lockfiles, the installation instructions, and the version and release date in `CITATION.cff`.

[Branch and metadata recovery](RECOVERING_RELEASES.md#recover-the-branch-metadata-or-notes).

### 1.5 Generate the release notes

```bash
just changelog-release "$TAG"
```

Read the generated `CHANGELOG.md` entry and any rotated archives. The generator uses the prepared citation date.

[Branch and metadata recovery](RECOVERING_RELEASES.md#recover-the-branch-metadata-or-notes).

### 1.6 Build the dependency receipts

```bash
just release-dependency-builds
```

This prepares Python source-build receipts and fetches both locked Cargo graphs, including `benches/diagnostic_backends/`.

[Release check recovery](RECOVERING_RELEASES.md#recover-the-release-checks).

### 1.7 Verify the published dependencies

```bash
just release-dependencies
```

Check that the locked dependencies and installed artifacts match their published sources.

[Release check recovery](RECOVERING_RELEASES.md#recover-the-release-checks).

### 1.8 Check the release version and date

```bash
just release-version-check
```

[Release check recovery](RECOVERING_RELEASES.md#recover-the-release-checks).

### 1.9 Run the release tests

```bash
just test-all
```

This runs the release-profile Rust tests, doctests and Python tooling tests.

[Release check recovery](RECOVERING_RELEASES.md#recover-the-release-checks).

### 1.10 Acquire the paired benchmarks

```bash
just performance-release
```

Review both counterbalanced trials across all 22 stepping workloads. Keep the original preparation, checkpoint and raw samples.
Record and back up the acquisition directory. Its default is `../release-handoffs/acgetchell/markov-chain-monte-carlo/$TAG/acquisition/`.
If `RRT_RELEASE_ACQUISITION` selects a custom owner, record that absolute path and export it again in each new shell.
[Benchmark protocol](BENCHMARKING.md#release-preparation-and-readme-publication).

[Resume the original acquisition](RECOVERING_RELEASES.md#recover-the-benchmark-acquisition).

### 1.11 Verify the promoted report

```bash
just performance-check
```

Read `docs/performance/current.md` and its retained run inventory under `docs/performance/runs/`. Match the baseline, candidate and workloads to the
acquisition.

[Recover report promotion](RECOVERING_RELEASES.md#recover-report-promotion).

### 1.12 Preview the README measurements

```bash
just performance-readme --preview
```

Check the 13 unthinned workflows against trial 1 of the retained run, as declared in `tooling/performance-publication.toml`.

[Resume README publication](RECOVERING_RELEASES.md#recover-the-readme-publication).

### 1.13 Update the README measurements

```bash
just performance-readme
```

Review the README table, `docs/assets/release-performance.csv` and `docs/assets/release-performance.svg` together.

[Resume README publication](RECOVERING_RELEASES.md#recover-the-readme-publication).

### 1.14 Stage the candidate files

From the repository root, inspect the release metadata, generated notes and archives, report, run records, README, CSV and SVG, including new files and
deletions.

```bash
git --no-pager status --short --untracked-files=all
```

When every listed change belongs to the reviewed candidate, stage it. If unrelated work appears, preserve it and resolve the candidate scope first.

```bash
git add -A -- .
```

[Reconcile the index and candidate commit](RECOVERING_RELEASES.md#recover-candidate-staging-and-commit).

### 1.15 Review the staged diff

```bash
git --no-pager diff --cached --check &&
git --no-pager diff --cached --stat &&
git --no-pager diff --cached
```

Compare the index with the release outputs you reviewed, including new raw run files. Check `git --no-pager status --short` for omitted or unstaged changes.

[Reconcile the index and candidate commit](RECOVERING_RELEASES.md#recover-candidate-staging-and-commit).

### 1.16 Commit the candidate

Once the staged diff matches, use the release-preparation subject recognized by the changelog generator.

```bash
git commit -m "chore(release): release $TAG"
```

[Reconcile the index and candidate commit](RECOVERING_RELEASES.md#recover-candidate-staging-and-commit).

### 1.17 Verify the committed benchmark evidence

```bash
just release-preflight
```

From the clean commit, compare the source, report and archived run with the original acquisition and reproduce the committed README, CSV and SVG.

[Recover the clean-commit checks](RECOVERING_RELEASES.md#recover-the-release-commit-checks).

### 1.18 Dry-run Cargo publication

```bash
just publish-check
```

Verify the default and all-feature packages from the same clean commit and compare their archive bytes.

[Recover the clean-commit checks](RECOVERING_RELEASES.md#recover-the-release-commit-checks).

### 1.19 Run the security checks

```bash
just security
```

Run the push gates on the final outgoing changes, including the benchmark report and README.

[Resume the push gates](RECOVERING_RELEASES.md#recover-the-push-gates).

### 1.20 Run local CI

```bash
just ci
```

[Resume the push gates](RECOVERING_RELEASES.md#recover-the-push-gates).

### 1.21 Review the outgoing changes

```bash
just review origin/main
```

For a predeclared oversized Criterion payload, follow the [verified payload review procedure](dev/DEVELOPING.md#reviewing-a-release-benchmark-payload).
Resolve confirmed findings. An incomplete review blocks the push. [Local review policy](dev/DEVELOPING.md#local-coderabbit-review).

[Resume the push gates](RECOVERING_RELEASES.md#recover-the-push-gates).

### 1.22 Push the release branch

After security, local CI and local review pass on the outgoing commit, push the release branch.

```bash
git push -u origin "release/$TAG"
```

[Find the existing branch or PR](RECOVERING_RELEASES.md#recover-the-release-pr).

### 1.23 Open the release PR

```bash
gh pr create --draft --base main --head "release/$TAG" --title "chore(release): release $TAG"
```

Link the release tracker and record the candidate SHA, benchmark preflight, Cargo package check and push-gate results in the PR.

[Find the existing branch or PR](RECOVERING_RELEASES.md#recover-the-release-pr).

### 1.24 Mark the PR ready for review

Inspect the PR diff against the reviewed candidate. When it matches, mark the existing PR ready.

```bash
gh pr ready "release/$TAG"
```

[Find the existing branch or PR](RECOVERING_RELEASES.md#recover-the-release-pr).

### 1.25 Wait for the PR checks and reviews

Wait for required hosted checks and reviews on the final PR head. Run the push gates again on any corrective commit before pushing it.

[Find the existing branch or PR](RECOVERING_RELEASES.md#recover-the-release-pr).

### 1.26 Merge the release PR

Merge the approved PR into `main` and record the PR number and full merge commit SHA in the release tracker.

[Find the existing branch or PR](RECOVERING_RELEASES.md#recover-the-release-pr).

## Step 2: Publish after the PR is merged

### 2.1 Check out the release commit

From a clean checkout, synchronize `main` and compare HEAD with the full merge SHA from the release PR.

```bash
git switch main && git pull --ff-only origin main && git --no-pager rev-parse HEAD
```

[Recover the exact merge checkout](RECOVERING_RELEASES.md#check-out-the-release-commit).

### 2.2 Wait for CI on the merge commit

In **Actions → CI**, open the push to `main` at the merge SHA. Wait for one successful attempt covering repository tooling, Linux, macOS, Windows,
Cargo packaging and signing. Require **Clippy SARIF Analysis** and **Repository Rule SARIF Analysis** on the same SHA.

[Recover signed CI evidence](RECOVERING_RELEASES.md#recover-the-original-signed-evidence).

### 2.3 Accept the signed evidence

```bash
just release-evidence
```

Check the commit, native run and attempt, signer, artifact identities and signed crate checksum. Confirm the benchmark acceptance names the original
acquisition.

[Recover signed CI evidence](RECOVERING_RELEASES.md#recover-the-original-signed-evidence).

### 2.4 Back up the accepted evidence

```bash
just release-status
```

Back up the entire commit directory it prints to an independent location. Keep the benchmark policy and acceptance together with the native `evidence/`
directory, its `selection.json`, `acceptance.json` and original artifact ZIPs. Verify the backup against the retained files before tagging.

[Restore an interrupted backup](RECOVERING_RELEASES.md#preserve-the-accepted-evidence).

### 2.5 Create the annotated tag

```bash
just tag "$TAG"
git --no-pager show --no-patch "$TAG"
```

Inspect the annotation and confirm the peeled commit matches the accepted merge SHA.

[Reconcile the local and remote tag](RECOVERING_RELEASES.md#reconcile-the-tag-push).

### 2.6 Push the annotated tag

```bash
git push origin "refs/tags/$TAG"
```

[Reconcile the local and remote tag](RECOVERING_RELEASES.md#reconcile-the-tag-push).

### 2.7 Wait for draft preparation

Wait for **Prepare GitHub release draft** on the original tag push. Its receipt identifies the numeric GitHub release ID and the writer that created it.

[Recover the original draft writer](RECOVERING_RELEASES.md#recover-draft-preparation).

### 2.8 Stage the signed crate and benchmark assets

```bash
just release-stage
```

Keep the draft URL and commit-scoped journal. Staging transfers `markov-chain-monte-carlo-${TAG#v}.crate`,
`markov-chain-monte-carlo-$TAG-criterion-baseline.tar.gz`, `policy.json` and `acceptance.json`.

[Resume the original staging journal](RECOVERING_RELEASES.md#recover-staging).

### 2.9 Dispatch benchmark verification

```bash
just release-benchmarks "$TAG"
```

Keep the printed **Release Benchmarks** run URL. This checks the staged transfer using the measurements already taken in step 1.

[Recover the original benchmark run](RECOVERING_RELEASES.md#recover-the-benchmark-dispatch).

### 2.10 Wait for benchmark verification

Open the original run for the tag and commit. Wait for its verifier to pass and retain the run ID, attempt and dispatch receipt for review.

[Recover the original benchmark run](RECOVERING_RELEASES.md#recover-the-benchmark-dispatch).

### 2.11 Inspect the draft

```bash
just release-inspect "$TAG"
```

Open the draft URL. Compare the release ID, tag, commit, title and notes with the receipt and changelog.
Match all four asset IDs, sizes and SHA-256 digests to the staged transfer, including the crate bytes to the signed CI manifest.

[Reconcile the draft and review](RECOVERING_RELEASES.md#recover-draft-inspection-and-review).

### 2.12 Record the draft review

Wait for all draft-writing jobs to finish. Keep exclusive control of the draft and its assets until publication is confirmed.
Record approval from the session that inspected the draft.

```bash
just release-review "$TAG"
```

Check that the frozen inventory matches the draft and the original benchmark verification run.

[Reconcile the draft and review](RECOVERING_RELEASES.md#recover-draft-inspection-and-review).

### 2.13 Publish the GitHub Release

```bash
just release-publish "$TAG"
```

Publish from the same session after accepting the reviewed inventory. Compare the immutable release ID and assets with the review.

[Check the release after an uncertain publish](RECOVERING_RELEASES.md#recover-github-publication).

### 2.14 Verify the published event

Wait for **Verify published GitHub release** on the original `release.published` event. Retain the first attempt’s receipt for the same release ID, tag and
commit.

[Recover the original event receipt](RECOVERING_RELEASES.md#recover-the-published-event-receipt).

### 2.15 Confirm crates.io Trusted Publishing

Check the `markov-chain-monte-carlo` crate’s Trusted Publisher names `acgetchell/markov-chain-monte-carlo`, workflow `publish-crates.yml` and protected
environment `crates-io`. [Publisher settings](dev/crates-io-publishing.md#publisher-identity).

[Check the publisher registration](RECOVERING_RELEASES.md#recover-the-publisher-registration).

### 2.16 Dispatch the crates.io workflow

```bash
just release-upload "$TAG"
```

Open the **Publish to crates.io** run returned for the reviewed transfer and original event receipt. Record its ID.

[Recover the existing crates.io run](RECOVERING_RELEASES.md#recover-registry-approval-and-upload).

### 2.17 Wait for registry verification

Wait for the `verify` job on that dispatch attempt. It must reproduce the archive and validate its signed bytes before deployment approval.

[Recover the existing crates.io run](RECOVERING_RELEASES.md#recover-registry-approval-and-upload).

### 2.18 Approve the crates.io deployment

In that run choose **Review deployments**, select **crates-io**, then choose **Approve and deploy**.

[Recover the existing crates.io run](RECOVERING_RELEASES.md#recover-registry-approval-and-upload).

### 2.19 Wait for the crate upload

Wait for `publish` on the approved attempt. The protected job checks the crate again in the digest-pinned upload image before obtaining its short-lived token.

[Recover the existing crates.io run](RECOVERING_RELEASES.md#recover-registry-approval-and-upload).

### 2.20 Verify the registry checksum

```bash
just release-verify "$TAG"
```

Compare the exact crates.io version and its SHA-256 with the immutable GitHub crate asset.

[Reconcile registry visibility and checksum](RECOVERING_RELEASES.md#recover-downstream-verification).

### 2.21 Test the published crate

From the release checkout, run the pinned Cargo against a fresh registry cache and consumer.
Check that the exact version builds with defaults and with the `benchmarks`, `serde` and `tracing` features.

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

[Recover a consumer check](RECOVERING_RELEASES.md#verify-a-fresh-cargo-consumer).

### 2.22 Verify the Zenodo record

Follow the concept DOI in `CITATION.cff` to the new version. Check the version, release date, authors, ORCID and license, and save its version-specific DOI.
[Zenodo concept record](https://doi.org/10.5281/zenodo.20033111).

[Complete the verification record](RECOVERING_RELEASES.md#recover-the-release-record).

### 2.23 Complete the release tracker

Record the tag, commit, run and attempt IDs, artifact IDs and digests, crates.io checksum, downstream results and Zenodo record.
Close the release tracker when its acceptance criteria are met. [Release tracking](dev/release-flow-integration.md#release-tracking).

[Complete the verification record](RECOVERING_RELEASES.md#recover-the-release-record).

### 2.24 Remove the merged release branch locally

From `main`, confirm the local `release/$TAG` still identifies the reviewed PR head and remove the merged branch with `git branch -d "release/$TAG"`.

[Reconcile branch cleanup](RECOVERING_RELEASES.md#recover-branch-cleanup).

### 2.25 Remove the merged release branch on GitHub

If GitHub kept the merged branch, compare its tip with the PR head. Delete that branch from the merged PR after confirming it still matches.

[Reconcile branch cleanup](RECOVERING_RELEASES.md#recover-branch-cleanup).
