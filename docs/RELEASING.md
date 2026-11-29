# Releasing markov-chain-monte-carlo

1. Prepare a release PR with synchronized metadata, generated notes, and one
   retained benchmark comparison. Review the scientific report and pass the
   local release checks.
2. After merge, wait for the exact main-push CI run and the separate SARIF
   checks. Run `just release-evidence`, create the annotated tag with
   `just tag "$TAG"`, then push it explicitly.
3. Let GitHub prepare the draft. Stage the accepted benchmark and signed Cargo
   archives together, then verify and review that batch before publishing from
   a maintainer GitHub CLI session.
4. Dispatch crates.io publication from the retained acceptance and approve the
   protected `crates-io` deployment after its verification job succeeds.
5. Verify the registry checksum, a fresh Cargo consumer, and Zenodo
   metadata. Record the evidence in the release tracker.

Run `just release-status` from the prepared checkout after an interruption or in
a fresh shell. It shows retained state and the next command without advancing the
release. Routine commands use the registered acquisition owner and the
`reviewed` selection. Set `TAG` again when opening a fresh shell.

## Prepare the environment

Set `TAG=vX.Y.Z`. Start from a clean, current `main` with the
[development environment](../CONTRIBUTING.md#development-environment-setup) and
a working `gh auth status`. Verify [Trusted Publishing](dev/crates-io-publishing.md)
before starting. Land tool and dependency updates separately from the release PR.

## Step 1: Prepare the release PR

### 1. Create the release branch

```bash
git switch -c "release/$TAG"
```

### 2. Update release metadata

```bash
just update-version "$TAG"
```

Review the Cargo manifests and lockfiles, citation version and date, and install
instructions. The updater selects the previous stable published release.

### 3. Generate the release changelog

```bash
just changelog-release "$TAG"
```

Review the generated notes and archives. Regeneration uses the prepared citation
date. To change it deliberately, pass `--date YYYY-MM-DD` to
`just update-version` and regenerate.

### 4. Generate the release performance comparison

```bash
just release-dependency-builds
just performance-release
```

`just release-dependency-builds` prepares the dependency receipts.
`just performance-release` verifies them, prepares the release pair, collects
the samples, and promotes the report.

Review both paired trials and the workload inventory. Keep the original checkpoint,
external owner record, and an independent backup. If interrupted, run
`just release-status` and follow the [benchmark recovery procedure](dev/release-recovery.md#benchmark-acquisition).
See [benchmark preparation](BENCHMARKING.md#release-preparation-and-readme-publication)
for the measurement and source contracts.

### 5. Publish the README performance snapshot

Review the declared trial-1 selection in `tooling/performance-publication.toml`.

```bash
just performance-readme --preview
just performance-readme
```

These commands reuse the retained measurements. Include the report, run records,
table, and CSV/SVG together in the preparation commit.

### 6. Run the release checks

```bash
just release-version-check
just security
just ci
```

### 7. Commit the release preparation

Stage only the reviewed release files and inspect the staged diff. The changelog
generator skips the preparation commit when it has the subject shown below.

```bash
git diff --cached
git commit -m "chore(release): release $TAG"
```

### 8. Verify the benchmark evidence, check the Cargo package, and run CodeRabbit

From the clean preparation commit, check its source and generated outputs against
the original Step 1 acquisition. Preflight also reproduces the README table,
CSV, and SVG using the release identities saved by the acquisition owner.
Then verify the default and all-feature Cargo packages and run the local review
against the PR base.

```bash
just release-preflight "$(git rev-parse HEAD)"
just publish-check
just review origin/main
```

If preflight fails, inspect each reported path before proceeding. Restore an
accidental change or follow the acquisition recovery procedure below if the
change belongs in the release. Verify each CodeRabbit finding against the release
branch. The [local review](dev/DEVELOPING.md#local-coderabbit-review) excludes
the archived raw benchmark payload that preflight verifies against the original
acquisition. A skipped file in the selected scope or an incomplete review blocks the push.

- If only a declared benchmark output needs correction, reproduce it from the
  retained acquisition. For the generated README section, CSV, or SVG, use the
  [post-commit recovery command](dev/release-recovery.md#reproduce-the-committed-readme-snapshot).
  Review and stage the reproduced files, then amend the
  unpushed preparation commit with `git commit --amend --no-edit`.
- Any correction outside the declared output paths requires a fresh acquisition,
  including a documentation-only change such as a typo in this guide. For a
  user-facing fix, commit it with a descriptive subject and run
  `just changelog-release "$TAG"` so it appears in the notes. Regenerate the
  notes if another changelog input changes, including the prepared citation
  date. Review and commit any regenerated notes with
  `git commit -m "chore(release): prepare $TAG notes"`. Preserve the original
  run and follow [preparation corrections](dev/release-recovery.md#preparation-corrections).
  Repeat steps 4–7 in the fresh checkout so the new preparation commit contains
  the reviewed report, run records, and README outputs.

Run the step 6 checks for any corrected files and repeat all step 8 commands
on the final clean commit before pushing.

### 9. Push the branch and open the release PR

Once the checks and local review pass, push the reviewed branch.

```bash
git push -u origin "release/$TAG"
```

After the push succeeds, open the PR against `main`.

```bash
gh pr create --base main --head "release/$TAG" --title "chore(release): release $TAG"
```

Record the release checks, Cargo package checks, and local review results in the
PR description. Resolve confirmed findings and wait for required PR checks and
reviews before merging. Apply the [PR push requirements](../AGENTS.md#validation)
to any corrective push.

## Step 2: Publish after the PR is merged

### 1. Synchronize main and wait for CI

Use the clean, reviewed release commit on `main`. Wait for the full main-push CI
run, including native Linux, macOS, and Windows, and for **Clippy SARIF Analysis**
and **Repository Rule SARIF Analysis** on the same commit. See
[exact-run inspection](dev/release-recovery.md#inspect-workflow-runs).

### 2. Verify the final release commit

If the merge changed the reviewed tree, run
`just release-preflight "$(git rev-parse HEAD)"` on clean `main` to recheck
the generated README section, CSV, and SVG before accepting the commit.

```bash
just release-evidence
```

The evidence command requires all configured checks on the exact commit,
including both SARIF analyses. Review the retained acquisition and signed Cargo
archive before tagging. Record the original run, attempt, and artifact
identities. See [Reusable CI evidence](#reusable-ci-evidence).

### 3. Create the annotated tag

```bash
just tag "$TAG"
```

The recipe revalidates the existing acceptance, checks final metadata and
published dependencies through managed Cargo, and prints the local annotated
tag and accepted commit. Optional `--commit SHA` pins the reviewed commit.
Use `just tag-preview "$TAG"` to inspect the annotation. Explicit local
replacement requires `--force` and the same checks.

### 4. Push the tag

```bash
git push origin "refs/tags/$TAG"
```

### 5. Wait for the draft GitHub release

Wait for the original `Prepare GitHub release` run to succeed. The tag push
creates the draft and a receipt that binds its release ID. Use
`just release-status` to inspect progress.

### 6. Stage and review the release batch

```bash
just release-stage
just release-benchmarks "$TAG"
```

Wait for `Release Benchmarks` to verify that receipt. Inspect the draft title,
generated notes, and all four assets. They are the canonical benchmark archive,
the signed `.crate`, `policy.json`, and `acceptance.json`. The acceptance embeds
the original publication receipt and its SHA-256. Then freeze the reviewed RRT receipt digest.

```bash
just release-review "$TAG"
```

### 7. Publish the reviewed draft and approve Cargo publication

```bash
just release-publish "$TAG"
just release-upload "$TAG"
```

RRT compares the complete asset inventory with the reviewed receipt before
publishing and checks the immutable result. Keep other draft writers idle
through confirmation. The upload command dispatches the same receipt and the
independently reviewed acceptance. Approve the protected **crates-io**
deployment after the job verifies the reproduced crate. After approval, a
read-only source mount supplies the signed commit to an isolated build. The
workflow checks the frozen acceptance, packages the crate in the pinned upload
image, compares its SHA-256, and checks registry absence. Only then does it
request a short-lived token and pass it to Cargo in a fresh container.

### 8. Verify registry availability and downstream resolution

```bash
just release-verify "$TAG"
```

The check compares the crates.io SHA-256 with the immutable GitHub crate asset.
Check a [fresh Cargo consumer](dev/release-recovery.md#verify-a-fresh-cargo-consumer)
and the new Zenodo version reached from concept DOI `10.5281/zenodo.20033111`.
Record the release commit, run and attempt IDs, artifact IDs and digests,
registry checksum, and consumer results in the
[release tracker](dev/release-flow-integration.md#release-tracking).

## Reusable CI evidence

The final main-push run retains matching default and all-feature Cargo archive
bytes. A checkout-free signer authenticates the producer handoff and signs the
archive manifest. Tagging, draft preparation, and staging reuse that evidence
and the original measurement. See the
[evidence policy and retained records](dev/release-recovery.md#evidence-policy).

## Recovering a failed run

Start with `just release-status`. See [release recovery](dev/release-recovery.md)
for explicit owner and selection arguments, partial state, workflow inspection,
and retries. For an uncertain publish or upload result, inspect GitHub and
crates.io before retrying.
