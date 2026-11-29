# Release recovery and retained evidence

Follow the [release checklist](../RELEASING.md) for a normal release. After
interruption, start in the prepared checkout with `just release-status`. It
inspects existing files and read-only provider state. The command it prints
still performs its own verification. Use the retained phase and the links below
to reconcile unexpected or incomplete state before continuing.

## Benchmark acquisition

The default checkpoint is `target/bench-reports/release-checkpoint`. If you chose
a different checkout-relative path, pass it to `just release-status --checkpoint PATH`
and `just performance-resume PATH`. If you selected an owner with
`--owner-directory`, use `just release-status "$OWNER" --checkpoint PATH`.
Its resume command passes that same owner to `just performance-resume`.
Fresh acquisitions reserve the preparation in `$OWNER.pending/preparation.json`
before timing. RRT captures the complete handoff in `$OWNER` before report
promotion. Preserve both directories. Older interrupted runs keep their
preparation directly in `$OWNER` and resume with the same command.
If preflight fails before RRT creates a checkpoint or retains evidence, correct
the reported error and retry the fresh acquisition with the same paths.
If the reservation directory is empty and no checkpoint, owner or raw evidence
exists, confirm the acquisition process has stopped. Use the `rmdir` command
printed by `release-status`, then retry with the original checkpoint and owner.
If the reservation contains the preparation, inspect the original checkpoint
location and restore its backup before resuming. If the process stopped before
timing, confirm that no writer is active and no measurements exist. Move the
whole reservation to an unused backup path. If the checkpoint directory was
created before its `header.json` was written, preserve that directory, including
any `.writer` lock, at a second unused backup path. Retry the original fresh
acquisition once both original paths are clear. For a checkpoint with measured
units, restore its matching header and resume it.
RRT reuses complete suite pairs with their original measurement sessions and
recollects an interrupted pair as a unit.

When the owner directory holds the original preparation and both raw files,
run `just performance-capture "$OWNER"` at the measured revision. It restores
missing scratch files from those exact bytes and rejects conflicting files.
If acquisition stopped after retaining the scratch evidence and before saving
the owner files, `just performance-capture "$OWNER" --retained-scratch` is available
from the original acquisition checkout with its verified scratch evidence.
If publication stopped during file replacement, preserve the partial files
separately. Use the original `publication.json` receipt to identify the expected
files and their prior digests. Restore the complete pre-promotion report and
history from an independent backup before retrying.

After restoring the original scratch payload and evidence, retry report promotion
using those exact inputs.

```bash
just performance-doc --payload target/bench-reports/performance.run.json \
  --manifest target/bench-reports/performance.evidence.json
```

At the measured revision, review and republish the README snapshot with
`just performance-readme --preview` and `just performance-readme`.
See [benchmark preparation](../BENCHMARKING.md#release-preparation-and-readme-publication).

### Reproduce the committed README snapshot

After the preparation commit, `HEAD` differs from the measured revision.
For the paired release, set `OWNER` to the independent owner directory shown by
`just release-status`. Read both release labels and measured revisions from its
original preparation. The publisher uses these identities to reproduce the
marked README section, CSV, and SVG from the retained run.

```bash
PREPARATION="$OWNER/preparation.json"
just performance-readme \
  --current-release "$(jq -er '.current.release' "$PREPARATION")" \
  --current-revision "$(jq -er '.current.revision' "$PREPARATION")" \
  --baseline-release "$(jq -er '.baseline.release' "$PREPARATION")" \
  --baseline-revision "$(jq -er '.baseline.revision' "$PREPARATION")"
```

## Preparation corrections

Any correction outside the declared benchmark output paths requires fresh
acquisition, even a typo in the release guide. Preserve the earlier checkpoint,
owner and outputs. In a fresh clone at a new path, reconstruct the pre-acquisition
tree with the intended fixes and prepared release metadata. Keep the report,
run inventory and README snapshot as they stood **before** the superseded
acquisition, including any previously released history.

Run setup in that clone. If changelog inputs changed, regenerate the notes with
`just changelog-release "$TAG"`. Adjust the date with
`just update-version "$TAG" --date YYYY-MM-DD` first when needed. Resume at
step 1.4 of the [release checklist](../RELEASING.md#4-generate-the-release-performance-comparison)
and use the new checkout and its registered owner through publication.

Integrate post-merge corrections in a follow-up PR, then select the exact new
main-push CI evidence. Review any existing remote tag, draft, and registry
state before changing an unpublished candidate. Use a new version for a
published correction.

## Evidence policy

The registered selection lives at
`~/.local/state/markov-chain-monte-carlo/releases/<checkout-sha256>/<tag>/owner.json`.
The original acquisition is under
`~/.local/state/markov-chain-monte-carlo/acquisitions/<tag>/<checkpoint-path-sha256>/`.
Keep both outside candidate control and retain independent backups. The original
payload, evidence, preparation, policy, and publisher receipt preserve their
measured revision, sessions, configuration, and SHA-256 digests.

`just release-evidence` binds them to the exact clean merged commit. It retains
`acceptance.json` and the signed Cargo selection in `native.json` under
`<owner>/final/<commit>/<selection>/`. The default selection
is `reviewed`. The [evidence policy](../../tooling/release-evidence.toml) binds
the original main-push run and attempt, signer, required jobs and steps, runner
labels, and package. A PR, manual dispatch, partial rerun, development
supplier pin, or expired or changed artifact cannot satisfy this selection.
The independently configured SARIF checks must succeed on that commit before
the initial acceptance is frozen and on each revalidation.

To recover a moved checkout or choose a named review, pass the original owner
path and selection explicitly. For staging, leave the optional preparation run
ID empty to discover the original run.

```bash
just release-status "$OWNER" "$SELECTION"
just release-evidence "$OWNER" "$SELECTION"
just release-archive "$OWNER" "$SELECTION"
just tag-preview "$TAG" "$OWNER" "$SELECTION" --commit "$RELEASE_COMMIT"
just release-stage "$OWNER" "" "$SELECTION"
just release-benchmarks "$TAG" "$OWNER" "$SELECTION"
just release-review "$TAG" "$OWNER" "$SELECTION"
```

Each line applies to its own phase. `release-archive` is an optional local
inspection step. Staging derives the same benchmark archive and retrieves the
original signed Cargo package.
Use the same owner and selection for tagging, publishing, and upload.

## Inspect workflow runs

Set `RELEASE_COMMIT` to the full reviewed SHA and `TAG` to the prepared tag.
Inspect the exact main-push CI and independently required SARIF workflows.

```bash
for WORKFLOW in ci.yml rust-clippy.yml semgrep-sarif.yml; do
  gh run list --workflow "$WORKFLOW" --event push --branch main --commit "$RELEASE_COMMIT"
done
gh run list --workflow prepare-release.yml --event push --branch "$TAG" --commit "$RELEASE_COMMIT"
gh run list --workflow release-benchmarks.yml --event workflow_dispatch --branch "$TAG" --commit "$RELEASE_COMMIT"
gh run list --workflow publish-crates.yml --event workflow_dispatch --branch "$TAG" --commit "$RELEASE_COMMIT"
gh run watch "$RUN_ID" --exit-status
```

Use the matching run ID and inspect failed jobs before choosing a retry.
The publication checks bind **Clippy SARIF Analysis** and **Repository Rule
SARIF Analysis** to the GitHub Actions app and the exact release commit.

## Recover draft preparation

The tag workflow freezes the original validation and notes handoff before a
checkout-free writer creates the draft. Retain the independent handoff,
draft-receipt, and draft-state artifact IDs, ZIP digests, and producer run and
attempt. Staging retrieves and verifies the original receipt and its native
selection digest. To select an independently identified original preparation
run, pass its numeric ID to the same staging command.

```bash
just release-stage "$OWNER" "$PREPARATION_RUN_ID" "$SELECTION"
```

If the writer fails, preserve its state as a unit (`producer.json`,
`handoff.json`, `draft-receipt.json`, and `target.json` when captured).
A pending journal may correspond to an existing draft. Recover it through the
[shared authenticated recovery procedure](https://github.com/acgetchell/research-repo-tools/blob/v0.3.3/docs/PREPARING_DRAFTS.md#retry-and-recovery).
Inspect the provider history to identify the numeric ID of the existing draft.
Preserve the original producer, handoff, journal and native selection. If any
are unavailable, stop and reconcile the release with the maintainer.

Dispatch the [recovery workflow](../../.github/workflows/recover-release-draft.yml)
from protected `main`. Inspect the original ZIP inventory and set `HAS_TARGET`
to `true` if it contains `target.json`, or `false` if it contains only the producer,
handoff and journal. A captured journal can precede creation of the target file.
The job restores the verified state outside the checkout,
under the original repository/tag concurrency group. RRT rechecks the handoff
and captures the existing draft ID. The job retains the receipt and target.

```bash
gh workflow run recover-release-draft.yml --ref main \
  -f "tag=$TAG" -f "commit=$RELEASE_COMMIT" -f "original_run=$PREPARATION_RUN_ID" \
  -f "state_artifact=$STATE_ARTIFACT_ID" -f "state_sha256=$STATE_SHA256" \
  -f "has_target=$HAS_TARGET" -f "release_id=$RELEASE_ID"
```

Review the successful first dispatch attempt, its workflow at the executed
commit, and the upload step's artifact ID and ZIP SHA-256. From the accepted
release checkout, pass those assertions and the **original** draft ID to staging.

```bash
just release-stage-recovered "$RECOVERY_RUN_ID" "$ARTIFACT_ID" "$ARTIFACT_SHA256" \
  "$RELEASE_ID" "$OWNER" "$SELECTION"
```

This command checks the GitHub run and ZIP, matches the captured receipt to
the original native selection and draft ID, and stages the normal four assets.
Every staging retry reauthenticates the same unexpired artifact with GitHub.
If it expires before staging completes, preserve the journal and record the
interrupted release on the release tracker for maintainer review. Once staging
completes, continue with
`just release-benchmarks "$TAG" "$OWNER" "$SELECTION"` and the normal review.

## Recover staging or publication

Keep the original `staging.json`, `transfer.json`, `reviewed.sha256`, target, and
input files. Staging retries use the same draft ID and identical bytes. Failed
job reruns cannot substitute an earlier retrieval attempt. Review the precise
failure before retrying. GitHub retains workflow artifacts for 30 days.

Keep other draft writers idle through publication verification. If publication
has an uncertain result, inspect the captured release ID and assets before
another write. Once published, use the same reviewed receipt for registry
dispatch. If dispatch or upload is uncertain, inspect the matching workflow
and verify the registry checksum before retrying.

Before pushing the tag, native evidence can be renewed by rerunning **all**
jobs in the original main-push run. Review a new selection with
`just release-evidence "$OWNER" renewed-ci` and use that selection for tagging.
Once the tag workflow has frozen its handoff, the draft receipt binds the exact
original `native.json`. Revalidate that selection for staging and publication.
If it has expired or a later attempt has superseded it, preserve the tag,
draft and evidence. Obtain maintainer approval for a fresh version and run the
release checklist from preparation, including acquisition and native validation.

After GitHub publication the immutable transfer also binds the original
`acceptance.json`. Dispatch registry upload with the exact original acceptance
digest, transfer and reviewed digest. If those inputs can no longer pass
verification, hold registry upload and record the incomplete release on the
release tracker for maintainer disposition.

```bash
gh workflow run publish-crates.yml --ref "$TAG" -f "tag=$TAG" \
  -F "candidate=@$TRANSFER" -f "digest=$REVIEWED_SHA256" -f "acceptance=$ACCEPTANCE_SHA256"
```

The verification job freezes the reviewed acceptance. After protected
environment approval, the upload job rechecks that same artifact ID, digest,
and run attempt, reproduces the signed archive, and confirms registry absence
before obtaining OIDC credentials. Cargo repackages the revalidated source
without building. The final check compares the registry SHA-256 with the
immutable crate asset. See
[workflow ownership and hosted validation](release-flow-integration.md).

For tags prepared under the previous signed-source workflow, use the tagged
checkout and its original receipts and commands. The complete RRT receipt is
for releases prepared with the signed Cargo archive policy.

## Verify a fresh Cargo consumer

After `just release-verify "$TAG"` succeeds, check a temporary consumer with
a fresh Cargo home and a supported installed Rust toolchain.

```bash
(
  set -eu
  CONSUMER="$(mktemp -d)"
  CARGO_HOME="$(mktemp -d)"
  export CARGO_HOME
  RELEASE_CRATE="markov-chain-monte-carlo@=${TAG#v}"
  cargo init --vcs none --name mcmc_release_check "$CONSUMER"
  printf '%s\n' 'use markov_chain_monte_carlo as _;' 'fn main() {}' > "$CONSUMER/src/main.rs"
  cargo add --manifest-path "$CONSUMER/Cargo.toml" "$RELEASE_CRATE"
  cargo check --locked --manifest-path "$CONSUMER/Cargo.toml"
  cargo add --manifest-path "$CONSUMER/Cargo.toml" "$RELEASE_CRATE" --features benchmarks,serde,tracing
  cargo check --locked --manifest-path "$CONSUMER/Cargo.toml"
)
```

Use `just release-visibility "$TAG"` for remote asset and registry visibility.
Both verification recipes accept the captured `target.json` as a second
argument to bind the check to the reviewed release ID and commit. If an
individual registry lookup times out, `RRT_REGISTRY_TIMEOUT_SECONDS=180`
increases the per-lookup budget.
