# crates.io deployment setup and evidence

Implementation issues #176, #182, #220 and #223 established the deployment
contract. This document records the intended publisher identity and historical
settings evidence. See [RELEASING.md](../RELEASING.md) for the procedure and
[release tracking](release-flow-integration.md#release-tracking) for current evidence.

## Publisher identity

| Setting | Required value |
| --- | --- |
| Registry/package | crates.io / `markov-chain-monte-carlo` |
| GitHub owner/repository | `acgetchell/markov-chain-monte-carlo` |
| Workflow filename | `publish-crates.yml` |
| Deployment environment | `crates-io` |
| Trigger | Explicit maintainer dispatch at the published stable tag, with candidate and acceptance inputs |
| Deployment refs | Selected tag patterns, `v*`; shared gate rejects noncanonical stable tags |
| Approval | Required maintainer reviewer before registry upload; disable administrator bypass |
| OIDC permission | `id-token: write` on the upload job only |

Verify the crate's Trusted Publisher on crates.io using the exact workflow
filename, repository and environment above. Configure the publisher if it is missing.
Follow [crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing)
for current account and first-publication requirements. The official
[authentication action](https://github.com/rust-lang/crates-io-auth-action)
exchanges GitHub OIDC for a short-lived token and revokes it at job completion.
No persistent crates.io token is required in repository secrets.

The reviewed payloads are
[`crates-io-environment.json`](../../.github/settings/crates-io-environment.json)
and [`crates-io-tags.json`](../../.github/settings/crates-io-tags.json). They require
`acgetchell` (user ID `434849`) review, permit self-review, disable administrator
bypass, and restrict deployment to `v*` tags. Keep `main` protected.
The current [`actions-selected.json`](../../.github/settings/actions-selected.json) declares explicit action and reusable-workflow identities for the shared
checker, including GitHub-owned actions and CodeQL subpaths. The workflow pins the reviewed v1.0.6 authentication commit
`3268eb413133e2960fa4ae0e963ca76380c54cd9`. The proposed allowlist and consumer regression accept exactly that commit and the previous v1.0.5 commit
`c6f97d42243bad5fab37ca0427f495c86d5b1a18`. Mutable tags, wildcards and other SHAs
are not accepted for authentication. This proposed local payload supersedes the original broad GitHub-owned exemption described
in the historical evidence below. It has not been applied by this migration. Re-read live settings before applying any payload and preserve newer
reviewed identities. Publishing workflow updates are excluded from Dependabot automatic
approval. Verify all account settings separately from reviewing source.

On November 3, 2026, the live selected-actions entry was changed from the v1.0.5
authentication SHA to `3268eb413133e2960fa4ae0e963ca76380c54cd9` and read back.
All other live permissions were preserved, including the GitHub-owned exemption.
That exemption already permits the CI evidence attestation action. This narrow
update does not apply the broader proposed selected-actions payload.

## Evidence status

Initial GitHub API inspection on October 22, 2026 found `main` protected and
release immutability enabled. After #206 merged, the owner registered the
crates.io Trusted Publisher. Read-only inspection of the crate's settings
confirmed repository `acgetchell/markov-chain-monte-carlo`, owner ID `434849`,
workflow `publish-crates.yml`, and environment `crates-io`.

The reviewed GitHub environment and allowlist payloads were subsequently applied
and read back through the API on the same date. Environment ID `25076265562`
requires reviewer `acgetchell`, permits self-review, and disables administrator
bypass. Its only deployment policy (ID `64027043`) permits `v*` tags. The Actions
allowlist retains its previous entries and adds the exact authentication-action
commit. `main` remained protected at inspection. The optional crates.io setting
requiring Trusted Publishing for all new versions was disabled at inspection.
The inspected main-branch CI run for
`e273e5c48f375518c387b97ddcf0c567167ac858` exposed the actual checks
`build (ubuntu-latest)`, `build (macos-latest)` and `build (windows-latest)` from
GitHub Actions app ID `15368`; these names/provider are declared in publishing
policy, together with `Clippy SARIF Analysis` and `Repository Rule SARIF Analysis`.
They must succeed on the eventual release SHA; this older run is not
release validation.

| Evidence | Status |
| --- | --- |
| Protected default branch and native CI identities | Inspected through GitHub API |
| `crates-io` environment, reviewers and tag restrictions | Applied and verified through GitHub API |
| Selected Actions allowlist addition | Exact reviewed action commit applied and verified; existing entries preserved |
| crates.io Trusted Publisher registration | Verified in the authenticated crate settings after #206 merged |
| Native checks for the final release commit | Pending reviewed release commit |
| Clean default/all-feature Cargo verification | Required in final main-push CI before tagging |
| Reviewed benchmark and signed Cargo archive on the draft | Pending release preparation |
| Approved deployment and successful upload run | Required for the intended release |
| Exact registry version and clean downstream resolution | Pending successful publication |

Record the actual reviewer/branch-policy API evidence, crates.io publisher
settings, release tag, full SHA, run URL and registry/downstream results in the
current release tracker. Complete the validation against the intended release.
See [release tracking](release-flow-integration.md#release-tracking).

## Gate and recovery contract

Publication uses the same explicit dispatch and frozen approval protocol as
[la-stack v0.5.4](https://github.com/acgetchell/la-stack/blob/v0.5.4/docs/RELEASING.md).
After `just release-publish "$TAG"`, `just release-upload "$TAG"` sends the
independently retained publication transfer and full reviewed acceptance SHA-256.
Both the actor and triggering actor must be `acgetchell`.

The installed RRT verifier requires the exact remote tag and checkout, protected
main ancestry, synchronized metadata, generated notes, and successful exact-SHA
checks. MCMC also compares every immutable asset's name, ID, size, digest,
and upload state against the reviewed staging receipt.
The first job reproduces the signed Cargo archive and freezes the full acceptance
in an immutable Actions artifact. After environment approval, the upload job
requires the same artifact ID, digest, and run attempt. A disposable container
reproduces the crate and revalidates the frozen acceptance with a read-only
GitHub token. The pinned upload image then packages the read-only source and
checks its digest. After proving registry absence, the job requests OIDC
credentials and passes the short-lived registry token to Cargo in a fresh container.

Publication is serialized across all versions of this crate. Registry lookup errors
and an existing exact version block upload. If Cargo times out after upload,
the final verification step still checks the captured release target, generated
notes and registry visibility. Inspect its results before retrying. See
[Cargo's documented post-upload polling behavior](https://doc.rust-lang.org/cargo/commands/cargo-publish.html).
Main CI verifies default and all-feature packages and signs the verified archive's
manifest. Cargo uploads with `--locked --no-verify` using the tools and source
that reproduced the signed bytes before approval. The post-upload gate compares
the crates.io SHA-256 with the immutable GitHub `.crate` asset. The release
workflow uses the original benchmark samples throughout.

Preserve the external owner, named acceptance, draft receipt, staging journal,
and reviewed RRT receipt during recovery. See the release guide's
[recovery instructions](../RELEASING.md#recovering-a-failed-run).
