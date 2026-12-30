# Catalog publication

The model catalog (which pre-built quant exists for each foundation model, its facts and the
[benchmark ranking](../guides/llms.md#benchmark-ranking)) is the same for every user. One workflow,
`.github/workflows/catalog-publish.yml`, builds it for both engine formats and publishes it,
signed, on a fixed GitHub release named `catalog`. It runs every Monday at 06:00 UTC and on
dispatch, from `main` only.

The app ships with two snapshots of the catalog
(`backend/src/database/catalog_snapshot_mlx.json` and `catalog_snapshot_gguf.json`), which the
maintainer refreshes from the published catalog when preparing a release. No bot commits to the
repository.

## What is published

The release holds, besides its tag:

| Asset | Content |
|---|---|
| `catalog-manifest.signed` | The latest signed manifest, under the one name that never changes: what a reader fetches first |
| `catalog-<sequence>.manifest` | The same file for each of the last three publications |
| `catalog-<sequence>.json.gz` | Their payloads: `{"formats": {"mlx": [...], "gguf": [...]}}`, each format's rows as in the bundled snapshot |

A signed manifest is one line, `ed25519 <signature in base64>`, then a small JSON object:

| Field | Meaning |
|---|---|
| `schema` | The schema the payload is written in |
| `min_app_schema` | The oldest schema whose readers can read it. An app that reads a lower one refuses the catalog; a newer `schema` that only adds fields keeps the older value here, so installed apps go on refreshing |
| `sequence` | The Unix time the catalog was built at. It only grows |
| `generated_at` | The same time, readable |
| `payload`, `sha256`, `size` | The payload's name, always `catalog-<sequence>.json.gz`, and what it must be |

**The signature and the manifest are one file.** GitHub replaces an asset by deleting it, then
uploading the new one. As two files, a reader could fetch the new manifest with the old signature
and take an update in progress for an attack. As one file, a reader gets a whole signed manifest or
none, and one that gets none keeps the catalog it has. The payload never has that problem: its name
is new at every publication, it is uploaded first, and the previous ones stay for a reader that
holds the previous manifest.

**The verifier** is `backend/src/core/catalog_trust.py`, the only way to read a published catalog,
in the app as in the scripts. It depends on `cryptography` and the standard library alone, and reads
nothing it has not authenticated: the manifest's size (4 KiB at most), then its Ed25519 signature,
then its JSON; the payload's size (5 MiB at most), then its sha256, then its content (64 MiB at most
decompressed), whose every field the app reads must have its type. It refuses an unknown schema, a
sequence lower than the one its caller already holds, and one more than 48 hours ahead of the
reader's clock. The signature covers a fixed prefix (`erudi-catalog-manifest-v1`) and the manifest, so a
signature this key makes for anything else is worth nothing here.

## How a run goes

1. **ready** looks for a committed public key. Without one, nothing can be published and nothing is
   built: the weekly run ends there, green, with a notice, and a dispatch fails with the same words.
2. **build** (one job per format, both on Linux). The build only calls the Hugging Face API and
   names its format, so no Mac and no engine is involved. It first runs
   `scripts/dev/pull_catalog.py --if-published`, which puts the last published catalog in place of
   the bundled snapshots: that is what the
   [publication guard](../guides/llms.md#benchmark-ranking) compares the new catalog with. Before the
   first publication, the bundled snapshots stand. A published catalog that does not verify stops
   the run: it is never taken for an absent one.
3. **pack** writes the payload and the manifest.
4. **sign** signs the manifest with the private key, the secret `CATALOG_SIGNING_KEY` of the
   environment `catalog-publish`. This job alone names the environment, and one step reads the
   secret. The job is that one step: no checkout, no action, no package, only the runner's own tools.
   The bytes to sign come in, and the signature goes out, as job outputs. The step refuses to sign
   anything that is not a catalog manifest.
5. **publish**, the only job that may write to the repository, holds no key. It verifies the
   signature with the public key committed in the repository, checks the release, uploads the payload
   then the numbered manifest, replaces `catalog-manifest.signed`, and checks what the public address
   serves. Every upload is read back; an asset that does not hold the bytes sent is sent again, then
   deleted. The new `catalog-manifest.signed` waits on the release as `catalog-manifest.next`, so its
   name is missing only between the deletion of the old one and one renaming call. Then it deletes the assets
   older than the last three publications.

**The release is a prerelease, and never the latest one.** The app's updater reads GitHub's "latest"
release: with `catalog` there, every update check of every installed app would fail. Each build,
before it starts, and the publication refuse a release that is a draft, is not a prerelease, or is the
latest.

**The sequence** is the build time of the older of the two formats, taken before its first request.
No counter has to be kept, and running a job again cannot publish old content as new: the same build
carries the same sequence. `publish` refuses one lower than what the release holds, and one equal to
it unless the content is the same, in which case it finishes what was cut.

**A run is published within a day of its first start.** "Re-run all jobs" on an old run builds again
with the code, the public keys and the accepted regressions it had, under a new sequence. `publish`
refuses it by the date the run was created, which GitHub keeps through re-runs: dispatch a new run.

## When a run fails

The job summary and an error annotation say why. Nothing is published by a run that fails before
**publish**, and the last catalog stays readable.

| Message | What to do |
|---|---|
| `Publication guard: BLOCKED` | Read the reasons in the build's summary, each with its code. A regression of the reader is a bug to fix, a Hub outage is waited out. When a loss is right (a corrected reader drops wrong values), dispatch the workflow with `accept_regression`: see below |
| `no public key is committed`, `has no secret CATALOG_SIGNING_KEY`, `the maintainer creates it once` | The publication is not [set up](#setting-it-up) |
| `do not go together` | The secret holds another key than the committed ones: `catalog_key.py public` tells which |
| `a newer catalog is published`, `another catalog is published with the sequence`, `first started more than a day ago` | An old run, or one of its jobs, was run again: dispatch a new run |
| A network error in **publish**, `does not read back` | "Re-run failed jobs", the same day: the publication resumes where it stopped |
| Every run stops at `Published catalog` with a signature or a sha256 refused | What the release holds was altered after its publication, or is signed by a key no longer committed. Find out which first, then [start over](#starting-over) |

`accept_regression` lifts the reasons it names and no other: `<format>/<code>: <why>`, several
separated by `;`. A reason it does not name still blocks, on either format. The summary keeps each
why. It holds for that run only.

```bash
gh workflow run catalog-publish.yml --ref main
gh workflow run catalog-publish.yml --ref main \
  -f accept_regression="gguf/ranked-lost: the reader no longer takes base scores; mlx/publisher-yi: Yi deleted its quants"
```

### Starting over

Deleting the catalog's assets makes the next run a first publication, held to the bundled snapshots.
Installed apps keep their catalog meanwhile, and its sequence, a time, is above every honest one
before it.

```bash
gh release view catalog --repo erudi-app/erudi --json assets --jq '.assets[].name' | grep '^catalog-' |
  while read -r name; do gh release delete-asset catalog "$name" --repo erudi-app/erudi --yes; done
gh workflow run catalog-publish.yml --ref main
```

## Setting it up

The maintainer does this once, from the repository's root, with the backend's venv and an
administrator's `gh`. Until it is done, `CATALOG_PUBLIC_KEYS` is empty: the verifier trusts nothing
and the workflow builds nothing.

1. Create the key pair. The private key goes to a file outside the repository, readable by its owner
   only, and is never printed. The command prints the public key.

    ```bash
    backend/venv/bin/python scripts/dev/catalog_key.py generate ~/erudi-catalog-key.pem
    ```

2. Create the environment, open to `main` only, then give it the private key:

    ```bash
    gh api -X PUT repos/erudi-app/erudi/environments/catalog-publish --input - <<'JSON'
    {"deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}}
    JSON
    gh api -X POST repos/erudi-app/erudi/environments/catalog-publish/deployment-branch-policies \
      -f name=main -f type=branch
    gh secret set CATALOG_SIGNING_KEY --repo erudi-app/erudi --env catalog-publish \
      < ~/erudi-catalog-key.pem
    ```

3. Put the private key in the password manager, then delete the file:

    ```bash
    rm ~/erudi-catalog-key.pem
    ```

4. Create the release, a prerelease that is not the latest:

    ```bash
    gh release create catalog --repo erudi-app/erudi --target main --prerelease --latest=false \
      --title "Model catalog" \
      --notes "The model catalog the app reads. Not a version of Erudi: see the latest release."
    ```

5. Commit the public key through a pull request, as the one entry of `CATALOG_PUBLIC_KEYS` in
   `backend/src/core/catalog_trust.py`:

    ```python
    CATALOG_PUBLIC_KEYS: tuple = ("<the public key printed at step 1>",)
    ```

6. Once it is merged, publish and check:

    ```bash
    gh workflow run catalog-publish.yml --ref main
    gh release view catalog --repo erudi-app/erudi --json isPrerelease,assets
    gh release view --repo erudi-app/erudi --json tagName   # the latest: still a version
    ```

## Refreshing the bundled snapshots

```bash
backend/venv/bin/python scripts/dev/pull_catalog.py
```

It verifies the published catalog, then writes both snapshots and
`backend/src/database/catalog_snapshot_version.json`, the sequence and the date they are at. It
writes nothing when anything does not verify, and refuses a catalog older than the one that file
names. The [release checklist](release-qa-checklist.md#before-tagging) says when to run it.

## Rotating the key

An installed app trusts the keys it shipped with, two at most, so a new key is trusted before it
signs:

1. Create the next pair (step 1 above, another file) and commit its public key **after** the current
   one: `CATALOG_PUBLIC_KEYS = ("<current>", "<next>")`. Ship it in a release.
2. Leave users the time to update. An app that knows the current key only stops refreshing its
   catalog at step 3, and keeps the one it has.
3. Give the environment the next private key (`gh secret set`, as above), dispatch a run and wait for
   it to be **green**: from then on the published manifest carries the new key's signature.
4. Remove the old public key in a later release. Removed while the published manifest still carries
   the old signature, it stops every run.

**A leaked private key** cannot wait for step 2. Delete the secret, create a new pair, commit its
public key **alone** and release. Installed apps go on trusting the leaked key until they update: the
catalog names Hugging Face repositories, it carries no code. The published manifest is signed by a
key the repository no longer trusts, so the workflow refuses it: [start over](#starting-over). An app
refuses a sequence more than 48 hours ahead of its clock, so a thief who also got a catalog to it can
hold it back from the honest ones for two days at most, not for good.
