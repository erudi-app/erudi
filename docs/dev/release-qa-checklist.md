# Release QA & Promote Checklist

Erudi ships via a **release-candidate gate**: a tag builds a signed/notarized
**draft** release; a maintainer QA-tests the **exact** draft artifact, then
**promotes** it so installed clients are offered it by the updater.

```
git tag vX.Y.Z && git push --tags
        │
        ▼
CI, two release runs on the tag, one DRAFT:
  release.yml       macOS, Windows CPU, Linux CPU: build backend + app,
                    sign + notarize (mac) → publish to the DRAFT
  release-cuda.yml  Windows CUDA, Linux CUDA (the slowest): the same steps
                    → publish to the same DRAFT
        │
        ▼
CI (release-quality.yml, one stage after each release run): N1 on the draft's
frozen backend, small real models, no GPU → statuses as draft assets + a
"Quality" block per stage in the draft's notes (`n1` first, `cudabundle`
once the CUDA installers are built); beside `n1`, the macOS end-to-end
suite on a test build of the tag's commit (`e2e-mac`) → its status and block
        │
        ▼
QA tester downloads the DRAFT artifact for their platform, runs the scenarios
below on the EXACT signed bits (same appId, same data dir — no modifications)
        │
        ├── KO → cancel the tag's running Release / Release CUDA /
        │        Release quality runs,
        │        delete the draft + tag, fix, re-tag
        ▼
OK → promote: un-draft + write changelog → latest*.yml goes live → clients are offered it
```

A draft is **never** offered by electron-updater (its feed 404s while drafted), so
clients are untouched until the maintainer promotes it.

## Before tagging

### Refresh the bundled catalog

The app ships the model catalog of the commit you tag. Take the published one, verified, and land it
through a pull request before the tag:

```
backend/venv/bin/python scripts/dev/pull_catalog.py
git add backend/src/database/catalog_snapshot_*.json
```

It writes nothing when the published catalog does not verify
([Catalog publication](catalog-publication.md)). If the last weekly run is red, read it first.

### Check the CUDA compile cache

The CUDA legs compile through `main`'s CUDA compile cache (`BUILD.md`, "The CUDA
compile cache"), which they read on a tag alone: GitHub evicts an entry nobody
restored for 7 days, and a missing one costs the CUDA legs their full compile
(about 134 minutes on Windows). Check it before you tag:

1. From a checkout of the commit you will tag, name its two keys:

   ```
   python scripts/ci/actions_cache.py keys --os Windows --arch X64 | grep '^ccache_cuda='
   python scripts/ci/actions_cache.py keys --os Linux --arch X64 | grep '^ccache_cuda='
   ```

2. List `main`'s entries and look for both keys:

   ```
   gh cache list --key ccache-cuda- --ref refs/heads/main
   ```

3. If one is missing, write it, wait for the run to go green, then tag:

   ```
   gh workflow run cuda-compile-cache.yml --ref main
   ```

   The dispatch compiles `main`'s HEAD, not the commit you will tag. It serves the
   tag only when the tag's keys are HEAD's keys (the same llama.cpp pin, CUDA build
   scripts, pinned ccache and key script), which is the case when you tag `main`'s
   HEAD. For an older commit whose keys differ, no run can write its entry: the
   legs fall back to the latest entry of their OS by prefix, or compile everything.

4. If the last tag's CUDA legs reported mostly misses under a key that was present
   (their job summary, "CUDA compile cache", against the writer's: a different
   runner image or compiler means the entry is stale), delete the entry with your
   own `gh` (a token that may write the repository's Actions; no workflow deletes
   it), then dispatch the writer as in step 3:

   ```
   gh cache delete <ccache-cuda key>
   ```

A missing or stale entry never fails a release: it only makes the CUDA legs slower.

No push nor pull request builds the app or runs a model on a hosted macOS runner.
Before the tag, dispatch both on `main`:

```
gh workflow run app-build-smoke.yml --ref main
gh workflow run quality.yml --ref main -f purpose=run
```

Read each macOS job, not the run's colour alone: `app-smoke-macos` is advisory, so
its failure leaves the run green. A macOS job GitHub gave no runner did not run.

## Read the draft's Quality blocks first

Before downloading anything, read the draft's notes: each stage's
`Release quality <tag>` run writes one "Quality" block (`n1`: the Linux, Windows
CPU and macOS installers, once the `Release` run has completed; `cudabundle`:
the two CUDA installers, run without a GPU, once the `Release CUDA` run has
completed, later: the CUDA compile is the slowest), each between its own
markers, with one row per leg, its status and its first reason; each leg's
`n1-status-<leg>.json` is among the draft's assets. Start the QA pass once the
`n1` block reads `PASS`, without waiting for the CUDA installers; test those
once the `cudabundle` block is written. A red block points at its run: read each red leg's job
summary (`docs/dev/quality-gates.md`, "Reading a run"). `GATE_RED` on a contract
is a defect: fix it on `main`, then first cancel every run of the tag still in
progress (the `Release` and `Release CUDA` runs and the `Release quality <tag>`
runs: an old stage would otherwise go on writing to a draft of the same tag),
delete the draft and the tag, and tag again. `INFRA` is the network: re-run the
failed leg from its `Release quality <tag>` run, which also rewrites the block.
A stage whose block is missing did not run its annotation: read its
`Release quality <tag>` run (its `gate` job says when the release run let
nothing through).

The `n1` run also runs the macOS end-to-end suite (`e2e-mac`,
`docs/dev/quality-gates.md`, "The macOS end-to-end job"): every spec group of
the tag on a test build of its commit (the signed installer has no seam), on
the MLX engine with the inference mocked, up to about 95 minutes after the
`Release` run, beside the `n1` legs. Its block (`e2e-mac`) and its asset
`e2e-mac-status.json` follow the `n1` block. Read it as a stage's: `PASS`, or
`GATE_RED` with the groups that did not pass and what happened to each (the
`e2e-mac (macos-15)` job's summary lists every test; the `e2e-mac-failure`
artifact holds the logs, the mock journal and the traces). A failed group is a
defect of the app or of the suite on macOS: fix it on `main` and tag again as
for any red block. A run the runner lost (no status, the block says
`missing`) is re-run with "Re-run failed jobs" on the `Release quality <tag>`
run, which rewrites the status and the block. `gh workflow run e2e-mac.yml -f
tag=<tag>` replays the suite on any tag to investigate, without writing to the
draft. The promotion requires this status `PASS` whenever the tag's suite
runs on macOS.

## Why we test the draft as-is (no isolation tooling)

We deliberately do **not** use a separate appId / data dir / env override for QA:
the goal is **zero deviation** from what ships. Instead, by convention:

- **QA testers do not keep a "production" Erudi with precious data** on their test
  machine — they are developers, not clients. Their Erudi data is disposable.
- This also gives the **upgrade path test for free**: keeping the data dir from a
  previous version and installing the new RC exercises the real client migration
  path.

Safety net: Alembic ships, and `src/database/backup.py` takes a `pg_dump`
snapshot **before** each applied migration — the same mechanism that protects
clients from a bad destructive migration.

### Reset to a clean slate (fresh-install scenario)

Quit Erudi, delete the data dir, relaunch. The paths come from
`src/launcher/runtime_paths.py`:

- **macOS**: `~/Library/Application Support/erudi/`
- **Windows**: `%LOCALAPPDATA%\erudi\`
- **Linux**: `$XDG_DATA_HOME/erudi/` (default `~/.local/share/erudi/`)

(Keep the dir to test an **upgrade** instead of a fresh install.)

## QA scenarios (per platform)

Run on the downloaded draft, **not** a local build:

- [ ] App launches; backend reaches ready; main window loads.
- [ ] Chat: download a small model, send a prompt, response streams.
- [ ] KB: ingest a document (embeddings complete), attach it, ask a grounded
      question → answer cites the source.
- [ ] (If applicable) multimodal: chat with an image.
- [ ] Auto-update visibility: the draft is **not** offered to an installed stable
      build (sanity — it should not be).
- [ ] **Upgrade** (when relevant): install the previous version, use it briefly,
      then install this RC over it → data intact, schema migrated, no crash.

### System notifications and OS badges (per OS, installed draft only)

A run from source is not representative: macOS shows notifications only for
the signed app (from source they show as "Electron", or fail), and Windows
shows toasts only for an app whose Start menu shortcut carries its identifier
(`com.erudi.app`, written by the installer), so a run from source on Windows
shows no toast at all. Each line of `QA-SCENARIOS.md`,
"Signals when an answer ends elsewhere", is checked on each OS; the steps below
are what each OS adds.

**macOS (signed DMG)**

- [ ] Fresh install, first launch: start a long answer in conversation A,
      switch to another app → at the first notification the system asks
      whether Erudi may send notifications. Allow → a banner titled with A's
      title, the beginning of the answer as its text; the Dock icon shows 1.
- [ ] Click the banner → Erudi comes to the front on A; the Dock count drops
      to 0 and the banner leaves the notification center.
- [ ] Minimize the window (Cmd-M) during an answer → a notification; clicking
      it restores the window on that conversation.
- [ ] Stay in Erudi on another conversation (window focused) while A ends → a
      notification shows, A's sidebar dot and the Dock count are 1.
- [ ] Close the window (red button, the app stays in the Dock) while nothing
      runs, then click an older notification → a window opens on its
      conversation. (Closing the window ends a running answer with the page:
      no notification follows; record it.)
- [ ] Two answers end while away → two notifications in one Erudi thread;
      three or more within ten seconds → one "3 answers are ready", whose click
      opens the most recent.
- [ ] An answer that fails while away → "The answer failed" with no error
      text; the sidebar dot is red.
- [ ] Stop an answer, then switch away → no notification.
- [ ] Settings → System notifications off → no banner; the Dock count still
      counts. Relaunch → still off. On again → banners return.
- [ ] System Settings → Notifications → Erudi → Allow off → no banner and no
      Dock count; the sidebar dots still show; `erudi-backend.log` has at most
      one `A system notification could not be shown` WARNING.
- [ ] Focus / Do Not Disturb on → no banner; the notification waits in the
      notification center; the Dock count shows.
- [ ] Interface language fr/es/zh → the failure text, the summary and the
      generic text are in that language.
- [ ] The notification center names Erudi, with Erudi's icon.
- [ ] Lock the screen while the window is focused on conversation A and an
      answer of A runs → record whether a notification shows when it ends.
      macOS may go on reporting the window as focused while the screen is
      locked; the quiet rule then treats A as seen and shows none.

**Windows 10 and 11 (NSIS installer, CPU and CUDA)**

- [ ] Fresh install (Start menu shortcut created): the macOS steps above with
      toasts, except the permission prompt and the Dock (Windows shows toasts
      by default). The toast's header reads **Erudi** with Erudi's icon, not
      "Electron" (the identifier matches the shortcut's).
- [ ] While answers are unseen, a dot sits on the taskbar button (Narrator
      reads "Unseen answers: N"); opening them removes it.
- [ ] Pin Erudi from the Start menu, launch it from the pin → the running
      window groups under the pin (no second taskbar button).
- [ ] **Update over the previous release** (installed and pinned from its
      running window) → after the update, record whether the pin still groups
      with the window, and that toasts show. A pin made from the running
      window of an earlier version carries Electron's default identifier, not
      `com.erudi.app`: the window may show as a second taskbar button beside
      it. Unpinning and pinning again from the Start menu fixes it.
- [ ] **Pin kept after an install over an existing one** (installed from the
      previous release's installer, pinned from the Start menu, launched from
      the pin): run the new installer by hand over it, then the other edition's
      installer (CUDA over CPU or the reverse) → the pin is still on the
      taskbar, launching from it opens Erudi, and the running window groups
      under it; `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Erudi.lnk`
      keeps its **Date modified** (Properties, or `(Get-Item ...).LastWriteTime`); the creation time proves nothing, NTFS tunnelling gives a recreated file the old one. The installer shows no installation folder page.
- [ ] Focus assist / Do not disturb → the toast goes to the notification
      center without a banner; clicking it there opens its conversation.
- [ ] Click a toast in the notification center a few minutes after it showed →
      it still opens its conversation.
- [ ] Quit Erudi, click an old toast in the notification center → record what
      happens (Erudi starting on its default page is acceptable).
- [ ] Per-user install in a non-default folder (an install made by an earlier
      version that offered the folder page, or `Erudi-Setup.exe /D=<folder>`) →
      toasts still show, and a new installer run over it updates that folder
      and leaves no second copy in `%LOCALAPPDATA%\Programs\Erudi`.

**Linux (AppImage, Ubuntu 24.04 GNOME and one KDE Plasma; advisory)**

- [ ] The AppImage run as downloaded → notifications show (through the
      desktop's notification server); record the name and icon they carry;
      a click opens the conversation.
- [ ] The AppImage integrated into the desktop (AppImageLauncher, or a
      `.desktop` entry named `erudi.desktop`) on Ubuntu Dock or the KDE task
      manager → record whether the launcher shows the unseen count and clears
      it. An AppImage run as downloaded installs no `.desktop` entry, so no
      launcher can show the count: only an integrated one can (the sidebar
      dots show either way).
- [ ] Window minimized on Wayland, click the notification → record whether
      the window is raised or GNOME says "Erudi is ready".
- [ ] A minimal notification daemon (dunst) → the notification shows; a click
      may do nothing (acceptable).

## Platform coverage (assign one tester per artifact)

| Artifact | Auto-update channel | Owner(s) |
|---|---|---|
| macOS Apple Silicon | `latest` (`latest-mac.yml`) | Rayan |
| Windows CPU | `latest` (`latest.yml`) | Rayan / Yolaatar |
| Windows CUDA | `cuda` (`cuda.yml`) | (NVIDIA machine) |
| Linux CPU (AppImage) | `latest` (`latest-linux.yml`) | (Linux machine) |
| Linux CUDA (AppImage) | `cuda` (`cuda-linux.yml`) | (Linux + NVIDIA machine) |

> macOS Intel is **not a shipped target**: the MLX stack (`mlx`, `mlx-vlm`) has
> no x86-mac wheels, and the app is Apple-Silicon-first. The runtime
> `CPU_Engine` still selects on `darwin+x86` for anyone running from source.

Record who tested which artifact in the release notes.

### Windows is two channels — test both update paths

The two Windows installers on a release are distinct assets that auto-update
**independently**: `Erudi Setup X.Y.Z.exe` (CPU, `latest.yml`) and
`Erudi-Setup-X.Y.Z-cuda.exe` (CUDA, `cuda.yml`). A user picks one at download and
then stays on that channel. So QA must, per release:

- [ ] CPU installer (`latest`): install the previous CPU build, then confirm this
      RC's CPU installer is offered + applies (it must read `latest.yml`).
- [ ] CUDA installer (`cuda`): same, on an NVIDIA machine — confirm GPU inference
      works AND that the previous CUDA build auto-updates from `cuda.yml`.
- [ ] Cross-channel sanity: the CUDA draft is **not** offered to a CPU install,
      and vice versa (each follows only its own `*.yml`).

> The Windows binaries are compiled in CI from the `llama.cpp` submodule. The CUDA
> installer carries two of them: the CUDA build for the GPU engine and the CPU
> build for **Processor only**. CI starts the bundled CPU `llama-server` on both
> Windows legs (`--version`, which prints llama.cpp's build header and exits
> without loading a model) but **runs no inference**, and it cannot start the CUDA
> one at all: that build links the NVIDIA driver library `nvcuda.dll`, which is
> absent from a GPU-less runner, so the loader fails before the program runs. Real
> Windows hardware QA here is the only validation of the inference path.
>
> - [ ] CUDA installer, **Processor only**: the child's command line
>       (`(Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'").CommandLine`)
>       runs `...\artifacts\llama-cpp\cpu\bin\llama-server.exe`, `backend.log` has no
>       `falling back to the cuda build` WARNING, and the child holds 0 MiB of
>       dedicated GPU memory.
> - [ ] Linux CUDA AppImage, **Processor only**: the same check on a Linux + NVIDIA
>       machine. `ps -o args= -C llama-server` shows the child running
>       `.../artifacts/llama-cpp/cpu/bin/llama-server`, `backend.log` has no
>       `falling back to the cuda build` WARNING, and `nvidia-smi` lists no
>       `llama-server` process.

## Promote

When all assigned artifacts pass:

1. Edit the draft GitHub Release: add the changelog.
2. Read the tag's **Backend CI** run: on a tag it always runs the real
   `llama-server` contract (the `Real llama-server contract` step of the ubuntu
   leg), and neither the release workflows nor the promotion wait on it, so a
   red step there blocks the promotion by hand.
3. Run the **Promote release** workflow with `dry_run` ticked first (Actions →
   "Promote release" → Run workflow, "Use workflow from" left on `main`, enter
   the tag, tick `dry_run`): it runs every check below and writes the verdict
   ("would promote" or "would refuse", with every refusal) to its job
   summary, and publishes nothing. A dispatch from any other ref than `main`
   is refused.
4. Un-draft (publish) by running it again without `dry_run`. It **refuses to
   promote unless all 5 build legs of the tag went green**: the 3 of its
   `Release` run (`release.yml`) and the 2 of its `Release CUDA` run
   (`release-cuda.yml`) — atomic platform parity, so prod never gets version
   skew or a missing `latest-*.yml` or `cuda*.yml` feed (#115). If a leg
   failed, re-run it from its release run first, then dispatch again. It also
   refuses unless every quality status on the draft is current and `PASS`
   (both stages' legs, and the `e2e-mac` job when the tag's suite runs on
   macOS) and every capability of the release is `active`
   (`docs/dev/quality-gates.md`, "What the promotion requires"). What is not
   `PASS` is fixed and re-run, or promoted over with a waiver, an input of the
   dispatch, entries separated by `;`:
   - `waive_infra`: `<leg>=<issue>` (`windows-cpu=#123`), a leg whose status is
     `INFRA`, with the issue that tracks the failure; never a `GATE_RED` leg;
   - `waive_drift`: `<model>=<reason>`, a model an upstream drift (D1b) kept
     out, the reason the release may ship without it;
   - `waive_capability`: `<capability>=<reason>`, a capability of the release
     that is not `active`.
   A waiver that matches nothing refuses the promotion: give only the ones
   the dry run asked for. The release is published only while the tag still
   names the commit the checks read: a tag moved meanwhile refuses. (For a
   beta, flag prerelease manually instead.)
5. Verify an installed older build detects + applies the update end-to-end.

> The gate is the **safety net**, not the QA: a green matrix only proves the
> artifacts built + published, never that inference works on real GPU hardware —
> that is what the manual scenarios above are for. Promote only after both pass.
