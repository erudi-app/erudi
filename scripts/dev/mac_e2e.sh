#!/usr/bin/env bash
# The packaged-app end-to-end suite on this Mac, in one command.
#
# Usage: scripts/dev/mac_e2e.sh [--logs <folder>] [--keep] [group...]
#
# Does what the macOS job of a release does (.github/workflows/e2e-mac.yml), on
# the checkout as it is (tracked files and untracked ones git does not ignore):
# the backend frozen as a smoke build from the hash-checked macOS lock, its
# build flags and `--bashkit-probe` checked, the app packaged unsigned (ad hoc)
# and unpublished with the smoke marker, then every group of
# frontend/e2e/groups.json (or the groups named) on the MLX engine with the
# inference mock. No model is loaded. It prints one table and leaves the logs in
# --logs (default: a new folder under $TMPDIR/erudi-mac-e2e-logs).
#
# Isolation: the build runs on a copy of the sources in a temporary folder
# (nothing is written in the checkout), the app runs on throwaway data roots
# (ERUDI_DATA_ROOT) with Chromium's mock keychain, under a bundle identifier of
# its own (com.erudi.app.e2e), in an environment reduced to HOME, TMPDIR, PATH
# and the locale: no token, no signing identity, no ERUDI_* of the shell. So it
# reads and writes nothing of an installed Erudi, its data, ~/.erudi or the
# login keychain. The bashkit probe skips its Trash check, and no spec applies
# a delete: the suite puts nothing in the Trash.
#
# Kept between runs, under ~/Library/Caches/erudi-mac-e2e (or
# $ERUDI_MAC_E2E_CACHE): the backend's venv, keyed by the lock's hash,
# PyInstaller's cache and, for a checkout without frontend/node_modules, the
# npm install, keyed by package-lock.json's hash.
#
# $ERUDI_MAC_E2E_WAIT_HOOK, when set, is run before the build and again before
# the app is launched, to wait for whatever else needs this Mac.
#
# Exit: 0 when every group passed; 1 when a group or a build step failed;
# 2 on a usage or environment error (another run in progress included).
set -euo pipefail

usage() { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "mac_e2e: $*" >&2; exit 2; }

# ── A reduced environment ────────────────────────────────────────────────────
if [ "${ERUDI_MAC_E2E_CLEAN:-}" != 1 ]; then
  keep=(ERUDI_MAC_E2E_CLEAN=1 HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}"
    USER="${USER:-$(id -un)}" LOGNAME="${LOGNAME:-$(id -un)}" SHELL="${SHELL:-/bin/zsh}"
    LANG="${LANG:-en_US.UTF-8}" TERM="${TERM:-dumb}")
  for name in ERUDI_MAC_E2E_CACHE ERUDI_MAC_E2E_WAIT_HOOK ERUDI_MAC_E2E_MIN_FREE_GB; do
    if [ -n "${!name:-}" ]; then keep+=("$name=${!name}"); fi
  done
  exec env -i "${keep[@]}" /bin/bash "${BASH_SOURCE[0]}" "$@"
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
logs=""
keep_work=0
groups=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --logs) [ "$#" -ge 2 ] || die "--logs needs a folder"; logs=$2; shift 2 ;;
    --keep) keep_work=1; shift ;;
    -h | --help) usage; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) groups+=("$1"); shift ;;
  esac
done

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || die "macOS on Apple Silicon only"
python312=$(command -v python3.12) || die "python3.12 is not on PATH"
# Node 22, CI's, when Homebrew has it; else the node on PATH.
if [ -x /opt/homebrew/opt/node@22/bin/node ]; then
  PATH="/opt/homebrew/opt/node@22/bin:$PATH"
fi
command -v node >/dev/null && command -v npm >/dev/null || die "node and npm are not on PATH"

# A group that does not exist fails here, not after the build.
if [ "${#groups[@]}" -gt 0 ]; then
  "$python312" -I - "$repo/frontend/e2e/groups.json" "${groups[@]}" <<'PY' || exit 2
import json, sys
known = json.load(open(sys.argv[1], encoding="utf-8"))["groups"]
unknown = [name for name in sys.argv[2:] if name not in known]
if unknown:
    sys.exit(f"mac_e2e: unknown group {', '.join(unknown)} (groups: {', '.join(known)})")
PY
fi

# ── One run at a time ────────────────────────────────────────────────────────
cache=${ERUDI_MAC_E2E_CACHE:-$HOME/Library/Caches/erudi-mac-e2e}
mkdir -p "$cache"
lock_dir="$cache/running.lock"
if ! mkdir "$lock_dir" 2>/dev/null; then
  holder=$(cat "$lock_dir/pid" 2>/dev/null || true)
  if [ -z "$holder" ] || ps -p "$holder" -o command= 2>/dev/null | grep -q "mac_e2e"; then
    die "another run is in progress (pid ${holder:-unknown}, $lock_dir)"
  fi
  # Its process is gone: a run that was killed.
  rm -rf "$lock_dir"
  mkdir "$lock_dir" 2>/dev/null || die "another run is in progress ($lock_dir)"
fi
echo $$ >"$lock_dir/pid"

work=""
cleanup() {
  status=$?
  cd /
  if [ -n "$work" ]; then
    if [ "$keep_work" = 1 ]; then
      echo "Kept: $work"
    else
      rm -rf "$work"
    fi
  fi
  rm -rf "$lock_dir"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

min_free=${ERUDI_MAC_E2E_MIN_FREE_GB:-18}
free=$(df -g "$HOME" | awk 'NR == 2 { print $4 }')
[ "$free" -ge "$min_free" ] || die "only ${free} GiB free, ${min_free} needed"

[ -n "$logs" ] || logs="${TMPDIR%/}/erudi-mac-e2e-logs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$logs"
logs=$(cd "$logs" && pwd -P)
[ -z "$(ls -A "$logs")" ] || die "the logs folder is not empty: $logs"

# Physical paths: /var is a link to /private/var, and the specs compare paths.
work=$(mktemp -d "${TMPDIR%/}/erudi-mac-e2e.XXXXXX")
work=$(cd "$work" && pwd -P)
src="$work/src"

commit=$(git -C "$repo" rev-parse --short HEAD)
[ -z "$(git -C "$repo" status --porcelain --untracked-files=normal)" ] || commit="$commit+uncommitted"
echo "mac_e2e: $repo at $commit, logs in $logs"

timings=()
started=$SECONDS
step() { # <name> <command...>: the command's output to <name>.log, timed.
  local name=$1 began=$SECONDS
  shift
  echo "mac_e2e: $name"
  # In a subshell that stops at its first failure: called in an `if`, a
  # function would run with `set -e` off and go on past one.
  local status=0
  set +e
  (
    set -e
    "$@"
  ) >"$logs/$name.log" 2>&1
  status=$?
  set -e
  if [ "$status" != 0 ]; then
    tail -40 "$logs/$name.log" >&2
    echo "mac_e2e: FAILED at $name ($logs/$name.log), commit $commit" >&2
    exit 1
  fi
  timings+=("$name $((SECONDS - began))s")
}
waited=0 # seconds spent in the hook, left out of the build's time
wait_hook() {
  local began=$SECONDS
  if [ -n "${ERUDI_MAC_E2E_WAIT_HOOK:-}" ]; then "$ERUDI_MAC_E2E_WAIT_HOOK"; fi
  waited=$((waited + SECONDS - began))
}

# ── The sources, copied ──────────────────────────────────────────────────────
copy_sources() {
  mkdir -p "$src"
  git -C "$repo" ls-files -z --cached --others --exclude-standard -- . ':!backend/forks' |
    while IFS= read -r -d '' file; do
      # A tracked file deleted in the working tree is not part of it.
      if [ -e "$repo/$file" ] || [ -L "$repo/$file" ]; then printf '%s\0' "$file"; fi
    done |
    tar -C "$repo" --null -T - -cf - |
    tar -C "$src" -xf -
}
step sources copy_sources
cd "$src"

wait_hook

# ── Dependencies ─────────────────────────────────────────────────────────────
mkdir -p "$work/shim"
ln -s "$python312" "$work/shim/python"
prod=backend/requirements/entrypoints/prod/mac-silicon-prod.txt
lock=backend/requirements/lock/mac-silicon-prod.txt
key=$( (cat "$lock" scripts/ci/install_backend_requirements.sh && "$python312" -V) |
  shasum -a 256 | cut -c1-16)
venv_root="$cache/venv-$key"
venv="$venv_root/backend-venv"
backend_deps() {
  if [ -f "$venv_root/complete" ] &&
    "$venv/bin/python" scripts/ci/check_backend_lock.py installed "$lock"; then
    echo "venv reused: $venv"
  else
    rm -rf "$venv_root"
    mkdir -p "$venv_root"
    PATH="$work/shim:$PATH" RUNNER_TEMP="$venv_root" \
      bash scripts/ci/install_backend_requirements.sh "$prod"
    touch "$venv_root/complete"
  fi
  touch "$venv_root"
}
step backend-deps backend_deps
# The two venvs used last are kept, so two branches do not reinstall in turn.
ls -dt "$cache"/venv-* 2>/dev/null | tail -n +3 | while IFS= read -r old; do rm -rf "$old"; done

frontend_deps() {
  if [ -d "$repo/frontend/node_modules" ]; then
    (cd "$repo/frontend" && npm ls --depth=0 >/dev/null) || {
      echo "$repo/frontend/node_modules does not match package.json: run npm ci there"
      return 1
    }
    ln -s "$(cd "$repo/frontend/node_modules" && pwd -P)" "$src/frontend/node_modules"
    return
  fi
  local npm_root
  npm_root="$cache/node-$( (cat frontend/package-lock.json && node -v) | shasum -a 256 | cut -c1-16)"
  if [ ! -f "$npm_root/complete" ]; then
    rm -rf "$cache"/node-*
    mkdir -p "$npm_root"
    cp frontend/package.json frontend/package-lock.json "$npm_root/"
    (cd "$npm_root" && npm ci)
    touch "$npm_root/complete"
  fi
  ln -s "$npm_root/node_modules" "$src/frontend/node_modules"
}
step frontend-deps frontend_deps

export PATH="$venv/bin:$PATH"

# ── The test build (e2e-mac.yml) ─────────────────────────────────────────────
freeze() {
  ERUDI_SMOKE_BUILD=1 PYINSTALLER_CONFIG_DIR="$cache/pyinstaller" \
    pyinstaller backend/backend-mac-silicon.spec --distpath backend/dist --workpath "$work/pyi"
}
step freeze freeze
step build-flags python scripts/ci/check_build_flags.py backend/dist/backend/backend --expect-smoke true

probe() {
  ERUDI_DATA_ROOT="$work/probe" backend/dist/backend/backend --bashkit-probe | tee "$work/probe.txt"
  if grep -q "=FAIL" "$work/probe.txt"; then return 1; fi
}
step bashkit-probe probe

package() {
  cd "$src/frontend"
  npm run build
  # Signed ad hoc and never notarized nor published. Its own bundle identifier,
  # so macOS keeps its preferences apart from an installed Erudi's.
  CSC_IDENTITY_AUTO_DISCOVERY=false npx --no-install electron-builder --mac dir \
    --config electron-builder.yml --publish never -c.mac.identity=- -c.mac.notarize=false \
    -c.appId=com.erudi.app.e2e -c.extraMetadata.erudiSmokeBuild=true
  cd "$src"
}
step package package
rm -rf "$work/pyi"
step signature bash scripts/ci/check_mac_app_signature.sh frontend/dist/mac-arm64/Erudi.app
build_seconds=$((SECONDS - started - waited))

# ── The suite ────────────────────────────────────────────────────────────────
wait_hook
app="$src/frontend/dist/mac-arm64/Erudi.app/Contents/MacOS/Erudi"
root="$work/e2e-root"
selection=()
for name in ${groups[@]+"${groups[@]}"}; do selection+=(--group "$name"); done

echo "mac_e2e: suite (Erudi windows open and close on this screen)"
suite_began=$SECONDS
suite_status=0
HF_HOME="$work/hf-home" PYTHONUNBUFFERED=1 \
  python scripts/ci/run_e2e_suite.py run "$app" --root "$root" --gate \
  --summary-file "$logs/summary.md" ${selection[@]+"${selection[@]}"} 2>&1 |
  tee "$logs/suite.log" || suite_status=$?
timings+=("suite $((SECONDS - suite_began))s")

# ── The logs, then the table ─────────────────────────────────────────────────
collect() {
  [ -d "$root" ] || return 0
  (cd "$root" && find . \( -name 'launch-output*.log' -o -path './*/logs/*' \
    -o -path './*/mock-control/*' -o -path './*/electron/*.log' -o -name '*.json' \) -type f \
    ! -path './*/data/*' ! -path './*/hf-mock/*' ! -path './*/electron/*.json' -print0 |
    tar --null -T - -cf - 2>/dev/null) | tar -C "$logs" -xf -
  if [ -d "$src/frontend/e2e/test-results" ]; then
    cp -R "$src/frontend/e2e/test-results" "$logs/test-results"
  fi
}
collect || echo "mac_e2e: some logs could not be copied" >&2

python -I - "$root/e2e-result.json" "$logs/summary.md" <<'PY' | tee "$logs/table.txt" || true
import json, re, sys

try:
    groups = json.load(open(sys.argv[1], encoding="utf-8"))["groups"]
except (OSError, ValueError, KeyError):
    sys.exit("No result: the suite ended before it wrote one (see suite.log).")
summary = open(sys.argv[2], encoding="utf-8").read()
tests = {}
heading = re.compile(r"^#### End-to-end tests \(macOS, group ([a-z0-9-]+)\)$", re.M)
parts = heading.split(summary)
for name, body in zip(parts[1::2], parts[2::2]):
    result = re.search(r"^Result: (.*)$", body, re.M)
    counts = dict((word, int(n)) for n, word in re.findall(r"(\d+) ([a-zA-Z]+)", result.group(1))) if result else {}
    seen = tests.setdefault(name, {})
    for word, number in counts.items():
        seen[word] = seen.get(word, 0) + number
print(f"\n{'group':<15}{'passed':<8}{'failed':<8}{'skipped':<9}{'suite time':<12}result")
for group in groups:
    name, launches = group["name"], group.get("launches") or [group["result"]]
    spent = sum(launch.get("command_seconds") or 0 for launch in launches)
    counts = tests.get(name, {})
    failed = sum(counts.get(w, 0) for w in ("failed", "timedOut", "interrupted"))
    last = group["result"]
    if group["exit"] == 0:
        what = "passed"
    elif last.get("skipped"):
        what = "not run"
    else:
        what = "FAILED" + (f": {last['errors'][0]}" if last.get("errors") else "")
    print(
        f"{name:<15}{counts.get('passed', 0):<8}{failed:<8}{counts.get('skipped', 0):<9}"
        f"{f'{spent:.0f} s':<12}{what}"
    )
PY

{
  echo
  echo "Commit: $commit"
  echo "Build: ${build_seconds}s, waited ${waited}s; steps: ${timings[*]}"
  echo "Result: $([ "$suite_status" = 0 ] && echo PASS || echo FAIL)"
  echo "Logs: $logs"
} | tee -a "$logs/table.txt"
[ "$suite_status" = 0 ] || exit 1
