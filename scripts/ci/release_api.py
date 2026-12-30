"""The GitHub API, as the release's quality stages and its promotion use it: the
releases, and the Actions runs and jobs they gate on (`run_jobs`,
`active_runs`, `tag_run`).

    from release_api import ReleaseApi
    api = ReleaseApi("erudi-app/erudi", token=os.environ["GH_TOKEN"])
    release = api.find("v1.5.0")       # exactly one release with that tag

A release is found by listing the repository's releases, never through
`releases/tags/<tag>`, which ignores drafts: a draft is listed only to a token
that may write the repository's contents, so the same lookup finds a draft at
a release run (`contents: write`) and only published releases elsewhere
(`contents: read`). Two releases on one tag are refused, never chosen between.

The token goes on each request as an unredirected header: an asset download
answers with a redirect to storage, which never receives it.

Every failure is an `ApiError`; `infra` is true for the network (no answer, a
reset, a timeout, a transfer cut short) and for a 429 or a 5xx, the classes a
retry may clear, false for any other answer (a 403, a 404, a 422).

Standard library only (`scripts/ci/fetch_draft_backend.py`,
`scripts/ci/release_quality.py`, `scripts/ci/retry_unscheduled.py` and
`scripts/ci/catalog_release.py` load it by path).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

API_URL = "https://api.github.com"
PER_PAGE = 100
MAX_PAGES = 10  # a thousand releases: far beyond this repository's
TIMEOUT_S = 60
CHUNK = 1 << 20
# A run that has not completed, in every state the Actions API names.
ACTIVE_STATUSES = ("requested", "queued", "pending", "waiting", "in_progress")


class ApiError(Exception):
    def __init__(self, detail: str, infra: bool, status: int | None = None):
        super().__init__(detail)
        self.detail = detail
        self.infra = infra
        self.status = status  # the HTTP status, None for a transport failure


class ReleaseApi:
    def __init__(
        self,
        repo: str,
        token: str | None = None,
        api_url: str = API_URL,
        opener: Callable[..., Any] | None = None,
    ):
        self.repo = repo
        self.token = token
        self.api_url = api_url.rstrip("/")
        self._open = opener or urllib.request.urlopen

    # ---------------------------------------------------------- transport

    def _request(
        self,
        method: str,
        url: str,
        data: bytes | None = None,
        accept: str = "application/vnd.github+json",
        content_type: str | None = None,
    ) -> urllib.request.Request:
        if not url.startswith("https://") and not url.startswith(self.api_url):
            url = f"{self.api_url}{url}"
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Accept", accept)
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
        if content_type:
            request.add_header("Content-Type", content_type)
        if self.token:
            # Unredirected: a download redirects to storage, which must never
            # receive the token.
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return request

    def _call(self, request: urllib.request.Request, sink: Callable[[Any], Any] | None = None):
        what = f"{request.get_method()} {request.full_url.split('?')[0]}"
        try:
            with self._open(request, timeout=TIMEOUT_S) as response:
                return sink(response) if sink else response.read()
        except urllib.error.HTTPError as exc:
            infra = exc.code == 429 or exc.code >= 500
            raise ApiError(
                f"{what}: HTTP {exc.code} {exc.reason}", infra=infra, status=exc.code
            ) from exc
        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
            http.client.HTTPException,
        ) as exc:
            raise ApiError(f"{what}: {exc}", infra=True) from exc

    def _json(self, method: str, path: str, body: Any = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        raw = self._call(
            self._request(method, path, data, content_type="application/json" if data else None)
        )
        try:
            return json.loads(raw) if raw else None
        except ValueError as exc:
            raise ApiError(f"{method} {path}: not JSON: {exc}", infra=False) from exc

    # ---------------------------------------------------------------- read

    def releases(self) -> list[dict]:
        """Every release the token may see, newest first."""
        found: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            batch = self._json(
                "GET", f"/repos/{self.repo}/releases?per_page={PER_PAGE}&page={page}"
            )
            if not isinstance(batch, list):
                raise ApiError("the release listing is not a list", infra=False)
            found.extend(batch)
            if len(batch) < PER_PAGE:
                break
        return found

    @staticmethod
    def pick(releases: list[dict], tag: str) -> dict:
        """The one release of the tag: none or several is a LookupError."""
        matches = [r for r in releases if r.get("tag_name") == tag]
        if len(matches) != 1:
            raise LookupError(f"{len(matches)} releases carry the tag {tag}, not one")
        return matches[0]

    def find(self, tag: str) -> dict:
        return self.pick(self.releases(), tag)

    def release(self, release_id: int) -> dict:
        return self._json("GET", f"/repos/{self.repo}/releases/{int(release_id)}")

    def latest(self) -> dict | None:
        """The release GitHub calls the latest (`releases/latest`, the one the app's
        updater reads), or None when the repository has none."""
        try:
            return self._json("GET", f"/repos/{self.repo}/releases/latest")
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

    def download_asset(self, asset_id: int, dest: Path) -> tuple[int, str]:
        """The asset's bytes into `dest`: (their size, their sha256)."""
        request = self._request(
            "GET",
            f"/repos/{self.repo}/releases/assets/{int(asset_id)}",
            accept="application/octet-stream",
        )

        def sink(response):
            digest = hashlib.sha256()
            size = 0
            with open(dest, "wb") as out:
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            return size, digest.hexdigest()

        return self._call(request, sink)

    # ------------------------------------------------------------- actions

    def run_jobs(self, run_id: int) -> list[dict]:
        """The jobs of a workflow run (its latest attempt)."""
        jobs: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            batch = self._json(
                "GET",
                f"/repos/{self.repo}/actions/runs/{int(run_id)}/jobs?per_page={PER_PAGE}&page={page}",
            )
            found = (batch or {}).get("jobs") or []
            jobs.extend(found)
            if len(found) < PER_PAGE:
                break
        return jobs

    def attempt_jobs(self, run_id: int, attempt: int) -> list[dict]:
        """The jobs of one attempt of a workflow run."""
        jobs: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            batch = self._json(
                "GET",
                f"/repos/{self.repo}/actions/runs/{int(run_id)}/attempts/{int(attempt)}/jobs"
                f"?per_page={PER_PAGE}&page={page}",
            )
            found = (batch or {}).get("jobs") or []
            jobs.extend(found)
            if len(found) < PER_PAGE:
                break
        return jobs

    def run(self, run_id: int) -> dict:
        """A workflow run: its status, attempt, event, head commit and pull requests."""
        return self._json("GET", f"/repos/{self.repo}/actions/runs/{int(run_id)}")

    def pull_head_sha(self, number: int) -> str | None:
        """The commit a pull request's head is at now."""
        pull = self._json("GET", f"/repos/{self.repo}/pulls/{int(number)}")
        return ((pull or {}).get("head") or {}).get("sha")

    def job_annotations(self, job_id: int) -> list[dict]:
        """The check-run annotations of a job (a job's id is its check run's)."""
        found: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            batch = self._json(
                "GET",
                f"/repos/{self.repo}/check-runs/{int(job_id)}/annotations"
                f"?per_page={PER_PAGE}&page={page}",
            )
            if not isinstance(batch, list):
                break
            found.extend(batch)
            if len(batch) < PER_PAGE:
                break
        return found

    def rerun_failed_jobs(self, run_id: int) -> None:
        """Re-run the failed and cancelled jobs of a run, and the jobs that need them."""
        self._json("POST", f"/repos/{self.repo}/actions/runs/{int(run_id)}/rerun-failed-jobs")

    def tag_run(self, workflow: str, tag: str) -> dict | None:
        """The latest tag-push run of a workflow file on `tag`, or None."""
        query = urllib.parse.urlencode({"branch": tag, "event": "push", "per_page": 1})
        batch = self._json("GET", f"/repos/{self.repo}/actions/workflows/{workflow}/runs?{query}")
        runs = [r for r in (batch or {}).get("workflow_runs") or [] if r.get("head_branch") == tag]
        return runs[0] if runs else None

    def active_runs(self, workflow: str) -> list[dict]:
        """The runs of a workflow file that have not completed."""
        runs: list[dict] = []
        for status in ACTIVE_STATUSES:
            batch = self._json(
                "GET",
                f"/repos/{self.repo}/actions/workflows/{workflow}/runs"
                f"?status={status}&per_page={PER_PAGE}",
            )
            runs.extend((batch or {}).get("workflow_runs") or [])
        return runs

    # --------------------------------------------------------------- write

    def delete_asset(self, asset_id: int) -> None:
        self._call(self._request("DELETE", f"/repos/{self.repo}/releases/assets/{int(asset_id)}"))

    def rename_asset(self, asset_id: int, name: str) -> None:
        self._json("PATCH", f"/repos/{self.repo}/releases/assets/{int(asset_id)}", {"name": name})

    def upload_asset(self, release: dict, name: str, data: bytes, content_type: str) -> None:
        base = str(release["upload_url"]).split("{", 1)[0]
        url = f"{base}?{urllib.parse.urlencode({'name': name})}"
        self._call(self._request("POST", url, data, content_type=content_type))

    def update_body(self, release_id: int, body: str, tag: str) -> None:
        """The release's notes. The edit names the tag: GitHub drops the tag of a
        draft release whose PATCH does not name it (it turns `untagged-...`), and
        no lookup by tag finds the draft again."""
        payload = {"body": body, "tag_name": tag}
        self._json("PATCH", f"/repos/{self.repo}/releases/{int(release_id)}", payload)


def from_environment(repo: str) -> ReleaseApi:
    """The API with the run's token (`GH_TOKEN`, else `GITHUB_TOKEN`)."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    return ReleaseApi(repo, token=token, api_url=os.environ.get("GITHUB_API_URL", API_URL))
