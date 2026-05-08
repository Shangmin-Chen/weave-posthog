#!/usr/bin/env python3
"""Pull PostHog/posthog GitHub data for Phase 1 (90-day window)."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.exceptions import ChunkedEncodingError, ConnectTimeout, ConnectionError, ReadTimeout, Timeout

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GITHUB_REST = "https://api.github.com"
GITHUB_GRAPHQL = "https://api.github.com/graphql"

_TOKEN: str | None = None
_thread_local = threading.local()

PR_SEARCH_QUERY = """
query ($q: String!, $cursor: String) {
  search(query: $q, type: ISSUE, first: 100, after: $cursor) {
    issueCount
    pageInfo {
      hasNextPage
      endCursor
    }
    nodes {
      ... on PullRequest {
        number
        title
        author {
          login
        }
        mergedAt
        additions
        deletions
        changedFiles
        labels(first: 10) {
          nodes {
            name
          }
        }
        files(first: 100) {
          nodes {
            path
          }
        }
        reviews(first: 50) {
          nodes {
            author {
              login
            }
            state
            submittedAt
          }
        }
      }
    }
  }
}
"""

ISSUE_SEARCH_QUERY = """
query ($q: String!, $cursor: String) {
  search(query: $q, type: ISSUE, first: 100, after: $cursor) {
    issueCount
    pageInfo {
      hasNextPage
      endCursor
    }
    nodes {
      ... on Issue {
        number
        title
        author {
          login
        }
        body
        createdAt
        labels(first: 10) {
          nodes {
            name
          }
        }
      }
    }
  }
}
"""


def token() -> str:
    global _TOKEN
    if _TOKEN is None:
        try:
            r = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                check=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print("Get a token: gh auth login; or set GITHUB_TOKEN in the environment.", file=sys.stderr)
            raise SystemExit(1) from e
        _TOKEN = (r.stdout or os.environ.get("GITHUB_TOKEN", "")).strip()
        if not _TOKEN:
            print("Empty token from gh auth token and GITHUB_TOKEN.", file=sys.stderr)
            raise SystemExit(1)
    return _TOKEN


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update(
            {
                "Authorization": f"Bearer {token()}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )
        _thread_local.session = s
    return _thread_local.session


def request_with_retries(method: str, url: str, **kwargs) -> requests.Response:
    session = get_session()
    timeout = kwargs.pop("timeout", 60)
    delays = [1.0, 2.0]
    last_exc: BaseException | None = None
    for attempt in range(3):
        try:
            r = session.request(method, url, timeout=timeout, **kwargs)
            if r.status_code in (429, 502, 503, 504):
                if attempt < 2:
                    time.sleep(delays[attempt])
                    continue
            return r
        except (Timeout, ConnectTimeout, ReadTimeout, ConnectionError, ChunkedEncodingError) as e:
            last_exc = e
            if attempt < 2:
                time.sleep(delays[attempt])
                continue
            raise
    if last_exc:
        raise last_exc
    return r  # pragma: no cover


def graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    r = request_with_retries(
        "POST",
        GITHUB_GRAPHQL,
        json={"query": query, "variables": variables},
        headers={"Content-Type": "application/json"},
    )
    if r.status_code != 200:
        raise RuntimeError(f"GraphQL HTTP {r.status_code}: {r.text[:500]}")
    body = r.json()
    if body.get("errors"):
        raise RuntimeError(f"GraphQL errors: {body['errors']}")
    return body


def bisect_inclusive_range(start: date, end: date) -> tuple[tuple[date, date], tuple[date, date]] | None:
    if start > end:
        raise ValueError("invalid date range")
    if start == end:
        return None
    n = (end - start).days + 1
    half = n // 2
    left_end = start + timedelta(days=half - 1)
    right_start = start + timedelta(days=half)
    return (start, left_end), (right_start, end)


def pr_search_q(start_d: date, end_d: date) -> str:
    # Use closed range `..` — paired created:/merged: >= and <= qualifiers are ignored by search.
    return f"repo:PostHog/posthog is:pr is:merged merged:{start_d.isoformat()}..{end_d.isoformat()}"


def issue_search_q(start_d: date, end_d: date) -> str:
    return f"repo:PostHog/posthog is:issue created:{start_d.isoformat()}..{end_d.isoformat()}"


def fetch_search_nodes(
    graphql_query: str,
    start_d: date,
    end_d: date,
    worker_label: str,
) -> list[dict[str, Any]]:
    """Paginate GraphQL search for one date-bounded query; shard if issueCount > 950."""

    def run_range(s: date, e: date) -> list[dict[str, Any]]:
        if worker_label == "pr":
            q_local = pr_search_q(s, e)
        else:
            q_local = issue_search_q(s, e)

        first = graphql(
            graphql_query,
            {"q": q_local, "cursor": None},
        )
        search = first["data"]["search"]
        count = search["issueCount"]

        if count > 950:
            parts = bisect_inclusive_range(s, e)
            if parts is None:
                raise RuntimeError(
                    f"[{worker_label}] issueCount={count} but cannot bisect single day {s}..{e}"
                )
            (ls, le), (rs, re) = parts

            with ThreadPoolExecutor(max_workers=8) as ex:
                fl = ex.submit(run_range, ls, le)
                fr = ex.submit(run_range, rs, re)
                return fl.result() + fr.result()

        nodes: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            data = first if cursor is None else graphql(graphql_query, {"q": q_local, "cursor": cursor})
            sch = data["data"]["search"]
            for n in sch["nodes"]:
                if n is not None:
                    nodes.append(n)
            pi = sch["pageInfo"]
            if not pi["hasNextPage"]:
                break
            cursor = pi["endCursor"]
        return nodes

    return run_range(start_d, end_d)


def fetch_prs(start_d: date, end_d: date) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = fetch_search_nodes(PR_SEARCH_QUERY, start_d, end_d, "pr")
    prs_out: list[dict[str, Any]] = []
    reviews_out: list[dict[str, Any]] = []

    for n in nodes:
        num = n["number"]
        author = n.get("author")
        prs_out.append(
            {
                "number": num,
                "title": n.get("title"),
                "author": {"login": author.get("login") if author else None},
                "mergedAt": n.get("mergedAt"),
                "additions": n.get("additions") or 0,
                "deletions": n.get("deletions") or 0,
                "changedFiles": n.get("changedFiles") or 0,
                "files": [fn["path"] for fn in (n.get("files") or {}).get("nodes") or [] if fn],
                "labels": [
                    lb["name"]
                    for lb in (n.get("labels") or {}).get("nodes") or []
                    if lb and lb.get("name")
                ],
            }
        )
        rev_wrap = n.get("reviews") or {}
        for rv in rev_wrap.get("nodes") or []:
            if not rv:
                continue
            ra = rv.get("author")
            reviews_out.append(
                {
                    "author": {"login": ra.get("login") if ra else None},
                    "state": rv.get("state"),
                    "submittedAt": rv.get("submittedAt"),
                    "pullRequestNumber": num,
                }
            )

    prs_out.sort(key=lambda x: x["number"])
    return prs_out, reviews_out


def fetch_issues_graphql(start_d: date, end_d: date) -> list[dict[str, Any]]:
    nodes = fetch_search_nodes(ISSUE_SEARCH_QUERY, start_d, end_d, "issue")
    out: list[dict[str, Any]] = []
    for n in nodes:
        if not n or "number" not in n:
            continue
        author = n.get("author")
        out.append(
            {
                "number": n["number"],
                "title": n.get("title"),
                "author": {"login": author.get("login") if author else None},
                "body": n.get("body"),
                "createdAt": n.get("createdAt"),
                "labels": [
                    lb["name"]
                    for lb in (n.get("labels") or {}).get("nodes") or []
                    if lb and lb.get("name")
                ],
            }
        )
    out.sort(key=lambda x: x["number"])
    return out


def normalize_comment(raw: dict[str, Any]) -> dict[str, Any]:
    issue_url = raw.get("issue_url") or ""
    parent_path = urlparse(issue_url).path.rstrip("/")
    parent_number = int(parent_path.split("/")[-1]) if parent_path else 0
    html = raw.get("html_url") or ""
    parent_kind = "pull" if "/pull/" in html else "issue"
    u = raw.get("user") or {}
    return {
        "author": {"login": u.get("login")},
        "body": raw.get("body"),
        "createdAt": raw.get("created_at"),
        "parentNumber": parent_number,
        "parentKind": parent_kind,
    }


def fetch_comments_per_parent(
    parent_numbers: set[int],
    window_start: date,
    window_end: date,
) -> tuple[list[dict[str, Any]], int]:
    """
    Fetch issue comments for each PR/issue number. Global repo comment listing caps
    at ~30k items; per-parent requests cover the full 90-day merged-PR plus issues set.
    """

    def work(n: int) -> list[dict[str, Any]]:
        local: list[dict[str, Any]] = []
        page = 1
        while True:
            url = f"{GITHUB_REST}/repos/PostHog/posthog/issues/{n}/comments"
            r = request_with_retries("GET", url, params={"per_page": 100, "page": page})
            if r.status_code == 404:
                break
            r.raise_for_status()
            chunk = r.json()
            if not isinstance(chunk, list):
                break
            for c in chunk:
                if not isinstance(c, dict):
                    continue
                created = c.get("created_at")
                if not created:
                    continue
                try:
                    d = datetime.fromisoformat(created.replace("Z", "+00:00")).date()
                except ValueError:
                    continue
                if window_start <= d <= window_end:
                    local.append(c)
            if not chunk or len(chunk) < 100:
                break
            page += 1
        return local

    nums = sorted(parent_numbers)
    with ThreadPoolExecutor(max_workers=32) as ex:
        batches = list(ex.map(work, nums, chunksize=8))
    merged = [c for b in batches for c in b]
    return [normalize_comment(c) for c in merged], len(nums)


def try_fetch_contents(path: str) -> str:
    url = f"{GITHUB_REST}/repos/PostHog/posthog/contents/{path}"
    r = request_with_retries("GET", url)
    if r.status_code == 404:
        return ""
    r.raise_for_status()
    data = r.json()
    if data.get("encoding") != "base64" or not data.get("content"):
        return ""
    raw = base64.b64decode(data["content"].replace("\n", "")).decode("utf-8", errors="replace")
    return raw


def codeowners_entry_count(text: str) -> int:
    n = 0
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        n += 1
    return n


def main() -> None:
    t0 = time.perf_counter()
    window_end = datetime.now(timezone.utc).date()
    window_start = window_end - timedelta(days=90)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[setup] window {window_start.isoformat()} → {window_end.isoformat()}")

    prs, reviews = fetch_prs(window_start, window_end)
    print(f"[PRs] {len(prs)} merged")

    issues = fetch_issues_graphql(window_start, window_end)
    print(f"[issues] {len(issues)}")

    parent_nums = {p["number"] for p in prs} | {i["number"] for i in issues}
    comments, n_parents = fetch_comments_per_parent(parent_nums, window_start, window_end)
    print(f"[comments] {n_parents} parents ({len(comments)} comments)")

    co = try_fetch_contents("CODEOWNERS") or try_fetch_contents(".github/CODEOWNERS")
    co_soft = try_fetch_contents("CODEOWNERS-soft") or try_fetch_contents(".github/CODEOWNERS-soft")
    (DATA_DIR / "codeowners.txt").write_text(co, encoding="utf-8")
    (DATA_DIR / "codeowners_soft.txt").write_text(co_soft, encoding="utf-8")
    n_co = codeowners_entry_count(co)
    n_soft = codeowners_entry_count(co_soft)
    print(f"[codeowners] CODEOWNERS: {n_co} entries, CODEOWNERS-soft: {n_soft} entries")

    (DATA_DIR / "prs.json").write_text(json.dumps(prs, indent=2), encoding="utf-8")
    (DATA_DIR / "reviews.json").write_text(json.dumps(reviews, indent=2), encoding="utf-8")
    (DATA_DIR / "issues.json").write_text(json.dumps(issues, indent=2), encoding="utf-8")
    (DATA_DIR / "comments.json").write_text(json.dumps(comments, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    meta = {
        "pulled_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "counts": {
            "prs": len(prs),
            "reviews": len(reviews),
            "comments": len(comments),
            "issues": len(issues),
        },
        "elapsed_seconds": round(elapsed, 1),
    }
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print()
    print(f"Pulled 90-day window in {meta['elapsed_seconds']}s")
    print(f"PRs: {len(prs):,}, Reviews: {len(reviews):,}, Comments: {len(comments):,}, Issues: {len(issues):,}")


if __name__ == "__main__":
    main()
